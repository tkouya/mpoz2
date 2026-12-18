/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// gdtq_zlinalg.cuh -- complex GEMM and complex LU on the GPU in gdtq's
// multi-component arithmetic, across the whole precision ladder:
//
//     float   ds   ts   qs        (binary32 and 2/3/4-component float)
//     double  dd   td   qd        (binary64 and 2/3/4-component double)
//
// i.e. the eight scalar types of gdtq (gds_real/gts_real/gqs_real and
// gdd_real/gtd_real/gqd_real are float2/3/4 and double2/3/4) plus the two
// hardware types they are built from.  Everything here is ordinary
// floating-point arithmetic in those types -- there is no Ozaki scheme II,
// no integer modular arithmetic and no CRT.  That is the point: this is the
// straightforward implementation the Ozaki-II drivers are measured against,
// and it is the only one of the two that runs at every precision in the
// ladder rather than at an arbitrary one.
//
// Contents
//   zc<T>            complex over a gdtq scalar, with the usual operators
//   kz_gemm          tiled C = A*B (or C -= A*B), shared-memory blocked
//   zgemm_gdtq       host wrapper
//   zlu_gdtq         blocked right-looking LU with partial pivoting
//   zlu_solve_gdtq   triangular solves + row permutation
//
// ---------------------------------------------------------------------------
// BUILD WITH -fmad=false.  THIS IS NOT OPTIONAL.
// ---------------------------------------------------------------------------
// gdtq's expansion arithmetic is built on error-free transformations
// (two_sum, two_prod and friends), which are only error-free if the compiler
// evaluates them exactly as written.  nvcc defaults to -fmad=true and fuses
// a*b + c into an FMA, which changes the intermediate rounding these
// transformations depend on and silently destroys the low-order components.
// Measured here on a GB10 (CUDA 13.0, sm_121a), complex multiply and division
// against an MPC reference, error in ulp of the type:
//
//                        -fmad=true (default)      -fmad=false
//     qs  complex mul    1.1e21 ulp                0.40 ulp
//     td  complex mul    2.5e31 ulp                1.09 ulp
//     qd  division       4.4e31 ulp                0.80 ulp
//     td  division       4.9e15 ulp                0.19 ulp
//
// i.e. td and qd degrade to roughly dd accuracy and qs to float accuracy.
// Which types break depends on what the compiler happens to contract, so the
// damage moves around between translation units -- it is not reproducible by
// reading the source, only by measuring.  The Makefile rule for anything that
// includes this header passes -fmad=false; if you build by hand, do the same.
// (One consequence worth knowing: the plain `float' and `double' kernels in
// the same translation unit also lose FMA, so their flop rates here are lower
// than a vendor library's.  The multi-component types are unaffected by that,
// since they never had an FMA to lose.)
//
// The complex product is the textbook four-multiply form
//   (ar + i ai)(br + i bi) = (ar br - ai bi) + i (ar bi + ai br).
// A Karatsuba (3M) variant is provided for the GEMM only, as a measurable
// illustration of Higham's result [higham1992]: in floating point 3M loses
// the componentwise error bound, which is exactly the defect that does NOT
// occur in the Ozaki-II 3M/2M of this project, where the same three products
// are formed over the integers.  It is never used inside the LU.
//
// Copyright (C) 2026 Tomonori Kouya
#ifndef GDTQ_ZLINALG_CUH
#define GDTQ_ZLINALG_CUH

#include <cuda_runtime.h>
#include <cstdio>
#include "gqd_type.h"

// --------------------------------------------------------------- traits
// Every scalar here is `nc' contiguous values of type `base' (float2 is two
// floats, double3 three doubles, ...), which is all the host side needs to
// convert to and from.
template <class T> struct gz;
template <> struct gz<float>    { enum { nc = 1, bits = 24 }; typedef float  base;
                                  static const char *name() { return "float"; } };
template <> struct gz<double>   { enum { nc = 1, bits = 53 }; typedef double base;
                                  static const char *name() { return "double"; } };
template <> struct gz<gds_real> { enum { nc = 2, bits = 48 }; typedef float  base;
                                  static const char *name() { return "ds"; } };
template <> struct gz<gts_real> { enum { nc = 3, bits = 72 }; typedef float  base;
                                  static const char *name() { return "ts"; } };
template <> struct gz<gqs_real> { enum { nc = 4, bits = 96 }; typedef float  base;
                                  static const char *name() { return "qs"; } };
template <> struct gz<gdd_real> { enum { nc = 2, bits = 106 }; typedef double base;
                                  static const char *name() { return "dd"; } };
template <> struct gz<gtd_real> { enum { nc = 3, bits = 159 }; typedef double base;
                                  static const char *name() { return "td"; } };
template <> struct gz<gqd_real> { enum { nc = 4, bits = 212 }; typedef double base;
                                  static const char *name() { return "qd"; } };

// `bits' is the significand the type carries (a k-component expansion of a
// p-bit format holds about k*p bits), used only to normalise measured errors.

// Component access goes through a union rather than a pointer cast: a
// gqd_real is a double4, and reading it as double[4] through a cast is a
// strict-aliasing violation that a compiler is entitled to act on.  (This is
// a precaution -- it was not the cause of any bug seen here.)
template <class T> union gz_u {
    T v;
    typename gz<T>::base c[gz<T>::nc];
    __host__ __device__ gz_u() {}
};

template <class T> __host__ __device__ static inline
typename gz<T>::base gz_getc(const T &x, int i)
{ gz_u<T> u; u.v = x; return u.c[i]; }

template <class T> __host__ __device__ static inline
void gz_setc(T &x, int i, typename gz<T>::base v)
{ gz_u<T> u; u.v = x; u.c[i] = v; x = u.v; }

// zero: value-initialisation zeroes every component of an aggregate, and is
// the one construction that needs no knowledge of the layout at all.
template <class T> __host__ __device__ static inline T gz_zero() { T r = T(); return r; }

// a double -> T, exactly: peel one component at a time (the components of an
// expansion are non-overlapping, so this is the canonical representation).
template <class T> __host__ __device__ static inline T gz_set_d(double v)
{
    gz_u<T> u;
    double rest = v;
    for (int i = 0; i < gz<T>::nc; i++) {
        typename gz<T>::base t = (typename gz<T>::base)rest;
        u.c[i] = t;
        rest -= (double)t;
    }
    return u.v;
}
template <class T> __host__ __device__ static inline double gz_get_d(const T &x)
{
    gz_u<T> u; u.v = x;
    double s = 0;
    for (int i = gz<T>::nc - 1; i >= 0; i--) s += (double)u.c[i];
    return s;
}
// negation and magnitude: componentwise, and the sign of an expansion is the
// sign of its leading component, so neither needs a type-specific function.
template <class T> __host__ __device__ static inline T gz_neg(const T &x)
{
    gz_u<T> u; u.v = x;
    for (int i = 0; i < gz<T>::nc; i++) u.c[i] = -u.c[i];
    return u.v;
}
template <class T> __host__ __device__ static inline T gz_abs(const T &x)
{
    return (gz_getc(x, 0) < (typename gz<T>::base)0) ? gz_neg(x) : x;
}

// ------------------------------------------------------------- complex
template <class T> struct zc { T re, im; };

template <class T> __host__ __device__ static inline zc<T> zc_zero()
{ zc<T> r; r.re = gz_zero<T>(); r.im = gz_zero<T>(); return r; }

template <class T> __device__ static inline zc<T> operator+(const zc<T> &a, const zc<T> &b)
{ zc<T> r; r.re = a.re + b.re; r.im = a.im + b.im; return r; }
template <class T> __device__ static inline zc<T> operator-(const zc<T> &a, const zc<T> &b)
{ zc<T> r; r.re = a.re - b.re; r.im = a.im - b.im; return r; }
// four real multiplies -- the standard, componentwise-stable form
template <class T> __device__ static inline zc<T> operator*(const zc<T> &a, const zc<T> &b)
{
    zc<T> r;
    r.re = a.re * b.re - a.im * b.im;
    r.im = a.re * b.im + a.im * b.re;
    return r;
}
// Karatsuba: three real multiplies, and no componentwise bound [higham1992]
template <class T> __device__ static inline zc<T> zmul3m(const zc<T> &a, const zc<T> &b)
{
    T t1 = a.re * b.re;
    T t2 = a.im * b.im;
    T t3 = (a.re + a.im) * (b.re + b.im);
    zc<T> r;
    r.re = t1 - t2;
    r.im = t3 - t1 - t2;
    return r;
}
// Smith's algorithm: scale by the larger part so that the intermediate
// squares cannot overflow before the quotient does.
template <class T> __device__ static inline zc<T> operator/(const zc<T> &a, const zc<T> &b)
{
    zc<T> r;
    if (gz_abs(b.re) > gz_abs(b.im)) {
        T q = b.im / b.re;
        T d = b.re + b.im * q;
        r.re = (a.re + a.im * q) / d;
        r.im = (a.im - a.re * q) / d;
    } else {
        T q = b.re / b.im;
        T d = b.re * q + b.im;
        r.re = (a.re * q + a.im) / d;
        r.im = (a.im * q - a.re) / d;
    }
    return r;
}
// |z|^2, for the pivot search
template <class T> __device__ static inline T zabs2(const zc<T> &a)
{ return a.re * a.re + a.im * a.im; }

#ifndef GZ_GRID_STRIDE
#define GZ_GRID_STRIDE(e, tot) \
  for (long e = (long)blockIdx.x * blockDim.x + threadIdx.x; e < (tot); \
       e += (long)gridDim.x * blockDim.x)
#endif

static inline int gz_nblk(long tot, int th)
{ long b = (tot + th - 1) / th; if (b > (1L << 20)) b = 1L << 20; return (int)(b < 1 ? 1 : b); }

// ---------------------------------------------------------------- GEMM
// C(m,n) = A(m,k) B(k,n)   (sub != 0: C -= A*B), row-major, shared-memory
// tiled.  One tile of each operand is TILE*TILE*sizeof(zc<T>) bytes, which is
// 16 KiB at TILE = 16 for the widest type (qd: 64 B per complex), so the pair
// fits the 48 KiB static shared-memory limit at every precision in the ladder.
#ifndef GZ_TILE
#define GZ_TILE 16
#endif

template <class T, int SUB, int M3>
__global__ void kz_gemm(const zc<T> *A, long lda, const zc<T> *B, long ldb,
                        zc<T> *C, long ldc, int m, int n, int k)
{
    __shared__ zc<T> As[GZ_TILE][GZ_TILE];
    __shared__ zc<T> Bs[GZ_TILE][GZ_TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * GZ_TILE + ty;
    const int col = blockIdx.x * GZ_TILE + tx;
    zc<T> acc = zc_zero<T>();
    for (int t = 0; t < k; t += GZ_TILE) {
        As[ty][tx] = (row < m && t + tx < k) ? A[(size_t)row * lda + t + tx] : zc_zero<T>();
        Bs[ty][tx] = (t + ty < k && col < n) ? B[(size_t)(t + ty) * ldb + col] : zc_zero<T>();
        __syncthreads();
#pragma unroll 4
        for (int i = 0; i < GZ_TILE; i++)
            acc = acc + (M3 ? zmul3m(As[ty][i], Bs[i][tx]) : As[ty][i] * Bs[i][tx]);
        __syncthreads();
    }
    if (row < m && col < n) {
        size_t o = (size_t)row * ldc + col;
        C[o] = SUB ? (C[o] - acc) : acc;
    }
}

template <class T>
static void zgemm_gdtq(const zc<T> *dA, long lda, const zc<T> *dB, long ldb,
                       zc<T> *dC, long ldc, int m, int n, int k,
                       int sub = 0, int m3 = 0)
{
    dim3 th(GZ_TILE, GZ_TILE);
    dim3 gr((n + GZ_TILE - 1) / GZ_TILE, (m + GZ_TILE - 1) / GZ_TILE);
    if (sub) {
        if (m3) kz_gemm<T, 1, 1><<<gr, th>>>(dA, lda, dB, ldb, dC, ldc, m, n, k);
        else    kz_gemm<T, 1, 0><<<gr, th>>>(dA, lda, dB, ldb, dC, ldc, m, n, k);
    } else {
        if (m3) kz_gemm<T, 0, 1><<<gr, th>>>(dA, lda, dB, ldb, dC, ldc, m, n, k);
        else    kz_gemm<T, 0, 0><<<gr, th>>>(dA, lda, dB, ldb, dC, ldc, m, n, k);
    }
}

// ------------------------------------------------------------------ LU
// partial pivoting on |a|^2; the search is a single-thread scan, as in the
// real gdtq LU of cuda/examples/oz2_gdtq_lu.cu (it is O(n) against the
// O(n^2) rank-1 update and never shows up in the profile).
template <class T> __global__ void kz_pivot(const zc<T> *A, int n, int k, int *ipiv)
{
    int best = k;
    T bv = zabs2(A[(size_t)k * n + k]);
    for (int i = k + 1; i < n; i++) {
        T v = zabs2(A[(size_t)i * n + k]);
        if (v > bv) { bv = v; best = i; }
    }
    ipiv[k] = best;
}

template <class T> __global__ void kz_swap(zc<T> *A, int n, int k, const int *ipiv,
                                           int j0, int j1)
{
    int p = ipiv[k];
    if (p == k) return;
    GZ_GRID_STRIDE(e, (long)(j1 - j0)) {
        int j = j0 + (int)e;
        zc<T> t = A[(size_t)k * n + j];
        A[(size_t)k * n + j] = A[(size_t)p * n + j];
        A[(size_t)p * n + j] = t;
    }
}

template <class T> __global__ void kz_div(zc<T> *A, int n, int k)
{
    GZ_GRID_STRIDE(e, (long)(n - k - 1)) {
        int i = k + 1 + (int)e;
        A[(size_t)i * n + k] = A[(size_t)i * n + k] / A[(size_t)k * n + k];
    }
}

template <class T> __global__ void kz_rank1(zc<T> *A, int n, int k,
                                            int ilo, int ihi, int jlo, int jhi)
{
    long mm = ihi - ilo, nn = jhi - jlo;
    GZ_GRID_STRIDE(e, mm * nn) {
        int i = ilo + (int)(e / nn), j = jlo + (int)(e % nn);
        A[(size_t)i * n + j] = A[(size_t)i * n + j]
                             - A[(size_t)i * n + k] * A[(size_t)k * n + j];
    }
}

// Blocked right-looking LU, A = P L U, in place.  `b' is the panel width;
// the panel and the U12 elimination are rank-1 updates and the Schur update
// A22 -= L21 U12 is the tiled GEMM above.  Returns the elapsed seconds and,
// through the pointers, the panel/Schur split.
template <class T>
static double zlu_gdtq(zc<T> *dA, int n, int b, int *dipiv,
                       float *t_panel = 0, float *t_schur = 0)
{
    const int TH = 128;
    cudaEvent_t e0, e1, p0, p1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventCreate(&p0); cudaEventCreate(&p1);
    float tp = 0, ts = 0, acc;
    cudaEventRecord(e0);
    if (b <= 0 || b > n) b = n;
    for (int k0 = 0; k0 < n; k0 += b) {
        int kb = (k0 + b <= n) ? b : (n - k0);
        int r0 = k0 + kb;
        cudaEventRecord(p0);
        for (int k = k0; k < r0; k++) {
            kz_pivot<T><<<1, 1>>>(dA, n, k, dipiv);
            kz_swap<T><<<gz_nblk(n, TH), TH>>>(dA, n, k, dipiv, 0, n);
            if (k < n - 1) kz_div<T><<<gz_nblk(n - k - 1, TH), TH>>>(dA, n, k);
            if (k + 1 < r0)
                kz_rank1<T><<<gz_nblk((long)(n - k - 1) * (r0 - k - 1), TH), TH>>>(
                    dA, n, k, k + 1, n, k + 1, r0);
        }
        // U12 <- L11^{-1} A12, as the same sequence of rank-1 updates
        if (r0 < n)
            for (int k = k0; k < r0 - 1; k++)
                kz_rank1<T><<<gz_nblk((long)(r0 - k - 1) * (n - r0), TH), TH>>>(
                    dA, n, k, k + 1, r0, r0, n);
        cudaEventRecord(p1); cudaEventSynchronize(p1);
        cudaEventElapsedTime(&acc, p0, p1); tp += acc;

        if (r0 >= n) break;
        int m = n - r0;
        cudaEventRecord(p0);
        zgemm_gdtq<T>(dA + (size_t)r0 * n + k0, n,
                      dA + (size_t)k0 * n + r0, n,
                      dA + (size_t)r0 * n + r0, n, m, m, kb, /*sub=*/1);
        cudaEventRecord(p1); cudaEventSynchronize(p1);
        cudaEventElapsedTime(&acc, p0, p1); ts += acc;
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms; cudaEventElapsedTime(&ms, e0, e1);
    if (t_panel) *t_panel = tp;
    if (t_schur) *t_schur = ts;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaEventDestroy(p0); cudaEventDestroy(p1);
    return ms * 1e-3;
}

// ------------------------------------------------------------- solve
template <class T> __global__ void kz_permute(zc<T> *x, const int *ipiv, int n)
{
    if (threadIdx.x || blockIdx.x) return;
    for (int k = 0; k < n; k++) {
        int p = ipiv[k];
        if (p != k) { zc<T> t = x[k]; x[k] = x[p]; x[p] = t; }
    }
}
template <class T> __global__ void kz_fwd(const zc<T> *LU, zc<T> *x, int n, int j)
{
    GZ_GRID_STRIDE(e, (long)(n - j - 1)) {
        int i = j + 1 + (int)e;
        x[i] = x[i] - LU[(size_t)i * n + j] * x[j];
    }
}
template <class T> __global__ void kz_bdiv(const zc<T> *LU, zc<T> *x, int n, int j)
{ if (!threadIdx.x && !blockIdx.x) x[j] = x[j] / LU[(size_t)j * n + j]; }
template <class T> __global__ void kz_bwd(const zc<T> *LU, zc<T> *x, int n, int j)
{
    GZ_GRID_STRIDE(e, (long)j) {
        int i = (int)e;
        x[i] = x[i] - LU[(size_t)i * n + j] * x[j];
    }
}

template <class T>
static void zlu_solve_gdtq(const zc<T> *dLU, const int *dipiv, zc<T> *dx, int n)
{
    const int TH = 128;
    kz_permute<T><<<1, 1>>>(dx, dipiv, n);
    for (int j = 0; j < n - 1; j++)
        kz_fwd<T><<<gz_nblk(n - j - 1, TH), TH>>>(dLU, dx, n, j);
    for (int j = n - 1; j >= 0; j--) {
        kz_bdiv<T><<<1, 1>>>(dLU, dx, n, j);
        if (j > 0) kz_bwd<T><<<gz_nblk(j, TH), TH>>>(dLU, dx, n, j);
    }
}

#endif // GDTQ_ZLINALG_CUH
