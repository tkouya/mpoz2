/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// gdtq_zbench.cu -- complex GEMM and complex LU in gdtq arithmetic over the
// whole precision ladder (float, ds, ts, qs, double, dd, td, qd).
//
//   ./gdtq_zbench check [n]                correctness against an MPC reference
//   ./gdtq_zbench gemm  [sizes] [3m]       ZGEMM timing (3m=1 adds Karatsuba)
//   ./gdtq_zbench lu    [sizes] [panel]    LU timing and accuracy
//
// The reference for `check' is computed on the host in MPC from *the inputs
// as the GPU type actually holds them*, so the reported error is the error of
// the GPU arithmetic alone and not of the input conversion.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <mpfr.h>
#include <mpc.h>

#include <cublas_v2.h>
#include "oz2_cuda_compat.cuh"
#include "gqd.cu"
#include "gqs.cu"
#include "gdtq_zlinalg.cuh"
extern "C" {
#include "oz2_complex.h"
}

#ifndef CKZ
#define CKZ(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)
#endif

// ------------------------------------------------------------- host side
static mpc_t *zalloc(size_t n, mpfr_prec_t p)
{
    mpc_t *v = (mpc_t *)malloc(n * sizeof(mpc_t));
    for (size_t i = 0; i < n; i++) mpc_init2(v[i], p);
    return v;
}
static void zfree(mpc_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++) mpc_clear(v[i]);
    free(v);
}
static int parse_list(const char *s, long *out, int maxn)
{
    int n = 0;
    while (*s && n < maxn) {
        char *e; long v = strtol(s, &e, 10);
        if (e == s) break;
        out[n++] = v;
        s = (*e == ',') ? e + 1 : e;
    }
    return n;
}
static void zfill(mpc_t *A, size_t rows, size_t cols, size_t ld, unsigned long seed)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, seed);
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(A[0]));
    mpfr_t r, i; mpfr_init2(r, p); mpfr_init2(i, p);
    for (size_t a = 0; a < rows; a++)
        for (size_t b = 0; b < cols; b++) {
            mpfr_urandom(r, st, MPFR_RNDN); mpfr_sub_d(r, r, 0.5, MPFR_RNDN);
            mpfr_urandom(i, st, MPFR_RNDN); mpfr_sub_d(i, i, 0.5, MPFR_RNDN);
            mpc_set_fr_fr(A[a * ld + b], r, i, MPC_RNDNN);
        }
    mpfr_clear(r); mpfr_clear(i); gmp_randclear(st);
}

// mpfr <-> one gdtq scalar (nc components of `base'), on the host
template <class T> static void gz_from_mpfr(T &x, mpfr_srcptr v)
{
    typedef typename gz<T>::base base;
    mpfr_t r; mpfr_init2(r, mpfr_get_prec(v) + 64);
    mpfr_set(r, v, MPFR_RNDN);
    for (int i = 0; i < gz<T>::nc; i++) {
        double d = mpfr_get_d(r, MPFR_RNDN);
        base t = (base)d;
        gz_setc(x, i, t);
        mpfr_sub_d(r, r, (double)t, MPFR_RNDN);       /* exact */
    }
    mpfr_clear(r);
}
template <class T> static void gz_to_mpfr(mpfr_ptr v, const T &x)
{
    mpfr_t acc; mpfr_init2(acc, mpfr_get_prec(v) + 64);
    mpfr_set_zero(acc, 1);
    for (int i = gz<T>::nc - 1; i >= 0; i--)
        mpfr_add_d(acc, acc, (double)gz_getc(x, i), MPFR_RNDN);
    mpfr_set(v, acc, MPFR_RNDN);
    mpfr_clear(acc);
}
template <class T> static void upload(const mpc_t *H, size_t rows, size_t cols,
                                      size_t ld, zc<T> *dev, mpc_t *back)
{
    std::vector<zc<T> > h(rows * cols);
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++) {
            gz_from_mpfr<T>(h[i * cols + j].re, mpc_realref(H[i * ld + j]));
            gz_from_mpfr<T>(h[i * cols + j].im, mpc_imagref(H[i * ld + j]));
            if (back) {           /* the value the GPU really sees */
                gz_to_mpfr<T>(mpc_realref(back[i * cols + j]), h[i * cols + j].re);
                gz_to_mpfr<T>(mpc_imagref(back[i * cols + j]), h[i * cols + j].im);
            }
        }
    CKZ(cudaMemcpy(dev, h.data(), h.size() * sizeof(zc<T>), cudaMemcpyHostToDevice));
}
template <class T> static void download(mpc_t *H, size_t n, const zc<T> *dev)
{
    std::vector<zc<T> > h(n);
    CKZ(cudaMemcpy(h.data(), dev, n * sizeof(zc<T>), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) {
        gz_to_mpfr<T>(mpc_realref(H[i]), h[i].re);
        gz_to_mpfr<T>(mpc_imagref(H[i]), h[i].im);
    }
}

// ||C - R||_max / ||R||_max, in ulp of `bits'
static double relerr_ulp(const mpc_t *C, const mpc_t *R, size_t n, int bits)
{
    mpfr_t d, a; mpfr_init2(d, 200); mpfr_init2(a, 200);
    mpc_t t; mpc_init2(t, 200);
    double num = 0, den = 0;
    for (size_t e = 0; e < n; e++) {
        mpc_sub(t, C[e], R[e], MPC_RNDNN);
        mpc_abs(d, t, MPFR_RNDN);
        double v = mpfr_get_d(d, MPFR_RNDN); if (v > num) num = v;
        mpc_abs(a, R[e], MPFR_RNDN);
        v = mpfr_get_d(a, MPFR_RNDN); if (v > den) den = v;
    }
    mpc_clear(t); mpfr_clear(d); mpfr_clear(a);
    return den > 0 ? num / den * ldexp(1.0, bits) : num;
}

// ------------------------------------------------------------------ check
template <class T> static int check_one(int n, int &nfail)
{
    const mpfr_prec_t wp = 400;
    mpc_t *A = zalloc((size_t)n * n, wp), *B = zalloc((size_t)n * n, wp);
    mpc_t *Ar = zalloc((size_t)n * n, wp), *Br = zalloc((size_t)n * n, wp);
    mpc_t *R  = zalloc((size_t)n * n, wp), *G = zalloc((size_t)n * n, wp);
    zfill(A, n, n, n, 11u);
    zfill(B, n, n, n, 22u);

    zc<T> *dA, *dB, *dC;
    CKZ(cudaMalloc(&dA, sizeof(zc<T>) * n * n));
    CKZ(cudaMalloc(&dB, sizeof(zc<T>) * n * n));
    CKZ(cudaMalloc(&dC, sizeof(zc<T>) * n * n));
    upload<T>(A, n, n, n, dA, Ar);
    upload<T>(B, n, n, n, dB, Br);

    /* reference: the exact product of the values the GPU holds */
    oz2_zgemm_ref(n, n, n, Ar, n, Br, n, R, n, 64);

    zgemm_gdtq<T>(dA, n, dB, n, dC, n, n, n, n);
    CKZ(cudaDeviceSynchronize());
    download<T>(G, (size_t)n * n, dC);
    double e4 = relerr_ulp(G, R, (size_t)n * n, gz<T>::bits);

    zgemm_gdtq<T>(dA, n, dB, n, dC, n, n, n, n, 0, /*m3=*/1);
    CKZ(cudaDeviceSynchronize());
    download<T>(G, (size_t)n * n, dC);
    double e3 = relerr_ulp(G, R, (size_t)n * n, gz<T>::bits);

    /* LU: solve A x = b with x a fixed Gaussian-integer vector */
    mpc_t *x = zalloc(n, wp), *bv = zalloc(n, wp), *xc = zalloc(n, wp);
    for (int i = 0; i < n; i++)
        mpc_set_si_si(x[i], (long)(i % 7) - 3, (long)(i % 5) - 2, MPC_RNDNN);
    {
        mpc_t t; mpc_init2(t, wp);
        for (int i = 0; i < n; i++) {
            mpc_set_ui(bv[i], 0, MPC_RNDNN);
            for (int j = 0; j < n; j++) {
                mpc_mul(t, Ar[(size_t)i * n + j], x[j], MPC_RNDNN);
                mpc_add(bv[i], bv[i], t, MPC_RNDNN);
            }
        }
        mpc_clear(t);
    }
    zc<T> *dx; int *dipiv;
    CKZ(cudaMalloc(&dx, sizeof(zc<T>) * n));
    CKZ(cudaMalloc(&dipiv, sizeof(int) * n));
    upload<T>(A, n, n, n, dA, 0);
    upload<T>(bv, n, 1, 1, dx, 0);
    zlu_gdtq<T>(dA, n, 16, dipiv);
    zlu_solve_gdtq<T>(dA, dipiv, dx, n);
    CKZ(cudaDeviceSynchronize());
    download<T>(xc, n, dx);
    double ex = relerr_ulp(xc, x, n, gz<T>::bits);

    int ok = (e4 < 64.0 * n) && (ex < ldexp(1.0, 24));
    printf("  %-7s (%3d bits)  gemm 4M %9.2f ulp   gemm 3M %9.2f ulp   "
           "lu solve %9.2f ulp   %s\n",
           gz<T>::name(), (int)gz<T>::bits, e4, e3, ex, ok ? "OK" : "FAIL");
    if (!ok) nfail++;

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dx); cudaFree(dipiv);
    zfree(A, (size_t)n * n); zfree(B, (size_t)n * n);
    zfree(Ar, (size_t)n * n); zfree(Br, (size_t)n * n);
    zfree(R, (size_t)n * n); zfree(G, (size_t)n * n);
    zfree(x, n); zfree(bv, n); zfree(xc, n);
    return 0;
}

// ------------------------------------------------------------------ timing
template <class T> static void gemm_one(int n, int m3)
{
    zc<T> *dA, *dB, *dC;
    size_t sz = sizeof(zc<T>) * (size_t)n * n;
    CKZ(cudaMalloc(&dA, sz)); CKZ(cudaMalloc(&dB, sz)); CKZ(cudaMalloc(&dC, sz));
    std::vector<zc<T> > h((size_t)n * n);
    for (size_t i = 0; i < h.size(); i++) {
        h[i].re = gz_set_d<T>(0.5 - (double)((i * 1103515245u + 12345u) % 1000) / 1000.0);
        h[i].im = gz_set_d<T>(0.5 - (double)((i * 69069u + 1u) % 1000) / 1000.0);
    }
    CKZ(cudaMemcpy(dA, h.data(), sz, cudaMemcpyHostToDevice));
    CKZ(cudaMemcpy(dB, h.data(), sz, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    zgemm_gdtq<T>(dA, n, dB, n, dC, n, n, n, n, 0, m3);   /* warm up */
    CKZ(cudaDeviceSynchronize());
    int reps = (n <= 512) ? 3 : 1;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; r++)
        zgemm_gdtq<T>(dA, n, dB, n, dC, n, n, n, n, 0, m3);
    cudaEventRecord(e1); CKZ(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
    double cflops = 8.0 * n * n * n / (ms * 1e-3) * 1e-9;
    printf("%6d  %-7s %3d %9.2f %10.2f %12.3f\n",
           n, gz<T>::name(), (int)gz<T>::bits, ms, cflops,
           cflops / 8.0 * gz<T>::nc * gz<T>::nc);
    fflush(stdout);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
}

template <class T> static void lu_one(int n, int b)
{
    zc<T> *dA; int *dipiv;
    size_t sz = sizeof(zc<T>) * (size_t)n * n;
    CKZ(cudaMalloc(&dA, sz)); CKZ(cudaMalloc(&dipiv, sizeof(int) * n));
    std::vector<zc<T> > h((size_t)n * n);
    for (size_t i = 0; i < h.size(); i++) {
        double r = 0.5 - (double)((i * 1103515245u + 12345u) % 1000) / 1000.0;
        double m = 0.5 - (double)((i * 69069u + 1u) % 1000) / 1000.0;
        size_t ii = i / n, jj = i % n;
        if (ii == jj) r += (double)n;              /* diagonally dominant */
        h[i].re = gz_set_d<T>(r);
        h[i].im = gz_set_d<T>(m);
    }
    CKZ(cudaMemcpy(dA, h.data(), sz, cudaMemcpyHostToDevice));
    float tp = 0, ts = 0;
    double t = zlu_gdtq<T>(dA, n, b, dipiv, &tp, &ts);
    CKZ(cudaDeviceSynchronize());
    double cflops = (8.0 / 3.0) * n * n * n / t * 1e-9;
    printf("%6d %4d  %-7s %3d %9.3f %9.3f %9.3f %10.2f\n",
           n, b, gz<T>::name(), (int)gz<T>::bits, t, tp * 1e-3, ts * 1e-3, cflops);
    fflush(stdout);
    cudaFree(dA); cudaFree(dipiv);
}

/* Tuned-vendor reference for the two hardware precisions.  The expansion
 * types have no cuBLAS kernel -- the tiled loop IS the implementation one
 * would write -- but float and double do, and a hand-written kernel measured
 * against cuBLAS would say more about the kernel than about the arithmetic.
 * cuBLAS is column-major, so row-major C = A*B is computed as C^T = B^T A^T
 * with the operands swapped; zc<float> is exactly a cuComplex. */
static void gemm_cublas(int n, int dbl)
{
    cublasHandle_t h; cublasCreate(&h);
    const size_t N = (size_t)n * n;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    int reps = (n <= 1024) ? 3 : 2;
    float ms = 0;
    if (dbl) {
        cuDoubleComplex *A, *B, *C;
        CKZ(cudaMalloc(&A, N * sizeof(*A))); CKZ(cudaMalloc(&B, N * sizeof(*B)));
        CKZ(cudaMalloc(&C, N * sizeof(*C)));
        CKZ(cudaMemset(A, 0, N * sizeof(*A))); CKZ(cudaMemset(B, 0, N * sizeof(*B)));
        cuDoubleComplex al = make_cuDoubleComplex(1, 0), be = make_cuDoubleComplex(0, 0);
        cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, B, n, A, n, &be, C, n);
        CKZ(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        for (int r = 0; r < reps; r++)
            cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, B, n, A, n, &be, C, n);
        cudaEventRecord(e1); CKZ(cudaEventSynchronize(e1));
        cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
        cudaFree(A); cudaFree(B); cudaFree(C);
    } else {
        cuComplex *A, *B, *C;
        CKZ(cudaMalloc(&A, N * sizeof(*A))); CKZ(cudaMalloc(&B, N * sizeof(*B)));
        CKZ(cudaMalloc(&C, N * sizeof(*C)));
        CKZ(cudaMemset(A, 0, N * sizeof(*A))); CKZ(cudaMemset(B, 0, N * sizeof(*B)));
        cuComplex al = make_cuComplex(1, 0), be = make_cuComplex(0, 0);
        cublasCgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, B, n, A, n, &be, C, n);
        CKZ(cudaDeviceSynchronize());
        cudaEventRecord(e0);
        for (int r = 0; r < reps; r++)
            cublasCgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, B, n, A, n, &be, C, n);
        cudaEventRecord(e1); CKZ(cudaEventSynchronize(e1));
        cudaEventElapsedTime(&ms, e0, e1); ms /= reps;
        cudaFree(A); cudaFree(B); cudaFree(C);
    }
    double cf = 8.0 * n * n * n / (ms * 1e-3) * 1e-9;
    printf("%6d  %-7s %3d %9.2f %10.2f %12.3f\n",
           n, dbl ? "zgemm" : "cgemm", dbl ? 53 : 24, ms, cf, cf / 8.0);
    fflush(stdout);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cublasDestroy(h);
}

#define FOR_ALL_TYPES(MACRO, ...) \
    MACRO<float>(__VA_ARGS__);     MACRO<gds_real>(__VA_ARGS__); \
    MACRO<gts_real>(__VA_ARGS__);  MACRO<gqs_real>(__VA_ARGS__); \
    MACRO<double>(__VA_ARGS__);    MACRO<gdd_real>(__VA_ARGS__); \
    MACRO<gtd_real>(__VA_ARGS__);  MACRO<gqd_real>(__VA_ARGS__)

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "check";
    GDDStart(0); GTDStart(0); GQDStart(0);
    GDSStart(0); GTSStart(0); GQSStart(0);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);

    if (strcmp(mode, "check") == 0) {
        int n = (argc > 2) ? atoi(argv[2]) : 64;
        int nfail = 0;
        printf("gdtq complex GEMM / LU checks (n = %d) on %s\n", n, prop.name);
        printf("# reference: MPC product of the inputs as each type holds them;\n"
               "# errors are normwise, in ulp of that type's significand\n");
        FOR_ALL_TYPES(check_one, n, nfail);
        printf("%s (%d failure%s)\n",
               nfail ? "FAILED" : "all gdtq complex checks passed",
               nfail, nfail == 1 ? "" : "s");
        return nfail ? 1 : 0;
    }

    long sizes[16];
    int ns = parse_list(argc > 2 ? argv[2] : "256,512,1024", sizes, 16);

    if (strcmp(mode, "gemm") == 0) {
        int m3 = (argc > 3) ? atoi(argv[3]) : 0;
        printf("# complex GEMM in gdtq arithmetic on %s\n", prop.name);
        printf("# C = A*B, square n, %s complex product\n",
               m3 ? "Karatsuba (3 real mults)" : "textbook (4 real mults)");
        printf("# 'Gcflop/s' counts 8n^3 complex-arithmetic flops; the last\n"
               "# column scales that by the component count squared, i.e. it is\n"
               "# roughly the machine flop rate the expansion arithmetic sustains\n\n");
        printf("# the last two rows of each block are cuBLAS Cgemm/Zgemm,\n"
               "# i.e. the vendor kernel for the two hardware precisions\n\n");
        printf("     n  type    bit      ms   Gcflop/s   ~Gflop/s(base)\n");
        for (int i = 0; i < ns; i++) {
            int n = (int)sizes[i];
            FOR_ALL_TYPES(gemm_one, n, m3);
            if (!m3) { gemm_cublas(n, 0); gemm_cublas(n, 1); }
            printf("\n");
        }
        return 0;
    }

    if (strcmp(mode, "lu") == 0) {
        int b = (argc > 3) ? atoi(argv[3]) : 64;
        printf("# complex blocked LU (partial pivoting) in gdtq arithmetic on %s\n",
               prop.name);
        printf("# panel = rank-1 updates, Schur update = the tiled complex GEMM\n\n");
        printf("     n    b  type    bit     total     panel     schur   Gcflop/s\n");
        for (int i = 0; i < ns; i++) {
            int n = (int)sizes[i];
            FOR_ALL_TYPES(lu_one, n, b);
            printf("\n");
        }
        return 0;
    }

    fprintf(stderr, "usage: %s check|gemm|lu ...\n", argv[0]);
    return 2;
}
