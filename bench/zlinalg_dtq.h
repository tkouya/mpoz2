/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* zlinalg_dtq.h -- complex GEMM and complex LU on the CPU in dtq's
 * multi-component arithmetic, across the whole precision ladder:
 *
 *     float   ds   ts   qs        (binary32 and 2/3/4-component float)
 *     double  dd   td   qd        (binary64 and 2/3/4-component double)
 *
 * This is the CPU counterpart of cuda/include/gdtq_zlinalg.cuh and uses the
 * same algorithms -- the same blocked GEMM and the same right-looking blocked
 * LU -- so that the two sides of the ladder can be compared directly.  It is
 * ordinary floating-point arithmetic in dtq's types: no Ozaki scheme II, no
 * integers, no CRT.  Its role in this project is to answer "what does the
 * straightforward implementation cost?" at every precision, which is what
 * decides whether the Ozaki-II machinery is worth its fixed overhead.
 *
 * On FMA contraction: dtq's two_prod uses __builtin_fma explicitly
 * (QD_FMS in qd_config.h), so it is immune to what broke the GPU side
 * (see gdtq_zlinalg.cuh).  The Makefile still compiles this with
 * -ffp-contract=off as insurance, since other error-free transformations in
 * the headers are written as plain expressions; bench_zdtq's `check' mode
 * measures every operation against MPC, so a regression would be visible.
 */
#ifndef ZLINALG_DTQ_H
#define ZLINALG_DTQ_H

#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <qd/dd_real.h>
#include <qd/td_real.h>
#include <qd/qd_real.h>
#include <qd/ds_real.h>
#include <qd/ts_real.h>
#include <qd/qs_real.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* --------------------------------------------------------------- traits */
/* nc components of type `base'; `bits' is the significand the type carries
 * (k components of a p-bit format hold about k*p bits) and is used only to
 * normalise measured errors into ulp. */
template <class T> struct dz;

template <> struct dz<float> {
    enum { nc = 1, bits = 24 };
    typedef float base;
    static const char *name() { return "float"; }
    static float zero() { return 0.0f; }
    static float from_d(double v) { return (float)v; }
    static double to_d(const float &x) { return (double)x; }
    static float comp(const float &x, int) { return x; }
    static void set_comp(float &x, int, float v) { x = v; }
};
template <> struct dz<double> {
    enum { nc = 1, bits = 53 };
    typedef double base;
    static const char *name() { return "double"; }
    static double zero() { return 0.0; }
    static double from_d(double v) { return v; }
    static double to_d(const double &x) { return x; }
    static double comp(const double &x, int) { return x; }
    static void set_comp(double &x, int, double v) { x = v; }
};

/* the six expansion types all expose their components as a public x[] */
#define DZ_EXPANSION(TYPE, NC, BASE, BITS, NAME)                              \
template <> struct dz<TYPE> {                                                 \
    enum { nc = NC, bits = BITS };                                            \
    typedef BASE base;                                                        \
    static const char *name() { return NAME; }                                \
    static TYPE zero() { TYPE r; for (int i = 0; i < NC; i++) r.x[i] = 0; return r; } \
    static TYPE from_d(double v) {                                            \
        TYPE r; double rest = v;                                              \
        for (int i = 0; i < NC; i++) {                                        \
            BASE t = (BASE)rest; r.x[i] = t; rest -= (double)t;               \
        }                                                                     \
        return r;                                                             \
    }                                                                         \
    static double to_d(const TYPE &x) {                                       \
        double s = 0;                                                         \
        for (int i = NC - 1; i >= 0; i--) s += (double)x.x[i];                \
        return s;                                                             \
    }                                                                         \
    static BASE comp(const TYPE &x, int i) { return x.x[i]; }                 \
    static void set_comp(TYPE &x, int i, BASE v) { x.x[i] = v; }              \
};
DZ_EXPANSION(ds_real, 2, float,  48,  "ds")
DZ_EXPANSION(ts_real, 3, float,  72,  "ts")
DZ_EXPANSION(qs_real, 4, float,  96,  "qs")
DZ_EXPANSION(dd_real, 2, double, 106, "dd")
DZ_EXPANSION(td_real, 3, double, 159, "td")
DZ_EXPANSION(qd_real, 4, double, 212, "qd")
#undef DZ_EXPANSION

template <class T> static inline T dz_neg(const T &x)
{
    T r = x;
    for (int i = 0; i < dz<T>::nc; i++)
        dz<T>::set_comp(r, i, -dz<T>::comp(x, i));
    return r;
}
/* the sign of an expansion is the sign of its leading component */
template <class T> static inline T dz_abs(const T &x)
{
    return (dz<T>::comp(x, 0) < (typename dz<T>::base)0) ? dz_neg(x) : x;
}

/* ------------------------------------------------------------- complex */
template <class T> struct zc { T re, im; };

template <class T> static inline zc<T> zc_zero()
{ zc<T> r; r.re = dz<T>::zero(); r.im = dz<T>::zero(); return r; }

template <class T> static inline zc<T> operator+(const zc<T> &a, const zc<T> &b)
{ zc<T> r; r.re = a.re + b.re; r.im = a.im + b.im; return r; }
template <class T> static inline zc<T> operator-(const zc<T> &a, const zc<T> &b)
{ zc<T> r; r.re = a.re - b.re; r.im = a.im - b.im; return r; }
/* textbook four-multiply complex product */
template <class T> static inline zc<T> operator*(const zc<T> &a, const zc<T> &b)
{
    zc<T> r;
    r.re = a.re * b.re - a.im * b.im;
    r.im = a.re * b.im + a.im * b.re;
    return r;
}
/* Karatsuba: three real multiplies, no componentwise bound [higham1992] */
template <class T> static inline zc<T> zmul3m(const zc<T> &a, const zc<T> &b)
{
    T t1 = a.re * b.re, t2 = a.im * b.im;
    T t3 = (a.re + a.im) * (b.re + b.im);
    zc<T> r;
    r.re = t1 - t2;
    r.im = t3 - t1 - t2;
    return r;
}
/* Smith's algorithm */
template <class T> static inline zc<T> operator/(const zc<T> &a, const zc<T> &b)
{
    zc<T> r;
    if (dz_abs(b.re) > dz_abs(b.im)) {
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
template <class T> static inline T zabs2(const zc<T> &a)
{ return a.re * a.re + a.im * a.im; }

static inline double dtq_wtime(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

/* ---------------------------------------------------------------- GEMM */
/* C(m,n) = A(m,k) B(k,n), or C -= A B when `sub'.  Row-major.  One row of A
 * is held against a block of NB columns of C, so B streams row-wise and each
 * element of A is reused NB times; for the wide types the arithmetic
 * dominates anyway and the blocking only has to avoid being silly. */
#ifndef ZDTQ_NB
#define ZDTQ_NB 8
#endif

template <class T>
static void zgemm_dtq(const zc<T> *A, size_t lda, const zc<T> *B, size_t ldb,
                      zc<T> *C, size_t ldc, size_t m, size_t n, size_t k,
                      int sub = 0, int m3 = 0)
{
#pragma omp parallel for schedule(static)
    for (long ii = 0; ii < (long)m; ii++) {
        const size_t i = (size_t)ii;
        for (size_t j0 = 0; j0 < n; j0 += ZDTQ_NB) {
            const size_t j1 = (j0 + ZDTQ_NB < n) ? j0 + ZDTQ_NB : n;
            zc<T> acc[ZDTQ_NB];
            for (size_t j = j0; j < j1; j++) acc[j - j0] = zc_zero<T>();
            for (size_t h = 0; h < k; h++) {
                const zc<T> a = A[i * lda + h];
                const zc<T> *br = B + h * ldb;
                for (size_t j = j0; j < j1; j++)
                    acc[j - j0] = acc[j - j0]
                                + (m3 ? zmul3m(a, br[j]) : a * br[j]);
            }
            for (size_t j = j0; j < j1; j++)
                C[i * ldc + j] = sub ? C[i * ldc + j] - acc[j - j0]
                                     : acc[j - j0];
        }
    }
}

/* ------------------------------------------------------------------ LU */
/* Blocked right-looking LU with partial pivoting on |a|^2, in place.  Same
 * structure as zlu_gdtq() on the GPU: the panel and the U12 elimination are
 * rank-1 updates, the Schur update is the blocked GEMM above. */
template <class T>
static double zlu_dtq(zc<T> *A, size_t n, size_t b, int *ipiv,
                      double *t_panel = 0, double *t_schur = 0)
{
    double tp = 0, ts = 0, t0, tall = dtq_wtime();
    if (b == 0 || b > n) b = n;
    for (size_t k0 = 0; k0 < n; k0 += b) {
        const size_t kb = (k0 + b <= n) ? b : (n - k0);
        const size_t r0 = k0 + kb;
        t0 = dtq_wtime();
        for (size_t k = k0; k < r0; k++) {
            size_t p = k;
            T best = zabs2(A[k * n + k]);
            for (size_t i = k + 1; i < n; i++) {
                T v = zabs2(A[i * n + k]);
                if (v > best) { best = v; p = i; }
            }
            ipiv[k] = (int)p;
            if (p != k) {
#pragma omp parallel for schedule(static)
                for (long j = 0; j < (long)n; j++) {
                    zc<T> t = A[k * n + (size_t)j];
                    A[k * n + (size_t)j] = A[p * n + (size_t)j];
                    A[p * n + (size_t)j] = t;
                }
            }
            if (k + 1 < n) {
                const zc<T> piv = A[k * n + k];
#pragma omp parallel for schedule(static)
                for (long i = (long)k + 1; i < (long)n; i++)
                    A[(size_t)i * n + k] = A[(size_t)i * n + k] / piv;
            }
            if (k + 1 < r0) {          /* rank-1 update inside the panel */
#pragma omp parallel for schedule(static)
                for (long i = (long)k + 1; i < (long)n; i++)
                    for (size_t j = k + 1; j < r0; j++)
                        A[(size_t)i * n + j] = A[(size_t)i * n + j]
                                             - A[(size_t)i * n + k] * A[k * n + j];
            }
        }
        /* U12 <- L11^{-1} A12, as the same sequence of rank-1 updates */
        if (r0 < n)
            for (size_t k = k0; k + 1 < r0; k++)
#pragma omp parallel for schedule(static)
                for (long i = (long)k + 1; i < (long)r0; i++)
                    for (size_t j = r0; j < n; j++)
                        A[(size_t)i * n + j] = A[(size_t)i * n + j]
                                             - A[(size_t)i * n + k] * A[k * n + j];
        tp += dtq_wtime() - t0;

        if (r0 >= n) break;
        t0 = dtq_wtime();
        zgemm_dtq<T>(A + r0 * n + k0, n, A + k0 * n + r0, n,
                     A + r0 * n + r0, n, n - r0, n - r0, kb, /*sub=*/1);
        ts += dtq_wtime() - t0;
    }
    if (t_panel) *t_panel = tp;
    if (t_schur) *t_schur = ts;
    return dtq_wtime() - tall;
}

template <class T>
static void zlu_solve_dtq(const zc<T> *LU, const int *ipiv, zc<T> *x, size_t n)
{
    for (size_t k = 0; k < n; k++) {
        size_t p = (size_t)ipiv[k];
        if (p != k) { zc<T> t = x[k]; x[k] = x[p]; x[p] = t; }
    }
    for (size_t j = 0; j + 1 < n; j++)
        for (size_t i = j + 1; i < n; i++)
            x[i] = x[i] - LU[i * n + j] * x[j];
    for (size_t jj = n; jj-- > 0; ) {
        x[jj] = x[jj] / LU[jj * n + jj];
        for (size_t i = 0; i < jj; i++)
            x[i] = x[i] - LU[i * n + jj] * x[jj];
    }
}

#endif /* ZLINALG_DTQ_H */
