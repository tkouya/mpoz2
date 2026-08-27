/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_lu.c -- blocked right-looking LU decomposition (partial pivoting)
 * for the asia27 Lotkin-matrix benchmark (doc/asia27_ja.tex).
 *
 * The panel factorization, row-swap propagation (laswp) and U12 forward
 * elimination are ordinary directly-rounded MPFR arithmetic (O(n^2 b)
 * work); the O(n^3)-dominant Schur update A22 -= L21*U12 is pluggable:
 *   OZ2_LU_SCHUR_NAIVE : plain OpenMP-parallel MPFR triple loop
 *                        ("full OpenMP MPFR LU" baseline)
 *   OZ2_LU_SCHUR_OZAKI : oz2_gemm() (Ozaki-II: exact accumulate, 1 rounding)
 * Both variants share the exact same panel/pivot code, so a benchmark
 * that swaps only this flag isolates the Schur-update method as the sole
 * difference (fair comparison).
 */
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <mpfr.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2.h"

static void schur_naive(size_t m, size_t n, size_t k,
                        mpfr_t *A, size_t lda, mpfr_t *B, size_t ldb,
                        mpfr_t *C, size_t ldc)
{
    unsigned prec = (unsigned)mpfr_get_prec(C[0]);
    #pragma omp parallel
    {
        mpfr_t t; mpfr_init2(t, prec + 64);
        #pragma omp for schedule(dynamic,1)
        for (long ii = 0; ii < (long)m; ii++) {
            size_t i = (size_t)ii;
            for (size_t j = 0; j < n; j++) {
                for (size_t h = 0; h < k; h++) {
                    mpfr_mul(t, A[i*lda+h], B[h*ldb+j], MPFR_RNDN);
                    mpfr_sub(C[i*ldc+j], C[i*ldc+j], t, MPFR_RNDN);
                }
            }
        }
        mpfr_clear(t);
    }
}

/* ctx: reused across all panels (built once for K=b, the max panel width;
 * oz2_gemm_ctx() takes the actual K per call, so a context sized for the
 * largest K also serves smaller/last-panel K). Avoids rebuilding the
 * modulus/CRT tables on every Schur update, which otherwise dominates at
 * small-to-moderate n (cf. doc/oz2_gemm_lib_report.tex crossover findings). */
static int schur_ozaki(size_t m, size_t n, size_t k,
                       mpfr_t *A, size_t lda, mpfr_t *B, size_t ldb,
                       mpfr_t *C, size_t ldc, oz2_ctx *ctx, const oz2_opts *opts)
{
    unsigned prec = (unsigned)mpfr_get_prec(C[0]);
    mpfr_t *U = malloc(m * n * sizeof(mpfr_t));
    if (!U) return -1;
    for (size_t e = 0; e < m * n; e++) mpfr_init2(U[e], prec);
    int rc = oz2_gemm_ctx(ctx, m, n, k, A, lda, B, ldb, U, n, opts);
    if (rc == 0)
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++)
                mpfr_sub(C[i*ldc+j], C[i*ldc+j], U[i*n+j], MPFR_RNDN);
    for (size_t e = 0; e < m * n; e++) mpfr_clear(U[e]);
    free(U);
    return rc;
}

static double now_s(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int oz2_lu(size_t n, mpfr_t *A, size_t lda, int *ipiv, size_t b,
          oz2_lu_schur schur, const oz2_opts *opts)
{
    return oz2_lu_timed(n, A, lda, ipiv, b, schur, opts, NULL, NULL);
}

int oz2_lu_timed(size_t n, mpfr_t *A, size_t lda, int *ipiv, size_t b,
                 oz2_lu_schur schur, const oz2_opts *opts,
                 double *t_panel_out, double *t_schur_out)
{
    double t_panel = 0.0, t_schur = 0.0, t0;
    if (b == 0 || b > n) b = n;
    unsigned prec = (unsigned)mpfr_get_prec(A[0]);
    mpfr_t t, best; mpfr_init2(t, prec + 64); mpfr_init2(best, prec);

    oz2_ctx *ctx = NULL;
    if (schur == OZ2_LU_SCHUR_OZAKI && n > b) {
        oz2_opts def; if (!opts) { oz2_opts_default(&def); opts = &def; }
        unsigned tb = opts->t_bits;
        if (tb == 0) {
            unsigned g = opts->guard_bits ? opts->guard_bits : 16;
            tb = prec + g + (unsigned)ceil(log2((double)b));
        }
        /* The Schur updates are (n-b) x (n-b) x b, so the slice heuristic
         * is fed those dimensions rather than the panel width alone.     */
        ctx = oz2_ctx_new_opts(n - b, n - b, b, tb, opts);
        if (!ctx) { mpfr_clear(t); mpfr_clear(best); return -4; }
    }

    for (size_t k0 = 0; k0 < n; k0 += b) {
        size_t kb = (k0 + b <= n) ? b : (n - k0);
        size_t r0 = k0 + kb;
        t0 = now_s();

        /* ---- panel factorization, columns [k0,r0), partial pivoting ---- */
        for (size_t k = k0; k < r0; k++) {
            size_t piv = k;
            mpfr_set(best, A[k*lda+k], MPFR_RNDN);
            for (size_t i = k + 1; i < n; i++)
                if (mpfr_cmpabs(A[i*lda+k], best) > 0) { mpfr_set(best, A[i*lda+k], MPFR_RNDN); piv = i; }
            ipiv[k] = (int)piv;
            if (piv != k)
                for (size_t j = k0; j < r0; j++) mpfr_swap(A[k*lda+j], A[piv*lda+j]);
            if (mpfr_zero_p(A[k*lda+k])) { mpfr_clear(t); mpfr_clear(best); if (ctx) oz2_ctx_free(ctx); return -1; }
            if (k < n - 1) {
                #pragma omp parallel for schedule(static)
                for (long ii = (long)(k + 1); ii < (long)n; ii++)
                    mpfr_div(A[(size_t)ii*lda+k], A[(size_t)ii*lda+k], A[k*lda+k], MPFR_RNDN);
            }
            if (k + 1 < r0) {
                #pragma omp parallel
                {
                    mpfr_t tt; mpfr_init2(tt, prec + 8);
                    #pragma omp for schedule(static)
                    for (long ii = (long)(k + 1); ii < (long)n; ii++) {
                        size_t i = (size_t)ii;
                        for (size_t j = k + 1; j < r0; j++) {
                            mpfr_mul(tt, A[i*lda+k], A[k*lda+j], MPFR_RNDN);
                            mpfr_sub(A[i*lda+j], A[i*lda+j], tt, MPFR_RNDN);
                        }
                    }
                    mpfr_clear(tt);
                }
            }
        }
        /* ---- laswp: propagate panel row swaps to columns outside it ---- */
        for (size_t k = k0; k < r0; k++) {
            size_t piv = (size_t)ipiv[k];
            if (piv == k) continue;
            for (size_t j = 0; j < k0; j++) mpfr_swap(A[k*lda+j], A[piv*lda+j]);
            for (size_t j = r0; j < n; j++) mpfr_swap(A[k*lda+j], A[piv*lda+j]);
        }
        /* ---- U12 forward elimination, rows [k0,r0) x cols [r0,n) ---- */
        if (r0 < n)
            for (size_t k = k0; k + 1 < r0; k++) {
                #pragma omp parallel
                {
                    mpfr_t tt; mpfr_init2(tt, prec + 8);
                    #pragma omp for schedule(static)
                    for (long ii = (long)(k + 1); ii < (long)r0; ii++) {
                        size_t i = (size_t)ii;
                        for (size_t j = r0; j < n; j++) {
                            mpfr_mul(tt, A[i*lda+k], A[k*lda+j], MPFR_RNDN);
                            mpfr_sub(A[i*lda+j], A[i*lda+j], tt, MPFR_RNDN);
                        }
                    }
                    mpfr_clear(tt);
                }
            }
        t_panel += now_s() - t0;
        /* ---- Schur update A22 -= L21 * U12 ---- */
        if (r0 < n) {
            size_t m = n - r0;
            mpfr_t *L21 = A + r0*lda + k0;
            mpfr_t *U12 = A + k0*lda + r0;
            mpfr_t *A22 = A + r0*lda + r0;
            t0 = now_s();
            int rc = (schur == OZ2_LU_SCHUR_OZAKI)
                     ? schur_ozaki(m, m, kb, L21, lda, U12, lda, A22, lda, ctx, opts)
                     : (schur_naive(m, m, kb, L21, lda, U12, lda, A22, lda), 0);
            t_schur += now_s() - t0;
            if (rc != 0) { mpfr_clear(t); mpfr_clear(best); if (ctx) oz2_ctx_free(ctx); return rc; }
        }
    }
    mpfr_clear(t); mpfr_clear(best);
    if (ctx) oz2_ctx_free(ctx);
    if (t_panel_out) *t_panel_out = t_panel;
    if (t_schur_out) *t_schur_out = t_schur;
    return 0;
}

void oz2_lu_solve(size_t n, const mpfr_t *LU, size_t ld, const int *ipiv, mpfr_t *x)
{
    for (size_t k = 0; k < n; k++) {
        size_t p = (size_t)ipiv[k];
        if (p != k) mpfr_swap(x[k], x[p]);
    }
    unsigned prec = (unsigned)mpfr_get_prec(x[0]);
    mpfr_t t; mpfr_init2(t, prec + 64);
    for (size_t i = 1; i < n; i++)
        for (size_t j = 0; j < i; j++) {
            mpfr_mul(t, LU[i*ld+j], x[j], MPFR_RNDN);
            mpfr_sub(x[i], x[i], t, MPFR_RNDN);
        }
    for (long ii = (long)n - 1; ii >= 0; ii--) {
        size_t i = (size_t)ii;
        for (size_t j = i + 1; j < n; j++) {
            mpfr_mul(t, LU[i*ld+j], x[j], MPFR_RNDN);
            mpfr_sub(x[i], x[i], t, MPFR_RNDN);
        }
        mpfr_div(x[i], x[i], LU[i*ld+i], MPFR_RNDN);
    }
    mpfr_clear(t);
}
