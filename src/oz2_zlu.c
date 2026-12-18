/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zlu.c -- blocked right-looking complex LU with partial pivoting.
 *
 * The structure mirrors src/oz2_lu.c exactly, so that swapping only the
 * `schur` / `mth` flags isolates the Schur-update engine as the single
 * difference between two runs:
 *
 *   panel factorisation, laswp, U12 forward elimination   -- plain MPC
 *   A22 <- A22 - L21 U12                                  -- pluggable
 *
 * The pivot search compares |a|^2 = re^2 + im^2 rather than |a|, which is
 * monotone-equivalent and avoids a square root per candidate.
 */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_complex.h"

static double zlu_now(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* |z|^2 into r (working precision of r) */
static inline void znorm2(mpfr_ptr r, mpc_srcptr z, mpfr_ptr tmp)
{
    mpfr_sqr(r, mpc_realref(z), MPFR_RNDN);
    mpfr_sqr(tmp, mpc_imagref(z), MPFR_RNDN);
    mpfr_add(r, r, tmp, MPFR_RNDN);
}

static void zschur_naive(size_t m, size_t n, size_t k,
                         mpc_t *A, size_t lda, mpc_t *B, size_t ldb,
                         mpc_t *C, size_t ldc)
{
    mpfr_prec_t prec = mpfr_get_prec(mpc_realref(C[0]));
#pragma omp parallel
    {
        mpc_t t; mpc_init2(t, prec + 64);
#pragma omp for schedule(dynamic, 1)
        for (long ii = 0; ii < (long)m; ii++) {
            size_t i = (size_t)ii;
            for (size_t j = 0; j < n; j++)
                for (size_t h = 0; h < k; h++) {
                    mpc_mul(t, A[i * lda + h], B[h * ldb + j], MPC_RNDNN);
                    mpc_sub(C[i * ldc + j], C[i * ldc + j], t, MPC_RNDNN);
                }
        }
        mpc_clear(t);
    }
}

static void zprof_add(oz2_zprof *a, const oz2_zprof *b)
{
    if (!a) return;
    a->t_split += b->t_split; a->t_res += b->t_res; a->t_gemm += b->t_gemm;
    a->t_red += b->t_red;     a->t_crt += b->t_crt; a->t_total += b->t_total;
    a->gemm_ops += b->gemm_ops; a->planes += b->planes;
}

int oz2_zlu(size_t n, mpc_t *A, size_t lda, int *ipiv, size_t b,
            oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts)
{
    return oz2_zlu_timed(n, A, lda, ipiv, b, schur, mth, opts, NULL, NULL, NULL);
}

int oz2_zlu_timed(size_t n, mpc_t *A, size_t lda, int *ipiv, size_t b,
                  oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts,
                  double *t_panel_out, double *t_schur_out, oz2_zprof *acc)
{
    double t_panel = 0.0, t_schur = 0.0, t0;
    if (b == 0 || b > n) b = n;
    const mpfr_prec_t prec = mpfr_get_prec(mpc_realref(A[0]));
    mpfr_t best, cur, tmp;
    mpfr_init2(best, prec + 8); mpfr_init2(cur, prec + 8); mpfr_init2(tmp, prec + 8);

    oz2_opts def; if (!opts) { oz2_opts_default(&def); def.backend = OZ2_FP64; opts = &def; }

    oz2_zctx *zc = NULL;
    mpc_t *U = NULL;                       /* Schur scratch, allocated once */
    int rc = 0;

    if (schur == OZ2_LU_SCHUR_OZAKI && n > b) {
        unsigned tb = opts->t_bits;
        if (tb == 0) {
            unsigned g = opts->guard_bits ? opts->guard_bits : 16;
            tb = (unsigned)prec + g + (unsigned)ceil(log2((double)b));
        }
        zc = oz2_zctx_new_opts(n - b, n - b, b, tb, opts, mth);
        if (!zc) { rc = -4; goto out; }
        size_t mx = n - b;
        U = (mpc_t *)malloc(mx * mx * sizeof(mpc_t));
        if (!U) { rc = -1; goto out; }
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(mx * mx); e++) mpc_init2(U[e], prec);
    }

    for (size_t k0 = 0; k0 < n; k0 += b) {
        size_t kb = (k0 + b <= n) ? b : (n - k0);
        size_t r0 = k0 + kb;
        t0 = zlu_now();

        /* ---- panel factorisation, columns [k0,r0), partial pivoting ----- */
        for (size_t k = k0; k < r0; k++) {
            size_t piv = k;
            znorm2(best, A[k * lda + k], tmp);
            for (size_t i = k + 1; i < n; i++) {
                znorm2(cur, A[i * lda + k], tmp);
                if (mpfr_cmp(cur, best) > 0) { mpfr_set(best, cur, MPFR_RNDN); piv = i; }
            }
            ipiv[k] = (int)piv;
            if (piv != k)
                for (size_t j = k0; j < r0; j++) mpc_swap(A[k * lda + j], A[piv * lda + j]);
            if (mpfr_zero_p(mpc_realref(A[k * lda + k])) &&
                mpfr_zero_p(mpc_imagref(A[k * lda + k]))) { rc = -1; goto out; }
            if (k < n - 1) {
#pragma omp parallel for schedule(static)
                for (long ii = (long)(k + 1); ii < (long)n; ii++)
                    mpc_div(A[(size_t)ii * lda + k], A[(size_t)ii * lda + k],
                            A[k * lda + k], MPC_RNDNN);
            }
            if (k + 1 < r0) {
#pragma omp parallel
                {
                    mpc_t tt; mpc_init2(tt, prec + 8);
#pragma omp for schedule(static)
                    for (long ii = (long)(k + 1); ii < (long)n; ii++) {
                        size_t i = (size_t)ii;
                        for (size_t j = k + 1; j < r0; j++) {
                            mpc_mul(tt, A[i * lda + k], A[k * lda + j], MPC_RNDNN);
                            mpc_sub(A[i * lda + j], A[i * lda + j], tt, MPC_RNDNN);
                        }
                    }
                    mpc_clear(tt);
                }
            }
        }
        /* ---- laswp: propagate panel row swaps to the other columns ------ */
        for (size_t k = k0; k < r0; k++) {
            size_t piv = (size_t)ipiv[k];
            if (piv == k) continue;
            for (size_t j = 0; j < k0; j++) mpc_swap(A[k * lda + j], A[piv * lda + j]);
            for (size_t j = r0; j < n; j++) mpc_swap(A[k * lda + j], A[piv * lda + j]);
        }
        /* ---- U12 forward elimination, rows [k0,r0) x cols [r0,n) -------- */
        if (r0 < n)
            for (size_t k = k0; k + 1 < r0; k++) {
#pragma omp parallel
                {
                    mpc_t tt; mpc_init2(tt, prec + 8);
#pragma omp for schedule(static)
                    for (long ii = (long)(k + 1); ii < (long)r0; ii++) {
                        size_t i = (size_t)ii;
                        for (size_t j = r0; j < n; j++) {
                            mpc_mul(tt, A[i * lda + k], A[k * lda + j], MPC_RNDNN);
                            mpc_sub(A[i * lda + j], A[i * lda + j], tt, MPC_RNDNN);
                        }
                    }
                    mpc_clear(tt);
                }
            }
        t_panel += zlu_now() - t0;

        /* ---- Schur update A22 -= L21 * U12 ------------------------------ */
        if (r0 < n) {
            size_t m = n - r0;
            mpc_t *L21 = A + r0 * lda + k0;
            mpc_t *U12 = A + k0 * lda + r0;
            mpc_t *A22 = A + r0 * lda + r0;
            t0 = zlu_now();
            if (schur == OZ2_LU_SCHUR_OZAKI) {
                oz2_zprof pr;
                rc = oz2_zgemm_ctx_prof(zc, m, m, kb, L21, lda, U12, lda, U, m,
                                        opts, &pr);
                zprof_add(acc, &pr);
                if (rc == 0) {
#pragma omp parallel for schedule(static)
                    for (long i = 0; i < (long)m; i++)
                        for (size_t j = 0; j < m; j++)
                            mpc_sub(A22[(size_t)i * lda + j], A22[(size_t)i * lda + j],
                                    U[(size_t)i * m + j], MPC_RNDNN);
                }
            } else {
                zschur_naive(m, m, kb, L21, lda, U12, lda, A22, lda);
            }
            t_schur += zlu_now() - t0;
            if (rc != 0) goto out;
        }
    }

out:
    mpfr_clear(best); mpfr_clear(cur); mpfr_clear(tmp);
    if (U) {
        size_t mx = n - b;
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(mx * mx); e++) mpc_clear(U[e]);
        free(U);
    }
    if (zc) oz2_zctx_free(zc);
    if (t_panel_out) *t_panel_out = t_panel;
    if (t_schur_out) *t_schur_out = t_schur;
    return rc;
}

void oz2_zlu_solve(size_t n, const mpc_t *LU, size_t ld, const int *ipiv, mpc_t *x)
{
    for (size_t k = 0; k < n; k++) {
        size_t p = (size_t)ipiv[k];
        if (p != k) mpc_swap(x[k], x[p]);
    }
    mpfr_prec_t prec = mpfr_get_prec(mpc_realref(x[0]));
    mpc_t t; mpc_init2(t, prec + 64);
    for (size_t i = 1; i < n; i++)
        for (size_t j = 0; j < i; j++) {
            mpc_mul(t, LU[i * ld + j], x[j], MPC_RNDNN);
            mpc_sub(x[i], x[i], t, MPC_RNDNN);
        }
    for (long ii = (long)n - 1; ii >= 0; ii--) {
        size_t i = (size_t)ii;
        for (size_t j = i + 1; j < n; j++) {
            mpc_mul(t, LU[i * ld + j], x[j], MPC_RNDNN);
            mpc_sub(x[i], x[i], t, MPC_RNDNN);
        }
        mpc_div(x[i], x[i], LU[i * ld + i], MPC_RNDNN);
    }
    mpc_clear(t);
}
