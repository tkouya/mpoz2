/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zpotrf.c -- blocked lower Cholesky A = L L^H for Hermitian positive
 * definite complex matrices.
 *
 * Structurally this mirrors src/oz2_zlu.c, with one important difference:
 * the Schur update here is A22 <- A22 - L21 L21^H, a *Hermitian* rank-k
 * update rather than a general product.  That is precisely the case in which
 * the 2M method needs only one real GEMM per modulus (see src/oz2_zherk.c),
 * so Cholesky is the operation where 2M is worth the most -- a factor of two
 * over the best 3M/4M formulation rather than the factor 1.5 of GEMM.
 *
 * No pivoting: for an HPD matrix the diagonal is already the maximum of its
 * column in modulus, so Cholesky is unconditionally backward stable and
 * LAPACK's zpotrf does not pivot either.  The diagonal entries of L are real
 * and positive by construction, and the code enforces that (the imaginary
 * part of a diagonal entry of an HPD matrix is zero in exact arithmetic).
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

static double zp_now(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* C <- C - A A^H, plain MPC, lower triangle only (C is Hermitian) */
static void zherk_naive(size_t n, size_t k, mpc_t *A, size_t lda,
                        mpc_t *C, size_t ldc)
{
    mpfr_prec_t prec = mpfr_get_prec(mpc_realref(C[0]));
#pragma omp parallel
    {
        mpc_t t, cj;
        mpc_init2(t, prec + 64); mpc_init2(cj, prec + 64);
#pragma omp for schedule(dynamic, 1)
        for (long ii = 0; ii < (long)n; ii++) {
            size_t i = (size_t)ii;
            for (size_t j = 0; j <= i; j++)
                for (size_t q = 0; q < k; q++) {
                    mpc_conj(cj, A[j * lda + q], MPC_RNDNN);
                    mpc_mul(t, A[i * lda + q], cj, MPC_RNDNN);
                    mpc_sub(C[i * ldc + j], C[i * ldc + j], t, MPC_RNDNN);
                }
        }
        mpc_clear(t); mpc_clear(cj);
    }
}

static void zprof_add(oz2_zprof *a, const oz2_zprof *b)
{
    if (!a) return;
    a->t_split += b->t_split; a->t_res += b->t_res; a->t_gemm += b->t_gemm;
    a->t_red += b->t_red;     a->t_crt += b->t_crt; a->t_total += b->t_total;
    a->gemm_ops += b->gemm_ops; a->planes += b->planes;
}

int oz2_zpotrf(size_t n, mpc_t *A, size_t lda, size_t b,
               oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts)
{
    return oz2_zpotrf_timed(n, A, lda, b, schur, mth, opts, NULL, NULL, NULL);
}

int oz2_zpotrf_timed(size_t n, mpc_t *A, size_t lda, size_t b,
                     oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts,
                     double *t_panel_out, double *t_schur_out, oz2_zprof *acc)
{
    double t_panel = 0.0, t_schur = 0.0, t0;
    if (b == 0 || b > n) b = n;
    const mpfr_prec_t prec = mpfr_get_prec(mpc_realref(A[0]));
    mpfr_t d;
    mpfr_init2(d, prec + 8);

    oz2_opts def; if (!opts) { oz2_opts_default(&def); def.backend = OZ2_FP64; opts = &def; }

    oz2_zctx *zc = NULL;
    mpc_t *W = NULL;                        /* HERK scratch, allocated once */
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
        W = (mpc_t *)malloc(mx * mx * sizeof(mpc_t));
        if (!W) { rc = -1; goto out; }
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(mx * mx); e++) mpc_init2(W[e], prec);
    }

    for (size_t k0 = 0; k0 < n; k0 += b) {
        size_t kb = (k0 + b <= n) ? b : (n - k0);
        size_t r0 = k0 + kb;
        t0 = zp_now();

        /* ---- unblocked right-looking Cholesky of the panel -------------- */
        for (size_t k = k0; k < r0; k++) {
            mpc_ptr akk = A[k * lda + k];
            if (mpfr_sgn(mpc_realref(akk)) <= 0) { rc = -(int)k - 1; goto out; }
            mpfr_sqrt(d, mpc_realref(akk), MPFR_RNDN);
            mpfr_set(mpc_realref(akk), d, MPFR_RNDN);
            mpfr_set_zero(mpc_imagref(akk), 1);      /* L is real on the diagonal */

            if (k + 1 < n) {
#pragma omp parallel for schedule(static)
                for (long ii = (long)(k + 1); ii < (long)n; ii++)
                    mpc_div_fr(A[(size_t)ii * lda + k], A[(size_t)ii * lda + k],
                               d, MPC_RNDNN);
            }
            /* trailing panel columns, lower triangle */
            if (k + 1 < r0) {
#pragma omp parallel
                {
                    mpc_t tt, cj;
                    mpc_init2(tt, prec + 8); mpc_init2(cj, prec + 8);
#pragma omp for schedule(static)
                    for (long ii = (long)(k + 1); ii < (long)n; ii++) {
                        size_t i = (size_t)ii;
                        size_t jmax = (i + 1 < r0) ? i + 1 : r0;
                        for (size_t j = k + 1; j < jmax; j++) {
                            mpc_conj(cj, A[j * lda + k], MPC_RNDNN);
                            mpc_mul(tt, A[i * lda + k], cj, MPC_RNDNN);
                            mpc_sub(A[i * lda + j], A[i * lda + j], tt, MPC_RNDNN);
                        }
                    }
                    mpc_clear(tt); mpc_clear(cj);
                }
            }
        }
        t_panel += zp_now() - t0;

        /* ---- Schur update A22 <- A22 - L21 L21^H ------------------------ */
        if (r0 < n) {
            size_t m = n - r0;
            mpc_t *L21 = A + r0 * lda + k0;
            mpc_t *A22 = A + r0 * lda + r0;
            t0 = zp_now();
            if (schur == OZ2_LU_SCHUR_OZAKI) {
                oz2_zprof pr;
                rc = oz2_zherk_ctx_prof(zc, m, kb, L21, lda, W, m, opts, &pr);
                zprof_add(acc, &pr);
                if (rc == 0) {
#pragma omp parallel for schedule(static)
                    for (long i = 0; i < (long)m; i++)
                        for (size_t j = 0; j <= (size_t)i; j++)
                            mpc_sub(A22[(size_t)i * lda + j], A22[(size_t)i * lda + j],
                                    W[(size_t)i * m + j], MPC_RNDNN);
                }
            } else {
                zherk_naive(m, kb, L21, lda, A22, lda);
            }
            t_schur += zp_now() - t0;
            if (rc != 0) goto out;
        }
    }

out:
    mpfr_clear(d);
    if (W) {
        size_t mx = n - b;
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(mx * mx); e++) mpc_clear(W[e]);
        free(W);
    }
    if (zc) oz2_zctx_free(zc);
    if (t_panel_out) *t_panel_out = t_panel;
    if (t_schur_out) *t_schur_out = t_schur;
    return rc;
}

void oz2_zpotrf_solve(size_t n, const mpc_t *L, size_t ld, mpc_t *x)
{
    mpfr_prec_t prec = mpfr_get_prec(mpc_realref(x[0]));
    mpc_t t, cj; mpc_init2(t, prec + 64); mpc_init2(cj, prec + 64);

    /* L y = b */
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < i; j++) {
            mpc_mul(t, L[i * ld + j], x[j], MPC_RNDNN);
            mpc_sub(x[i], x[i], t, MPC_RNDNN);
        }
        mpc_div_fr(x[i], x[i], mpc_realref(L[i * ld + i]), MPC_RNDNN);
    }
    /* L^H x = y :  (L^H)_{ij} = conj(L_{ji}) */
    for (long ii = (long)n - 1; ii >= 0; ii--) {
        size_t i = (size_t)ii;
        for (size_t j = i + 1; j < n; j++) {
            mpc_conj(cj, L[j * ld + i], MPC_RNDNN);
            mpc_mul(t, cj, x[j], MPC_RNDNN);
            mpc_sub(x[i], x[i], t, MPC_RNDNN);
        }
        mpc_div_fr(x[i], x[i], mpc_realref(L[i * ld + i]), MPC_RNDNN);
    }
    mpc_clear(t); mpc_clear(cj);
}

/* =========================================================================
 * oz2_zpotrf2 -- Cholesky whose panel is also made of Ozaki-II products.
 *
 * oz2_zpotrf() factors each b-wide panel by unblocked right-looking updates
 * over the whole (n-k0) x b column block: O(n^2 b) scalar MPC work in total,
 * which dominates once the HERK Schur update runs on Ozaki II.  Here, as in
 * the LU2 panel of oz2_zlu2(), only the b x b diagonal block is factored in
 * MPC; then
 *     L11^{-1}           by column-parallel forward substitution (MPC),
 *     L21 = A21 L11^{-H}  by one Ozaki-II ZGEMM (m x b x b).
 * Cholesky needs no pivoting, so LU2's pivot prediction and verification
 * have no counterpart.  With an outer width B (a multiple of b, 0 => B = b)
 * the panels inside an outer block are updated left-looking by one ZGEMM
 * each (inner dimension < B), and the trailing HERK runs once per outer block
 * with inner dimension B, so its O(n^2 L) reduction/CRT is paid n/B times.
 * ========================================================================= */

static mpc_t *zp_alloc(size_t cnt, mpfr_prec_t p)
{
    mpc_t *v = (mpc_t *)malloc((cnt ? cnt : 1) * sizeof(mpc_t));
    if (!v) return NULL;
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)cnt; e++) mpc_init2(v[e], p);
    return v;
}
static void zp_free(mpc_t *v, size_t cnt)
{
    if (!v) return;
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)cnt; e++) mpc_clear(v[e]);
    free(v);
}

/* unblocked Cholesky of the kb x kb diagonal block D (lower), in place */
static int zp_chol_diag(size_t kb, mpc_t *D, size_t ld, mpfr_prec_t prec)
{
    mpfr_t d; mpfr_init2(d, prec + 8);
    int rc = 0;
    for (size_t k = 0; k < kb; k++) {
        mpc_ptr akk = D[k * ld + k];
        if (mpfr_sgn(mpc_realref(akk)) <= 0) { rc = -(int)k - 1; break; }
        mpfr_sqrt(d, mpc_realref(akk), MPFR_RNDN);
        mpfr_set(mpc_realref(akk), d, MPFR_RNDN);
        mpfr_set_zero(mpc_imagref(akk), 1);
        for (size_t i = k + 1; i < kb; i++)
            mpc_div_fr(D[i * ld + k], D[i * ld + k], d, MPC_RNDNN);
        if (k + 1 < kb) {
#pragma omp parallel
            {
                mpc_t tt, cj;
                mpc_init2(tt, prec + 8); mpc_init2(cj, prec + 8);
#pragma omp for schedule(static)
                for (long ii = (long)(k + 1); ii < (long)kb; ii++) {
                    size_t i = (size_t)ii;
                    for (size_t j = k + 1; j <= i; j++) {
                        mpc_conj(cj, D[j * ld + k], MPC_RNDNN);
                        mpc_mul(tt, D[i * ld + k], cj, MPC_RNDNN);
                        mpc_sub(D[i * ld + j], D[i * ld + j], tt, MPC_RNDNN);
                    }
                }
                mpc_clear(tt); mpc_clear(cj);
            }
        }
    }
    mpfr_clear(d);
    return rc;
}

/* X = (L11^{-1})^H  (kb x kb, upper), L11 lower with real diagonal.
 * Column j of L11^{-1} is independent of the others: parallel over j. */
static void zp_inv_herm(size_t kb, const mpc_t *L, size_t ld, mpc_t *X,
                        mpfr_prec_t wp)
{
#pragma omp parallel
    {
        mpc_t s, t, *col = (mpc_t *)malloc(kb * sizeof(mpc_t));
        mpc_init2(s, wp); mpc_init2(t, wp);
        for (size_t i = 0; i < kb; i++) mpc_init2(col[i], wp);
#pragma omp for schedule(dynamic, 1)
        for (long jj = 0; jj < (long)kb; jj++) {
            size_t j = (size_t)jj;
            mpc_set_ui(col[j], 1, MPC_RNDNN);
            mpc_div_fr(col[j], col[j], mpc_realref(L[j * ld + j]), MPC_RNDNN);
            for (size_t i = j + 1; i < kb; i++) {
                mpc_set_ui(s, 0, MPC_RNDNN);
                for (size_t k = j; k < i; k++) {
                    mpc_mul(t, L[i * ld + k], col[k], MPC_RNDNN);
                    mpc_add(s, s, t, MPC_RNDNN);
                }
                mpc_neg(s, s, MPC_RNDNN);
                mpc_div_fr(col[i], s, mpc_realref(L[i * ld + i]), MPC_RNDNN);
            }
            /* X[j][i] = conj(Linv[i][j]) for i >= j; zero below */
            for (size_t i = 0; i < kb; i++) {
                if (i < j) mpc_set_ui(X[j * kb + i], 0, MPC_RNDNN);
                else       mpc_conj(X[j * kb + i], col[i], MPC_RNDNN);
            }
        }
        for (size_t i = 0; i < kb; i++) mpc_clear(col[i]);
        free(col); mpc_clear(s); mpc_clear(t);
    }
}

static unsigned zp_tbits(const oz2_opts *o, mpfr_prec_t prec, size_t K)
{
    if (o->t_bits) return o->t_bits;
    unsigned g = o->guard_bits ? o->guard_bits : 16;
    return (unsigned)prec + g + (unsigned)ceil(log2((double)(K > 1 ? K : 2)));
}

int oz2_zpotrf2_timed(size_t n, mpc_t *A, size_t lda, size_t b, size_t B,
                      oz2_zmethod mth, const oz2_opts *opts,
                      oz2_zpotrf2_stats *st, oz2_zprof *acc)
{
    oz2_zpotrf2_stats S; memset(&S, 0, sizeof S);
    if (b == 0 || b > n) b = n;
    if (B < b) B = b;
    B = (B / b) * b;
    const mpfr_prec_t prec = mpfr_get_prec(mpc_realref(A[0]));
    const mpfr_prec_t wp = prec + 64;
    oz2_opts def; if (!opts) { oz2_opts_default(&def); def.backend = OZ2_FP64; opts = &def; }
    double T0 = zp_now(), t0;
    int rc = 0;

    oz2_zctx *zg = NULL, *zh = NULL;
    mpc_t *X = NULL, *T = NULL, *Y = NULL, *W = NULL;
    size_t mx = n > b ? n - b : 0;

    t0 = zp_now();
    X = zp_alloc(b * b, wp);
    T = zp_alloc(n * b, prec);
    Y = zp_alloc(B * b, prec);
    if (!X || !T || !Y) { rc = -1; goto out; }
    if (n > b) {
        zg = oz2_zctx_new_opts(n, b, B, zp_tbits(opts, prec, B), opts, mth);
        if (!zg) { rc = -4; goto out; }
    }
    if (n > B) {
        zh = oz2_zctx_new_opts(n - B, n - B, B, zp_tbits(opts, prec, B), opts, mth);
        W = zp_alloc(mx * mx, prec);
        if (!zh || !W) { rc = -4; goto out; }
    }
    S.t_setup = zp_now() - t0;

    for (size_t o0 = 0; o0 < n; o0 += B) {
        size_t oe = (o0 + B <= n) ? o0 + B : n;          /* outer block end */
        for (size_t c = o0; c < oe; c += b) {
            size_t kb = (c + b <= oe) ? b : oe - c;
            size_t r0 = c + kb, m = n - r0;
            /* left-looking update of panel columns [c, r0), rows [c, n):
             * A[c:n, c:r0] -= L[c:n, o0:c] * L[c:r0, o0:c]^H              */
            if (c > o0) {
                size_t kk = c - o0, mr = n - c;
                t0 = zp_now();
#pragma omp parallel for schedule(static)
                for (long q = 0; q < (long)kk; q++)
                    for (size_t j = 0; j < kb; j++)
                        mpc_conj(Y[(size_t)q * kb + j], A[(c + j) * lda + o0 + (size_t)q], MPC_RNDNN);
                oz2_zprof pr;
                rc = oz2_zgemm_ctx_prof(zg, mr, kb, kk, A + c * lda + o0, lda,
                                        Y, kb, T, kb, opts, &pr);
                zprof_add(acc, &pr);
                if (rc) goto out;
#pragma omp parallel for schedule(static)
                for (long i = 0; i < (long)mr; i++)
                    for (size_t j = 0; j < kb; j++)
                        if ((size_t)i >= j || (size_t)i >= kb)   /* lower part only */
                            mpc_sub(A[(c + (size_t)i) * lda + c + j], A[(c + (size_t)i) * lda + c + j],
                                    T[(size_t)i * kb + j], MPC_RNDNN);
                S.t_inner += zp_now() - t0;
            }
            /* diagonal block */
            t0 = zp_now();
            rc = zp_chol_diag(kb, A + c * lda + c, lda, prec);
            if (rc) { rc = rc - (int)c; goto out; }
            S.t_fact += zp_now() - t0;
            if (m == 0) continue;
            /* L21 = A21 * L11^{-H} */
            t0 = zp_now();
            zp_inv_herm(kb, A + c * lda + c, lda, X, wp);
            S.t_inv += zp_now() - t0;
            t0 = zp_now();
            {
                oz2_zprof pr;
                rc = oz2_zgemm_ctx_prof(zg, m, kb, kb, A + r0 * lda + c, lda,
                                        X, kb, T, kb, opts, &pr);
                zprof_add(acc, &pr);
                if (rc) goto out;
            }
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)m; i++)
                for (size_t j = 0; j < kb; j++)
                    mpc_set(A[(r0 + (size_t)i) * lda + c + j], T[(size_t)i * kb + j], MPC_RNDNN);
            S.t_l21 += zp_now() - t0;
        }
        /* trailing HERK with inner dimension (oe - o0) */
        if (oe < n) {
            size_t m = n - oe, kk = oe - o0;
            mpc_t *L21 = A + oe * lda + o0;
            mpc_t *A22 = A + oe * lda + oe;
            oz2_zprof pr;
            t0 = zp_now();
            rc = oz2_zherk_ctx_prof(zh, m, kk, L21, lda, W, m, opts, &pr);
            zprof_add(acc, &pr);
            if (rc) goto out;
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)m; i++)
                for (size_t j = 0; j <= (size_t)i; j++)
                    mpc_sub(A22[(size_t)i * lda + j], A22[(size_t)i * lda + j],
                            W[(size_t)i * m + j], MPC_RNDNN);
            S.t_schur += zp_now() - t0;
        }
    }

out:
    zp_free(X, b * b); zp_free(T, n * b); zp_free(Y, B * b);
    zp_free(W, mx * mx);
    if (zg) oz2_zctx_free(zg);
    if (zh) oz2_zctx_free(zh);
    S.t_total = zp_now() - T0;
    if (st) *st = S;
    return rc;
}

int oz2_zpotrf2(size_t n, mpc_t *A, size_t lda, size_t b, size_t B,
                oz2_zmethod mth, const oz2_opts *opts)
{
    return oz2_zpotrf2_timed(n, A, lda, b, B, mth, opts, NULL, NULL);
}
