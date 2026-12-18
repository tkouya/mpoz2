/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_zherk.c -- complex HERK (C = A A^H) and blocked Cholesky.
 *
 * HERK is the operation where the 2M method reconstructs both halves from a
 * single real GEMM per modulus, so the checks here are:
 *
 *   1. the product matches the MPC reference to the last ulp, for square and
 *      thin A (k << n);
 *   2. it is *exactly* Hermitian -- with 2M the two triangles come out of one
 *      product, so this must hold bit for bit, not just to rounding;
 *   3. 2M and the 3M/4M formulation agree bit for bit;
 *   4. oz2_zpotrf() reproduces A = L L^H, its solve is accurate, the factor
 *      does not depend on the Schur engine at a fixed panel width, and a
 *      non-positive-definite matrix is reported rather than factored.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "oz2_complex.h"

static int fails = 0;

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
static void check(const char *what, int ok)
{
    printf("  %-58s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) fails++;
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
static double maxrel(const mpc_t *C, const mpc_t *R, size_t n, mpfr_prec_t p)
{
    double worst = 0.0;
    mpfr_t d, a, b;
    mpfr_init2(d, 160); mpfr_init2(a, 160); mpfr_init2(b, 160);
    for (size_t e = 0; e < n; e++) {
        mpfr_sub(a, mpc_realref(C[e]), mpc_realref(R[e]), MPFR_RNDN);
        mpfr_sub(b, mpc_imagref(C[e]), mpc_imagref(R[e]), MPFR_RNDN);
        mpfr_hypot(d, a, b, MPFR_RNDN);
        if (mpfr_zero_p(d)) continue;
        mpfr_hypot(a, mpc_realref(R[e]), mpc_imagref(R[e]), MPFR_RNDN);
        if (mpfr_zero_p(a)) { worst = INFINITY; continue; }
        mpfr_div(d, d, a, MPFR_RNDN);
        double v = fabs(mpfr_get_d(d, MPFR_RNDN)) * ldexp(1.0, (int)p);
        if (v > worst) worst = v;
    }
    mpfr_clear(d); mpfr_clear(a); mpfr_clear(b);
    return worst;
}
static int identical(const mpc_t *X, const mpc_t *Y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (mpfr_cmp(mpc_realref(X[i]), mpc_realref(Y[i])) != 0 ||
            mpfr_cmp(mpc_imagref(X[i]), mpc_imagref(Y[i])) != 0) return 0;
    return 1;
}
/* exactly Hermitian: C_ij == conj(C_ji), bit for bit */
static int hermitian_exact(const mpc_t *C, size_t n)
{
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            if (mpfr_cmp(mpc_realref(C[i * n + j]), mpc_realref(C[j * n + i])) != 0)
                return 0;
            mpfr_t t; mpfr_init2(t, mpfr_get_prec(mpc_imagref(C[0])));
            mpfr_neg(t, mpc_imagref(C[j * n + i]), MPFR_RNDN);
            int bad = mpfr_cmp(mpc_imagref(C[i * n + j]), t) != 0
                      && !(mpfr_zero_p(t) && mpfr_zero_p(mpc_imagref(C[i * n + j])));
            mpfr_clear(t);
            if (bad) return 0;
        }
    return 1;
}

/* A -> A A^H + n I : Hermitian positive definite by construction */
static void make_hpd(mpc_t *A, size_t n, unsigned p, unsigned long seed)
{
    mpc_t *G = zalloc(n * n, p);
    zfill(G, n, n, n, seed);
    oz2_zherk_ref(n, n, G, n, A, n, 128);
    for (size_t i = 0; i < n; i++)
        mpc_add_ui(A[i * n + i], A[i * n + i], (unsigned long)n, MPC_RNDNN);
    zfree(G, n * n);
}

static void herk_case(size_t n, size_t k, unsigned p, oz2_backend be,
                      const char *tag)
{
    mpc_t *A = zalloc(n * k, p), *C = zalloc(n * n, p);
    mpc_t *R = zalloc(n * n, p), *S = zalloc(n * n, p);
    zfill(A, n, k, k, 31337u);
    oz2_zherk_ref(n, k, A, k, R, n, 128);
    char buf[128];
    const oz2_zmethod MS[2] = { OZ2_Z3M, OZ2_Z2M };
    for (int m = 0; m < 2; m++) {
        oz2_opts o; oz2_opts_default(&o); o.backend = be; o.guard_bits = 16;
        int rc = oz2_zherk(n, k, A, k, C, n, MS[m], &o);
        double u = (rc == 0) ? maxrel(C, R, n * n, (mpfr_prec_t)p) : INFINITY;
        snprintf(buf, sizeof buf, "%s %s  max rel.err = %.2f ulp", tag,
                 m ? "2M" : "3M/4M", u);
        check(buf, rc == 0 && u <= 1.5);
        snprintf(buf, sizeof buf, "%s %s output is exactly Hermitian", tag,
                 m ? "2M" : "3M/4M");
        check(buf, hermitian_exact(C, n));
        if (m == 0) for (size_t i = 0; i < n * n; i++) mpc_set(S[i], C[i], MPC_RNDNN);
        else {
            snprintf(buf, sizeof buf, "%s 2M bit-identical to 3M/4M", tag);
            check(buf, identical(C, S, n * n));
        }
    }
    zfree(A, n * k); zfree(C, n * n); zfree(R, n * n); zfree(S, n * n);
}

int main(void)
{
    printf("complex Ozaki-II HERK / Cholesky tests\n");

    printf("-- square A (k = n)\n");
    herk_case(48, 48, 106, OZ2_FP64, "n=48 k=48 p=106");
    printf("-- thin A (k << n), QD precision\n");
    herk_case(64, 8, 212, OZ2_FP64, "n=64 k=8  p=212");
    printf("-- INT8 back-end\n");
    herk_case(56, 56, 106, OZ2_AMX_INT8, "n=56 k=56 p=106 int8");

    printf("-- blocked Cholesky\n");
    {
        const size_t n = 64; const unsigned p = 212;
        mpc_t *A0 = zalloc(n * n, p), *A = zalloc(n * n, p), *Lr = zalloc(n * n, p);
        mpc_t *W = zalloc(n * n, p);
        mpc_t *x = zalloc(n, p), *b = zalloc(n, p);
        make_hpd(A0, n, p, 4242u);

        oz2_opts o; oz2_opts_default(&o); o.backend = OZ2_FP64; o.guard_bits = 16;
        for (size_t i = 0; i < n * n; i++) mpc_set(A[i], A0[i], MPC_RNDNN);
        int rc = oz2_zpotrf(n, A, n, 16, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &o);
        check("oz2_zpotrf succeeds on an HPD matrix", rc == 0);

        /* A = L L^H, with the strict upper triangle of the factor zeroed */
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++)
                mpc_set(Lr[i * n + j], j <= i ? A[i * n + j] : A[0], MPC_RNDNN);
        for (size_t i = 0; i < n; i++)
            for (size_t j = i + 1; j < n; j++) mpc_set_ui(Lr[i * n + j], 0, MPC_RNDNN);
        oz2_zherk_ref(n, n, Lr, n, W, n, 128);
        double u = maxrel(W, A0, n * n, (mpfr_prec_t)p);
        char buf[96];
        snprintf(buf, sizeof buf, "A = L L^H to %.2f ulp", u);
        check(buf, u <= 64.0);

        /* At a fixed panel width the Schur engine is the only difference
         * between the runs, and 2M and 3M reconstruct the same exact
         * integers, so the factors must agree bit for bit.  (Across
         * different panel widths they need not: the panel itself is plain
         * MPC and rounds differently when it is cut differently.) */
        for (size_t i = 0; i < n * n; i++) mpc_set(W[i], A0[i], MPC_RNDNN);
        oz2_zpotrf(n, W, n, 16, OZ2_LU_SCHUR_OZAKI, OZ2_Z3M, &o);
        check("2M and 3M Cholesky factors are identical at b=16",
              identical(A, W, n * n));

        /* solve L L^H x = b with a known right-hand side */
        for (size_t i = 0; i < n; i++) {
            mpc_set_ui(x[i], i + 1, MPC_RNDNN);
            mpc_set_ui(b[i], 0, MPC_RNDNN);
        }
        mpc_t t; mpc_init2(t, (mpfr_prec_t)p + 64);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_mul(t, A0[i * n + j], x[j], MPC_RNDNN);
                mpc_add(b[i], b[i], t, MPC_RNDNN);
            }
        mpc_clear(t);
        oz2_zpotrf_solve(n, A, n, b);
        double err = maxrel(b, x, n, (mpfr_prec_t)p);
        snprintf(buf, sizeof buf, "solve: forward error = %.3g ulp", err);
        check(buf, err < ldexp(1.0, 40));

        /* not positive definite: the leading minor must be reported */
        for (size_t i = 0; i < n * n; i++) mpc_set(W[i], A0[i], MPC_RNDNN);
        mpc_neg(W[5 * n + 5], W[5 * n + 5], MPC_RNDNN);
        rc = oz2_zpotrf(n, W, n, 16, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &o);
        check("non-HPD matrix is rejected", rc < 0);

        zfree(A0, n * n); zfree(A, n * n); zfree(Lr, n * n); zfree(W, n * n);
        zfree(x, n); zfree(b, n);
    }

    printf("%s (%d failure%s)\n", fails ? "FAILED" : "all HERK/Cholesky tests passed",
           fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
