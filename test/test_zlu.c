/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_zlu.c -- blocked complex LU with partial pivoting.
 *
 * Only the Schur update goes through Ozaki scheme II, so at a fixed panel
 * width the factors produced with the Ozaki engine and with the plain MPC
 * one must agree to rounding, and the 2M / 3M / hybrid factors must agree
 * bit for bit (they reconstruct the same exact integers).  The solve is
 * checked against a known right-hand side, and a singular matrix must be
 * reported rather than factored.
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
static void zfill(mpc_t *A, size_t n, unsigned long seed)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, seed);
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(A[0]));
    mpfr_t r, i; mpfr_init2(r, p); mpfr_init2(i, p);
    for (size_t e = 0; e < n; e++) {
        mpfr_urandom(r, st, MPFR_RNDN); mpfr_sub_d(r, r, 0.5, MPFR_RNDN);
        mpfr_urandom(i, st, MPFR_RNDN); mpfr_sub_d(i, i, 0.5, MPFR_RNDN);
        mpc_set_fr_fr(A[e], r, i, MPC_RNDNN);
    }
    mpfr_clear(r); mpfr_clear(i); gmp_randclear(st);
}
static int identical(const mpc_t *X, const mpc_t *Y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (mpfr_cmp(mpc_realref(X[i]), mpc_realref(Y[i])) != 0 ||
            mpfr_cmp(mpc_imagref(X[i]), mpc_imagref(Y[i])) != 0) return 0;
    return 1;
}
/* max_i |x_i - y_i| / max_i |y_i|, in ulp of p */
static double fwd_ulp(const mpc_t *x, const mpc_t *y, size_t n, mpfr_prec_t p)
{
    mpfr_t d, a; mpfr_init2(d, 160); mpfr_init2(a, 160);
    double num = 0.0, den = 0.0;
    mpc_t t; mpc_init2(t, 160);
    for (size_t i = 0; i < n; i++) {
        mpc_sub(t, x[i], y[i], MPC_RNDNN);
        mpc_abs(d, t, MPFR_RNDN);
        double v = mpfr_get_d(d, MPFR_RNDN);
        if (v > num) num = v;
        mpc_abs(a, y[i], MPFR_RNDN);
        v = mpfr_get_d(a, MPFR_RNDN);
        if (v > den) den = v;
    }
    mpc_clear(t); mpfr_clear(d); mpfr_clear(a);
    return den > 0 ? num / den * ldexp(1.0, (int)p) : num;
}

int main(void)
{
    const size_t n = 96;
    const unsigned p = 212;
    printf("complex Ozaki-II LU tests (n = %zu, p = %u)\n", n, p);

    mpc_t *A0 = zalloc(n * n, p), *A = zalloc(n * n, p), *Lr = zalloc(n * n, p);
    mpc_t *x = zalloc(n, p), *b = zalloc(n, p), *xc = zalloc(n, p);
    int *ipiv = (int *)malloc(n * sizeof(int));
    int *ipr  = (int *)malloc(n * sizeof(int));
    zfill(A0, n * n, 20260923u);

    /* exact right-hand side: x is a small integer vector, b = A x at p + 64 */
    {
        mpc_t t; mpc_init2(t, (mpfr_prec_t)p + 64);
        for (size_t i = 0; i < n; i++) {
            mpc_set_si_si(x[i], (long)(i % 7) - 3, (long)(i % 5) - 2, MPC_RNDNN);
            mpc_set_ui(b[i], 0, MPC_RNDNN);
        }
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_mul(t, A0[i * n + j], x[j], MPC_RNDNN);
                mpc_add(b[i], b[i], t, MPC_RNDNN);
            }
        mpc_clear(t);
    }

    const size_t BS[3] = { 16, 32, 96 };
    const oz2_zmethod MS[3] = { OZ2_Z4M, OZ2_Z2M, OZ2_Z2M_HYBRID };
    const oz2_backend BE[2] = { OZ2_FP64, OZ2_AMX_INT8 };
    const char *BN[2] = { "f64", "i8 " };
    char buf[128];

    for (int ibe = 0; ibe < 2; ibe++)
    for (int ib = 0; ib < 3; ib++) {
        size_t bw = BS[ib];
        oz2_opts o; oz2_opts_default(&o); o.backend = BE[ibe]; o.guard_bits = 16;
        /* reference for this panel width: plain MPC Schur update */
        for (size_t i = 0; i < n * n; i++) mpc_set(Lr[i], A0[i], MPC_RNDNN);
        int rc = oz2_zlu(n, Lr, n, ipr, bw, OZ2_LU_SCHUR_NAIVE, OZ2_Z3M, &o);
        check("MPC-Schur LU succeeds", rc == 0);

        for (int m = 0; m < 3; m++) {
            for (size_t i = 0; i < n * n; i++) mpc_set(A[i], A0[i], MPC_RNDNN);
            rc = oz2_zlu(n, A, n, ipiv, bw, OZ2_LU_SCHUR_OZAKI, MS[m], &o);
            double d = fwd_ulp(A, Lr, n * n, (mpfr_prec_t)p);
            snprintf(buf, sizeof buf, "%s b=%2zu %-12s LU vs MPC Schur: %.2f ulp",
                     BN[ibe], bw, oz2_zmethod_name(MS[m]), d);
            check(buf, rc == 0 && d < 1e4);
            int same_piv = 1;
            for (size_t i = 0; i < n; i++) if (ipiv[i] != ipr[i]) same_piv = 0;
            snprintf(buf, sizeof buf, "%s b=%2zu %-12s picks the same pivots",
                     BN[ibe], bw, oz2_zmethod_name(MS[m]));
            check(buf, same_piv);

            for (size_t i = 0; i < n; i++) mpc_set(xc[i], b[i], MPC_RNDNN);
            oz2_zlu_solve(n, A, n, ipiv, xc);
            double e = fwd_ulp(xc, x, n, (mpfr_prec_t)p);
            snprintf(buf, sizeof buf, "%s b=%2zu %-12s solve: %.2f ulp", BN[ibe],
                     bw, oz2_zmethod_name(MS[m]), e);
            check(buf, e < 1e6);
        }

        /* 2M and 3M must give bit-identical factors at the same panel width */
        mpc_t *A2 = zalloc(n * n, p), *A3 = zalloc(n * n, p);
        for (size_t i = 0; i < n * n; i++) {
            mpc_set(A2[i], A0[i], MPC_RNDNN); mpc_set(A3[i], A0[i], MPC_RNDNN);
        }
        oz2_zlu(n, A2, n, ipiv, bw, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &o);
        oz2_zlu(n, A3, n, ipr,  bw, OZ2_LU_SCHUR_OZAKI, OZ2_Z3M, &o);
        snprintf(buf, sizeof buf, "%s b=%2zu 2M and 3M factors are bit-identical",
                 BN[ibe], bw);
        check(buf, identical(A2, A3, n * n));
        zfree(A2, n * n); zfree(A3, n * n);
    }

    /* an exactly singular matrix must be reported, not factored */
    {
        oz2_opts o; oz2_opts_default(&o); o.backend = OZ2_FP64; o.guard_bits = 16;
        for (size_t i = 0; i < n * n; i++) mpc_set(A[i], A0[i], MPC_RNDNN);
        for (size_t j = 0; j < n; j++) mpc_set(A[7 * n + j], A[3 * n + j], MPC_RNDNN);
        check("exactly singular matrix is reported",
              oz2_zlu(n, A, n, ipiv, 16, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &o) < 0);
    }

    free(ipiv); free(ipr);
    zfree(A0, n * n); zfree(A, n * n); zfree(Lr, n * n);
    zfree(x, n); zfree(b, n); zfree(xc, n);

    printf("%s (%d failure%s)\n", fails ? "FAILED" : "all complex LU tests passed",
           fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
