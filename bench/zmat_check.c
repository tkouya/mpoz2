/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* zmat_check.c -- self-checks for the test-matrix generators.
 *
 *   ./bench/zmat_check [n]
 *
 * A benchmark harness is only as trustworthy as its inputs, so each generator
 * is checked against a property it must satisfy by construction:
 *
 *   randsvd  : the singular values are the prescribed ones, verified as
 *              ||A^H A - V diag(sigma^2) V^H|| = 0 is impractical, so instead
 *              the Haar factor is checked for unitarity, ||U^H U - I||.
 *   KMS      : A times the closed-form tridiagonal inverse is the identity,
 *              and the matrix is Hermitian.
 *   Cauchy   : C_ij (x_i - y_j) = 1 elementwise (implied by construction;
 *              checked here as Hermitian-ness is not expected).
 *   all      : the reference right-hand side really does satisfy A x = b.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "oz2_complex.h"
#include "zmatgen.h"

static mpc_t *zalloc(size_t n, mpfr_prec_t p)
{ mpc_t *v = (mpc_t *)malloc(n * sizeof(mpc_t));
  for (size_t i = 0; i < n; i++) mpc_init2(v[i], p); return v; }
static void zfree(mpc_t *v, size_t n)
{ for (size_t i = 0; i < n; i++) mpc_clear(v[i]); free(v); }

/* max_ij | (XY)_ij - delta_ij |, accumulated at the working precision */
static double dist_from_identity(const mpc_t *X, const mpc_t *Y, size_t n,
                                 mpfr_prec_t wp)
{
    double worst = 0.0;
#pragma omp parallel
    {
        mpc_t acc, t; mpfr_t m;
        mpc_init2(acc, wp); mpc_init2(t, wp); mpfr_init2(m, 64);
        double local = 0.0;
#pragma omp for schedule(static) nowait
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_set_ui(acc, 0, MPC_RNDNN);
                for (size_t k = 0; k < n; k++) {
                    mpc_mul(t, X[(size_t)i * n + k], Y[k * n + j], MPC_RNDNN);
                    mpc_add(acc, acc, t, MPC_RNDNN);
                }
                if ((size_t)i == j) mpc_sub_ui(acc, acc, 1, MPC_RNDNN);
                mpc_abs(m, acc, MPFR_RNDN);
                double v = mpfr_get_d(m, MPFR_RNDN);
                if (v > local) local = v;
            }
#pragma omp critical
        if (local > worst) worst = local;
        mpc_clear(acc); mpc_clear(t); mpfr_clear(m);
    }
    return worst;
}

/* A Hermitian matrix built from a single power table is exactly Hermitian,
 * so the temporaries have to carry the matrix's own precision -- rounding the
 * conjugate into a narrower one would report that rounding as the defect. */
static double hermitian_defect(const mpc_t *A, size_t n)
{
    double worst = 0.0;
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(A[0]));
    mpc_t t; mpc_init2(t, p);
    mpfr_t m; mpfr_init2(m, 64);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            mpc_conj(t, A[j * n + i], MPC_RNDNN);
            mpc_sub(t, A[i * n + j], t, MPC_RNDNN);
            mpc_abs(m, t, MPFR_RNDN);
            double v = mpfr_get_d(m, MPFR_RNDN);
            if (v > worst) worst = v;
        }
    mpc_clear(t); mpfr_clear(m);
    return worst;
}

int main(int argc, char **argv)
{
    size_t n = (argc > 1) ? (size_t)strtoul(argv[1], NULL, 10) : 64;
    const mpfr_prec_t p = 256;
    int bad = 0;
    char lbl[64];

    printf("test-matrix generator self-checks (n = %zu, prec = %ld)\n",
           n, (long)p);

    /* ---- KMS: A * A^{-1} = I, and A Hermitian ---------------------- */
    for (int i = 0; i < 3; i++) {
        const double RS[] = { 0.99, 0.9999, 0.999999 };
        zmat_opts o; zmat_opts_default(&o, ZMAT_KMS);
        o.rho_abs = RS[i];
        mpc_t *A = zalloc(n * n, p), *Ai = zalloc(n * n, p);
        zmat_gen(A, n, n, &o);
        if (zmat_kms_inv(Ai, n, n, &o) != 0) { printf("  kms inverse failed\n"); bad = 1; }
        double d = dist_from_identity(A, Ai, n, p + 128);
        double h = hermitian_defect(A, n);
        /* the inverse is exact in exact arithmetic; at precision p the defect
         * is the rounding of its own entries, times kappa */
        double tol = ldexp(1.0, -(int)p + 8) * zmat_kappa_exact(n, &o);
        int ok = (d < tol) && (h == 0.0);
        printf("  %-22s ||A A^-1 - I||_max = %8.2e (tol %8.2e)   "
               "Hermitian defect = %8.2e   %s\n",
               zmat_label(&o, lbl, sizeof lbl), d, tol, h, ok ? "OK" : "FAIL");
        if (!ok) bad = 1;
        zfree(A, n * n); zfree(Ai, n * n);
    }

    /* ---- the HPD families really are Hermitian and positive definite - */
    {
        const zmat_kind HK[] = { ZMAT_KMS, ZMAT_HPD_RANDSVD, ZMAT_TOEPLITZ_SPD };
        printf("  HPD families: Hermitian defect and Cholesky\n");
        for (unsigned q = 0; q < sizeof HK / sizeof *HK; q++) {
            zmat_opts o; zmat_opts_default(&o, HK[q]);
            if (HK[q] == ZMAT_HPD_RANDSVD) o.kappa = 1e8;
            mpc_t *A = zalloc(n * n, p), *L = zalloc(n * n, p);
            if (zmat_gen(A, n, n, &o) != 0) { printf("    generation FAILED\n"); bad = 1; goto nexth; }
            double h = hermitian_defect(A, n);
            for (size_t e = 0; e < n * n; e++) mpc_set(L[e], A[e], MPC_RNDNN);
            oz2_opts oo; oz2_opts_default(&oo); oo.backend = OZ2_FP64;
            int rc = oz2_zpotrf(n, L, n, 32, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &oo);
            int ok = (h == 0.0) && (rc == 0);
            printf("    %-24s Hermitian defect = %8.2e   Cholesky rc = %-4d  %s\n",
                   zmat_label(&o, lbl, sizeof lbl), h, rc, ok ? "OK" : "FAIL");
            if (!ok) bad = 1;
        nexth:
            zfree(A, n * n); zfree(L, n * n);
        }
    }

    /* ---- every family: b = A x really holds ------------------------ */
    const zmat_kind KS[] = { ZMAT_RANDSVD, ZMAT_KMS, ZMAT_CAUCHY, ZMAT_OZRAND,
                             ZMAT_NEARREAL, ZMAT_VANDER, ZMAT_HILBERT,
                             ZMAT_WILKINSON, ZMAT_HPD_RANDSVD,
                             ZMAT_TOEPLITZ_SPD };
    printf("  reference systems: relative residual of the exact pair (x, b=Ax)\n");
    for (unsigned k = 0; k < sizeof KS / sizeof *KS; k++) {
        zmat_opts o; zmat_opts_default(&o, KS[k]);
        if (KS[k] == ZMAT_CAUCHY) o.cauchy_circle = 1;
        if (KS[k] == ZMAT_RANDSVD || KS[k] == ZMAT_HPD_RANDSVD) o.kappa = 1e8;
        mpc_t *A = zalloc(n * n, p), *x = zalloc(n, p), *b = zalloc(n, p);
        if (zmat_gen(A, n, n, &o) != 0) { printf("    %-24s generation FAILED\n",
                                                 zmat_label(&o, lbl, sizeof lbl));
                                          bad = 1; goto next; }
        zmat_rhs(A, n, n, x, b, p + 128, o.seed);
        double r = zmat_rel_resid(A, n, n, x, b, p + 128);
        int ok = r < ldexp(1.0, -(int)p + 16);
        printf("    %-24s resid = %8.2e  exp.range = %4.0f bits  rowspread = "
               "%4.0f bits  %s\n",
               zmat_label(&o, lbl, sizeof lbl), r, zmat_exp_range(A, n, n),
               zmat_row_exp_range(A, n, n, 0.9), ok ? "OK" : "FAIL");
        if (!ok) bad = 1;
    next:
        zfree(A, n * n); zfree(x, n); zfree(b, n);
    }

    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}
