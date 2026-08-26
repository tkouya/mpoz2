/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_exp_gemm.c -- verify oz2_gemm_exp() (direct DD/TD/QD path, no mpfr_t)
 * against oz2_gemm() (MPFR path) on identical inputs. The two must agree to
 * within the target precision; any disagreement means the direct
 * expansion -> fixed-point conversion in oz2_split.c is wrong. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpfr.h>
#include "oz2.h"

static void exp_to_mpfr(mpfr_ptr v, const double *x, int nc)
{
    mpfr_t acc; mpfr_init2(acc, mpfr_get_prec(v) + 64);
    mpfr_set_d(acc, x[0], MPFR_RNDN);
    for (int i = 1; i < nc; i++) mpfr_add_d(acc, acc, x[i], MPFR_RNDN);
    mpfr_set(v, acc, MPFR_RNDN);
    mpfr_clear(acc);
}
static void exp_from_mpfr(double *x, int nc, mpfr_srcptr v)
{
    mpfr_t r; mpfr_init2(r, mpfr_get_prec(v) + 64);
    mpfr_set(r, v, MPFR_RNDN);
    for (int i = 0; i < nc; i++) {
        x[i] = mpfr_get_d(r, MPFR_RNDN);
        if (i + 1 < nc) mpfr_sub_d(r, r, x[i], MPFR_RNDN);
    }
    mpfr_clear(r);
}

static int run(int nc, size_t M, size_t N, size_t K, gmp_randstate_t rs)
{
    unsigned p = (unsigned)nc * 53u;
    unsigned pref = p + 128u;

    double *A = malloc(M * K * nc * sizeof(double));
    double *B = malloc(K * N * nc * sizeof(double));
    double *Ce = malloc(M * N * nc * sizeof(double));
    mpfr_t *Am = malloc(M * K * sizeof(mpfr_t));
    mpfr_t *Bm = malloc(K * N * sizeof(mpfr_t));
    mpfr_t *Cm = malloc(M * N * sizeof(mpfr_t));

    mpfr_t tmp; mpfr_init2(tmp, pref);
    for (size_t e = 0; e < M * K; e++) {
        mpfr_urandomb(tmp, rs);
        mpfr_mul_2si(tmp, tmp, (int)(e % 41) - 20, MPFR_RNDN);
        if (e & 1) mpfr_neg(tmp, tmp, MPFR_RNDN);
        exp_from_mpfr(A + e * nc, nc, tmp);
        mpfr_init2(Am[e], pref);   /* exact: holds the expansion with no rounding */
        exp_to_mpfr(Am[e], A + e * nc, nc);
    }
    for (size_t e = 0; e < K * N; e++) {
        mpfr_urandomb(tmp, rs);
        mpfr_mul_2si(tmp, tmp, (int)(e % 37) - 18, MPFR_RNDN);
        if (e & 2) mpfr_neg(tmp, tmp, MPFR_RNDN);
        exp_from_mpfr(B + e * nc, nc, tmp);
        mpfr_init2(Bm[e], pref);
        exp_to_mpfr(Bm[e], B + e * nc, nc);
    }
    for (size_t e = 0; e < M * N; e++) mpfr_init2(Cm[e], p);
    mpfr_clear(tmp);

    oz2_opts o; oz2_opts_default(&o);
    if (oz2_gemm(M, N, K, Am, K, Bm, N, Cm, N, &o) != 0) { printf("  mpfr gemm failed\n"); return 1; }
    if (oz2_gemm_exp(M, N, K, A, K, B, N, Ce, N, nc, &o) != 0) { printf("  exp gemm failed\n"); return 1; }

    /* compare */
    double worst = 1e300;
    mpfr_t g, d;
    mpfr_init2(g, pref); mpfr_init2(d, pref);
    for (size_t e = 0; e < M * N; e++) {
        exp_to_mpfr(g, Ce + e * nc, nc);
        mpfr_sub(d, g, Cm[e], MPFR_RNDN);
        if (mpfr_zero_p(d)) continue;
        double rel = fabs(mpfr_get_d(d, MPFR_RNDN)) /
                     fmax(1e-300, fabs(mpfr_get_d(Cm[e], MPFR_RNDN)));
        double bits = (rel == 0.0) ? 1e300 : -log2(rel);
        if (bits < worst) worst = bits;
    }
    mpfr_clear(g); mpfr_clear(d);

    const char *nm = (nc == 1) ? "f64" : (nc == 2) ? "DD" : (nc == 3) ? "TD" : "QD";
    int ok = (worst >= (double)p - 4.0);
    printf("  %-3s M=%-4zu N=%-4zu K=%-4zu p=%-4u : agreement %s  %s\n",
           nm, M, N, K, p,
           (worst > 1e299) ? "exact (bit-identical)" : "",
           ok ? "OK" : "FAIL");
    if (!ok && worst < 1e299)
        printf("      worst agreement %.1f bits (want >= %u)\n", worst, p - 4);

    for (size_t e = 0; e < M * K; e++) mpfr_clear(Am[e]);
    for (size_t e = 0; e < K * N; e++) mpfr_clear(Bm[e]);
    for (size_t e = 0; e < M * N; e++) mpfr_clear(Cm[e]);
    free(A); free(B); free(Ce); free(Am); free(Bm); free(Cm);
    return ok ? 0 : 1;
}

int main(void)
{
    gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 20260824);
    printf("oz2_gemm_exp() (direct DD/TD/QD) vs oz2_gemm() (MPFR): must agree\n");
    int bad = 0;
    for (int nc = 1; nc <= 4; nc++) {
        bad |= run(nc, 32, 32, 64, rs);
        bad |= run(nc, 65, 33, 129, rs);
        bad |= run(nc, 128, 128, 256, rs);
    }
    gmp_randclear(rs);
    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}
