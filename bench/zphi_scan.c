/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* zphi_scan.c -- the exponent-range axis, and what it costs the 2M plan.
 *
 *   ./bench/zphi_scan [n] [prec]
 *
 * Ozaki scheme II integerises a whole row of A against one shared exponent.
 * An element s bits below the row maximum therefore keeps only t - s of the
 * t bits, so holding the accuracy fixed as the element exponents spread out
 * costs t -> t + s, i.e. more moduli.  This is an axis completely independent
 * of kappa(A): the Uchino-style generator
 *
 *     a = (rand - 0.5) * exp(phi * randn)
 *
 * widens the spread with phi while leaving the conditioning essentially alone.
 *
 * For the complex scheme the consequence is sharper than for the real one,
 * because the extra moduli have to come from the = 1 (mod 4) supply.  On the
 * INT8 back-end that supply is finite, so raising phi can push a plan that
 * was pure 2M into the hybrid regime.  This tool measures the spread actually
 * produced, the accuracy lost at the default t, the t needed to recover it,
 * and the plan that t implies on both back-ends.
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

/* max componentwise relative error over the matrix, in ulp of p */
static double maxrel(const mpc_t *C, const mpc_t *R, size_t n, mpfr_prec_t p)
{
    double worst = 0.0;
    mpfr_t d, a, b;
    mpfr_init2(d, 160); mpfr_init2(a, 160); mpfr_init2(b, 160);
    for (size_t i = 0; i < n; i++) {
        mpfr_sub(a, mpc_realref(C[i]), mpc_realref(R[i]), MPFR_RNDN);
        mpfr_sub(b, mpc_imagref(C[i]), mpc_imagref(R[i]), MPFR_RNDN);
        mpfr_hypot(d, a, b, MPFR_RNDN);
        if (mpfr_zero_p(d)) continue;
        mpfr_hypot(a, mpc_realref(R[i]), mpc_imagref(R[i]), MPFR_RNDN);
        if (mpfr_zero_p(a)) { worst = INFINITY; break; }
        mpfr_div(d, d, a, MPFR_RNDN);
        double e = fabs(mpfr_get_d(d, MPFR_RNDN)) * ldexp(1.0, (int)p);
        if (e > worst) worst = e;
    }
    mpfr_clear(d); mpfr_clear(a); mpfr_clear(b);
    return worst;
}

static void plan(unsigned t, size_t K, oz2_backend be, const char *tag)
{
    oz2_zctx *h = oz2_zctx_new(K, t, be, OZ2_Z2M_HYBRID);
    oz2_zctx *m3 = oz2_zctx_new(K, t, be, OZ2_Z3M);
    if (!h || !m3) { printf("      %-9s (no context)\n", tag); }
    else
        printf("      %-9s L=%-4d 2M=%-4d 3M=%-4d planes=%-5d  3M planes=%-5d"
               "  ratio %.3f%s\n",
               tag, h->rc->L, h->n2m, h->n3m, h->zplanes, m3->zplanes,
               (double)h->zplanes / m3->zplanes,
               h->n3m ? "   <-- hybrid" : "   (pure 2M)");
    oz2_zctx_free(h); oz2_zctx_free(m3);
}

int main(int argc, char **argv)
{
    size_t n = (argc > 1) ? (size_t)strtoul(argv[1], NULL, 10) : 256;
    mpfr_prec_t p = (argc > 2) ? (mpfr_prec_t)strtoul(argv[2], NULL, 10) : 212;
    const unsigned guard = 16;
    const unsigned t0 = (unsigned)p + guard + (unsigned)ceil(log2((double)n));

    printf("# the exponent-range axis: Ozaki standard random, a = (rand-0.5)*exp(phi*randn)\n");
    printf("# n = %zu, p = %ld, default t = %u (= p + %u + ceil(log2 n))\n",
           n, (long)p, t0, guard);
    printf("# 'spread' is max over rows of (max exp - min exp) within the row,\n");
    printf("# at the 50%%/90%%/100%% quantiles: the bits an element loses to the\n");
    printf("# row's shared exponent.\n\n");

    const double PHI[] = { 0.0, 0.5, 1.0, 2.0, 4.0 };
    for (unsigned i = 0; i < sizeof PHI / sizeof *PHI; i++) {
        double phi = PHI[i];
        mpc_t *A = zalloc(n * n, p), *B = zalloc(n * n, p);
        mpc_t *C = zalloc(n * n, p), *R = zalloc(n * n, p);
        zmat_opts mo; zmat_opts_default(&mo, ZMAT_OZRAND);
        mo.phi_r = mo.phi_i = phi; mo.seed = 4001;
        zmat_gen(A, n, n, &mo);
        mo.seed = 4002; zmat_gen(B, n, n, &mo);

        double s50 = zmat_row_exp_range(A, n, n, 0.50);
        double s90 = zmat_row_exp_range(A, n, n, 0.90);
        double s100 = zmat_row_exp_range(A, n, n, 1.00);

        oz2_opts o; oz2_opts_default(&o); o.backend = OZ2_FP64;
        oz2_zgemm(n, n, n, A, n, B, n, C, n, OZ2_Z2M, &o);
        oz2_zgemm_ref(n, n, n, A, n, B, n, R, n, 256);
        double err = maxrel(C, R, n * n, p);

        /* t needed to keep the worst element's relative accuracy: add the
         * 90%-quantile row spread (the max alone is a single outlier). */
        unsigned tneed = t0 + (unsigned)ceil(s90);

        printf("  phi=%-5.2g spread(50/90/100%%) = %4.0f /%4.0f /%4.0f bits"
               "   max rel.err at t=%u : %9.3e ulp\n",
               phi, s50, s90, s100, t0, err);
        printf("    plan at the default t = %u\n", t0);
        plan(t0, n, OZ2_FP64,     "binary64");
        plan(t0, n, OZ2_AMX_INT8, "INT8");
        printf("    plan at the compensated t = %u (t0 + 90%% spread)\n", tneed);
        plan(tneed, n, OZ2_FP64,     "binary64");
        plan(tneed, n, OZ2_AMX_INT8, "INT8");
        printf("\n");
        fflush(stdout);

        zfree(A, n * n); zfree(B, n * n); zfree(C, n * n); zfree(R, n * n);
    }
    return 0;
}
