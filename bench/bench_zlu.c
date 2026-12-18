/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* bench_zlu.c -- blocked complex LU: 2M vs 3M vs 4M vs plain MPC.
 *
 *   ./bench/bench_zlu <suite> [sizes] [precs] [panel] [backend]
 *
 *     suite    panel | kappa | kms | cauchy | phi | nearreal | extra
 *     sizes    comma-separated n,          default 512
 *     precs    comma-separated precisions, default 212
 *     panel    panel width; 0 => sweep 16,32,64,128,256
 *     backend  fp64 (default) or int8
 *
 * Only the Schur update A22 <- A22 - L21 U12 goes through Ozaki scheme II;
 * the panel, the row interchanges and the U12 elimination are plain MPC in
 * every run, so the difference between two rows is exactly the Schur engine.
 * That also means the Schur update is a *thin* GEMM (K = panel width), where
 * the O(M N) conversion costs are large relative to the O(M N K) product and
 * the 2M advantage on the GEMM term is diluted -- the `schur breakdown' line
 * reports that split explicitly.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_complex.h"
#include "zmatgen.h"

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
static double wtime(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static int same_matrix(const mpc_t *C, const mpc_t *R, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (mpfr_cmp(mpc_realref(C[i]), mpc_realref(R[i])) != 0 ||
            mpfr_cmp(mpc_imagref(C[i]), mpc_imagref(R[i])) != 0) return 0;
    return 1;
}

/* One (matrix, n, p, b) case: MPC, 4M, 3M, 2M and the hybrid side by side. */
static void lu_case(const zmat_opts *mo, size_t n, unsigned p, size_t b,
                    int want_growth, int int8)
{
    char lbl[64];
    const mpfr_prec_t wp = (mpfr_prec_t)p + 128;
    mpc_t *A0 = zalloc(n * n, p), *A = zalloc(n * n, p), *LUr = zalloc(n * n, p);
    mpc_t *x = zalloc(n, p), *bv = zalloc(n, p), *xc = zalloc(n, p);
    int *ipiv = (int *)malloc(n * sizeof(int));
    zmat_gen(A0, n, n, mo);
    zmat_rhs(A0, n, n, x, bv, wp, 7u);

    double kap = zmat_kappa_exact(n, mo);
    if (kap < 0 && n <= 64) kap = zmat_kappa1(A0, n, n, wp);

    printf("%-24s n=%-6zu" "p=%-6u" "b=%-5zu" "kappa=%-9.2e exp.range=%.0f bits\n",
           zmat_label(mo, lbl, sizeof lbl), n, p, b, kap,
           zmat_exp_range(A0, n, n));
    printf("    eng       panel     schur       ctx        lu     vs 3M"
           "      fwd.err       resid  LU==3M%s\n",
           want_growth ? " / GEPP growth" : "");

    const char *NAME[5] = { "MPC", "4M", "3M", "2M", "hyb" };
    const oz2_zmethod MTH[5] = { OZ2_Z3M, OZ2_Z4M, OZ2_Z3M, OZ2_Z2M, OZ2_Z2M_HYBRID };
    double t3 = 0.0;

    for (int e = 0; e < 5; e++) {
        for (size_t i = 0; i < n * n; i++) mpc_set(A[i], A0[i], MPC_RNDNN);
        oz2_opts opts; oz2_opts_default(&opts);
        opts.backend = int8 ? OZ2_AMX_INT8 : OZ2_FP64;
        opts.guard_bits = 16;
        double t_panel = 0, t_schur = 0;
        oz2_zprof acc; memset(&acc, 0, sizeof acc);
        double t0 = wtime();
        int rc = oz2_zlu_timed(n, A, n, ipiv, b,
                               e == 0 ? OZ2_LU_SCHUR_NAIVE : OZ2_LU_SCHUR_OZAKI,
                               MTH[e], &opts, &t_panel, &t_schur, &acc);
        double tt = wtime() - t0;
        if (rc != 0) { printf("    %-6s singular (rc=%d)\n", NAME[e], rc); continue; }
        if (e == 2) { t3 = tt;
            for (size_t i = 0; i < n * n; i++) mpc_set(LUr[i], A[i], MPC_RNDNN); }
        double ctx = tt - t_panel - t_schur; if (ctx < 0) ctx = 0;

        for (size_t i = 0; i < n; i++) mpc_set(xc[i], bv[i], MPC_RNDNN);
        oz2_zlu_solve(n, A, n, ipiv, xc);
        double fwd = zmat_fwd_err(xc, x, n);
        double rsd = zmat_rel_resid(A0, n, n, xc, bv, wp);

        printf("    %-6s%9.3f%10.3f%10.3f%10.3f", NAME[e], t_panel, t_schur, ctx, tt);
        if (e == 2)                printf("%9.3fx", 1.0);
        else if (e > 2 && t3 > 0)  printf("%9.3fx", t3 / tt);
        else                       printf("%10s", "-");
        printf("%13.3e%12.3e", fwd, rsd);
        const char *tag = (e < 2) ? "-" : (e == 2) ? "(ref)"
                        : (same_matrix(A, LUr, n * n) ? "yes" : "NO");
        if (want_growth) printf("  %-5s growth=%.3e", tag, zmat_growth(A0, A, n, n));
        else             printf("  %s", tag);
        printf("\n");
        if (e > 0)
            printf("          schur breakdown: split %.3f  res %.3f  gemm %.3f "
                   "(%.0f%%, %.2f TFlop/s)  red %.3f  crt %.3f\n",
                   acc.t_split, acc.t_res, acc.t_gemm,
                   t_schur > 0 ? acc.t_gemm / t_schur * 100.0 : 0.0,
                   acc.t_gemm > 0 ? acc.gemm_ops / acc.t_gemm * 1e-12 : 0.0,
                   acc.t_red, acc.t_crt);
        fflush(stdout);
    }
    printf("\n");
    free(ipiv);
    zfree(A0, n * n); zfree(A, n * n); zfree(LUr, n * n);
    zfree(x, n); zfree(bv, n); zfree(xc, n);
}

int main(int argc, char **argv)
{
    const char *suite = (argc > 1) ? argv[1] : "kappa";
    long sizes[16], precs[16];
    int ns = parse_list(argc > 2 ? argv[2] : "512", sizes, 16);
    int np = parse_list(argc > 3 ? argv[3] : "212", precs, 16);
    size_t panel = (argc > 4) ? (size_t)strtoul(argv[4], NULL, 10) : 256;
    int int8 = (argc > 5 && strcmp(argv[5], "int8") == 0);
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif

    printf("# complex Ozaki-II LU: 2M vs 3M vs 4M vs plain MPC\n");
    printf("# suite=%s  panel=%zu  threads=%d  %s back-end\n\n",
           suite, panel, nthr, int8 ? "INT8" : "binary64");

    const size_t BS[5] = { 16, 32, 64, 128, 256 };
    for (int ip = 0; ip < np; ip++) {
        unsigned p = (unsigned)precs[ip];
        for (int is = 0; is < ns; is++) {
            size_t n = (size_t)sizes[is];

            if (strcmp(suite, "panel") == 0) {
                zmat_opts o; zmat_opts_default(&o, ZMAT_OZRAND);
                o.seed = 20260923u;
                for (int ib = 0; ib < 5; ib++)
                    lu_case(&o, n, p, panel ? panel : BS[ib], 0, int8);
            } else if (strcmp(suite, "kappa") == 0) {
                const double KS[4] = { 1e8, 1e16, 1e24, 1e32 };
                for (int i = 0; i < 4; i++) {
                    zmat_opts o; zmat_opts_default(&o, ZMAT_RANDSVD);
                    o.kappa = KS[i]; o.seed = 20260923u;
                    if (n >= 2048) o.nref = 16;
                    lu_case(&o, n, p, panel, 0, int8);
                }
            } else if (strcmp(suite, "kms") == 0) {
                const double RS[3] = { 0.99, 0.9999, 0.999999 };
                for (int i = 0; i < 3; i++) {
                    zmat_opts o; zmat_opts_default(&o, ZMAT_KMS);
                    o.rho_abs = RS[i]; o.seed = 20260923u;
                    lu_case(&o, n, p, panel, 0, int8);
                }
            } else if (strcmp(suite, "cauchy") == 0) {
                zmat_opts o; zmat_opts_default(&o, ZMAT_CAUCHY);
                o.cauchy_circle = 1; o.seed = 20260923u;
                lu_case(&o, n, p, panel, 0, int8);
                /* the line layout is exponentially ill-conditioned in n, so
                 * it is a kappa ladder at small n rather than a size sweep */
                const size_t NS[4] = { 16, 24, 32, 48 };
                for (int i = 0; i < 4; i++) {
                    zmat_opts l; zmat_opts_default(&l, ZMAT_CAUCHY);
                    l.cauchy_circle = 0; l.seed = 20260923u;
                    lu_case(&l, NS[i], p, panel, 0, int8);
                }
            } else if (strcmp(suite, "phi") == 0) {
                const double PS[4] = { 0.5, 1.0, 2.0, 4.0 };
                for (int i = 0; i < 4; i++) {
                    zmat_opts o; zmat_opts_default(&o, ZMAT_OZRAND);
                    o.phi_r = o.phi_i = PS[i]; o.seed = 20260923u;
                    lu_case(&o, n, p, panel, 0, int8);
                }
            } else if (strcmp(suite, "nearreal") == 0) {
                const double ES[3] = { 1e-4, 1e-8, 1e-12 };
                for (int i = 0; i < 3; i++) {
                    zmat_opts o; zmat_opts_default(&o, ZMAT_NEARREAL);
                    o.eps = ES[i]; o.seed = 20260923u;
                    lu_case(&o, n, p, panel, 0, int8);
                }
            } else if (strcmp(suite, "extra") == 0) {
                zmat_opts v; zmat_opts_default(&v, ZMAT_VANDER);
                v.alpha = 0.5; v.seed = 20260923u;
                lu_case(&v, n, p, panel, 1, int8);
                zmat_opts h; zmat_opts_default(&h, ZMAT_HILBERT);
                h.cshift = 0.25; h.seed = 20260923u;
                lu_case(&h, n, p, panel, 1, int8);
                zmat_opts wk; zmat_opts_default(&wk, ZMAT_WILKINSON);
                wk.seed = 20260923u;
                lu_case(&wk, n, p, panel, 1, int8);
            } else {
                fprintf(stderr, "unknown suite '%s'\n", suite);
                return 2;
            }
        }
    }
    return 0;
}
