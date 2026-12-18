/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* bench_zherk.c -- HERK (C = A A^H) and blocked complex Cholesky.
 *
 *   ./bench/bench_zherk herk   [sizes] [precs] [kfrac] [backend]
 *   ./bench/bench_zherk potrf  [sizes] [prec]  [backend]
 *   ./bench/bench_zherk family [sizes] [prec]  [panel] [backend]
 *
 * HERK is where the 2M method pays best: with B = A^H the second 2M product
 * is the transpose of the first, so ONE real GEMM per modulus reconstructs
 * both halves, against 4 n^2 k for the symmetry-aware 3M/4M formulation
 * (two real SYRKs plus one real GEMM).  Karatsuba buys nothing for HERK, so
 * 3M and 4M coincide and are reported as one row.
 *
 * `potrf' sweeps the panel width of the blocked Cholesky whose Schur update
 * is exactly that HERK; `family' runs the HPD test families at a fixed panel.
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

/* ------------------------------------------------------------------ HERK */
static void herk_mode(int ns, const long *sizes, int np, const long *precs,
                      double kfrac, int int8)
{
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif
    printf("# complex Ozaki-II HERK: C = A A^H, A is n x k, k = %g n\n", kfrac);
    printf("# 2M uses one real GEMM per modulus; 3M/4M use two SYRKs + one GEMM\n");
    printf("# (Karatsuba does not help for HERK, so 3M == 4M here)\n");
    printf("# %d threads, %s back-end, context build excluded\n\n",
           nthr, int8 ? "INT8" : "binary64");
    printf("     n      k   prec  method    L gemmeq     split      res     gemm"
           "      red      crt      total    vs 3M  TFlop/s\n");

    const oz2_zmethod MTH[2] = { OZ2_Z3M, OZ2_Z2M };
    const char *NAME[2] = { "3M/4M", "2M" };

    for (int ip = 0; ip < np; ip++) {
        unsigned p = (unsigned)precs[ip];
        for (int is = 0; is < ns; is++) {
            size_t n = (size_t)sizes[is];
            size_t k = (size_t)(kfrac * (double)n + 0.5);
            if (k < 1) k = 1;
            zmat_opts o; zmat_opts_default(&o, ZMAT_OZRAND);
            o.seed = 20260923u;
            mpc_t *A = zalloc(n * n, p);          /* n x k view, lda = n */
            mpc_t *C = zalloc(n * n, p), *R = zalloc(n * n, p);
            zmat_gen(A, n, n, &o);

            int reps = (n <= 1024) ? 5 : (n <= 2048 ? 3 : 1);
            double t3 = 0.0;
            for (int im = 0; im < 2; im++) {
                oz2_opts opts; oz2_opts_default(&opts);
                opts.backend = int8 ? OZ2_AMX_INT8 : OZ2_FP64;
                opts.guard_bits = 16;
                unsigned t = p + 16u + (unsigned)ceil(log2((double)k));
                oz2_zctx *zc = oz2_zctx_new_opts(n, n, k, t, &opts, MTH[im]);
                if (!zc) { printf("#  (no %s context at p=%u)\n", NAME[im], p); continue; }
                oz2_zprof best; memset(&best, 0, sizeof best);
                for (int r = 0; r < reps; r++) {
                    oz2_zprof pr;
                    oz2_zherk_ctx_prof(zc, n, k, A, n, C, n, &opts, &pr);
                    if (r == 0 || pr.t_total < best.t_total) best = pr;
                }
                if (im == 0) { t3 = best.t_total;
                    for (size_t i = 0; i < n * n; i++) mpc_set(R[i], C[i], MPC_RNDNN); }
                else if (!same_matrix(C, R, n * n))
                    printf("#  *** 2M and 3M HERK disagree at n=%zu p=%u ***\n", n, p);
                printf("%6zu%7zu%7u  %-6s%5d%7d%10.3f%9.3f%9.3f%9.3f%9.3f%11.3f"
                       "%8.3fx%9.3f\n",
                       n, k, p, NAME[im], zc->rc->L, best.planes,
                       best.t_split, best.t_res, best.t_gemm, best.t_red,
                       best.t_crt, best.t_total,
                       t3 > 0 ? t3 / best.t_total : 0.0,
                       best.t_gemm > 0 ? best.gemm_ops / best.t_gemm * 1e-12 : 0.0);
                fflush(stdout);
                oz2_zctx_free(zc);
            }
            printf("\n");
            zfree(A, n * n); zfree(C, n * n); zfree(R, n * n);
        }
    }
}

/* ---------------------------------------------------------------- POTRF */
/* max_ij |A_ij - (L L^H)_ij| over the lower triangle, relative to max|A_ij|.
 * L L^H is formed by the Ozaki HERK at prec + 64, whose own rounding is
 * 2^-64 below the quantity being measured. */
static double llh_defect(const mpc_t *A, const mpc_t *L, size_t n, mpfr_prec_t p)
{
    const mpfr_prec_t wp = p + 64;
    mpc_t *Lw = zalloc(n * n, wp), *W = zalloc(n * n, wp);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            if (j <= i) mpc_set(Lw[i * n + j], L[i * n + j], MPC_RNDNN);
            else        mpc_set_ui(Lw[i * n + j], 0, MPC_RNDNN);
    oz2_opts opts; oz2_opts_default(&opts);
    opts.backend = OZ2_FP64; opts.guard_bits = 16;
    oz2_zherk(n, n, Lw, n, W, n, OZ2_Z3M, &opts);

    double worst = 0.0, scale = 0.0;
    mpc_t d; mpc_init2(d, wp);
    mpfr_t m; mpfr_init2(m, 64);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j <= i; j++) {
            mpc_abs(m, A[i * n + j], MPFR_RNDN);
            double a = mpfr_get_d(m, MPFR_RNDN);
            if (a > scale) scale = a;
            mpc_sub(d, A[i * n + j], W[i * n + j], MPC_RNDNN);
            mpc_abs(m, d, MPFR_RNDN);
            double v = mpfr_get_d(m, MPFR_RNDN);
            if (v > worst) worst = v;
        }
    mpc_clear(d); mpfr_clear(m);
    zfree(Lw, n * n); zfree(W, n * n);
    return scale > 0 ? worst / scale : worst;
}

/* One (matrix, n, p, b) case: MPC, 3M/4M and 2M Cholesky side by side. */
static void potrf_case(const zmat_opts *mo, size_t n, unsigned p, size_t b,
                       int int8)
{
    char lbl[64];
    const mpfr_prec_t wp = (mpfr_prec_t)p + 128;
    mpc_t *A0 = zalloc(n * n, p), *A = zalloc(n * n, p);
    mpc_t *x = zalloc(n, p), *xc = zalloc(n, p), *bv = zalloc(n, p);
    mpc_t *Lref = zalloc(n * n, p);
    zmat_gen(A0, n, n, mo);
    zmat_rhs(A0, n, n, x, bv, wp, 7u);

    printf("%-24s n=%-6zu" "p=%-6u" "b=%-5zu" "kappa=%-9.2e\n",
           zmat_label(mo, lbl, sizeof lbl), n, p, b, zmat_kappa_exact(n, mo));
    printf("    eng        panel     schur       ctx      chol     vs 3M"
           "    ||A-LLH||     fwd.err       resid\n");

    const char *NAME[3] = { "MPC", "3M/4M", "2M" };
    const oz2_zmethod MTH[3] = { OZ2_Z3M, OZ2_Z3M, OZ2_Z2M };
    double t3 = 0.0;

    for (int e = 0; e < 3; e++) {
        for (size_t i = 0; i < n * n; i++) mpc_set(A[i], A0[i], MPC_RNDNN);
        oz2_opts opts; oz2_opts_default(&opts);
        opts.backend = int8 ? OZ2_AMX_INT8 : OZ2_FP64;
        opts.guard_bits = 16;
        double t_panel = 0, t_schur = 0;
        oz2_zprof acc; memset(&acc, 0, sizeof acc);
        double t0 = wtime();
        int rc = oz2_zpotrf_timed(n, A, n, b,
                                  e == 0 ? OZ2_LU_SCHUR_NAIVE : OZ2_LU_SCHUR_OZAKI,
                                  MTH[e], &opts, &t_panel, &t_schur, &acc);
        double tt = wtime() - t0;
        if (rc != 0) { printf("    %-7s not positive definite (rc=%d)\n", NAME[e], rc); continue; }
        if (e == 1) t3 = tt;
        double ctx = tt - t_panel - t_schur; if (ctx < 0) ctx = 0;

        for (size_t i = 0; i < n; i++) mpc_set(xc[i], bv[i], MPC_RNDNN);
        oz2_zpotrf_solve(n, A, n, xc);
        double fwd = zmat_fwd_err(xc, x, n);
        double rsd = zmat_rel_resid(A0, n, n, xc, bv, wp);
        double def = llh_defect(A0, A, n, (mpfr_prec_t)p);

        printf("    %-7s%9.3f%10.3f%10.3f%10.3f", NAME[e], t_panel, t_schur, ctx, tt);
        if (e == 1) printf("%9.3fx", 1.0);
        else if (e == 2 && t3 > 0) printf("%9.3fx", t3 / tt);
        else printf("%10s", "-");
        printf("%13.3e%12.3e%12.3e", def, fwd, rsd);
        if (e == 1) { for (size_t i = 0; i < n * n; i++) mpc_set(Lref[i], A[i], MPC_RNDNN); }
        if (e == 2) printf("  L==3M %s", same_matrix(A, Lref, n * n) ? "yes" : "NO");
        printf("\n");
        if (e > 0)
            printf("           schur breakdown: split %.3f  res %.3f  gemm %.3f "
                   "(%.0f%%, %.2f TFlop/s)  red %.3f  crt %.3f\n",
                   acc.t_split, acc.t_res, acc.t_gemm,
                   t_schur > 0 ? acc.t_gemm / t_schur * 100.0 : 0.0,
                   acc.t_gemm > 0 ? acc.gemm_ops / acc.t_gemm * 1e-12 : 0.0,
                   acc.t_red, acc.t_crt);
        fflush(stdout);
    }
    printf("\n");
    zfree(A0, n * n); zfree(A, n * n); zfree(Lref, n * n);
    zfree(x, n); zfree(xc, n); zfree(bv, n);
}

/* potrf2: Schur-only 2M Cholesky (oz2_zpotrf) at width b against the
 * LU2-style oz2_zpotrf2 at (b, B), same matrix. */
static void potrf2_case(const zmat_opts *mo, size_t n, unsigned p, size_t b,
                        size_t B, int run_old)
{
    char lbl[64];
    const mpfr_prec_t wp = (mpfr_prec_t)p + 128;
    mpc_t *A0 = zalloc(n * n, p), *A = zalloc(n * n, p);
    mpc_t *x = zalloc(n, p), *xc = zalloc(n, p), *bv = zalloc(n, p);
    zmat_gen(A0, n, n, mo);
    zmat_rhs(A0, n, n, x, bv, wp, 7u);
    printf("%-24s n=%-6zu p=%-6u b=%-5zu B=%-5zu\n",
           zmat_label(mo, lbl, sizeof lbl), n, p, b, B);
    for (int e = run_old ? 0 : 1; e < 2; e++) {
        for (size_t i = 0; i < n * n; i++) mpc_set(A[i], A0[i], MPC_RNDNN);
        oz2_opts opts; oz2_opts_default(&opts);
        opts.backend = OZ2_FP64; opts.guard_bits = 16;
        oz2_zprof acc; memset(&acc, 0, sizeof acc);
        double t0 = wtime(), tp = 0, ts = 0;
        oz2_zpotrf2_stats st; memset(&st, 0, sizeof st);
        int rc = (e == 0)
            ? oz2_zpotrf_timed(n, A, n, b, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &opts, &tp, &ts, &acc)
            : oz2_zpotrf2_timed(n, A, n, b, B, OZ2_Z2M, &opts, &st, &acc);
        double tt = wtime() - t0;
        if (rc) { printf("    rc=%d\n", rc); continue; }
        for (size_t i = 0; i < n; i++) mpc_set(xc[i], bv[i], MPC_RNDNN);
        oz2_zpotrf_solve(n, A, n, xc);
        double fwd = zmat_fwd_err(xc, x, n);
        double rsd = zmat_rel_resid(A0, n, n, xc, bv, wp);
        double def = llh_defect(A0, A, n, (mpfr_prec_t)p);
        if (e == 0)
            printf("    schur-only  total %8.3f  panel %8.3f  schur %8.3f",
                   tt, tp, ts);
        else
            printf("    potrf2      total %8.3f  setup %.3f fact %.3f inv %.3f l21 %.3f inner %.3f schur %.3f",
                   tt, st.t_setup, st.t_fact, st.t_inv, st.t_l21, st.t_inner, st.t_schur);
        printf("  defect %.3e fwd %.3e resid %.3e\n", def, fwd, rsd);
        fflush(stdout);
    }
    zfree(A0, n * n); zfree(A, n * n);
    zfree(x, n); zfree(xc, n); zfree(bv, n);
}

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "herk";
    long sizes[16], precs[16];
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif

    if (strcmp(mode, "herk") == 0) {
        int ns = parse_list(argc > 2 ? argv[2] : "512,1024", sizes, 16);
        int np = parse_list(argc > 3 ? argv[3] : "212", precs, 16);
        double kf = (argc > 4) ? atof(argv[4]) : 1.0;
        int int8 = (argc > 5 && strcmp(argv[5], "int8") == 0);
        herk_mode(ns, sizes, np, precs, kf, int8);
        return 0;
    }

    int ns = parse_list(argc > 2 ? argv[2] : "1024", sizes, 16);
    unsigned p = (argc > 3) ? (unsigned)strtoul(argv[3], NULL, 10) : 212;
    printf("# complex Ozaki-II Cholesky (A = L L^H), %d threads, binary64\n", nthr);
    printf("# mode=%s\n\n", mode);

    if (strcmp(mode, "potrf2") == 0) {
        /* potrf2 sizes p "b:B,b:B,..." [old=1] */
        const char *cfg = (argc > 4) ? argv[4] : "64:64,128:128,128:512,256:256,256:512";
        int run_old = (argc > 5) ? atoi(argv[5]) : 1;
        for (int is = 0; is < ns; is++) {
            size_t n = (size_t)sizes[is];
            zmat_opts o; zmat_opts_default(&o, ZMAT_HPD_RANDSVD);
            o.kappa = 1e8; o.seed = 20260923u;
            if (n >= 2048) o.nref = 16;
            char buf[256]; strncpy(buf, cfg, sizeof buf - 1); buf[sizeof buf - 1] = 0;
            for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
                size_t bb = strtoul(tok, NULL, 10), BB = bb;
                char *c = strchr(tok, ':'); if (c) BB = strtoul(c + 1, NULL, 10);
                potrf2_case(&o, n, p, bb, BB, run_old);
            }
        }
        return 0;
    }

    if (strcmp(mode, "potrf") == 0) {
        int int8 = (argc > 4 && strcmp(argv[4], "int8") == 0);
        const size_t BS[5] = { 16, 32, 64, 128, 256 };
        for (int is = 0; is < ns; is++) {
            size_t n = (size_t)sizes[is];
            zmat_opts o; zmat_opts_default(&o, ZMAT_HPD_RANDSVD);
            o.kappa = 1e8; o.seed = 20260923u;
            /* the full Haar factor is O(n^3) in MPC and dominates the run at
             * n >= 2048; a fixed number of random reflectors per side gives
             * exactly the same singular values in O(k n^2). */
            if (n >= 2048) o.nref = 16;
            for (int ib = 0; ib < 5; ib++) potrf_case(&o, n, p, BS[ib], int8);
        }
        return 0;
    }

    if (strcmp(mode, "family") == 0) {
        size_t b = (argc > 4) ? (size_t)strtoul(argv[4], NULL, 10) : 128;
        int int8 = (argc > 5 && strcmp(argv[5], "int8") == 0);
        for (int is = 0; is < ns; is++) {
            size_t n = (size_t)sizes[is];
            const double KS[4] = { 1e8, 1e16, 1e24, 1e32 };
            for (int i = 0; i < 4; i++) {
                zmat_opts o; zmat_opts_default(&o, ZMAT_HPD_RANDSVD);
                o.kappa = KS[i]; o.seed = 20260923u;
                potrf_case(&o, n, p, b, int8);
            }
            const double RS[3] = { 0.99, 0.9999, 0.999999 };
            for (int i = 0; i < 3; i++) {
                zmat_opts o; zmat_opts_default(&o, ZMAT_KMS);
                o.rho_abs = RS[i]; o.seed = 20260923u;
                potrf_case(&o, n, p, b, int8);
            }
            for (int tk = 1; tk <= 3; tk++) {
                zmat_opts o; zmat_opts_default(&o, ZMAT_TOEPLITZ_SPD);
                o.tk = tk; o.seed = 20260923u;
                potrf_case(&o, n, p, b, int8);
            }
        }
        return 0;
    }

    fprintf(stderr, "usage: %s herk|potrf|family ...\n", argv[0]);
    return 2;
}
