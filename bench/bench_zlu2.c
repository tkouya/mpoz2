/* bench_zlu2.c -- complex Lotkin LU: the existing complex Ozaki-II LU
 * (Schur update only, oz2_zlu) against oz2_zlu2() with the panel and the
 * TRSM also on the complex Ozaki-II product.
 *
 * Complex Lotkin matrix: row 0 all ones, a_ij = 1/(i + j + 1 + s*I) for
 * i >= 1 (0-indexed), s = ZLOTKIN_SHIFT (default 0.5): the Lotkin matrix
 * with its Cauchy nodes moved off the real axis.  x = (1+I)(1,...,1).
 *
 *   ./bench/bench_zlu2 n p b variant[,variant...]
 * variants: naive | ozaki | c+c | c+i | p+c | p+i      (cf. bench_lu2.c)
 * environment: ZMTH=2 (2M, default) | 1 (3M) | 3 (2M/3M hybrid) | 0 (4M), OZ2_BACKEND=1|0,
 *   LU2_NBOUT (outer block, two-level), LU2_* as in bench_lu2, OZ2_CSV
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "oz2_complex.h"
#include "oz1.h"
#include "zmatgen.h"
#include <gmp.h>

static double now_s(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

static void zlotkin(size_t n, mpc_t *A, mpfr_prec_t prec, double shift)
{
    mpc_t d; mpc_init2(d, prec + 64);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            mpc_init2(A[i*n+j], prec);
            if (i == 0) { mpc_set_ui(A[i*n+j], 1, MPC_RNDNN); continue; }
            mpc_set_d_d(d, (double)(i + j + 1), shift, MPC_RNDNN);
            mpc_ui_div(A[i*n+j], 1, d, MPC_RNDNN);
        }
    mpc_clear(d);
}

/* LU2_MAT=rand: real and imaginary parts uniform (-1,1) at full precision */
static int use_rand(void) { const char *e = getenv("LU2_MAT"); return e && (!strcmp(e, "rand") || !strcmp(e, "ties")); }
/* LU2_MAT=ties: random, then every odd row is its predecessor scaled by
 * (1 + d) plus d times its own random entries, d = 2^-ZTIES_EXP (default 80):
 * pivot candidates whose moduli agree to far more than 53 bits, so the
 * binary64 pivot prediction cannot tell them apart */
static int use_ties(void) { const char *e = getenv("LU2_MAT"); return e && !strcmp(e, "ties"); }
static void zties(size_t n, mpc_t *A, mpfr_prec_t prec)
{
    long ex = getenv("ZTIES_EXP") ? atol(getenv("ZTIES_EXP")) : 80;
    mpc_t t; mpc_init2(t, prec + 64);
    for (size_t i = 1; i < n; i += 2)
        for (size_t j = 0; j < n; j++) {
            mpc_mul_2si(t, A[i * n + j], -ex, MPC_RNDNN);          /* d * own */
            mpc_add(t, t, A[(i - 1) * n + j], MPC_RNDNN);           /* + prev */
            mpc_t u; mpc_init2(u, prec + 64);
            mpc_mul_2si(u, A[(i - 1) * n + j], -ex, MPC_RNDNN);     /* + d * prev */
            mpc_add(t, t, u, MPC_RNDNN); mpc_clear(u);
            mpc_set(A[i * n + j], t, MPC_RNDNN);
        }
    mpc_clear(t);
}
/* LU2_CHECK=1: log2 of the backward error ||PA - LU||_inf / ||A||_inf, the
 * residual accumulated at prec + 64 and the norms kept in MPFR (no binary64
 * underflow at very high precision); NAN if some entry is not finite */
static double zlu_backward(size_t n, const mpc_t *A0, const mpc_t *F, const int *ipiv, mpfr_prec_t p)
{
    mpfr_prec_t wp = p + 64;
    size_t *perm = malloc(n * sizeof(size_t));
    for (size_t i = 0; i < n; i++) perm[i] = i;
    for (size_t a = 0; a < n; a++) { size_t c = (size_t)ipiv[a], t = perm[a]; perm[a] = perm[c]; perm[c] = t; }
    mpfr_t rmax, amax; mpfr_init2(rmax, 64); mpfr_init2(amax, 64);
    mpfr_set_zero(rmax, 1); mpfr_set_zero(amax, 1);
    int bad = 0;
#pragma omp parallel
    {
        mpc_t acc, pr; mpc_init2(acc, wp); mpc_init2(pr, wp);
        mpfr_t ab, rs, as; mpfr_init2(ab, 64); mpfr_init2(rs, 64); mpfr_init2(as, 64);
#pragma omp for schedule(dynamic, 4)
        for (long ii = 0; ii < (long)n; ii++) {
            size_t i = (size_t)ii;
            mpfr_set_zero(rs, 1); mpfr_set_zero(as, 1);
            for (size_t j = 0; j < n; j++) {
                size_t kmax = i < j ? i : j;
                mpc_set(acc, A0[perm[i] * n + j], MPC_RNDNN);
                for (size_t k = 0; k < kmax; k++) {
                    mpc_mul(pr, F[i * n + k], F[k * n + j], MPC_RNDNN);
                    mpc_sub(acc, acc, pr, MPC_RNDNN);
                }
                if (i <= j) mpc_sub(acc, acc, F[i * n + j], MPC_RNDNN);          /* L_ii = 1 */
                else { mpc_mul(pr, F[i * n + j], F[j * n + j], MPC_RNDNN); mpc_sub(acc, acc, pr, MPC_RNDNN); }
                mpc_abs(ab, acc, MPFR_RNDU); mpfr_add(rs, rs, ab, MPFR_RNDU);
                mpc_abs(ab, A0[perm[i] * n + j], MPFR_RNDU); mpfr_add(as, as, ab, MPFR_RNDU);
            }
#pragma omp critical
            {
                if (!mpfr_number_p(rs)) bad = 1;
                else { if (mpfr_cmp(rs, rmax) > 0) mpfr_set(rmax, rs, MPFR_RNDU);
                       if (mpfr_cmp(as, amax) > 0) mpfr_set(amax, as, MPFR_RNDU); }
            }
        }
        mpc_clear(acc); mpc_clear(pr); mpfr_clear(ab); mpfr_clear(rs); mpfr_clear(as);
    }
    free(perm);
    double r;
    if (bad) r = NAN;
    else if (mpfr_zero_p(rmax)) r = -INFINITY;
    else { mpfr_div(rmax, rmax, amax, MPFR_RNDU); mpfr_log2(rmax, rmax, MPFR_RNDU); r = mpfr_get_d(rmax, MPFR_RNDU); }
    mpfr_clear(rmax); mpfr_clear(amax);
    return r;
}
/* LU2_MAT=randsvd|kms|cauchy|ozrand|nearreal|vander|hilbert|wilkinson|hpd|toeplitz */
static int zmat_kind_env(void)
{
    static const char *nm[] = { "randsvd", "kms", "cauchy", "ozrand", "nearreal",
                                "vander", "hilbert", "wilkinson", "hpd", "toeplitz" };
    const char *e = getenv("LU2_MAT");
    if (!e) return -1;
    for (int k = 0; k < (int)(sizeof nm / sizeof nm[0]); k++) if (!strcmp(e, nm[k])) return k;
    return -1;
}
static void zrandmat(size_t n, mpc_t *A, mpfr_prec_t prec)
{
    gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 20261211);
    for (size_t e = 0; e < n * n; e++) {
        mpc_init2(A[e], prec); mpc_urandom(A[e], rs);
        mpc_mul_2si(A[e], A[e], 1, MPC_RNDNN); mpc_sub_ui(A[e], A[e], 1, MPC_RNDNN);
        mpfr_sub_ui(mpc_imagref(A[e]), mpc_imagref(A[e]), 1, MPFR_RNDN);
    }
    gmp_randclear(rs);
}

/* correct bits of x against 1+I, relative */
static double correct_bits(size_t n, const mpc_t *x)
{
    mpfr_prec_t pr = mpfr_get_prec(mpc_realref(x[0]));
    double worst = (double)pr;
    mpc_t d; mpc_init2(d, pr + 8);
    mpfr_t a; mpfr_init2(a, 64);
    for (size_t i = 0; i < n; i++) {
        mpc_sub_ui(d, x[i], 1, MPC_RNDNN);
        mpfr_sub_ui(mpc_imagref(d), mpc_imagref(d), 1, MPFR_RNDN);
        mpc_abs(a, d, MPFR_RNDN);
        double e = mpfr_zero_p(a) ? (double)pr : -(double)mpfr_get_exp(a) + 1.0 + 0.5; /* /|1+I| */
        if (e < worst) worst = e;
    }
    mpc_clear(d); mpfr_clear(a);
    return worst;
}

int main(int argc, char **argv)
{
    size_t n = argc > 1 ? atol(argv[1]) : 256;
    unsigned p = argc > 2 ? atoi(argv[2]) : 1600;
    size_t b = argc > 3 ? atol(argv[3]) : 64;
    const char *vlist = argc > 4 ? argv[4] : "ozaki,p+i";
    double shift = getenv("ZLOTKIN_SHIFT") ? atof(getenv("ZLOTKIN_SHIFT")) : 0.5;

    oz2_opts opts; oz2_opts_default(&opts);
    { const char *e = getenv("OZ2_BACKEND"); opts.backend = (e && atoi(e) == 0) ? OZ2_AMX_INT8 : OZ2_FP64; }
    oz2_zmethod mth = OZ2_Z2M;
    { const char *e = getenv("ZMTH"); if (e) mth = (oz2_zmethod)atoi(e); }
    oz2_lu2_opts lo; oz2_lu2_opts_default(&lo);
    { const char *e;
      if ((e = getenv("LU2_PLO"))) lo.plo = atoi(e);
      if ((e = getenv("LU2_KMIN"))) lo.kmin = atol(e);
      if ((e = getenv("LU2_TAU"))) lo.tau = atof(e);
      if ((e = getenv("LU2_MARGIN"))) lo.plo_margin = atoi(e);
      if ((e = getenv("LU2_VERBOSE"))) lo.verbose = atoi(e);
      if ((e = getenv("LU2_XBITS"))) lo.xbits = atoi(e);
      if ((e = getenv("LU2_NBOUT"))) lo.nb_outer = atol(e);
      if ((e = getenv("LU2_ENGINE"))) lo.engine = atoi(e); }
    const char *eng = lo.engine == OZ2_ENGINE_OZ1 ? "oz1" : "oz2";

    mpc_t *A0 = malloc(n * n * sizeof(mpc_t));
    char mlabel[96] = "";
    int zk = zmat_kind_env();
    if (zk >= 0) {
        /* LU2_MAT=<zmatgen family>: ill-conditioned test matrices other than
         * Lotkin; parameters from ZMAT_KAPPA, ZMAT_NREF, ZMAT_TK, ZMAT_ALPHA,
         * ZMAT_CSHIFT, ZMAT_RHO */
        zmat_opts mo; zmat_opts_default(&mo, (zmat_kind)zk);
        const char *e;
        if ((e = getenv("ZMAT_KAPPA")))  mo.kappa = atof(e);
        mo.nref = n > 256 ? 8 : 0;       /* full Haar is O(n^3) in MPC */
        if ((e = getenv("ZMAT_NREF")))   mo.nref = atoi(e);
        if ((e = getenv("ZMAT_TK")))     mo.tk = atoi(e);
        if ((e = getenv("ZMAT_ALPHA")))  mo.alpha = atof(e);
        if ((e = getenv("ZMAT_CSHIFT"))) mo.cshift = atof(e);
        if ((e = getenv("ZMAT_RHO")))    mo.rho_abs = atof(e);
        for (size_t e2 = 0; e2 < n * n; e2++) mpc_init2(A0[e2], p);
        double tg = now_s();
        if (zmat_gen(A0, n, n, &mo)) { fprintf(stderr, "zmat_gen failed\n"); return 1; }
        tg = now_s() - tg;
        zmat_label(&mo, mlabel, sizeof mlabel);
        printf("# matrix %s kappa=%.3g exp.range=%.0f row.exp.range(max/med)=%.0f/%.0f gen %.1f s\n",
               mlabel, zmat_kappa_exact(n, &mo), zmat_exp_range(A0, n, n),
               zmat_row_exp_range(A0, n, n, 1.0), zmat_row_exp_range(A0, n, n, 0.5), tg);
    } else if (use_rand()) { zrandmat(n, A0, p); if (use_ties()) zties(n, A0, p); }
    else zlotkin(n, A0, p, shift);
    const int check = getenv("LU2_CHECK") && atoi(getenv("LU2_CHECK"));
    int *ipiv_ref = NULL;
    mpc_t *bv = malloc(n * sizeof(mpc_t));
    {
        mpc_t acc, xt; mpc_init2(acc, p + 128); mpc_init2(xt, p + 128);
        mpc_set_ui_ui(xt, 1, 1, MPC_RNDNN);
        for (size_t i = 0; i < n; i++) {
            mpc_set_ui(acc, 0, MPC_RNDNN);
            for (size_t j = 0; j < n; j++) mpc_add(acc, acc, A0[i*n+j], MPC_RNDNN);
            mpc_mul(acc, acc, xt, MPC_RNDNN);
            mpc_init2(bv[i], p); mpc_set(bv[i], acc, MPC_RNDNN);
        }
        mpc_clear(acc); mpc_clear(xt);
    }
    printf("# complex %s n=%zu p=%u b=%zu B=%zu shift=%g engine=%s method=%s backend=%s\n",
           zk >= 0 ? mlabel : use_ties() ? "ties" : use_rand() ? "rand" : "Lotkin", n, p, b, lo.nb_outer, shift, eng,
           lo.engine == OZ2_ENGINE_OZ1 ? "oz1-3M" : oz2_zmethod_name(mth),
           opts.backend == OZ2_FP64 ? "fp64" : "int8");
    {   /* warm-up */
        size_t nw = 32; mpc_t *W = malloc(nw * nw * sizeof(mpc_t)); int iw[32];
        zlotkin(nw, W, p, shift);
        oz2_zlu_timed(nw, W, nw, iw, 16, OZ2_LU_SCHUR_OZAKI, mth, &opts, NULL, NULL, NULL);
        for (size_t e = 0; e < nw * nw; e++) mpc_clear(W[e]);
        free(W);
    }

    char *vl = strdup(vlist);
    for (char *v = strtok(vl, ","); v; v = strtok(NULL, ",")) {
        mpc_t *A = malloc(n * n * sizeof(mpc_t));
        for (size_t e = 0; e < n * n; e++) { mpc_init2(A[e], p); mpc_set(A[e], A0[e], MPC_RNDNN); }
        int *ipiv = malloc(n * sizeof(int));
        oz2_lu2_stats st; memset(&st, 0, sizeof st);
        double tp = 0, ts = 0;
        int rc;
        /* GPU: one untimed pass first, so that the grow-only pinned/device
         * buffers (and cuBLAS) are set up outside the measurement */
        const int old = !strcmp(v, "naive") || !strcmp(v, "ozaki");
        const int warm = getenv("OZ2_GPU") && atoi(getenv("OZ2_GPU")) && strcmp(v, "naive") && !getenv("LU2_NOWARM");
        double tt = 0;
        for (int rep = warm ? 0 : 1; rep <= 1; rep++) {
        if (rep == 1 && warm) {
            for (size_t e = 0; e < n * n; e++) mpc_set(A[e], A0[e], MPC_RNDNN);
            memset(&st, 0, sizeof st); tp = ts = 0;
        }
        memset(&oz1_prof_total, 0, sizeof oz1_prof_total);
        double t0 = now_s();
        if (old) {
            rc = oz2_zlu_timed(n, A, n, ipiv, b,
                               !strcmp(v, "naive") ? OZ2_LU_SCHUR_NAIVE : OZ2_LU_SCHUR_OZAKI,
                               mth, &opts, &tp, &ts, NULL);
        } else {
            oz2_lu2_opts l2 = lo;
            l2.panel = (v[0] == 'p') ? OZ2_PANEL_PRED : OZ2_PANEL_CLASSIC;
            l2.trsm  = (v[2] == 'i') ? OZ2_TRSM_INV : OZ2_TRSM_CLASSIC;
            l2.form  = (v[3] == 'L') ? OZ2_FORM_CROUT : OZ2_FORM_RIGHT;
            rc = oz2_zlu2(n, A, n, ipiv, b, mth, &opts, &l2, &st);
        }
        tt = now_s() - t0;
        }
        if (rc) { printf("%-6s FAILED rc=%d\n", v, rc); continue; }
        mpc_t *x = malloc(n * sizeof(mpc_t));
        for (size_t i = 0; i < n; i++) { mpc_init2(x[i], p); mpc_set(x[i], bv[i], MPC_RNDNN); }
        oz2_zlu_solve(n, A, n, ipiv, x);
        double bits = correct_bits(n, x);
        if (old)
            printf("%-6s n=%zu p=%u b=%zu : %9.3f s  panel %8.3f  schur %8.3f   bits %7.1f\n",
                   v, n, p, b, tt, tp, ts, bits);
        else
            printf("%-6s %s n=%zu p=%u b=%zu B=%zu : %9.3f s  pred %7.3f fact %7.3f lb %7.3f clas %7.3f "
                   "swap %6.3f trsm %7.3f schur %7.3f  bits %7.1f  fb %d/%d retry %d plo %u max|l| %.6f\n",
                   v, eng, n, p, b, lo.nb_outer, tt, st.t_pred, st.t_fact, st.t_lb, st.t_panel_classic,
                   st.t_laswp, st.t_trsm, st.t_schur, bits, st.nfallback, st.npanel,
                   st.nretry, st.plo_max, st.maxl);
        if (!old && lo.engine == OZ2_ENGINE_OZ1)
            printf("       oz1: split %.3f gemm %.3f acc %.3f out %.3f  calls %ld  %.1f GF/s\n",
                   oz1_prof_total.t_split, oz1_prof_total.t_gemm, oz1_prof_total.t_acc,
                   oz1_prof_total.t_out, oz1_prof_total.ngemm,
                   oz1_prof_total.t_gemm > 0 ? oz1_prof_total.flops / oz1_prof_total.t_gemm * 1e-9 : 0.0);
        fflush(stdout);
        const char *csv = getenv("OZ2_CSV");
        if (csv) {
            FILE *f = fopen(csv, "a");
            if (f) {
                fprintf(f, "%s,%s,%s,%zu,%u,%zu,%zu,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%d,%d,%d,%u,%.6f\n",
                        zk >= 0 ? mlabel : use_ties() ? "ties" : use_rand() ? "rand" : "lotkin", old ? "-" : eng,
                        v, n, p, b, lo.nb_outer, (!old && lo.engine == OZ2_ENGINE_OZ1) ? "oz1-3M" : oz2_zmethod_name(mth),
                        opts.backend == OZ2_FP64 ? "fp64" : "int8", tt, tp, ts,
                        st.t_pred, st.t_fact, st.t_lb, st.t_panel_classic + st.t_laswp,
                        st.t_trsm, st.t_schur, bits, st.nfallback, st.npanel, st.nretry,
                        st.plo_max, st.maxl);
                fclose(f);
            }
        }
        if (check) {
            double t0c = now_s();
            double leta = zlu_backward(n, A0, A, ipiv, p);
            int nd = 0;
            if (!ipiv_ref) { ipiv_ref = malloc(n * sizeof(int)); memcpy(ipiv_ref, ipiv, n * sizeof(int)); }
            else for (size_t i = 0; i < n; i++) nd += ipiv[i] != ipiv_ref[i];
            printf("  check %-6s: ||PA-LU||/||A|| = 2^%.1f (u_p = 2^-%u)  pivots differing from first variant %d/%zu  (%.1f s)\n",
                   v, leta, p, nd, n, now_s() - t0c);
            fflush(stdout);
        }
        for (size_t i = 0; i < n; i++) mpc_clear(x[i]);
        free(x);
        for (size_t e = 0; e < n * n; e++) mpc_clear(A[e]);
        free(A); free(ipiv);
    }
    return 0;
}
