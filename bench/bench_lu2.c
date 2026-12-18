/* bench_lu2.c -- Lotkin LU: the existing Ozaki-II LU (Schur update only)
 * against oz2_lu2() with the panel / TRSM also on Ozaki-II.
 *
 *   ./bench/bench_lu2 n p b variant[,variant...]
 * variants:
 *   naive    oz2_lu, OpenMP MPFR Schur        (the "full OpenMP" baseline)
 *   ozaki    oz2_lu, Ozaki-II Schur           (the current implementation)
 *   c+c      oz2_lu2, classic panel, classic TRSM  (must match "ozaki")
 *   c+i      classic panel, TRSM by L^{-1} and Ozaki-II  (step 2 alone)
 *   p+c      predicted panel, classic TRSM            (step 1 alone)
 *   p+i      predicted panel + inverse TRSM           (steps 1+2)
 * environment: OZ2_BACKEND=1 (binary64, default) / 0 (INT8),
 *   LU2_LEAF, LU2_PLO, LU2_KMIN, LU2_TAU, LU2_VERBOSE, OZ2_CSV (append)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <limits.h>
#include <mpfr.h>
#include "oz2.h"
#include "oz2_lu2.h"
#include "oz1.h"
#include <gmp.h>

static double now_s(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

static void lotkin(size_t n, mpfr_t *A, unsigned prec)
{
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            mpfr_init2(A[i*n+j], prec);
            mpfr_set_ui(A[i*n+j], 1, MPFR_RNDN);
            if (i) mpfr_div_ui(A[i*n+j], A[i*n+j], (unsigned)(i + j + 1), MPFR_RNDN);
        }
}

/* LU2_MAT=rand: uniform (-1,1) at the full working precision p (fixed seed) */
static void randmat(size_t n, mpfr_t *A, unsigned prec)
{
    gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 20261211);
    for (size_t e = 0; e < n * n; e++) {
        mpfr_init2(A[e], prec); mpfr_urandomb(A[e], rs);
        mpfr_mul_2si(A[e], A[e], 1, MPFR_RNDN); mpfr_sub_ui(A[e], A[e], 1, MPFR_RNDN);
    }
    gmp_randclear(rs);
}
/* Real ill-conditioned families, LU2_MAT=<name>; built at prec+64 bits and
 * rounded once to prec.
 *   randsvd   A = Q1 diag(sigma) Q2, sigma_i = kappa^-(i/(n-1)), Q = product of
 *             ZMAT_NREF (default 16) random Householder reflectors: exact kappa
 *   vander    V_ij = x_i^j, x_i equispaced in [-1,1]   (kappa ~ exponential in n,
 *             row exponent range up to (n-1) log2(n-1) bits)
 *   hilbert   H_ij = 1/(i+j+1)                       (kappa ~ e^{3.5 n})
 *   toeplitz  symmetric banded Toeplitz of the symbol (2-2cos t)^k, k=ZMAT_TK
 *             (default 3): t_m = (-1)^m C(2k,k+m), kappa ~ n^{2k}
 *   wilkinson GEPP worst case: 1 on the diagonal and last column, -1 below
 *             (growth 2^{n-1}; well conditioned)                              */
static const char *mat_name(void) { const char *e = getenv("LU2_MAT"); return e ? e : "lotkin"; }
static double g_kappa = -1;
static void householder_apply(size_t n, mpfr_t *M, int left, unsigned wp, gmp_randstate_t rs)
{
    mpfr_t *v = malloc(n * sizeof(mpfr_t)), vv;
    for (size_t i = 0; i < n; i++) { mpfr_init2(v[i], wp); mpfr_urandomb(v[i], rs);
        mpfr_mul_2si(v[i], v[i], 1, MPFR_RNDN); mpfr_sub_ui(v[i], v[i], 1, MPFR_RNDN); }
    mpfr_init2(vv, wp); mpfr_set_zero(vv, 1);
    for (size_t i = 0; i < n; i++) mpfr_fma(vv, v[i], v[i], vv, MPFR_RNDN);
    mpfr_ui_div(vv, 2, vv, MPFR_RNDN);              /* 2 / v'v */
    #pragma omp parallel
    {
        mpfr_t s, t; mpfr_init2(s, wp); mpfr_init2(t, wp);
        #pragma omp for schedule(static)
        for (size_t j = 0; j < n; j++) {           /* column j (left) or row j (right) */
            mpfr_set_zero(s, 1);
            for (size_t i = 0; i < n; i++)
                mpfr_fma(s, v[i], left ? M[i*n+j] : M[j*n+i], s, MPFR_RNDN);
            mpfr_mul(s, s, vv, MPFR_RNDN);
            for (size_t i = 0; i < n; i++) {
                mpfr_ptr m = left ? M[i*n+j] : M[j*n+i];
                mpfr_mul(t, s, v[i], MPFR_RNDN); mpfr_sub(m, m, t, MPFR_RNDN);
            }
        }
        mpfr_clear(s); mpfr_clear(t);
    }
    for (size_t i = 0; i < n; i++) mpfr_clear(v[i]);
    free(v); mpfr_clear(vv);
}
static int illmat(size_t n, mpfr_t *A, unsigned prec)
{
    const char *m = mat_name(); unsigned wp = prec + 64;
    mpfr_t *W = malloc(n * n * sizeof(mpfr_t));
    for (size_t e = 0; e < n * n; e++) { mpfr_init2(W[e], wp); mpfr_set_zero(W[e], 1); }
    if (!strcmp(m, "randsvd")) {
        double kap = getenv("ZMAT_KAPPA") ? atof(getenv("ZMAT_KAPPA")) : 1e16;
        int nref = getenv("ZMAT_NREF") ? atoi(getenv("ZMAT_NREF")) : 16;
        mpfr_t lk; mpfr_init2(lk, wp); mpfr_set_d(lk, kap, MPFR_RNDN); mpfr_log2(lk, lk, MPFR_RNDN);
        for (size_t i = 0; i < n; i++) {           /* sigma_i = 2^(-log2(kappa) i/(n-1)) */
            mpfr_mul_si(W[i*n+i], lk, -(long)i, MPFR_RNDN);
            mpfr_div_ui(W[i*n+i], W[i*n+i], n > 1 ? (unsigned long)(n - 1) : 1, MPFR_RNDN);
            mpfr_exp2(W[i*n+i], W[i*n+i], MPFR_RNDN);
        }
        mpfr_clear(lk);
        gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 20261218);
        for (int k = 0; k < nref; k++) { householder_apply(n, W, 1, wp, rs); householder_apply(n, W, 0, wp, rs); }
        gmp_randclear(rs);
        g_kappa = kap;
    } else if (!strcmp(m, "vander")) {
        for (size_t i = 0; i < n; i++) {
            mpfr_t x; mpfr_init2(x, wp);
            mpfr_set_si(x, 2 * (long)i - (long)(n - 1), MPFR_RNDN);  /* (2i-(n-1))/(n-1) */
            if (n > 1) mpfr_div_ui(x, x, n - 1, MPFR_RNDN);
            mpfr_set_ui(W[i*n], 1, MPFR_RNDN);
            for (size_t j = 1; j < n; j++) mpfr_mul(W[i*n+j], W[i*n+j-1], x, MPFR_RNDN);
            mpfr_clear(x);
        }
    } else if (!strcmp(m, "hilbert")) {
        for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++)
            { mpfr_set_ui(W[i*n+j], 1, MPFR_RNDN); mpfr_div_ui(W[i*n+j], W[i*n+j], i + j + 1, MPFR_RNDN); }
    } else if (!strcmp(m, "toeplitz")) {
        int k = getenv("ZMAT_TK") ? atoi(getenv("ZMAT_TK")) : 3;
        mpz_t c; mpz_init(c);
        for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++) {
            long d = (long)i - (long)j; if (d < -k || d > k) continue;
            mpz_bin_uiui(c, 2 * k, k + (d < 0 ? -d : d));
            mpfr_set_z(W[i*n+j], c, MPFR_RNDN);
            if (d & 1) mpfr_neg(W[i*n+j], W[i*n+j], MPFR_RNDN);
        }
        mpz_clear(c);
    } else if (!strcmp(m, "wilkinson")) {
        for (size_t i = 0; i < n; i++) for (size_t j = 0; j < n; j++)
            mpfr_set_si(W[i*n+j], (i == j || j == n - 1) ? 1 : (j < i ? -1 : 0), MPFR_RNDN);
    } else {
        fprintf(stderr, "unknown LU2_MAT=%s\n", m); return -1;
    }
    for (size_t e = 0; e < n * n; e++) { mpfr_init2(A[e], prec); mpfr_set(A[e], W[e], MPFR_RNDN); mpfr_clear(W[e]); }
    free(W);
    return 0;
}
/* log2(max|a|/min|a|) over the nonzeros, overall and worst row */
static void exp_ranges(size_t n, mpfr_t *A, double *all, double *row)
{
    long gmax = LONG_MIN, gmin = LONG_MAX, rmax = 0;
    for (size_t i = 0; i < n; i++) {
        long mx = LONG_MIN, mn = LONG_MAX;
        for (size_t j = 0; j < n; j++) { if (mpfr_zero_p(A[i*n+j])) continue;
            long e = mpfr_get_exp(A[i*n+j]); if (e > mx) mx = e; if (e < mn) mn = e; }
        if (mx == LONG_MIN) continue;
        if (mx - mn > rmax) rmax = mx - mn;
        if (mx > gmax) gmax = mx;
        if (mn < gmin) gmin = mn;
    }
    *all = (double)(gmax - gmin); *row = (double)rmax;
}
static void genmat(size_t n, mpfr_t *A, unsigned prec)
{
    const char *m = mat_name();
    if (!strcmp(m, "rand")) randmat(n, A, prec);
    else if (!strcmp(m, "lotkin")) lotkin(n, A, prec);
    else if (illmat(n, A, prec)) exit(1);
}

static int dcmp(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

static double correct_bits(size_t n, const mpfr_t *x)
{
    mpfr_prec_t pr = mpfr_get_prec(x[0]);
    double worst = (double)pr;
    mpfr_t d; mpfr_init2(d, pr + 8);
    for (size_t i = 0; i < n; i++) {
        mpfr_sub_ui(d, x[i], 1, MPFR_RNDN);
        double e = mpfr_zero_p(d) ? (double)pr : -(double)mpfr_get_exp(d) + 1.0;
        if (e < worst) worst = e;
    }
    mpfr_clear(d);
    return worst;
}

int main(int argc, char **argv)
{
    size_t n = argc > 1 ? atol(argv[1]) : 256;
    unsigned p = argc > 2 ? atoi(argv[2]) : 1600;
    size_t b = argc > 3 ? atol(argv[3]) : 64;
    const char *vlist = argc > 4 ? argv[4] : "ozaki,p+i";

    oz2_opts opts; oz2_opts_default(&opts);
    { const char *e = getenv("OZ2_BACKEND"); opts.backend = (e && atoi(e) == 0) ? OZ2_AMX_INT8 : OZ2_FP64; }
    oz2_lu2_opts lo; oz2_lu2_opts_default(&lo);
    { const char *e;
      if ((e = getenv("LU2_LEAF"))) lo.leaf = atol(e);
      if ((e = getenv("LU2_PLO"))) lo.plo = atoi(e);
      if ((e = getenv("LU2_KMIN"))) lo.kmin = atol(e);
      if ((e = getenv("LU2_TAU"))) lo.tau = atof(e);
      if ((e = getenv("LU2_MARGIN"))) lo.plo_margin = atoi(e);
      if ((e = getenv("LU2_VERBOSE"))) lo.verbose = atoi(e);
      if ((e = getenv("LU2_XBITS"))) lo.xbits = atoi(e);
      if ((e = getenv("LU2_NBOUT"))) lo.nb_outer = atol(e);
      if ((e = getenv("LU2_ENGINE"))) lo.engine = atoi(e); }
    const char *eng = lo.engine == OZ2_ENGINE_OZ1 ? "oz1" : lo.engine == OZ2_ENGINE_STRASSEN ? "str" : "oz2";

    mpfr_t *A0 = malloc(n * n * sizeof(mpfr_t));
    genmat(n, A0, p);
    mpfr_t *bv = malloc(n * sizeof(mpfr_t));
    {
        mpfr_t acc; mpfr_init2(acc, p + 128);
        for (size_t i = 0; i < n; i++) {
            mpfr_set_zero(acc, 1);
            for (size_t j = 0; j < n; j++) mpfr_add(acc, acc, A0[i*n+j], MPFR_RNDN);
            mpfr_init2(bv[i], p); mpfr_set(bv[i], acc, MPFR_RNDN);
        }
        mpfr_clear(acc);
    }
    { double ea, er; exp_ranges(n, A0, &ea, &er);
      printf("# matrix %s kappa=%.3g exp.range=%.0f row.exp.range=%.0f\n", mat_name(), g_kappa, ea, er); }
    printf("# %s n=%zu p=%u b=%zu B=%zu engine=%s backend=%s leaf=%zu kmin=%zu\n",
           mat_name(), n, p, b, lo.nb_outer, eng,
           opts.backend == OZ2_FP64 ? "fp64" : "int8", lo.leaf, lo.kmin);

    {   /* warm-up: thread pools, OpenBLAS, AMX permission */
        size_t nw = 64; mpfr_t *W = malloc(nw * nw * sizeof(mpfr_t)); int iw[64];
        lotkin(nw, W, p);
        oz2_lu_timed(nw, W, nw, iw, 16, OZ2_LU_SCHUR_OZAKI, &opts, NULL, NULL);
        for (size_t e = 0; e < nw * nw; e++) mpfr_clear(W[e]);
        free(W);
    }
    /* LU2_FACTCHECK=1: reference factors by the plain MPFR LU (same b) at
     * precision 2p on the same p-bit matrix; each variant's L and U are
     * then compared entry by entry (relative, in bits). */
    mpfr_t *Aref = NULL; int *pref = NULL;
    if (getenv("LU2_FACTCHECK")) {
        Aref = malloc(n * n * sizeof(mpfr_t)); pref = malloc(n * sizeof(int));
        for (size_t e = 0; e < n * n; e++) { mpfr_init2(Aref[e], 2 * p); mpfr_set(Aref[e], A0[e], MPFR_RNDN); }
        oz2_lu_timed(n, Aref, n, pref, b, OZ2_LU_SCHUR_NAIVE, &opts, NULL, NULL);
    }
    char *vl = strdup(vlist);
    for (char *v = strtok(vl, ","); v; v = strtok(NULL, ",")) {
        mpfr_t *A = malloc(n * n * sizeof(mpfr_t));
        for (size_t e = 0; e < n * n; e++) { mpfr_init2(A[e], p); mpfr_set(A[e], A0[e], MPFR_RNDN); }
        int *ipiv = malloc(n * sizeof(int));
        oz2_lu2_stats st; memset(&st, 0, sizeof st);
        double tp = 0, ts = 0;
        int rc;
        /* GPU: one untimed pass first, so that the grow-only pinned/device
         * buffers (and cuBLAS) are set up outside the measurement */
        const int warm = getenv("OZ2_GPU") && atoi(getenv("OZ2_GPU")) && strcmp(v, "naive") && !getenv("LU2_NOWARM");
        double tt = 0;
        for (int rep = warm ? 0 : 1; rep <= 1; rep++) {
        if (rep == 1 && warm) {
            for (size_t e = 0; e < n * n; e++) mpfr_set(A[e], A0[e], MPFR_RNDN);
            memset(&st, 0, sizeof st); tp = ts = 0;
        }
        memset(&oz1_prof_total, 0, sizeof oz1_prof_total);
        double t0 = now_s();
        if (!strcmp(v, "naive") || !strcmp(v, "ozaki")) {
            rc = oz2_lu_timed(n, A, n, ipiv, b,
                              !strcmp(v, "naive") ? OZ2_LU_SCHUR_NAIVE : OZ2_LU_SCHUR_OZAKI,
                              &opts, &tp, &ts);
        } else {
            oz2_lu2_opts l2 = lo;
            l2.panel = (v[0] == 'p') ? OZ2_PANEL_PRED : OZ2_PANEL_CLASSIC;
            l2.trsm  = (v[2] == 'i') ? OZ2_TRSM_INV : OZ2_TRSM_CLASSIC;
            /* a trailing 'L' selects the Crout (left-looking) form */
            l2.form  = (v[3] == 'L') ? OZ2_FORM_CROUT : OZ2_FORM_RIGHT;
            rc = oz2_lu2(n, A, n, ipiv, b, &opts, &l2, &st);
        }
        tt = now_s() - t0;
        }
        if (rc) { printf("%-6s FAILED rc=%d\n", v, rc); continue; }
        mpfr_t *x = malloc(n * sizeof(mpfr_t));
        for (size_t i = 0; i < n; i++) { mpfr_init2(x[i], p); mpfr_set(x[i], bv[i], MPFR_RNDN); }
        oz2_lu_solve(n, A, n, ipiv, x);
        double bits = correct_bits(n, x);
        if (Aref) {
            int same = !memcmp(ipiv, pref, n * sizeof(int));
            double *bu = malloc(n * n * sizeof(double)), *bl = malloc(n * n * sizeof(double));
            size_t nu = 0, nl = 0;
            mpfr_t d; mpfr_init2(d, 2 * p + 8);
            double diagmin = 1e9;
            for (size_t i = 0; i < n; i++)
                for (size_t j = 0; j < n; j++) {
                    mpfr_srcptr r = Aref[i*n+j];
                    if (mpfr_zero_p(r)) continue;
                    mpfr_sub(d, A[i*n+j], r, MPFR_RNDN);
                    double bt = mpfr_zero_p(d) ? (double)p : (double)(mpfr_get_exp(r) - mpfr_get_exp(d));
                    if (j >= i) bu[nu++] = bt; else bl[nl++] = bt;
                    if (i == j && bt < diagmin) diagmin = bt;
                }
            mpfr_clear(d);
            qsort(bu, nu, sizeof(double), dcmp); qsort(bl, nl, sizeof(double), dcmp);
            printf("       factors vs 2p ref (pivots %s): U min %.1f med %.1f | diag(U) min %.1f | L min %.1f med %.1f\n",
                   same ? "same" : "DIFFER", bu[0], bu[nu / 2], diagmin, bl[0], bl[nl / 2]);
            free(bu); free(bl);
        }
        if (!strcmp(v, "naive") || !strcmp(v, "ozaki")) {
            printf("%-6s n=%zu p=%u b=%zu : %9.3f s  panel %8.3f  schur %8.3f   bits %7.1f\n",
                   v, n, p, b, tt, tp, ts, bits);
        } else {
            printf("%-6s %s n=%zu p=%u b=%zu B=%zu : %9.3f s  pred %7.3f fact %7.3f lb %7.3f clas %7.3f "
                   "swap %6.3f trsm %7.3f schur %7.3f  bits %7.1f  fb %d/%d retry %d plo %u max|l| %.6f\n",
                   v, eng, n, p, b, lo.nb_outer, tt, st.t_pred, st.t_fact, st.t_lb, st.t_panel_classic,
                   st.t_laswp, st.t_trsm, st.t_schur, bits, st.nfallback, st.npanel,
                   st.nretry, st.plo_max, st.maxl);
            if (lo.engine == OZ2_ENGINE_OZ1)
                printf("       oz1: split %.3f gemm %.3f acc %.3f out %.3f  calls %ld  %.1f GF/s\n",
                       oz1_prof_total.t_split, oz1_prof_total.t_gemm, oz1_prof_total.t_acc,
                       oz1_prof_total.t_out, oz1_prof_total.ngemm,
                       oz1_prof_total.t_gemm > 0 ? oz1_prof_total.flops / oz1_prof_total.t_gemm * 1e-9 : 0.0);
        }
        fflush(stdout);
        const char *csv = getenv("OZ2_CSV");
        if (csv) {
            FILE *f = fopen(csv, "a");
            if (f) {
                fprintf(f, "%s,%s,%s,%zu,%u,%zu,%zu,%s,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%d,%d,%d,%u,%.6f\n",
                        mat_name(), (!strcmp(v, "naive") || !strcmp(v, "ozaki")) ? "-" : eng,
                        v, n, p, b, lo.nb_outer, opts.backend == OZ2_FP64 ? "fp64" : "int8", lo.leaf, tt,
                        tp, ts, st.t_pred, st.t_fact, st.t_lb, st.t_panel_classic + st.t_laswp,
                        st.t_trsm, st.t_schur, bits, st.nfallback, st.npanel, st.nretry,
                        st.plo_max, st.maxl);
                fclose(f);
            }
        }
        for (size_t i = 0; i < n; i++) mpfr_clear(x[i]);
        free(x);
        for (size_t e = 0; e < n * n; e++) mpfr_clear(A[e]);
        free(A); free(ipiv);
    }
    return 0;
}
