/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_gemm.c -- driver for the Ozaki-II multiple-precision GEMM.
 *              Two backends: AMX-INT8 tiles, or binary64 DGEMM (the CPU
 *              construction of the original Ozaki scheme II paper). */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cblas.h>
#include "oz2_internal.h"
#include "oz2_gpu.h"
extern void openblas_set_num_threads(int);
extern int  openblas_get_num_threads(void);
#ifdef _OPENMP
#include <omp.h>
#endif


static inline void oz2_res_put(void *res, int res32, size_t idx, uint32_t v)
{
    if (res32) ((uint32_t *)res)[idx] = v;
    else       ((uint16_t *)res)[idx] = (uint16_t)v;
}

/* AMX backend: INT32 tile outputs -> residue of rows [i0,i1) modulo md->m */
void oz2_reduce_rows(void *res, int res32, int L, int l, size_t i0, size_t i1,
                            size_t N, size_t NP, int ng, int32_t *const G[3],
                            const oz2_mod *md)
{
    const int32_t m = (int32_t)md->m;
    const double dinv = md->dinv;
    for (size_t i = i0; i < i1; i++) {
        const int32_t *g0 = G[0] + i * NP;
        const int32_t *g1 = G[1] + i * NP;
        const int32_t *g2 = G[2] + i * NP;
        size_t elem0 = i * N;
        for (size_t j = 0; j < N; j++) {
            int64_t c;
            if (ng == 1) c = (int64_t)g0[j];
            else {
                int64_t p0 = g0[j], ps = g1[j], p2 = g2[j];
                c = p0 + (int64_t)OZ2_S2 * (ps - p0 - p2)
                      + (int64_t)OZ2_S2 * OZ2_S2 * p2;
            }
            int64_t q = (int64_t)((double)c * dinv);
            int64_t r = c - q * m;
            r += (r < 0) ? m : 0;
            r -= (r >= m) ? m : 0;
            r += (r < 0) ? m : 0;
            size_t e = elem0 + j;
            oz2_res_put(res, res32,
                        ((e / OZ2_BS) * (size_t)L + (size_t)l) * OZ2_BS + (e % OZ2_BS),
                        (uint32_t)r);
        }
    }
}

static void oz2_reduce_plane(void *res, int res32, int L, int l, size_t M, size_t N,
                             size_t NP, int ng, int32_t *const G[3], const oz2_mod *md)
{ oz2_reduce_rows(res, res32, L, l, 0, M, N, NP, ng, G, md); }

/* binary64 backend: the DGEMM result is an exact integer in binary64
 * (|c| <= K*(m/2)^2 <= 2^53 by construction of the modulus set). */
static void oz2_reduce_rows_f64(void *res, int res32, int L, int l,
                                size_t i0, size_t i1, size_t N,
                                const double *Cd, const oz2_mod *md)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
    for (size_t i = i0; i < i1; i++) {
        const double *cp = Cd + i * N;
        size_t elem0 = i * N;
        for (size_t j = 0; j < N; j++) {
            double c = cp[j];
            int64_t ci = (int64_t)c;
            int64_t r = ci - (int64_t)(c * dinv) * m;
            r += (r < 0) ? m : 0;
            r -= (r >= m) ? m : 0;
            r += (r < 0) ? m : 0;
            size_t e = elem0 + j;
            oz2_res_put(res, res32,
                        ((e / OZ2_BS) * (size_t)L + (size_t)l) * OZ2_BS + (e % OZ2_BS),
                        (uint32_t)r);
        }
    }
}

#include "oz2_store.h"


static void pow16_table(uint32_t m, unsigned nd, uint32_t *pw)
{
    uint64_t x = 1 % m;
    for (unsigned d = 0; d < nd; d++) { pw[d] = (uint32_t)x; x = (x << 16) % m; }
}


/* GPU offload: the host fills the dense residues of one modulus */
typedef struct { const oz2_digmat *DA, *DB; size_t M, N, K; const oz2_ctx *ctx;
                 const uint32_t *pwtab; } gpu_fill_arg;
static void gpu_fill_real(void *a_, int l, double *hA, double *hB)
{
    const gpu_fill_arg *a = (const gpu_fill_arg *)a_;
    const uint32_t *pw = a->pwtab + (size_t)l * a->ctx->nd;
    oz2_residue_dense_A(a->DA, a->M, a->K, &a->ctx->mod[l], pw, hA);
    oz2_residue_dense_B(a->DB, a->K, a->N, &a->ctx->mod[l], pw, hB);
}

/* nc == 0: A/B/C are mpfr_t arrays.  nc in {1,2,3,4}: A/B/C are arrays of
 * double[nc] expansions (binary64 / DD / TD / QD) handled directly, with no
 * mpfr_t intermediate anywhere in the pipeline. */
static int oz2_gemm_ctx_io(oz2_ctx *ctx,
                 size_t M, size_t N, size_t K,
                 const void *A, size_t lda,
                 const void *B, size_t ldb,
                 void *C, size_t ldc,
                 int nc, const oz2_opts *opts)
{
    oz2_opts def; if (!opts) { oz2_opts_default(&def); opts = &def; }
    if (K > OZ2_KMAX) { fprintf(stderr, "oz2: K=%zu exceeds OZ2_KMAX=%d\n", K, OZ2_KMAX); return -2; }
    /* On an x86 CPU without AMX (or a kernel that refuses XTILEDATA) fall
     * back to the binary64 backend rather than failing: OZ2_FP64 needs only
     * an ordinary DGEMM and runs anywhere, so a CPU benchmark sweep still
     * completes on such machines. Warn once so the choice is visible. */
    if (ctx->backend == OZ2_AMX_INT8 && oz2_amx_enable() != 0) {
        static int warned = 0;
        if (!warned) {
            fprintf(stderr, "oz2: INT8 matrix engine unavailable "
                            "(AMX XTILEDATA request failed); falling back to OZ2_FP64\n");
            warned = 1;
        }
        ctx->backend = OZ2_FP64;
    }
    if (ctx->backend == OZ2_FP64) {
        uint64_t lim = (uint64_t)K * (uint64_t)ctx->mmax * (uint64_t)ctx->mmax;
        if (lim > (1ULL << 55)) { fprintf(stderr, "oz2: FP64 modulus bound violated\n"); return -2; }
    }

    const int L = ctx->L, npl = ctx->nplane;
    const unsigned nd = ctx->nd, t = ctx->t;
    const size_t MP = OZ2_ALIGN(M, 32), NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64);
    const size_t szA = MP * KP, szB = KP * NP;
    const size_t nblk = (M * N + OZ2_BS - 1) / OZ2_BS;
    oz2_prof pr; memset(&pr, 0, sizeof pr);
    double T0 = oz2_wtime(), tt;
    int rc = 0;

    /* ---- 1. MPFR -> shared-exponent integer significands -------------- */
    tt = oz2_wtime();
    oz2_digmat DA, DB;
    if (nc) {
        if (oz2_digmat_from_exp_A(&DA, M, K, (const double *)A, lda, nc, t, nd) < 0) return -1;
        if (oz2_digmat_from_exp_B(&DB, K, N, (const double *)B, ldb, nc, t, nd) < 0) { oz2_digmat_clear(&DA); return -1; }
    } else {
        if (oz2_digmat_from_mpfr_A(&DA, M, K, (const mpfr_t *)A, lda, t, nd) < 0) return -1;
        if (oz2_digmat_from_mpfr_B(&DB, K, N, (const mpfr_t *)B, ldb, t, nd) < 0) { oz2_digmat_clear(&DA); return -1; }
    }
    pr.t_split = oz2_wtime() - tt;

    /* ---- sliced path: digit groups instead of one large CRT ----------- */
    if (ctx->nslice > 1) {
        rc = (ctx->backend == OZ2_FP64)
           ? oz2_gemm_slice_f64(ctx, M, N, K, &DA, &DB, DA.e, DB.e, C, ldc, nc, &pr)
           : oz2_gemm_slice_i8 (ctx, M, N, K, &DA, &DB, DA.e, DB.e, C, ldc, nc, &pr);
        pr.t_total = oz2_wtime() - T0;
        if (opts->verbose)
            fprintf(stderr,
                    "  [oz2] %s slices=%d w=%u split %.3fs  pack %.3fs  "
                    "gemm %.3fs (%.1f Gop/s)  reduce %.3fs  crt/out %.3fs  "
                    "total %.3fs\n",
                    ctx->backend == OZ2_FP64 ? "binary64" : "INT8",
                    ctx->nslice, ctx->w, pr.t_split, pr.t_pack, pr.t_gemm,
                    pr.t_gemm > 0 ? pr.gemm_ops / pr.t_gemm * 1e-9 : 0.0,
                    pr.t_red, pr.t_crt, pr.t_total);
        oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
        return rc;
    }

    const int res32 = (ctx->backend == OZ2_FP64);
    const size_t ressz = res32 ? sizeof(uint32_t) : sizeof(uint16_t);
    const int on_gpu = res32 && oz2_gpu_active();
    void *res = on_gpu ? oz2_gpu_pinned(0, nblk * (size_t)L * OZ2_BS * ressz)
                       : oz2_alloc(nblk * (size_t)L * OZ2_BS * ressz);
    int8_t **PA = NULL, **PB = NULL;
    int32_t *G[3] = { NULL, NULL, NULL };
    mpfr_exp_t *ea = NULL, *eb = NULL;
    if (!res) { oz2_digmat_clear(&DA); oz2_digmat_clear(&DB); return -1; }
    if (!on_gpu) {
#pragma omp parallel for schedule(static)
    for (long b = 0; b < (long)nblk; b++)
        memset((char *)res + (size_t)b * (size_t)L * OZ2_BS * ressz, 0,
               (size_t)L * OZ2_BS * ressz);
    }

    uint32_t *pwtab = (uint32_t *)oz2_alloc((size_t)L * nd * sizeof(uint32_t));
    for (int l = 0; l < L; l++) pow16_table(ctx->mod[l].m, nd, pwtab + (size_t)l * nd);

    if (on_gpu && !getenv("OZ2_GPU_HOSTCRT")) {
        /* ---- whole pipeline on the GPU; only the MPFR store stays here --- */
        oz2g_mod *gm = (oz2g_mod *)malloc((size_t)L * sizeof(oz2g_mod));
        uint32_t *mm = (uint32_t *)malloc((size_t)L * 4), *ui = (uint32_t *)malloc((size_t)L * 4);
        for (int l = 0; l < L; l++) { gm[l].m = mm[l] = ctx->mod[l].m; ui[l] = ctx->mod[l].uinv;
                                      gm[l].kind = OZ2G_REAL; gm[l].inv2 = gm[l].inv2j = 0; }
        oz2g_crt cr = { L, (int)nd, (int)ctx->np, ctx->n32, mm, ui, ctx->Mi32, ctx->P32, ctx->Ph32, pwtab };
        oz2g_dig ga = { DA.dig, DA.sgn }, gb = { DB.dig, DB.sgn };
        uint64_t *xr = NULL, *xi = NULL; int8_t *sr = NULL, *si = NULL;
        tt = oz2_wtime();
        int grc = oz2_gpu_gemm_full(0, &cr, gm, NULL, M, N, K, &ga, &gb, &xr, &sr, &xi, &si, NULL);
        pr.t_gemm += oz2_wtime() - tt;
        free(gm); free(mm); free(ui);
        if (grc == 0) {
            pr.gemm_ops += 2.0 * (double)M * (double)N * (double)K * L;
            tt = oz2_wtime();
            const mp_size_t np = ctx->np;
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    size_t e = (size_t)i * N + j;
                    mpfr_exp_t ex = (mpfr_exp_t)DA.e[i] + DB.e[j] - 2 * (mpfr_exp_t)t;
                    if (nc) oz2_store_exp((double *)C + ((size_t)i * ldc + j) * (size_t)nc,
                                          nc, (mp_limb_t *)xr + e * np, np, sr[e], ex);
                    else    oz2_store_mpfr((mpfr_t *)C + (size_t)i * ldc + j,
                                           (mp_limb_t *)xr + e * np, np, sr[e], ex);
                }
            pr.t_crt = oz2_wtime() - tt;
            pr.t_total = oz2_wtime() - T0;
            if (opts->verbose)
                fprintf(stderr, "  [oz2 GPU] split %.3fs  gpu(res+gemm+red+crt) %.3fs  store %.3fs  total %.3fs\n",
                        pr.t_split, pr.t_gemm, pr.t_crt, pr.t_total);
            oz2_free(pwtab); oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
            return 0;
        }
        if (grc < 0) { oz2_free(pwtab); oz2_digmat_clear(&DA); oz2_digmat_clear(&DB); return -1; }
        /* grc == 1: CRT too wide for the device kernel -> host CRT below */
    }
    if (on_gpu) {
        /* ---- 2+3. on the GPU: residues filled here, products + mod m there */
        oz2g_mod *gm = (oz2g_mod *)malloc((size_t)L * sizeof(oz2g_mod));
        for (int l = 0; l < L; l++) { gm[l].m = ctx->mod[l].m; gm[l].kind = OZ2G_REAL; gm[l].inv2 = gm[l].inv2j = 0; }
        gpu_fill_arg ga = { &DA, &DB, M, N, K, ctx, pwtab };
        tt = oz2_wtime();
        rc = oz2_gpu_modloop(L, gm, M, N, K, 1, 1, 1, 0, 1, gpu_fill_real, &ga,
                             (uint32_t *)res, NULL, NULL);
        pr.t_gemm += oz2_wtime() - tt;
        pr.gemm_ops += 2.0 * (double)M * (double)N * (double)K * L;
        free(gm);
        ea = DA.e; eb = DB.e; DA.e = NULL; DB.e = NULL;
        oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
        if (rc) { oz2_free(pwtab); goto cleanup1; }
    } else if (ctx->backend == OZ2_FP64) {
        /* ---- 2+3. binary64 backend: residues -> dense double -> DGEMM ---- */
        /* single-threaded BLAS inside our own OpenMP row blocking; the
         * previous setting is restored before returning so that callers
         * sharing the process keep their BLAS threading. */
        int obl_save = openblas_get_num_threads();
        openblas_set_num_threads(1);
        double *Ad = (double *)oz2_alloc(M * K * sizeof(double));
        double *Bd = (double *)oz2_alloc(K * N * sizeof(double));
        double *Cd = (double *)oz2_alloc(M * N * sizeof(double));
        if (!Ad || !Bd || !Cd) { oz2_free(Ad); oz2_free(Bd); oz2_free(Cd);
                                 openblas_set_num_threads(obl_save);
                                 oz2_free(pwtab); oz2_digmat_clear(&DA);
                                 oz2_digmat_clear(&DB); oz2_free(res); return -1; }
        for (int l = 0; l < L; l++) {
            const oz2_mod *md = &ctx->mod[l];
            tt = oz2_wtime();
            oz2_residue_dense_A(&DA, M, K, md, pwtab + (size_t)l * nd, Ad);
            oz2_residue_dense_B(&DB, K, N, md, pwtab + (size_t)l * nd, Bd);
            pr.t_pack += oz2_wtime() - tt;

            tt = oz2_wtime();
            /* Row-block the DGEMM under our own OpenMP with a single-threaded
             * BLAS.  A multi-threaded BLAS would spawn pthreads that inherit
             * the (pinned) affinity mask of the calling OpenMP thread, which
             * collapses it onto one core -- measured 114 vs 2000 GFlop/s. */
#pragma omp parallel
            {
                int id = 0, nt = 1;
#ifdef _OPENMP
                id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
                size_t i0 = M * (size_t)id / (size_t)nt;
                size_t i1 = M * (size_t)(id + 1) / (size_t)nt;
                if (i1 > i0)
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)(i1 - i0), (int)N, (int)K, 1.0,
                                Ad + i0 * K, (int)K, Bd, (int)N,
                                0.0, Cd + i0 * N, (int)N);
            }
            pr.t_gemm += oz2_wtime() - tt;
            pr.gemm_ops += 2.0 * (double)M * (double)N * (double)K;

            tt = oz2_wtime();
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                oz2_reduce_rows_f64(res, res32, L, l, (size_t)i, (size_t)i + 1,
                                    N, Cd, md);
            pr.t_red += oz2_wtime() - tt;
        }
        oz2_free(Ad); oz2_free(Bd); oz2_free(Cd);
        openblas_set_num_threads(obl_save);
        ea = DA.e; eb = DB.e; DA.e = NULL; DB.e = NULL;
        oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
    } else {
    /* ---- 2. residues -> AMX tile layout ------------------------------- */
    tt = oz2_wtime();
    PA = (int8_t **)calloc((size_t)npl, sizeof(int8_t *));
    PB = (int8_t **)calloc((size_t)npl, sizeof(int8_t *));
    if (!PA || !PB) { oz2_digmat_clear(&DA); oz2_digmat_clear(&DB); rc = -1; goto cleanup0; }
    for (int p = 0; p < npl; p++) {
        PA[p] = (int8_t *)oz2_alloc(szA);
        PB[p] = (int8_t *)oz2_alloc(szB);
        if (!PA[p] || !PB[p]) { oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
                                rc = -1; goto cleanup0; }
        memset(PA[p], 0, szA); memset(PB[p], 0, szB);
    }
    {
        int lb = OZ2_LBLK;
        { const char *e = getenv("OZ2_LBLK"); if (e) lb = atoi(e); if (lb < 1) lb = 1; }
        for (int l0 = 0; l0 < L; l0 += lb) {
            int l1 = (l0 + lb < L) ? l0 + lb : L;
            oz2_pack_residue_A(&DA, M, K, ctx, l0, l1, pwtab, PA);
            oz2_pack_residue_B(&DB, K, N, ctx, l0, l1, pwtab, PB);
        }
    }
    pr.t_pack = oz2_wtime() - tt;

    ea = DA.e; eb = DB.e;
    DA.e = NULL; DB.e = NULL;             /* keep exponents, drop the digits */
    oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);

    /* ---- 3. exact INT8 GEMMs + reduction mod m_l ---------------------- */
    /* Two schedules.  For large matrices the AMX GEMM is parallelised inside
     * and the moduli are processed one at a time (one INT32 buffer).  For
     * small matrices with many moduli that is dominated by OpenMP region and
     * barrier overhead, so instead each thread takes whole modulus planes and
     * runs the GEMM single-threaded, needing one INT32 buffer set per thread. */
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif
    const size_t gsz = MP * NP * sizeof(int32_t);
    /* Parallelise over moduli (a private A/B/C set per thread) or inside one
     * GEMM (a single shared set)?  The deciding quantity is the per-thread
     * working set A_pack + B_pack + 3*C, not the total allocation: once it
     * leaves the private cache every accumulation term re-reads C from
     * memory.  Measured on Arm/GB10 (M=N=K=n, INT8 GEMM throughput):
     *     n      ws/thread   per-modulus   in-GEMM
     *     256      0.9 MB     4118 Gop/s   1171 Gop/s
     *     512      3.5 MB     3833         2727
     *     768      7.9 MB     2869         3361
     *     1024    14.0 MB     2160         4328
     * so the crossover sits between 3.5 and 7.9 MB; 6 MB is used.  The
     * constant is a cache-size calibration -- re-check it with
     * OZ2_PLANEPAR=0/1 on a machine with a very different cache.          */
    const size_t ws_thread = szA + szB + 3 * gsz;
    int plane_par = (L >= 2 * nthr) && (ws_thread <= OZ2_PLANEPAR_WS);
    { const char *e = getenv("OZ2_PLANEPAR"); if (e) plane_par = atoi(e); }

    if (!plane_par) for (int p = 0; p < 3; p++) G[p] = (int32_t *)oz2_alloc(gsz);
    if (!plane_par && (!G[0] || !G[1] || !G[2])) { rc = -1; goto cleanup1; }

    tt = oz2_wtime();
    if (plane_par) {
#pragma omp parallel
        {
            int32_t *g[3];
            for (int p = 0; p < 3; p++) g[p] = (int32_t *)oz2_alloc(gsz);
#pragma omp for schedule(dynamic, 1)
            for (int l = 0; l < L; l++) {
                const oz2_mod *md = &ctx->mod[l];
                int ng = (md->nlimb == 1) ? 1 : 3;
                for (int q = 0; q < ng; q++)
                    oz2_amx_gemm_i8_serial(M, N, K, PA[md->plane + q], PB[md->plane + q], g[q]);
                oz2_reduce_plane(res, res32, L, l, M, N, NP, ng, g, md);
            }
            for (int p = 0; p < 3; p++) oz2_free(g[p]);
#if defined(__x86_64__)
            _tile_release();
#endif
        }
        pr.t_gemm = oz2_wtime() - tt;
        for (int l = 0; l < L; l++)
            pr.gemm_ops += 2.0 * (double)M * (double)N * (double)KP
                         * ((ctx->mod[l].nlimb == 1) ? 1 : 3);
    } else {
        for (int l = 0; l < L; l++) {
            const oz2_mod *md = &ctx->mod[l];
            int ng = (md->nlimb == 1) ? 1 : 3;
            tt = oz2_wtime();
            for (int q = 0; q < ng; q++)
                oz2_amx_gemm_i8(M, N, K, PA[md->plane + q], PB[md->plane + q], G[q]);
            pr.t_gemm += oz2_wtime() - tt;
            pr.gemm_ops += 2.0 * (double)M * (double)N * (double)KP * ng;

            tt = oz2_wtime();
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                oz2_reduce_rows(res, res32, L, l, (size_t)i, (size_t)i + 1, N, NP, ng, G, md);
            pr.t_red += oz2_wtime() - tt;
        }
    }
    }
    oz2_free(pwtab);

    /* ---- 4. direct CRT + rescale to MPFR ------------------------------ */
    tt = oz2_wtime();
    if (opts->force_ref_crt || getenv("OZ2_REFCRT")) {
#pragma omp parallel
        {
            mp_limb_t *S    = (mp_limb_t *)oz2_alloc((size_t)(ctx->np + 2) * sizeof(mp_limb_t));
            mp_limb_t *xmag = (mp_limb_t *)oz2_alloc((size_t)(ctx->np + 2) * sizeof(mp_limb_t));
#pragma omp for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    size_t e = (size_t)i * N + j;
                    size_t off = ((e / OZ2_BS) * (size_t)L) * OZ2_BS + (e % OZ2_BS);
                    const void *rp = (const char *)res + off * ressz;
                    int sg = oz2_crt_one(ctx, rp, OZ2_BS, res32, S, xmag);
                    mpfr_exp_t ex = (mpfr_exp_t)ea[i] + eb[j] - 2 * (mpfr_exp_t)t;
                    if (nc) oz2_store_exp((double *)C + ((size_t)i * ldc + j) * (size_t)nc,
                                          nc, xmag, ctx->np, sg, ex);
                    else    oz2_store_mpfr((mpfr_t *)C + (size_t)i * ldc + j, xmag, ctx->np, sg, ex);
                }
            oz2_free(S); oz2_free(xmag);
        }
    } else {
        const size_t nelem = M * N;
#pragma omp parallel
        {
            uint64_t  *W  = (uint64_t *)oz2_alloc(oz2_crt_batch8_work(ctx) * sizeof(uint64_t));
            mp_limb_t *x8 = (mp_limb_t *)oz2_alloc(8 * (size_t)(ctx->np + 1) * sizeof(mp_limb_t));
            int sg[8];
#pragma omp for schedule(static)
            for (long b = 0; b < (long)nblk; b++) {
                const char *rb = (const char *)res + (size_t)b * (size_t)L * OZ2_BS * ressz;
                for (unsigned e0 = 0; e0 < OZ2_BS; e0 += 8) {
                    oz2_crt_batch8(ctx, rb + (size_t)e0 * ressz, OZ2_BS, res32, W, x8, sg);
                    for (int v = 0; v < 8; v++) {
                        size_t e = (size_t)b * OZ2_BS + e0 + (unsigned)v;
                        if (e >= nelem) break;
                        size_t i = e / N, j = e % N;
                        mpfr_exp_t ex = (mpfr_exp_t)ea[i] + eb[j] - 2 * (mpfr_exp_t)t;
                        if (nc) oz2_store_exp((double *)C + (i * ldc + j) * (size_t)nc,
                                              nc, x8 + (size_t)v * ctx->np, ctx->np, sg[v], ex);
                        else    oz2_store_mpfr((mpfr_t *)C + i * ldc + j,
                                               x8 + (size_t)v * ctx->np, ctx->np, sg[v], ex);
                    }
                }
            }
            oz2_free(W); oz2_free(x8);
        }
    }
    pr.t_crt = oz2_wtime() - tt;
    pr.t_total = oz2_wtime() - T0;

    if (opts->verbose) {
        fprintf(stderr, "  [oz2] split %.3fs  pack %.3fs  gemm %.3fs (%.1f Gop/s)"
                        "  reduce %.3fs  crt/out %.3fs  total %.3fs\n",
                pr.t_split, pr.t_pack, pr.t_gemm, pr.gemm_ops / pr.t_gemm * 1e-9,
                pr.t_red, pr.t_crt, pr.t_total);
    }

cleanup1:
    for (int p = 0; p < 3; p++) oz2_free(G[p]);
    if (!on_gpu) oz2_free(res);
    oz2_free(ea); oz2_free(eb);
cleanup0:
    if (PA) for (int p = 0; p < npl; p++) oz2_free(PA[p]);
    if (PB) for (int p = 0; p < npl; p++) oz2_free(PB[p]);
    free(PA); free(PB);
    return rc;
}

/* public MPFR entry point (unchanged semantics) */
int oz2_gemm_ctx(oz2_ctx *ctx,
                 size_t M, size_t N, size_t K,
                 const mpfr_t *A, size_t lda,
                 const mpfr_t *B, size_t ldb,
                 mpfr_t *C, size_t ldc,
                 const oz2_opts *opts)
{
    return oz2_gemm_ctx_io(ctx, M, N, K, (const void *)A, lda,
                           (const void *)B, ldb, (void *)C, ldc, 0, opts);
}

/* direct DD/TD/QD (and binary64) entry point: no mpfr_t anywhere */
int oz2_gemm_exp_ctx(oz2_ctx *ctx,
                     size_t M, size_t N, size_t K,
                     const double *A, size_t lda,
                     const double *B, size_t ldb,
                     double *C, size_t ldc,
                     int nc, const oz2_opts *opts)
{
    if (nc < 1 || nc > 4) return -2;
    return oz2_gemm_ctx_io(ctx, M, N, K, (const void *)A, lda,
                           (const void *)B, ldb, (void *)C, ldc, nc, opts);
}

int oz2_gemm_exp(size_t M, size_t N, size_t K,
                 const double *A, size_t lda,
                 const double *B, size_t ldb,
                 double *C, size_t ldc,
                 int nc, const oz2_opts *opts)
{
    if (nc < 1 || nc > 4) return -2;
    oz2_opts def; if (!opts) { oz2_opts_default(&def); opts = &def; }
    unsigned t = opts->t_bits;
    if (t == 0) {
        unsigned p = (unsigned)nc * 53u;
        unsigned g = opts->guard_bits ? opts->guard_bits : 16;
        t = p + g + (unsigned)ceil(log2((double)K));
    }
    oz2_ctx *ctx = oz2_ctx_new_opts(M, N, K, t, opts);
    if (!ctx) { fprintf(stderr, "oz2: cannot build context for t=%u\n", t); return -1; }
    int rc = oz2_gemm_exp_ctx(ctx, M, N, K, A, lda, B, ldb, C, ldc, nc, opts);
    oz2_ctx_free(ctx);
    return rc;
}

int oz2_gemm(size_t M, size_t N, size_t K,
             const mpfr_t *A, size_t lda,
             const mpfr_t *B, size_t ldb,
             mpfr_t *C, size_t ldc,
             const oz2_opts *opts)
{
    oz2_opts def; if (!opts) { oz2_opts_default(&def); opts = &def; }
    unsigned t = opts->t_bits;
    if (t == 0) {
        unsigned p = (unsigned)mpfr_get_prec(C[0]);
        unsigned g = opts->guard_bits ? opts->guard_bits : 16;
        t = p + g + (unsigned)ceil(log2((double)K));
    }
    oz2_ctx *ctx = oz2_ctx_new_opts(M, N, K, t, opts);
    if (!ctx) { fprintf(stderr, "oz2: cannot build context for t=%u\n", t); return -1; }
    if (opts->verbose) oz2_ctx_report(ctx, stderr);
    int rc = oz2_gemm_ctx(ctx, M, N, K, A, lda, B, ldb, C, ldc, opts);
    oz2_ctx_free(ctx);
    return rc;
}
