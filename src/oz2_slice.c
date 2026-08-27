/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
#include "oz2.h"
#include "oz2_internal.h"
#include "oz2_store.h"
#include <cblas.h>
extern void openblas_set_num_threads(int);
extern int  openblas_get_num_threads(void);
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* moduli processed per pass: bounds the residue and accumulator footprint */
#ifndef OZ2_SLICE_LBLK
#define OZ2_SLICE_LBLK 16
#endif

static void pow16_tab(uint32_t m, unsigned nd, uint32_t *pw)
{
    uint32_t b = 65536u % m;
    pw[0] = 1u % m;
    for (unsigned d = 1; d < nd; d++)
        pw[d] = (uint32_t)(((uint64_t)pw[d - 1] * b) % m);
}

/* value += (sign) * mag[np] << (bits) ; acc_pos / acc_neg stay non-negative */
static void acc_add_shifted(mp_limb_t *acc, mp_size_t nw,
                            const mp_limb_t *mag, mp_size_t np, unsigned bits)
{
    const mp_size_t lo = (mp_size_t)(bits / 64);
    const unsigned  sh = bits % 64;
    if (lo >= nw) return;
    if (sh == 0) {
        mpn_add(acc + lo, acc + lo, nw - lo, mag, np);
        return;
    }
    static __thread mp_limb_t *tmp = NULL;
    static __thread mp_size_t  tmpn = 0;
    if (tmpn < np + 1) {
        free(tmp);
        tmp = (mp_limb_t *)malloc((size_t)(np + 1) * sizeof(mp_limb_t));
        tmpn = np + 1;
    }
    tmp[np] = mpn_lshift(tmp, mag, np, sh);
    mpn_add(acc + lo, acc + lo, nw - lo, tmp, np + 1 <= nw - lo ? np + 1 : nw - lo);
}

/* ------------------------------------------------------------------------
 * Retained digit-group window.
 *
 * The exact product is sum_g S_g 2^(w g) with |S_g| <= (g+1) K 2^(2w), so
 * dropping every group below g0 loses at most ns K 2^(w(g0+1)+1) against a
 * product of size ~K 2^(2t).  Requiring the relative loss to stay below
 * 2^-(t+8) -- t = p + guard + log2 K exceeds the target precision p, so
 * this only tightens the usual 2^-(p+8) requirement -- gives
 *     w (g0+1) + 1 + log2(ns) <= t - 8.
 * Note the bound is driven by t, not by w*ns.  Rounding w up to a multiple
 * of 16 leaves the top of the w*ns-bit field empty, and the textbook choice
 * g0 = ns-1 (valid only when w*ns == t) would then discard groups that
 * still carry significant bits: measured, that costs ~2^-180 instead of
 * exactness at p = 256.  The highest group holding data is 2*ceil(t/w)-2;
 * everything above it is identically zero.
 * ---------------------------------------------------------------------- */
static void slice_window(const oz2_ctx *ctx, int *pg0, int *pgmax, int *png)
{
    const unsigned w = ctx->w;
    int gmax = 2 * (int)((ctx->t + w - 1) / w) - 2;
    int g0 = (int)floor(((double)ctx->t - 9.0 - log2((double)ctx->nslice))
                        / (double)w) - 1;
    /* OZ2_EXTRA_GROUPS で保持する桁グループを下へ広げる。切り捨て誤差は
     * 最大値 K 2^(2t) に対して抑えてあるので、内積に桁落ちがある場合は
     * 結果に対する相対誤差がその分だけ悪化する。下位グループを追加で
     * 保持すればコストと引き換えに回復する — Ozaki I が分割数を増やして
     * 精度を買うのと同じ機構である。                                    */
    { const char *e = getenv("OZ2_EXTRA_GROUPS"); if (e) g0 -= atoi(e); }
    if (g0 < 0) g0 = 0;
    if (g0 > gmax) g0 = gmax;
    *pg0 = g0; *pgmax = gmax; *png = gmax - g0 + 1;
}

/* ------------------------------------------------------------------------
 * Per-group CRT, then reassembly of sum_g S_g 2^(w(g-g0)).
 *
 * Each group's CRT yields a centered representative in (-P/2, P/2], so the
 * terms alternate in sign.  Rather than maintain a signed multi-limb
 * accumulator (which needs a compare-and-subtract per term), the positive
 * and negative terms go into two non-negative accumulators that are
 * differenced once at the end -- one mpn_sub_n per output element.
 * ---------------------------------------------------------------------- */
static void slice_reconstruct(const oz2_ctx *ctx, size_t M, size_t N,
                              const void *res, size_t ressz, int res32,
                              int ng, int g0, const mpfr_exp_t *ea,
                              const mpfr_exp_t *eb, void *C, size_t ldc, int nc)
{
    const int       L  = ctx->L;
    const unsigned  w  = ctx->w;
    const mp_size_t np = ctx->np;
    const mp_size_t nw = np + (mp_size_t)((w * (unsigned)(ng - 1) + 63) / 64) + 2;
    const size_t ntile = (M * N + OZ2_BS - 1) / OZ2_BS;
    const size_t gstride = ntile * (size_t)L * OZ2_BS;

#pragma omp parallel
    {
        mp_limb_t *S    = (mp_limb_t *)oz2_alloc((size_t)(np + 2) * sizeof(mp_limb_t));
        mp_limb_t *xmag = (mp_limb_t *)oz2_alloc((size_t)(np + 2) * sizeof(mp_limb_t));
        mp_limb_t *ap   = (mp_limb_t *)oz2_alloc((size_t)nw * sizeof(mp_limb_t));
        mp_limb_t *an   = (mp_limb_t *)oz2_alloc((size_t)nw * sizeof(mp_limb_t));
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (size_t j = 0; j < N; j++) {
                size_t e   = (size_t)i * N + j;
                size_t off = ((e / OZ2_BS) * (size_t)L) * OZ2_BS + (e % OZ2_BS);
                mpn_zero(ap, nw); mpn_zero(an, nw);
                for (int gi = 0; gi < ng; gi++) {
                    const void *rp = (const char *)res
                                   + ((size_t)gi * gstride + off) * ressz;
                    int sg = oz2_crt_one(ctx, rp, OZ2_BS, res32, S, xmag);
                    acc_add_shifted(sg < 0 ? an : ap, nw, xmag, np,
                                    w * (unsigned)gi);
                }
                int sg = 1;
                mp_limb_t *hi = ap, *lo = an;
                if (mpn_cmp(ap, an, nw) < 0) { hi = an; lo = ap; sg = -1; }
                mpn_sub_n(hi, hi, lo, nw);
                mpfr_exp_t ex = (mpfr_exp_t)ea[i] + eb[j]
                              - 2 * (mpfr_exp_t)ctx->t + (mpfr_exp_t)(w * (unsigned)g0);
                if (nc) oz2_store_exp((double *)C + ((size_t)i * ldc + j) * (size_t)nc,
                                      nc, hi, nw, sg, ex);
                else    oz2_store_mpfr((mpfr_t *)C + (size_t)i * ldc + j, hi, nw, sg, ex);
            }
        oz2_free(S); oz2_free(xmag); oz2_free(ap); oz2_free(an);
    }
}

/* ------------------------------------------------------------------------
 * oz2_gemm_slice_f64 -- sliced binary64-backend GEMM.
 *
 * Loop order mirrors the GPU kernel: moduli are processed in blocks so that
 * the per-chunk residues of A and B are computed once per (chunk, modulus)
 * and reused by every digit group that references that chunk.  Within a
 * block the group accumulators res[g][l] are filled; the CRT then runs once
 * per group and the reconstructed signed values are shifted into a wide
 * accumulator.
 * ---------------------------------------------------------------------- */
int oz2_gemm_slice_f64(const oz2_ctx *ctx, size_t M, size_t N, size_t K,
                       const oz2_digmat *DA, const oz2_digmat *DB,
                       const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                       void *C, size_t ldc, int nc, oz2_prof *pr)
{
    const int      L   = ctx->L;
    const int      ns  = ctx->nslice;

    const unsigned wd  = ctx->wd;
    int g0, gmax, ng;
    slice_window(ctx, &g0, &gmax, &ng);
    int rc = 0;
    double tt;
    const int obl_save = openblas_get_num_threads();
    openblas_set_num_threads(1);

    uint32_t *pw   = (uint32_t *)oz2_alloc((size_t)ctx->nd * sizeof(uint32_t));
    double   *Ares = (double *)oz2_alloc((size_t)ns * M * K * sizeof(double));
    double   *Bres = (double *)oz2_alloc((size_t)ns * K * N * sizeof(double));
    double   *Cd   = (double *)oz2_alloc(M * N * sizeof(double));
    /* res[g][l] for the current modulus block, element-major in OZ2_BS tiles
     * so that oz2_crt_one can read one element's residues with stride BS   */
    const size_t ntile = (M * N + OZ2_BS - 1) / OZ2_BS;
    uint32_t *res = (uint32_t *)oz2_alloc((size_t)ng * ntile * (size_t)L
                                          * OZ2_BS * sizeof(uint32_t));
    if (!pw || !Ares || !Bres || !Cd || !res) { rc = -1; goto done; }

    for (int l = 0; l < L; l++) {
        const oz2_mod *md = &ctx->mod[l];
        pow16_tab(md->m, ctx->nd, pw);

        tt = oz2_wtime();
        oz2_residue_dense_A_slices(DA, M, K, md, pw, ns, wd, Ares);
        oz2_residue_dense_B_slices(DB, K, N, md, pw, ns, wd, Bres);
        if (pr) pr->t_pack += oz2_wtime() - tt;

        for (int g = g0; g <= gmax; g++) {
            tt = oz2_wtime();
            /* Row-block the DGEMM under our own OpenMP with a single-
             * threaded BLAS, for the reason given in oz2_gemm.c: a
             * multi-threaded BLAS spawns pthreads that inherit the calling
             * thread's affinity mask, and its spinning worker pool then
             * competes with the OpenMP residue and reduction loops.       */
#pragma omp parallel
            {
                int id = 0, nt = 1;
#ifdef _OPENMP
                id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
                size_t i0 = M * (size_t)id / (size_t)nt;
                size_t i1 = M * (size_t)(id + 1) / (size_t)nt;
                double beta = 0.0;
                for (int ta = 0; ta < ns && i1 > i0; ta++) {
                    int tb = g - ta;
                    if (tb < 0 || tb >= ns) continue;
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)(i1 - i0), (int)N, (int)K, 1.0,
                                Ares + (size_t)ta * M * K + i0 * K, (int)K,
                                Bres + (size_t)tb * K * N, (int)N,
                                beta, Cd + i0 * N, (int)N);
                    beta = 1.0;
                }
            }
            if (pr) {
                int nterm = 0;
                for (int ta = 0; ta < ns; ta++)
                    if (g - ta >= 0 && g - ta < ns) nterm++;
                pr->gemm_ops += 2.0 * (double)M * (double)N * (double)K * nterm;
            }
            if (pr) pr->t_gemm += oz2_wtime() - tt;

            tt = oz2_wtime();
            {
                uint32_t *rg = res + (size_t)(g - g0) * ntile * (size_t)L * OZ2_BS;
                const double dinv = 1.0 / (double)md->m;
                const double mm   = (double)md->m;
#pragma omp parallel for schedule(static)
                for (long e = 0; e < (long)(M * N); e++) {
                    double x = Cd[e];
                    double q = floor(x * dinv);
                    double r = x - q * mm;
                    if (r < 0.0) r += mm;
                    else if (r >= mm) r -= mm;
                    size_t off = ((size_t)e / OZ2_BS) * (size_t)L * OZ2_BS
                               + (size_t)l * OZ2_BS + ((size_t)e % OZ2_BS);
                    rg[off] = (uint32_t)r;
                }
            }
            if (pr) pr->t_red += oz2_wtime() - tt;
        }
    }

    /* ---- per-group CRT and reassembly -------------------------------- */
    tt = oz2_wtime();
    slice_reconstruct(ctx, M, N, res, sizeof(uint32_t), 1, ng, g0, ea, eb, C, ldc, nc);
    if (pr) pr->t_crt += oz2_wtime() - tt;

done:
    openblas_set_num_threads(obl_save);
    oz2_free(pw); oz2_free(Ares); oz2_free(Bres); oz2_free(Cd); oz2_free(res);
    return rc;
}

/* ------------------------------------------------------------------------
 * oz2_gemm_slice_i8 -- sliced INT8 (AMX / i8mm) GEMM.
 *
 * Same digit-group structure as the binary64 form, but the residues go into
 * the matrix-engine plane layout (1 plane for a one-limb modulus, 3 for the
 * base-128 two-limb split) and the group sum accumulates inside the GEMM
 * kernel rather than in a temporary.
 *
 * Slicing multiplies the plane footprint by the slice count, so moduli are
 * processed in blocks sized to keep the packed planes near OZ2_SLICE_PBYTES
 * regardless of precision; the per-group residues of every modulus must
 * survive until the CRT, so only the planes are blocked, not `res`.
 * ---------------------------------------------------------------------- */
#ifndef OZ2_SLICE_PBYTES
#define OZ2_SLICE_PBYTES (256u << 20)
#endif

int oz2_gemm_slice_i8(const oz2_ctx *ctx, size_t M, size_t N, size_t K,
                      const oz2_digmat *DA, const oz2_digmat *DB,
                      const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                      void *C, size_t ldc, int nc, oz2_prof *pr)
{
    const int      L   = ctx->L;
    const int      ns  = ctx->nslice;
    const unsigned wd  = ctx->wd;
    const unsigned nd  = ctx->nd;
    const size_t   MP  = OZ2_ALIGN(M, 32), NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64);
    const size_t   szA = MP * KP, szB = KP * NP;
    int g0, gmax, ng;
    slice_window(ctx, &g0, &gmax, &ng);
    int rc = 0;
    double tt;

    const size_t ntile = (M * N + OZ2_BS - 1) / OZ2_BS;
    const size_t gstride = ntile * (size_t)L * OZ2_BS;
    uint16_t *res = (uint16_t *)oz2_alloc((size_t)ng * gstride * sizeof(uint16_t));
    uint32_t *pwtab = (uint32_t *)oz2_alloc((size_t)L * nd * sizeof(uint32_t));
    int8_t **PA = (int8_t **)calloc((size_t)ns * ctx->nplane, sizeof(int8_t *));
    int8_t **PB = (int8_t **)calloc((size_t)ns * ctx->nplane, sizeof(int8_t *));
    if (!res || !pwtab || !PA || !PB) { rc = -1; goto done; }
    for (int l = 0; l < L; l++) pow16_tab(ctx->mod[l].m, nd, pwtab + (size_t)l * nd);

    /* GEMM parallelisation: over moduli (a private C per thread) or inside
     * one GEMM (a single shared C).  Same trade-off and same threshold as
     * the single-pass driver in oz2_gemm.c.                              */
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif
    const size_t gsz = MP * NP * sizeof(int32_t);
    const size_t ws_thread = szA + szB + 3 * gsz;
    int plane_par = (L >= 2 * nthr) && (ws_thread <= OZ2_PLANEPAR_WS);
    { const char *e = getenv("OZ2_PLANEPAR"); if (e) plane_par = atoi(e); }
    int32_t *GS[3] = {NULL, NULL, NULL};
    if (!plane_par)
        for (int q = 0; q < 3; q++) {
            GS[q] = (int32_t *)oz2_alloc(gsz);
            if (!GS[q]) { rc = -1; goto done; }
        }

    /* moduli per block: bound ns * planes * (szA + szB) */
    int lb;
    {
        double per = 3.0 * (double)ns * (double)(szA + szB);
        lb = (int)((double)OZ2_SLICE_PBYTES / (per > 0 ? per : 1.0));
        if (lb < 1) lb = 1;
        if (lb > L) lb = L;
        const char *e = getenv("OZ2_SLICE_LBLK"); if (e && atoi(e) > 0) lb = atoi(e);
    }

    for (int l0 = 0; l0 < L; l0 += lb) {
        const int l1 = (l0 + lb < L) ? l0 + lb : L;
        const int p0 = (int)ctx->mod[l0].plane;
        const int p1 = (int)ctx->mod[l1 - 1].plane + (ctx->mod[l1 - 1].nlimb == 1 ? 1 : 3);
        const int nplb = p1 - p0;

        tt = oz2_wtime();
        for (int t = 0; t < ns; t++) {
            int8_t **pa = PA + (size_t)t * ctx->nplane;
            int8_t **pb = PB + (size_t)t * ctx->nplane;
            for (int q = p0; q < p1; q++) {
                pa[q] = (int8_t *)oz2_alloc(szA);
                pb[q] = (int8_t *)oz2_alloc(szB);
                if (!pa[q] || !pb[q]) { rc = -1; goto done; }
                memset(pa[q], 0, szA); memset(pb[q], 0, szB);
            }
            unsigned dofs = (unsigned)t * wd;
            unsigned ndc  = (dofs >= nd) ? 0 : ((dofs + wd <= nd) ? wd : nd - dofs);
            if (!ndc) continue;                    /* chunk beyond the data */
            oz2_pack_residue_A_range(DA, M, K, ctx, l0, l1, pwtab, dofs, ndc, pa);
            oz2_pack_residue_B_range(DB, K, N, ctx, l0, l1, pwtab, dofs, ndc, pb);
        }
        if (pr) pr->t_pack += oz2_wtime() - tt;
        (void)nplb;

        for (int g = g0; g <= gmax; g++) {
            uint16_t *rg = res + (size_t)(g - g0) * gstride;
            tt = oz2_wtime();
            if (plane_par) {
                /* one modulus per thread, each with its own C accumulator */
#pragma omp parallel
                {
                    int32_t *G[3];
                    for (int q = 0; q < 3; q++) G[q] = (int32_t *)oz2_alloc(MP * NP * sizeof(int32_t));
#pragma omp for schedule(dynamic, 1)
                    for (int l = l0; l < l1; l++) {
                        const oz2_mod *md = &ctx->mod[l];
                        const int npm = (md->nlimb == 1) ? 1 : 3;
                        int acc = 0;
                        for (int ta = 0; ta < ns; ta++) {
                            int tb = g - ta;
                            if (tb < 0 || tb >= ns) continue;
                            const int8_t **pa = (const int8_t **)(PA + (size_t)ta * ctx->nplane);
                            const int8_t **pb = (const int8_t **)(PB + (size_t)tb * ctx->nplane);
                            for (int q = 0; q < npm; q++)
                                oz2_amx_gemm_i8_serial_acc(M, N, K, pa[md->plane + q],
                                                           pb[md->plane + q], G[q], acc);
                            acc = 1;
                        }
                        if (!acc)
                            for (int q = 0; q < npm; q++)
                                memset(G[q], 0, MP * NP * sizeof(int32_t));
                        oz2_reduce_rows(rg, 0, L, l, 0, M, N, NP, npm,
                                        (int32_t *const *)G, md);
                    }
                    for (int q = 0; q < 3; q++) oz2_free(G[q]);
#if defined(__x86_64__)
                    _tile_release();
#endif
                }
            } else {
                /* all threads on one GEMM: A, B and C are shared, so the
                 * working set is one plane pair plus one C instead of one
                 * per thread.  Wins once M*N makes the per-thread C large. */
                for (int l = l0; l < l1; l++) {
                    const oz2_mod *md = &ctx->mod[l];
                    const int npm = (md->nlimb == 1) ? 1 : 3;
                    int acc = 0;
                    for (int ta = 0; ta < ns; ta++) {
                        int tb = g - ta;
                        if (tb < 0 || tb >= ns) continue;
                        const int8_t **pa = (const int8_t **)(PA + (size_t)ta * ctx->nplane);
                        const int8_t **pb = (const int8_t **)(PB + (size_t)tb * ctx->nplane);
                        for (int q = 0; q < npm; q++)
                            oz2_amx_gemm_i8_acc(M, N, K, pa[md->plane + q],
                                                pb[md->plane + q], GS[q], acc);
                        acc = 1;
                    }
                    if (!acc)
                        for (int q = 0; q < npm; q++)
                            memset(GS[q], 0, MP * NP * sizeof(int32_t));
#pragma omp parallel for schedule(static)
                    for (long i = 0; i < (long)M; i++)
                        oz2_reduce_rows(rg, 0, L, l, (size_t)i, (size_t)i + 1,
                                        N, NP, npm, (int32_t *const *)GS, md);
                }
            }
            if (pr) {
                pr->t_gemm += oz2_wtime() - tt;
                for (int l = l0; l < l1; l++) {
                    int npm = (ctx->mod[l].nlimb == 1) ? 1 : 3, nt = 0;
                    for (int ta = 0; ta < ns; ta++)
                        if (g - ta >= 0 && g - ta < ns) nt++;
                    pr->gemm_ops += 2.0 * (double)M * (double)N * (double)KP * npm * nt;
                }
            }
        }
        for (int t = 0; t < ns; t++)
            for (int q = p0; q < p1; q++) {
                oz2_free(PA[(size_t)t * ctx->nplane + q]); PA[(size_t)t * ctx->nplane + q] = NULL;
                oz2_free(PB[(size_t)t * ctx->nplane + q]); PB[(size_t)t * ctx->nplane + q] = NULL;
            }
    }

    tt = oz2_wtime();
    slice_reconstruct(ctx, M, N, res, sizeof(uint16_t), 0, ng, g0, ea, eb, C, ldc, nc);
    if (pr) pr->t_crt += oz2_wtime() - tt;

done:
    for (int q = 0; q < 3; q++) oz2_free(GS[q]);
    if (PA) for (size_t q = 0; q < (size_t)ns * ctx->nplane; q++) oz2_free(PA[q]);
    if (PB) for (size_t q = 0; q < (size_t)ns * ctx->nplane; q++) oz2_free(PB[q]);
    free(PA); free(PB);
    oz2_free(res); oz2_free(pwtab);
    return rc;
}
