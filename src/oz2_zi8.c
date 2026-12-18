/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zi8.c -- the INT8 back-end of the complex (2M / 3M / 4M) driver.
 *
 * Same pipeline as the binary64 path in oz2_zgemm.c, with the dense binary64
 * operands replaced by packed INT8 tiles and the DGEMM by the exact
 * INT8 x INT8 -> INT32 kernel (AMX TDPBSSD on x86-64, SVE2/NEON SMMLA on
 * aarch64).  Everything modular is unchanged: the 2M combination
 * Ahat = Ar + j Ai is taken on the centered residues, which for a one-limb
 * modulus (m <= 255) still fit in a signed byte, so the exactness bound of
 * the real INT8 scheme carries over verbatim.
 *
 * Cost per modulus, in INT8 GEMMs:
 *
 *                  one-limb      two-limb (balanced base-128, 3 sub-GEMMs)
 *        2M            2               6
 *        3M            3               9
 *        4M            4              12
 *
 * which is what oz2_zctx.c's planner charges when it chooses the 2M/3M split.
 * Note the asymmetry with the binary64 back-end: there every modulus is
 * one-limb and = 1 (mod 4) primes are half of all primes, so the plan is pure
 * 2M at any precision; here the cheap one-limb moduli that admit sqrt(-1) run
 * out at t ~ 72 bits (K = 4096) and the planner starts mixing in 3M moduli,
 * so the measured advantage falls from 3/2 towards 1.15-1.3.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_zinternal.h"

/* INT32 GEMM outputs of one operand -> its residue plane modulo m.
 * ng = 1: the product is the INT32 accumulator itself.
 * ng = 3: balanced base-128 Karatsuba, c = p0 + 128 (ps - p0 - p2) + 128^2 p2,
 *         the same recombination the real driver does in oz2_reduce_rows(). */
static void zmod_plane(size_t M, size_t N, size_t NP, int ng,
                       int32_t *const G[3], const oz2_mod *md, uint32_t *out)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M; i++) {
        const int32_t *g0 = G[0] + (size_t)i * NP;
        const int32_t *g1 = G[1] + (size_t)i * NP;
        const int32_t *g2 = G[2] + (size_t)i * NP;
        uint32_t *o = out + (size_t)i * N;
        for (size_t j = 0; j < N; j++) {
            int64_t c;
            if (ng == 1) c = (int64_t)g0[j];
            else {
                int64_t p0 = g0[j], ps = g1[j], p2 = g2[j];
                c = p0 + (int64_t)OZ2_S2 * (ps - p0 - p2)
                      + (int64_t)OZ2_S2 * OZ2_S2 * p2;
            }
            int64_t r = c - (int64_t)((double)c * dinv) * m;
            r += (r <  0) ? m : 0;
            r -= (r >= m) ? m : 0;
            r += (r <  0) ? m : 0;
            o[j] = (uint32_t)r;
        }
    }
}

/* the nop operand residue planes of one modulus -> residues of Cr and Ci */
static void zcombine_planes(size_t M, size_t N, int L, int l, int two_m,
                            const oz2_mod *md, const oz2_zmod *zm,
                            uint32_t *const R[3], uint32_t *resR, uint32_t *resI)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
    const int64_t i2  = two_m ? (int64_t)zm->inv2  : 0;
    const int64_t i2j = two_m ? (int64_t)zm->inv2j : 0;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M; i++) {
        const uint32_t *r0 = R[0] + (size_t)i * N, *r1 = R[1] + (size_t)i * N,
                       *r2 = R[2] + (size_t)i * N;
        for (size_t j = 0; j < N; j++) {
            size_t e = (size_t)i * N + j;
            int64_t cr, ci;
            if (two_m) {
                int64_t hp = (int64_t)r0[j], hm = (int64_t)r1[j];
                int64_t s = hp + hm;      s -= (s >= m) ? m : 0;
                int64_t d = hp - hm + m;  d -= (d >= m) ? m : 0;
                cr = oz2_zmulmod(s, i2,  m, dinv);
                ci = oz2_zmulmod(d, i2j, m, dinv);
            } else {
                int64_t t1 = (int64_t)r0[j], t2 = (int64_t)r1[j], t3 = (int64_t)r2[j];
                cr = t1 - t2 + m;          cr -= (cr >= m) ? m : 0;
                ci = t3 - t1 - t2 + 2 * m;
                ci -= (ci >= m) ? m : 0;
                ci -= (ci >= m) ? m : 0;
            }
            resR[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)cr;
            resI[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)ci;
        }
    }
}

static void free_planes(int8_t **P, int n)
{
    if (!P) return;
    for (int i = 0; i < n; i++) oz2_free(P[i]);
    free(P);
}
static int8_t **alloc_planes(int n, size_t sz)
{
    int8_t **P = (int8_t **)calloc((size_t)n, sizeof(int8_t *));
    if (!P) return NULL;
    for (int i = 0; i < n; i++) {
        P[i] = (int8_t *)oz2_alloc(sz);
        if (!P[i]) { free_planes(P, n); return NULL; }
        memset(P[i], 0, sz);
    }
    return P;
}

/* Steps 2 and 3 of the complex driver on the INT8 engine: the significand
 * matrices are already built, the residue planes of Cr and Ci come out.
 * `res' holds 2 planes for 2M/3M and 4 (ArBr, AiBi, ArBi, AiBr) for 4M. */
int oz2_zgemm_i8_run(oz2_zctx *zc, size_t M, size_t N, size_t K,
                     const oz2_digmat *DAr, const oz2_digmat *DAi,
                     const oz2_digmat *DBr, const oz2_digmat *DBi,
                     const uint32_t *pwtab, uint32_t *const res[4],
                     oz2_zprof *pr)
{
    oz2_ctx *c = zc->rc;
    const int L = c->L, npl = c->nplane;
    const int four = (zc->method == OZ2_Z4M);
    const size_t MP = OZ2_ALIGN(M, 32), NP = OZ2_ALIGN(N, 32);
    const size_t szA = oz2_amx_packA_size(M, K), szB = oz2_amx_packB_size(K, N);
    const size_t gsz = MP * NP * sizeof(int32_t);
    int8_t **PA = NULL, **PB = NULL, **PA2 = NULL, **PB2 = NULL;
    int32_t *G[3] = {0};
    uint32_t *R[3] = {0};
    int rc = 0;
    double tt;

    PA = alloc_planes(npl, szA); PB = alloc_planes(npl, szB);
    if (!PA || !PB) { rc = -1; goto done; }
    if (four) {
        PA2 = alloc_planes(npl, szA); PB2 = alloc_planes(npl, szB);
        if (!PA2 || !PB2) { rc = -1; goto done; }
    }
    for (int q = 0; q < 3; q++) {
        G[q] = (int32_t *)oz2_alloc(gsz);
        R[q] = (uint32_t *)oz2_alloc(M * N * sizeof(uint32_t));
        if (!G[q] || !R[q]) { rc = -1; goto done; }
    }

    /* ---- residues -> packed INT8 tiles --------------------------------- */
    tt = oz2_wtime();
    if (four) {
        int lb = OZ2_LBLK;
        for (int l0 = 0; l0 < L; l0 += lb) {
            int l1 = (l0 + lb < L) ? l0 + lb : L;
            oz2_pack_residue_A(DAr, M, K, c, l0, l1, pwtab, PA);
            oz2_pack_residue_A(DAi, M, K, c, l0, l1, pwtab, PA2);
            oz2_pack_residue_B(DBr, K, N, c, l0, l1, pwtab, PB);
            oz2_pack_residue_B(DBi, K, N, c, l0, l1, pwtab, PB2);
        }
    } else {
        int lb = OZ2_LBLK;
        for (int l0 = 0; l0 < L; l0 += lb) {
            int l1 = (l0 + lb < L) ? l0 + lb : L;
            oz2_zpack_residue_A(DAr, DAi, M, K, c, zc->zm, l0, l1, pwtab, 0, PA);
            oz2_zpack_residue_B(DBr, DBi, K, N, c, zc->zm, l0, l1, pwtab, PB);
        }
    }
    pr->t_res += oz2_wtime() - tt;

    /* ---- modulus loop: exact INT8 GEMMs + modular recombination -------- */
    for (int l = 0; l < L; l++) {
        const oz2_mod *md = &c->mod[l];
        const int nsub = (md->nlimb == 1) ? 1 : 3;
        const int nop  = four ? 4 : (zc->zm[l].two_m ? 2 : 3);
        for (int q = 0; q < nop; q++) {
            /* 4M pairs: (Ar,Br) (Ai,Bi) (Ar,Bi) (Ai,Br) */
            int8_t **pa = four ? ((q == 1 || q == 3) ? PA2 : PA) : PA;
            int8_t **pb = four ? ((q == 1 || q == 2) ? PB2 : PB) : PB;
            int base = four ? (int)md->plane : (int)md->plane + q * nsub;
            tt = oz2_wtime();
            for (int s = 0; s < nsub; s++)
                oz2_amx_gemm_i8(M, N, K, pa[base + s], pb[base + s], G[s]);
            pr->t_gemm += oz2_wtime() - tt;
            pr->planes += nsub;
            pr->gemm_ops += 2.0 * (double)M * (double)N
                          * (double)OZ2_ALIGN(K, 64) * (double)nsub;
            tt = oz2_wtime();
            if (four) {
                int32_t *const GG[3] = { G[0], G[1], G[2] };
#pragma omp parallel for schedule(static)
                for (long i = 0; i < (long)M; i++)
                    oz2_reduce_rows(res[q], 1, L, l, (size_t)i, (size_t)i + 1,
                                    N, NP, nsub, GG, md);
            } else {
                int32_t *const GG[3] = { G[0], G[1], G[2] };
                zmod_plane(M, N, NP, nsub, GG, md, R[q]);
            }
            pr->t_red += oz2_wtime() - tt;
        }
        if (!four) {
            tt = oz2_wtime();
            uint32_t *const RR[3] = { R[0], R[1], R[2] };
            zcombine_planes(M, N, L, l, zc->zm[l].two_m, md, &zc->zm[l],
                            RR, res[0], res[1]);
            pr->t_red += oz2_wtime() - tt;
        }
    }

done:
    free_planes(PA, npl); free_planes(PB, npl);
    free_planes(PA2, npl); free_planes(PB2, npl);
    for (int q = 0; q < 3; q++) { oz2_free(G[q]); oz2_free(R[q]); }
    return rc;
}

/* --------------------------------------------------------------- HERK
 * C = A A^H on the INT8 engine.
 *
 * The 2M corollary needs Chat = Ahat Acheck^T, i.e. the second operand used
 * *transposed*.  The two kernels differ in whether that is free:
 *
 *   aarch64 (i8mm/SMMLA)
 *     PA[((mi*KB8+kb)*4 + r)*16 + p*8 + kk] = A[mi*8+2r+p][kb*8+kk]
 *     PB[((nj*KB8+kb)*4 + c)*16 + p*8 + kk] = B[kb*8+kk][nj*8+2c+p]
 *     Writing T for the transpose of B, the two index formulas coincide:
 *     packing T with the A packer *is* packing B = T^T with the B packer.
 *     So an A-packed operand can be handed to the kernel as its B argument
 *     and the result is X Y^T -- no transpose, no second conversion.
 *
 *   x86-64 (AMX/VNNI)
 *     PB interleaves four k values with sixteen j values, which the A layout
 *     never does, so the same trick does not apply.
 *
 * The path below is therefore built only where the coincidence holds; the
 * caller falls back to the binary64 HERK elsewhere.  The 3M/4M baseline
 * needs Ar Ar^T, Ai Ai^T and Ai Ar^T, and since there is no INT8 SYRK the
 * first two are full products, so the structural advantage of 2M here is
 * three GEMMs against one rather than the binary64 path's two against one. */

int oz2_zherk_i8_supported(void)
{
#if defined(__aarch64__)
    return 1;
#else
    return 0;
#endif
}

/* Chat -> residues of Cr and Ci, using Chat^T for the second half. */
static void zherk_combine_2m(size_t n, int L, int l, const uint32_t *R0,
                             const oz2_mod *md, const oz2_zmod *zm,
                             uint32_t *resR, uint32_t *resI)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
    const int64_t i2 = (int64_t)zm->inv2, i2j = (int64_t)zm->inv2j;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++)
        for (size_t j = 0; j < n; j++) {
            int64_t hp = (int64_t)R0[(size_t)i * n + j];
            int64_t hm = (int64_t)R0[j * n + (size_t)i];
            int64_t s = hp + hm;      s -= (s >= m) ? m : 0;
            int64_t d = hp - hm + m;  d -= (d >= m) ? m : 0;
            size_t e = (size_t)i * n + j;
            resR[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)oz2_zmulmod(s, i2,  m, dinv);
            resI[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)oz2_zmulmod(d, i2j, m, dinv);
        }
}

/* P1 = Ar Ar^T, P2 = Ai Ai^T, P3 = Ai Ar^T -> residues of Cr and Ci. */
static void zherk_combine_3m(size_t n, int L, int l, const uint32_t *P1,
                             const uint32_t *P2, const uint32_t *P3,
                             const oz2_mod *md, uint32_t *resR, uint32_t *resI)
{
    const int64_t m = (int64_t)md->m;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++)
        for (size_t j = 0; j < n; j++) {
            size_t e = (size_t)i * n + j;
            int64_t cr = (int64_t)P1[e] + (int64_t)P2[e];
            cr -= (cr >= m) ? m : 0;
            int64_t ci = (int64_t)P3[e] - (int64_t)P3[j * n + (size_t)i] + m;
            ci -= (ci >= m) ? m : 0;
            resR[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)cr;
            resI[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)ci;
        }
}

int oz2_zherk_i8_run(oz2_zctx *zc, size_t n, size_t k,
                     const oz2_digmat *DAr, const oz2_digmat *DAi,
                     const uint32_t *pwtab, uint32_t *resR, uint32_t *resI,
                     oz2_zprof *pr)
{
    oz2_ctx *c = zc->rc;
    const int L = c->L, npl = c->nplane;
    const size_t NP = OZ2_ALIGN(n, 32);
    const size_t szA = oz2_amx_packA_size(n, k);
    const size_t gsz = NP * NP * sizeof(int32_t);
    int8_t **PA = NULL;
    int32_t *G[3] = {0};
    uint32_t *R[3] = {0};
    int rc = 0;
    double tt;

    PA = alloc_planes(npl, szA);
    if (!PA) { rc = -1; goto done; }
    for (int q = 0; q < 3; q++) {
        G[q] = (int32_t *)oz2_alloc(gsz);
        R[q] = (uint32_t *)oz2_alloc(n * n * sizeof(uint32_t));
        if (!G[q] || !R[q]) { rc = -1; goto done; }
    }

    tt = oz2_wtime();
    for (int l0 = 0; l0 < L; l0 += OZ2_LBLK) {
        int l1 = (l0 + OZ2_LBLK < L) ? l0 + OZ2_LBLK : L;
        oz2_zpack_residue_A(DAr, DAi, n, k, c, zc->zm, l0, l1, pwtab, 1, PA);
    }
    pr->t_res += oz2_wtime() - tt;

    for (int l = 0; l < L; l++) {
        const oz2_mod *md = &c->mod[l];
        const int nsub = (md->nlimb == 1) ? 1 : 3;
        const int two = zc->zm[l].two_m;
        /* operand q of this modulus starts at plane md->plane + q * nsub */
        const int nprod = two ? 1 : 3;
        const int aq[3] = { 0, 1, 1 }, bq[3] = { 0, 1, 0 };
        for (int q = 0; q < nprod; q++) {
            int8_t **pa = PA;
            int abase = (int)md->plane + (two ? 0 : aq[q]) * nsub;
            int bbase = (int)md->plane + (two ? 1 : bq[q]) * nsub;
            tt = oz2_wtime();
            for (int s = 0; s < nsub; s++)
                oz2_amx_gemm_i8(n, n, k, pa[abase + s], pa[bbase + s], G[s]);
            pr->t_gemm += oz2_wtime() - tt;
            pr->planes += nsub;
            pr->gemm_ops += 2.0 * (double)n * (double)n
                          * (double)OZ2_ALIGN(k, 64) * (double)nsub;
            tt = oz2_wtime();
            { int32_t *const GG[3] = { G[0], G[1], G[2] };
              zmod_plane(n, n, NP, nsub, GG, md, R[q]); }
            pr->t_red += oz2_wtime() - tt;
        }
        tt = oz2_wtime();
        if (two) zherk_combine_2m(n, L, l, R[0], md, &zc->zm[l], resR, resI);
        else     zherk_combine_3m(n, L, l, R[0], R[1], R[2], md, resR, resI);
        pr->t_red += oz2_wtime() - tt;
    }

done:
    free_planes(PA, npl);
    for (int q = 0; q < 3; q++) { oz2_free(G[q]); oz2_free(R[q]); }
    return rc;
}
