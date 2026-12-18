/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zpack.c -- complex operand generation for the INT8 matrix engines.
 *
 * The binary64 back-end of the complex driver (oz2_zsplit.c) turns the two
 * significand matrices into *dense binary64* operand matrices; this file does
 * the same job for the INT8 back-end, writing the operands straight into the
 * packed tile layout the AMX / i8mm kernels consume.  The combination rule is
 * identical -- it is modular arithmetic on the centered residues, and does
 * not care what engine multiplies them afterwards:
 *
 *     2M:  Ahat = Ar + j Ai,  Acheck = Ar - j Ai        (2 operand planes)
 *     3M:  A0 = Ar, A1 = Ai, As = Ar + Ai               (3 operand planes)
 *
 * so one modulus costs 2 (resp. 3) INT8 GEMMs for a one-limb modulus and
 * 6 (resp. 9) for a two-limb one, exactly the plane count the planner in
 * oz2_zctx.c charges it.  Since a centered residue of a one-limb modulus
 * (m <= 255) fits in a signed byte and the combination stays inside the same
 * residue class, no bound changes relative to the real scheme.
 *
 * The plane index of operand q, limb sub-plane s of modulus l is
 *
 *     ctx->mod[l].plane + q * nsub + s,   nsub = (nlimb == 1) ? 1 : 3,
 *
 * and the sub-plane order within a two-limb modulus is (l0, ls, l1), the same
 * order oz2_reduce_rows() expects when it undoes the balanced base-128
 * Karatsuba split.
 *
 * The tile layouts are those of the two kernels (see oz2_amx.c, oz2_i8mm.c);
 * they are reproduced here rather than shared because the real packers fuse
 * the residue sweep with the store and there is no seam to hook into.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_internal.h"
#include "oz2_zinternal.h"

/* ------------------------------------------------------- modular helpers */

/* v -> its centered representative mod m (|v| < m^2, no division) */
static inline int32_t zred(int64_t v, int32_t m, double dinv)
{
    int64_t q = (int64_t)((double)v * dinv);
    int64_t r = v - q * (int64_t)m;
    r -= (r >= m) ? m : 0;
    r -= (r >= m) ? m : 0;
    r += (r <  0) ? m : 0;
    r += (r <  0) ? m : 0;
    return (int32_t)((r > (m >> 1)) ? r - m : r);
}

/* both already centered: one correction each way is enough */
static inline int32_t zadd_center(int32_t a, int32_t b, int32_t m)
{
    int32_t s = a + b;
    const int32_t half = m >> 1;
    s -= (s >  half) ? m : 0;
    s += (s < -half) ? m : 0;
    return s;
}

/* balanced base-128 split of a centered residue (cf. oz2_split.c) */
static inline void zsplit2(int32_t r, int8_t *l0, int8_t *l1, int8_t *ls)
{
    int32_t q = (r >= 0) ? (r + OZ2_S2 / 2) / OZ2_S2 : -((-r + OZ2_S2 / 2) / OZ2_S2);
    int32_t r0 = r - q * OZ2_S2;
    *l0 = (int8_t)r0; *l1 = (int8_t)q; *ls = (int8_t)(r0 + q);
}

/* one modulus, one run of K (or N) elements: the residues of the real and
 * imaginary significands -> `nop' centered operand vectors */
static inline int zcombine(const int32_t *rr, const int32_t *ri, size_t n,
                           int32_t m, double dinv, uint32_t jr, int two_m,
                           int32_t *op[3])
{
    if (two_m) {
        for (size_t k = 0; k < n; k++) {
            int64_t ja = (int64_t)jr * (int64_t)ri[k];
            op[0][k] = zred((int64_t)rr[k] + ja, m, dinv);
            op[1][k] = zred((int64_t)rr[k] - ja, m, dinv);
        }
        return 2;
    }
    for (size_t k = 0; k < n; k++) {
        op[0][k] = rr[k];
        op[1][k] = ri[k];
        op[2][k] = zadd_center(rr[k], ri[k], m);
    }
    return 3;
}

#if defined(__x86_64__)
/* ------------------------------------------------------- AMX tile layout */
/*   PA[((mi*KB + kb)*16 + r)*64 + kk] = A[mi*16 + r][kb*64 + kk]
 *   PB[((nj*KB + kb)*16 + kr)*64 + kd*16 + jj] = B[kb*64 + kr*4 + kd][nj*16 + jj]
 */
static inline __m512i zcvt64_i32_i8(const int32_t *p)
{
    __m128i a = _mm512_cvtepi32_epi8(_mm512_loadu_si512((const void *)(p     )));
    __m128i b = _mm512_cvtepi32_epi8(_mm512_loadu_si512((const void *)(p + 16)));
    __m128i c = _mm512_cvtepi32_epi8(_mm512_loadu_si512((const void *)(p + 32)));
    __m128i d = _mm512_cvtepi32_epi8(_mm512_loadu_si512((const void *)(p + 48)));
    __m512i v = _mm512_castsi128_si512(a);
    v = _mm512_inserti64x2(v, b, 1);
    v = _mm512_inserti64x2(v, c, 2);
    v = _mm512_inserti64x2(v, d, 3);
    return v;
}
static inline void zvnni_xpose_4x16(const int8_t *r0, const int8_t *r1,
                                    const int8_t *r2, const int8_t *r3, int8_t *out)
{
    __m128i x0 = _mm_loadu_si128((const __m128i *)r0);
    __m128i x1 = _mm_loadu_si128((const __m128i *)r1);
    __m128i x2 = _mm_loadu_si128((const __m128i *)r2);
    __m128i x3 = _mm_loadu_si128((const __m128i *)r3);
    __m128i a = _mm_unpacklo_epi8(x0, x1), b = _mm_unpackhi_epi8(x0, x1);
    __m128i c = _mm_unpacklo_epi8(x2, x3), d = _mm_unpackhi_epi8(x2, x3);
    __m512i v = _mm512_castsi128_si512(_mm_unpacklo_epi16(a, c));
    v = _mm512_inserti64x2(v, _mm_unpackhi_epi16(a, c), 1);
    v = _mm512_inserti64x2(v, _mm_unpacklo_epi16(b, d), 2);
    v = _mm512_inserti64x2(v, _mm_unpackhi_epi16(b, d), 3);
    _mm512_storeu_si512((__m512i *)out, v);
}

void oz2_zpack_residue_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t M, size_t K, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int herk, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB = KP / 64;
    const unsigned nd = Dr->nd;
#pragma omp parallel
    {
        int32_t *rr = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int32_t *ri = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int32_t *ob[3];
        int8_t  *b0 = (int8_t *)oz2_alloc(KP + 64), *b1 = (int8_t *)oz2_alloc(KP + 64),
                *bs = (int8_t *)oz2_alloc(KP + 64);
        for (int q = 0; q < 3; q++) ob[q] = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        memset(b0, 0, KP + 64); memset(b1, 0, KP + 64); memset(bs, 0, KP + 64);
        for (size_t k = K; k < KP; k++) { rr[k] = ri[k] = 0;
            ob[0][k] = ob[1][k] = ob[2][k] = 0; }
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const size_t mi = (size_t)i / 16, r = (size_t)i % 16;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                const int nsub = (md->nlimb == 1) ? 1 : 3;
                oz2_residue_run(Dr->dig + (size_t)i * nd * K, Dr->sgn + (size_t)i * K,
                                K, K, nd, md, pwtab + (size_t)l * nd, rr);
                oz2_residue_run(Di->dig + (size_t)i * nd * K, Di->sgn + (size_t)i * K,
                                K, K, nd, md, pwtab + (size_t)l * nd, ri);
                int nop = zcombine(rr, ri, K, (int32_t)md->m, md->dinv,
                                   zm[l].j, zm[l].two_m, ob);
                /* the symmetry-aware HERK needs only Ar and Ai from a 3M
                 * modulus -- the Karatsuba cross operand has no use there */
                if (herk && nop == 3) nop = 2;
                for (int q = 0; q < nop; q++) {
                    if (nsub == 1) {
                        int8_t *dst = planes[md->plane + q];
                        for (size_t kb = 0; kb < KB; kb++)
                            _mm512_storeu_si512((__m512i *)(dst + ((mi * KB + kb) * 16 + r) * 64),
                                                zcvt64_i32_i8(ob[q] + kb * 64));
                    } else {
                        for (size_t k = 0; k < KP; k++)
                            zsplit2(ob[q][k], &b0[k], &b1[k], &bs[k]);
                        int8_t *d0 = planes[md->plane + q * 3],
                               *ds = planes[md->plane + q * 3 + 1],
                               *d1 = planes[md->plane + q * 3 + 2];
                        for (size_t kb = 0; kb < KB; kb++) {
                            size_t off = ((mi * KB + kb) * 16 + r) * 64;
                            memcpy(d0 + off, b0 + kb * 64, 64);
                            memcpy(ds + off, bs + kb * 64, 64);
                            memcpy(d1 + off, b1 + kb * 64, 64);
                        }
                    }
                }
            }
        }
        oz2_free(rr); oz2_free(ri); oz2_free(b0); oz2_free(b1); oz2_free(bs);
        for (int q = 0; q < 3; q++) oz2_free(ob[q]);
    }
}

void oz2_zpack_residue_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t K, size_t N, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB = KP / 64, NP = OZ2_ALIGN(N, 32);
    const unsigned nd = Dr->nd;
    const size_t KG = (K + 3) / 4;
#pragma omp parallel
    {
        int32_t *rr = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        int32_t *ri = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        int32_t *ob[3];
        for (int q = 0; q < 3; q++) ob[q] = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        /* [operand q][limb sub-plane p][k in the group] rows of int8 */
        const size_t ls = NP + 64;
        int8_t *lb = (int8_t *)oz2_alloc(3 * 3 * 4 * ls);
        memset(lb, 0, 3 * 3 * 4 * ls);
#define ZLB(q, p, kd)  (lb + (((size_t)(q) * 3 + (size_t)(p)) * 4 + (size_t)(kd)) * ls)
#pragma omp for schedule(static)
        for (long g = 0; g < (long)KG; g++) {
            const size_t k4 = (size_t)g * 4;
            const size_t kb = k4 / 64, kr = (k4 % 64) / 4;
            const size_t base = (kb * 16 + kr) * 64;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                const int nsub = (md->nlimb == 1) ? 1 : 3;
                const int nop = zm[l].two_m ? 2 : 3;
                /* the digit sweep is the expensive part and does not depend on
                 * the operand, so it runs once per k and feeds all of them */
                for (size_t kd = 0; kd < 4; kd++) {
                    size_t k = k4 + kd;
                    if (k >= K) {
                        for (int q = 0; q < nop; q++)
                            for (int p = 0; p < nsub; p++)
                                memset(ZLB(q, p, kd), 0, NP);
                        continue;
                    }
                    oz2_residue_run(Dr->dig + k * nd * N, Dr->sgn + k * N,
                                    N, N, nd, md, pwtab + (size_t)l * nd, rr);
                    oz2_residue_run(Di->dig + k * nd * N, Di->sgn + k * N,
                                    N, N, nd, md, pwtab + (size_t)l * nd, ri);
                    zcombine(rr, ri, N, (int32_t)md->m, md->dinv,
                             zm[l].j, zm[l].two_m, ob);
                    for (int q = 0; q < nop; q++) {
                        int8_t *o0 = ZLB(q, 0, kd), *os = ZLB(q, 1, kd),
                               *o1 = ZLB(q, 2, kd);
                        if (nsub == 1) {
                            for (size_t j = 0; j < N; j++) o0[j] = (int8_t)ob[q][j];
                            memset(o0 + N, 0, NP - N);
                        } else {
                            for (size_t j = 0; j < N; j++)
                                zsplit2(ob[q][j], &o0[j], &o1[j], &os[j]);
                            memset(o0 + N, 0, NP - N); memset(os + N, 0, NP - N);
                            memset(o1 + N, 0, NP - N);
                        }
                    }
                }
                for (int q = 0; q < nop; q++)
                    for (int p = 0; p < nsub; p++) {
                        int8_t *dst = planes[md->plane + q * nsub + p] + base;
                        for (size_t nj = 0; nj < NP / 16; nj++)
                            zvnni_xpose_4x16(ZLB(q, p, 0) + nj * 16,
                                             ZLB(q, p, 1) + nj * 16,
                                             ZLB(q, p, 2) + nj * 16,
                                             ZLB(q, p, 3) + nj * 16,
                                             dst + nj * KB * 1024);
                    }
            }
        }
#undef ZLB
        oz2_free(rr); oz2_free(ri); oz2_free(lb);
        for (int q = 0; q < 3; q++) oz2_free(ob[q]);
    }
}

#elif defined(__aarch64__)
/* -------------------------------------------------- i8mm (SMMLA) layout */
/*   PA[((mi*KB8 + kb)*4 + r)*16 + p*8 + kk] = A[mi*8 + 2r+p][kb*8 + kk]
 *   PB[((nj*KB8 + kb)*4 + c)*16 + p*8 + kk] = B[kb*8 + kk][nj*8 + 2c+p]
 */
static inline void zstore8_i32_i8(int8_t *dst, const int32_t *src)
{
    int16x8_t w = vcombine_s16(vmovn_s32(vld1q_s32(src)),
                               vmovn_s32(vld1q_s32(src + 4)));
    vst1_s8(dst, vmovn_s16(w));
}
static inline void zxpose8x8(const int8_t *r0, const int8_t *r1,
                             const int8_t *r2, const int8_t *r3,
                             const int8_t *r4, const int8_t *r5,
                             const int8_t *r6, const int8_t *r7, int8_t *dst)
{
    int8x8x2_t t01 = vtrn_s8(vld1_s8(r0), vld1_s8(r1));
    int8x8x2_t t23 = vtrn_s8(vld1_s8(r2), vld1_s8(r3));
    int8x8x2_t t45 = vtrn_s8(vld1_s8(r4), vld1_s8(r5));
    int8x8x2_t t67 = vtrn_s8(vld1_s8(r6), vld1_s8(r7));
    int16x4x2_t u02 = vtrn_s16(vreinterpret_s16_s8(t01.val[0]),
                               vreinterpret_s16_s8(t23.val[0]));
    int16x4x2_t u13 = vtrn_s16(vreinterpret_s16_s8(t01.val[1]),
                               vreinterpret_s16_s8(t23.val[1]));
    int16x4x2_t u46 = vtrn_s16(vreinterpret_s16_s8(t45.val[0]),
                               vreinterpret_s16_s8(t67.val[0]));
    int16x4x2_t u57 = vtrn_s16(vreinterpret_s16_s8(t45.val[1]),
                               vreinterpret_s16_s8(t67.val[1]));
    int32x2x2_t v04 = vtrn_s32(vreinterpret_s32_s16(u02.val[0]),
                               vreinterpret_s32_s16(u46.val[0]));
    int32x2x2_t v15 = vtrn_s32(vreinterpret_s32_s16(u13.val[0]),
                               vreinterpret_s32_s16(u57.val[0]));
    int32x2x2_t v26 = vtrn_s32(vreinterpret_s32_s16(u02.val[1]),
                               vreinterpret_s32_s16(u46.val[1]));
    int32x2x2_t v37 = vtrn_s32(vreinterpret_s32_s16(u13.val[1]),
                               vreinterpret_s32_s16(u57.val[1]));
    vst1q_s8(dst,      vreinterpretq_s8_s32(vcombine_s32(v04.val[0], v15.val[0])));
    vst1q_s8(dst + 16, vreinterpretq_s8_s32(vcombine_s32(v26.val[0], v37.val[0])));
    vst1q_s8(dst + 32, vreinterpretq_s8_s32(vcombine_s32(v04.val[1], v15.val[1])));
    vst1q_s8(dst + 48, vreinterpretq_s8_s32(vcombine_s32(v26.val[1], v37.val[1])));
}

void oz2_zpack_residue_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t M, size_t K, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int herk, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB8 = KP / 8;
    const unsigned nd = Dr->nd;
#pragma omp parallel
    {
        int32_t *rr = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int32_t *ri = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int32_t *ob[3];
        for (int q = 0; q < 3; q++) ob[q] = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int8_t *b0 = (int8_t *)oz2_alloc(KP + 64), *b1 = (int8_t *)oz2_alloc(KP + 64),
               *bs = (int8_t *)oz2_alloc(KP + 64);
        memset(b0, 0, KP + 64); memset(b1, 0, KP + 64); memset(bs, 0, KP + 64);
        for (size_t k = K; k < KP; k++) { rr[k] = ri[k] = 0;
            ob[0][k] = ob[1][k] = ob[2][k] = 0; }
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const size_t mi = (size_t)i / 8, r = ((size_t)i % 8) / 2, p = (size_t)i % 2;
            const size_t off0 = (mi * KB8 * 4 + r) * 16 + p * 8;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                const int nsub = (md->nlimb == 1) ? 1 : 3;
                oz2_residue_run(Dr->dig + (size_t)i * nd * K, Dr->sgn + (size_t)i * K,
                                K, K, nd, md, pwtab + (size_t)l * nd, rr);
                oz2_residue_run(Di->dig + (size_t)i * nd * K, Di->sgn + (size_t)i * K,
                                K, K, nd, md, pwtab + (size_t)l * nd, ri);
                int nop = zcombine(rr, ri, K, (int32_t)md->m, md->dinv,
                                   zm[l].j, zm[l].two_m, ob);
                /* the symmetry-aware HERK needs only Ar and Ai from a 3M
                 * modulus -- the Karatsuba cross operand has no use there */
                if (herk && nop == 3) nop = 2;
                for (int q = 0; q < nop; q++) {
                    if (nsub == 1) {
                        int8_t *dst = planes[md->plane + q] + off0;
                        for (size_t kb = 0; kb < KB8; kb++)
                            zstore8_i32_i8(dst + kb * 64, ob[q] + kb * 8);
                    } else {
                        for (size_t k = 0; k < KP; k++)
                            zsplit2(ob[q][k], &b0[k], &b1[k], &bs[k]);
                        int8_t *d0 = planes[md->plane + q * 3]     + off0,
                               *ds = planes[md->plane + q * 3 + 1] + off0,
                               *d1 = planes[md->plane + q * 3 + 2] + off0;
                        for (size_t kb = 0; kb < KB8; kb++) {
                            memcpy(d0 + kb * 64, b0 + kb * 8, 8);
                            memcpy(ds + kb * 64, bs + kb * 8, 8);
                            memcpy(d1 + kb * 64, b1 + kb * 8, 8);
                        }
                    }
                }
            }
        }
        oz2_free(rr); oz2_free(ri); oz2_free(b0); oz2_free(b1); oz2_free(bs);
        for (int q = 0; q < 3; q++) oz2_free(ob[q]);
    }
}

void oz2_zpack_residue_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t K, size_t N, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB8 = KP / 8, NP = OZ2_ALIGN(N, 32);
    const unsigned nd = Dr->nd;
    const size_t KG8 = (K + 7) / 8;
#pragma omp parallel
    {
        int32_t *rr = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        int32_t *ri = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        int32_t *ob[3];
        for (int q = 0; q < 3; q++) ob[q] = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        /* [operand q][limb sub-plane p][k in the group] rows of int8 */
        const size_t ls = NP + 64;
        int8_t *lb = (int8_t *)oz2_alloc(3 * 3 * 8 * ls);
        memset(lb, 0, 3 * 3 * 8 * ls);
#define ZLB(q, p, kk)  (lb + (((size_t)(q) * 3 + (size_t)(p)) * 8 + (size_t)(kk)) * ls)
#pragma omp for schedule(static)
        for (long g = 0; g < (long)KG8; g++) {
            const size_t k8 = (size_t)g * 8, kb = (size_t)g;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                const int nsub = (md->nlimb == 1) ? 1 : 3;
                const int nop = zm[l].two_m ? 2 : 3;
                /* the digit sweep is the expensive part and does not depend on
                 * the operand, so it runs once per k and feeds all of them */
                for (size_t kk = 0; kk < 8; kk++) {
                    size_t k = k8 + kk;
                    if (k >= K) {
                        for (int q = 0; q < nop; q++)
                            for (int p = 0; p < nsub; p++)
                                memset(ZLB(q, p, kk), 0, NP);
                        continue;
                    }
                    oz2_residue_run(Dr->dig + k * nd * N, Dr->sgn + k * N,
                                    N, N, nd, md, pwtab + (size_t)l * nd, rr);
                    oz2_residue_run(Di->dig + k * nd * N, Di->sgn + k * N,
                                    N, N, nd, md, pwtab + (size_t)l * nd, ri);
                    zcombine(rr, ri, N, (int32_t)md->m, md->dinv,
                             zm[l].j, zm[l].two_m, ob);
                    for (int q = 0; q < nop; q++) {
                        int8_t *o0 = ZLB(q, 0, kk), *os = ZLB(q, 1, kk),
                               *o1 = ZLB(q, 2, kk);
                        if (nsub == 1) {
                            for (size_t j = 0; j < N; j++) o0[j] = (int8_t)ob[q][j];
                            memset(o0 + N, 0, NP - N);
                        } else {
                            for (size_t j = 0; j < N; j++)
                                zsplit2(ob[q][j], &o0[j], &o1[j], &os[j]);
                            memset(o0 + N, 0, NP - N); memset(os + N, 0, NP - N);
                            memset(o1 + N, 0, NP - N);
                        }
                    }
                }
                for (int q = 0; q < nop; q++)
                    for (int p = 0; p < nsub; p++) {
                        int8_t *dst = planes[md->plane + q * nsub + p];
                        for (size_t nj = 0; nj < NP / 8; nj++)
                            zxpose8x8(ZLB(q, p, 0) + nj * 8, ZLB(q, p, 1) + nj * 8,
                                      ZLB(q, p, 2) + nj * 8, ZLB(q, p, 3) + nj * 8,
                                      ZLB(q, p, 4) + nj * 8, ZLB(q, p, 5) + nj * 8,
                                      ZLB(q, p, 6) + nj * 8, ZLB(q, p, 7) + nj * 8,
                                      dst + ((nj * KB8 + kb) * 4) * 16);
                    }
            }
        }
#undef ZLB
        oz2_free(rr); oz2_free(ri); oz2_free(lb);
        for (int q = 0; q < 3; q++) oz2_free(ob[q]);
    }
}
#else
void oz2_zpack_residue_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t M, size_t K, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int herk, int8_t **planes)
{ (void)Dr; (void)Di; (void)M; (void)K; (void)ctx; (void)zm;
  (void)l0; (void)l1; (void)pwtab; (void)planes; }
void oz2_zpack_residue_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t K, size_t N, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int8_t **planes)
{ (void)Dr; (void)Di; (void)K; (void)N; (void)ctx; (void)zm;
  (void)l0; (void)l1; (void)pwtab; (void)planes; }
#endif
