/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_split.c -- MPFR -> shared-exponent integer significands -> centered
 *                INT8 residues, written straight into the AMX tile layout. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "oz2_internal.h"

/* ------------------------------------------------- significand extraction */

static void digits_from_mpz(const mpz_t z, unsigned nd, uint16_t *dst, size_t stride)
{
    mp_size_t nl = (mp_size_t)mpz_size(z);
    const mp_limb_t *lp = mpz_limbs_read(z);
    unsigned d = 0;
    for (mp_size_t i = 0; i < nl && d < nd; i++) {
        mp_limb_t w = lp[i];
        for (int s = 0; s < GMP_NUMB_BITS && d < nd; s += 16, d++)
            dst[(size_t)d * stride] = (uint16_t)((w >> s) & 0xffffu);
    }
    for (; d < nd; d++) dst[(size_t)d * stride] = 0;
}

/* A: shared exponent per row i, digits laid out as [i][d][k]. */
int oz2_digmat_from_mpfr_A(oz2_digmat *D, size_t M, size_t K,
                           const mpfr_t *A, size_t lda, unsigned t, unsigned nd)
{
    memset(D, 0, sizeof *D);
    D->rows = M; D->cols = K; D->nd = nd;
    D->dig = (uint16_t *)oz2_alloc(M * nd * K * sizeof(uint16_t));
    D->sgn = (uint8_t  *)oz2_alloc(M * K);
    D->e   = (mpfr_exp_t *)oz2_alloc(M * sizeof(mpfr_exp_t));
    if (!D->dig || !D->sgn || !D->e) { oz2_digmat_clear(D); return -1; }

#pragma omp parallel
    {
        mpfr_t tmp; mpz_t z;
        mpfr_init2(tmp, (mpfr_prec_t)(t + 64));
        mpz_init2(z, t + 64);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const mpfr_t *row = A + (size_t)i * lda;
            mpfr_exp_t e = 0; int any = 0;
            for (size_t k = 0; k < K; k++)
                if (mpfr_regular_p(row[k])) {
                    mpfr_exp_t ek = mpfr_get_exp(row[k]);
                    if (!any || ek > e) { e = ek; any = 1; }
                }
            D->e[i] = any ? e : 0;
            long shift = (long)t - (long)D->e[i];
            uint16_t *dbase = D->dig + (size_t)i * nd * K;
            uint8_t  *sbase = D->sgn + (size_t)i * K;
            for (size_t k = 0; k < K; k++) {
                if (!mpfr_regular_p(row[k])) {
                    sbase[k] = 0;
                    for (unsigned d = 0; d < nd; d++) dbase[(size_t)d * K + k] = 0;
                    continue;
                }
                mpfr_mul_2si(tmp, row[k], shift, MPFR_RNDN);   /* exact */
                mpfr_get_z(z, tmp, MPFR_RNDN);
                sbase[k] = (uint8_t)(mpz_sgn(z) < 0);
                digits_from_mpz(z, nd, dbase + k, K);
            }
        }
        mpz_clear(z); mpfr_clear(tmp);
    }
    return 0;
}

/* B: shared exponent per column j, digits laid out as [k][d][j]. */
int oz2_digmat_from_mpfr_B(oz2_digmat *D, size_t K, size_t N,
                           const mpfr_t *B, size_t ldb, unsigned t, unsigned nd)
{
    memset(D, 0, sizeof *D);
    D->rows = K; D->cols = N; D->nd = nd;
    D->dig = (uint16_t *)oz2_alloc(K * nd * N * sizeof(uint16_t));
    D->sgn = (uint8_t  *)oz2_alloc(K * N);
    D->e   = (mpfr_exp_t *)oz2_alloc(N * sizeof(mpfr_exp_t));
    if (!D->dig || !D->sgn || !D->e) { oz2_digmat_clear(D); return -1; }

#pragma omp parallel for schedule(static)
    for (long j = 0; j < (long)N; j++) {
        mpfr_exp_t e = 0; int any = 0;
        for (size_t k = 0; k < K; k++) {
            const mpfr_t *x = B + k * ldb + (size_t)j;
            if (mpfr_regular_p(*x)) {
                mpfr_exp_t ek = mpfr_get_exp(*x);
                if (!any || ek > e) { e = ek; any = 1; }
            }
        }
        D->e[j] = any ? e : 0;
    }

#pragma omp parallel
    {
        mpfr_t tmp; mpz_t z;
        mpfr_init2(tmp, (mpfr_prec_t)(t + 64));
        mpz_init2(z, t + 64);
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            const mpfr_t *row = B + (size_t)k * ldb;
            uint16_t *dbase = D->dig + (size_t)k * nd * N;
            uint8_t  *sbase = D->sgn + (size_t)k * N;
            for (size_t j = 0; j < N; j++) {
                if (!mpfr_regular_p(row[j])) {
                    sbase[j] = 0;
                    for (unsigned d = 0; d < nd; d++) dbase[(size_t)d * N + j] = 0;
                    continue;
                }
                long shift = (long)t - (long)D->e[j];
                mpfr_mul_2si(tmp, row[j], shift, MPFR_RNDN);
                mpfr_get_z(z, tmp, MPFR_RNDN);
                sbase[j] = (uint8_t)(mpz_sgn(z) < 0);
                digits_from_mpz(z, nd, dbase + j, N);
            }
        }
        mpz_clear(z); mpfr_clear(tmp);
    }
    return 0;
}

/* ---------------------------------------------------------------------- *
 *  Direct expansion (DD/TD/QD) -> shared-exponent integer significands.
 *
 *  A multi-component value x = sum_c x[c] is a non-overlapping expansion of
 *  binary64 numbers with strictly decreasing magnitude, so:
 *    - the value's binary exponent is that of the leading component x[0];
 *    - trunc(2^shift * x) = sum_c +/-( m_c << (e_c + shift - 52) ), where
 *      x[c] = +/- m_c * 2^(e_c-52) with m_c a 53-bit integer from frexp().
 *  Both are obtained with plain integer shifts and signed adds -- no MPFR,
 *  no mpz_t, and (crucially) no per-element heap allocation, which is what
 *  made the mpfr_t round trip expensive for DD/TD/QD input.
 * ---------------------------------------------------------------------- */

/* acc (nw words, little-endian, two's-complement-free magnitude+sign) <-
 * signed sum of the components of one expansion, scaled by 2^shift. */
/* acc must hold nw+1 words: acc[0] is a 64-bit guard word holding the bits
 * that fall BELOW the fixed point, acc[1..nw] the value. The exact sum is
 * accumulated in two's complement, then a half-ulp is added into the guard
 * word and the guard is dropped -- i.e. the total is rounded to nearest,
 * matching mpfr_get_z(..., MPFR_RNDN) on the MPFR path. On return the
 * nw-word magnitude has been moved down to acc[0..nw-1]. */
static void exp_to_fixed(const double *x, int nc, long shift,
                         uint64_t *acc, int nw, int *sign_out)
{
    const int NW = nw + 1;                     /* [0] = guard, [1..nw] = value */
    for (int i = 0; i < NW; i++) acc[i] = 0;

    for (int c = 0; c < nc; c++) {
        double v = x[c];
        if (v == 0.0 || !isfinite(v)) continue;
        int ec;
        double fr = frexp(v, &ec);                  /* v = fr*2^ec, .5<=|fr|<1 */
        uint64_t m = (uint64_t)ldexp(fabs(fr), 53); /* 53-bit integer mantissa  */
        if (m == 0) continue;
        long sh = shift + (long)ec - 53;            /* |v| = m * 2^sh          */

        long word = (sh >> 6) + 1;                  /* +1: guard word offset   */
        int  bit  = (int)(sh - ((word - 1) << 6));  /* 0..63                   */
        uint64_t part[2];
        part[0] = m << bit;
        part[1] = bit ? (m >> (64 - bit)) : 0;

        if (v > 0.0) {
            for (int q = 0; q < 2; q++) {
                long w = word + q;
                if (w < 0) continue;
                if (w >= NW) break;
                uint64_t old = acc[w];
                acc[w] = old + part[q];
                if (acc[w] < old)
                    for (long i = w + 1; i < NW; i++) { if (++acc[i]) break; }
            }
        } else {
            for (int q = 0; q < 2; q++) {
                long w = word + q;
                if (w < 0) continue;
                if (w >= NW) break;
                uint64_t old = acc[w];
                acc[w] = old - part[q];
                if (old < part[q])
                    for (long i = w + 1; i < NW; i++) { if (acc[i]--) break; }
            }
        }
    }

    /* round to nearest: add half an ulp of the kept part, then drop the guard */
    {
        uint64_t old = acc[0];
        acc[0] = old + (1ULL << 63);
        if (acc[0] < old)
            for (int i = 1; i < NW; i++) { if (++acc[i]) break; }
    }
    for (int i = 0; i < nw; i++) acc[i] = acc[i + 1];   /* drop the guard word */

    /* two's complement -> magnitude + sign */
    int neg = (int)(acc[nw - 1] >> 63);
    if (neg) {
        uint64_t carry = 1;
        for (int i = 0; i < nw; i++) {
            uint64_t t2 = ~acc[i] + carry;
            carry = (carry && t2 == 0) ? 1 : 0;
            acc[i] = t2;
        }
    }
    int nz = 0;
    for (int i = 0; i < nw; i++) if (acc[i]) { nz = 1; break; }
    *sign_out = nz ? (neg ? -1 : 1) : 0;
}

static void digits_from_acc(const uint64_t *acc, int nw, unsigned nd,
                            uint16_t *dst, size_t stride)
{
    unsigned d = 0;
    for (int i = 0; i < nw && d < nd; i++)
        for (int sft = 0; sft < 64 && d < nd; sft += 16, d++)
            dst[(size_t)d * stride] = (uint16_t)((acc[i] >> sft) & 0xffffu);
    for (; d < nd; d++) dst[(size_t)d * stride] = 0;
}

/* exponent of an expansion = exponent of its leading nonzero component,
 * in MPFR's convention (value = 0.f * 2^e, i.e. frexp's exponent). */
static int exp_expo(const double *x, int nc, mpfr_exp_t *out)
{
    for (int c = 0; c < nc; c++)
        if (x[c] != 0.0 && isfinite(x[c])) { int e; frexp(x[c], &e); *out = (mpfr_exp_t)e; return 1; }
    return 0;
}

int oz2_digmat_from_exp_A(oz2_digmat *D, size_t M, size_t K,
                          const double *A, size_t lda, int nc,
                          unsigned t, unsigned nd)
{
    memset(D, 0, sizeof *D);
    D->rows = M; D->cols = K; D->nd = nd;
    D->dig = (uint16_t *)oz2_alloc(M * nd * K * sizeof(uint16_t));
    D->sgn = (uint8_t  *)oz2_alloc(M * K);
    D->e   = (mpfr_exp_t *)oz2_alloc(M * sizeof(mpfr_exp_t));
    if (!D->dig || !D->sgn || !D->e) { oz2_digmat_clear(D); return -1; }
    const int nw = (int)((t + 127) / 64);

#pragma omp parallel
    {
        uint64_t *acc = (uint64_t *)oz2_alloc((size_t)(nw + 1) * sizeof(uint64_t));
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const double *row = A + (size_t)i * lda * (size_t)nc;
            mpfr_exp_t e = 0; int any = 0;
            for (size_t k = 0; k < K; k++) {
                mpfr_exp_t ek;
                if (exp_expo(row + k * (size_t)nc, nc, &ek)) {
                    if (!any || ek > e) { e = ek; any = 1; }
                }
            }
            D->e[i] = any ? e : 0;
            long shift = (long)t - (long)D->e[i];
            uint16_t *dbase = D->dig + (size_t)i * nd * K;
            uint8_t  *sbase = D->sgn + (size_t)i * K;
            for (size_t k = 0; k < K; k++) {
                int sg = 0;
                exp_to_fixed(row + k * (size_t)nc, nc, shift, acc, nw, &sg);
                sbase[k] = (uint8_t)(sg < 0);
                digits_from_acc(acc, nw, nd, dbase + k, K);
            }
        }
        oz2_free(acc);
    }
    return 0;
}

int oz2_digmat_from_exp_B(oz2_digmat *D, size_t K, size_t N,
                          const double *B, size_t ldb, int nc,
                          unsigned t, unsigned nd)
{
    memset(D, 0, sizeof *D);
    D->rows = K; D->cols = N; D->nd = nd;
    D->dig = (uint16_t *)oz2_alloc(K * nd * N * sizeof(uint16_t));
    D->sgn = (uint8_t  *)oz2_alloc(K * N);
    D->e   = (mpfr_exp_t *)oz2_alloc(N * sizeof(mpfr_exp_t));
    if (!D->dig || !D->sgn || !D->e) { oz2_digmat_clear(D); return -1; }
    const int nw = (int)((t + 127) / 64);

#pragma omp parallel for schedule(static)
    for (long j = 0; j < (long)N; j++) {
        mpfr_exp_t e = 0; int any = 0;
        for (size_t k = 0; k < K; k++) {
            const double *x = B + (k * ldb + (size_t)j) * (size_t)nc;
            mpfr_exp_t ek;
            if (exp_expo(x, nc, &ek)) { if (!any || ek > e) { e = ek; any = 1; } }
        }
        D->e[j] = any ? e : 0;
    }

#pragma omp parallel
    {
        uint64_t *acc = (uint64_t *)oz2_alloc((size_t)(nw + 1) * sizeof(uint64_t));
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            const double *row = B + (size_t)k * ldb * (size_t)nc;
            uint16_t *dbase = D->dig + (size_t)k * nd * N;
            uint8_t  *sbase = D->sgn + (size_t)k * N;
            for (size_t j = 0; j < N; j++) {
                long shift = (long)t - (long)D->e[j];
                int sg = 0;
                exp_to_fixed(row + j * (size_t)nc, nc, shift, acc, nw, &sg);
                sbase[j] = (uint8_t)(sg < 0);
                digits_from_acc(acc, nw, nd, dbase + j, N);
            }
        }
        oz2_free(acc);
    }
    return 0;
}

void oz2_digmat_clear(oz2_digmat *D)
{
    if (!D) return;
    oz2_free(D->dig); oz2_free(D->sgn); oz2_free(D->e);
    memset(D, 0, sizeof *D);
}

/* ------------------------------------------------- centered residue kernel */
/* Centered residue of the (magnitude,sign) significand modulo m for a run of
 * `n` elements whose base-2^16 digits are `stride` apart.  The digit loop is
 * the outer one so that the element loop vectorises (AVX-512, 16 or 8 lanes). */

#define OZ2_CH 128u        /* elements per SIMD chunk */

static void residue_run_u32(const uint16_t *dig, const uint8_t *sgn,
                            size_t n, size_t stride, unsigned nd,
                            uint32_t m, double dinv,
                            const uint32_t *pw, int32_t *out)
{
    const int32_t mi = (int32_t)m, half = (int32_t)(m >> 1);
    uint32_t acc[OZ2_CH];
    for (size_t x0 = 0; x0 < n; x0 += OZ2_CH) {
        size_t nc = OZ2_MIN(OZ2_CH, n - x0);
        for (size_t i = 0; i < nc; i++) acc[i] = 0;
        for (unsigned d = 0; d < nd; d++) {
            const uint16_t *dp = dig + (size_t)d * stride + x0;
            uint32_t c = pw[d];
            for (size_t i = 0; i < nc; i++) acc[i] += (uint32_t)dp[i] * c;
        }
        for (size_t i = 0; i < nc; i++) {
            uint32_t q = (uint32_t)((double)acc[i] * dinv);
            int32_t r = (int32_t)acc[i] - (int32_t)(q * m);
            r -= (r >= mi) ? mi : 0;
            r -= (r >= mi) ? mi : 0;
            r += (r <  0)  ? mi : 0;
            r = (sgn[x0 + i] & (r != 0)) ? mi - r : r;
            out[x0 + i] = (r > half) ? r - mi : r;
        }
    }
}

static void residue_run_u64(const uint16_t *dig, const uint8_t *sgn,
                            size_t n, size_t stride, unsigned nd,
                            uint32_t m, double dinv,
                            const uint32_t *pw, int32_t *out)
{
    const int64_t mi = (int64_t)m, half = (int64_t)(m >> 1);
    uint64_t acc[OZ2_CH];
    for (size_t x0 = 0; x0 < n; x0 += OZ2_CH) {
        size_t nc = OZ2_MIN(OZ2_CH, n - x0);
        for (size_t i = 0; i < nc; i++) acc[i] = 0;
        for (unsigned d = 0; d < nd; d++) {
            const uint16_t *dp = dig + (size_t)d * stride + x0;
            uint64_t c = pw[d];
            for (size_t i = 0; i < nc; i++) acc[i] += (uint64_t)dp[i] * c;
        }
        for (size_t i = 0; i < nc; i++) {
            uint64_t q = (uint64_t)((double)acc[i] * dinv);
            int64_t r = (int64_t)acc[i] - (int64_t)(q * (uint64_t)m);
            r -= (r >= mi) ? mi : 0;
            r -= (r >= mi) ? mi : 0;
            r += (r <  0)  ? mi : 0;
            r = (sgn[x0 + i] && r) ? mi - r : r;
            out[x0 + i] = (int32_t)((r > half) ? r - mi : r);
        }
    }
}

/* The 32-bit accumulator holds nd terms of at most (2^16-1)*(m-1); with
 * m <= 255 that stays below 2^32 as long as nd <= 257 (t <= ~4100 bits).
 * Anything wider -- in particular every modulus of the binary64 backend,
 * which are around 2^21 -- goes through the 64-bit path. */
#define OZ2_ND_U32_MAX 250u

static inline void residue_run(const uint16_t *dig, const uint8_t *sgn,
                               size_t n, size_t stride, unsigned nd,
                               const oz2_mod *md, const uint32_t *pw, int32_t *out)
{
    if (md->m <= OZ2_M1_MAX && nd <= OZ2_ND_U32_MAX)
        residue_run_u32(dig, sgn, n, stride, nd, md->m, md->dinv, pw, out);
    else
        residue_run_u64(dig, sgn, n, stride, nd, md->m, md->dinv, pw, out);
}

/* Non-inline entry point for the residue kernel, so that the complex driver
 * (src/oz2_zsplit.c) can build its own per-modulus operand combinations
 * (Ar +/- j Ai, Ar + Ai) from the same two Horner runs. */
void oz2_residue_run(const uint16_t *dig, const uint8_t *sgn,
                     size_t n, size_t stride, unsigned nd,
                     const oz2_mod *md, const uint32_t *pw, int32_t *out)
{
    residue_run(dig, sgn, n, stride, nd, md, pw, out);
}

/* balanced base-128 split of a centered residue */
static inline void split2(int32_t r, int8_t *l0, int8_t *l1, int8_t *ls)
{
    int32_t q = (r >= 0) ? (r + OZ2_S2 / 2) / OZ2_S2 : -((-r + OZ2_S2 / 2) / OZ2_S2);
    int32_t r0 = r - q * OZ2_S2;
    *l0 = (int8_t)r0; *l1 = (int8_t)q; *ls = (int8_t)(r0 + q);
}

#if defined(__x86_64__)
/* 64 int32 residues -> one 64-byte AMX tile row, written with a
 * non-temporal store (each destination is exactly one cache line and the
 * data is not re-read until the GEMM, so read-for-ownership is pure waste). */
static inline __m512i oz2_pack64(const int8_t *p)
{
    return _mm512_loadu_si512((const void *)p);
}
static inline void oz2_stream64(void *dst, __m512i v)
{
    _mm512_stream_si512((__m512i *)dst, v);
}
static inline __m512i oz2_cvt64_i32_i8(const int32_t *p)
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

/* --------------------------------------------------------------- packing */
/* The modulus loop is the inner one: the base-2^16 digits of a row are read
 * once and turned into the residues of a whole block of moduli, which keeps
 * the O(L*N^2) conversion off the memory bus (the driver calls this with
 * blocks of OZ2_LBLK moduli at a time). */

void oz2_pack_residue_A_range(const oz2_digmat *D, size_t M, size_t K,
                              const oz2_ctx *ctx, int l0, int l1,
                              const uint32_t *pwtab, unsigned dofs,
                              unsigned ndc, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB = KP / 64;
    const unsigned nd = D->nd;

#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int8_t  *b0 = (int8_t *)oz2_alloc(KP + 64);
        int8_t  *b1 = (int8_t *)oz2_alloc(KP + 64);
        int8_t  *bs = (int8_t *)oz2_alloc(KP + 64);
        memset(b0, 0, KP + 64); memset(b1, 0, KP + 64); memset(bs, 0, KP + 64);

#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const uint16_t *dbase = D->dig + (size_t)i * nd * K;
            const uint8_t  *sbase = D->sgn + (size_t)i * K;
            const size_t mi = (size_t)i / 16, r = (size_t)i % 16;
            for (size_t k = K; k < KP; k++) rb[k] = 0;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                residue_run(dbase + (size_t)dofs * K, sbase, K, K, ndc, md,
                                            pwtab + (size_t)l * nd, rb);
                if (md->nlimb == 1) {
                    int8_t *dst = planes[md->plane];
                    for (size_t kb = 0; kb < KB; kb++)
                        oz2_stream64(dst + ((mi * KB + kb) * 16 + r) * 64,
                                     oz2_cvt64_i32_i8(rb + kb * 64));
                } else {
                    for (size_t k = 0; k < KP; k++) split2(rb[k], &b0[k], &b1[k], &bs[k]);
                    int8_t *d0 = planes[md->plane], *ds = planes[md->plane + 1],
                           *d1 = planes[md->plane + 2];
                    for (size_t kb = 0; kb < KB; kb++) {
                        size_t off = ((mi * KB + kb) * 16 + r) * 64;
                        oz2_stream64(d0 + off, oz2_pack64(b0 + kb * 64));
                        oz2_stream64(ds + off, oz2_pack64(bs + kb * 64));
                        oz2_stream64(d1 + off, oz2_pack64(b1 + kb * 64));
                    }
                }
            }
        }
        _mm_sfence();
        oz2_free(rb); oz2_free(b0); oz2_free(b1); oz2_free(bs);
    }
}

/* Interleave four k-rows of 16-byte groups into the AMX VNNI byte order:
 * out[jj*4 + kd] = r[kd][jj], for jj = 0..15.                              */
static inline void vnni_xpose_4x16(const int8_t *r0, const int8_t *r1,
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
    oz2_stream64(out, v);
}

void oz2_pack_residue_B_range(const oz2_digmat *D, size_t K, size_t N,
                              const oz2_ctx *ctx, int l0, int l1,
                              const uint32_t *pwtab, unsigned dofs,
                              unsigned ndc, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB = KP / 64, NP = OZ2_ALIGN(N, 32);
    const unsigned nd = D->nd;
    const size_t KG = (K + 3) / 4;

#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        const size_t ls = NP + 64;
        int8_t *lb = (int8_t *)oz2_alloc(3 * 4 * ls);
        memset(lb, 0, 3 * 4 * ls);

#pragma omp for schedule(static)
        for (long g = 0; g < (long)KG; g++) {
            const size_t k4 = (size_t)g * 4;
            const size_t kb = k4 / 64, kr = (k4 % 64) / 4;
            const size_t base = (kb * 16 + kr) * 64;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                const unsigned npl = (md->nlimb == 1) ? 1 : 3;
                for (size_t kd = 0; kd < 4; kd++) {
                    size_t k = k4 + kd;
                    if (k >= K) {
                        for (unsigned p = 0; p < npl; p++)
                            memset(lb + (p * 4 + kd) * ls, 0, NP);
                        continue;
                    }
                    residue_run(D->dig + k * nd * N + (size_t)dofs * N,
                                D->sgn + k * N, N, N, ndc, md,
                                pwtab + (size_t)l * nd, rb);
                    if (npl == 1) {
                        int8_t *o = lb + kd * ls;
                        for (size_t j = 0; j < N; j++) o[j] = (int8_t)rb[j];
                        memset(o + N, 0, NP - N);
                    } else {
                        int8_t *o0 = lb + (0 * 4 + kd) * ls;
                        int8_t *os = lb + (1 * 4 + kd) * ls;
                        int8_t *o1 = lb + (2 * 4 + kd) * ls;
                        for (size_t j = 0; j < N; j++) split2(rb[j], &o0[j], &o1[j], &os[j]);
                        memset(o0 + N, 0, NP - N); memset(os + N, 0, NP - N);
                        memset(o1 + N, 0, NP - N);
                    }
                }
                for (unsigned p = 0; p < npl; p++) {
                    const int8_t *r0 = lb + (p * 4 + 0) * ls, *r1 = lb + (p * 4 + 1) * ls;
                    const int8_t *r2 = lb + (p * 4 + 2) * ls, *r3 = lb + (p * 4 + 3) * ls;
                    int8_t *dst = planes[md->plane + p] + base;
                    for (size_t nj = 0; nj < NP / 16; nj++)
                        vnni_xpose_4x16(r0 + nj * 16, r1 + nj * 16,
                                        r2 + nj * 16, r3 + nj * 16, dst + nj * KB * 1024);
                }
            }
        }
        _mm_sfence();
        oz2_free(rb); oz2_free(lb);
    }
}

#elif defined(__aarch64__)
/* Arm i8mm (SMMLA) tile layout -- see oz2_i8mm.c:
 *   PA[((mi*KB8 + kb)*4 + r)*16 + p*8 + kk] = A[mi*8 + 2r+p][kb*8 + kk]
 *   PB[((nj*KB8 + kb)*4 + c)*16 + p*8 + kk] = B[kb*8 + kk][nj*8 + 2c+p]
 * A rows go in as contiguous 8-byte runs of k; B needs an 8x8 byte transpose
 * per (k-group, column-tile).                                              */

/* rb[0..8) int32 -> 8 int8 */
static inline void oz2_store8_i32_i8(int8_t *dst, const int32_t *src)
{
    int16x8_t w = vcombine_s16(vmovn_s32(vld1q_s32(src)),
                               vmovn_s32(vld1q_s32(src + 4)));
    vst1_s8(dst, vmovn_s16(w));
}

void oz2_pack_residue_A_range(const oz2_digmat *D, size_t M, size_t K,
                              const oz2_ctx *ctx, int l0, int l1,
                              const uint32_t *pwtab, unsigned dofs,
                              unsigned ndc, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB8 = KP / 8;
    const unsigned nd = D->nd;

#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(KP * sizeof(int32_t) + 256);
        int8_t  *b0 = (int8_t *)oz2_alloc(KP + 64);
        int8_t  *b1 = (int8_t *)oz2_alloc(KP + 64);
        int8_t  *bs = (int8_t *)oz2_alloc(KP + 64);
        memset(b0, 0, KP + 64); memset(b1, 0, KP + 64); memset(bs, 0, KP + 64);

#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const uint16_t *dbase = D->dig + (size_t)i * nd * K;
            const uint8_t  *sbase = D->sgn + (size_t)i * K;
            const size_t mi = (size_t)i / 8, r = ((size_t)i % 8) / 2, p = (size_t)i % 2;
            const size_t off0 = (mi * KB8 * 4 + r) * 16 + p * 8;
            for (size_t k = K; k < KP; k++) rb[k] = 0;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                residue_run(dbase + (size_t)dofs * K, sbase, K, K, ndc, md,
                                            pwtab + (size_t)l * nd, rb);
                if (md->nlimb == 1) {
                    int8_t *dst = planes[md->plane] + off0;
                    for (size_t kb = 0; kb < KB8; kb++)
                        oz2_store8_i32_i8(dst + kb * 64, rb + kb * 8);
                } else {
                    for (size_t k = 0; k < KP; k++) split2(rb[k], &b0[k], &b1[k], &bs[k]);
                    int8_t *d0 = planes[md->plane]     + off0,
                           *ds = planes[md->plane + 1] + off0,
                           *d1 = planes[md->plane + 2] + off0;
                    for (size_t kb = 0; kb < KB8; kb++) {
                        memcpy(d0 + kb * 64, b0 + kb * 8, 8);
                        memcpy(ds + kb * 64, bs + kb * 8, 8);
                        memcpy(d1 + kb * 64, b1 + kb * 8, 8);
                    }
                }
            }
        }
        oz2_free(rb); oz2_free(b0); oz2_free(b1); oz2_free(bs);
    }
}

/* 8 rows of 8 int8 (columns j0..j0+7 of the 8 k-rows) -> one 64-byte tile:
 * dst[c*16 + p*8 + kk] = r_kk[2c+p].  vtrn ladder = 8x8 byte transpose.    */
static inline void oz2_xpose8x8(const int8_t *r0, const int8_t *r1,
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

void oz2_pack_residue_B_range(const oz2_digmat *D, size_t K, size_t N,
                              const oz2_ctx *ctx, int l0, int l1,
                              const uint32_t *pwtab, unsigned dofs,
                              unsigned ndc, int8_t **planes)
{
    const size_t KP = OZ2_ALIGN(K, 64), KB8 = KP / 8, NP = OZ2_ALIGN(N, 32);
    const unsigned nd = D->nd;
    const size_t KG8 = (K + 7) / 8;

#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
        const size_t ls = NP + 64;
        int8_t *lb = (int8_t *)oz2_alloc(3 * 8 * ls);   /* 8 k-rows x 3 limb planes */
        memset(lb, 0, 3 * 8 * ls);

#pragma omp for schedule(static)
        for (long g = 0; g < (long)KG8; g++) {
            const size_t k8 = (size_t)g * 8, kb = (size_t)g;
            for (int l = l0; l < l1; l++) {
                const oz2_mod *md = &ctx->mod[l];
                const unsigned npl = (md->nlimb == 1) ? 1 : 3;
                for (size_t kk = 0; kk < 8; kk++) {
                    size_t k = k8 + kk;
                    if (k >= K) {
                        for (unsigned p = 0; p < npl; p++)
                            memset(lb + (p * 8 + kk) * ls, 0, NP);
                        continue;
                    }
                    residue_run(D->dig + k * nd * N + (size_t)dofs * N,
                                D->sgn + k * N, N, N, ndc, md,
                                pwtab + (size_t)l * nd, rb);
                    if (npl == 1) {
                        int8_t *o = lb + kk * ls;
                        for (size_t j = 0; j < N; j++) o[j] = (int8_t)rb[j];
                        memset(o + N, 0, NP - N);
                    } else {
                        int8_t *o0 = lb + (0 * 8 + kk) * ls;
                        int8_t *os = lb + (1 * 8 + kk) * ls;
                        int8_t *o1 = lb + (2 * 8 + kk) * ls;
                        for (size_t j = 0; j < N; j++) split2(rb[j], &o0[j], &o1[j], &os[j]);
                        memset(o0 + N, 0, NP - N); memset(os + N, 0, NP - N);
                        memset(o1 + N, 0, NP - N);
                    }
                }
                for (unsigned p = 0; p < npl; p++) {
                    const int8_t *r = lb + p * 8 * ls;
                    int8_t *dst = planes[md->plane + p];
                    for (size_t nj = 0; nj < NP / 8; nj++)
                        oz2_xpose8x8(r + 0 * ls + nj * 8, r + 1 * ls + nj * 8,
                                     r + 2 * ls + nj * 8, r + 3 * ls + nj * 8,
                                     r + 4 * ls + nj * 8, r + 5 * ls + nj * 8,
                                     r + 6 * ls + nj * 8, r + 7 * ls + nj * 8,
                                     dst + ((nj * KB8 + kb) * 4) * 16);
                }
            }
        }
        oz2_free(rb); oz2_free(lb);
    }
}
#endif  /* __aarch64__ */

/* ---------------------------------------------- binary64 backend residues */
/* Dense row-major double matrices for an ordinary DGEMM.  The centered
 * residues are small integers held exactly in binary64, so the product is an
 * exact integer as long as K*(m/2)^2 <= 2^53 (guaranteed by the modulus
 * bound sqrt(2^55/K) used when the context is built). */

/* ---- chunk (slice) variants ---------------------------------------------
 * The significand is stored as nd base-2^16 digits, so chunk `t` of width
 * wd digits is the contiguous digit range [t*wd, t*wd+wd).  Its residue is
 * the same Horner run restarted at that digit, i.e. the existing loop with
 * the digit pointer advanced and the digit count replaced by wd; the powers
 * table is reused unchanged because the chunk's positional weight 2^(w*t) is
 * applied later, when the digit groups are combined.  Digits past nd are
 * zero, so a partially filled last chunk needs no special case.            */
/* All nslice chunk residues of one modulus in a single pass.
 *
 * Calling the single-chunk form nslice times costs nslice OpenMP regions,
 * nslice scratch allocations and nslice sweeps of the row loop per modulus;
 * measured, that made the sliced conversion ~2x less efficient per digit
 * than the unsliced one and ate most of the saving.  Here the row loop is
 * traversed once and the chunk loop sits inside it, so the per-call cost is
 * paid once per modulus.  Digits past nd are absent, so a partially filled
 * top chunk is handled by clamping its digit count (and an entirely empty
 * chunk stores zeros).                                                     */
void oz2_residue_dense_A_slices(const oz2_digmat *D, size_t M, size_t K,
                                const oz2_mod *md, const uint32_t *pw,
                                int nslice, unsigned wd, double *out)
{
    const unsigned nd = D->nd;
#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(K * sizeof(int32_t) + 256);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const uint16_t *row = D->dig + (size_t)i * nd * K;
            const uint8_t  *sr  = D->sgn + (size_t)i * K;
            for (int t = 0; t < nslice; t++) {
                double  *o  = out + ((size_t)t * M + (size_t)i) * K;
                unsigned d0 = (unsigned)t * wd;
                unsigned ndc = (d0 >= nd) ? 0 : ((d0 + wd <= nd) ? wd : nd - d0);
                if (!ndc) { for (size_t k = 0; k < K; k++) o[k] = 0.0; continue; }
                residue_run(row + (size_t)d0 * K, sr, K, K, ndc, md, pw, rb);
                for (size_t k = 0; k < K; k++) o[k] = (double)rb[k];
            }
        }
        oz2_free(rb);
    }
}

void oz2_residue_dense_B_slices(const oz2_digmat *D, size_t K, size_t N,
                                const oz2_mod *md, const uint32_t *pw,
                                int nslice, unsigned wd, double *out)
{
    const unsigned nd = D->nd;
#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            const uint16_t *row = D->dig + (size_t)k * nd * N;
            const uint8_t  *sr  = D->sgn + (size_t)k * N;
            for (int t = 0; t < nslice; t++) {
                double  *o  = out + ((size_t)t * K + (size_t)k) * N;
                unsigned d0 = (unsigned)t * wd;
                unsigned ndc = (d0 >= nd) ? 0 : ((d0 + wd <= nd) ? wd : nd - d0);
                if (!ndc) { for (size_t j = 0; j < N; j++) o[j] = 0.0; continue; }
                residue_run(row + (size_t)d0 * N, sr, N, N, ndc, md, pw, rb);
                for (size_t j = 0; j < N; j++) o[j] = (double)rb[j];
            }
        }
        oz2_free(rb);
    }
}

void oz2_residue_dense_A(const oz2_digmat *D, size_t M, size_t K,
                         const oz2_mod *md, const uint32_t *pw, double *out)
{
    const unsigned nd = D->nd;
#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(K * sizeof(int32_t) + 256);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            residue_run(D->dig + (size_t)i * nd * K, D->sgn + (size_t)i * K,
                        K, K, nd, md, pw, rb);
            double *o = out + (size_t)i * K;
            for (size_t k = 0; k < K; k++) o[k] = (double)rb[k];
        }
        oz2_free(rb);
    }
}

void oz2_residue_dense_B(const oz2_digmat *D, size_t K, size_t N,
                         const oz2_mod *md, const uint32_t *pw, double *out)
{
    const unsigned nd = D->nd;
#pragma omp parallel
    {
        int32_t *rb = (int32_t *)oz2_alloc(N * sizeof(int32_t) + 256);
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            residue_run(D->dig + (size_t)k * nd * N, D->sgn + (size_t)k * N,
                        N, N, nd, md, pw, rb);
            double *o = out + (size_t)k * N;
            for (size_t j = 0; j < N; j++) o[j] = (double)rb[j];
        }
        oz2_free(rb);
    }
}

/* Whole-significand wrappers, so existing callers of the single-pass driver
 * are unchanged: the full digit range is just dofs = 0, ndc = nd.         */
void oz2_pack_residue_A(const oz2_digmat *D, size_t M, size_t K,
                        const oz2_ctx *ctx, int l0, int l1,
                        const uint32_t *pwtab, int8_t **planes)
{
    oz2_pack_residue_A_range(D, M, K, ctx, l0, l1, pwtab, 0, D->nd, planes);
}

void oz2_pack_residue_B(const oz2_digmat *D, size_t K, size_t N,
                        const oz2_ctx *ctx, int l0, int l1,
                        const uint32_t *pwtab, int8_t **planes)
{
    oz2_pack_residue_B_range(D, K, N, ctx, l0, l1, pwtab, 0, D->nd, planes);
}
