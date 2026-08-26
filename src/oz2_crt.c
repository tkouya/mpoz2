/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_crt.c -- direct CRT reconstruction (O(L) per output element).
 *
 *   v_l = u_l * (M_l^{-1} mod m_l)  mod m_l,     M_l = P/m_l
 *   S   = sum_l v_l M_l  =  x0 + alpha * P,      alpha = floor(sum_l v_l/m_l)
 *
 * alpha is an exact small integer (alpha < L) and is obtained from a double
 * precision evaluation of sum_l v_l/m_l, so no multiple-precision division is
 * needed.  A conservative alpha-1 is used and the remainder is brought into
 * [0,P) by at most two subtractions, which keeps the result exact.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "oz2_internal.h"

/* Reconstruct one output element.
 *   res : pointer to the L residues of this element, stride `stride`
 *   S   : scratch of np+1 limbs
 *   xmag: output magnitude, np limbs
 * returns +1 or -1 (sign of the reconstructed integer).                    */
int oz2_crt_one(const oz2_ctx *c, const void *res, size_t stride, int res32,
                mp_limb_t *S, mp_limb_t *xmag)
{
    const mp_size_t np = c->np;
    const int L = c->L;
    double frac = 0.0;

    memset(S, 0, (size_t)(np + 1) * sizeof(mp_limb_t));

    for (int l = 0; l < L; l++) {
        uint32_t m = c->mod[l].m;
        uint32_t u = res32 ? ((const uint32_t *)res)[(size_t)l * stride]
                           : ((const uint16_t *)res)[(size_t)l * stride];
        uint32_t v = (uint32_t)(((uint64_t)u * c->mod[l].uinv) % m);
        if (v) {
            mp_limb_t carry = mpn_addmul_1(S, c->Mi + (size_t)l * (size_t)np,
                                           np, (mp_limb_t)v);
            S[np] += carry;
            frac += (double)v * c->mod[l].dinv;
        }
    }

    /* conservative quotient: alpha_safe <= floor(S/P) */
    double a = floor(frac);
    mp_limb_t alpha = (a >= 1.0) ? (mp_limb_t)(a - 1.0) : 0;
    if (alpha) {
        mp_limb_t bw = mpn_submul_1(S, c->P, np, alpha);
        S[np] -= bw;                     /* stays non-negative by construction */
    }
    /* now 0 <= S < 3P : bring into [0,P) */
    for (int it = 0; it < 4; it++) {
        int ge = (S[np] != 0) || (mpn_cmp(S, c->P, np) >= 0);
        if (!ge) break;
        mp_limb_t bw = mpn_sub_n(S, S, c->P, np);
        S[np] -= bw;
    }

    /* signed (balanced) representative */
    if (mpn_cmp(S, c->Phalf, np) > 0) {
        mpn_sub_n(xmag, c->P, S, np);
        return -1;
    }
    mpn_copyi(xmag, S, np);
    return 1;
}

#if !defined(__x86_64__)
/* ======================================================================== */
/* Portable batched CRT: the scalar mpn reconstruction, one lane at a time.
 * (The AVX-512 SoA construction below is x86-only; on aarch64 128-bit
 * vectors give only two 64-bit lanes, which does not pay for the extra
 * carry handling -- GMP's mpn_addmul_1 is already well tuned there.)      */

size_t oz2_crt_batch8_work(const oz2_ctx *c)
{ return (size_t)(c->np + 2); }

void oz2_crt_batch8(const oz2_ctx *c, const void *res, size_t stride, int res32,
                    uint64_t *S, mp_limb_t *xmag, int *sgn)
{
    const size_t ressz = res32 ? sizeof(uint32_t) : sizeof(uint16_t);
    for (int v = 0; v < 8; v++)
        sgn[v] = oz2_crt_one(c, (const char *)res + (size_t)v * ressz, stride,
                             res32, (mp_limb_t *)S, xmag + (size_t)v * c->np);
}

#else
/* ======================================================================== */
/* AVX-512 batched CRT: eight output elements per vector, 32-bit digits in
 * SoA order (this is the "32-bit digit SoA + 8 outputs + AVX-512" layout of
 * the note: multiple-precision carries cannot be vectorised along the limb
 * axis, but distinct output elements are completely independent).          */

#include <immintrin.h>

#define OZ2_V 8   /* elements per vector */

/* work: (2*n32+2) * 8 uint64 lanes */
size_t oz2_crt_batch8_work(const oz2_ctx *c)
{ return (size_t)(2 * c->n32 + 2) * OZ2_V; }

void oz2_crt_batch8(const oz2_ctx *c, const void *res, size_t stride, int res32,
                    uint64_t *S, mp_limb_t *xmag, int *sgn)
{
    const int n32 = c->n32, L = c->L;
    const __m512i M32 = _mm512_set1_epi64(0xffffffffULL);
    const __m512i B32 = _mm512_set1_epi64(0x100000000ULL);
    const __m512i ONE = _mm512_set1_epi64(1);
    const __m512i ZER = _mm512_setzero_si512();

    for (int k = 0; k < n32; k++) _mm512_storeu_si512(S + (size_t)k * OZ2_V, ZER);
    __m512d frac = _mm512_setzero_pd();

    /* ---- S = sum_l v_l * M_l ------------------------------------------ */
    for (int l = 0; l < L; l++) {
        const uint32_t m = c->mod[l].m;
        __m512i vm    = _mm512_set1_epi64(m);
        __m512d vdinv = _mm512_set1_pd(c->mod[l].dinv);

        __m512i u = res32
            ? _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                  (const __m256i *)((const uint32_t *)res + (size_t)l * stride)))
            : _mm512_cvtepu16_epi64(_mm_loadu_si128(
                  (const __m128i *)((const uint16_t *)res + (size_t)l * stride)));
        __m512i pr = _mm512_mul_epu32(u, _mm512_set1_epi64(c->mod[l].uinv));
        /* v = pr mod m  (pr < 2^28, exact in double) */
        __m512d pd = _mm512_cvtepu64_pd(pr);
        __m512i q  = _mm512_cvttpd_epu64(_mm512_mul_pd(pd, vdinv));
        __m512i v  = _mm512_sub_epi64(pr, _mm512_mullo_epi64(q, vm));
        v = _mm512_mask_sub_epi64(v, _mm512_cmpge_epu64_mask(v, vm), v, vm);
        v = _mm512_mask_add_epi64(v, _mm512_cmpgt_epi64_mask(ZER, v), v, vm);

        frac = _mm512_fmadd_pd(_mm512_cvtepu64_pd(v), vdinv, frac);

        const uint32_t *Mi = c->Mi32 + (size_t)l * n32;
        __m512i carry = ZER;
        for (int k = 0; k < n32; k++) {
            __m512i sk = _mm512_loadu_si512(S + (size_t)k * OZ2_V);
            __m512i t  = _mm512_add_epi64(
                             _mm512_add_epi64(sk, carry),
                             _mm512_mul_epu32(v, _mm512_set1_epi64(Mi[k])));
            _mm512_storeu_si512(S + (size_t)k * OZ2_V, _mm512_and_si512(t, M32));
            carry = _mm512_srli_epi64(t, 32);
        }
    }

    /* ---- alpha = floor(sum v_l/m_l) - 1  (conservative, >= 0) ---------- */
    __m512d af = _mm512_floor_pd(frac);
    af = _mm512_max_pd(_mm512_sub_pd(af, _mm512_set1_pd(1.0)), _mm512_setzero_pd());
    __m512i alpha = _mm512_cvttpd_epu64(af);

    /* ---- S -= alpha * P ------------------------------------------------ */
    {
        __m512i mcar = ZER, borrow = ZER;
        for (int k = 0; k < n32; k++) {
            __m512i prod = _mm512_add_epi64(_mm512_mul_epu32(alpha,
                               _mm512_set1_epi64(c->P32[k])), mcar);
            __m512i low  = _mm512_and_si512(prod, M32);
            mcar = _mm512_srli_epi64(prod, 32);
            __m512i sk = _mm512_loadu_si512(S + (size_t)k * OZ2_V);
            __m512i d  = _mm512_sub_epi64(_mm512_add_epi64(sk, B32),
                                          _mm512_add_epi64(low, borrow));
            borrow = _mm512_mask_mov_epi64(ZER, _mm512_cmplt_epu64_mask(d, B32), ONE);
            _mm512_storeu_si512(S + (size_t)k * OZ2_V, _mm512_and_si512(d, M32));
        }
    }

    /* ---- bring into [0,P): at most two conditional subtractions -------- */
    {
        uint64_t *T = S + (size_t)n32 * OZ2_V;
        for (int it = 0; it < 3; it++) {
            __m512i borrow = ZER;
            for (int k = 0; k < n32; k++) {
                __m512i sk = _mm512_loadu_si512(S + (size_t)k * OZ2_V);
                __m512i d  = _mm512_sub_epi64(_mm512_add_epi64(sk, B32),
                                 _mm512_add_epi64(_mm512_set1_epi64(c->P32[k]), borrow));
                borrow = _mm512_mask_mov_epi64(ZER, _mm512_cmplt_epu64_mask(d, B32), ONE);
                _mm512_storeu_si512(T + (size_t)k * OZ2_V, _mm512_and_si512(d, M32));
            }
            __mmask8 ge = _mm512_cmpeq_epi64_mask(borrow, ZER);   /* S >= P here */
            if (ge == 0) break;
            for (int k = 0; k < n32; k++)
                _mm512_storeu_si512(S + (size_t)k * OZ2_V,
                    _mm512_mask_mov_epi64(_mm512_loadu_si512(S + (size_t)k * OZ2_V), ge,
                                          _mm512_loadu_si512(T + (size_t)k * OZ2_V)));
        }
    }

    /* ---- balanced representative and export ---------------------------- */
    {
        __m512i borrow = ZER;
        for (int k = 0; k < n32; k++) {
            __m512i sk = _mm512_loadu_si512(S + (size_t)k * OZ2_V);
            __m512i d  = _mm512_sub_epi64(_mm512_add_epi64(sk, B32),
                             _mm512_add_epi64(_mm512_set1_epi64(c->Ph32[k]), borrow));
            borrow = _mm512_mask_mov_epi64(ZER, _mm512_cmplt_epu64_mask(d, B32), ONE);
        }
        __mmask8 neg = _mm512_cmpeq_epi64_mask(borrow, ZER);   /* S > floor(P/2) */

        __m512i bw = ZER;
        for (int k = 0; k < n32; k++) {
            __m512i sk = _mm512_loadu_si512(S + (size_t)k * OZ2_V);
            __m512i d  = _mm512_sub_epi64(_mm512_add_epi64(_mm512_set1_epi64(c->P32[k]), B32),
                                          _mm512_add_epi64(sk, bw));
            bw = _mm512_mask_mov_epi64(ZER, _mm512_cmplt_epu64_mask(d, B32), ONE);
            _mm512_storeu_si512(S + (size_t)k * OZ2_V,
                                _mm512_mask_mov_epi64(sk, neg, _mm512_and_si512(d, M32)));
        }
        for (int v = 0; v < OZ2_V; v++) sgn[v] = (neg >> v) & 1 ? -1 : 1;
    }

    for (int v = 0; v < OZ2_V; v++) {
        mp_limb_t *dst = xmag + (size_t)v * c->np;
        for (mp_size_t i = 0; i < c->np; i++)
            dst[i] = (mp_limb_t)S[(size_t)(2 * i) * OZ2_V + v]
                   | ((mp_limb_t)S[(size_t)(2 * i + 1) * OZ2_V + v] << 32);
    }
}
#endif  /* __x86_64__ */
