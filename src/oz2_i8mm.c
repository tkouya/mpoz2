/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_i8mm.c -- exact INT8 x INT8 -> INT32 GEMM on Arm NEON/SVE2 i8mm (SMMLA).
 *
 * Drop-in replacement for the AMX kernel (oz2_amx.c) on aarch64: the public
 * names keep the historical oz2_amx_ prefix so that the driver, tests and
 * benchmarks compile unchanged.  Pack-buffer sizes are identical
 * (MP*KP / KP*NP bytes with MP,NP = align 32 and KP = align 64), only the
 * interior layout differs -- it is private to this file and oz2_split.c.
 *
 * SMMLA computes, per 128-bit vector,  C(2x2,int32) += A(2x8,int8) * B(2x8)^T,
 * so the natural tile is an 8-row / 8-column output block over k-groups of 8:
 *
 *   PA[((mi*KB8 + kb)*4 + r)*16 + p*8 + kk] = A[mi*8 + 2r+p][kb*8 + kk]
 *   PB[((nj*KB8 + kb)*4 + c)*16 + p*8 + kk] = B[kb*8 + kk][nj*8 + 2c+p]
 *
 * with KB8 = KP/8, r,c = row/column pair, p = element of the pair.  One
 * 8x8 block takes 16 accumulators + 4 A + 4 B vectors = 24 of the 32 NEON
 * registers, and 16 SMMLA per k-group (1024 int ops from 16 instructions).
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <arm_neon.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2.h"
#include "oz2_internal.h"

int oz2_amx_enable(void) { return 0; }        /* nothing to enable on Arm */
void oz2_amx_tileconfig(void) { }

size_t oz2_amx_packA_size(size_t M, size_t K)
{ return OZ2_ALIGN(M, 32) * OZ2_ALIGN(K, 64); }

size_t oz2_amx_packB_size(size_t K, size_t N)
{ return OZ2_ALIGN(K, 64) * OZ2_ALIGN(N, 32); }

/* ---------------------------------------------------------------------- */
/* Reference packers (unit tests; the production path in oz2_split.c fuses
 * residue generation into the same layout). */

void oz2_amx_packA_ref(size_t M, size_t K, const int8_t *A, size_t lda, int8_t *P)
{
    const size_t MP = OZ2_ALIGN(M, 32), KP = OZ2_ALIGN(K, 64), KB8 = KP / 8;
    memset(P, 0, MP * KP);
    for (size_t i = 0; i < M; i++) {
        size_t mi = i / 8, r = (i % 8) / 2, p = i % 2;
        for (size_t k = 0; k < K; k++)
            P[((mi * KB8 + k / 8) * 4 + r) * 16 + p * 8 + (k % 8)] = A[i * lda + k];
    }
}

void oz2_amx_packB_ref(size_t K, size_t N, const int8_t *B, size_t ldb, int8_t *P)
{
    const size_t NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64), KB8 = KP / 8;
    memset(P, 0, KP * NP);
    for (size_t k = 0; k < K; k++) {
        size_t kb = k / 8, kk = k % 8;
        for (size_t j = 0; j < N; j++) {
            size_t nj = j / 8, c = (j % 8) / 2, p = j % 2;
            P[((nj * KB8 + kb) * 4 + c) * 16 + p * 8 + kk] = B[k * ldb + j];
        }
    }
}

/* ---------------------------------------------------------------------- */
/* 8x8 micro-kernel: full-K register accumulation, C written exactly once. */

/* `acc` != 0 continues an existing C tile instead of starting from zero.
 * The sliced driver needs this: one digit group is a sum over several
 * (chunk_A, chunk_B) pairs, and accumulating in the registers keeps that
 * sum free, where a temporary plus a separate add would cost an extra
 * M*NP int32 read-modify-write per term.                                 */
static inline void oz2_mk8x8(const int8_t *ap, const int8_t *bp, size_t nkb,
                             int32_t *c, size_t ldc, int acc)
{
    int32x4_t c00, c01, c02, c03, c10, c11, c12, c13;
    int32x4_t c20, c21, c22, c23, c30, c31, c32, c33;
    if (acc) {
        /* undo the store lane layout below: rows 2r and 2r+1 hold the low
         * and high halves of the four accumulators of row pair r.        */
#define OZ2_LD_ROWPAIR(r, x0, x1, x2, x3)                                     \
        do {                                                                  \
            int32x4_t lo0 = vld1q_s32(c + (2*(r)    ) * ldc);                 \
            int32x4_t lo1 = vld1q_s32(c + (2*(r)    ) * ldc + 4);             \
            int32x4_t hi0 = vld1q_s32(c + (2*(r) + 1) * ldc);                 \
            int32x4_t hi1 = vld1q_s32(c + (2*(r) + 1) * ldc + 4);             \
            x0 = vcombine_s32(vget_low_s32(lo0), vget_low_s32(hi0));          \
            x1 = vcombine_s32(vget_high_s32(lo0), vget_high_s32(hi0));        \
            x2 = vcombine_s32(vget_low_s32(lo1), vget_low_s32(hi1));          \
            x3 = vcombine_s32(vget_high_s32(lo1), vget_high_s32(hi1));        \
        } while (0)
        OZ2_LD_ROWPAIR(0, c00, c01, c02, c03);
        OZ2_LD_ROWPAIR(1, c10, c11, c12, c13);
        OZ2_LD_ROWPAIR(2, c20, c21, c22, c23);
        OZ2_LD_ROWPAIR(3, c30, c31, c32, c33);
#undef OZ2_LD_ROWPAIR
    } else {
        c00 = vdupq_n_s32(0); c01 = c00; c02 = c00; c03 = c00;
        c10 = c00; c11 = c00; c12 = c00; c13 = c00;
        c20 = c00; c21 = c00; c22 = c00; c23 = c00;
        c30 = c00; c31 = c00; c32 = c00; c33 = c00;
    }

    for (size_t kb = 0; kb < nkb; kb++) {
        int8x16_t a0 = vld1q_s8(ap),      a1 = vld1q_s8(ap + 16);
        int8x16_t a2 = vld1q_s8(ap + 32), a3 = vld1q_s8(ap + 48);
        int8x16_t b0 = vld1q_s8(bp),      b1 = vld1q_s8(bp + 16);
        int8x16_t b2 = vld1q_s8(bp + 32), b3 = vld1q_s8(bp + 48);
        c00 = vmmlaq_s32(c00, a0, b0); c01 = vmmlaq_s32(c01, a0, b1);
        c02 = vmmlaq_s32(c02, a0, b2); c03 = vmmlaq_s32(c03, a0, b3);
        c10 = vmmlaq_s32(c10, a1, b0); c11 = vmmlaq_s32(c11, a1, b1);
        c12 = vmmlaq_s32(c12, a1, b2); c13 = vmmlaq_s32(c13, a1, b3);
        c20 = vmmlaq_s32(c20, a2, b0); c21 = vmmlaq_s32(c21, a2, b1);
        c22 = vmmlaq_s32(c22, a2, b2); c23 = vmmlaq_s32(c23, a2, b3);
        c30 = vmmlaq_s32(c30, a3, b0); c31 = vmmlaq_s32(c31, a3, b1);
        c32 = vmmlaq_s32(c32, a3, b2); c33 = vmmlaq_s32(c33, a3, b3);
        ap += 64; bp += 64;
    }

    /* accumulator lane layout: c_rc = { C[2r][2c], C[2r][2c+1],
     *                                   C[2r+1][2c], C[2r+1][2c+1] } */
#define OZ2_ST_ROWPAIR(r, x0, x1, x2, x3)                                     \
    do {                                                                      \
        vst1q_s32(c + (2*(r)    ) * ldc,     vcombine_s32(vget_low_s32(x0),   \
                                                          vget_low_s32(x1))); \
        vst1q_s32(c + (2*(r)    ) * ldc + 4, vcombine_s32(vget_low_s32(x2),   \
                                                          vget_low_s32(x3))); \
        vst1q_s32(c + (2*(r) + 1) * ldc,     vcombine_s32(vget_high_s32(x0),  \
                                                          vget_high_s32(x1)));\
        vst1q_s32(c + (2*(r) + 1) * ldc + 4, vcombine_s32(vget_high_s32(x2),  \
                                                          vget_high_s32(x3)));\
    } while (0)
    OZ2_ST_ROWPAIR(0, c00, c01, c02, c03);
    OZ2_ST_ROWPAIR(1, c10, c11, c12, c13);
    OZ2_ST_ROWPAIR(2, c20, c21, c22, c23);
    OZ2_ST_ROWPAIR(3, c30, c31, c32, c33);
#undef OZ2_ST_ROWPAIR
}

/* B is blocked in NCB column tiles (8 columns each) so that one B block
 * stays cache-resident while every row tile sweeps over it; the A row panel
 * (8*KP bytes) then stays in L1/L2 across the block.  Default 64 tiles
 * (512 columns), overridable through OZ2_NCB (in 8-column tiles). */
static size_t oz2_pick_ncb(void)
{
    size_t NCB = 64;
    const char *e = getenv("OZ2_NCB");
    if (e) { long v = atol(e); if (v >= 1) NCB = (size_t)v; }
    return NCB;
}

void oz2_amx_gemm_i8_serial_acc(size_t M, size_t N, size_t K,
                                const int8_t *Apack, const int8_t *Bpack,
                                int32_t *C, int acc)
{
    const size_t MP = OZ2_ALIGN(M, 32), NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64);
    const size_t KB8 = KP / 8, MT8 = MP / 8, NT8 = NP / 8;
    const size_t NCB = oz2_pick_ncb();
    for (size_t nc = 0; nc < NT8; nc += NCB) {
        size_t nchi = OZ2_MIN(nc + NCB, NT8);
        for (size_t mi = 0; mi < MT8; mi++)
            for (size_t nj = nc; nj < nchi; nj++)
                oz2_mk8x8(Apack + mi * KB8 * 64, Bpack + nj * KB8 * 64, KB8,
                          C + mi * 8 * NP + nj * 8, NP, acc);
    }
}

/* thin wrapper: the original non-accumulating serial entry point */
void oz2_amx_gemm_i8_serial(size_t M, size_t N, size_t K,
                            const int8_t *Apack, const int8_t *Bpack, int32_t *C)
{
    oz2_amx_gemm_i8_serial_acc(M, N, K, Apack, Bpack, C, 0);
}

void oz2_amx_gemm_i8_acc(size_t M, size_t N, size_t K,
                         const int8_t *Apack, const int8_t *Bpack,
                         int32_t *C, int acc)
{
    const size_t MP = OZ2_ALIGN(M, 32), NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64);
    const size_t KB8 = KP / 8, MT8 = MP / 8, NT8 = NP / 8;
    const size_t NCB = oz2_pick_ncb();

#pragma omp parallel
    {
        for (size_t nc = 0; nc < NT8; nc += NCB) {
            size_t nchi = OZ2_MIN(nc + NCB, NT8);
            /* dynamic: the Cortex-X925 and Cortex-A725 cores of this machine
             * differ ~1.7x in per-core throughput, static splits straggle */
#pragma omp for schedule(dynamic, 1)
            for (long mi = 0; mi < (long)MT8; mi++)
                for (size_t nj = nc; nj < nchi; nj++)
                    oz2_mk8x8(Apack + (size_t)mi * KB8 * 64, Bpack + nj * KB8 * 64,
                              KB8, C + (size_t)mi * 8 * NP + nj * 8, NP, acc);
        }
    }
}

void oz2_amx_gemm_i8(size_t M, size_t N, size_t K,
                     const int8_t *Apack, const int8_t *Bpack, int32_t *C)
{
    oz2_amx_gemm_i8_acc(M, N, K, Apack, Bpack, C, 0);
}
