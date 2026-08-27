/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_amx.c -- exact INT8 x INT8 -> INT32 GEMM on Intel AMX (TDPBSSD). */
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <asm/prctl.h>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2.h"
#include "oz2_internal.h"

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#define XFEATURE_XTILEDATA 18

typedef struct {
    uint8_t  palette;
    uint8_t  start_row;
    uint8_t  rsv0[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
} oz2_tilecfg;

int oz2_amx_enable(void)
{
    static int done = 0, rc = 0;
    if (!done) {
        rc = (int)syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
        done = 1;
    }
    return rc;
}

void oz2_amx_tileconfig(void)
{
    oz2_tilecfg cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.palette = 1;
    for (int i = 0; i < 8; i++) { cfg.rows[i] = 16; cfg.colsb[i] = 64; }
    _tile_loadconfig(&cfg);
}

size_t oz2_amx_packA_size(size_t M, size_t K)
{ return OZ2_ALIGN(M, 32) * OZ2_ALIGN(K, 64); }

size_t oz2_amx_packB_size(size_t K, size_t N)
{ return OZ2_ALIGN(K, 64) * OZ2_ALIGN(N, 32); }

/* ---------------------------------------------------------------------- */
/* Reference packers (used by the unit tests; the production path fuses    */
/* residue generation into these layouts, see oz2_split.c).                */

void oz2_amx_packA_ref(size_t M, size_t K, const int8_t *A, size_t lda, int8_t *P)
{
    size_t MP = OZ2_ALIGN(M, 32), KP = OZ2_ALIGN(K, 64), KB = KP / 64;
    memset(P, 0, MP * KP);
    for (size_t i = 0; i < M; i++) {
        size_t mi = i / 16, r = i % 16;
        for (size_t k = 0; k < K; k++)
            P[((mi * KB + k / 64) * 16 + r) * 64 + (k % 64)] = A[i * lda + k];
    }
}

void oz2_amx_packB_ref(size_t K, size_t N, const int8_t *B, size_t ldb, int8_t *P)
{
    size_t NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64), KB = KP / 64;
    memset(P, 0, KP * NP);
    for (size_t k = 0; k < K; k++) {
        size_t kb = k / 64, kr = (k % 64) / 4, kd = k % 4;
        for (size_t j = 0; j < N; j++) {
            size_t nj = j / 16, jj = j % 16;
            P[((nj * KB + kb) * 16 + kr) * 64 + jj * 4 + kd] = B[k * ldb + j];
        }
    }
}

/* ---------------------------------------------------------------------- */
/* Blocked micro-kernel: 2x2 accumulator tiles (32x32 int32 output block),
 * 2 A tiles and 2 B tiles -- the maximum the 8 AMX tile registers allow.
 *
 * Tile loads are only cheap when they hit L1/L2 (measured on this machine:
 * 5.7 ns/TMUL from L1, 7.5 ns from L2, 36-45 ns from L3/DRAM), so the loop
 * nest keeps one A block and one B block of the packed panels resident in L2
 * and shares the same B block across all threads.                          */

#ifndef OZ2_L2_BUDGET
#define OZ2_L2_BUDGET (1200u * 1024u)
#endif

/* Blocking parameters.  Tuned on Xeon Gold 6526Y (Emerald Rapids, 2 sockets):
 * KCB=64 k-tiles, MCB=8 row-tiles, NCB=32 col-tiles reaches ~27 TOPS with 32
 * threads at 4096^3.  Overridable through OZ2_KCB / OZ2_MCB / OZ2_NCB.      */
static void oz2_pick_blocks(size_t KB, size_t MT, int nt,
                            size_t *pKCB, size_t *pMCB, size_t *pNCB)
{
    size_t KCB = OZ2_MIN(KB, (size_t)64);
    size_t mt_per_thread = (MT + (size_t)nt - 1) / (size_t)nt;
    size_t MCB = (mt_per_thread + 1) & ~(size_t)1;
    if (MCB < 2) MCB = 2;
    if (MCB > 8) MCB = 8;
    size_t NCB = 32;

    { const char *e;
      if ((e = getenv("OZ2_KCB"))) KCB = (size_t)atoi(e);
      if ((e = getenv("OZ2_MCB"))) MCB = (size_t)atoi(e);
      if ((e = getenv("OZ2_NCB"))) NCB = (size_t)atoi(e);
      if (KCB > KB) KCB = KB;
      if (KCB < 1) KCB = 1; }
    *pKCB = KCB; *pMCB = MCB; *pNCB = NCB;
}

/* one (nc-block, m0-block) of the output, looping k-blocks inside */
static inline void oz2_gemm_block(size_t KB, size_t ldc,
                                  const int8_t *Apack, const int8_t *Bpack, int32_t *C,
                                  size_t nc, size_t nchi, size_t m0, size_t mhi,
                                  size_t KCB, int acc)
{
    const size_t ldcb = ldc * sizeof(int32_t);
    for (size_t k0 = 0; k0 < KB; k0 += KCB) {
        size_t khi = OZ2_MIN(k0 + KCB, KB);
        /* acc != 0 continues an existing C tile: the sliced driver sums the
         * (chunk_A, chunk_B) terms of one digit group in place.           */
        int first = (k0 == 0) && !acc;
        for (size_t n0 = nc; n0 < nchi; n0 += 2) {
            for (size_t mi = m0; mi < mhi; mi += 2) {
                const int8_t *ap0 = Apack + ((mi    ) * KB + k0) * 1024;
                const int8_t *ap1 = Apack + ((mi + 1) * KB + k0) * 1024;
                const int8_t *bp0 = Bpack + ((n0    ) * KB + k0) * 1024;
                const int8_t *bp1 = Bpack + ((n0 + 1) * KB + k0) * 1024;
                int32_t *c00 = C + (mi * 16) * ldc + n0 * 16;
                int32_t *c01 = c00 + 16;
                int32_t *c10 = c00 + 16 * ldc;
                int32_t *c11 = c10 + 16;

                if (first) {
                    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
                } else {
                    _tile_loadd(0, c00, ldcb); _tile_loadd(1, c01, ldcb);
                    _tile_loadd(2, c10, ldcb); _tile_loadd(3, c11, ldcb);
                }
                for (size_t kb = k0; kb < khi; kb++) {
                    _tile_loadd(4, ap0, 64); _tile_loadd(6, bp0, 64);
                    _tile_loadd(5, ap1, 64); _tile_loadd(7, bp1, 64);
                    _tile_dpbssd(0, 4, 6);
                    _tile_dpbssd(1, 4, 7);
                    _tile_dpbssd(2, 5, 6);
                    _tile_dpbssd(3, 5, 7);
                    ap0 += 1024; ap1 += 1024; bp0 += 1024; bp1 += 1024;
                }
                _tile_stored(0, c00, ldcb); _tile_stored(1, c01, ldcb);
                _tile_stored(2, c10, ldcb); _tile_stored(3, c11, ldcb);
            }
        }
    }
}

/* Single-threaded variant.  Used when the driver parallelises over the
 * modulus planes instead (small matrices with many moduli: there the
 * per-GEMM OpenMP region and its barriers cost far more than the GEMM). */
void oz2_amx_gemm_i8_serial_acc(size_t M, size_t N, size_t K,
                                const int8_t *Apack, const int8_t *Bpack,
                                int32_t *C, int acc)
{
    const size_t MP = OZ2_ALIGN(M, 32), NP = OZ2_ALIGN(N, 32), KP = OZ2_ALIGN(K, 64);
    const size_t KB = KP / 64, MT = MP / 16, NT = NP / 16;
    size_t KCB, MCB, NCB;
    oz2_pick_blocks(KB, MT, 1, &KCB, &MCB, &NCB);
    oz2_amx_tileconfig();
    for (size_t nc = 0; nc < NT; nc += NCB) {
        size_t nchi = OZ2_MIN(nc + NCB, NT);
        for (size_t m0 = 0; m0 < MT; m0 += MCB)
            oz2_gemm_block(KB, NP, Apack, Bpack, C, nc, nchi,
                           m0, OZ2_MIN(m0 + MCB, MT), KCB, acc);
    }
}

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
    const size_t KB = KP / 64, MT = MP / 16, NT = NP / 16;
    size_t KCB, MCB, NCB;
#ifdef _OPENMP
    oz2_pick_blocks(KB, MT, omp_get_max_threads(), &KCB, &MCB, &NCB);
#else
    oz2_pick_blocks(KB, MT, 1, &KCB, &MCB, &NCB);
#endif

#pragma omp parallel
    {
        oz2_amx_tileconfig();
        /* nc is outside the work-sharing loop so that every thread streams the
         * same B block at the same time and it stays hot in the shared L3.  */
        for (size_t nc = 0; nc < NT; nc += NCB) {
            size_t nchi = OZ2_MIN(nc + NCB, NT);
#pragma omp for schedule(static)
            for (long m0 = 0; m0 < (long)MT; m0 += (long)MCB)
                oz2_gemm_block(KB, NP, Apack, Bpack, C, nc, nchi,
                               (size_t)m0, OZ2_MIN((size_t)m0 + MCB, MT), KCB, acc);
        }
        _tile_release();
    }
}

void oz2_amx_gemm_i8(size_t M, size_t N, size_t K,
                     const int8_t *Apack, const int8_t *Bpack, int32_t *C)
{
    oz2_amx_gemm_i8_acc(M, N, K, Apack, Bpack, C, 0);
}
