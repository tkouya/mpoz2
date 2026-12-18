/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
#ifndef OZ2_INTERNAL_H
#define OZ2_INTERNAL_H

#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include "oz2.h"

#define OZ2_ALIGN(x, a)  ((((size_t)(x) + (a) - 1) / (a)) * (a))
#define OZ2_MIN(a, b)    ((a) < (b) ? (a) : (b))
#define OZ2_MAX(a, b)    ((a) > (b) ? (a) : (b))

/* base-128 balanced split constant for 2-limb moduli */
#define OZ2_S2 128

void  *oz2_alloc(size_t n);
void   oz2_free(void *p);
double oz2_wtime(void);

void oz2_amx_packA_ref(size_t M, size_t K, const int8_t *A, size_t lda, int8_t *P);
void oz2_amx_packB_ref(size_t K, size_t N, const int8_t *B, size_t ldb, int8_t *P);

/* ---- significand digits (base 2^16, unsigned magnitude + separate sign) ----
 * Adig layout: [i][d][k]  (nd*K uint16 per row i)
 * Bdig layout: [k][d][j]  (nd*N uint16 per row k)
 * sign arrays hold 0 for +/zero and 1 for negative.
 */
typedef struct {
    uint16_t *dig;   /* magnitude digits            */
    uint8_t  *sgn;   /* sign bits                   */
    size_t    rows, cols;
    unsigned  nd;
    mpfr_exp_t *e;   /* shared exponent per row (A) or per column (B) */
} oz2_digmat;

int  oz2_digmat_from_mpfr_A(oz2_digmat *D, size_t M, size_t K,
                            const mpfr_t *A, size_t lda, unsigned t, unsigned nd);
int  oz2_digmat_from_mpfr_B(oz2_digmat *D, size_t K, size_t N,
                            const mpfr_t *B, size_t ldb, unsigned t, unsigned nd);
/* direct DD/TD/QD expansion input (double[nc] per element), no MPFR round trip */
int  oz2_digmat_from_exp_A(oz2_digmat *D, size_t M, size_t K,
                           const double *A, size_t lda, int nc,
                           unsigned t, unsigned nd);
int  oz2_digmat_from_exp_B(oz2_digmat *D, size_t K, size_t N,
                           const double *B, size_t ldb, int nc,
                           unsigned t, unsigned nd);
void oz2_digmat_clear(oz2_digmat *D);

/* residue generation fused with AMX packing */
#define OZ2_LBLK 8       /* moduli handled per pass over the digit arrays */
void oz2_pack_residue_A(const oz2_digmat *D, size_t M, size_t K,
                        const oz2_ctx *ctx, int l0, int l1,
                        const uint32_t *pwtab, int8_t **planes);
void oz2_pack_residue_B(const oz2_digmat *D, size_t K, size_t N,
                        const oz2_ctx *ctx, int l0, int l1,
                        const uint32_t *pwtab, int8_t **planes);

void oz2_residue_dense_A(const oz2_digmat *D, size_t M, size_t K,
                         const oz2_mod *md, const uint32_t *pw, double *out);
void oz2_residue_dense_B(const oz2_digmat *D, size_t K, size_t N,
                         const oz2_mod *md, const uint32_t *pw, double *out);
void oz2_pack_residue_A_range(const oz2_digmat *D, size_t M, size_t K,
                              const oz2_ctx *ctx, int l0, int l1,
                              const uint32_t *pwtab, unsigned dofs,
                              unsigned ndc, int8_t **planes);
void oz2_pack_residue_B_range(const oz2_digmat *D, size_t K, size_t N,
                              const oz2_ctx *ctx, int l0, int l1,
                              const uint32_t *pwtab, unsigned dofs,
                              unsigned ndc, int8_t **planes);
void oz2_residue_dense_A_slices(const oz2_digmat *D, size_t M, size_t K,
                                const oz2_mod *md, const uint32_t *pw,
                                int nslice, unsigned wd, double *out);
void oz2_residue_dense_B_slices(const oz2_digmat *D, size_t K, size_t N,
                                const oz2_mod *md, const uint32_t *pw,
                                int nslice, unsigned wd, double *out);
uint32_t oz2_fp64_mmax(size_t K);

/* centered residues of one run of significands modulo md->m (see oz2_split.c) */
void oz2_residue_run(const uint16_t *dig, const uint8_t *sgn,
                     size_t n, size_t stride, unsigned nd,
                     const oz2_mod *md, const uint32_t *pw, int32_t *out);

/* per-thread working-set budget deciding the GEMM parallelisation; see the
 * measured table in oz2_gemm.c */
#ifndef OZ2_PLANEPAR_WS
#define OZ2_PLANEPAR_WS ((size_t)6 << 20)
#endif

/* residues are stored AoSoA, 32 elements per block */
#define OZ2_BS 32u

/* per-stage timings shared by the single-pass and sliced drivers */
typedef struct {
    double t_split, t_pack, t_gemm, t_red, t_crt, t_out, t_total;
    double gemm_ops;
} oz2_prof;

void oz2_reduce_rows(void *res, int res32, int L, int l, size_t i0, size_t i1,
                     size_t N, size_t NP, int ng, int32_t *const G[3],
                     const oz2_mod *md);

int oz2_gemm_slice_i8(const oz2_ctx *ctx, size_t M, size_t N, size_t K,
                      const oz2_digmat *DA, const oz2_digmat *DB,
                      const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                      void *C, size_t ldc, int nc, oz2_prof *pr);
int oz2_gemm_slice_f64(const oz2_ctx *ctx, size_t M, size_t N, size_t K,
                       const oz2_digmat *DA, const oz2_digmat *DB,
                       const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                       void *C, size_t ldc, int nc, oz2_prof *pr);

/* CRT */
void oz2_crt_setup(oz2_ctx *c);
/* `res` points at the residues of one output element (or of eight
 * consecutive ones for the batched form), `stride` apart; res32 selects
 * uint32_t storage (needed by the binary64 backend, whose moduli exceed
 * 16 bits) over the uint16_t storage used by the AMX backend. */
int  oz2_crt_one(const oz2_ctx *c, const void *res, size_t stride, int res32,
                 mp_limb_t *S, mp_limb_t *xmag);
size_t oz2_crt_batch8_work(const oz2_ctx *c);
void oz2_crt_batch8(const oz2_ctx *c, const void *res, size_t stride, int res32,
                    uint64_t *S, mp_limb_t *xmag, int *sgn);
void oz2_crt_batch(const oz2_ctx *c, size_t n, const uint16_t *res, size_t resstride,
                   mp_limb_t *xout, int *sgnout, mp_limb_t *work);

#endif
