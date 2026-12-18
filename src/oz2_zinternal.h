/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
#ifndef OZ2_ZINTERNAL_H
#define OZ2_ZINTERNAL_H

#include "oz2_internal.h"
#include "oz2_complex.h"

/* ------------------------------------------------ modular scratch helpers */

/* an exact integer held in binary64 -> its residue in [0, m) */
static inline int64_t oz2_zmod_d(double c, int64_t m, double dinv)
{
    int64_t r = (int64_t)c - (int64_t)(c * dinv) * m;
    r += (r <  0) ? m : 0;
    r -= (r >= m) ? m : 0;
    r += (r <  0) ? m : 0;
    return r;
}

/* v = a*b mod m for 0 <= a,b < m, without an integer division.  The reduce
 * stage runs O(L*M*N) times per call -- at LU/Cholesky panel widths it is the
 * single largest term -- and a 64-bit `%' costs tens of cycles there, so the
 * quotient is taken from a double reciprocal and corrected.  The double
 * product is within one of the true quotient (a*b <= m^2 <= 2^55 and the
 * relative error of the multiply is 2^-53 on a value of at most m <= 2^27.5),
 * hence two conditional corrections each way suffice. */
static inline int64_t oz2_zmulmod(int64_t a, int64_t b, int64_t m, double dinv)
{
    int64_t v = a * b;
    int64_t r = v - (int64_t)((double)v * dinv) * m;
    r -= (r >= m) ? m : 0;
    r -= (r >= m) ? m : 0;
    r += (r <  0) ? m : 0;
    r += (r <  0) ? m : 0;
    return r;
}

/* magnitude limbs + sign + binary exponent -> one mpfr number.  Same as
 * oz2_store_mpfr() but taking an mpfr_ptr, so that it can write directly into
 * the real or imaginary slot of an mpc_t. */
static inline void oz2_zstore_mpfr(mpfr_ptr dst, mp_limb_t *xmag, mp_size_t np,
                                   int sg, mpfr_exp_t ex)
{
    mp_size_t n = np;
    while (n > 0 && xmag[n - 1] == 0) n--;
    if (n == 0) { mpfr_set_zero(dst, 1); return; }
    mpz_t z;
    mpz_roinit_n(z, xmag, sg < 0 ? -n : n);
    mpfr_set_z_2exp(dst, z, ex, MPFR_RNDN);
}

/* residues live AoSoA, OZ2_BS elements per block */
#define OZ2_ZRES_IDX(e, L, l) \
    ((((size_t)(e) / OZ2_BS) * (size_t)(L) + (size_t)(l)) * OZ2_BS + ((size_t)(e) % OZ2_BS))

/* base-2^16 powers of one modulus */
void oz2_zpow16_table(uint32_t m, unsigned nd, uint32_t *pw);

/* C(M,N) = A(M,K) B(K,N), row-blocked under our own OpenMP with a
 * single-threaded BLAS (see the comment in oz2_zgemm.c). */
void oz2_zdgemm(size_t M, size_t N, size_t K,
                const double *A, const double *B, double *C);

/* Lower triangle of C(n,n) = A(n,k) A(n,k)^T, same threading discipline.
 * Row-blocked so that each block is an ordinary rectangular DGEMM covering
 * exactly the part of the triangle it owns; the blocks are cut on a sqrt
 * profile so the O(i) per-row cost balances across threads. */
void oz2_zsyrk_lower(size_t n, size_t k, const double *A, double *C);

/* Blocked out-of-place transpose of an n x n binary64 matrix. */
void oz2_ztranspose(size_t n, const double *src, double *dst);

/* Cr and Ci share the exponent ea[i] + eb[j]: reconstruct both residue planes
 * and write them straight into the mpc_t output. */
void oz2_zcrt_shared(const oz2_ctx *c, size_t M, size_t N,
                     const uint32_t *resR, const uint32_t *resI,
                     const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                     unsigned t, mpc_t *C, size_t ldc);

/* mpc_t -> two shared-exponent significand matrices (real, imaginary). The
 * exponent array of both is the same, by construction. */
int oz2_zdigmat_A(oz2_digmat *Dr, oz2_digmat *Di, size_t M, size_t K,
                  const mpc_t *A, size_t lda, unsigned t, unsigned nd,
                  int shared);
int oz2_zdigmat_B(oz2_digmat *Dr, oz2_digmat *Di, size_t K, size_t N,
                  const mpc_t *B, size_t ldb, unsigned t, unsigned nd,
                  int shared);

/* Per-modulus dense binary64 operands. */
void oz2_zres_2m_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t M, size_t K, const oz2_mod *md, const uint32_t *pw,
                   uint32_t jr, double *outp, double *outm);
void oz2_zres_2m_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t K, size_t N, const oz2_mod *md, const uint32_t *pw,
                   uint32_t jr, double *outp, double *outm);
void oz2_zres_3m_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t M, size_t K, const oz2_mod *md, const uint32_t *pw,
                   double *out0, double *out1, double *outs);
void oz2_zres_3m_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t K, size_t N, const oz2_mod *md, const uint32_t *pw,
                   double *out0, double *out1, double *outs);

/* Complex operands straight into the INT8 tile layout (oz2_zpack.c).
 * Operand q, limb sub-plane s of modulus l goes to plane
 *   ctx->mod[l].plane + q * nsub + s,   nsub = (nlimb == 1) ? 1 : 3. */
/* `herk' = 1 suppresses the Karatsuba cross operand of a 3M modulus, which
 * the symmetry-aware HERK does not use. */
void oz2_zpack_residue_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t M, size_t K, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int herk, int8_t **planes);
void oz2_zpack_residue_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                         size_t K, size_t N, const oz2_ctx *ctx,
                         const oz2_zmod *zm, int l0, int l1,
                         const uint32_t *pwtab, int8_t **planes);

/* Steps 2-3 of the complex driver on an INT8 matrix engine (oz2_zi8.c). */
int oz2_zgemm_i8_run(oz2_zctx *zc, size_t M, size_t N, size_t K,
                     const oz2_digmat *DAr, const oz2_digmat *DAi,
                     const oz2_digmat *DBr, const oz2_digmat *DBi,
                     const uint32_t *pwtab, uint32_t *const res[4],
                     oz2_zprof *pr);

/* HERK on an INT8 matrix engine.  Only where an A-packed operand can be fed
 * to the kernel as its B argument (aarch64 i8mm); oz2_zherk_i8_supported()
 * reports that, and the driver falls back to DGEMM when it is 0. */
int oz2_zherk_i8_supported(void);
int oz2_zherk_i8_run(oz2_zctx *zc, size_t n, size_t k,
                     const oz2_digmat *DAr, const oz2_digmat *DAi,
                     const uint32_t *pwtab, uint32_t *resR, uint32_t *resI,
                     oz2_zprof *pr);

#endif /* OZ2_ZINTERNAL_H */
