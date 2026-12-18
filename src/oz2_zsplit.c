/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zsplit.c -- complex input conversion for the 2M / 3M drivers.
 *
 * Two jobs:
 *
 * 1. mpc_t -> a pair of shared-exponent integer significand matrices.  The
 *    real and imaginary parts of one row of A (one column of B) share a
 *    single exponent, because 2M and 3M both mix the parts before the product
 *    (Ar +/- j Ai and Ar + Ai) and a mixed operand only makes sense on a
 *    common scale.  This is what costs the imaginary part its relative
 *    accuracy when |Ai| << |Ar| -- see the header comment of oz2_complex.h.
 *
 * 2. Per modulus, turn those two significand matrices into the dense binary64
 *    operand matrices the real GEMM consumes.  Both parts go through the same
 *    Horner residue kernel as the real scheme (oz2_residue_run), and the
 *    method-specific combination is a handful of integer operations on top:
 *
 *      2M:  Ap = Ar + j Ai,  Am = Ar - j Ai   (mod m, centered)
 *      3M:  A0 = Ar, A1 = Ai, As = Ar + Ai    (mod m, centered)
 *
 *    so the expensive O(nd * M * K) digit sweep is paid exactly twice for
 *    both methods; the 2M saving is entirely in the O(M*N*K) GEMM.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_internal.h"
#include "oz2_zinternal.h"

/* ------------------------------------------------- shared-exponent digmats */

static void zdigits_from_mpz(const mpz_t z, unsigned nd, uint16_t *dst, size_t stride)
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

static int zdigmat_alloc(oz2_digmat *D, size_t rows, size_t cols,
                         size_t nexp, unsigned nd)
{
    memset(D, 0, sizeof *D);
    D->rows = rows; D->cols = cols; D->nd = nd;
    D->dig = (uint16_t *)oz2_alloc(rows * nd * cols * sizeof(uint16_t));
    D->sgn = (uint8_t  *)oz2_alloc(rows * cols);
    D->e   = (mpfr_exp_t *)oz2_alloc(nexp * sizeof(mpfr_exp_t));
    if (!D->dig || !D->sgn || !D->e) { oz2_digmat_clear(D); return -1; }
    return 0;
}

/* one element -> (sign, digits) at the given shift */
static inline void zput(const mpfr_t x, long shift, unsigned nd,
                        mpfr_t tmp, mpz_t z,
                        uint16_t *dbase, uint8_t *sbase, size_t stride)
{
    if (!mpfr_regular_p(x)) {
        *sbase = 0;
        for (unsigned d = 0; d < nd; d++) dbase[(size_t)d * stride] = 0;
        return;
    }
    mpfr_mul_2si(tmp, x, shift, MPFR_RNDN);     /* exact: a power of two */
    mpfr_get_z(z, tmp, MPFR_RNDN);
    *sbase = (uint8_t)(mpz_sgn(z) < 0);
    zdigits_from_mpz(z, nd, dbase, stride);
}

/* A: digits laid out [i][d][k], exponent per row i.
 *
 * `shared` = 1 (2M, 3M): one exponent per row covering both parts, because
 * the operands the GEMM sees are mixtures of them.
 * `shared` = 0 (4M): each part gets its own exponent, so a tiny imaginary
 * part keeps its full relative accuracy.  The four products are then
 * reconstructed separately and combined in MPFR by the driver. */
int oz2_zdigmat_A(oz2_digmat *Dr, oz2_digmat *Di, size_t M, size_t K,
                  const mpc_t *A, size_t lda, unsigned t, unsigned nd,
                  int shared)
{
    if (zdigmat_alloc(Dr, M, K, M, nd) < 0) return -1;
    if (zdigmat_alloc(Di, M, K, M, nd) < 0) { oz2_digmat_clear(Dr); return -1; }

#pragma omp parallel
    {
        mpfr_t tmp; mpz_t z;
        mpfr_init2(tmp, (mpfr_prec_t)(t + 64));
        mpz_init2(z, t + 64);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            const mpc_t *row = A + (size_t)i * lda;
            mpfr_exp_t er = 0, ei = 0; int ar = 0, ai = 0;
            for (size_t k = 0; k < K; k++) {
                if (mpfr_regular_p(mpc_realref(row[k]))) {
                    mpfr_exp_t e = mpfr_get_exp(mpc_realref(row[k]));
                    if (!ar || e > er) { er = e; ar = 1; }
                }
                if (mpfr_regular_p(mpc_imagref(row[k]))) {
                    mpfr_exp_t e = mpfr_get_exp(mpc_imagref(row[k]));
                    if (!ai || e > ei) { ei = e; ai = 1; }
                }
            }
            if (!ar) er = 0;
            if (!ai) ei = 0;
            if (shared) {
                mpfr_exp_t e = (!ar) ? ei : (!ai) ? er : (er > ei ? er : ei);
                er = ei = e;
            }
            Dr->e[i] = er; Di->e[i] = ei;
            long shr = (long)t - (long)er, shi = (long)t - (long)ei;
            uint16_t *dr = Dr->dig + (size_t)i * nd * K;
            uint16_t *di = Di->dig + (size_t)i * nd * K;
            uint8_t  *sr = Dr->sgn + (size_t)i * K;
            uint8_t  *si = Di->sgn + (size_t)i * K;
            for (size_t k = 0; k < K; k++) {
                zput(mpc_realref(row[k]), shr, nd, tmp, z, dr + k, sr + k, K);
                zput(mpc_imagref(row[k]), shi, nd, tmp, z, di + k, si + k, K);
            }
        }
        mpz_clear(z); mpfr_clear(tmp);
    }
    return 0;
}

/* B: digits laid out [k][d][j], exponent per column j. See oz2_zdigmat_A. */
int oz2_zdigmat_B(oz2_digmat *Dr, oz2_digmat *Di, size_t K, size_t N,
                  const mpc_t *B, size_t ldb, unsigned t, unsigned nd,
                  int shared)
{
    if (zdigmat_alloc(Dr, K, N, N, nd) < 0) return -1;
    if (zdigmat_alloc(Di, K, N, N, nd) < 0) { oz2_digmat_clear(Dr); return -1; }

#pragma omp parallel for schedule(static)
    for (long j = 0; j < (long)N; j++) {
        mpfr_exp_t er = 0, ei = 0; int ar = 0, ai = 0;
        for (size_t k = 0; k < K; k++) {
            const mpc_t *x = B + k * ldb + (size_t)j;
            if (mpfr_regular_p(mpc_realref(*x))) {
                mpfr_exp_t e = mpfr_get_exp(mpc_realref(*x));
                if (!ar || e > er) { er = e; ar = 1; }
            }
            if (mpfr_regular_p(mpc_imagref(*x))) {
                mpfr_exp_t e = mpfr_get_exp(mpc_imagref(*x));
                if (!ai || e > ei) { ei = e; ai = 1; }
            }
        }
        if (!ar) er = 0;
        if (!ai) ei = 0;
        if (shared) {
            mpfr_exp_t e = (!ar) ? ei : (!ai) ? er : (er > ei ? er : ei);
            er = ei = e;
        }
        Dr->e[j] = er; Di->e[j] = ei;
    }

#pragma omp parallel
    {
        mpfr_t tmp; mpz_t z;
        mpfr_init2(tmp, (mpfr_prec_t)(t + 64));
        mpz_init2(z, t + 64);
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            const mpc_t *row = B + (size_t)k * ldb;
            uint16_t *dr = Dr->dig + (size_t)k * nd * N;
            uint16_t *di = Di->dig + (size_t)k * nd * N;
            uint8_t  *sr = Dr->sgn + (size_t)k * N;
            uint8_t  *si = Di->sgn + (size_t)k * N;
            for (size_t j = 0; j < N; j++) {
                zput(mpc_realref(row[j]), (long)t - (long)Dr->e[j], nd, tmp, z,
                     dr + j, sr + j, N);
                zput(mpc_imagref(row[j]), (long)t - (long)Di->e[j], nd, tmp, z,
                     di + j, si + j, N);
            }
        }
        mpz_clear(z); mpfr_clear(tmp);
    }
    return 0;
}

/* ------------------------------------------------- per-modulus combination */

/* v -> its centered representative mod m.  |v| stays below m^2 <= 2^55 for
 * every modulus the binary64 back-end uses (K*m^2 <= 2^55 with K >= 1), so
 * the double-reciprocal quotient is within one of the true one and at most
 * two conditional corrections each way are needed. */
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

/* ar, ai already centered: |ar + ai| < 2m, one correction each way is enough */
static inline int32_t zadd_center(int32_t ar, int32_t ai, int32_t m)
{
    int32_t s = ar + ai;
    const int32_t half = m >> 1;
    s -= (s >  half) ? m : 0;
    s += (s < -half) ? m : 0;
    return s;
}

#define ZSCRATCH(n) ((int32_t *)oz2_alloc((size_t)(n) * sizeof(int32_t) + 256))

void oz2_zres_2m_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t M, size_t K, const oz2_mod *md, const uint32_t *pw,
                   uint32_t jr, double *outp, double *outm)
{
    const unsigned nd = Dr->nd;
    const int32_t m = (int32_t)md->m;
    const double dinv = md->dinv;
#pragma omp parallel
    {
        int32_t *rr = ZSCRATCH(K), *ri = ZSCRATCH(K);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            oz2_residue_run(Dr->dig + (size_t)i * nd * K, Dr->sgn + (size_t)i * K,
                            K, K, nd, md, pw, rr);
            oz2_residue_run(Di->dig + (size_t)i * nd * K, Di->sgn + (size_t)i * K,
                            K, K, nd, md, pw, ri);
            double *op = outp + (size_t)i * K, *om = outm + (size_t)i * K;
            for (size_t k = 0; k < K; k++) {
                int64_t ja = (int64_t)jr * (int64_t)ri[k];
                op[k] = (double)zred((int64_t)rr[k] + ja, m, dinv);
                om[k] = (double)zred((int64_t)rr[k] - ja, m, dinv);
            }
        }
        oz2_free(rr); oz2_free(ri);
    }
}

void oz2_zres_2m_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t K, size_t N, const oz2_mod *md, const uint32_t *pw,
                   uint32_t jr, double *outp, double *outm)
{
    const unsigned nd = Dr->nd;
    const int32_t m = (int32_t)md->m;
    const double dinv = md->dinv;
#pragma omp parallel
    {
        int32_t *rr = ZSCRATCH(N), *ri = ZSCRATCH(N);
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            oz2_residue_run(Dr->dig + (size_t)k * nd * N, Dr->sgn + (size_t)k * N,
                            N, N, nd, md, pw, rr);
            oz2_residue_run(Di->dig + (size_t)k * nd * N, Di->sgn + (size_t)k * N,
                            N, N, nd, md, pw, ri);
            double *op = outp + (size_t)k * N, *om = outm + (size_t)k * N;
            for (size_t j = 0; j < N; j++) {
                int64_t ja = (int64_t)jr * (int64_t)ri[j];
                op[j] = (double)zred((int64_t)rr[j] + ja, m, dinv);
                om[j] = (double)zred((int64_t)rr[j] - ja, m, dinv);
            }
        }
        oz2_free(rr); oz2_free(ri);
    }
}

void oz2_zres_3m_A(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t M, size_t K, const oz2_mod *md, const uint32_t *pw,
                   double *out0, double *out1, double *outs)
{
    const unsigned nd = Dr->nd;
    const int32_t m = (int32_t)md->m;
#pragma omp parallel
    {
        int32_t *rr = ZSCRATCH(K), *ri = ZSCRATCH(K);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            oz2_residue_run(Dr->dig + (size_t)i * nd * K, Dr->sgn + (size_t)i * K,
                            K, K, nd, md, pw, rr);
            oz2_residue_run(Di->dig + (size_t)i * nd * K, Di->sgn + (size_t)i * K,
                            K, K, nd, md, pw, ri);
            double *o0 = out0 + (size_t)i * K, *o1 = out1 + (size_t)i * K,
                   *os = outs + (size_t)i * K;
            for (size_t k = 0; k < K; k++) {
                o0[k] = (double)rr[k];
                o1[k] = (double)ri[k];
                os[k] = (double)zadd_center(rr[k], ri[k], m);
            }
        }
        oz2_free(rr); oz2_free(ri);
    }
}

void oz2_zres_3m_B(const oz2_digmat *Dr, const oz2_digmat *Di,
                   size_t K, size_t N, const oz2_mod *md, const uint32_t *pw,
                   double *out0, double *out1, double *outs)
{
    const unsigned nd = Dr->nd;
    const int32_t m = (int32_t)md->m;
#pragma omp parallel
    {
        int32_t *rr = ZSCRATCH(N), *ri = ZSCRATCH(N);
#pragma omp for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            oz2_residue_run(Dr->dig + (size_t)k * nd * N, Dr->sgn + (size_t)k * N,
                            N, N, nd, md, pw, rr);
            oz2_residue_run(Di->dig + (size_t)k * nd * N, Di->sgn + (size_t)k * N,
                            N, N, nd, md, pw, ri);
            double *o0 = out0 + (size_t)k * N, *o1 = out1 + (size_t)k * N,
                   *os = outs + (size_t)k * N;
            for (size_t j = 0; j < N; j++) {
                o0[j] = (double)rr[j];
                o1[j] = (double)ri[j];
                os[j] = (double)zadd_center(rr[j], ri[j], m);
            }
        }
        oz2_free(rr); oz2_free(ri);
    }
}
