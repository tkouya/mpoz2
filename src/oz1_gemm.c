/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz1_gemm.c -- Ozaki scheme I on binary64 DGEMM, real and complex (3M).
 * See include/oz1.h for the method. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <cblas.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_internal.h"
#include "oz2_zinternal.h"
#include "oz1.h"
#include "oz2_gpu.h"

oz1_prof oz1_prof_total;

extern void openblas_set_num_threads(int);
extern int  openblas_get_num_threads(void);

/* 2-D thread grid over an mb x N output block: pr x pc tiles */
static void tile_of(int id, int nt, size_t mb, size_t N, size_t *i0, size_t *i1, size_t *j0, size_t *j1)
{
    int pr = nt;
    while (pr > 1 && mb / (size_t)pr < 16) pr--;
    while (nt % pr) pr--;
    int pc = nt / pr;
    int r = id / pc, c = id % pc;
    *i0 = mb * (size_t)r / (size_t)pr; *i1 = mb * (size_t)(r + 1) / (size_t)pr;
    *j0 = N * (size_t)c / (size_t)pc;  *j1 = N * (size_t)(c + 1) / (size_t)pc;
}

typedef __int128 i128;

/* ------------------------------------------------------------ parameters */
/* widest w with K 2^(2w-2+cplx2) <= 2^53, cplx2 = 2 for the 3M sums */
static int pick_w(size_t K, int cplx)
{
    int w = 1;
    while (ldexp((double)K, 2 * (w + 1) - 2 + (cplx ? 2 : 0)) <= 0x1p53) w++;
    const char *e = getenv("OZ1_WDROP");
    if (e) w -= atoi(e);
    if (w < 2) w = 2;
    return w;
}

static int pick_g(size_t K, int w, int cplx, int s)
{
    double one = ldexp((double)K, 2 * w - 2 + (cplx ? 2 : 0));
    long g = (long)floor(0x1p53 / one);
    if (g < 1) g = 1;
    const char *e = getenv("OZ1_G");
    if (e && atol(e) > 0 && atol(e) < g) g = atol(e);
    if (g > s) g = s;
    return (int)g;
}

/* ------------------------------------------------------------- slicing */
/* Balanced w-bit slices of the integer whose base-2^16 digits are
 * dig[d*dstride] (d = 0 least significant), W = s w >= t + 1 bits:
 * X = sum_i c_i 2^(W-(i+1)w), |c_i| <= 2^(w-1).  out[i] for i = 0..s-1. */
static inline void slice_one(const uint16_t *dig, size_t dstride, unsigned nd,
                             int neg, int s, int w, uint64_t *lb, double *out)
{
    unsigned nl = (unsigned)((s * w + 63) / 64) + 1;
    memset(lb, 0, nl * sizeof(uint64_t));
    for (unsigned d = 0; d < nd; d++) {
        uint64_t v = dig[(size_t)d * dstride];
        lb[d >> 2] |= v << (16 * (d & 3));
    }
    const uint64_t mask = (w >= 64) ? ~0ULL : ((1ULL << w) - 1);
    const int64_t half = (int64_t)1 << (w - 1);
    int64_t carry = 0;
    for (int i = s - 1; i >= 0; i--) {
        unsigned pos = (unsigned)((s - 1 - i) * w);
        unsigned li = pos >> 6, off = pos & 63;
        uint64_t v = lb[li] >> off;
        if (off + (unsigned)w > 64) v |= lb[li + 1] << (64 - off);
        int64_t c = (int64_t)(v & mask) + carry;
        carry = 0;
        if (i > 0 && c >= half) { c -= (int64_t)1 << w; carry = 1; }
        out[i] = (double)(neg ? -c : c);
    }
}

/* digit matrix (rows x cols, layout [r][d][c]) -> s slices written to
 * dst[off(i) + r*rs + c], off(i) = i*o_mul + o_add (reversed for B). */
static void slice_mat(const oz2_digmat *D, size_t rows, size_t cols, int s, int w,
                      double *dst, long o_mul, long o_add, size_t rs)
{
    unsigned nd = D->nd;
#pragma omp parallel
    {
        uint64_t *lb = (uint64_t *)malloc(((size_t)(s * w + 63) / 64 + 2 + nd / 4 + 1) * sizeof(uint64_t));
        double *sl = (double *)malloc((size_t)s * sizeof(double));
#pragma omp for schedule(static)
        for (long r = 0; r < (long)rows; r++)
            for (size_t c = 0; c < cols; c++) {
                const uint16_t *dg = D->dig + (size_t)r * nd * cols + c;
                slice_one(dg, cols, nd, D->sgn[(size_t)r * cols + c], s, w, lb, sl);
                for (int i = 0; i < s; i++)
                    dst[(long)i * o_mul + o_add + (long)((size_t)r * rs + c)] = sl[i];
            }
        free(lb); free(sl);
    }
}

/* the same into binary32 (|slice| <= 2^(w-1), w <= 24: exact) */
static void slice_matf(const oz2_digmat *D, size_t rows, size_t cols, int s, int w,
                       float *dst, long o_mul, long o_add, size_t rs)
{
    unsigned nd = D->nd;
#pragma omp parallel
    {
        uint64_t *lb = (uint64_t *)malloc(((size_t)(s * w + 63) / 64 + 2 + nd / 4 + 1) * sizeof(uint64_t));
        double *sl = (double *)malloc((size_t)s * sizeof(double));
#pragma omp for schedule(static)
        for (long r = 0; r < (long)rows; r++)
            for (size_t c = 0; c < cols; c++) {
                const uint16_t *dg = D->dig + (size_t)r * nd * cols + c;
                slice_one(dg, cols, nd, D->sgn[(size_t)r * cols + c], s, w, lb, sl);
                for (int i = 0; i < s; i++)
                    dst[(long)i * o_mul + o_add + (long)((size_t)r * rs + c)] = (float)sl[i];
            }
        free(lb); free(sl);
    }
}

/* ------------------------------------------------------- output combine */
/* V = sum_d S_d 2^((D-1-d) w), returned as an mpz in z */
static inline void combine(const int64_t *S, size_t sstride, int D, int w,
                           uint64_t *lb, unsigned nl, mpz_t z, mpz_t tmp)
{
    memset(lb, 0, nl * sizeof(uint64_t));
    const uint64_t mask = (1ULL << w) - 1;
    i128 acc = 0;
    for (int d = D - 1; d >= 0; d--) {
        acc += (i128)S[(size_t)d * sstride];
        uint64_t dig = (uint64_t)acc & mask;
        acc >>= w;
        unsigned pos = (unsigned)((D - 1 - d) * w);
        unsigned li = pos >> 6, off = pos & 63;
        lb[li] |= dig << off;
        if (off + (unsigned)w > 64) lb[li + 1] |= dig >> (64 - off);
    }
    mp_limb_t *zl = mpz_limbs_write(z, (mp_size_t)nl);
    for (unsigned i = 0; i < nl; i++) zl[i] = (mp_limb_t)lb[i];
    mpz_limbs_finish(z, (mp_size_t)nl);
    if (acc != 0) {
        mpz_set_si(tmp, (long)acc);
        mpz_mul_2exp(tmp, tmp, (mp_bitcnt_t)D * (mp_bitcnt_t)w);
        mpz_add(z, z, tmp);
    }
}

static double wt(void) { return oz2_wtime(); }

static int plan_pick_fwd(size_t K, unsigned t, int exact, int cplx, int w0, int ndiag,
                         void **best, int *bw, int *bs, int *bD);
static int plan_run_fwd(int cplx, void *P, int s, int w, int D, unsigned t,
                        size_t M, size_t N, size_t K,
                        const double *Ar, const double *Ai, const double *Br, const double *Bi,
                        const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                        mpfr_t *C, mpc_t *Z, size_t ldc, oz1_prof *pf);
static void plan_free_fwd(void *P);
static int ndiag_count(int s, int D)
{
    int c = 0;
    for (int d = 0; d < D; d++) {
        int ilo = d - (s - 1) > 0 ? d - (s - 1) : 0, ihi = d < s - 1 ? d : s - 1;
        if (ihi >= ilo) c += ihi - ilo + 1;
    }
    return c;
}

static void prof_add(oz1_prof *pf, const oz1_prof *p)
{
    pf->t_split += p->t_split; pf->t_gemm += p->t_gemm; pf->t_acc += p->t_acc;
    pf->t_out += p->t_out; pf->ngemm += p->ngemm; pf->flops += p->flops;
    pf->s = p->s; pf->w = p->w; pf->g = p->g; pf->D = p->D;
}

/* ------------------------------------------------------------------- GPU */
/* Ozaki I with every DGEMM, the int64 accumulation and the carry chain on
 * the GPU (src/oz2_gpu.cu).  Only the slices go up and nl+1 words per output
 * element come back.  Karatsuba/Toom plans are not used here: on the device
 * the diagonal products are cheap and the plans only shrink w.            */
/* Ozaki I on binary32 GEMMs (OZ2_GPU=1 OZ1_GPU_F32=mode, see oz2_gpu.cu).
 * w: OZ1_F32_W (default 9 real, 8 complex); inner chunk Kc = the largest
 * with Kc 2^(2w-2+c2) <= 2^24 (OZ1_F32_KC may lower it).                  */
static int oz1_gpu_run32(int cplx, int mode, size_t M, size_t N, size_t K,
                         const void *A, size_t lda, const void *B, size_t ldb,
                         void *Cv, size_t ldc, unsigned t, int exact, oz1_prof *pfo)
{
    oz1_prof pf; memset(&pf, 0, sizeof pf);
    double t0 = wt();
    const int c2 = cplx ? 2 : 0;
    int w = getenv("OZ1_F32_W") ? atoi(getenv("OZ1_F32_W")) : (cplx ? 8 : 9);
    /* input significand: FP32 24, TF32/FP16 11, BF16 8 bits; need w-1 (real), w (3M sums) */
    int sig = mode == 1 ? 24 : (mode == 4 ? 8 : 11);
    if (w > sig + 1 - (cplx ? 1 : 0)) w = sig + 1 - (cplx ? 1 : 0);
    if (2 * w - 2 + c2 > 24) w = (24 - c2 + 2) / 2;
    if (w < 2) w = 2;
    size_t Kc = (size_t)1 << (24 - (2 * w - 2 + c2));
    { const char *e = getenv("OZ1_F32_KC"); if (e && atol(e) > 0 && (size_t)atol(e) < Kc) Kc = (size_t)atol(e); }
    const int s = (int)((t + 2 + (unsigned)w - 1) / (unsigned)w);
    const int D = exact ? 2 * s - 1 : (s + 1 < 2 * s - 1 ? s + 1 : 2 * s - 1);
    const unsigned W = (unsigned)(s * w);
    const unsigned nd = (t + 1 + 15) / 16;
    const size_t sK = (size_t)s * K;
    const unsigned nl = (unsigned)((D * w + 63) / 64) + 1;
    oz2_digmat DAr, DAi, DBr, DBi;
    if (!cplx) {
        if (oz2_digmat_from_mpfr_A(&DAr, M, K, (const mpfr_t *)A, lda, t, nd)) return -1;
        if (oz2_digmat_from_mpfr_B(&DBr, K, N, (const mpfr_t *)B, ldb, t, nd)) { oz2_digmat_clear(&DAr); return -1; }
    } else {
        if (oz2_zdigmat_A(&DAr, &DAi, M, K, (const mpc_t *)A, lda, t, nd, 1)) return -1;
        if (oz2_zdigmat_B(&DBr, &DBi, K, N, (const mpc_t *)B, ldb, t, nd, 1)) {
            oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi); return -1;
        }
    }
    float *Ar = oz2_gpu_pinned(8, M * sK * sizeof(float)), *Br = oz2_gpu_pinned(9, sK * N * sizeof(float));
    float *Ai = NULL, *Bi = NULL, *As = NULL, *Bs = NULL;
    if (cplx) {
        Ai = oz2_gpu_pinned(10, M * sK * sizeof(float)); Bi = oz2_gpu_pinned(11, sK * N * sizeof(float));
        As = oz2_gpu_pinned(12, M * sK * sizeof(float)); Bs = oz2_gpu_pinned(13, sK * N * sizeof(float));
    }
    uint64_t *oR = oz2_gpu_pinned(6, M * N * (nl + 1) * sizeof(uint64_t));
    uint64_t *oI = cplx ? oz2_gpu_pinned(7, M * N * (nl + 1) * sizeof(uint64_t)) : NULL;
    int rc = -1;
    if (!Ar || !Br || !oR || (cplx && (!Ai || !Bi || !As || !Bs || !oI))) goto out;
    slice_matf(&DAr, M, K, s, w, Ar, (long)K, 0, sK);
    slice_matf(&DBr, K, N, s, w, Br, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
    if (cplx) {
        slice_matf(&DAi, M, K, s, w, Ai, (long)K, 0, sK);
        slice_matf(&DBi, K, N, s, w, Bi, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(M * sK); e++) As[e] = Ar[e] + Ai[e];
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(sK * N); e++) Bs[e] = Br[e] + Bi[e];
    }
    pf.t_split = wt() - t0;
    {
        double tg = 0; long ng = 0;
        rc = oz1_gpu_gemm32(cplx, mode, M, N, K, s, w, D, Kc, Ar, Br, Ai, Bi, As, Bs, nl, oR, oI, &tg, &ng);
        pf.t_gemm = tg; pf.ngemm = ng;
        pf.flops = (cplx ? 6.0 : 2.0) * M * N * (double)K * ndiag_count(s, D);
    }
    if (rc) goto out;
    {
        double tc = wt();
#pragma omp parallel
        {
            mpz_t z, tmp; mpz_init2(z, (mp_bitcnt_t)nl * 64); mpz_init(tmp);
#pragma omp for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    size_t e = (size_t)i * N + j;
                    long E = 2L * W - (long)(D + 1) * w + (long)DAr.e[i] + (long)DBr.e[j] - 2L * t;
                    for (int part = 0; part < (cplx ? 2 : 1); part++) {
                        const uint64_t *lb = (part ? oI : oR) + e * (nl + 1);
                        mp_limb_t *zl = mpz_limbs_write(z, (mp_size_t)nl);
                        for (unsigned q = 0; q < nl; q++) zl[q] = (mp_limb_t)lb[q];
                        mpz_limbs_finish(z, (mp_size_t)nl);
                        long acc = (long)(int64_t)lb[nl];
                        if (acc) { mpz_set_si(tmp, acc); mpz_mul_2exp(tmp, tmp, (mp_bitcnt_t)D * (mp_bitcnt_t)w); mpz_add(z, z, tmp); }
                        mpfr_ptr dst = cplx ? (part ? mpc_imagref(((mpc_t *)Cv)[(size_t)i * ldc + j])
                                                    : mpc_realref(((mpc_t *)Cv)[(size_t)i * ldc + j]))
                                            : ((mpfr_t *)Cv)[(size_t)i * ldc + j];
                        mpfr_set_z_2exp(dst, z, E, MPFR_RNDN);
                    }
                }
            mpz_clear(z); mpz_clear(tmp);
        }
        pf.t_out = wt() - tc;
    }
out:
    oz2_digmat_clear(&DAr); oz2_digmat_clear(&DBr);
    if (cplx) { oz2_digmat_clear(&DAi); oz2_digmat_clear(&DBi); }
    pf.s = s; pf.w = w; pf.g = (int)Kc; pf.D = D;
    if (pfo) prof_add(pfo, &pf);
    prof_add(&oz1_prof_total, &pf);
    return rc;
}

static int oz1_gpu_run(int cplx, size_t M, size_t N, size_t K,
                       const void *A, size_t lda, const void *B, size_t ldb,
                       void *Cv, size_t ldc, unsigned t, int exact, oz1_prof *pfo)
{
    { const char *e = getenv("OZ1_GPU_F32"); int md = e ? atoi(e) : 0;
      if (md >= 1 && md <= 4) return oz1_gpu_run32(cplx, md, M, N, K, A, lda, B, ldb, Cv, ldc, t, exact, pfo); }
    oz1_prof pf; memset(&pf, 0, sizeof pf);
    double t0 = wt();
    int w = pick_w(K, cplx);
    { const char *e = getenv("OZ1_GPU_WDROP"); int dw = e ? atoi(e) : 0; if (w - dw >= 2) w -= dw; }
    const int s = (int)((t + 2 + (unsigned)w - 1) / (unsigned)w);
    const int D = exact ? 2 * s - 1 : (s + 1 < 2 * s - 1 ? s + 1 : 2 * s - 1);
    const int g = pick_g(K, w, cplx, s);
    const unsigned W = (unsigned)(s * w);
    const unsigned nd = (t + 1 + 15) / 16;
    const size_t sK = (size_t)s * K;
    const unsigned nl = (unsigned)((D * w + 63) / 64) + 1;
    oz2_digmat DAr, DAi, DBr, DBi;
    if (!cplx) {
        if (oz2_digmat_from_mpfr_A(&DAr, M, K, (const mpfr_t *)A, lda, t, nd)) return -1;
        if (oz2_digmat_from_mpfr_B(&DBr, K, N, (const mpfr_t *)B, ldb, t, nd)) { oz2_digmat_clear(&DAr); return -1; }
    } else {
        if (oz2_zdigmat_A(&DAr, &DAi, M, K, (const mpc_t *)A, lda, t, nd, 1)) return -1;
        if (oz2_zdigmat_B(&DBr, &DBi, K, N, (const mpc_t *)B, ldb, t, nd, 1)) {
            oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi); return -1;
        }
    }
    double *Ar = oz2_gpu_pinned(8, M * sK * sizeof(double)), *Br = oz2_gpu_pinned(9, sK * N * sizeof(double));
    double *Ai = NULL, *Bi = NULL, *As = NULL, *Bs = NULL;
    if (cplx) {
        Ai = oz2_gpu_pinned(10, M * sK * sizeof(double)); Bi = oz2_gpu_pinned(11, sK * N * sizeof(double));
        As = oz2_gpu_pinned(12, M * sK * sizeof(double)); Bs = oz2_gpu_pinned(13, sK * N * sizeof(double));
    }
    uint64_t *oR = oz2_gpu_pinned(6, M * N * (nl + 1) * sizeof(uint64_t));
    uint64_t *oI = cplx ? oz2_gpu_pinned(7, M * N * (nl + 1) * sizeof(uint64_t)) : NULL;
    int rc = -1;
    if (!Ar || !Br || !oR || (cplx && (!Ai || !Bi || !As || !Bs || !oI))) goto out;
    slice_mat(&DAr, M, K, s, w, Ar, (long)K, 0, sK);
    slice_mat(&DBr, K, N, s, w, Br, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
    if (cplx) {
        slice_mat(&DAi, M, K, s, w, Ai, (long)K, 0, sK);
        slice_mat(&DBi, K, N, s, w, Bi, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(M * sK); e++) As[e] = Ar[e] + Ai[e];
#pragma omp parallel for schedule(static)
        for (long e = 0; e < (long)(sK * N); e++) Bs[e] = Br[e] + Bi[e];
    }
    pf.t_split = wt() - t0;
    {
        double tg = 0;
        rc = oz1_gpu_gemm(cplx, M, N, K, s, w, D, g, Ar, Br, Ai, Bi, As, Bs, nl, oR, oI, &tg);
        pf.t_gemm = tg;
        long ng = 0;
        for (int d = 0; d < D; d++) {
            int ilo = d - (s - 1) > 0 ? d - (s - 1) : 0, ihi = d < s - 1 ? d : s - 1;
            for (int q0 = ilo; q0 <= ihi; q0 += g) {
                int q1 = q0 + g - 1 < ihi ? q0 + g - 1 : ihi;
                ng += cplx ? 3 : 1; pf.flops += (cplx ? 6.0 : 2.0) * M * N * (double)(q1 - q0 + 1) * K;
            }
        }
        pf.ngemm = ng;
    }
    if (rc) goto out;
    {
        double tc = wt();
#pragma omp parallel
        {
            mpz_t z, tmp; mpz_init2(z, (mp_bitcnt_t)nl * 64); mpz_init(tmp);
#pragma omp for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    size_t e = (size_t)i * N + j;
                    long E = 2L * W - (long)(D + 1) * w + (long)DAr.e[i] + (long)DBr.e[j] - 2L * t;
                    for (int part = 0; part < (cplx ? 2 : 1); part++) {
                        const uint64_t *lb = (part ? oI : oR) + e * (nl + 1);
                        mp_limb_t *zl = mpz_limbs_write(z, (mp_size_t)nl);
                        for (unsigned q = 0; q < nl; q++) zl[q] = (mp_limb_t)lb[q];
                        mpz_limbs_finish(z, (mp_size_t)nl);
                        long acc = (long)(int64_t)lb[nl];
                        if (acc) { mpz_set_si(tmp, acc); mpz_mul_2exp(tmp, tmp, (mp_bitcnt_t)D * (mp_bitcnt_t)w); mpz_add(z, z, tmp); }
                        mpfr_ptr dst = cplx ? (part ? mpc_imagref(((mpc_t *)Cv)[(size_t)i * ldc + j])
                                                    : mpc_realref(((mpc_t *)Cv)[(size_t)i * ldc + j]))
                                            : ((mpfr_t *)Cv)[(size_t)i * ldc + j];
                        mpfr_set_z_2exp(dst, z, E, MPFR_RNDN);
                    }
                }
            mpz_clear(z); mpz_clear(tmp);
        }
        pf.t_out = wt() - tc;
    }
out:
    oz2_digmat_clear(&DAr); oz2_digmat_clear(&DBr);
    if (cplx) { oz2_digmat_clear(&DAi); oz2_digmat_clear(&DBi); }
    pf.s = s; pf.w = w; pf.g = g; pf.D = D;
    if (pfo) prof_add(pfo, &pf);
    prof_add(&oz1_prof_total, &pf);
    return rc;
}

/* ------------------------------------------------------------------ real */
int oz1_gemm(size_t M, size_t N, size_t K,
             const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
             mpfr_t *C, size_t ldc, unsigned t, int exact, oz1_prof *pfo)
{
    if (oz2_gpu_active()) return oz1_gpu_run(0, M, N, K, A, lda, B, ldb, C, ldc, t, exact, pfo);
    oz1_prof pf; memset(&pf, 0, sizeof pf);
    double t0 = wt();
    int w = pick_w(K, 0);
    int s = (int)((t + 2 + (unsigned)w - 1) / (unsigned)w);   /* W >= t+2: top slice stays balanced */
    int D = exact ? 2 * s - 1 : (s + 1 < 2 * s - 1 ? s + 1 : 2 * s - 1);
    void *plan = NULL;
    { int pw, ps, pD;
      if (M >= 256 && N >= 256 && plan_pick_fwd(K, t, exact, 0, w, ndiag_count(s, D), &plan, &pw, &ps, &pD)) { w = pw; s = ps; D = pD; } }
    const int g = pick_g(K, w, 0, s);
    const unsigned W = (unsigned)(s * w);
    const unsigned nd = (t + 1 + 15) / 16;

    oz2_digmat DA, DB;
    if (oz2_digmat_from_mpfr_A(&DA, M, K, A, lda, t, nd)) return -1;
    if (oz2_digmat_from_mpfr_B(&DB, K, N, B, ldb, t, nd)) { oz2_digmat_clear(&DA); return -1; }
    const size_t sK = (size_t)s * K;
    double *As = (double *)malloc(M * sK * sizeof(double));
    double *Bs = (double *)malloc(sK * N * sizeof(double));
    if (!As || !Bs) { free(As); free(Bs); oz2_digmat_clear(&DA); oz2_digmat_clear(&DB); return -1; }
    /* A: slice i at columns [iK,(i+1)K);  B: slice j at rows [(s-1-j)K, ...) */
    slice_mat(&DA, M, K, s, w, As, (long)K, 0, sK);
    slice_mat(&DB, K, N, s, w, Bs, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
    pf.t_split = wt() - t0;
    if (plan) {
        int rc = plan_run_fwd(0, plan, s, w, D, t, M, N, K, As, NULL, Bs, NULL, DA.e, DB.e, C, NULL, ldc, &pf);
        plan_free_fwd(plan);
        free(As); free(Bs); oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
        pf.s = s; pf.w = w; pf.g = -1; pf.D = D;
        if (pfo) prof_add(pfo, &pf);
        prof_add(&oz1_prof_total, &pf);
        return rc;
    }

    /* row blocking keeps D partial-sum planes within ~2 GB */
    size_t Mb = (size_t)(1UL << 28) / ((size_t)D * N + 1);
    if (Mb < 16) Mb = 16;
    if (Mb > M) Mb = M;
    int64_t *S = (int64_t *)malloc((size_t)D * Mb * N * sizeof(int64_t));
    int obl = openblas_get_num_threads();
    openblas_set_num_threads(1);
    const unsigned nl = (unsigned)((D * w + 63) / 64) + 1;

    for (size_t r0 = 0; r0 < M; r0 += Mb) {
        size_t mb = (r0 + Mb <= M) ? Mb : M - r0;
        /* every thread runs all the anti-diagonals on its own tile with a
         * single-threaded BLAS (cf. src/oz2_slice.c), then folds the DGEMM
         * output into the int64 partial sums while it is still in cache */
        double ta = wt();
        long ng = 0; double fl = 0, tacc = 0;
#pragma omp parallel reduction(+: ng, fl, tacc)
        {
            int id = 0, nt = 1;
#ifdef _OPENMP
            id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
            size_t i0, i1, j0, j1;
            tile_of(id, nt, mb, N, &i0, &i1, &j0, &j1);
            size_t tm = i1 - i0, tn = j1 - j0;
            double *T = (double *)malloc((tm * tn ? tm * tn : 1) * sizeof(double));
            for (int d = 0; d < D && tm && tn; d++) {
                int ilo = d - (s - 1) > 0 ? d - (s - 1) : 0;
                int ihi = d < s - 1 ? d : s - 1;
                int64_t *Sd = S + (size_t)d * Mb * N;
                for (int q0 = ilo; q0 <= ihi; q0 += g) {
                    int q1 = q0 + g - 1 < ihi ? q0 + g - 1 : ihi;
                    size_t kin = (size_t)(q1 - q0 + 1) * K;
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)tm, (int)tn, (int)kin, 1.0,
                                As + (r0 + i0) * sK + (size_t)q0 * K, (int)sK,
                                Bs + (size_t)(s - 1 - d + q0) * K * N + j0, (int)N,
                                0.0, T, (int)tn);
                    ng++; fl += 2.0 * tm * tn * kin;
                    double tb = wt();
                    const int first = (q0 == ilo);
                    for (size_t i = 0; i < tm; i++) {
                        int64_t *sr = Sd + (i0 + i) * N + j0;
                        const double *tr = T + i * tn;
                        if (first) for (size_t j = 0; j < tn; j++) sr[j] = (int64_t)tr[j];
                        else       for (size_t j = 0; j < tn; j++) sr[j] += (int64_t)tr[j];
                    }
                    tacc += wt() - tb;
                }
            }
            free(T);
        }
        {
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            double tw = wt() - ta, ta_avg = tacc / nt;
            pf.t_gemm += tw - ta_avg; pf.t_acc += ta_avg; pf.ngemm += ng; pf.flops += fl;
        }
        double tc = wt();
#pragma omp parallel
        {
            uint64_t *lb = (uint64_t *)malloc((nl + 1) * sizeof(uint64_t));
            mpz_t z, tmp; mpz_init2(z, (mp_bitcnt_t)nl * 64); mpz_init(tmp);
#pragma omp for schedule(static)
            for (long ii = 0; ii < (long)mb; ii++)
                for (size_t j = 0; j < N; j++) {
                    size_t e = (size_t)ii * N + j;
                    combine(S + e, Mb * N, D, w, lb, nl, z, tmp);
                    long E = 2L * W - (long)(D + 1) * w + (long)DA.e[r0 + (size_t)ii] + (long)DB.e[j] - 2L * t;
                    mpfr_set_z_2exp(C[(r0 + (size_t)ii) * ldc + j], z, E, MPFR_RNDN);
                }
            mpz_clear(z); mpz_clear(tmp); free(lb);
        }
        pf.t_out += wt() - tc;
    }
    openblas_set_num_threads(obl);
    free(S); free(As); free(Bs);
    oz2_digmat_clear(&DA); oz2_digmat_clear(&DB);
    pf.s = s; pf.w = w; pf.g = g; pf.D = D;
    if (pfo) prof_add(pfo, &pf);
    prof_add(&oz1_prof_total, &pf);
    return 0;
}

/* --------------------------------------------------------------- complex */
int oz1_zgemm(size_t M, size_t N, size_t K,
              const mpc_t *A, size_t lda, const mpc_t *B, size_t ldb,
              mpc_t *C, size_t ldc, unsigned t, int exact, oz1_prof *pfo)
{
    if (oz2_gpu_active()) return oz1_gpu_run(1, M, N, K, A, lda, B, ldb, C, ldc, t, exact, pfo);
    oz1_prof pf; memset(&pf, 0, sizeof pf);
    double t0 = wt();
    int w = pick_w(K, 1);
    int s = (int)((t + 2 + (unsigned)w - 1) / (unsigned)w);   /* W >= t+2: top slice stays balanced */
    int D = exact ? 2 * s - 1 : (s + 1 < 2 * s - 1 ? s + 1 : 2 * s - 1);
    void *plan = NULL;
    { int pw, ps, pD;
      /* plan_pick's bound for cplx uses |Ar+Ai| <= 2 |.|: w0 is the real width */
      if (M >= 256 && N >= 256 && plan_pick_fwd(K, t, exact, 1, pick_w(K, 0), ndiag_count(s, D), &plan, &pw, &ps, &pD)) { w = pw; s = ps; D = pD; } }
    const int g = pick_g(K, w, 1, s);
    const unsigned W = (unsigned)(s * w);
    const unsigned nd = (t + 1 + 15) / 16;

    oz2_digmat DAr, DAi, DBr, DBi;
    if (oz2_zdigmat_A(&DAr, &DAi, M, K, A, lda, t, nd, 1)) return -1;
    if (oz2_zdigmat_B(&DBr, &DBi, K, N, B, ldb, t, nd, 1)) {
        oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi); return -1;
    }
    const size_t sK = (size_t)s * K;
    double *Ar = malloc(M * sK * sizeof(double)), *Ai = malloc(M * sK * sizeof(double));
    double *Br = malloc(sK * N * sizeof(double)), *Bi = malloc(sK * N * sizeof(double));
    slice_mat(&DAr, M, K, s, w, Ar, (long)K, 0, sK);
    slice_mat(&DAi, M, K, s, w, Ai, (long)K, 0, sK);
    slice_mat(&DBr, K, N, s, w, Br, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
    slice_mat(&DBi, K, N, s, w, Bi, -(long)(K * N), (long)((size_t)(s - 1) * K * N), N);
    /* the 3M sums, exact: |Ar_i + Ai_i| <= 2^w */
    double *As = malloc(M * sK * sizeof(double)), *Bs = malloc(sK * N * sizeof(double));
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)(M * sK); e++) As[e] = Ar[e] + Ai[e];
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)(sK * N); e++) Bs[e] = Br[e] + Bi[e];
    pf.t_split = wt() - t0;
    if (plan) {
        int rc = plan_run_fwd(1, plan, s, w, D, t, M, N, K, Ar, Ai, Br, Bi, DAr.e, DBr.e, NULL, C, ldc, &pf);
        plan_free_fwd(plan);
        free(Ar); free(Ai); free(Br); free(Bi); free(As); free(Bs);
        oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi); oz2_digmat_clear(&DBr); oz2_digmat_clear(&DBi);
        pf.s = s; pf.w = w; pf.g = -1; pf.D = D;
        if (pfo) prof_add(pfo, &pf);
        prof_add(&oz1_prof_total, &pf);
        return rc;
    }

    size_t Mb = (size_t)(1UL << 27) / ((size_t)D * N + 1);
    if (Mb < 16) Mb = 16;
    if (Mb > M) Mb = M;
    int64_t *SR = malloc((size_t)D * Mb * N * sizeof(int64_t));
    int64_t *SI = malloc((size_t)D * Mb * N * sizeof(int64_t));
    int obl = openblas_get_num_threads();
    openblas_set_num_threads(1);
    const unsigned nl = (unsigned)((D * w + 63) / 64) + 1;

    for (size_t r0 = 0; r0 < M; r0 += Mb) {
        size_t mb = (r0 + Mb <= M) ? Mb : M - r0;
        double ta = wt();
        long ng = 0; double fl = 0, tacc = 0;
#pragma omp parallel reduction(+: ng, fl, tacc)
        {
            int id = 0, nt = 1;
#ifdef _OPENMP
            id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
            size_t i0, i1, j0, j1;
            tile_of(id, nt, mb, N, &i0, &i1, &j0, &j1);
            size_t tm = i1 - i0, tn = j1 - j0, tsz = tm * tn ? tm * tn : 1;
            double *T1 = malloc(tsz * sizeof(double)), *T2 = malloc(tsz * sizeof(double)), *T3 = malloc(tsz * sizeof(double));
            for (int d = 0; d < D && tm && tn; d++) {
                int ilo = d - (s - 1) > 0 ? d - (s - 1) : 0;
                int ihi = d < s - 1 ? d : s - 1;
                int64_t *Rd = SR + (size_t)d * Mb * N, *Id = SI + (size_t)d * Mb * N;
                for (int q0 = ilo; q0 <= ihi; q0 += g) {
                    int q1 = q0 + g - 1 < ihi ? q0 + g - 1 : ihi;
                    size_t kin = (size_t)(q1 - q0 + 1) * K;
                    size_t ao = (r0 + i0) * sK + (size_t)q0 * K, bo = (size_t)(s - 1 - d + q0) * K * N + j0;
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)tm, (int)tn, (int)kin,
                                1.0, Ar + ao, (int)sK, Br + bo, (int)N, 0.0, T1, (int)tn);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)tm, (int)tn, (int)kin,
                                1.0, Ai + ao, (int)sK, Bi + bo, (int)N, 0.0, T2, (int)tn);
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)tm, (int)tn, (int)kin,
                                1.0, As + ao, (int)sK, Bs + bo, (int)N, 0.0, T3, (int)tn);
                    ng += 3; fl += 6.0 * tm * tn * kin;
                    double tb = wt();
                    const int first = (q0 == ilo);
                    for (size_t i = 0; i < tm; i++) {
                        int64_t *rr = Rd + (i0 + i) * N + j0, *ir = Id + (i0 + i) * N + j0;
                        const double *a1 = T1 + i * tn, *a2 = T2 + i * tn, *a3 = T3 + i * tn;
                        for (size_t j = 0; j < tn; j++) {
                            int64_t a = (int64_t)a1[j], b = (int64_t)a2[j], c = (int64_t)a3[j];
                            int64_t re = a - b, im = c - a - b;
                            if (first) { rr[j] = re; ir[j] = im; }
                            else       { rr[j] += re; ir[j] += im; }
                        }
                    }
                    tacc += wt() - tb;
                }
            }
            free(T1); free(T2); free(T3);
        }
        {
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            double tw = wt() - ta, ta_avg = tacc / nt;
            pf.t_gemm += tw - ta_avg; pf.t_acc += ta_avg; pf.ngemm += ng; pf.flops += fl;
        }
        double tc = wt();
#pragma omp parallel
        {
            uint64_t *lb = (uint64_t *)malloc((nl + 1) * sizeof(uint64_t));
            mpz_t z, tmp; mpz_init2(z, (mp_bitcnt_t)nl * 64); mpz_init(tmp);
#pragma omp for schedule(static)
            for (long ii = 0; ii < (long)mb; ii++)
                for (size_t j = 0; j < N; j++) {
                    size_t e = (size_t)ii * N + j;
                    long E = 2L * W - (long)(D + 1) * w + (long)DAr.e[r0 + (size_t)ii] + (long)DBr.e[j] - 2L * t;
                    mpc_ptr c = C[(r0 + (size_t)ii) * ldc + j];
                    combine(SR + e, Mb * N, D, w, lb, nl, z, tmp);
                    mpfr_set_z_2exp(mpc_realref(c), z, E, MPFR_RNDN);
                    combine(SI + e, Mb * N, D, w, lb, nl, z, tmp);
                    mpfr_set_z_2exp(mpc_imagref(c), z, E, MPFR_RNDN);
                }
            mpz_clear(z); mpz_clear(tmp); free(lb);
        }
        pf.t_out += wt() - tc;
    }
    openblas_set_num_threads(obl);
    free(SR); free(SI);
    free(Ar); free(Ai); free(Br); free(Bi); free(As); free(Bs);
    oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi);
    oz2_digmat_clear(&DBr); oz2_digmat_clear(&DBi);
    pf.s = s; pf.w = w; pf.g = g; pf.D = D;
    if (pfo) prof_add(pfo, &pf);
    prof_add(&oz1_prof_total, &pf);
    return 0;
}

/* ====================================================================== *
 *  Fast slice products: Karatsuba / Toom-3 over the slice polynomials.
 *
 *  A(x) = sum_i A_i x^i, B(x) = sum_j B_j x^j (x = 2^-w), C = A B.  The
 *  diagonal driver above issues one product per slice pair (~s^2/2 when
 *  truncated, s^2 exact).  Here the product is built from a bilinear
 *  algorithm: Toom-3 levels (points 0, 1, -1, -2, inf; interpolation has
 *  denominators 6), then Karatsuba levels, then schoolbook.  Unlike Ozaki-II
 *  the arithmetic is over Z, so every evaluation enlarges the operands
 *  (Karatsuba +1 bit, Toom-3 +~3 bits per level on each side) and the slice
 *  width w must shrink accordingly; plan_pick() searches (levels, w) for the
 *  fewest DGEMMs under  K * max_t(|a_t|_1 |b_t|_1) 2^(2w-2) <= 2^53.
 *  Partial sums are kept in int128 (scaled by 6^T) and divided exactly.
 * ====================================================================== */
typedef struct { int n, cap; int *i; int64_t *c; } sv_t;          /* sparse int vector  */
typedef struct { int64_t num; int k; } rw_t;                      /* num / 6^k          */
typedef struct { sv_t a, b; int nc; int *deg; rw_t *w; } term_t;
typedef struct { int nt, cap; term_t *t; int D; int kmax; long long maxab; } plan_t;

static void sv_add(sv_t *v, int i, int64_t c)
{
    if (!c) return;
    for (int q = 0; q < v->n; q++) if (v->i[q] == i) { v->c[q] += c; return; }
    if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 4; v->i = realloc(v->i, v->cap * sizeof(int)); v->c = realloc(v->c, v->cap * sizeof(int64_t)); }
    v->i[v->n] = i; v->c[v->n] = c; v->n++;
}
static sv_t sv_lin(const sv_t *x, int64_t a, const sv_t *y, int64_t b)   /* a x + b y */
{
    sv_t r = {0, 0, NULL, NULL};
    if (x) for (int q = 0; q < x->n; q++) sv_add(&r, x->i[q], a * x->c[q]);
    if (y) for (int q = 0; q < y->n; q++) sv_add(&r, y->i[q], b * y->c[q]);
    return r;
}
static long long sv_l1(const sv_t *v) { long long s = 0; for (int q = 0; q < v->n; q++) s += llabs(v->c[q]); return s; }
static void sv_free(sv_t *v) { free(v->i); free(v->c); v->i = NULL; v->c = NULL; v->n = v->cap = 0; }

/* a C-map: for each local degree, weights on final degrees [0, D) */
typedef struct { rw_t *w; } cm_t;      /* w[D] */
static int64_t pow6(int k) { int64_t r = 1; while (k-- > 0) r *= 6; return r; }
static rw_t rw_add(rw_t x, rw_t y)
{
    if (!x.num) return y; if (!y.num) return x;
    int k = x.k > y.k ? x.k : y.k;
    rw_t r = { x.num * pow6(k - x.k) + y.num * pow6(k - y.k), k };
    return r;
}

static void plan_leaf(plan_t *P, const sv_t *a, const sv_t *b, const rw_t *cw)
{
    int nz = 0;
    for (int d = 0; d < P->D; d++) if (cw[d].num) nz++;
    if (!nz || !a->n || !b->n) return;
    if (P->nt == P->cap) { P->cap = P->cap ? 2 * P->cap : 64; P->t = realloc(P->t, P->cap * sizeof(term_t)); }
    term_t *t = &P->t[P->nt++];
    t->a = sv_lin(a, 1, NULL, 0); t->b = sv_lin(b, 1, NULL, 0);
    t->nc = nz; t->deg = malloc(nz * sizeof(int)); t->w = malloc(nz * sizeof(rw_t));
    nz = 0;
    for (int d = 0; d < P->D; d++) if (cw[d].num) { t->deg[nz] = d; t->w[nz] = cw[d]; if (cw[d].k > P->kmax) P->kmax = cw[d].k; nz++; }
    long long ab = sv_l1(a) * sv_l1(b);
    if (ab > P->maxab) P->maxab = ab;
}

/* Cm[e] (e < 2n-1) is an array rw_t[D]; a NULL row means "contributes nothing" */
static void plan_rec(plan_t *P, int n, sv_t *A, sv_t *B, rw_t **Cm, int nt, int nk)
{
    const int D = P->D, ne = 2 * n - 1;
    int any = 0;
    for (int e = 0; e < ne && !any; e++) if (Cm[e]) any = 1;
    if (!any) return;
    if (n == 1) { plan_leaf(P, &A[0], &B[0], Cm[0]); return; }
    if (nt > 0 && n >= 3) {                                  /* ---- Toom-3 */
        static const int M6[5][5] = {{6,0,0,0,0},{3,2,-6,1,-12},{-6,3,3,0,-6},{-3,1,3,-1,12},{0,0,0,0,6}};
        static const int ev[5][3] = {{1,0,0},{1,1,1},{1,-1,1},{1,-2,4},{0,0,1}};
        int h = (n + 2) / 3;
        for (int j = 0; j < 5; j++) {
            sv_t *Ac = calloc(h, sizeof(sv_t)), *Bc = calloc(h, sizeof(sv_t));
            for (int i = 0; i < h; i++) {
                for (int part = 0; part < 3; part++) {
                    int src = part * h + i;
                    if (src >= n || !ev[j][part]) continue;
                    for (int q = 0; q < A[src].n; q++) sv_add(&Ac[i], A[src].i[q], ev[j][part] * A[src].c[q]);
                    for (int q = 0; q < B[src].n; q++) sv_add(&Bc[i], B[src].i[q], ev[j][part] * B[src].c[q]);
                }
            }
            rw_t **Cc = calloc(2 * h - 1, sizeof(rw_t *));
            for (int e = 0; e < 2 * h - 1; e++) {
                rw_t *row = NULL;
                for (int k = 0; k < 5; k++) {
                    if (!M6[k][j]) continue;
                    int pe = e + k * h;
                    if (pe >= ne || !Cm[pe]) continue;
                    if (!row) row = calloc(D, sizeof(rw_t));
                    for (int d = 0; d < D; d++)
                        if (Cm[pe][d].num) { rw_t x = { Cm[pe][d].num * M6[k][j], Cm[pe][d].k + 1 }; row[d] = rw_add(row[d], x); }
                }
                Cc[e] = row;
            }
            plan_rec(P, h, Ac, Bc, Cc, nt - 1, nk);
            for (int i = 0; i < h; i++) { sv_free(&Ac[i]); sv_free(&Bc[i]); }
            for (int e = 0; e < 2 * h - 1; e++) free(Cc[e]);
            free(Ac); free(Bc); free(Cc);
        }
        return;
    }
    if (nk > 0 && n >= 2) {                                  /* ---- Karatsuba */
        int h = (n + 1) / 2, l = n - h;
        for (int which = 0; which < 3; which++) {           /* P0, P1 (sum), P2 */
            int m = (which == 2) ? l : h;
            sv_t *Ac = calloc(m, sizeof(sv_t)), *Bc = calloc(m, sizeof(sv_t));
            for (int i = 0; i < m; i++) {
                const sv_t *a0 = &A[i], *b0 = &B[i];
                const sv_t *a1 = (h + i < n) ? &A[h + i] : NULL, *b1 = (h + i < n) ? &B[h + i] : NULL;
                if (which == 0)      { Ac[i] = sv_lin(a0, 1, NULL, 0); Bc[i] = sv_lin(b0, 1, NULL, 0); }
                else if (which == 2) { Ac[i] = sv_lin(a1, 1, NULL, 0); Bc[i] = sv_lin(b1, 1, NULL, 0); }
                else                 { Ac[i] = sv_lin(a0, 1, a1, 1);  Bc[i] = sv_lin(b0, 1, b1, 1); }
            }
            rw_t **Cc = calloc(2 * m - 1, sizeof(rw_t *));
            for (int e = 0; e < 2 * m - 1; e++) {
                /* P0 -> +[e] -[e+h];  P1 -> +[e+h];  P2 -> +[e+2h] -[e+h] */
                int src[2]; int sg[2]; int ns_ = 0;
                if (which == 0) { src[0] = e; sg[0] = 1; src[1] = e + h; sg[1] = -1; ns_ = 2; }
                else if (which == 1) { src[0] = e + h; sg[0] = 1; ns_ = 1; }
                else { src[0] = e + 2 * h; sg[0] = 1; src[1] = e + h; sg[1] = -1; ns_ = 2; }
                rw_t *row = NULL;
                for (int q = 0; q < ns_; q++) {
                    if (src[q] >= ne || !Cm[src[q]]) continue;
                    if (!row) row = calloc(D, sizeof(rw_t));
                    for (int d = 0; d < D; d++)
                        if (Cm[src[q]][d].num) { rw_t x = { sg[q] * Cm[src[q]][d].num, Cm[src[q]][d].k }; row[d] = rw_add(row[d], x); }
                }
                if (row) { int nz = 0; for (int d = 0; d < D; d++) if (row[d].num) nz = 1; if (!nz) { free(row); row = NULL; } }
                Cc[e] = row;
            }
            plan_rec(P, m, Ac, Bc, Cc, nt, nk - 1);
            for (int i = 0; i < m; i++) { sv_free(&Ac[i]); sv_free(&Bc[i]); }
            for (int e = 0; e < 2 * m - 1; e++) free(Cc[e]);
            free(Ac); free(Bc); free(Cc);
        }
        return;
    }
    for (int i = 0; i < n; i++)                               /* ---- schoolbook */
        for (int j = 0; j < n; j++)
            if (Cm[i + j]) plan_leaf(P, &A[i], &B[j], Cm[i + j]);
}

static void plan_free(plan_t *P)
{
    for (int q = 0; q < P->nt; q++) { sv_free(&P->t[q].a); sv_free(&P->t[q].b); free(P->t[q].deg); free(P->t[q].w); }
    free(P->t); memset(P, 0, sizeof *P);
}

/* plan for s slices keeping final degrees [0, D) */
static void plan_build(plan_t *P, int s, int D, int nt, int nk)
{
    memset(P, 0, sizeof *P); P->D = D;
    sv_t *A = calloc(s, sizeof(sv_t)), *B = calloc(s, sizeof(sv_t));
    for (int i = 0; i < s; i++) { sv_add(&A[i], i, 1); sv_add(&B[i], i, 1); }
    rw_t **Cm = calloc(2 * s - 1, sizeof(rw_t *));
    for (int e = 0; e < D && e < 2 * s - 1; e++) { Cm[e] = calloc(D, sizeof(rw_t)); Cm[e][e].num = 1; }
    plan_rec(P, s, A, B, Cm, nt, nk);
    for (int i = 0; i < s; i++) { sv_free(&A[i]); sv_free(&B[i]); }
    for (int e = 0; e < 2 * s - 1; e++) free(Cm[e]);
    free(A); free(B); free(Cm);
}

/* pick (w, levels) with the fewest products; returns 0 if the diagonal
 * driver is at least as good (cost of a plan term counted 1.05: its
 * operands are formed on the fly and there is no K concatenation).     */
/* memo of past decisions: (K, t, exact, cplx) -> (w, nt, nk) or "diagonal" */
typedef struct { size_t K; unsigned t; int exact, cplx, found, w, nt, nk; } pick_memo_t;
static pick_memo_t memo[256];
static int nmemo = 0;
#pragma omp threadprivate(memo, nmemo)

static int plan_pick(size_t K, unsigned t, int exact, int cplx, int w0, int ndiag,
                     plan_t *best, int *bw, int *bs, int *bD)
{
    const char *e = getenv("OZ1_MUL");
    if (e && atoi(e) == 0) return 0;
    /* truncated products: the diagonal driver (one DGEMM per anti-diagonal
     * at the full slice width) measured faster in every LU shape; the
     * plans win only on the exact (graded) products, 1.12-1.52x          */
    if (!exact && !(e && atoi(e) == 2)) return 0;
    /* plans only pay with a modest slice count: their partial-sum buffer
     * holds D degrees per sub-tile, which shrinks the DGEMM tiles as D grows */
    int s0 = (int)((t + 2 + (unsigned)w0 - 1) / (unsigned)w0);
    if (s0 > (getenv("OZ1_SMAX") ? atoi(getenv("OZ1_SMAX")) : 64)) return 0;
    for (int q = 0; q < nmemo; q++)
        if (memo[q].K == K && memo[q].t == t && memo[q].exact == exact && memo[q].cplx == cplx) {
            if (!memo[q].found) return 0;
            int w = memo[q].w, s = (int)((t + 2 + (unsigned)w - 1) / (unsigned)w);
            int D = exact ? 2 * s - 1 : (s + 1 < 2 * s - 1 ? s + 1 : 2 * s - 1);
            plan_build(best, s, D, memo[q].nt, memo[q].nk);
            *bw = w; *bs = s; *bD = D;
            return 1;
        }
    int fnt = 0, fnk = 0;
    int maxt = getenv("OZ1_TOOM") ? atoi(getenv("OZ1_TOOM")) : 2;
    int maxk = getenv("OZ1_KARA") ? atoi(getenv("OZ1_KARA")) : 6;
    double bestc = (double)ndiag;
    int found = 0;
    for (int w = w0; w >= w0 - 10 && w >= 4; w--) {
        int s = (int)((t + 2 + (unsigned)w - 1) / (unsigned)w);
        int D = exact ? 2 * s - 1 : (s + 1 < 2 * s - 1 ? s + 1 : 2 * s - 1);
        for (int nt = 0; nt <= maxt; nt++)
            for (int nk = 0; nk <= maxk; nk++) {
                if (nt == 0 && nk == 0) continue;
                plan_t P; plan_build(&P, s, D, nt, nk);
                double bound = ldexp((double)K * (double)P.maxab * (cplx ? 4.0 : 1.0), 2 * w - 2);
                /* time model, calibrated on 2048^2 x 512 (EPYC 9354P): a plan
                 * term costs ~1.25 diagonal products (smaller cache-blocked
                 * DGEMMs + on-the-fly operands) plus its accumulation, ~0.06
                 * of a product per degree it feeds (x2 in int128)          */
                long snc = 0; for (int q = 0; q < P.nt; q++) snc += P.t[q].nc;
                double c = 1.25 * P.nt + 0.06 * (P.kmax ? 2.0 : 1.0) * snc;
                if (bound <= 0x1p53 && c < bestc && P.kmax <= 6) {
                    if (found) plan_free(best);
                    *best = P; bestc = c; *bw = w; *bs = s; *bD = D; found = 1; fnt = nt; fnk = nk;
                } else plan_free(&P);
            }
    }
    if (nmemo < 256) {
        pick_memo_t m = { K, t, exact, cplx, found, found ? *bw : 0, fnt, fnk };
        memo[nmemo++] = m;
    }
    return found;
}

typedef __int128 acc_t;

static inline void combine128(const acc_t *S, size_t sstride, int D, int w, int64_t den,
                              uint64_t *lb, unsigned nl, mpz_t z, mpz_t tmp)
{
    memset(lb, 0, nl * sizeof(uint64_t));
    const uint64_t mask = (1ULL << w) - 1;
    acc_t acc = 0;
    for (int d = D - 1; d >= 0; d--) {
        acc_t v = S[(size_t)d * sstride];
        acc += (den == 1) ? v : v / den;              /* exact by construction */
        uint64_t dig = (uint64_t)acc & mask;
        acc >>= w;
        unsigned pos = (unsigned)((D - 1 - d) * w);
        unsigned li = pos >> 6, off = pos & 63;
        lb[li] |= dig << off;
        if (off + (unsigned)w > 64) lb[li + 1] |= dig >> (64 - off);
    }
    mp_limb_t *zl = mpz_limbs_write(z, (mp_size_t)nl);
    for (unsigned i = 0; i < nl; i++) zl[i] = (mp_limb_t)lb[i];
    mpz_limbs_finish(z, (mp_size_t)nl);
    if (acc != 0) {
        mpz_set_si(tmp, (long)acc);
        mpz_mul_2exp(tmp, tmp, (mp_bitcnt_t)D * (mp_bitcnt_t)w);
        mpz_add(z, z, tmp);
    }
}

/* dedupe the A (or B) combos of a plan: returns #unique, fills map[term] */
static int sv_eq(const sv_t *x, const sv_t *y)
{
    if (x->n != y->n) return 0;
    for (int q = 0; q < x->n; q++) {
        int f = 0;
        for (int r = 0; r < y->n; r++) if (y->i[r] == x->i[q]) { f = (y->c[r] == x->c[q]); break; }
        if (!f) return 0;
    }
    return 1;
}
static int dedupe(const plan_t *P, int side, int *map, const sv_t **uniq)
{
    int nu = 0;
    for (int q = 0; q < P->nt; q++) {
        const sv_t *v = side ? &P->t[q].b : &P->t[q].a;
        int f = -1;
        for (int u = 0; u < nu; u++) if (sv_eq(uniq[u], v)) { f = u; break; }
        if (f < 0) { uniq[nu] = v; f = nu++; }
        map[q] = f;
    }
    return nu;
}
/* materialise sum_q c_q slice_{i_q} over the whole matrix (cnt elements;
 * slice q at S + i_q*o_mul + o_add, element e of a rows x cols view) */
static void form_full(const sv_t *v, const double *S, long o_mul, long o_add,
                      size_t rows, size_t cols, size_t rs, double *X)
{
#pragma omp parallel for schedule(static)
    for (long r = 0; r < (long)rows; r++) {
        double *xr = X + (size_t)r * cols;
        for (size_t c = 0; c < cols; c++) xr[c] = 0.0;
        for (int q = 0; q < v->n; q++) {
            const double *sr = S + (long)v->i[q] * o_mul + o_add + (long)((size_t)r * rs);
            const double cf = (double)v->c[q];
            for (size_t c = 0; c < cols; c++) xr[c] += cf * sr[c];
        }
    }
}

/* the plan driver, real (cplx = 0) or complex 3M (cplx = 1).
 * B operands (one per distinct B combo) are materialised once and shared;
 * every thread then walks its output in cache-sized sub-tiles: for each
 * sub-tile it forms the A operand of each term on the fly, issues the
 * term's DGEMM(s), folds the result into a sub-tile-local partial-sum
 * buffer of D degrees, and finally runs the carry chain and rounds into
 * MPFR right there -- no global partial-sum array (the first version wrote
 * every term into a D x M x N array and was bandwidth bound).            */
static int oz1_plan_run(int cplx, const plan_t *P, int s, int w, int D, unsigned t,
                        size_t M, size_t N, size_t K,
                        const double *Ar, const double *Ai, const double *Br, const double *Bi,
                        const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                        mpfr_t *C, mpc_t *Z, size_t ldc, oz1_prof *pf)
{
    const size_t sK = (size_t)s * K;
    const unsigned W = (unsigned)(s * w);
    const int64_t den = pow6(P->kmax);
    const int wide = P->kmax > 0;
    const long boB = -(long)(K * N), baB = (long)((size_t)(s - 1) * K * N);
    const unsigned nl = (unsigned)((D * w + 63) / 64) + 1;
    const int nsrc = cplx ? 3 : 1;
    double ts = wt();
    int64_t **wi = malloc(P->nt * sizeof(int64_t *));
    for (int q = 0; q < P->nt; q++) {
        wi[q] = malloc(P->t[q].nc * sizeof(int64_t));
        for (int c = 0; c < P->t[q].nc; c++) wi[q][c] = P->t[q].w[c].num * pow6(P->kmax - P->t[q].w[c].k);
    }
    int *mb_ = malloc(P->nt * sizeof(int));
    const sv_t **ub = malloc(P->nt * sizeof(sv_t *));
    int nub = dedupe(P, 1, mb_, ub);
    double *OB = malloc((size_t)nub * nsrc * K * N * sizeof(double));
    if (!OB) { free(mb_); free(ub); return -1; }
    for (int u = 0; u < nub; u++) {
        double *o = OB + (size_t)u * nsrc * K * N;
        form_full(ub[u], Br, boB, baB, K, N, N, o);
        if (cplx) {
            form_full(ub[u], Bi, boB, baB, K, N, N, o + K * N);
#pragma omp parallel for schedule(static)
            for (long e = 0; e < (long)(K * N); e++) o[2 * K * N + e] = o[e] + o[K * N + e];
        }
    }
    pf->t_split += wt() - ts;

    const size_t esz = wide ? sizeof(acc_t) : sizeof(int64_t);
    size_t RB = getenv("OZ1_RB") ? (size_t)atol(getenv("OZ1_RB")) : 32;
    size_t CB = (size_t)(3u << 20) / ((size_t)D * RB * esz * (cplx ? 2 : 1));
    if (getenv("OZ1_CB")) CB = (size_t)atol(getenv("OZ1_CB"));
    if (CB < 32) CB = 32;
    CB = (CB + 7) / 8 * 8;
    int obl = openblas_get_num_threads();
    openblas_set_num_threads(1);
    double ta = wt();
    long ng = 0; double fl = 0;
#pragma omp parallel reduction(+: ng, fl)
    {
        int id = 0, nt = 1;
#ifdef _OPENMP
        id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        size_t i0, i1, j0, j1;
        tile_of(id, nt, M, N, &i0, &i1, &j0, &j1);
        double *XA = malloc(RB * K * nsrc * sizeof(double));
        double *T  = malloc(RB * CB * nsrc * sizeof(double));
        void *SR = malloc((size_t)D * RB * CB * esz);
        void *SI = cplx ? malloc((size_t)D * RB * CB * esz) : NULL;
        uint64_t *lb = (uint64_t *)malloc((nl + 1) * sizeof(uint64_t));
        acc_t *col = (acc_t *)malloc((size_t)D * sizeof(acc_t));
        mpz_t z, tmp; mpz_init2(z, (mp_bitcnt_t)nl * 64); mpz_init(tmp);
        for (size_t r0 = i0; r0 < i1; r0 += RB) {
            size_t rm = (r0 + RB <= i1) ? RB : i1 - r0;
            for (size_t c0 = j0; c0 < j1; c0 += CB) {
                size_t cn = (c0 + CB <= j1) ? CB : j1 - c0;
                const size_t st = rm * cn;                       /* one degree plane */
                memset(SR, 0, (size_t)D * st * esz);
                if (cplx) memset(SI, 0, (size_t)D * st * esz);
                for (int q = 0; q < P->nt; q++) {
                    const term_t *tr = &P->t[q];
                    /* A operand rows r0..r0+rm of this term (and its 3M siblings) */
                    for (size_t r = 0; r < rm; r++) {
                        double *xr = XA + r * K, *xi = XA + RB * K + r * K, *xs = XA + 2 * RB * K + r * K;
                        for (size_t k = 0; k < K; k++) xr[k] = 0.0;
                        if (cplx) for (size_t k = 0; k < K; k++) xi[k] = 0.0;
                        for (int v = 0; v < tr->a.n; v++) {
                            const double cf = (double)tr->a.c[v];
                            const double *sr = Ar + (r0 + r) * sK + (size_t)tr->a.i[v] * K;
                            for (size_t k = 0; k < K; k++) xr[k] += cf * sr[k];
                            if (cplx) {
                                const double *si = Ai + (r0 + r) * sK + (size_t)tr->a.i[v] * K;
                                for (size_t k = 0; k < K; k++) xi[k] += cf * si[k];
                            }
                        }
                        if (cplx) for (size_t k = 0; k < K; k++) xs[k] = xr[k] + xi[k];
                    }
                    const double *xb = OB + (size_t)mb_[q] * nsrc * K * N + c0;
                    for (int k = 0; k < nsrc; k++)
                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)rm, (int)cn, (int)K,
                                    1.0, XA + (size_t)k * RB * K, (int)K, xb + (size_t)k * K * N, (int)N,
                                    0.0, T + (size_t)k * st, (int)cn);
                    ng += nsrc; fl += 2.0 * nsrc * st * K;
                    for (int c = 0; c < tr->nc; c++) {
                        const int64_t wq = wi[q][c];
                        const size_t dof = (size_t)tr->deg[c] * st;
                        const double *a1 = T, *a2 = T + st, *a3 = T + 2 * st;
                        if (!cplx) {
                            if (wide) { acc_t *sr = (acc_t *)SR + dof; for (size_t e = 0; e < st; e++) sr[e] += (acc_t)wq * (int64_t)a1[e]; }
                            else      { int64_t *sr = (int64_t *)SR + dof; for (size_t e = 0; e < st; e++) sr[e] += wq * (int64_t)a1[e]; }
                        } else if (wide) {
                            acc_t *rr = (acc_t *)SR + dof, *ir = (acc_t *)SI + dof;
                            for (size_t e = 0; e < st; e++) {
                                int64_t x1 = (int64_t)a1[e], x2 = (int64_t)a2[e], x3 = (int64_t)a3[e];
                                rr[e] += (acc_t)wq * (x1 - x2); ir[e] += (acc_t)wq * (x3 - x1 - x2);
                            }
                        } else {
                            int64_t *rr = (int64_t *)SR + dof, *ir = (int64_t *)SI + dof;
                            for (size_t e = 0; e < st; e++) {
                                int64_t x1 = (int64_t)a1[e], x2 = (int64_t)a2[e], x3 = (int64_t)a3[e];
                                rr[e] += wq * (x1 - x2); ir[e] += wq * (x3 - x1 - x2);
                            }
                        }
                    }
                }
                /* carry chain and rounding for this sub-tile */
                for (size_t r = 0; r < rm; r++)
                    for (size_t cc = 0; cc < cn; cc++) {
                        size_t e = r * cn + cc, gi = r0 + r, gj = c0 + cc;
                        long E = 2L * W - (long)(D + 1) * w + (long)ea[gi] + (long)eb[gj] - 2L * t;
                        for (int part = 0; part < (cplx ? 2 : 1); part++) {
                            void *SS = part ? SI : SR;
                            for (int d = 0; d < D; d++)
                                col[d] = wide ? ((acc_t *)SS)[(size_t)d * st + e] : (acc_t)((int64_t *)SS)[(size_t)d * st + e];
                            combine128(col, 1, D, w, den, lb, nl, z, tmp);
                            if (!cplx) mpfr_set_z_2exp(C[gi * ldc + gj], z, E, MPFR_RNDN);
                            else mpfr_set_z_2exp(part ? mpc_imagref(Z[gi * ldc + gj]) : mpc_realref(Z[gi * ldc + gj]), z, E, MPFR_RNDN);
                        }
                    }
            }
        }
        mpz_clear(z); mpz_clear(tmp);
        free(XA); free(T); free(SR); free(SI); free(lb); free(col);
    }
    pf->t_gemm += wt() - ta; pf->ngemm += ng; pf->flops += fl;
    openblas_set_num_threads(obl);
    for (int q = 0; q < P->nt; q++) free(wi[q]);
    free(wi); free(OB); free(mb_); free(ub);
    return 0;
}

/* glue for the forward declarations used by the drivers above */
static int plan_pick_fwd(size_t K, unsigned t, int exact, int cplx, int w0, int ndiag,
                         void **best, int *bw, int *bs, int *bD)
{
    plan_t *P = calloc(1, sizeof(plan_t));
    if (!plan_pick(K, t, exact, cplx, w0, ndiag, P, bw, bs, bD)) { free(P); *best = NULL; return 0; }
    if (getenv("OZ1_VERBOSE"))
        fprintf(stderr, "[oz1] K=%zu t=%u exact=%d cplx=%d: plan w=%d s=%d D=%d terms=%d (diag %d) 6^%d\n",
                K, t, exact, cplx, *bw, *bs, *bD, P->nt, ndiag, P->kmax);
    *best = P; return 1;
}
static int plan_run_fwd(int cplx, void *P, int s, int w, int D, unsigned t,
                        size_t M, size_t N, size_t K,
                        const double *Ar, const double *Ai, const double *Br, const double *Bi,
                        const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                        mpfr_t *C, mpc_t *Z, size_t ldc, oz1_prof *pf)
{
    return oz1_plan_run(cplx, (const plan_t *)P, s, w, D, t, M, N, K, Ar, Ai, Br, Bi, ea, eb, C, Z, ldc, pf);
}
static void plan_free_fwd(void *P) { if (P) { plan_free((plan_t *)P); free(P); } }
