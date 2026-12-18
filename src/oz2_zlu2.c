/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz2_zlu2.c -- complex LU with partial pivoting where the panel, the U12
 * triangular solve and the trailing updates all go through the complex
 * Ozaki-II product (2M by default).  The complex counterpart of
 * src/oz2_lu2.c; see include/oz2_lu2.h for the method:
 *
 *   pivot prediction by GEPP in a low precision chosen from the observed
 *   cancellation depth; B_t = L_t U_t and L_t^{-1}, U_t^{-1} at the target
 *   precision plus that depth; L_b = B_b U_t^{-1} and U12 = L_t^{-1} A12 by
 *   complex Ozaki-II products; |l_ij| <= tau verified, else the classic
 *   panel.  Crout (left-looking) or right-looking trailing updates.
 *
 * Pivoting compares |z|^2 like src/oz2_zlu.c, so the classic paths coincide
 * with oz2_zlu() exactly.  The complex Ozaki-II driver never slices (one
 * exact CRT pass), so the graded-operand issue of the sliced real driver
 * does not arise; extra internal bits still cover the grading of the
 * triangular inverses, whose small entries would otherwise be truncated
 * against the shared row/column exponent.
 */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_complex.h"
#include "oz2_lu2.h"
#include "oz1.h"

static double now_s(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    mpfr_prec_t p;
    const oz2_opts *opts;
    const oz2_lu2_opts *lo;
    oz2_zmethod mth;
    long xt;          /* extra internal bits for the Ozaki-II width t */
    int graded;       /* graded operands: single-pass CRT in the real-embedded
                         product (see src/oz2_lu2.c env_t.graded)       */
} zenv_t;


/* ------------------------------------------ allocation-free complex kernels
 * mpc_mul / mpc_div allocate MPFR temporaries on every call, and the panel
 * kernels below also did mpc_init2 per thread for every column k.  With
 * 32 threads this was malloc-bound and very noisy (the panel time varied
 * 2-3x between runs).  These kernels use per-thread temporaries created once
 * per call: re/im of a*b are formed by mpfr_fmms/mpfr_fmma (exact products,
 * one rounding to pc+16 bits) and then added to the target, which is at
 * least as accurate as mpc_mul at pc+8 followed by mpc_sub.  Divisions become products with a reciprocal formed
 * once per pivot.  LU2_ZWS=0 restores the mpc_mul/mpc_div code. */

/* padded to two cache lines; each thread allocates its own mantissas (no
 * false sharing between threads at low precision) */
typedef struct { mpfr_t u, v; char pad[128 - 2 * sizeof(mpfr_t)]; } zws_t;

/* used for LU2_ZWS_PMIN <= p <= LU2_ZWS_PMAX bits (default 1024..9000):
 * below, mpc_mul does not allocate (MPC's Karatsuba path starts at ~23
 * limbs) and is a bit faster; above, the multiplications dominate and MPC's
 * 3-product Karatsuba beats the 4 exact products of mpfr_fmma/fmms
 * (complex Lotkin, p = 12544: fact 31.6 s -> 38.0 s on the H100 host) */
static int zws_use(mpfr_prec_t p)
{
    static int on = -1; static long pmin = 1024, pmax = 9000;
    if (on < 0) {
        const char *e = getenv("LU2_ZWS"); on = e ? atoi(e) != 0 : 1;
        const char *q = getenv("LU2_ZWS_PMIN"); if (q) pmin = atol(q);
        q = getenv("LU2_ZWS_PMAX"); if (q) pmax = atol(q);
    }
    return on && (long)p >= pmin && (long)p <= pmax;
}
static int zws_nthr(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
static int zws_tid(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
/* pin: precision of the operands, pc: precision of the targets */
static zws_t *zws_new(mpfr_prec_t pin, mpfr_prec_t pc)
{
    (void)pin;
    int nt = zws_nthr();
    zws_t *w = NULL;
    if (posix_memalign((void **)&w, 128, (size_t)nt * sizeof(zws_t))) return NULL;
#pragma omp parallel num_threads(nt)
    {
        zws_t *m = w + zws_tid();
        mpfr_init2(m->u, pc + 16); mpfr_init2(m->v, pc + 16);
    }
    return w;
}
static void zws_free(zws_t *w)
{
    int nt = zws_nthr();
#pragma omp parallel num_threads(nt)
    {
        zws_t *m = w + zws_tid();
        mpfr_clear(m->u); mpfr_clear(m->v);
    }
    free(w);
}
/* c -= a b  (sgn = -1)  or  c += a b  (sgn = +1); u, v = re/im of a b
 * rounded once (mpfr_fmms/fmma: exact products, no heap allocation) */
static inline void zws_fma(zws_t *w, mpc_ptr c, mpc_srcptr a, mpc_srcptr b, int sgn)
{
    mpfr_fmms(w->u, mpc_realref(a), mpc_realref(b), mpc_imagref(a), mpc_imagref(b), MPFR_RNDN);
    mpfr_fmma(w->v, mpc_realref(a), mpc_imagref(b), mpc_imagref(a), mpc_realref(b), MPFR_RNDN);
    if (sgn < 0) {
        mpfr_sub(mpc_realref(c), mpc_realref(c), w->u, MPFR_RNDN);
        mpfr_sub(mpc_imagref(c), mpc_imagref(c), w->v, MPFR_RNDN);
    } else {
        mpfr_add(mpc_realref(c), mpc_realref(c), w->u, MPFR_RNDN);
        mpfr_add(mpc_imagref(c), mpc_imagref(c), w->v, MPFR_RNDN);
    }
}
/* c = a b  (c may alias a or b) */
static inline void zws_mul(zws_t *w, mpc_ptr c, mpc_srcptr a, mpc_srcptr b)
{
    mpfr_fmms(w->u, mpc_realref(a), mpc_realref(b), mpc_imagref(a), mpc_imagref(b), MPFR_RNDN);
    mpfr_fmma(w->v, mpc_realref(a), mpc_imagref(b), mpc_imagref(a), mpc_realref(b), MPFR_RNDN);
    mpfr_set(mpc_realref(c), w->u, MPFR_RNDN);
    mpfr_set(mpc_imagref(c), w->v, MPFR_RNDN);
}
/* --------------------------------------------------------------- helpers */
static mpc_t *zmat_new(size_t r, size_t c, mpfr_prec_t p)
{
    size_t cnt = r * c;
    mpc_t *a = (mpc_t *)malloc((cnt ? cnt : 1) * sizeof(mpc_t));
    if (!a) return NULL;
#pragma omp parallel for schedule(static) if (cnt > 4096)
    for (long e = 0; e < (long)cnt; e++) mpc_init2(a[e], p);
    return a;
}
static void zmat_free(mpc_t *a, size_t r, size_t c)
{
    if (!a) return;
    size_t cnt = r * c;
#pragma omp parallel for schedule(static) if (cnt > 4096)
    for (long e = 0; e < (long)cnt; e++) mpc_clear(a[e]);
    free(a);
}
static void zmat_swap(size_t r, size_t c, mpc_t *d, size_t ldd, mpc_t *s, size_t lds)
{
#pragma omp parallel for schedule(static) if (r * c > 4096)
    for (long i = 0; i < (long)r; i++)
        for (size_t j = 0; j < c; j++) mpc_swap(d[(size_t)i * ldd + j], s[(size_t)i * lds + j]);
}
static void zmat_copy(size_t r, size_t c, mpc_t *d, size_t ldd, const mpc_t *s, size_t lds)
{
#pragma omp parallel for schedule(static) if (r * c > 4096)
    for (long i = 0; i < (long)r; i++)
        for (size_t j = 0; j < c; j++) mpc_set(d[(size_t)i * ldd + j], s[(size_t)i * lds + j], MPC_RNDNN);
}
static inline int zzero(mpc_srcptr z)
{ return mpfr_zero_p(mpc_realref(z)) && mpfr_zero_p(mpc_imagref(z)); }
/* binary exponent of |z| up to one bit: max of the parts' exponents */
static inline int zexp(mpc_srcptr z, long *e)
{
    int r = mpfr_regular_p(mpc_realref(z)), i = mpfr_regular_p(mpc_imagref(z));
    if (!r && !i) return 0;
    long er = r ? (long)mpfr_get_exp(mpc_realref(z)) : -(1L << 60);
    long ei = i ? (long)mpfr_get_exp(mpc_imagref(z)) : -(1L << 60);
    *e = er > ei ? er : ei;
    return 1;
}
/* |z|^2 into r (working precision of r) */
static inline void znorm2(mpfr_ptr r, mpc_srcptr z, mpfr_ptr tmp)
{
    mpfr_sqr(r, mpc_realref(z), MPFR_RNDN);
    mpfr_sqr(tmp, mpc_imagref(z), MPFR_RNDN);
    mpfr_add(r, r, tmp, MPFR_RNDN);
}

/* ------------------------------------------------------------------ GEMM */
enum { MM_SET = 0, MM_SUB = 1, MM_NEG = 2 };

/* ---------------------------------------- complex via one real product
 * C = A B is formed as the real product
 *     [ Ar  -Ai ] [ Br ]   [ Re C ]
 *     [ Ai   Ar ] [ Bi ] = [ Im C ]        (2M x 2K) (2K x N)
 * so Re/Im are summed inside one exact CRT, and the real Ozaki-II driver
 * may slice (Toom on the CPU, OZ2_GPU_SLICE_T / OZ2_NSLICE on the GPU),
 * which the complex driver cannot.  Operands are shallow copies (the
 * negated block flips only the sign field).  OZ2_ZSLICE=0 disables it.  */
static int zslice_mode(void)   /* 0 off, 1 always, 2 auto (default) */
{
    static int md = -1;
    if (md < 0) { const char *e = getenv("OZ2_ZSLICE"); md = e ? (atoi(e) ? (atoi(e) == 1 ? 1 : 2) : 0) : 2; }
    return md;
}

static int zmm_real(const zenv_t *E, size_t M, size_t N, size_t K,
                    const mpc_t *A, size_t lda, const mpc_t *B, size_t ldb,
                    mpc_t *C, size_t ldc, int mode)
{
    const size_t M2 = 2 * M, K2 = 2 * K;
    const mpfr_prec_t pc = mpfr_get_prec(mpc_realref(C[0]));
    unsigned g = E->opts->guard_bits ? E->opts->guard_bits : 16;
    unsigned tb = (unsigned)E->p + g + (unsigned)ceil(log2((double)K2)) + (unsigned)E->xt;
    /* auto: below ~2500 bits the 2M driver wins on both CPU and GPU even when
     * the real driver would slice (random n=2048: CPU p=848 21.9 vs 19.4 s,
     * p=1696 58.2 vs 49.0 s; p=3392 107.9 vs 143.5 s for the embedding).   */
    if (zslice_mode() == 2) {
        const char *s = getenv("OZ2_ZSLICE_T");
        unsigned zt = s ? (unsigned)atoi(s) : 2500u;
        if (tb < zt) return 1;
    }
    oz2_ctx *ctx = E->graded ? oz2_ctx_new_slice(K2, tb, E->opts->backend, 1)
                             : oz2_ctx_new_opts(M2, N, K2, tb, E->opts);
    /* auto: the embedding only pays when the real driver slices; a single
     * pass is the complex 2M driver's job (fewer, cheaper planes).        */
    if (ctx && zslice_mode() == 2 && ctx->nslice <= 1) {
        oz2_ctx_free(ctx);
        return 1;   /* caller falls back to the complex driver */
    }
    if (!ctx) return -4;
    mpfr_t *RA = (mpfr_t *)malloc(M2 * K2 * sizeof(mpfr_t));
    mpfr_t *RB = (mpfr_t *)malloc(K2 * N * sizeof(mpfr_t));
    mpfr_t *RC = (mpfr_t *)malloc(M2 * N * sizeof(mpfr_t));
    if (!RA || !RB || !RC) { free(RA); free(RB); free(RC); oz2_ctx_free(ctx); return -1; }
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M; i++)
        for (size_t h = 0; h < K; h++) {
            const __mpfr_struct *re = mpc_realref(A[(size_t)i * lda + h]);
            const __mpfr_struct *im = mpc_imagref(A[(size_t)i * lda + h]);
            RA[(size_t)i * K2 + h][0] = *re;
            RA[(size_t)i * K2 + K + h][0] = *im;
            RA[(size_t)i * K2 + K + h][0]._mpfr_sign = -im->_mpfr_sign;
            RA[((size_t)i + M) * K2 + h][0] = *im;
            RA[((size_t)i + M) * K2 + K + h][0] = *re;
        }
#pragma omp parallel for schedule(static)
    for (long h = 0; h < (long)K; h++)
        for (size_t j = 0; j < N; j++) {
            RB[(size_t)h * N + j][0] = *mpc_realref(B[(size_t)h * ldb + j]);
            RB[((size_t)h + K) * N + j][0] = *mpc_imagref(B[(size_t)h * ldb + j]);
        }
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)(M2 * N); e++) mpfr_init2(RC[e], pc);
    int rc = oz2_gemm_ctx(ctx, M2, N, K2, (const mpfr_t *)RA, K2, (const mpfr_t *)RB, N, RC, N, E->opts);
    oz2_ctx_free(ctx);
    if (rc == 0) {
#pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (size_t j = 0; j < N; j++) {
                mpc_ptr c = C[(size_t)i * ldc + j];
                mpfr_ptr xr = RC[(size_t)i * N + j], xi = RC[((size_t)i + M) * N + j];
                if (mode == MM_SUB) {
                    mpfr_sub(mpc_realref(c), mpc_realref(c), xr, MPFR_RNDN);
                    mpfr_sub(mpc_imagref(c), mpc_imagref(c), xi, MPFR_RNDN);
                } else if (mode == MM_NEG) {
                    mpfr_neg(mpc_realref(c), xr, MPFR_RNDN);
                    mpfr_neg(mpc_imagref(c), xi, MPFR_RNDN);
                } else {
                    mpfr_set(mpc_realref(c), xr, MPFR_RNDN);
                    mpfr_set(mpc_imagref(c), xi, MPFR_RNDN);
                }
            }
    }
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)(M2 * N); e++) mpfr_clear(RC[e]);
    free(RA); free(RB); free(RC);
    return rc;
}

static int zmm(const zenv_t *E, size_t M, size_t N, size_t K,
               const mpc_t *A, size_t lda, const mpc_t *B, size_t ldb,
               mpc_t *C, size_t ldc, int mode)
{
    if (M == 0 || N == 0) return 0;
    const mpfr_prec_t p = E->p;
    if (K == 0) {
        if (mode != MM_SUB)
            for (size_t i = 0; i < M; i++)
                for (size_t j = 0; j < N; j++) mpc_set_ui(C[i * ldc + j], 0, MPC_RNDNN);
        return 0;
    }
    if ((K < E->lo->kmin || M * N * K < 4096) && zws_use(p)) {
        zws_t *ws = zws_new(mpfr_get_prec(mpc_realref(A[0])) > mpfr_get_prec(mpc_realref(B[0]))
                            ? mpfr_get_prec(mpc_realref(A[0])) : mpfr_get_prec(mpc_realref(B[0])), p + 64);
#pragma omp parallel
        {
            zws_t *w = ws + zws_tid();
            mpc_t acc; mpc_init2(acc, p + 64);
#pragma omp for collapse(2) schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (long j = 0; j < (long)N; j++) {
                    mpc_set_ui(acc, 0, MPC_RNDNN);
                    for (size_t h = 0; h < K; h++)
                        zws_fma(w, acc, A[(size_t)i * lda + h], B[h * ldb + (size_t)j], +1);
                    mpc_ptr c = C[(size_t)i * ldc + (size_t)j];
                    if (mode == MM_SET)      mpc_set(c, acc, MPC_RNDNN);
                    else if (mode == MM_NEG) mpc_neg(c, acc, MPC_RNDNN);
                    else                     mpc_sub(c, c, acc, MPC_RNDNN);
                }
            mpc_clear(acc);
        }
        zws_free(ws);
        return 0;
    }
    if (K < E->lo->kmin || M * N * K < 4096) {
#pragma omp parallel
        {
            mpc_t acc, t;
            mpc_init2(acc, p + 64); mpc_init2(t, 2 * p + 8);
#pragma omp for collapse(2) schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (long j = 0; j < (long)N; j++) {
                    mpc_set_ui(acc, 0, MPC_RNDNN);
                    for (size_t h = 0; h < K; h++) {
                        mpc_mul(t, A[(size_t)i * lda + h], B[h * ldb + (size_t)j], MPC_RNDNN);
                        mpc_add(acc, acc, t, MPC_RNDNN);
                    }
                    mpc_ptr c = C[(size_t)i * ldc + (size_t)j];
                    if (mode == MM_SET)      mpc_set(c, acc, MPC_RNDNN);
                    else if (mode == MM_NEG) mpc_neg(c, acc, MPC_RNDNN);
                    else                     mpc_sub(c, c, acc, MPC_RNDNN);
                }
            mpc_clear(acc); mpc_clear(t);
        }
        return 0;
    }
    /* wide output: C^T = B^T A^T with shallow-copied operands (see the
     * real driver, src/oz2_lu2.c) */
    if (M * 4 <= N && !getenv("LU2_NO_TRANSPOSE")) {
        mpc_t *BT = (mpc_t *)malloc(N * K * sizeof(mpc_t));
        mpc_t *AT = (mpc_t *)malloc(K * M * sizeof(mpc_t));
        mpc_t *W = zmat_new(N, M, mpfr_get_prec(mpc_realref(C[0])));
#pragma omp parallel for schedule(static)
        for (long h = 0; h < (long)K; h++) {
            for (size_t j = 0; j < N; j++) BT[j * K + (size_t)h][0] = B[(size_t)h * ldb + j][0];
            for (size_t i = 0; i < M; i++) AT[(size_t)h * M + i][0] = A[i * lda + (size_t)h][0];
        }
        int rc = zmm(E, N, M, K, (const mpc_t *)BT, K, (const mpc_t *)AT, M, W, M, MM_SET);
        if (rc == 0) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    mpc_ptr c = C[(size_t)i * ldc + j];
                    if (mode == MM_SET)      mpc_swap(c, W[j * M + (size_t)i]);
                    else if (mode == MM_NEG) mpc_neg(c, W[j * M + (size_t)i], MPC_RNDNN);
                    else                     mpc_sub(c, c, W[j * M + (size_t)i], MPC_RNDNN);
                }
        }
        zmat_free(W, N, M);
        free(BT); free(AT);
        return rc;
    }
    if (zslice_mode() && E->lo->engine != OZ2_ENGINE_OZ1 && !(zslice_mode() == 2 && E->graded)) {
        int zr = zmm_real(E, M, N, K, A, lda, B, ldb, C, ldc, mode);
        if (zr <= 0) return zr;
    }
    unsigned g = E->opts->guard_bits ? E->opts->guard_bits : 16;
    unsigned tb = (unsigned)p + g + (unsigned)ceil(log2((double)K)) + (unsigned)E->xt;
    oz2_zctx *zc = NULL;
    if (E->lo->engine != OZ2_ENGINE_OZ1) {
        zc = oz2_zctx_new_opts(M, N, K, tb, E->opts, E->mth);
        if (!zc) return -4;
    }
    /* Ozaki-I keeps the anti-diagonals d <= s as in the real driver; the
     * graded operands here (L_b, the TRSM) carry extra bits in xt/p, which
     * is what makes the truncation safe.  OZ1_ZEXACT keeps all of them. */
    const int zexact = getenv("OZ1_ZEXACT") ? 1 : 0;
#define ZGEMM_RUN(Cp, ldcp) (zc ? oz2_zgemm_ctx(zc, M, N, K, A, lda, B, ldb, Cp, ldcp, E->opts) \
                                : oz1_zgemm(M, N, K, A, lda, B, ldb, Cp, ldcp, tb, zexact, NULL))
    int rc;
    if (mode == MM_SUB) {
        mpc_t *T = zmat_new(M, N, p);
        rc = ZGEMM_RUN(T, N);
        if (rc == 0) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++)
                    mpc_sub(C[(size_t)i * ldc + j], C[(size_t)i * ldc + j], T[(size_t)i * N + j], MPC_RNDNN);
        }
        zmat_free(T, M, N);
    } else {
        rc = ZGEMM_RUN(C, ldc);
        if (rc == 0 && mode == MM_NEG) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) mpc_neg(C[(size_t)i * ldc + j], C[(size_t)i * ldc + j], MPC_RNDNN);
        }
    }
    if (zc) oz2_zctx_free(zc);
#undef ZGEMM_RUN
    return rc;
}

/* ------------------------------------------------ b x b factor + inverses */
/* Li <- inverse of the unit lower triangle of L, column by column */
static void zinv_lower(size_t n, const mpc_t *L, size_t ldl, mpc_t *Li, size_t ldi, mpfr_prec_t p)
{
    if (zws_use(p)) {
        zws_t *ws = zws_new(mpfr_get_prec(mpc_realref(L[0])) > p ? mpfr_get_prec(mpc_realref(L[0])) : p, p + 64);
#pragma omp parallel
        {
            zws_t *w = ws + zws_tid();
            mpc_t acc; mpc_init2(acc, p + 64);
#pragma omp for schedule(dynamic, 1)
            for (long jj = 0; jj < (long)n; jj++) {
                size_t j = (size_t)jj;
                for (size_t i = 0; i < j; i++) mpc_set_ui(Li[i * ldi + j], 0, MPC_RNDNN);
                mpc_set_ui(Li[j * ldi + j], 1, MPC_RNDNN);
                for (size_t i = j + 1; i < n; i++) {
                    mpc_neg(acc, L[i * ldl + j], MPC_RNDNN);
                    for (size_t k = j + 1; k < i; k++)
                        zws_fma(w, acc, L[i * ldl + k], Li[k * ldi + j], -1);
                    mpc_set(Li[i * ldi + j], acc, MPC_RNDNN);
                }
            }
            mpc_clear(acc);
        }
        zws_free(ws);
        return;
    }
#pragma omp parallel
    {
        mpc_t acc, t; mpc_init2(acc, p + 64); mpc_init2(t, 2 * p + 8);
#pragma omp for schedule(dynamic, 1)
        for (long jj = 0; jj < (long)n; jj++) {
            size_t j = (size_t)jj;
            for (size_t i = 0; i < j; i++) mpc_set_ui(Li[i * ldi + j], 0, MPC_RNDNN);
            mpc_set_ui(Li[j * ldi + j], 1, MPC_RNDNN);
            for (size_t i = j + 1; i < n; i++) {
                mpc_neg(acc, L[i * ldl + j], MPC_RNDNN);
                for (size_t k = j + 1; k < i; k++) {
                    mpc_mul(t, L[i * ldl + k], Li[k * ldi + j], MPC_RNDNN);
                    mpc_sub(acc, acc, t, MPC_RNDNN);
                }
                mpc_set(Li[i * ldi + j], acc, MPC_RNDNN);
            }
        }
        mpc_clear(acc); mpc_clear(t);
    }
}

/* unpivoted LU of T in place, plus Li = L^{-1} and Ui = U^{-1} */
static int zlu_inv(size_t n, mpc_t *T, size_t ldt, mpc_t *Li, size_t ldl,
                   mpc_t *Ui, size_t ldu, mpfr_prec_t p)
{
    if (zws_use(p)) {
        zws_t *ws = zws_new(p, p);
        mpc_t rk; mpc_init2(rk, p + 32);
        int rc = 0;
        for (size_t k = 0; k < n && !rc; k++) {
            if (zzero(T[k * ldt + k])) { rc = -1; break; }
            mpc_ui_div(rk, 1, T[k * ldt + k], MPC_RNDNN);
#pragma omp parallel
            {
                zws_t *w = ws + zws_tid();
#pragma omp for schedule(static)
                for (long ii = (long)k + 1; ii < (long)n; ii++) {
                    size_t i = (size_t)ii;
                    zws_mul(w, T[i * ldt + k], T[i * ldt + k], rk);
                    for (size_t j = k + 1; j < n; j++)
                        zws_fma(w, T[i * ldt + j], T[i * ldt + k], T[k * ldt + j], -1);
                }
            }
        }
        mpc_clear(rk);
        if (rc) { zws_free(ws); return rc; }
        zinv_lower(n, T, ldt, Li, ldl, p);
        /* Ui: diagonal reciprocals first (shared by all columns) */
        mpc_t *dinv = zmat_new(n, 1, p + 32);
#pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)n; i++) mpc_ui_div(dinv[i], 1, T[(size_t)i * ldt + (size_t)i], MPC_RNDNN);
        zws_t *ws2 = zws_new(p + 64 > p + 32 ? p + 64 : p + 32, p + 64);
#pragma omp parallel
        {
            zws_t *w = ws2 + zws_tid();
            mpc_t acc; mpc_init2(acc, p + 64);
#pragma omp for schedule(dynamic, 1)
            for (long jj = 0; jj < (long)n; jj++) {
                size_t j = (size_t)jj;
                for (size_t i = j + 1; i < n; i++) mpc_set_ui(Ui[i * ldu + j], 0, MPC_RNDNN);
                mpc_set(Ui[j * ldu + j], dinv[j], MPC_RNDNN);
                for (long ii = (long)j - 1; ii >= 0; ii--) {
                    size_t i = (size_t)ii;
                    mpc_set_ui(acc, 0, MPC_RNDNN);
                    for (size_t k = i + 1; k <= j; k++)
                        zws_fma(w, acc, T[i * ldt + k], Ui[k * ldu + j], +1);
                    zws_mul(w, acc, acc, dinv[i]);
                    mpc_neg(Ui[i * ldu + j], acc, MPC_RNDNN);
                }
            }
            mpc_clear(acc);
        }
        zws_free(ws2);
        zmat_free(dinv, n, 1);
        zws_free(ws);
        return 0;
    }
    for (size_t k = 0; k < n; k++) {
        if (zzero(T[k * ldt + k])) return -1;
#pragma omp parallel
        {
            mpc_t t; mpc_init2(t, p + 8);
#pragma omp for schedule(static)
            for (long ii = (long)k + 1; ii < (long)n; ii++) {
                size_t i = (size_t)ii;
                mpc_div(T[i * ldt + k], T[i * ldt + k], T[k * ldt + k], MPC_RNDNN);
                for (size_t j = k + 1; j < n; j++) {
                    mpc_mul(t, T[i * ldt + k], T[k * ldt + j], MPC_RNDNN);
                    mpc_sub(T[i * ldt + j], T[i * ldt + j], t, MPC_RNDNN);
                }
            }
            mpc_clear(t);
        }
    }
    zinv_lower(n, T, ldt, Li, ldl, p);
#pragma omp parallel
    {
        mpc_t acc, t; mpc_init2(acc, p + 64); mpc_init2(t, 2 * p + 8);
#pragma omp for schedule(dynamic, 1)
        for (long jj = 0; jj < (long)n; jj++) {
            size_t j = (size_t)jj;
            for (size_t i = j + 1; i < n; i++) mpc_set_ui(Ui[i * ldu + j], 0, MPC_RNDNN);
            mpc_ui_div(Ui[j * ldu + j], 1, T[j * ldt + j], MPC_RNDNN);
            for (long ii = (long)j - 1; ii >= 0; ii--) {
                size_t i = (size_t)ii;
                mpc_set_ui(acc, 0, MPC_RNDNN);
                for (size_t k = i + 1; k <= j; k++) {
                    mpc_mul(t, T[i * ldt + k], Ui[k * ldu + j], MPC_RNDNN);
                    mpc_add(acc, acc, t, MPC_RNDNN);
                }
                mpc_div(acc, acc, T[i * ldt + i], MPC_RNDNN);
                mpc_neg(Ui[i * ldu + j], acc, MPC_RNDNN);
            }
        }
        mpc_clear(acc); mpc_clear(t);
    }
    return 0;
}

/* ------------------------------------------- low-precision pivot prediction */
static int zgepp_lo(size_t m, size_t b, const mpc_t *B, size_t ldb,
                    mpfr_prec_t plo, int *piv, long *depth)
{
    mpc_t *W = zmat_new(m, b, plo);
    if (!W) return -2;
    zmat_copy(m, b, W, b, B, ldb);
    long *emax = (long *)malloc(b * sizeof(long));
    for (size_t j = 0; j < b; j++) {
        int any = 0; long e = 0, ej;
        for (size_t i = 0; i < m; i++)
            if (zexp(B[i * ldb + j], &ej) && (!any || ej > e)) { e = ej; any = 1; }
        emax[j] = e;
    }
    mpfr_t best, cur, tmp;
    mpfr_init2(best, plo + 8); mpfr_init2(cur, plo + 8); mpfr_init2(tmp, plo + 8);
    zws_t *ws = zws_use(plo) ? zws_new(plo, plo) : NULL;
    mpc_t rk; mpc_init2(rk, plo + 32);
    long dmax = 0;
    int rc = 0;
    size_t kend = b < m ? b : m;
    for (size_t k = 0; k < kend; k++) {
        size_t pr = k;
        znorm2(best, W[k * b + k], tmp);
        for (size_t i = k + 1; i < m; i++) {
            znorm2(cur, W[i * b + k], tmp);
            if (mpfr_cmp(cur, best) > 0) { mpfr_swap(best, cur); pr = i; }
        }
        piv[k] = (int)pr;
        if (pr != k)
            for (size_t j = 0; j < b; j++) mpc_swap(W[k * b + j], W[pr * b + j]);
        long ep;
        if (!zexp(W[k * b + k], &ep)) { rc = -1; break; }
        if (emax[k] - ep > dmax) dmax = emax[k] - ep;
        if (ws) {
            mpc_ui_div(rk, 1, W[k * b + k], MPC_RNDNN);
#pragma omp parallel
            {
                zws_t *w = ws + zws_tid();
#pragma omp for schedule(static)
                for (long ii = (long)k + 1; ii < (long)m; ii++) {
                    size_t i = (size_t)ii;
                    zws_mul(w, W[i * b + k], W[i * b + k], rk);
                    for (size_t j = k + 1; j < b; j++)
                        zws_fma(w, W[i * b + j], W[i * b + k], W[k * b + j], -1);
                }
            }
            continue;
        }
#pragma omp parallel
        {
            mpc_t t; mpc_init2(t, plo + 8);
#pragma omp for schedule(static)
            for (long ii = (long)k + 1; ii < (long)m; ii++) {
                size_t i = (size_t)ii;
                mpc_div(W[i * b + k], W[i * b + k], W[k * b + k], MPC_RNDNN);
                for (size_t j = k + 1; j < b; j++) {
                    mpc_mul(t, W[i * b + k], W[k * b + j], MPC_RNDNN);
                    mpc_sub(W[i * b + j], W[i * b + j], t, MPC_RNDNN);
                }
            }
            mpc_clear(t);
        }
    }
    mpfr_clear(best); mpfr_clear(cur); mpfr_clear(tmp);
    mpc_clear(rk);
    if (ws) zws_free(ws);
    *depth = dmax;
    free(emax);
    zmat_free(W, m, b);
    return rc;
}

/* binary64 version of zgepp_lo(), |z|^2 pivoting, columns scaled by
 * 2^-emax_j (see gepp_d() in src/oz2_lu2.c) */
static int zgepp_d(size_t m, size_t b, const mpc_t *B, size_t ldb, int *piv, long *depth)
{
    double *W = (double *)malloc(2 * m * b * sizeof(double));
    long *emax = (long *)malloc(b * sizeof(long));
    if (!W || !emax) { free(W); free(emax); return -2; }
    for (size_t j = 0; j < b; j++) {
        int any = 0; long e = 0, ej;
        for (size_t i = 0; i < m; i++)
            if (zexp(B[i * ldb + j], &ej) && (!any || ej > e)) { e = ej; any = 1; }
        emax[j] = e;
    }
#pragma omp parallel for schedule(static)
    for (long ii = 0; ii < (long)m; ii++)
        for (size_t j = 0; j < b; j++) {
            for (int c = 0; c < 2; c++) {
                mpfr_srcptr x = c ? mpc_imagref(B[(size_t)ii * ldb + j]) : mpc_realref(B[(size_t)ii * ldb + j]);
                long ex; double d = mpfr_get_d_2exp(&ex, x, MPFR_RNDN);
                long sh = ex - emax[j]; if (sh < -1100) sh = -1100;
                W[2 * ((size_t)ii * b + j) + c] = (d == 0.0) ? 0.0 : ldexp(d, (int)sh);
            }
        }
    long dmax = 0; int rc = 0;
    size_t kend = b < m ? b : m;
    for (size_t k = 0; k < kend; k++) {
        size_t pr = k;
        double best = W[2*(k*b+k)] * W[2*(k*b+k)] + W[2*(k*b+k)+1] * W[2*(k*b+k)+1];
        for (size_t i = k + 1; i < m; i++) {
            double c = W[2*(i*b+k)] * W[2*(i*b+k)] + W[2*(i*b+k)+1] * W[2*(i*b+k)+1];
            if (c > best) { best = c; pr = i; }
        }
        piv[k] = (int)pr;
        if (pr != k)
            for (size_t j = 0; j < 2 * b; j++) { double t = W[2*k*b + j]; W[2*k*b + j] = W[2*pr*b + j]; W[2*pr*b + j] = t; }
        if (best == 0.0) { rc = -1; break; }
        double pr_ = W[2*(k*b+k)], pi_ = W[2*(k*b+k)+1];
        int er, ei; frexp(pr_, &er); frexp(pi_, &ei);
        int ep = (pr_ == 0.0) ? ei : (pi_ == 0.0) ? er : (er > ei ? er : ei);
        if (-(long)ep > dmax) dmax = -(long)ep;
#pragma omp parallel for schedule(static) if (m - k > 256)
        for (long ii = (long)k + 1; ii < (long)m; ii++) {
            double *wi = W + 2 * (size_t)ii * b, *wk = W + 2 * k * b;
            double ar = wi[2*k], ai = wi[2*k+1];
            double lr = (ar * pr_ + ai * pi_) / best, li = (ai * pr_ - ar * pi_) / best;
            wi[2*k] = lr; wi[2*k+1] = li;
            for (size_t j = k + 1; j < b; j++) {
                double ur = wk[2*j], ui = wk[2*j+1];
                wi[2*j]   -= lr * ur - li * ui;
                wi[2*j+1] -= lr * ui + li * ur;
            }
        }
    }
    *depth = dmax;
    free(W); free(emax);
    return rc;
}

/* 1 if some |x| > tau over the block (strict lower part if asked) */
static int zblock_exceeds(size_t r, size_t c, const mpc_t *X, size_t ldx, int strict_lower,
                          double tau, double *maxl)
{
    int bad = 0; double mx = 0.0;
#pragma omp parallel reduction(|:bad) reduction(max:mx)
    {
        mpfr_t nr; mpfr_init2(nr, 64);
#pragma omp for schedule(static)
        for (long ii = 0; ii < (long)r; ii++) {
            size_t i = (size_t)ii;
            size_t jend = strict_lower ? (i < c ? i : c) : c;
            for (size_t j = 0; j < jend; j++) {
                mpc_norm(nr, X[i * ldx + j], MPFR_RNDU);
                double v = sqrt(mpfr_get_d(nr, MPFR_RNDU));
                if (v > tau) bad = 1;
                if (v > mx) mx = v;
            }
        }
        mpfr_clear(nr);
    }
    if (mx > *maxl) *maxl = mx;
    return bad;
}

static long zrow_spread(size_t r, size_t c, const mpc_t *X, size_t ldx)
{
    long sp = 0;
#pragma omp parallel for schedule(static) reduction(max:sp)
    for (long ii = 0; ii < (long)r; ii++) {
        long lo = 0, hi = 0, e; int any = 0;
        for (size_t j = 0; j < c; j++) {
            if (!zexp(X[(size_t)ii * ldx + j], &e)) continue;
            if (!any) { lo = hi = e; any = 1; }
            else { if (e < lo) lo = e; if (e > hi) hi = e; }
        }
        if (hi - lo > sp) sp = hi - lo;
    }
    return sp;
}

/* LU2_XTSTAT=1: statistics of the extra bits xt given to products with
 * graded operands (L_t^{-1}, L_b), printed at the end of oz2_zlu2.       */
static long xt_max, xt_sum, xt_cnt;
static long xt_note(long xt)
{
#pragma omp critical(zlu2_xtstat)
    { if (xt > xt_max) xt_max = xt; xt_sum += xt; xt_cnt++; }
    return xt;
}

/* ----------------------------------------------------- classic panel code */
/* identical to the panel of src/oz2_zlu.c, plus laswp on the other columns */
static int zpanel_classic(size_t n, mpc_t *A, size_t lda, int *ipiv,
                          size_t k0, size_t r0, mpfr_prec_t prec)
{
    mpfr_t best, cur, tmp;
    mpfr_init2(best, prec + 8); mpfr_init2(cur, prec + 8); mpfr_init2(tmp, prec + 8);
    int rc = 0;
    for (size_t k = k0; k < r0; k++) {
        size_t piv = k;
        znorm2(best, A[k * lda + k], tmp);
        for (size_t i = k + 1; i < n; i++) {
            znorm2(cur, A[i * lda + k], tmp);
            if (mpfr_cmp(cur, best) > 0) { mpfr_set(best, cur, MPFR_RNDN); piv = i; }
        }
        ipiv[k] = (int)piv;
        if (piv != k)
            for (size_t j = k0; j < r0; j++) mpc_swap(A[k * lda + j], A[piv * lda + j]);
        if (zzero(A[k * lda + k])) { rc = -1; break; }
        if (k < n - 1) {
#pragma omp parallel for schedule(static)
            for (long ii = (long)(k + 1); ii < (long)n; ii++)
                mpc_div(A[(size_t)ii * lda + k], A[(size_t)ii * lda + k], A[k * lda + k], MPC_RNDNN);
        }
        if (k + 1 < r0) {
#pragma omp parallel
            {
                mpc_t tt; mpc_init2(tt, prec + 8);
#pragma omp for schedule(static)
                for (long ii = (long)(k + 1); ii < (long)n; ii++) {
                    size_t i = (size_t)ii;
                    for (size_t j = k + 1; j < r0; j++) {
                        mpc_mul(tt, A[i * lda + k], A[k * lda + j], MPC_RNDNN);
                        mpc_sub(A[i * lda + j], A[i * lda + j], tt, MPC_RNDNN);
                    }
                }
                mpc_clear(tt);
            }
        }
    }
    mpfr_clear(best); mpfr_clear(cur); mpfr_clear(tmp);
    if (rc) return rc;
    for (size_t k = k0; k < r0; k++) {
        size_t piv = (size_t)ipiv[k];
        if (piv == k) continue;
        for (size_t j = 0; j < k0; j++) mpc_swap(A[k * lda + j], A[piv * lda + j]);
        for (size_t j = r0; j < n; j++) mpc_swap(A[k * lda + j], A[piv * lda + j]);
    }
    return 0;
}

/* ------------------------------------------------- predicted-pivot panel */
static int zpanel_pred(const zenv_t *E, size_t n, mpc_t *A, size_t lda, int *ipiv,
                       size_t k0, size_t kb, mpc_t **Li_out, oz2_lu2_stats *st)
{
    const mpfr_prec_t p = E->p;
    const size_t m = n - k0, r0 = k0 + kb;
    mpc_t *B = A + k0 * lda + k0;
    int *piv = (int *)malloc(kb * sizeof(int));
    double t0 = now_s();

    mpfr_prec_t plo = E->lo->plo ? E->lo->plo : 128;
    if (st->plo_last > plo) plo = st->plo_last;
    long depth = 0;
    int ok = 0;
    if (!E->lo->plo && st->plo_last <= 53 && !getenv("LU2_NO_DPRED")) {
        long dmarg = getenv("LU2_DMARGIN") ? atol(getenv("LU2_DMARGIN")) : 20;
        int rc = zgepp_d(m, kb, B, lda, piv, &depth);
        if (rc == 0 && depth + dmarg <= 53) { ok = 1; plo = 53; }
        else st->nretry++;
    }
    for (; !ok;) {
        if (plo >= p) break;
        int rc = zgepp_lo(m, kb, B, lda, plo, piv, &depth);
        if (rc == 0 && depth + (long)E->lo->plo_margin <= (long)plo) { ok = 1; break; }
        mpfr_prec_t need = (mpfr_prec_t)(depth + 2 * (long)E->lo->plo_margin);
        mpfr_prec_t np = 2 * plo > need ? 2 * plo : need;
        plo = (np + 63) / 64 * 64;
        st->nretry++;
    }
    st->t_pred += now_s() - t0;
    if (!ok) { free(piv); return 1; }
    if ((unsigned)plo > st->plo_max) st->plo_max = (unsigned)plo;
    st->plo_last = (unsigned)plo;
    long xb = E->lo->xbits < 0 ? depth + 32 : E->lo->xbits;
    zenv_t E2 = *E;
    E2.p = p + (mpfr_prec_t)xb;

    t0 = now_s();
    mpc_t *Bsave = zmat_new(m, kb, p);
    zmat_copy(m, kb, Bsave, kb, B, lda);
    for (size_t k = 0; k < kb; k++) {
        size_t a = k0 + k, c = k0 + (size_t)piv[k];
        ipiv[a] = (int)c;
        if (a != c)
            for (size_t j = 0; j < n; j++) mpc_swap(A[a * lda + j], A[c * lda + j]);
    }
    st->t_laswp += now_s() - t0;

    t0 = now_s();
    mpc_t *Li = zmat_new(kb, kb, E2.p), *Ui = zmat_new(kb, kb, E2.p);
    mpc_t *T2 = zmat_new(kb, kb, E2.p);
    zmat_copy(kb, kb, T2, kb, B, lda);
    int rc = zlu_inv(kb, T2, kb, Li, kb, Ui, kb, E2.p);
    double maxl = 0.0;
    int bad = (rc != 0);
    if (!bad) bad = zblock_exceeds(kb, kb, T2, kb, 1, E->lo->tau, &maxl);
    if (!bad) zmat_copy(kb, kb, B, lda, T2, kb);
    zmat_free(T2, kb, kb);
    st->t_fact += now_s() - t0;

    t0 = now_s();
    if (!bad && m > kb) {
        mpc_t *W = zmat_new(m - kb, kb, p);
        zenv_t E3 = E2; E3.graded = getenv("LU2_LB_EXACT") ? 1 : 0;
        rc = zmm(&E3, m - kb, kb, kb, A + r0 * lda + k0, lda, Ui, kb, W, kb, MM_SET);
        if (rc) {
            zmat_free(W, m - kb, kb); zmat_free(Li, kb, kb); zmat_free(Ui, kb, kb);
            zmat_free(Bsave, m, kb); free(piv);
            return rc;
        }
        bad = zblock_exceeds(m - kb, kb, W, kb, 0, E->lo->tau, &maxl);
        if (!bad) zmat_swap(m - kb, kb, A + r0 * lda + k0, lda, W, kb);
        zmat_free(W, m - kb, kb);
    }
    st->t_lb += now_s() - t0;

    if (bad) {
        t0 = now_s();
        for (long k = (long)kb - 1; k >= 0; k--) {
            size_t a = k0 + (size_t)k, c = (size_t)ipiv[a];
            if (a != c)
                for (size_t j = 0; j < n; j++) mpc_swap(A[a * lda + j], A[c * lda + j]);
        }
        zmat_copy(m, kb, B, lda, Bsave, kb);
        st->t_laswp += now_s() - t0;
        if (E->lo->verbose)
            fprintf(stderr, "  [zlu2] k0=%zu prediction rejected (plo=%ld, max|l|=%.3g)\n",
                    k0, (long)plo, maxl);
        zmat_free(Li, kb, kb);
        if (st->plo_last < 2 * (unsigned)plo) st->plo_last = 2 * (unsigned)plo < 128 ? 128 : 2 * (unsigned)plo;
        rc = 1;
    } else {
        if (maxl > st->maxl) st->maxl = maxl;
        *Li_out = Li;
        rc = 0;
    }
    zmat_free(Ui, kb, kb);
    zmat_free(Bsave, m, kb);
    free(piv);
    return rc;
}

static void ztrsm_classic_cols(mpc_t *A, size_t lda, size_t k0, size_t r0,
                               size_t c0, size_t c1, mpfr_prec_t prec)
{
    for (size_t k = k0; k + 1 < r0; k++) {
#pragma omp parallel
        {
            mpc_t tt; mpc_init2(tt, prec + 8);
#pragma omp for schedule(static)
            for (long ii = (long)(k + 1); ii < (long)r0; ii++) {
                size_t i = (size_t)ii;
                for (size_t j = c0; j < c1; j++) {
                    mpc_mul(tt, A[i * lda + k], A[k * lda + j], MPC_RNDNN);
                    mpc_sub(A[i * lda + j], A[i * lda + j], tt, MPC_RNDNN);
                }
            }
            mpc_clear(tt);
        }
    }
}

/* block row [k0,k0+kb) over the columns [c0,c1): X = L_t^{-1} X */
static int ztrsm_rows(const zenv_t *E, mpc_t *A, size_t lda, size_t k0, size_t kb,
                      size_t c0, size_t c1, mpc_t **Lip, oz2_lu2_stats *st)
{
    if (c1 <= c0) return 0;
    int rc = 0;
    double t0 = now_s();
    if (E->lo->trsm == OZ2_TRSM_INV) {
        if (!*Lip) {
            *Lip = zmat_new(kb, kb, E->p);
            zinv_lower(kb, A + k0 * lda + k0, lda, *Lip, kb, E->p);
        }
        zenv_t Eg = *E;
        Eg.xt = xt_note(zrow_spread(kb, kb, *Lip, kb) + 16);
        if (getenv("LU2_TRSM_EXACT")) Eg.graded = 1;
        mpc_t *W = zmat_new(kb, c1 - c0, E->p);
        rc = zmm(&Eg, kb, c1 - c0, kb, *Lip, kb, A + k0 * lda + c0, lda, W, c1 - c0, MM_SET);
        if (rc == 0) zmat_swap(kb, c1 - c0, A + k0 * lda + c0, lda, W, c1 - c0);
        zmat_free(W, kb, c1 - c0);
    } else {
        ztrsm_classic_cols(A, lda, k0, k0 + kb, c0, c1, E->p);
    }
    st->t_trsm += now_s() - t0;
    return rc;
}

static int zdo_panel(const zenv_t *E, size_t n, mpc_t *A, size_t lda, int *ipiv,
                     size_t k0, size_t kb, mpc_t **Li, oz2_lu2_stats *st)
{
    int rc;
    st->npanel++;
    if (E->lo->panel == OZ2_PANEL_PRED && kb > 1) {
        rc = zpanel_pred(E, n, A, lda, ipiv, k0, kb, Li, st);
        if (rc <= 0) return rc;
        st->nfallback++;
    }
    double t0 = now_s();
    rc = zpanel_classic(n, A, lda, ipiv, k0, k0 + kb, E->p);
    st->t_panel_classic += now_s() - t0;
    return rc;
}

static int zlu2_crout(const zenv_t *E, size_t n, mpc_t *A, size_t lda, int *ipiv,
                      size_t b, oz2_lu2_stats *st)
{
    int rc;
    double t0;
    for (size_t k0 = 0; k0 < n; k0 += b) {
        size_t kb = (k0 + b <= n) ? b : (n - k0), r0 = k0 + kb;
        mpc_t *Li = NULL;
        if (k0 > 0) {
            t0 = now_s();
            rc = zmm(E, n - k0, kb, k0, A + k0 * lda, lda, A + k0, lda, A + k0 * lda + k0, lda, MM_SUB);
            st->t_schur += now_s() - t0;
            if (rc) return rc;
        }
        if ((rc = zdo_panel(E, n, A, lda, ipiv, k0, kb, &Li, st))) return rc;
        if (r0 < n) {
            if (k0 > 0) {
                t0 = now_s();
                rc = zmm(E, kb, n - r0, k0, A + k0 * lda, lda, A + r0, lda, A + k0 * lda + r0, lda, MM_SUB);
                st->t_schur += now_s() - t0;
                if (rc) return rc;
            }
            if ((rc = ztrsm_rows(E, A, lda, k0, kb, r0, n, &Li, st))) return rc;
        }
        if (Li) zmat_free(Li, kb, kb);
    }
    return 0;
}

/* two-level right-looking form, as lu2_right() in src/oz2_lu2.c */
/* outer block inverse composed from the inner L_s^{-1}; see outer_inverse()
 * in src/oz2_lu2.c */
static int zouter_inverse(const zenv_t *E, mpc_t *A, size_t lda, size_t K0, size_t Bw,
                          size_t b, size_t ns, mpc_t **Lis, const size_t *kbs, mpc_t *LB)
{
    int rc = 0;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)Bw; i++)
        for (size_t j = 0; j < Bw; j++) mpc_set_ui(LB[(size_t)i * Bw + j], 0, MPC_RNDNN);
    for (size_t s = 0; s < ns && rc == 0; s++) {
        size_t k0 = K0 + s * b, kb = kbs[s], off = s * b;
        if (!Lis[s]) {
            Lis[s] = zmat_new(kb, kb, E->p);
            zinv_lower(kb, A + k0 * lda + k0, lda, Lis[s], kb, E->p);
        }
        zmat_copy(kb, kb, LB + off * Bw + off, Bw, Lis[s], kb);
        if (s == 0) continue;
        zenv_t Eg = *E;
        Eg.graded = 1;   /* as the real driver's outer inverse */
        Eg.xt = xt_note(zrow_spread(off, off, LB, Bw) + 16);
        mpc_t *W = zmat_new(kb, off, E->p);
        rc = zmm(&Eg, kb, off, off, A + k0 * lda + K0, lda, LB, Bw, W, off, MM_SET);
        Eg.xt = xt_note(zrow_spread(kb, kb, Lis[s], kb) + 16);
        if (rc == 0) rc = zmm(&Eg, kb, off, kb, Lis[s], kb, W, off, LB + off * Bw, Bw, MM_NEG);
        zmat_free(W, kb, off);
    }
    return rc;
}

static int zlu2_right(const zenv_t *E, size_t n, mpc_t *A, size_t lda, int *ipiv,
                      size_t b, size_t B, oz2_lu2_stats *st)
{
    int rc = 0;
    double t0;
    size_t nsmax = (B + b - 1) / b;
    mpc_t **Lis = (mpc_t **)calloc(nsmax, sizeof(mpc_t *));
    size_t *kbs = (size_t *)calloc(nsmax, sizeof(size_t));
    for (size_t K0 = 0; K0 < n && rc == 0; K0 += B) {
        size_t Bw = (K0 + B <= n) ? B : (n - K0), R1 = K0 + Bw;
        size_t ns = (Bw + b - 1) / b;
        for (size_t s = 0; s < ns && rc == 0; s++) {
            size_t k0 = K0 + s * b, kb = (k0 + b <= R1) ? b : (R1 - k0), r0 = k0 + kb;
            kbs[s] = kb;
            if ((rc = zdo_panel(E, n, A, lda, ipiv, k0, kb, &Lis[s], st))) break;
            if (r0 < R1) {
                if ((rc = ztrsm_rows(E, A, lda, k0, kb, r0, R1, &Lis[s], st))) break;
                t0 = now_s();
                rc = zmm(E, n - r0, R1 - r0, kb, A + r0 * lda + k0, lda, A + k0 * lda + r0, lda,
                         A + r0 * lda + r0, lda, MM_SUB);
                st->t_schur += now_s() - t0;
            }
        }
        if (rc == 0 && R1 < n && ns > 1 && getenv("LU2_OUTER_INV") && atoi(getenv("LU2_OUTER_INV"))) {
            t0 = now_s();
            mpc_t *LB = zmat_new(Bw, Bw, E->p);
            rc = zouter_inverse(E, A, lda, K0, Bw, b, ns, Lis, kbs, LB);
            if (rc == 0) {
                zenv_t Eg = *E;
                Eg.xt = xt_note(zrow_spread(Bw, Bw, LB, Bw) + 16);
                mpc_t *W = zmat_new(Bw, n - R1, E->p);
                rc = zmm(&Eg, Bw, n - R1, Bw, LB, Bw, A + K0 * lda + R1, lda, W, n - R1, MM_SET);
                if (rc == 0) zmat_swap(Bw, n - R1, A + K0 * lda + R1, lda, W, n - R1);
                zmat_free(W, Bw, n - R1);
            }
            zmat_free(LB, Bw, Bw);
            st->t_trsm += now_s() - t0;
            if (rc == 0) {
                t0 = now_s();
                rc = zmm(E, n - R1, n - R1, Bw, A + R1 * lda + K0, lda, A + K0 * lda + R1, lda,
                         A + R1 * lda + R1, lda, MM_SUB);
                st->t_schur += now_s() - t0;
            }
        } else if (rc == 0 && R1 < n) {
            for (size_t s = 0; s < ns && rc == 0; s++) {
                size_t k0 = K0 + s * b, kb = kbs[s];
                if (s > 0) {
                    t0 = now_s();
                    rc = zmm(E, kb, n - R1, k0 - K0, A + k0 * lda + K0, lda, A + K0 * lda + R1, lda,
                             A + k0 * lda + R1, lda, MM_SUB);
                    st->t_trsm += now_s() - t0;
                    if (rc) break;
                }
                rc = ztrsm_rows(E, A, lda, k0, kb, R1, n, &Lis[s], st);
            }
            if (rc == 0) {
                t0 = now_s();
                rc = zmm(E, n - R1, n - R1, Bw, A + R1 * lda + K0, lda, A + K0 * lda + R1, lda,
                         A + R1 * lda + R1, lda, MM_SUB);
                st->t_schur += now_s() - t0;
            }
        }
        for (size_t s = 0; s < ns; s++) { if (Lis[s]) zmat_free(Lis[s], kbs[s], kbs[s]); Lis[s] = NULL; }
    }
    free(Lis); free(kbs);
    return rc;
}

/* ------------------------------------------------------------------ driver */
int oz2_zlu2(size_t n, mpc_t *A, size_t lda, int *ipiv, size_t b, oz2_zmethod mth,
             const oz2_opts *opts, const oz2_lu2_opts *lo, oz2_lu2_stats *st)
{
    oz2_opts def; oz2_lu2_opts ldef; oz2_lu2_stats sdef;
    if (!opts) { oz2_opts_default(&def); def.backend = OZ2_FP64; opts = &def; }
    if (!lo) { oz2_lu2_opts_default(&ldef); lo = &ldef; }
    if (!st) st = &sdef;
    memset(st, 0, sizeof *st);
    if (b == 0 || b > n) b = n;
    zenv_t E = { mpfr_get_prec(mpc_realref(A[0])), opts, lo, mth, 0, 0 };
    double tstart = now_s();
    int rc;
    xt_max = xt_sum = xt_cnt = 0;
    if (lo->form == OZ2_FORM_CROUT) {
        rc = zlu2_crout(&E, n, A, lda, ipiv, b, st);
    } else {
        size_t B = lo->nb_outer > b ? (lo->nb_outer + b - 1) / b * b : b;
        rc = zlu2_right(&E, n, A, lda, ipiv, b, B, st);
    }
    st->t_total = now_s() - tstart;
    if (getenv("LU2_XTSTAT"))
        fprintf(stderr, "  [zlu2] graded products: %ld, extra bits xt max %ld mean %.1f "
                "(target p = %ld)\n", xt_cnt, xt_max, xt_cnt ? (double)xt_sum / xt_cnt : 0.0,
                (long)E.p);
    xt_max = xt_sum = xt_cnt = 0;
    return rc;
}
