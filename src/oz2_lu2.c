/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz2_lu2.c -- blocked LU with partial pivoting in which the panel and the
 * U12 triangular solve are also mapped onto Ozaki-II products.  See
 * include/oz2_lu2.h for the method.  The classic code paths are kept
 * verbatim (copied from src/oz2_lu.c) so that switching one mode flag
 * isolates one change.
 */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpfr.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_lu2.h"
#include "oz1.h"

static double now_s(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void oz2_lu2_opts_default(oz2_lu2_opts *o)
{
    memset(o, 0, sizeof *o);
    o->panel = OZ2_PANEL_PRED;
    o->trsm = OZ2_TRSM_INV;
    o->leaf = 256;   /* b <= leaf: B_t and its inverses in plain MPFR */
    o->plo = 0;
    o->plo_margin = 128;  /* the garbage floor of an under-resolved run sits ~70 bits above 2^-plo */
    o->tau = 1.0 + ldexp(1.0, -20);
    o->kmin = 8;
    o->xbits = -1;
    o->form = OZ2_FORM_RIGHT;
    o->nb_outer = 0;
}

/* ------------------------------------------------------------ environment */
typedef struct {
    mpfr_prec_t p;
    const oz2_opts *opts;
    const oz2_lu2_opts *lo;
    long xt;      /* extra internal bits for the Ozaki-II width t          */
    int graded;   /* operands are graded (triangular inverses, L/U blocks):
                     slicing truncates relative to K*rowmax*colmax, which
                     destroys the small entries of a graded product, so
                     use the exact single-pass CRT (nslice = 1)            */
    int noscale;  /* set inside the scaled Schur product (no re-scaling)   */
} env_t;

static mpfr_t *mat_new(size_t r, size_t c, mpfr_prec_t p)
{
    size_t cnt = r * c;
    mpfr_t *a = (mpfr_t *)malloc((cnt ? cnt : 1) * sizeof(mpfr_t));
    if (!a) return NULL;
#pragma omp parallel for schedule(static) if (cnt > 4096)
    for (long e = 0; e < (long)cnt; e++) mpfr_init2(a[e], p);
    return a;
}

static void mat_free(mpfr_t *a, size_t r, size_t c)
{
    if (!a) return;
    size_t cnt = r * c;
#pragma omp parallel for schedule(static) if (cnt > 4096)
    for (long e = 0; e < (long)cnt; e++) mpfr_clear(a[e]);
    free(a);
}

/* dst(r x c) <-> src(r x c), O(1) per element (precisions must match) */
static void mat_swap(size_t r, size_t c, mpfr_t *dst, size_t ldd, mpfr_t *src, size_t lds)
{
#pragma omp parallel for schedule(static) if (r * c > 4096)
    for (long i = 0; i < (long)r; i++)
        for (size_t j = 0; j < c; j++) mpfr_swap(dst[(size_t)i * ldd + j], src[(size_t)i * lds + j]);
}

static void mat_copy(size_t r, size_t c, mpfr_t *dst, size_t ldd, const mpfr_t *src, size_t lds)
{
#pragma omp parallel for schedule(static) if (r * c > 4096)
    for (long i = 0; i < (long)r; i++)
        for (size_t j = 0; j < c; j++) mpfr_set(dst[(size_t)i * ldd + j], src[(size_t)i * lds + j], MPFR_RNDN);
}

/* ------------------------------------------------------------------ GEMM */
enum { MM_SET = 0, MM_SUB = 1, MM_NEG = 2 };

static int mm(const env_t *E, size_t M, size_t N, size_t K,
              const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
              mpfr_t *C, size_t ldc, int mode);

/* plain MPFR product C = A B, accumulated at p + 64 bits (one rounding) */
static void gemm_mpfr(mpfr_prec_t p, size_t M, size_t N, size_t K,
                      const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
                      mpfr_t *C, size_t ldc)
{
#pragma omp parallel
    {
        mpfr_t acc, t;
        mpfr_init2(acc, p + 64); mpfr_init2(t, 2 * p + 8);
#pragma omp for collapse(2) schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (long j = 0; j < (long)N; j++) {
                mpfr_set_zero(acc, 1);
                for (size_t h = 0; h < K; h++) {
                    mpfr_mul(t, A[(size_t)i * lda + h], B[h * ldb + (size_t)j], MPFR_RNDN);
                    mpfr_add(acc, acc, t, MPFR_RNDN);
                }
                mpfr_set(C[(size_t)i * ldc + (size_t)j], acc, MPFR_RNDN);
            }
        mpfr_clear(acc); mpfr_clear(t);
    }
}

/* ---------------------------------------------------- Strassen (engine 2)
 * The textbook 7-product recursion with every intermediate sum held in
 * precision p, as a multiple-precision Strassen does; the base case is
 * gemm_mpfr().  Recursion stops at LU2_STR_CUT (default 32) or odd sizes. */
static void madd(size_t r, size_t c, mpfr_t *Z, size_t ldz, const mpfr_t *X, size_t ldx,
                 const mpfr_t *Y, size_t ldy, int sub)
{
#pragma omp parallel for schedule(static) if (r * c > 4096)
    for (long i = 0; i < (long)r; i++)
        for (size_t j = 0; j < c; j++) {
            if (sub) mpfr_sub(Z[(size_t)i * ldz + j], X[(size_t)i * ldx + j], Y[(size_t)i * ldy + j], MPFR_RNDN);
            else     mpfr_add(Z[(size_t)i * ldz + j], X[(size_t)i * ldx + j], Y[(size_t)i * ldy + j], MPFR_RNDN);
        }
}

static void strassen(mpfr_prec_t p, size_t cut, size_t M, size_t N, size_t K,
                     const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
                     mpfr_t *C, size_t ldc)
{
    if (M <= cut || N <= cut || K <= cut || (M | N | K) & 1) {
        gemm_mpfr(p, M, N, K, A, lda, B, ldb, C, ldc);
        return;
    }
    size_t m = M / 2, n = N / 2, k = K / 2;
    const mpfr_t *A11 = A, *A12 = A + k, *A21 = A + m * lda, *A22 = A + m * lda + k;
    const mpfr_t *B11 = B, *B12 = B + n, *B21 = B + k * ldb, *B22 = B + k * ldb + n;
    mpfr_t *C11 = C, *C12 = C + n, *C21 = C + m * ldc, *C22 = C + m * ldc + n;
    mpfr_t *SA = mat_new(m, k, p), *SB = mat_new(k, n, p), *P = mat_new(m, n, p);
    /* M1 = (A11+A22)(B11+B22) -> C11, C22 */
    madd(m, k, SA, k, A11, lda, A22, lda, 0); madd(k, n, SB, n, B11, ldb, B22, ldb, 0);
    strassen(p, cut, m, n, k, SA, k, SB, n, C11, ldc);
    mat_copy(m, n, C22, ldc, C11, ldc);
    /* M2 = (A21+A22) B11 -> C21 = M2, C22 -= M2 */
    madd(m, k, SA, k, A21, lda, A22, lda, 0);
    strassen(p, cut, m, n, k, SA, k, B11, ldb, C21, ldc);
    madd(m, n, C22, ldc, C22, ldc, C21, ldc, 1);
    /* M3 = A11 (B12-B22) -> C12 = M3, C22 += M3 */
    madd(k, n, SB, n, B12, ldb, B22, ldb, 1);
    strassen(p, cut, m, n, k, A11, lda, SB, n, C12, ldc);
    madd(m, n, C22, ldc, C22, ldc, C12, ldc, 0);
    /* M4 = A22 (B21-B11) -> C11 += M4, C21 += M4 */
    madd(k, n, SB, n, B21, ldb, B11, ldb, 1);
    strassen(p, cut, m, n, k, A22, lda, SB, n, P, n);
    madd(m, n, C11, ldc, C11, ldc, P, n, 0); madd(m, n, C21, ldc, C21, ldc, P, n, 0);
    /* M5 = (A11+A12) B22 -> C11 -= M5, C12 += M5 */
    madd(m, k, SA, k, A11, lda, A12, lda, 0);
    strassen(p, cut, m, n, k, SA, k, B22, ldb, P, n);
    madd(m, n, C11, ldc, C11, ldc, P, n, 1); madd(m, n, C12, ldc, C12, ldc, P, n, 0);
    /* M6 = (A21-A11)(B11+B12) -> C22 += M6 */
    madd(m, k, SA, k, A21, lda, A11, lda, 1); madd(k, n, SB, n, B11, ldb, B12, ldb, 0);
    strassen(p, cut, m, n, k, SA, k, SB, n, P, n);
    madd(m, n, C22, ldc, C22, ldc, P, n, 0);
    /* M7 = (A12-A22)(B21+B22) -> C11 += M7 */
    madd(m, k, SA, k, A12, lda, A22, lda, 1); madd(k, n, SB, n, B21, ldb, B22, ldb, 0);
    strassen(p, cut, m, n, k, SA, k, SB, n, P, n);
    madd(m, n, C11, ldc, C11, ldc, P, n, 0);
    mat_free(SA, m, k); mat_free(SB, k, n); mat_free(P, m, n);
}

/* ---------------------------------------- scaled Schur product (LU2_SCALE)
 * C -= A B with exact power-of-two diagonal scalings, at every update:
 *   bit 1 (inner, Dumitrescu): A <- A D^{-1}, B <- D B, d_k balancing
 *          max_i |a_ik| against max_j |b_kj|;
 *   bit 2 (outer): rows of A and columns of B normalised to max 1,
 *          C_ij -= 2^(r_i + c_j) (A' B')_ij. */
static long colmax_e(size_t r, const mpfr_t *X, size_t ldx, size_t j, int *any)
{
    long e = 0; *any = 0;
    for (size_t i = 0; i < r; i++)
        if (mpfr_regular_p(X[i * ldx + j])) {
            long ei = (long)mpfr_get_exp(X[i * ldx + j]);
            if (!*any || ei > e) { e = ei; *any = 1; }
        }
    return e;
}
static long rowmax_e(size_t c, const mpfr_t *X, int *any)
{
    long e = 0; *any = 0;
    for (size_t j = 0; j < c; j++)
        if (mpfr_regular_p(X[j])) {
            long ej = (long)mpfr_get_exp(X[j]);
            if (!*any || ej > e) { e = ej; *any = 1; }
        }
    return e;
}

static int mm_scaled_sub(const env_t *E, int how, size_t M, size_t N, size_t K,
                         const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
                         mpfr_t *C, size_t ldc)
{
    mpfr_prec_t pa = mpfr_get_prec(A[0]), pb = mpfr_get_prec(B[0]);
    mpfr_t *As = mat_new(M, K, pa), *Bs = mat_new(K, N, pb), *T = mat_new(M, N, E->p);
    mat_copy(M, K, As, K, A, lda);
    mat_copy(K, N, Bs, N, B, ldb);
    long *ra = calloc(M, sizeof(long)), *cb = calloc(N, sizeof(long));
    if (how & 1) {
#pragma omp parallel for schedule(static)
        for (long k = 0; k < (long)K; k++) {
            int aa, ab;
            long ea = colmax_e(M, As, K, (size_t)k, &aa), eb = rowmax_e(N, Bs + (size_t)k * N, &ab);
            if (!aa || !ab) continue;
            long d = (eb - ea) / 2;          /* A col *= 2^d, B row *= 2^-d */
            for (size_t i = 0; i < M; i++) mpfr_mul_2si(As[i * K + (size_t)k], As[i * K + (size_t)k], d, MPFR_RNDN);
            for (size_t j = 0; j < N; j++) mpfr_mul_2si(Bs[(size_t)k * N + j], Bs[(size_t)k * N + j], -d, MPFR_RNDN);
        }
    }
    if (how & 2) {
#pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)M; i++) {
            int a; ra[i] = rowmax_e(K, As + (size_t)i * K, &a);
            for (size_t k = 0; k < K; k++) mpfr_mul_2si(As[(size_t)i * K + k], As[(size_t)i * K + k], -ra[i], MPFR_RNDN);
        }
#pragma omp parallel for schedule(static)
        for (long j = 0; j < (long)N; j++) {
            int a; cb[j] = colmax_e(K, Bs, N, (size_t)j, &a);
            for (size_t k = 0; k < K; k++) mpfr_mul_2si(Bs[k * N + (size_t)j], Bs[k * N + (size_t)j], -cb[j], MPFR_RNDN);
        }
    }
    env_t E2 = *E; E2.noscale = 1;
    int rc = mm(&E2, M, N, K, As, K, Bs, N, T, N, MM_SET);
    if (rc == 0) {
#pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (size_t j = 0; j < N; j++) {
                mpfr_ptr t = T[(size_t)i * N + j];
                mpfr_mul_2si(t, t, ra[i] + cb[j], MPFR_RNDN);
                mpfr_sub(C[(size_t)i * ldc + j], C[(size_t)i * ldc + j], t, MPFR_RNDN);
            }
    }
    free(ra); free(cb);
    mat_free(As, M, K); mat_free(Bs, K, N); mat_free(T, M, N);
    return rc;
}

/* C (M x N) = A B, C -= A B, or C = -A B.  C must not alias A or B.
 * Ozaki-II above the K / size threshold, otherwise MPFR with a wide
 * accumulator (one rounding into C for SET/NEG, two for SUB). */
static int mm(const env_t *E, size_t M, size_t N, size_t K,
              const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
              mpfr_t *C, size_t ldc, int mode)
{
    if (M == 0 || N == 0) return 0;
    const mpfr_prec_t p = E->p;
    if (K == 0) {
        if (mode != MM_SUB)
            for (size_t i = 0; i < M; i++)
                for (size_t j = 0; j < N; j++) mpfr_set_zero(C[i * ldc + j], 1);
        return 0;
    }
    if (mode == MM_SUB && !E->noscale && getenv("LU2_SCALE") && atoi(getenv("LU2_SCALE")))
        return mm_scaled_sub(E, atoi(getenv("LU2_SCALE")), M, N, K, A, lda, B, ldb, C, ldc);
    if (E->lo->engine == OZ2_ENGINE_STRASSEN) {
        size_t cut = getenv("LU2_STR_CUT") ? (size_t)atol(getenv("LU2_STR_CUT")) : 32;
        mpfr_t *T = (mode == MM_SET) ? NULL : mat_new(M, N, p);
        strassen(p, cut, M, N, K, A, lda, B, ldb, T ? T : C, T ? N : ldc);
        if (T) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    mpfr_ptr c = C[(size_t)i * ldc + j];
                    if (mode == MM_NEG) mpfr_neg(c, T[(size_t)i * N + j], MPFR_RNDN);
                    else                mpfr_sub(c, c, T[(size_t)i * N + j], MPFR_RNDN);
                }
            mat_free(T, M, N);
        }
        return 0;
    }
    if (K < E->lo->kmin || M * N * K < 4096) {
#pragma omp parallel
        {
            mpfr_t acc, t;
            mpfr_init2(acc, p + 64); mpfr_init2(t, 2 * p + 8);
#pragma omp for collapse(2) schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (long j = 0; j < (long)N; j++) {
                    mpfr_set_zero(acc, 1);
                    for (size_t h = 0; h < K; h++) {
                        mpfr_mul(t, A[(size_t)i * lda + h], B[h * ldb + (size_t)j], MPFR_RNDN);
                        mpfr_add(acc, acc, t, MPFR_RNDN);
                    }
                    mpfr_ptr c = C[(size_t)i * ldc + (size_t)j];
                    if (mode == MM_SET)      mpfr_set(c, acc, MPFR_RNDN);
                    else if (mode == MM_NEG) mpfr_neg(c, acc, MPFR_RNDN);
                    else                     mpfr_sub(c, c, acc, MPFR_RNDN);
                }
            mpfr_clear(acc); mpfr_clear(t);
        }
        return 0;
    }
    /* Wide output (M << N): the Ozaki-II driver parallelises and slices
     * along the rows, and a 128 x 1536 product measured 1.85x slower than
     * its 1536 x 128 transpose.  Compute C^T = B^T A^T instead.  The
     * transposed operands are shallow struct copies (read-only aliases of
     * the same limbs, O(1) per element), and the per-row / per-column
     * shared exponents map onto each other, so the result is identical. */
    if (M * 4 <= N && !getenv("LU2_NO_TRANSPOSE")) {
        mpfr_t *BT = (mpfr_t *)malloc(N * K * sizeof(mpfr_t));
        mpfr_t *AT = (mpfr_t *)malloc(K * M * sizeof(mpfr_t));
        mpfr_t *W = mat_new(N, M, mpfr_get_prec(C[0]));
#pragma omp parallel for schedule(static)
        for (long h = 0; h < (long)K; h++) {
            for (size_t j = 0; j < N; j++) BT[j * K + (size_t)h][0] = B[(size_t)h * ldb + j][0];
            for (size_t i = 0; i < M; i++) AT[(size_t)h * M + i][0] = A[i * lda + (size_t)h][0];
        }
        env_t E2 = *E;
        int rc = mm(&E2, N, M, K, (const mpfr_t *)BT, K, (const mpfr_t *)AT, M, W, M, MM_SET);
        if (rc == 0) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) {
                    mpfr_ptr c = C[(size_t)i * ldc + j];
                    if (mode == MM_SET)      mpfr_swap(c, W[j * M + (size_t)i]);
                    else if (mode == MM_NEG) mpfr_neg(c, W[j * M + (size_t)i], MPFR_RNDN);
                    else                     mpfr_sub(c, c, W[j * M + (size_t)i], MPFR_RNDN);
                }
        }
        mat_free(W, N, M);
        free(BT); free(AT);   /* shallow: nothing to clear */
        return rc;
    }
    unsigned g = E->opts->guard_bits ? E->opts->guard_bits : 16;
    unsigned tb = E->opts->t_bits ? E->opts->t_bits
                                  : (unsigned)p + g + (unsigned)ceil(log2((double)K)) + (unsigned)E->xt;
    oz2_ctx *ctx = NULL;
    if (E->lo->engine != OZ2_ENGINE_OZ1) {
        ctx = E->graded ? oz2_ctx_new_slice(K, tb, E->opts->backend, 1)
                        : oz2_ctx_new_opts(M, N, K, tb, E->opts);
        if (!ctx) return -4;
    }
    /* graded operands: Ozaki-I keeps every anti-diagonal (exact product of
     * the quantised operands), the counterpart of the single-pass CRT */
#define GEMM_RUN(Cp, ldcp) (ctx ? oz2_gemm_ctx(ctx, M, N, K, A, lda, B, ldb, Cp, ldcp, E->opts) \
                                : oz1_gemm(M, N, K, A, lda, B, ldb, Cp, ldcp, tb, E->graded, NULL))
    int rc;
    if (mode == MM_SUB) {
        mpfr_t *T = mat_new(M, N, p);
        rc = GEMM_RUN(T, N);
        if (rc == 0) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++)
                    mpfr_sub(C[(size_t)i * ldc + j], C[(size_t)i * ldc + j], T[(size_t)i * N + j], MPFR_RNDN);
        }
        mat_free(T, M, N);
    } else {
        rc = GEMM_RUN(C, ldc);
        if (rc == 0 && mode == MM_NEG) {
#pragma omp parallel for schedule(static)
            for (long i = 0; i < (long)M; i++)
                for (size_t j = 0; j < N; j++) mpfr_neg(C[(size_t)i * ldc + j], C[(size_t)i * ldc + j], MPFR_RNDN);
        }
    }
    if (ctx) oz2_ctx_free(ctx);
#undef GEMM_RUN
    return rc;
}

/* X (M x N, in place) <- P X with P the product, via scratch + swap */
static int mm_left_inplace(const env_t *E, size_t M, size_t N,
                           const mpfr_t *P, size_t ldp, mpfr_t *X, size_t ldx)
{
    mpfr_t *W = mat_new(M, N, E->p);
    if (!W) return -1;
    int rc = mm(E, M, N, M, P, ldp, X, ldx, W, N, MM_SET);
    if (rc == 0) mat_swap(M, N, X, ldx, W, N);
    mat_free(W, M, N);
    return rc;
}

/* ----------------------------------------- triangular inverses (recursive) */
static size_t split_point(size_t n)
{
    size_t h = (n / 2 + 7) / 8 * 8;
    if (h == 0 || h >= n) h = n / 2;
    return h;
}

/* Li <- inverse of the unit lower triangle of L (diagonal implicit 1).
 * Li is a full n x n array; its strict upper part is set to zero. */
static int inv_lower_rec(const env_t *E, size_t n, const mpfr_t *L, size_t ldl,
                         mpfr_t *Li, size_t ldi)
{
    const mpfr_prec_t p = E->p;
    if (n <= E->lo->leaf) {
#pragma omp parallel
        {
            mpfr_t acc, t; mpfr_init2(acc, p + 64); mpfr_init2(t, 2 * p + 8);
#pragma omp for schedule(dynamic, 1)
            for (long jj = 0; jj < (long)n; jj++) {
                size_t j = (size_t)jj;
                for (size_t i = 0; i < j; i++) mpfr_set_zero(Li[i * ldi + j], 1);
                mpfr_set_ui(Li[j * ldi + j], 1, MPFR_RNDN);
                for (size_t i = j + 1; i < n; i++) {
                    mpfr_neg(acc, L[i * ldl + j], MPFR_RNDN);      /* k = j term */
                    for (size_t k = j + 1; k < i; k++) {
                        mpfr_mul(t, L[i * ldl + k], Li[k * ldi + j], MPFR_RNDN);
                        mpfr_sub(acc, acc, t, MPFR_RNDN);
                    }
                    mpfr_set(Li[i * ldi + j], acc, MPFR_RNDN);
                }
            }
            mpfr_clear(acc); mpfr_clear(t);
        }
        return 0;
    }
    size_t h = split_point(n), h2 = n - h;
    int rc;
    if ((rc = inv_lower_rec(E, h, L, ldl, Li, ldi))) return rc;
    if ((rc = inv_lower_rec(E, h2, L + h * ldl + h, ldl, Li + h * ldi + h, ldi))) return rc;
    for (size_t i = 0; i < h; i++)
        for (size_t j = h; j < n; j++) mpfr_set_zero(Li[i * ldi + j], 1);
    /* Li21 = -Li22 (L21 Li11) */
    mpfr_t *W = mat_new(h2, h, E->p);
    rc = mm(E, h2, h, h, L + h * ldl, ldl, Li, ldi, W, h, MM_SET);
    if (rc == 0) rc = mm(E, h2, h, h2, Li + h * ldi + h, ldi, W, h, Li + h * ldi, ldi, MM_NEG);
    mat_free(W, h2, h);
    return rc;
}

/* Unpivoted LU of T (n x n, in place: T <- L\U) together with Li = L^{-1}
 * (unit lower) and Ui = U^{-1} (upper), all by the 2x2 block recursion
 *   L11 U11 = T11;  U12 = Li11 T12;  L21 = T21 Ui11;  T22 -= L21 U12;
 *   L22 U22 = T22;  Li21 = -Li22 L21 Li11;  Ui12 = -Ui11 U12 Ui22.
 * Returns -1 on an exactly zero pivot. */
static int lu_inv_rec(const env_t *E, size_t n, mpfr_t *T, size_t ldt,
                      mpfr_t *Li, size_t ldl, mpfr_t *Ui, size_t ldu)
{
    const mpfr_prec_t p = E->p;
    if (n <= E->lo->leaf) {
        for (size_t k = 0; k < n; k++) {
            if (mpfr_zero_p(T[k * ldt + k])) return -1;
#pragma omp parallel
            {
                mpfr_t t; mpfr_init2(t, p + 8);
#pragma omp for schedule(static)
                for (long ii = (long)k + 1; ii < (long)n; ii++) {
                    size_t i = (size_t)ii;
                    mpfr_div(T[i * ldt + k], T[i * ldt + k], T[k * ldt + k], MPFR_RNDN);
                    for (size_t j = k + 1; j < n; j++) {
                        mpfr_mul(t, T[i * ldt + k], T[k * ldt + j], MPFR_RNDN);
                        mpfr_sub(T[i * ldt + j], T[i * ldt + j], t, MPFR_RNDN);
                    }
                }
                mpfr_clear(t);
            }
        }
        int rc = inv_lower_rec(E, n, T, ldt, Li, ldl);
        if (rc) return rc;
        /* upper inverse, column by column */
#pragma omp parallel
        {
            mpfr_t acc, t; mpfr_init2(acc, p + 64); mpfr_init2(t, 2 * p + 8);
#pragma omp for schedule(dynamic, 1)
            for (long jj = 0; jj < (long)n; jj++) {
                size_t j = (size_t)jj;
                for (size_t i = j + 1; i < n; i++) mpfr_set_zero(Ui[i * ldu + j], 1);
                mpfr_ui_div(Ui[j * ldu + j], 1, T[j * ldt + j], MPFR_RNDN);
                for (long ii = (long)j - 1; ii >= 0; ii--) {
                    size_t i = (size_t)ii;
                    mpfr_set_zero(acc, 1);
                    for (size_t k = i + 1; k <= j; k++) {
                        mpfr_mul(t, T[i * ldt + k], Ui[k * ldu + j], MPFR_RNDN);
                        mpfr_add(acc, acc, t, MPFR_RNDN);
                    }
                    mpfr_div(acc, acc, T[i * ldt + i], MPFR_RNDN);
                    mpfr_neg(Ui[i * ldu + j], acc, MPFR_RNDN);
                }
            }
            mpfr_clear(acc); mpfr_clear(t);
        }
        return 0;
    }
    size_t h = split_point(n), h2 = n - h;
    int rc;
    mpfr_t *T11 = T, *T12 = T + h, *T21 = T + h * ldt, *T22 = T + h * ldt + h;
    mpfr_t *Li11 = Li, *Li21 = Li + h * ldl, *Li22 = Li + h * ldl + h;
    mpfr_t *Ui11 = Ui, *Ui12 = Ui + h, *Ui22 = Ui + h * ldu + h;
    if ((rc = lu_inv_rec(E, h, T11, ldt, Li11, ldl, Ui11, ldu))) return rc;
    /* U12 = Li11 T12 */
    if ((rc = mm_left_inplace(E, h, h2, Li11, ldl, T12, ldt))) return rc;
    /* L21 = T21 Ui11 */
    {
        mpfr_t *W = mat_new(h2, h, p);
        rc = mm(E, h2, h, h, T21, ldt, Ui11, ldu, W, h, MM_SET);
        if (rc == 0) mat_swap(h2, h, T21, ldt, W, h);
        mat_free(W, h2, h);
        if (rc) return rc;
    }
    /* T22 -= L21 U12 */
    if ((rc = mm(E, h2, h2, h, T21, ldt, T12, ldt, T22, ldt, MM_SUB))) return rc;
    if ((rc = lu_inv_rec(E, h2, T22, ldt, Li22, ldl, Ui22, ldu))) return rc;
    for (size_t i = 0; i < h; i++)
        for (size_t j = h; j < n; j++) mpfr_set_zero(Li[i * ldl + j], 1);
    for (size_t i = h; i < n; i++)
        for (size_t j = 0; j < h; j++) mpfr_set_zero(Ui[i * ldu + j], 1);
    /* Li21 = -Li22 (L21 Li11) */
    {
        mpfr_t *W = mat_new(h2, h, p);
        rc = mm(E, h2, h, h, T21, ldt, Li11, ldl, W, h, MM_SET);
        if (rc == 0) rc = mm(E, h2, h, h2, Li22, ldl, W, h, Li21, ldl, MM_NEG);
        mat_free(W, h2, h);
        if (rc) return rc;
    }
    /* Ui12 = -(Ui11 U12) Ui22 */
    {
        mpfr_t *W = mat_new(h, h2, p);
        rc = mm(E, h, h2, h, Ui11, ldu, T12, ldt, W, h2, MM_SET);
        if (rc == 0) rc = mm(E, h, h2, h2, W, h2, Ui22, ldu, Ui12, ldu, MM_NEG);
        mat_free(W, h, h2);
    }
    return rc;
}

/* ------------------------------------------- low-precision pivot prediction */
/* GEPP of the m x b panel B in precision plo.  piv[k] is the (panel-local)
 * row swapped with row k at step k.  *depth receives the largest
 *   e(max_i |B_ik| as given) - e(|pivot_k| as computed),
 * i.e. how many leading bits cancelled before the pivot was formed; the
 * computed pivot carries about plo - depth meaningful bits. */
static int gepp_lo(size_t m, size_t b, const mpfr_t *B, size_t ldb,
                   mpfr_prec_t plo, int *piv, long *depth)
{
    mpfr_t *W = mat_new(m, b, plo);
    if (!W) return -2;
    mat_copy(m, b, W, b, B, ldb);
    mpfr_exp_t *emax = (mpfr_exp_t *)malloc(b * sizeof(mpfr_exp_t));
    for (size_t j = 0; j < b; j++) {
        int any = 0; mpfr_exp_t e = 0;
        for (size_t i = 0; i < m; i++)
            if (mpfr_regular_p(B[i * ldb + j])) {
                mpfr_exp_t ej = mpfr_get_exp(B[i * ldb + j]);
                if (!any || ej > e) { e = ej; any = 1; }
            }
        emax[j] = e;
    }
    long dmax = 0;
    int rc = 0;
    size_t kend = b < m ? b : m;
    for (size_t k = 0; k < kend; k++) {
        size_t pr = k;
        for (size_t i = k + 1; i < m; i++)
            if (mpfr_cmpabs(W[i * b + k], W[pr * b + k]) > 0) pr = i;
        piv[k] = (int)pr;
        if (pr != k)
            for (size_t j = 0; j < b; j++) mpfr_swap(W[k * b + j], W[pr * b + j]);
        if (mpfr_zero_p(W[k * b + k])) { rc = -1; break; }
        long d = (long)emax[k] - (long)mpfr_get_exp(W[k * b + k]);
        if (d > dmax) dmax = d;
#pragma omp parallel
        {
            mpfr_t t; mpfr_init2(t, plo + 8);
#pragma omp for schedule(static)
            for (long ii = (long)k + 1; ii < (long)m; ii++) {
                size_t i = (size_t)ii;
                mpfr_div(W[i * b + k], W[i * b + k], W[k * b + k], MPFR_RNDN);
                for (size_t j = k + 1; j < b; j++) {
                    mpfr_mul(t, W[i * b + k], W[k * b + j], MPFR_RNDN);
                    mpfr_sub(W[i * b + j], W[i * b + j], t, MPFR_RNDN);
                }
            }
            mpfr_clear(t);
        }
    }
    *depth = dmax;
    free(emax);
    mat_free(W, m, b);
    return rc;
}

/* The same prediction in binary64.  Each column is scaled by 2^-emax_j
 * (exact, and invisible to a row pivot search), so the panel cannot
 * overflow; *depth is measured as in gepp_lo().  At low target precision
 * (p of a few hundred bits) the MPFR prediction with its 128-bit margin
 * cannot even be attempted, and the panel would always fall back. */
static int gepp_d(size_t m, size_t b, const mpfr_t *B, size_t ldb, int *piv, long *depth)
{
    double *W = (double *)malloc(m * b * sizeof(double));
    long *emax = (long *)malloc(b * sizeof(long));
    if (!W || !emax) { free(W); free(emax); return -2; }
    for (size_t j = 0; j < b; j++) {
        int any = 0; long e = 0;
        for (size_t i = 0; i < m; i++)
            if (mpfr_regular_p(B[i * ldb + j])) {
                long ej = (long)mpfr_get_exp(B[i * ldb + j]);
                if (!any || ej > e) { e = ej; any = 1; }
            }
        emax[j] = e;
    }
#pragma omp parallel for schedule(static)
    for (long ii = 0; ii < (long)m; ii++)
        for (size_t j = 0; j < b; j++) {
            long ex; double d = mpfr_get_d_2exp(&ex, B[(size_t)ii * ldb + j], MPFR_RNDN);
            W[(size_t)ii * b + j] = (d == 0.0) ? 0.0 : ldexp(d, (int)(ex - emax[j] < -1100 ? -1100 : ex - emax[j]));
        }
    long dmax = 0; int rc = 0;
    size_t kend = b < m ? b : m;
    for (size_t k = 0; k < kend; k++) {
        size_t pr = k; double best = fabs(W[k * b + k]);
        for (size_t i = k + 1; i < m; i++)
            if (fabs(W[i * b + k]) > best) { best = fabs(W[i * b + k]); pr = i; }
        piv[k] = (int)pr;
        if (pr != k)
            for (size_t j = 0; j < b; j++) { double t = W[k * b + j]; W[k * b + j] = W[pr * b + j]; W[pr * b + j] = t; }
        if (best == 0.0) { rc = -1; break; }
        int ep; frexp(best, &ep);
        if (-(long)ep > dmax) dmax = -(long)ep;
        const double piv_k = W[k * b + k];
#pragma omp parallel for schedule(static) if (m - k > 512)
        for (long ii = (long)k + 1; ii < (long)m; ii++) {
            double *wi = W + (size_t)ii * b, *wk = W + k * b;
            double l = wi[k] / piv_k;
            wi[k] = l;
            for (size_t j = k + 1; j < b; j++) wi[j] -= l * wk[j];
        }
    }
    *depth = dmax;
    free(W); free(emax);
    return rc;
}

/* largest |x| over an r x c block; returns 1 if some |x| > tau */
static int block_exceeds(size_t r, size_t c, const mpfr_t *X, size_t ldx, int strict_lower,
                         mpfr_srcptr tau, double *maxl)
{
    int bad = 0; double mx = 0.0;
#pragma omp parallel for schedule(static) reduction(|:bad) reduction(max:mx)
    for (long ii = 0; ii < (long)r; ii++) {
        size_t i = (size_t)ii;
        size_t jend = strict_lower ? (i < c ? i : c) : c;
        for (size_t j = 0; j < jend; j++) {
            mpfr_srcptr x = X[i * ldx + j];
            if (mpfr_cmpabs(x, tau) > 0) bad = 1;
            double v = fabs(mpfr_get_d(x, MPFR_RNDN));
            if (v > mx) mx = v;
        }
    }
    if (mx > *maxl) *maxl = mx;
    return bad;
}

/* largest exponent range max_j e(x_ij) - min_j e(x_ij) over the rows of a
 * block (nonzero entries only): the bits a per-row shared exponent loses */
static long row_spread(size_t r, size_t c, const mpfr_t *X, size_t ldx)
{
    long sp = 0;
#pragma omp parallel for schedule(static) reduction(max:sp)
    for (long ii = 0; ii < (long)r; ii++) {
        long lo = 0, hi = 0; int any = 0;
        for (size_t j = 0; j < c; j++) {
            mpfr_srcptr x = X[(size_t)ii * ldx + j];
            if (!mpfr_regular_p(x)) continue;
            long e = (long)mpfr_get_exp(x);
            if (!any) { lo = hi = e; any = 1; }
            else { if (e < lo) lo = e; if (e > hi) hi = e; }
        }
        if (hi - lo > sp) sp = hi - lo;
    }
    return sp;
}
static long col_spread(size_t r, size_t c, const mpfr_t *X, size_t ldx)
{
    long sp = 0;
#pragma omp parallel for schedule(static) reduction(max:sp)
    for (long jj = 0; jj < (long)c; jj++) {
        long lo = 0, hi = 0; int any = 0;
        for (size_t i = 0; i < r; i++) {
            mpfr_srcptr x = X[i * ldx + (size_t)jj];
            if (!mpfr_regular_p(x)) continue;
            long e = (long)mpfr_get_exp(x);
            if (!any) { lo = hi = e; any = 1; }
            else { if (e < lo) lo = e; if (e > hi) hi = e; }
        }
        if (hi - lo > sp) sp = hi - lo;
    }
    return sp;
}

/* ----------------------------------------------------- classic panel code */
static int panel_classic(size_t n, mpfr_t *A, size_t lda, int *ipiv,
                         size_t k0, size_t r0, mpfr_prec_t prec)
{
    mpfr_t best; mpfr_init2(best, prec);
    const int nopiv = getenv("LU2_NOPIV") && atoi(getenv("LU2_NOPIV"));   /* BNCmatmul MPFLUdecomp_strassen */
    for (size_t k = k0; k < r0; k++) {
        size_t piv = k;
        mpfr_set(best, A[k*lda+k], MPFR_RNDN);
        for (size_t i = k + 1; i < n && !nopiv; i++)
            if (mpfr_cmpabs(A[i*lda+k], best) > 0) { mpfr_set(best, A[i*lda+k], MPFR_RNDN); piv = i; }
        ipiv[k] = (int)piv;
        if (piv != k)
            for (size_t j = k0; j < r0; j++) mpfr_swap(A[k*lda+j], A[piv*lda+j]);
        if (mpfr_zero_p(A[k*lda+k])) { mpfr_clear(best); return -1; }
        if (k < n - 1) {
            #pragma omp parallel for schedule(static)
            for (long ii = (long)(k + 1); ii < (long)n; ii++)
                mpfr_div(A[(size_t)ii*lda+k], A[(size_t)ii*lda+k], A[k*lda+k], MPFR_RNDN);
        }
        if (k + 1 < r0) {
            #pragma omp parallel
            {
                mpfr_t tt; mpfr_init2(tt, prec + 8);
                #pragma omp for schedule(static)
                for (long ii = (long)(k + 1); ii < (long)n; ii++) {
                    size_t i = (size_t)ii;
                    for (size_t j = k + 1; j < r0; j++) {
                        mpfr_mul(tt, A[i*lda+k], A[k*lda+j], MPFR_RNDN);
                        mpfr_sub(A[i*lda+j], A[i*lda+j], tt, MPFR_RNDN);
                    }
                }
                mpfr_clear(tt);
            }
        }
    }
    mpfr_clear(best);
    /* laswp outside the panel */
    for (size_t k = k0; k < r0; k++) {
        size_t piv = (size_t)ipiv[k];
        if (piv == k) continue;
        for (size_t j = 0; j < k0; j++) mpfr_swap(A[k*lda+j], A[piv*lda+j]);
        for (size_t j = r0; j < n; j++) mpfr_swap(A[k*lda+j], A[piv*lda+j]);
    }
    return 0;
}

/* ------------------------------------------------- predicted-pivot panel */
/* On success returns 0, has applied the row swaps to all n columns, written
 * L\U into the panel and left L_t^{-1} in *Li_out (kb x kb).  Returns 1 if
 * the prediction was rejected (A restored exactly), negative on error. */
static int panel_pred(const env_t *E, size_t n, mpfr_t *A, size_t lda, int *ipiv,
                      size_t k0, size_t kb, mpfr_t **Li_out, oz2_lu2_stats *st)
{
    const mpfr_prec_t p = E->p;
    const size_t m = n - k0, r0 = k0 + kb;
    mpfr_t *B = A + k0 * lda + k0;
    int *piv = (int *)malloc(kb * sizeof(int));
    double t0 = now_s();

    /* 1. pivot prediction at an adaptively chosen low precision */
    mpfr_prec_t plo = E->lo->plo ? E->lo->plo : 128;
    if (st->plo_last > plo) plo = st->plo_last;   /* panels get harder slowly */
    long depth = 0;
    int ok = 0;
    /* binary64 first, while it has been good enough (plo_last <= 53) */
    if (!E->lo->plo && st->plo_last <= 53 && !getenv("LU2_NO_DPRED")) {
        long dmarg = getenv("LU2_DMARGIN") ? atol(getenv("LU2_DMARGIN")) : 20;
        int rc = gepp_d(m, kb, B, lda, piv, &depth);
        if (rc == 0 && depth + dmarg <= 53) { ok = 1; plo = 53; }
        else st->nretry++;
    }
    for (; !ok;) {
        if (plo >= p) break;
        int rc = gepp_lo(m, kb, B, lda, plo, piv, &depth);
        if (rc == 0 && depth + (long)E->lo->plo_margin <= (long)plo) { ok = 1; break; }
        mpfr_prec_t need = (mpfr_prec_t)(depth + 2 * (long)E->lo->plo_margin);
        mpfr_prec_t np = 2 * plo > need ? 2 * plo : need;
        np = (np + 63) / 64 * 64;
        if (E->lo->verbose)
            fprintf(stderr, "  [lu2] k0=%zu plo=%ld depth=%ld rc=%d -> retry plo=%ld\n",
                    k0, (long)plo, depth, rc, (long)np);
        st->nretry++;
        plo = np;
    }
    st->t_pred += now_s() - t0;
    if (!ok) { free(piv); return 1; }
    if ((unsigned)plo > st->plo_max) st->plo_max = (unsigned)plo;
    st->plo_last = (unsigned)plo;
    /* working precision of the target-precision stage */
    long xb = E->lo->xbits < 0 ? depth + 32 : E->lo->xbits;
    env_t E2 = *E;
    E2.p = p + (mpfr_prec_t)xb;
    E2.graded = 1;

    t0 = now_s();
    /* keep the panel for a possible fallback */
    mpfr_t *Bsave = mat_new(m, kb, p);
    mat_copy(m, kb, Bsave, kb, B, lda);
    /* 2. apply the predicted swaps to every column */
    for (size_t k = 0; k < kb; k++) {
        size_t a = k0 + k, c = k0 + (size_t)piv[k];
        ipiv[a] = (int)c;
        if (a != c)
            for (size_t j = 0; j < n; j++) mpfr_swap(A[a * lda + j], A[c * lda + j]);
    }
    st->t_laswp += now_s() - t0;

    /* 3. B_t = L_t U_t, with inverses */
    t0 = now_s();
    mpfr_t tau; mpfr_init2(tau, 64); mpfr_set_d(tau, E->lo->tau, MPFR_RNDN);
    mpfr_t *Li = mat_new(kb, kb, E2.p), *Ui = mat_new(kb, kb, E2.p);
    mpfr_t *T2 = mat_new(kb, kb, E2.p);
    mat_copy(kb, kb, T2, kb, B, lda);
    int rc = lu_inv_rec(&E2, kb, T2, kb, Li, kb, Ui, kb);
    double maxl = 0.0;
    int bad = (rc != 0);
    if (rc < -1) { mat_free(T2, kb, kb); goto fail_hard; }
    if (!bad) bad = block_exceeds(kb, kb, T2, kb, 1, tau, &maxl);
    if (!bad) mat_copy(kb, kb, B, lda, T2, kb);
    if (E->lo->verbose)
        fprintf(stderr, "  [lu2] k0=%zu depth=%ld  rowspread(Li)=%ld colspread(Ui)=%ld rowspread(Bb)=%ld\n",
                k0, depth, row_spread(kb, kb, Li, kb), col_spread(kb, kb, Ui, kb),
                m > kb ? row_spread(m - kb, kb, A + r0 * lda + k0, lda) : 0L);
    mat_free(T2, kb, kb);
    st->t_fact += now_s() - t0;

    /* 4. L_b = B_b U_t^{-1} */
    t0 = now_s();
    if (!bad && m > kb) {
        mpfr_t *W = mat_new(m - kb, kb, p);
        /* the extra xb bits of E2 cover the grading of U_t^{-1}, so the
         * sliced construction is accurate here (measured: no bit lost)   */
        env_t E3 = E2; E3.graded = getenv("LU2_LB_EXACT") ? 1 : 0;
        rc = mm(&E3, m - kb, kb, kb, A + r0 * lda + k0, lda, Ui, kb, W, kb, MM_SET);
        if (rc) { mat_free(W, m - kb, kb); goto fail_hard; }
        bad = block_exceeds(m - kb, kb, W, kb, 0, tau, &maxl);
        if (!bad) mat_swap(m - kb, kb, A + r0 * lda + k0, lda, W, kb);
        mat_free(W, m - kb, kb);
    }
    st->t_lb += now_s() - t0;

    if (bad) {
        /* undo: reverse the swaps, then restore the panel columns */
        t0 = now_s();
        for (long k = (long)kb - 1; k >= 0; k--) {
            size_t a = k0 + (size_t)k, c = (size_t)ipiv[a];
            if (a != c)
                for (size_t j = 0; j < n; j++) mpfr_swap(A[a * lda + j], A[c * lda + j]);
        }
        mat_copy(m, kb, B, lda, Bsave, kb);
        st->t_laswp += now_s() - t0;
        if (E->lo->verbose) {
            fprintf(stderr, "  [lu2] k0=%zu prediction rejected (plo=%ld, max|l|=%.3g)\n",
                    k0, (long)plo, maxl);
            for (mpfr_prec_t q = plo * 2; q <= 4 * plo; q *= 2) {
                int *pv = malloc(kb * sizeof(int)); long dq;
                gepp_lo(m, kb, B, lda, q, pv, &dq);
                size_t f = kb; for (size_t k = 0; k < kb; k++) if (pv[k] != piv[k]) { f = k; break; }
                fprintf(stderr, "        plo=%ld depth=%ld first pivot difference vs plo=%ld at k=%zu (%d vs %d)\n",
                        (long)q, dq, (long)plo, f, f < kb ? pv[f] : -1, f < kb ? piv[f] : -1);
                free(pv);
            }
        }
        mat_free(Li, kb, kb);
        /* the accepted precision was not enough: start higher next time */
        if (st->plo_last < 2 * (unsigned)plo) st->plo_last = 2 * (unsigned)plo < 128 ? 128 : 2 * (unsigned)plo;
        rc = 1;
    } else {
        if (maxl > st->maxl) st->maxl = maxl;
        *Li_out = Li;
        rc = 0;
    }
    mat_free(Ui, kb, kb);
    mat_free(Bsave, m, kb);
    mpfr_clear(tau);
    free(piv);
    return rc;

fail_hard:
    mat_free(Li, kb, kb); mat_free(Ui, kb, kb); mat_free(Bsave, m, kb);
    mpfr_clear(tau); free(piv);
    return rc < 0 ? rc : -3;
}

/* ------------------------------------------------------------------ driver */
static void trsm_classic_cols(mpfr_t *A, size_t lda, size_t k0, size_t r0,
                              size_t c0, size_t c1, mpfr_prec_t prec)
{
    for (size_t k = k0; k + 1 < r0; k++) {
        #pragma omp parallel
        {
            mpfr_t tt; mpfr_init2(tt, prec + 8);
            #pragma omp for schedule(static)
            for (long ii = (long)(k + 1); ii < (long)r0; ii++) {
                size_t i = (size_t)ii;
                for (size_t j = c0; j < c1; j++) {
                    mpfr_mul(tt, A[i*lda+k], A[k*lda+j], MPFR_RNDN);
                    mpfr_sub(A[i*lda+j], A[i*lda+j], tt, MPFR_RNDN);
                }
            }
            mpfr_clear(tt);
        }
    }
}

/* block row [k0,k0+kb) over the columns [c0,c1): X = L_t^{-1} X */
static int trsm_rows(const env_t *E, mpfr_t *A, size_t lda, size_t k0, size_t kb,
                     size_t c0, size_t c1, mpfr_t **Lip, oz2_lu2_stats *st)
{
    if (c1 <= c0) return 0;
    int rc = 0;
    double t0 = now_s();
    if (E->lo->trsm == OZ2_TRSM_INV) {
        if (!*Lip) {
            *Lip = mat_new(kb, kb, E->p);
            env_t Eg = *E; Eg.graded = 1;
            if ((rc = inv_lower_rec(&Eg, kb, A + k0 * lda + k0, lda, *Lip, kb))) return rc;
        }
        /* sliced, with t widened by the row grading of L_t^{-1}: a per-row
         * shared exponent truncates its small entries otherwise */
        env_t Eg = *E;
        Eg.xt = row_spread(kb, kb, *Lip, kb) + 16;
        if (getenv("LU2_TRSM_EXACT")) { Eg.graded = 1; Eg.xt = 0; }
        rc = mm_left_inplace(&Eg, kb, c1 - c0, *Lip, kb, A + k0 * lda + c0, lda);
    } else {
        trsm_classic_cols(A, lda, k0, k0 + kb, c0, c1, E->p);
    }
    st->t_trsm += now_s() - t0;
    return rc;
}

static int do_panel(const env_t *E, size_t n, mpfr_t *A, size_t lda, int *ipiv,
                    size_t k0, size_t kb, mpfr_t **Li, oz2_lu2_stats *st)
{
    int rc;
    st->npanel++;
    if (E->lo->panel == OZ2_PANEL_PRED && kb > 1) {
        rc = panel_pred(E, n, A, lda, ipiv, k0, kb, Li, st);
        if (rc <= 0) return rc;
        st->nfallback++;
    }
    double t0 = now_s();
    rc = panel_classic(n, A, lda, ipiv, k0, k0 + kb, E->p);
    st->t_panel_classic += now_s() - t0;
    return rc;
}

/* Crout (left-looking) form, single level of blocking */
static int lu2_crout(const env_t *E, size_t n, mpfr_t *A, size_t lda, int *ipiv,
                     size_t b, oz2_lu2_stats *st)
{
    int rc;
    double t0;
    for (size_t k0 = 0; k0 < n; k0 += b) {
        size_t kb = (k0 + b <= n) ? b : (n - k0);
        size_t r0 = k0 + kb;
        mpfr_t *Li = NULL;
        if (k0 > 0) {
            t0 = now_s();
            rc = mm(E, n - k0, kb, k0, A + k0 * lda, lda, A + k0, lda,
                    A + k0 * lda + k0, lda, MM_SUB);
            st->t_schur += now_s() - t0;
            if (rc) return rc;
        }
        if ((rc = do_panel(E, n, A, lda, ipiv, k0, kb, &Li, st))) return rc;
        if (r0 < n) {
            if (k0 > 0) {
                t0 = now_s();
                rc = mm(E, kb, n - r0, k0, A + k0 * lda, lda, A + r0, lda,
                        A + k0 * lda + r0, lda, MM_SUB);
                st->t_schur += now_s() - t0;
                if (rc) return rc;
            }
            if ((rc = trsm_rows(E, A, lda, k0, kb, r0, n, &Li, st))) return rc;
        }
        if (Li) mat_free(Li, kb, kb);
    }
    return 0;
}

/* Inverse of the unit lower triangle of an outer block column, composed
 * from the inner panels' L_s^{-1}:
 *   LB[s, 0:s] = -L_s^{-1} (L[s, 0:s] LB[0:s, 0:s]),  LB[s, s] = L_s^{-1},
 * so that the outer U12 is ONE product LB A12 instead of ns block steps
 * (each paying its own conversion and CRT over the whole n - R1 width). */
static int outer_inverse(const env_t *E, mpfr_t *A, size_t lda, size_t K0, size_t Bw,
                         size_t b, size_t ns, mpfr_t **Lis, const size_t *kbs, mpfr_t *LB)
{
    int rc = 0;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)Bw; i++)
        for (size_t j = 0; j < Bw; j++) mpfr_set_zero(LB[(size_t)i * Bw + j], 1);
    env_t Eg = *E; Eg.graded = 1;
    for (size_t s = 0; s < ns && rc == 0; s++) {
        size_t k0 = K0 + s * b, kb = kbs[s], off = s * b;
        if (!Lis[s]) {
            Lis[s] = mat_new(kb, kb, E->p);
            if ((rc = inv_lower_rec(&Eg, kb, A + k0 * lda + k0, lda, Lis[s], kb))) break;
        }
        mat_copy(kb, kb, LB + off * Bw + off, Bw, Lis[s], kb);
        if (s == 0) continue;
        mpfr_t *W = mat_new(kb, off, E->p);
        rc = mm(&Eg, kb, off, off, A + k0 * lda + K0, lda, LB, Bw, W, off, MM_SET);
        if (rc == 0) rc = mm(&Eg, kb, off, kb, Lis[s], kb, W, off, LB + off * Bw, Bw, MM_NEG);
        mat_free(W, kb, off);
    }
    return rc;
}

/* Right-looking form with two levels of blocking.  Inner panels of width b
 * (pivot prediction stays cheap: its precision and the b x b factor grow
 * with b); outer blocks of width B, so that the dominant trailing update
 * has inner dimension B (the CRT cost per output element is amortised
 * over a large K).  B == b is the ordinary blocked right-looking LU. */
static int lu2_right(const env_t *E, size_t n, mpfr_t *A, size_t lda, int *ipiv,
                     size_t b, size_t B, oz2_lu2_stats *st)
{
    int rc = 0;
    double t0;
    size_t nsmax = (B + b - 1) / b;
    mpfr_t **Lis = (mpfr_t **)calloc(nsmax, sizeof(mpfr_t *));
    size_t *kbs = (size_t *)calloc(nsmax, sizeof(size_t));
    for (size_t K0 = 0; K0 < n && rc == 0; K0 += B) {
        size_t Bw = (K0 + B <= n) ? B : (n - K0), R1 = K0 + Bw;
        size_t ns = (Bw + b - 1) / b;
        /* ---- the outer block column, right-looking over inner panels */
        for (size_t s = 0; s < ns && rc == 0; s++) {
            size_t k0 = K0 + s * b, kb = (k0 + b <= R1) ? b : (R1 - k0), r0 = k0 + kb;
            kbs[s] = kb;
            if ((rc = do_panel(E, n, A, lda, ipiv, k0, kb, &Lis[s], st))) break;
            if (r0 < R1) {
                if ((rc = trsm_rows(E, A, lda, k0, kb, r0, R1, &Lis[s], st))) break;
                t0 = now_s();
                rc = mm(E, n - r0, R1 - r0, kb, A + r0 * lda + k0, lda, A + k0 * lda + r0, lda,
                        A + r0 * lda + r0, lda, MM_SUB);
                st->t_schur += now_s() - t0;
            }
        }
        if (rc == 0 && R1 < n && ns > 1 && getenv("LU2_OUTER_INV") && atoi(getenv("LU2_OUTER_INV"))) {
            /* ---- outer U12 = LB A12 by one product */
            t0 = now_s();
            mpfr_t *LB = mat_new(Bw, Bw, E->p);
            rc = outer_inverse(E, A, lda, K0, Bw, b, ns, Lis, kbs, LB);
            if (rc == 0) {
                env_t Eg = *E;
                Eg.xt = row_spread(Bw, Bw, LB, Bw) + 16;
                rc = mm_left_inplace(&Eg, Bw, n - R1, LB, Bw, A + K0 * lda + R1, lda);
            }
            mat_free(LB, Bw, Bw);
            st->t_trsm += now_s() - t0;
            if (rc == 0) {
                t0 = now_s();
                rc = mm(E, n - R1, n - R1, Bw, A + R1 * lda + K0, lda, A + K0 * lda + R1, lda,
                        A + R1 * lda + R1, lda, MM_SUB);
                st->t_schur += now_s() - t0;
            }
        } else if (rc == 0 && R1 < n) {
            /* ---- outer U12, blocked forward substitution (left-looking) */
            for (size_t s = 0; s < ns && rc == 0; s++) {
                size_t k0 = K0 + s * b, kb = kbs[s];
                if (s > 0) {
                    t0 = now_s();
                    rc = mm(E, kb, n - R1, k0 - K0, A + k0 * lda + K0, lda, A + K0 * lda + R1, lda,
                            A + k0 * lda + R1, lda, MM_SUB);
                    st->t_trsm += now_s() - t0;
                    if (rc) break;
                }
                rc = trsm_rows(E, A, lda, k0, kb, R1, n, &Lis[s], st);
            }
            /* ---- outer trailing update, inner dimension Bw */
            if (rc == 0) {
                t0 = now_s();
                rc = mm(E, n - R1, n - R1, Bw, A + R1 * lda + K0, lda, A + K0 * lda + R1, lda,
                        A + R1 * lda + R1, lda, MM_SUB);
                st->t_schur += now_s() - t0;
            }
        }
        for (size_t s = 0; s < ns; s++) { if (Lis[s]) mat_free(Lis[s], kbs[s], kbs[s]); Lis[s] = NULL; }
    }
    free(Lis); free(kbs);
    return rc;
}

int oz2_lu2(size_t n, mpfr_t *A, size_t lda, int *ipiv, size_t b,
            const oz2_opts *opts, const oz2_lu2_opts *lo, oz2_lu2_stats *st)
{
    oz2_opts def; oz2_lu2_opts ldef; oz2_lu2_stats sdef;
    if (!opts) { oz2_opts_default(&def); opts = &def; }
    if (!lo) { oz2_lu2_opts_default(&ldef); lo = &ldef; }
    if (!st) st = &sdef;
    memset(st, 0, sizeof *st);
    if (b == 0 || b > n) b = n;
    env_t E = { mpfr_get_prec(A[0]), opts, lo, 0, 0, 0 };
    double tstart = now_s();
    int rc;
    if (lo->form == OZ2_FORM_CROUT) {
        rc = lu2_crout(&E, n, A, lda, ipiv, b, st);
    } else {
        size_t B = lo->nb_outer > b ? (lo->nb_outer + b - 1) / b * b : b;
        rc = lu2_right(&E, n, A, lda, ipiv, b, B, st);
    }
    st->t_total = now_s() - tstart;
    return rc;
}
