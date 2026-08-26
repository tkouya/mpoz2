/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_mp_io.c -- binary64 / DD / TD / QD input-output wrappers around
 * oz2_gemm().  DD/TD/QD matrices are plain row-major arrays of
 * double[2]/double[3]/double[4] "expansions" (hi, lo, ...), the exact
 * memory layout shared by dtq's c_dd/c_td/c_qd C API (include/qd/c_dd.h
 * etc.) and gdtq's gdd_real/gtd_real/gqd_real (double2/double3/double4).
 *
 * No dtq/gdtq function is called here: the conversion to/from mpfr_t is
 * done purely with MPFR (exact double extraction + exact residual
 * subtraction), which is sufficient because dd/td/qd "expansions" are,
 * by construction, ordinary sums of doubles with strictly decreasing
 * magnitude.  This keeps the CPU library free of any dtq dependency.
 *
 * Target working precision for an n-double expansion is n*53 bits,
 * matching the convention already used in this project (README/
 * ozaki2_mp_note.tex: DD~106, TD~159, QD~212 bit).
 */
#include <stdlib.h>
#include <mpfr.h>
#include "oz2.h"

static void oz2_expansion_from_mpfr(double *x, int n, mpfr_srcptr v)
{
    mpfr_t r;
    mpfr_init2(r, mpfr_get_prec(v) + 64);
    mpfr_set(r, v, MPFR_RNDN);
    for (int i = 0; i < n; i++) {
        x[i] = mpfr_get_d(r, MPFR_RNDN);
        if (i + 1 < n) mpfr_sub_d(r, r, x[i], MPFR_RNDN); /* exact */
    }
    mpfr_clear(r);
}

static void oz2_expansion_to_mpfr(mpfr_ptr v, const double *x, int n)
{
    mpfr_t acc;
    mpfr_init2(acc, mpfr_get_prec(v) + 64);
    mpfr_set_d(acc, x[0], MPFR_RNDN);              /* exact */
    for (int i = 1; i < n; i++) mpfr_add_d(acc, acc, x[i], MPFR_RNDN); /* exact */
    mpfr_set(v, acc, MPFR_RNDN);
    mpfr_clear(acc);
}

__attribute__((unused))
static int oz2_gemm_expansion(int n, size_t M, size_t N, size_t K,
                               const double *A, size_t lda,
                               const double *B, size_t ldb,
                               double *C, size_t ldc,
                               const oz2_opts *opts)
{
    if (M == 0 || N == 0 || K == 0) return -1;
    unsigned prec = (unsigned)n * 53u;

    /* Phase 6: if the caller left opts unset, auto-select the backend
     * (README.md crossover calibration) instead of always defaulting to
     * OZ2_AMX_INT8; an explicit opts->backend is always honoured as-is. */
    oz2_opts auto_opts;
    if (!opts) {
        oz2_opts_default(&auto_opts);
        auto_opts.backend = oz2_auto_select(M > N ? M : N, prec);
        opts = &auto_opts;
    }

    mpfr_t *Am = malloc(M * K * sizeof(mpfr_t));
    mpfr_t *Bm = malloc(K * N * sizeof(mpfr_t));
    mpfr_t *Cm = malloc(M * N * sizeof(mpfr_t));
    if (!Am || !Bm || !Cm) { free(Am); free(Bm); free(Cm); return -1; }

    for (size_t i = 0; i < M; i++)
        for (size_t h = 0; h < K; h++) {
            mpfr_init2(Am[i * K + h], prec);
            oz2_expansion_to_mpfr(Am[i * K + h], A + (i * lda + h) * (size_t)n, n);
        }
    for (size_t h = 0; h < K; h++)
        for (size_t j = 0; j < N; j++) {
            mpfr_init2(Bm[h * N + j], prec);
            oz2_expansion_to_mpfr(Bm[h * N + j], B + (h * ldb + j) * (size_t)n, n);
        }
    for (size_t e = 0; e < M * N; e++) mpfr_init2(Cm[e], prec);

    int rc = oz2_gemm(M, N, K, Am, K, Bm, N, Cm, N, opts);

    if (rc == 0)
        for (size_t i = 0; i < M; i++)
            for (size_t j = 0; j < N; j++)
                oz2_expansion_from_mpfr(C + (i * ldc + j) * (size_t)n, n, Cm[i * N + j]);

    for (size_t e = 0; e < M * K; e++) mpfr_clear(Am[e]);
    for (size_t e = 0; e < K * N; e++) mpfr_clear(Bm[e]);
    for (size_t e = 0; e < M * N; e++) mpfr_clear(Cm[e]);
    free(Am); free(Bm); free(Cm);
    return rc;
}

/* These now use the DIRECT expansion path (oz2_gemm_exp): the expansion is
 * converted straight to the internal fixed-point form, with no mpfr_t
 * intermediate and no per-element heap allocation. The former MPFR round
 * trip (oz2_gemm_expansion, kept below for reference/debugging) cost
 * several times the GEMM itself at DD/TD/QD precision. */
int oz2_gemm_d(size_t M, size_t N, size_t K,
               const double *A, size_t lda,
               const double *B, size_t ldb,
               double *C, size_t ldc, const oz2_opts *opts)
{
    return oz2_gemm_exp(M, N, K, A, lda, B, ldb, C, ldc, 1, opts);
}

int oz2_gemm_dd(size_t M, size_t N, size_t K,
                const double (*A)[2], size_t lda,
                const double (*B)[2], size_t ldb,
                double (*C)[2], size_t ldc, const oz2_opts *opts)
{
    return oz2_gemm_exp(M, N, K, (const double *)A, lda,
                        (const double *)B, ldb, (double *)C, ldc, 2, opts);
}

int oz2_gemm_td(size_t M, size_t N, size_t K,
                const double (*A)[3], size_t lda,
                const double (*B)[3], size_t ldb,
                double (*C)[3], size_t ldc, const oz2_opts *opts)
{
    return oz2_gemm_exp(M, N, K, (const double *)A, lda,
                        (const double *)B, ldb, (double *)C, ldc, 3, opts);
}

int oz2_gemm_qd(size_t M, size_t N, size_t K,
                const double (*A)[4], size_t lda,
                const double (*B)[4], size_t ldb,
                double (*C)[4], size_t ldc, const oz2_opts *opts)
{
    return oz2_gemm_exp(M, N, K, (const double *)A, lda,
                        (const double *)B, ldb, (double *)C, ldc, 4, opts);
}
