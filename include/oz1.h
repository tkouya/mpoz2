/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz1.h -- multiple-precision GEMM by Ozaki scheme I on binary64 DGEMM.
 *
 * Every row of A (column of B) is given one shared exponent and turned into
 * a t-bit integer significand, exactly as in the Ozaki-II driver.  The
 * integer is then cut into s balanced w-bit slices, |slice| <= 2^(w-1), and
 *
 *     A B = sum_{i,j} A_i B_j 2^(...),
 *
 * every slice product A_i B_j being exact in binary64 when
 * g K 2^(2w-2) <= 2^53 (g = slice pairs summed inside one DGEMM).
 *
 * Slices of A are stored side by side along K (A_0 | A_1 | ...) and slices
 * of B stacked in reverse order (B_{s-1}; ...; B_0), so the g products of an
 * anti-diagonal i + j = d form ONE DGEMM of inner dimension g K:
 *     [A_i0 ... A_i1] [B_{d-i0}; ...; B_{d-i1}].
 * Anti-diagonals d <= s are kept ("truncated", error ~ s K 2^-t relative to
 * K rowmax colmax), or all of them ("exact": the exact product of the
 * quantised operands, the counterpart of the single-pass Ozaki-II CRT).
 * The partial sums are combined per output element by an int128 carry
 * chain, and C is rounded once into MPFR.
 *
 * Complex: shared exponent for both parts; per slice pair the 3M method
 *   T1 = Ar Br, T2 = Ai Bi, T3 = (Ar+Ai)(Br+Bi); Cr = T1-T2, Ci = T3-T1-T2,
 * all in exact integer arithmetic (the slice sums are exact, |.| <= 2^w).
 * The 2M trick of Ozaki-II is not available: it needs modular arithmetic.
 */
#ifndef OZ1_H
#define OZ1_H
#include <stddef.h>
#include <mpfr.h>
#include <mpc.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double t_split;   /* MPFR -> integer significands -> slices      */
    double t_gemm;    /* DGEMMs                                      */
    double t_acc;     /* DGEMM output -> int64 partial sums          */
    double t_out;     /* carry chain + rounding into MPFR            */
    long   ngemm;     /* DGEMM calls                                 */
    double flops;     /* 2 M N Kinner summed over the DGEMMs         */
    int    s, w, g, D;
} oz1_prof;

/* C(M,N) = A(M,K) B(K,N), row-major mpfr_t arrays.  t = internal
 * significand width (bits); exact != 0 keeps every anti-diagonal.
 * w = 0 picks the widest exact slice; g = 0 picks the largest group. */
int oz1_gemm(size_t M, size_t N, size_t K,
             const mpfr_t *A, size_t lda, const mpfr_t *B, size_t ldb,
             mpfr_t *C, size_t ldc, unsigned t, int exact, oz1_prof *pf);

int oz1_zgemm(size_t M, size_t N, size_t K,
              const mpc_t *A, size_t lda, const mpc_t *B, size_t ldb,
              mpc_t *C, size_t ldc, unsigned t, int exact, oz1_prof *pf);

/* accumulated over a process (for the LU drivers' reports) */
extern oz1_prof oz1_prof_total;

#ifdef __cplusplus
}
#endif
#endif
