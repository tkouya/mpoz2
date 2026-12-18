/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_complex.h -- complex multiple-precision GEMM and LU by Ozaki scheme II.
 *
 * ---------------------------------------------------------------------------
 * The 2M method  [Caday, arXiv:2609.05419]
 * ---------------------------------------------------------------------------
 * The algorithm below -- the A +/- s*Ai preprocessing, the requirement that
 * the modulus be a product of primes = 1 (mod 4), the hybrid fallback to 3M
 * when those run out, and the HERK corollary -- is due to
 *
 *   P. Caday, "The 2M Multiplication Algorithm for Complex Matrices",
 *   arXiv:2609.05419, 2026.
 *
 * See also, for complex Ozaki-II emulation on INT8 engines,
 *   Y. Uchino, Q. Ma, T. Imamura, K. Ozaki, P. L. Gutsche, "Emulation of
 *   Complex Matrix Multiplication based on the Chinese Remainder Theorem",
 *   arXiv:2512.08321, 2025.
 *
 * A complex product is a polynomial product modulo x^2 + 1.  Over the integers
 * x^2 + 1 is irreducible, so Karatsuba's three real products (the "3M method")
 * is the best one can do:
 *
 *     T1 = Ar Br,  T2 = Ai Bi,  T3 = (Ar+Ai)(Br+Bi)
 *     Cr = T1 - T2,            Ci = T3 - T1 - T2.
 *
 * Ozaki scheme II, however, never forms the real products directly: it forms
 * them modulo a set of small pairwise-coprime moduli m_l and reconstructs by
 * the CRT.  Modulo a modulus whose prime factors are all = 1 (mod 4), -1 is a
 * quadratic residue, so there is a j with j^2 = -1 (mod m) and
 *
 *     x^2 + 1 = (x - j)(x + j)   (mod m)
 *
 * splits.  The CRT over that factorisation turns one complex product into two
 * *independent* real products:
 *
 *     Ahat = Ar + j Ai,  Acheck = Ar - j Ai      (mod m)
 *     Chat = Ahat Bhat,  Ccheck = Acheck Bcheck  (mod m)   <-- 2 real GEMMs
 *     Cr = (Chat + Ccheck) / 2      (mod m)
 *     Ci = (Chat - Ccheck) / (2 j)  (mod m)
 *
 * Two real GEMMs per modulus instead of three: a 1.5x reduction of the O(n^3)
 * term, available only because the arithmetic is modular.  The residues stay
 * in [-(m-1)/2, (m-1)/2] exactly as in the real case, so neither the INT8 nor
 * the binary64 exactness bound changes.
 *
 * The price is that the modulus set is restricted.  For the binary64 back-end,
 * whose moduli are ~21-bit primes drawn from an effectively unlimited supply,
 * the restriction costs nothing (primes = 1 mod 4 have density 1/2 among the
 * primes, so the largest usable modulus shrinks by a fraction of a bit).  For
 * the INT8 back-end, whose cheap one-limb moduli are the prime powers <= 255,
 * only those built on primes = 1 (mod 4) qualify, and their product tops out
 * near 2^160 -- enough for t ~ 66 bits at K = 4096, i.e. binary64 but not DD.
 * Past that point the planner falls back per modulus (OZ2_Z2M_HYBRID), which
 * is a phenomenon with no counterpart in the real scheme.
 *
 * ---------------------------------------------------------------------------
 * Shared scaling, and why 4M is the accuracy reference
 * ---------------------------------------------------------------------------
 * Ozaki scheme II gives every row of A (column of B) one shared exponent and
 * converts the significands to t-bit integers against it.  Both 2M and 3M mix
 * real and imaginary parts *before* the product -- Ar +/- j Ai, Ar + Ai -- so
 * the two parts must share that exponent.  When |Ai| << |Ar| the imaginary
 * part is quantised against the real part's scale and loses
 * log2(|Ar|/|Ai|) bits of relative accuracy.  The 4M method has no such
 * coupling: its four products are formed and reconstructed separately and each
 * part carries its own exponent.  OZ2_Z4M is therefore provided both as a
 * performance baseline and as the accuracy reference for that regime.
 */
#ifndef OZ2_COMPLEX_H
#define OZ2_COMPLEX_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "oz2.h"
#include "oz2_lu2.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ method
 * All four plans are ONE Ozaki scheme II run over one modulus set, with one
 * rounding at the end.  What the plan changes is how many *modular* real
 * GEMMs (centered residues multiplied exactly by DGEMM, by an AMX/i8mm tile
 * kernel, or by INT8 tensor cores) are issued per modulus, and how many CRT
 * passes the output needs -- not the number of multiple-precision GEMM calls:
 *
 *     plan     real GEMMs per modulus   CRT passes   log2 P needed
 *     4M                4                   4        2t + log2 K + 2
 *     3M                3                   2        2t + log2 K + 3
 *     2M                2                   2        2t + log2 K + 3
 *
 * (4M keeps the real scheme's modulus bound because each of its four products
 * is a pure real product; the Cr = ArBr - AiBi subtraction happens after the
 * CRT, in MPFR.)
 */
typedef enum {
    /* 4 real Ozaki-II GEMMs, each with its own shared exponent. Slowest, and
     * the accuracy reference for matrices whose real and imaginary parts live
     * on very different scales. */
    OZ2_Z4M = 0,
    /* Karatsuba: 3 real GEMM planes per modulus, shared exponent. */
    OZ2_Z3M = 1,
    /* 2 real GEMM planes per modulus; every modulus must admit sqrt(-1).
     * Fails to build a context if the 2M-capable modulus set is too small
     * for the requested t. */
    OZ2_Z2M = 2,
    /* 2M on every modulus that admits sqrt(-1), 3M on the rest, chosen to
     * minimise total GEMM planes. Never fails where OZ2_Z3M would succeed. */
    OZ2_Z2M_HYBRID = 3
} oz2_zmethod;

const char *oz2_zmethod_name(oz2_zmethod mth);

/* ----------------------------------------------------------------- context */
/* Per-modulus complex data. `two_m` selects the plan for this modulus. */
typedef struct {
    uint32_t j;       /* a square root of -1 mod m (0 if none / 3M modulus)  */
    uint32_t inv2;    /* 2^{-1} mod m                                        */
    uint32_t inv2j;   /* (2j)^{-1} mod m                                     */
    uint8_t  two_m;   /* 1 => this modulus uses the 2M plan, 0 => 3M         */
} oz2_zmod;

typedef struct {
    oz2_ctx    *rc;       /* the underlying real context (moduli, CRT tables) */
    oz2_zmod   *zm;       /* [rc->L]                                          */
    oz2_zmethod method;   /* method actually realised                         */
    int         n2m;      /* number of moduli on the 2M plan                  */
    int         n3m;      /* number of moduli on the 3M plan                  */
    int         zplanes;  /* total real GEMM planes = 2*n2m + 3*n3m           */
    double      bits_2m;  /* log2 of the product of the 2M-plan moduli        */
} oz2_zctx;

/* Build a complex context able to reconstruct both Cr and Ci exactly for an
 * inner dimension K and a t-bit internal significand.  `mth` selects the plan;
 * OZ2_Z4M builds a plain real context (the driver then runs four real GEMMs).
 * Returns NULL if no modulus set satisfies the request. */
oz2_zctx *oz2_zctx_new(size_t K, unsigned t_bits, oz2_backend backend,
                       oz2_zmethod mth);
/* Honouring oz2_opts (backend, slicing is not used by the complex driver). */
oz2_zctx *oz2_zctx_new_opts(size_t M, size_t N, size_t K, unsigned t_bits,
                            const oz2_opts *o, oz2_zmethod mth);
void      oz2_zctx_free(oz2_zctx *zc);
void      oz2_zctx_report(const oz2_zctx *zc, FILE *fp);

/* Largest internal significand width t (bits) reachable with a *pure* 2M
 * modulus set on this backend, i.e. the point past which OZ2_Z2M fails and
 * OZ2_Z2M_HYBRID starts mixing in 3M moduli.  0 if 2M is impossible. */
unsigned oz2_zctx_max_t_2m(size_t K, oz2_backend backend);
/* Same for the one-limb (single GEMM plane) moduli only -- the quantity that
 * actually governs INT8 cost, since a two-limb modulus costs three planes. */
unsigned oz2_zctx_max_t_2m_1limb(size_t K, oz2_backend backend);

/* --------------------------------------------------------------- profiling */
typedef struct {
    double t_split;   /* mpc_t -> shared-exponent integer significands */
    double t_res;     /* significands -> per-modulus dense residues    */
    double t_gemm;    /* the real GEMMs                                */
    double t_red;     /* GEMM output -> residues of Cr and Ci          */
    double t_crt;     /* CRT reconstruction and output                 */
    double t_total;
    double gemm_ops;  /* 2*M*N*K per real GEMM plane                   */
    int    planes;    /* real GEMM planes actually executed            */
} oz2_zprof;

/* -------------------------------------------------------------------- gemm */
/* C(M,N) = A(M,K) * B(K,N), all row-major arrays of mpc_t.
 * lda/ldb/ldc are element (not byte) row strides. Returns 0 on success. */
int oz2_zgemm(size_t M, size_t N, size_t K,
              const mpc_t *A, size_t lda,
              const mpc_t *B, size_t ldb,
              mpc_t *C, size_t ldc,
              oz2_zmethod mth, const oz2_opts *opts);

int oz2_zgemm_ctx(oz2_zctx *zc,
                  size_t M, size_t N, size_t K,
                  const mpc_t *A, size_t lda,
                  const mpc_t *B, size_t ldb,
                  mpc_t *C, size_t ldc,
                  const oz2_opts *opts);

/* Same, filling a phase-timing record (pass NULL to ignore). */
int oz2_zgemm_ctx_prof(oz2_zctx *zc,
                       size_t M, size_t N, size_t K,
                       const mpc_t *A, size_t lda,
                       const mpc_t *B, size_t ldb,
                       mpc_t *C, size_t ldc,
                       const oz2_opts *opts, oz2_zprof *prof);

/* Plain MPC reference product, accumulated at prec+extra bits (OpenMP). */
void oz2_zgemm_ref(size_t M, size_t N, size_t K,
                   const mpc_t *A, size_t lda,
                   const mpc_t *B, size_t ldb,
                   mpc_t *C, size_t ldc, mpfr_prec_t extra);

/* -------------------------------------------------------------------- herk
 * C(n,n) = A(n,k) A(n,k)^H, written in full (C is Hermitian, so the upper
 * triangle is the conjugate of the lower).
 *
 * On the 2M plan this costs ONE real GEMM per modulus rather than two: with
 * B = A^H the second 2M product is the transpose of the first, so both halves
 * come out of a single rectangular product [Caday, arXiv:2609.05419].  The
 * 3M/4M baseline uses the symmetry-aware formulation -- two real SYRKs for
 * Cr = Ar Ar^T + Ai Ai^T plus one real GEMM for the antisymmetric
 * Ci = Ai Ar^T - (Ai Ar^T)^T -- which is 4 n^2 k against 2M's 2 n^2 k.
 * Karatsuba buys nothing for HERK, so OZ2_Z3M and OZ2_Z4M coincide here. */
int oz2_zherk(size_t n, size_t k,
              const mpc_t *A, size_t lda,
              mpc_t *C, size_t ldc,
              oz2_zmethod mth, const oz2_opts *opts);

int oz2_zherk_ctx(oz2_zctx *zc, size_t n, size_t k,
                  const mpc_t *A, size_t lda,
                  mpc_t *C, size_t ldc, const oz2_opts *opts);

int oz2_zherk_ctx_prof(oz2_zctx *zc, size_t n, size_t k,
                       const mpc_t *A, size_t lda,
                       mpc_t *C, size_t ldc,
                       const oz2_opts *opts, oz2_zprof *prof);

/* Plain MPC reference, accumulated at prec+extra bits (OpenMP). */
void oz2_zherk_ref(size_t n, size_t k, const mpc_t *A, size_t lda,
                   mpc_t *C, size_t ldc, mpfr_prec_t extra);

/* ------------------------------------------------------------------ potrf
 * Blocked lower Cholesky A = L L^H, in place: on return the lower triangle
 * of A holds L and the strict upper triangle is untouched.  The O(n^3) part
 * is the Schur update A22 <- A22 - L21 L21^H, i.e. exactly a HERK, so this
 * is where the 2M advantage of oz2_zherk() lands.
 * Returns 0, or -k-1 if the k-th leading minor is not positive definite. */
int oz2_zpotrf(size_t n, mpc_t *A, size_t lda, size_t b,
               oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts);

int oz2_zpotrf_timed(size_t n, mpc_t *A, size_t lda, size_t b,
                     oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts,
                     double *t_panel, double *t_schur, oz2_zprof *acc);

/* Cholesky with the panel on Ozaki-II products as well (LU2-style):
 * only the b x b diagonal block is factored in MPC, L21 = A21 L11^{-H} is one
 * ZGEMM, panels inside an outer block of width B (multiple of b, 0 => b) are
 * updated left-looking by ZGEMM, and the trailing HERK has inner dimension B.
 * Same in-place layout and return codes as oz2_zpotrf(). */
typedef struct {
    double t_setup;   /* contexts and workspaces                       */
    double t_fact;    /* b x b diagonal blocks (MPC)                    */
    double t_inv;     /* L11^{-1} (MPC)                                 */
    double t_l21;     /* L21 = A21 L11^{-H} (ZGEMM)                     */
    double t_inner;   /* left-looking updates inside outer blocks (ZGEMM)*/
    double t_schur;   /* trailing HERK                                  */
    double t_total;
} oz2_zpotrf2_stats;
int oz2_zpotrf2(size_t n, mpc_t *A, size_t lda, size_t b, size_t B,
                oz2_zmethod mth, const oz2_opts *opts);
int oz2_zpotrf2_timed(size_t n, mpc_t *A, size_t lda, size_t b, size_t B,
                      oz2_zmethod mth, const oz2_opts *opts,
                      oz2_zpotrf2_stats *st, oz2_zprof *acc);

/* Solve L L^H x = b in place (x holds b on input). */
void oz2_zpotrf_solve(size_t n, const mpc_t *L, size_t ld, mpc_t *x);

/* ---------------------------------------------------------------------- LU */
/* Blocked right-looking LU with partial pivoting on |a_ij|, complex.
 * A is n x n row-major mpc_t, overwritten with L (unit lower) and U.
 * b is the panel width (0 => n). `schur` selects the Schur-update engine;
 * with OZ2_LU_SCHUR_OZAKI the update runs through oz2_zgemm_ctx() with the
 * method `mth`. Returns 0, or -1 on an exact-zero pivot. */
int oz2_zlu(size_t n, mpc_t *A, size_t lda, int *ipiv, size_t b,
            oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts);

int oz2_zlu_timed(size_t n, mpc_t *A, size_t lda, int *ipiv, size_t b,
                  oz2_lu_schur schur, oz2_zmethod mth, const oz2_opts *opts,
                  double *t_panel, double *t_schur, oz2_zprof *acc);

/* x holds b on input, the solution on output. */
void oz2_zlu_solve(size_t n, const mpc_t *LU, size_t ld, const int *ipiv,
                   mpc_t *x);

/* ------------------------------------------------------------------ lu2
 * Complex LU with partial pivoting where the panel (pivot prediction +
 * L_b = B_b U_t^{-1}), the U12 solve (L_t^{-1} A12) and the trailing
 * updates all use the complex Ozaki-II product with plan `mth`.
 * See include/oz2_lu2.h; the factors are compatible with oz2_zlu_solve(). */
int oz2_zlu2(size_t n, mpc_t *A, size_t lda, int *ipiv, size_t b, oz2_zmethod mth,
             const oz2_opts *opts, const oz2_lu2_opts *lo, oz2_lu2_stats *st);

#ifdef __cplusplus
}
#endif
#endif /* OZ2_COMPLEX_H */
