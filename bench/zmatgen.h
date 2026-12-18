/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* zmatgen.h -- complex test-matrix generators for the Ozaki-II benchmarks.
 *
 * Two axes are varied independently, because they govern different things:
 *
 *   kappa(A)                 -> the forward error of the solve (kappa * u)
 *   the element exponent range -> how many moduli the scheme needs
 *
 * The second axis is specific to Ozaki scheme II and, in the complex case,
 * decides where the 2M modulus supply runs out and the planner has to mix in
 * 3M.  It is driven by ZMAT_OZRAND's phi.
 *
 * Everything is generated at a *working precision of the caller's choosing*,
 * typically higher than the precision the benchmark then solves at, so that
 * the matrix the solver sees is a faithfully rounded version of a well
 * defined mathematical object rather than an artefact of the generator.
 */
#ifndef ZMATGEN_H
#define ZMATGEN_H

#include <stddef.h>
#include <mpfr.h>
#include <mpc.h>

typedef enum {
    ZMAT_RANDSVD = 0,  /* A = U diag(sigma) V^H, sigma_i = kappa^-((i-1)/(n-1)) */
    ZMAT_KMS,          /* Hermitian positive definite Toeplitz, A_ij = rho^(i-j) */
    ZMAT_CAUCHY,       /* C_ij = 1/(x_i - y_j), Gaussian-integer nodes           */
    ZMAT_OZRAND,       /* a = (rand-0.5) * exp(phi * randn), per part            */
    ZMAT_NEARREAL,     /* A = Ar + i*eps*Ai                                      */
    ZMAT_VANDER,       /* V_ij = z_i^(j-1), nodes on an arc of half-width alpha  */
    ZMAT_HILBERT,      /* H_ij = 1/(i + j - 1 + i*c)                             */
    ZMAT_WILKINSON,    /* complex Wilkinson growth matrix                        */
    ZMAT_HPD_RANDSVD,  /* A = U diag(lambda) U^H, lambda_i > 0: HPD, exact kappa  */
    ZMAT_TOEPLITZ_SPD, /* Hermitian PD Toeplitz from the symbol (2-2cos t)^k      */
    ZMAT_NKINDS
} zmat_kind;

typedef struct {
    zmat_kind kind;
    double    kappa;    /* RANDSVD target condition number                    */
    double    rho_abs;  /* KMS |rho| (< 1)                                    */
    double    rho_arg;  /* KMS arg(rho), radians                              */
    double    phi_r;    /* OZRAND exponent spread, real part                  */
    double    phi_i;    /* OZRAND exponent spread, imaginary part             */
    double    eps;      /* NEARREAL imaginary scale                           */
    double    alpha;    /* VANDER arc half-width, radians (pi => full circle) */
    double    cshift;   /* HILBERT complex shift c                            */
    int       cauchy_circle; /* CAUCHY node layout: 0 = two interleaved runs
                         * of Gaussian integers along the real axis; 1 = two
                         * concentric circles (|z| = 1 and 2).  Both are
                         * exponentially ill-conditioned in n -- a Cauchy
                         * matrix on separated node sets has exponentially
                         * decaying singular values, which is exactly what
                         * makes it low-rank compressible -- so use this
                         * family as a kappa ladder at n <~ 48, not as a
                         * large-n performance case.                        */
    int       nref;     /* RANDSVD: 0 => full Haar (Gram-Schmidt on a complex
                         * Gaussian, O(n^3)); k > 0 => k random Householder
                         * reflectors per side, O(k n^2). The singular values
                         * are exactly as prescribed either way; only the
                         * distribution of the singular *vectors* differs.  */
    int       tk;       /* TOEPLITZ_SPD: symbol exponent k; kappa ~ n^(2k).
                         * k = 1 is the discrete Laplacian tridiag(-1,2,-1).   */
    double    twist;    /* TOEPLITZ_SPD: theta in A_ij = t_{i-j} e^{i theta (i-j)},
                         * a unitary diagonal similarity that makes the matrix
                         * genuinely complex without moving its eigenvalues.   */
    unsigned long seed;
} zmat_opts;

void zmat_opts_default(zmat_opts *o, zmat_kind kind);

/* A short label describing this matrix, e.g. "randsvd(kappa=1e+16)". */
const char *zmat_label(const zmat_opts *o, char *buf, size_t bufsz);

/* Fill the n x n row-major matrix A (already mpc_init2'd at precision p).
 * Returns 0 on success. */
int zmat_gen(mpc_t *A, size_t n, size_t lda, const zmat_opts *o);

/* The condition number the construction guarantees, or -1 when the family
 * has no closed form (then use zmat_kappa1()). */
double zmat_kappa_exact(size_t n, const zmat_opts *o);

/* The exact inverse of the KMS matrix, which is tridiagonal:
 *
 *   A^{-1} = 1/(1-|rho|^2) *
 *       [  1        -conj(rho)                              ]
 *       [ -rho       1+|rho|^2   -conj(rho)                 ]
 *       [            ...          ...         ...           ]
 *       [                        -rho      1+|rho|^2  -conj(rho) ]
 *       [                                   -rho         1   ]
 *
 * Writes it into Ainv (n x n row-major, already mpc_init2'd).  Only defined
 * for o->kind == ZMAT_KMS; returns -1 otherwise.  Gives the KMS family an
 * exact reference that owes nothing to a factorisation. */
int zmat_kms_inv(mpc_t *Ainv, size_t n, size_t lda, const zmat_opts *o);

/* kappa_1(A) = ||A||_1 ||A^{-1}||_1 by explicit high-precision inversion.
 * O(n^3); intended for n up to a few hundred. Returns -1 if A is singular
 * to the working precision. */
double zmat_kappa1(const mpc_t *A, size_t n, size_t lda, mpfr_prec_t wp);

/* Reference right-hand side.  x is set to a fixed Gaussian-integer vector
 * (components drawn from a small range, so it is exactly representable at
 * any reasonable precision) and b = A x is accumulated at precision
 * `wp` >= prec(b) and then rounded into b.  The exact solution of A x = b is
 * therefore x up to the single rounding of b, i.e. up to kappa(A) * u -- the
 * same floor any solver is subject to. */
void zmat_rhs(const mpc_t *A, size_t n, size_t lda, mpc_t *x, mpc_t *b,
              mpfr_prec_t wp, unsigned long seed);

/* ||xc - x|| / ||x||, infinity norm over the complex modulus. */
double zmat_fwd_err(const mpc_t *xc, const mpc_t *x, size_t n);

/* ||b - A xc||_inf / (||A||_inf ||xc||_inf), accumulated at precision wp. */
double zmat_rel_resid(const mpc_t *A, size_t n, size_t lda,
                      const mpc_t *xc, const mpc_t *b, mpfr_prec_t wp);

/* log2 of the ratio between the largest and smallest nonzero |element|.
 * This is the "exponent range" axis: it, not kappa, drives how many moduli
 * Ozaki scheme II needs. */
double zmat_exp_range(const mpc_t *A, size_t n, size_t lda);

/* GEPP growth factor: max_ij |U_ij| / max_ij |A_ij|, where LU is the
 * factorisation in place and A the original matrix.  For the Wilkinson
 * family this is the quantity that reaches 2^(n-1) in the real case. */
double zmat_growth(const mpc_t *A, const mpc_t *LU, size_t n, size_t lda);

/* The quantity Ozaki scheme II actually cares about: the largest, over rows,
 * of (max exponent - min exponent) within one row, taken over both parts.
 * A row's significands are integerised against a single shared exponent, so
 * an element `s' bits below the row maximum keeps only t - s of the t bits.
 * Holding accuracy fixed therefore costs t -> t + s, i.e. more moduli.
 * `quantile` in (0,1] reports that quantile over rows instead of the max
 * (1.0 = the maximum); the maximum alone is dominated by single outliers. */
double zmat_row_exp_range(const mpc_t *A, size_t n, size_t lda, double quantile);

#endif /* ZMATGEN_H */
