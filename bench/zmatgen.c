/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* zmatgen.c -- complex test-matrix generators (see zmatgen.h). */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "zmatgen.h"
#include "oz2_complex.h"

/* ------------------------------------------------------------------ setup */
void zmat_opts_default(zmat_opts *o, zmat_kind kind)
{
    memset(o, 0, sizeof *o);
    o->kind    = kind;
    o->kappa   = 1e16;
    o->rho_abs = 0.99;
    o->rho_arg = 0.3;
    o->phi_r   = 0.5;
    o->phi_i   = 0.5;
    o->eps     = 1e-8;
    o->alpha   = 3.14159265358979323846;
    o->cshift  = 0.25;
    o->nref    = 0;
    o->tk      = 2;
    o->twist   = 0.4;
    o->seed    = 20260923u;
}

const char *zmat_label(const zmat_opts *o, char *buf, size_t bufsz)
{
    switch (o->kind) {
    case ZMAT_RANDSVD:
        snprintf(buf, bufsz, "randsvd(k=%.0e%s)", o->kappa,
                 o->nref ? ",refl" : ""); break;
    case ZMAT_KMS:
        snprintf(buf, bufsz, "kms(|rho|=%.6g)", o->rho_abs); break;
    case ZMAT_CAUCHY:
        snprintf(buf, bufsz, "cauchy(%s)", o->cauchy_circle ? "circle" : "line");
        break;
    case ZMAT_OZRAND:
        snprintf(buf, bufsz, "ozrand(phi=%.3g/%.3g)", o->phi_r, o->phi_i); break;
    case ZMAT_NEARREAL:
        snprintf(buf, bufsz, "nearreal(eps=%.0e)", o->eps); break;
    case ZMAT_VANDER:
        snprintf(buf, bufsz, "vander(alpha=%.3g)", o->alpha); break;
    case ZMAT_HILBERT:
        snprintf(buf, bufsz, "hilbert(c=%.3g)", o->cshift); break;
    case ZMAT_WILKINSON:
        snprintf(buf, bufsz, "wilkinson"); break;
    case ZMAT_HPD_RANDSVD:
        snprintf(buf, bufsz, "hpdrandsvd(k=%.0e%s)", o->kappa,
                 o->nref ? ",refl" : ""); break;
    case ZMAT_TOEPLITZ_SPD:
        snprintf(buf, bufsz, "toeplitz(k=%d)", o->tk); break;
    default: snprintf(buf, bufsz, "?"); break;
    }
    return buf;
}

/* ---------------------------------------------------------------- randoms */
/* one standard normal deviate, Box-Muller (the sine half is discarded).
 * `twopi` must hold 2*pi at the working precision; recomputing it per call
 * costs more than the rest of the routine put together. */
static void zrandn(mpfr_ptr out, gmp_randstate_t st, mpfr_srcptr twopi,
                   mpfr_t u1, mpfr_t u2, mpfr_t w)
{
    do { mpfr_urandomb(u1, st); } while (mpfr_zero_p(u1));
    mpfr_urandomb(u2, st);
    mpfr_log(w, u1, MPFR_RNDN);
    mpfr_mul_si(w, w, -2, MPFR_RNDN);
    mpfr_sqrt(w, w, MPFR_RNDN);
    mpfr_mul(u2, u2, twopi, MPFR_RNDN);
    mpfr_cos(u2, u2, MPFR_RNDN);
    mpfr_mul(out, w, u2, MPFR_RNDN);
}

/* Per-thread RNG scratch.  gmp_randstate_t is not thread-safe, so each
 * thread gets its own stream, deterministically derived from the seed and
 * the thread index: the matrix depends on the thread count, but it is
 * reproducible for a given (seed, thread count) and the statistics do not
 * change.  The O(n^2) generators are otherwise a serial bottleneck -- at
 * n = 4096 a single-threaded Box-Muller sweep costs minutes. */
typedef struct {
    gmp_randstate_t st;
    mpfr_t u1, u2, w, g, e, twopi;
} zrng;

static void zrng_init(zrng *r, unsigned long seed, int id, mpfr_prec_t p)
{
    gmp_randinit_default(r->st);
    gmp_randseed_ui(r->st, seed + 0x9e3779b9u * (unsigned long)(id + 1));
    mpfr_init2(r->u1, p); mpfr_init2(r->u2, p); mpfr_init2(r->w, p);
    mpfr_init2(r->g, p);  mpfr_init2(r->e, p);  mpfr_init2(r->twopi, p);
    mpfr_const_pi(r->twopi, MPFR_RNDN);
    mpfr_mul_2ui(r->twopi, r->twopi, 1, MPFR_RNDN);
}
static void zrng_clear(zrng *r)
{
    gmp_randclear(r->st);
    mpfr_clear(r->u1); mpfr_clear(r->u2); mpfr_clear(r->w);
    mpfr_clear(r->g);  mpfr_clear(r->e);  mpfr_clear(r->twopi);
}

/* uniform in [-0.5, 0.5) */
static void zrandu(mpfr_ptr out, gmp_randstate_t st)
{
    mpfr_urandomb(out, st);
    mpfr_sub_d(out, out, 0.5, MPFR_RNDN);
}

/* ----------------------------------------------- Haar unitary (Householder)
 * Q from the Householder QR of a complex Gaussian matrix, with the column
 * phases fixed so that R has a positive real diagonal -- the standard
 * construction that makes Q exactly Haar-distributed on U(n).
 *
 * Everything is column-major here: the reflector application sweeps whole
 * columns, which is both the natural memory order and the parallel axis. */
typedef struct { mpc_t *W; mpc_t *tau; mpfr_t *bet; size_t n; mpfr_prec_t p; } zhh;

static mpc_t *zmc_alloc(size_t n, mpfr_prec_t p)
{
    mpc_t *v = (mpc_t *)malloc(n * sizeof(mpc_t));
    if (!v) return NULL;
    for (size_t i = 0; i < n; i++) mpc_init2(v[i], p);
    return v;
}
static void zmc_free(mpc_t *v, size_t n)
{ if (!v) return; for (size_t i = 0; i < n; i++) mpc_clear(v[i]); free(v); }

/* Apply H = I - beta v v^H (v in W[k..n) of column kc) to columns [j0, j1)
 * of the column-major matrix X, rows [k, n). */
static void zapply_reflector(mpc_t *X, size_t ldx, size_t n, size_t k,
                             const mpc_t *v, mpfr_srcptr beta,
                             size_t j0, size_t j1, mpfr_prec_t p)
{
#pragma omp parallel
    {
        mpc_t s, t; mpc_init2(s, p); mpc_init2(t, p);
#pragma omp for schedule(static)
        for (long jj = (long)j0; jj < (long)j1; jj++) {
            mpc_t *col = X + (size_t)jj * ldx;
            mpc_set_ui(s, 0, MPC_RNDNN);
            for (size_t i = k; i < n; i++) {         /* s = v^H x */
                mpc_conj(t, v[i], MPC_RNDNN);
                mpc_mul(t, t, col[i], MPC_RNDNN);
                mpc_add(s, s, t, MPC_RNDNN);
            }
            mpc_mul_fr(s, s, beta, MPC_RNDNN);
            for (size_t i = k; i < n; i++) {         /* x -= s v */
                mpc_mul(t, s, v[i], MPC_RNDNN);
                mpc_sub(col[i], col[i], t, MPC_RNDNN);
            }
        }
        mpc_clear(s); mpc_clear(t);
    }
}

/* Q <- an n x n Haar unitary, column-major, precision p.
 * `nref` > 0 limits the construction to that many reflectors (cheap but no
 * longer Haar); 0 uses all n-1. */
static int zhaar(mpc_t *Q, size_t n, mpfr_prec_t p, gmp_randstate_t st, int nref)
{
    const size_t nr = (nref > 0 && (size_t)nref < n) ? (size_t)nref : (n ? n - 1 : 0);
    mpc_t *V = zmc_alloc(n * nr, p);                 /* the reflectors    */
    mpfr_t *bet = (mpfr_t *)malloc(nr * sizeof(mpfr_t));
    mpc_t *ph = zmc_alloc(nr ? nr : 1, p);           /* column phases     */
    mpc_t *G = zmc_alloc(n * n, p);                  /* the Gaussian      */
    if (!V || !bet || !ph || !G) goto fail;
    for (size_t i = 0; i < nr; i++) mpfr_init2(bet[i], p);

    {   /* complex Gaussian, column-major */
        unsigned long sd = gmp_urandomm_ui(st, 1u << 30);
#pragma omp parallel
        {
            int id = 0;
#ifdef _OPENMP
            id = omp_get_thread_num();
#endif
            zrng r; zrng_init(&r, sd, id, p);
#pragma omp for schedule(static)
            for (long e = 0; e < (long)(n * n); e++) {
                zrandn(mpc_realref(G[e]), r.st, r.twopi, r.u1, r.u2, r.w);
                zrandn(mpc_imagref(G[e]), r.st, r.twopi, r.u1, r.u2, r.w);
            }
            zrng_clear(&r);
        }
    }

    {
        mpfr_t nrm, a1, tmp;
        mpc_t sig, t;
        mpfr_init2(nrm, p); mpfr_init2(a1, p); mpfr_init2(tmp, p);
        mpc_init2(sig, p); mpc_init2(t, p);
        for (size_t k = 0; k < nr; k++) {
            mpc_t *col = G + k * n, *v = V + k * n;
            /* nrm = || col[k:n] || */
            mpfr_set_zero(nrm, 1);
            for (size_t i = k; i < n; i++) {
                mpfr_sqr(tmp, mpc_realref(col[i]), MPFR_RNDN);
                mpfr_add(nrm, nrm, tmp, MPFR_RNDN);
                mpfr_sqr(tmp, mpc_imagref(col[i]), MPFR_RNDN);
                mpfr_add(nrm, nrm, tmp, MPFR_RNDN);
            }
            mpfr_sqrt(nrm, nrm, MPFR_RNDN);
            /* sigma = nrm * col[k]/|col[k]| (nrm if col[k] = 0) */
            mpc_abs(a1, col[k], MPFR_RNDN);
            if (mpfr_zero_p(a1)) mpc_set_fr(sig, nrm, MPC_RNDNN);
            else { mpfr_div(tmp, nrm, a1, MPFR_RNDN);
                   mpc_mul_fr(sig, col[k], tmp, MPC_RNDNN); }
            /* v = col; v[k] += sigma;  beta = 2 / (v^H v) = 1/(nrm*(nrm+|c_k|)) */
            for (size_t i = 0; i < n; i++)
                if (i < k) mpc_set_ui(v[i], 0, MPC_RNDNN);
                else       mpc_set(v[i], col[i], MPC_RNDNN);
            mpc_add(v[k], v[k], sig, MPC_RNDNN);
            mpfr_add(tmp, nrm, a1, MPFR_RNDN);
            mpfr_mul(tmp, tmp, nrm, MPFR_RNDN);
            if (mpfr_zero_p(tmp)) mpfr_set_zero(bet[k], 1);
            else { mpfr_set_ui(bet[k], 1, MPFR_RNDN);
                   mpfr_div(bet[k], bet[k], tmp, MPFR_RNDN); }
            /* R_kk = -sigma; the phase that makes it positive real */
            mpc_neg(t, sig, MPC_RNDNN);
            mpc_abs(tmp, t, MPFR_RNDN);
            if (mpfr_zero_p(tmp)) mpc_set_ui(ph[k], 1, MPC_RNDNN);
            else { mpfr_ui_div(tmp, 1, tmp, MPFR_RNDN);
                   mpc_mul_fr(ph[k], t, tmp, MPC_RNDNN); }
            /* update the trailing columns */
            if (k + 1 < n)
                zapply_reflector(G, n, n, k, v, bet[k], k + 1, n, p);
        }
        mpfr_clear(nrm); mpfr_clear(a1); mpfr_clear(tmp);
        mpc_clear(sig); mpc_clear(t);
    }

    /* Q = H_0 ... H_{nr-1} I : apply in reverse to the identity */
#pragma omp parallel for schedule(static)
    for (long j = 0; j < (long)n; j++)
        for (size_t i = 0; i < n; i++)
            mpc_set_ui(Q[(size_t)j * n + i], (i == (size_t)j) ? 1 : 0, MPC_RNDNN);
    for (size_t kk = nr; kk-- > 0; )
        zapply_reflector(Q, n, n, kk, V + kk * n, bet[kk], kk, n, p);

    /* fix the column phases so that Q is Haar */
#pragma omp parallel for schedule(static)
    for (long j = 0; j < (long)nr; j++)
        for (size_t i = 0; i < n; i++)
            mpc_mul(Q[(size_t)j * n + i], Q[(size_t)j * n + i], ph[j], MPC_RNDNN);

    for (size_t i = 0; i < nr; i++) mpfr_clear(bet[i]);
    free(bet); zmc_free(V, n * nr); zmc_free(ph, nr ? nr : 1); zmc_free(G, n * n);
    return 0;
fail:
    free(bet); zmc_free(V, n * nr); zmc_free(ph, nr ? nr : 1); zmc_free(G, n * n);
    return -1;
}

/* ------------------------------------------------------------- generators */

/* A = U diag(sigma) V^H.  With `hpd` the same Haar factor is used on both
 * sides (V = U), which makes A Hermitian positive definite with exactly the
 * prescribed eigenvalues -- the HPD counterpart of randsvd, and the natural
 * conditioning ladder for Cholesky. */
static int gen_randsvd(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                       gmp_randstate_t st, mpfr_prec_t p, int hpd)
{
    mpc_t *U = zmc_alloc(n * n, p), *V = NULL;
    mpc_t *Ur = NULL, *Vh = NULL;
    int rc = -1;
    if (!U) goto out;
    if (zhaar(U, n, p, st, o->nref) < 0) goto out;
    if (hpd) { V = U; }
    else {
        V = zmc_alloc(n * n, p);
        if (!V) goto out;
        if (zhaar(V, n, p, st, o->nref) < 0) goto out;
    }

    /* row-major copies: Ur = U * diag(sigma), Vh = V^H */
    Ur = zmc_alloc(n * n, p); Vh = zmc_alloc(n * n, p);
    if (!Ur || !Vh) goto out;
    {
        mpfr_t s, lk, e;
        mpfr_init2(s, p); mpfr_init2(lk, p); mpfr_init2(e, p);
        mpfr_set_d(lk, o->kappa, MPFR_RNDN);
        mpfr_log(lk, lk, MPFR_RNDN);                 /* ln kappa */
        for (size_t j = 0; j < n; j++) {
            /* sigma_j = kappa^{-j/(n-1)} */
            if (n > 1) mpfr_mul_d(e, lk, -(double)j / (double)(n - 1), MPFR_RNDN);
            else mpfr_set_zero(e, 1);
            mpfr_exp(s, e, MPFR_RNDN);
            for (size_t i = 0; i < n; i++)
                mpc_mul_fr(Ur[i * n + j], U[j * n + i], s, MPC_RNDNN);
        }
        mpfr_clear(s); mpfr_clear(lk); mpfr_clear(e);
    }
    /* V is column-major: V[j*n+i] = V_{ij}.  (V^H)_{ji} = conj(V_{ij}), so
     * row-major Vh[j*n+i] = conj(V[j*n+i]). */
#pragma omp parallel for schedule(static)
    for (long e = 0; e < (long)(n * n); e++) mpc_conj(Vh[e], V[e], MPC_RNDNN);

    {
        oz2_opts oo; oz2_opts_default(&oo); oo.backend = OZ2_FP64;
        oo.guard_bits = 32;
        rc = oz2_zgemm(n, n, n, Ur, n, Vh, n, A, lda, OZ2_Z2M, &oo);
    }
    /* The product is Hermitian in exact arithmetic, but the two triangles are
     * rounded independently, so mirror the lower one to make A exactly
     * Hermitian (and its diagonal exactly real). */
    if (rc == 0 && hpd) {
#pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)n; i++) {
            mpfr_set_zero(mpc_imagref(A[(size_t)i * lda + (size_t)i]), 1);
            for (size_t j = 0; j < (size_t)i; j++)
                mpc_conj(A[j * lda + (size_t)i], A[(size_t)i * lda + j], MPC_RNDNN);
        }
    }
out:
    zmc_free(U, n * n);
    if (V != U) zmc_free(V, n * n);
    zmc_free(Ur, n * n); zmc_free(Vh, n * n);
    return rc;
}

static int gen_kms(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                   mpfr_prec_t p)
{
    /* A_ij = rho^(i-j) for i >= j, conj for i < j: Hermitian positive
     * definite Toeplitz, kappa ~ ((1+|rho|)/(1-|rho|))^2, independent of n. */
    mpc_t *pw = zmc_alloc(n, p);
    if (!pw) return -1;
    mpc_t rho; mpc_init2(rho, p);
    {
        mpfr_t c, s, a;
        mpfr_init2(c, p); mpfr_init2(s, p); mpfr_init2(a, p);
        mpfr_set_d(a, o->rho_arg, MPFR_RNDN);
        mpfr_sin_cos(s, c, a, MPFR_RNDN);
        mpfr_set_d(a, o->rho_abs, MPFR_RNDN);
        mpfr_mul(c, c, a, MPFR_RNDN); mpfr_mul(s, s, a, MPFR_RNDN);
        mpc_set_fr_fr(rho, c, s, MPC_RNDNN);
        mpfr_clear(c); mpfr_clear(s); mpfr_clear(a);
    }
    mpc_set_ui(pw[0], 1, MPC_RNDNN);
    for (size_t d = 1; d < n; d++) mpc_mul(pw[d], pw[d - 1], rho, MPC_RNDNN);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++)
        for (size_t j = 0; j < n; j++) {
            size_t d = ((size_t)i >= j) ? (size_t)i - j : j - (size_t)i;
            if ((size_t)i >= j) mpc_set(A[(size_t)i * lda + j], pw[d], MPC_RNDNN);
            else                mpc_conj(A[(size_t)i * lda + j], pw[d], MPC_RNDNN);
        }
    mpc_clear(rho); zmc_free(pw, n);
    return 0;
}

static int gen_cauchy(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                      mpfr_prec_t p)
{
    /* C_ij = 1/(x_i - y_j).  Two node layouts (see zmat_opts.cauchy_circle):
     * strung out along the real axis, kappa grows exponentially in n and the
     * family is a compact kappa ladder; spread over two concentric circles it
     * is far milder and stays solvable at n ~ 10^3. Either way the nodes are
     * Gaussian rationals, so the matrix is an exact Cauchy matrix. */
    mpc_t *x = zmc_alloc(n, p), *y = zmc_alloc(n, p);
    if (!x || !y) { zmc_free(x, n); zmc_free(y, n); return -1; }
    if (o->cauchy_circle) {
        mpfr_t th, c, s;
        mpfr_init2(th, p); mpfr_init2(c, p); mpfr_init2(s, p);
        for (size_t i = 0; i < n; i++) {
            /* x on |z| = 1, y on |z| = 2, offset by half a step */
            mpfr_const_pi(th, MPFR_RNDN);
            mpfr_mul_d(th, th, 2.0 * (double)i / (double)n, MPFR_RNDN);
            mpfr_sin_cos(s, c, th, MPFR_RNDN);
            mpc_set_fr_fr(x[i], c, s, MPC_RNDNN);
            mpfr_const_pi(th, MPFR_RNDN);
            mpfr_mul_d(th, th, 2.0 * ((double)i + 0.5) / (double)n, MPFR_RNDN);
            mpfr_sin_cos(s, c, th, MPFR_RNDN);
            mpc_set_fr_fr(y[i], c, s, MPC_RNDNN);
            mpc_mul_ui(y[i], y[i], 2, MPC_RNDNN);
        }
        mpfr_clear(th); mpfr_clear(c); mpfr_clear(s);
    } else {
        for (size_t i = 0; i < n; i++) {
            mpc_set_si_si(x[i], (long)(2 * i + 1), (long)(i % 7) + 1, MPC_RNDNN);
            mpc_set_si_si(y[i], -(long)(2 * i + 2), -(long)(i % 5) - 1, MPC_RNDNN);
        }
    }
#pragma omp parallel
    {
        mpc_t d; mpc_init2(d, p);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_sub(d, x[(size_t)i], y[j], MPC_RNDNN);
                mpc_ui_div(A[(size_t)i * lda + j], 1, d, MPC_RNDNN);
            }
        mpc_clear(d);
    }
    zmc_free(x, n); zmc_free(y, n);
    return 0;
}

static int gen_ozrand(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                      mpfr_prec_t p)
{
    /* The generator of Uchino et al.: a = (rand - 0.5) * exp(phi * randn).
     * phi controls the spread of the element exponents, which is what drives
     * the number of moduli Ozaki scheme II needs -- an axis independent of
     * kappa.  Real and imaginary parts get their own phi. */
#pragma omp parallel
    {
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        zrng r; zrng_init(&r, o->seed, id, p);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_ptr a = A[(size_t)i * lda + j];
                for (int c = 0; c < 2; c++) {
                    mpfr_ptr d = c ? mpc_imagref(a) : mpc_realref(a);
                    zrandu(d, r.st);
                    zrandn(r.g, r.st, r.twopi, r.u1, r.u2, r.w);
                    mpfr_mul_d(r.e, r.g, c ? o->phi_i : o->phi_r, MPFR_RNDN);
                    mpfr_exp(r.e, r.e, MPFR_RNDN);
                    mpfr_mul(d, d, r.e, MPFR_RNDN);
                }
            }
        zrng_clear(&r);
    }
    return 0;
}

static int gen_nearreal(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                        mpfr_prec_t p)
{
#pragma omp parallel
    {
        int id = 0;
#ifdef _OPENMP
        id = omp_get_thread_num();
#endif
        zrng r; zrng_init(&r, o->seed, id, p);
        mpfr_t eps; mpfr_init2(eps, p); mpfr_set_d(eps, o->eps, MPFR_RNDN);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_ptr a = A[(size_t)i * lda + j];
                zrandu(mpc_realref(a), r.st);
                zrandu(mpc_imagref(a), r.st);
                mpfr_mul(mpc_imagref(a), mpc_imagref(a), eps, MPFR_RNDN);
            }
        mpfr_clear(eps);
        zrng_clear(&r);
    }
    return 0;
}

static int gen_vander(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                      mpfr_prec_t p)
{
    /* nodes on the arc [-alpha, alpha] of the unit circle: alpha = pi gives
     * the DFT matrix (kappa = 1), alpha -> 0 degrades exponentially. */
    mpc_t *z = zmc_alloc(n, p);
    if (!z) return -1;
    mpfr_t th, c, s;
    mpfr_init2(th, p); mpfr_init2(c, p); mpfr_init2(s, p);
    for (size_t i = 0; i < n; i++) {
        double f = (n > 1) ? (2.0 * (double)i / (double)n - 1.0) : 0.0;
        mpfr_set_d(th, o->alpha * f, MPFR_RNDN);
        mpfr_sin_cos(s, c, th, MPFR_RNDN);
        mpc_set_fr_fr(z[i], c, s, MPC_RNDNN);
    }
    mpfr_clear(th); mpfr_clear(c); mpfr_clear(s);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) {
        mpc_set_ui(A[(size_t)i * lda], 1, MPC_RNDNN);
        for (size_t j = 1; j < n; j++)
            mpc_mul(A[(size_t)i * lda + j], A[(size_t)i * lda + j - 1],
                    z[(size_t)i], MPC_RNDNN);
    }
    zmc_free(z, n);
    return 0;
}

static int gen_hilbert(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                       mpfr_prec_t p)
{
#pragma omp parallel
    {
        mpc_t d; mpc_init2(d, p);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_set_d_d(d, (double)((size_t)i + j + 1), o->cshift, MPC_RNDNN);
                mpc_ui_div(A[(size_t)i * lda + j], 1, d, MPC_RNDNN);
            }
        mpc_clear(d);
    }
    return 0;
}

static int gen_wilkinson(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                         mpfr_prec_t p)
{
    /* The classical GEPP growth example, given a complex twist in the last
     * column only:  unit diagonal, -1 below it, theta = (1+i)/sqrt(2) in the
     * last column.  GEPP does not swap (the diagonal and the subdiagonal have
     * the same modulus, and both are exactly representable), and the last
     * column doubles at every elimination step, so the growth factor is
     * exactly 2^(n-1) as in the real case.
     *
     * Putting the twist anywhere else would break this: if the subdiagonal is
     * -w with |w| only *approximately* 1, the rounding of |w| decides every
     * pivot comparison, GEPP swaps at every step and the growth disappears --
     * which is what a first attempt with w = (1+i)/sqrt(2) throughout did. */
    (void)o;
    mpc_t th; mpc_init2(th, p);
    {
        mpfr_t r; mpfr_init2(r, p);
        mpfr_sqrt_ui(r, 2, MPFR_RNDN);
        mpfr_ui_div(r, 1, r, MPFR_RNDN);
        mpc_set_fr_fr(th, r, r, MPC_RNDNN);
        mpfr_clear(r);
    }
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            mpc_ptr a = A[i * lda + j];
            if (i == j)          mpc_set_ui(a, 1, MPC_RNDNN);
            else if (j == n - 1) mpc_set(a, th, MPC_RNDNN);
            else if (i > j)      mpc_set_si(a, -1, MPC_RNDNN);
            else                 mpc_set_ui(a, 0, MPC_RNDNN);
        }
    mpc_clear(th);
    return 0;
}

/* Hermitian positive definite Toeplitz from the symbol f(t) = (2-2cos t)^k.
 *
 * With u = e^{it},  2 - 2cos t = -u^{-1}(u-1)^2, so
 *     (2-2cos t)^k = (-1)^k u^{-k} (u-1)^{2k}
 * and the Fourier coefficient at lag d is  t_d = (-1)^d C(2k, k+d),  |d| <= k.
 * k = 1 gives tridiag(-1, 2, -1), the discrete Laplacian.  f has a zero of
 * order 2k at t = 0, which is what makes kappa(T_n(f)) ~ n^(2k): the family
 * degrades polynomially with n, so size and conditioning move together --
 * the complement to KMS, whose kappa does not depend on n at all.
 *
 * The matrix is made genuinely complex by the unitary diagonal similarity
 * A = D T D^H with D = diag(e^{i theta j}), i.e. A_ij = t_{i-j} e^{i theta (i-j)}.
 * That leaves the spectrum (and hence kappa and positive definiteness) alone. */
static int gen_toeplitz_spd(mpc_t *A, size_t n, size_t lda, const zmat_opts *o,
                            mpfr_prec_t p)
{
    int k = o->tk; if (k < 1) k = 1; if (k > 8) k = 8;
    /* binomials C(2k, k+d) exactly (2k <= 16, so they fit easily) */
    long bin[17];
    bin[0] = 1;
    for (int i = 1; i <= 2 * k; i++) {
        bin[i] = 1;
        for (int j = i - 1; j >= 1; j--) bin[j] = bin[j] + bin[j - 1];
    }
    mpc_t *tw = zmc_alloc((size_t)k + 1, p);          /* t_d e^{i theta d} */
    if (!tw) return -1;
    {
        mpfr_t th, c, s;
        mpfr_init2(th, p); mpfr_init2(c, p); mpfr_init2(s, p);
        for (int d = 0; d <= k; d++) {
            long t = ((d & 1) ? -1 : 1) * bin[k + d];
            mpfr_set_d(th, o->twist * (double)d, MPFR_RNDN);
            mpfr_sin_cos(s, c, th, MPFR_RNDN);
            mpc_set_fr_fr(tw[d], c, s, MPC_RNDNN);
            mpc_mul_si(tw[d], tw[d], t, MPC_RNDNN);
        }
        mpfr_clear(th); mpfr_clear(c); mpfr_clear(s);
    }
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++)
        for (size_t j = 0; j < n; j++) {
            long d = (long)i - (long)j;
            mpc_ptr a = A[(size_t)i * lda + j];
            if (d > k || -d > k) { mpc_set_ui(a, 0, MPC_RNDNN); continue; }
            if (d >= 0) mpc_set(a, tw[d], MPC_RNDNN);
            else        mpc_conj(a, tw[-d], MPC_RNDNN);
        }
    zmc_free(tw, (size_t)k + 1);
    return 0;
}

int zmat_gen(mpc_t *A, size_t n, size_t lda, const zmat_opts *o)
{
    if (n == 0) return 0;
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(A[0]));
    gmp_randstate_t st;
    gmp_randinit_default(st);
    gmp_randseed_ui(st, o->seed);
    int rc;
    switch (o->kind) {
    case ZMAT_RANDSVD:   rc = gen_randsvd(A, n, lda, o, st, p, 0); break;
    case ZMAT_HPD_RANDSVD: rc = gen_randsvd(A, n, lda, o, st, p, 1); break;
    case ZMAT_TOEPLITZ_SPD: rc = gen_toeplitz_spd(A, n, lda, o, p); break;
    case ZMAT_KMS:       rc = gen_kms(A, n, lda, o, p);         break;
    case ZMAT_CAUCHY:    rc = gen_cauchy(A, n, lda, o, p);      break;
    case ZMAT_OZRAND:    rc = gen_ozrand(A, n, lda, o, p);      break;
    case ZMAT_NEARREAL:  rc = gen_nearreal(A, n, lda, o, p);    break;
    case ZMAT_VANDER:    rc = gen_vander(A, n, lda, o, p);      break;
    case ZMAT_HILBERT:   rc = gen_hilbert(A, n, lda, o, p);     break;
    case ZMAT_WILKINSON: rc = gen_wilkinson(A, n, lda, o, p);   break;
    default:             rc = -1;                               break;
    }
    gmp_randclear(st);
    return rc;
}

/* ------------------------------------------------------------ diagnostics */
double zmat_kappa_exact(size_t n, const zmat_opts *o)
{
    (void)n;
    switch (o->kind) {
    case ZMAT_RANDSVD:
    case ZMAT_HPD_RANDSVD: return o->kappa;
    case ZMAT_KMS: {
        double r = o->rho_abs;
        double q = (1.0 + r) / (1.0 - r);
        return q * q;                      /* the standard KMS estimate */
    }
    default: return -1.0;
    }
}

double zmat_kappa1(const mpc_t *A, size_t n, size_t lda, mpfr_prec_t wp)
{
    /* ||A||_1 ||A^{-1}||_1 with A^{-1} formed column by column from an LU
     * computed at precision wp. O(n^3); for labelling small cases. */
    mpc_t *W = zmc_alloc(n * n, wp), *e = zmc_alloc(n, wp);
    int *ipiv = (int *)malloc(n * sizeof(int));
    double kap = -1.0;
    if (!W || !e || !ipiv) goto out;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) mpc_set(W[i * n + j], A[i * lda + j], MPC_RNDNN);

    double a1 = 0.0;
    for (size_t j = 0; j < n; j++) {
        double s = 0.0;
        for (size_t i = 0; i < n; i++) {
            mpfr_t t; mpfr_init2(t, 64);
            mpc_abs(t, A[i * lda + j], MPFR_RNDN);
            s += mpfr_get_d(t, MPFR_RNDN);
            mpfr_clear(t);
        }
        if (s > a1) a1 = s;
    }
    if (oz2_zlu(n, W, n, ipiv, n < 64 ? n : 64, OZ2_LU_SCHUR_NAIVE,
                OZ2_Z2M, NULL) != 0) goto out;

    double b1 = 0.0;
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) mpc_set_ui(e[i], (i == j) ? 1 : 0, MPC_RNDNN);
        oz2_zlu_solve(n, W, n, ipiv, e);
        double s = 0.0;
        for (size_t i = 0; i < n; i++) {
            mpfr_t t; mpfr_init2(t, 64);
            mpc_abs(t, e[i], MPFR_RNDN);
            s += mpfr_get_d(t, MPFR_RNDN);
            mpfr_clear(t);
        }
        if (s > b1) b1 = s;
    }
    kap = a1 * b1;
out:
    zmc_free(W, n * n); zmc_free(e, n); free(ipiv);
    return kap;
}

void zmat_rhs(const mpc_t *A, size_t n, size_t lda, mpc_t *x, mpc_t *b,
              mpfr_prec_t wp, unsigned long seed)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, seed ^ 0x5ee5u);
    for (size_t i = 0; i < n; i++) {
        long re = (long)gmp_urandomm_ui(st, 19) - 9;
        long im = (long)gmp_urandomm_ui(st, 19) - 9;
        if (re == 0 && im == 0) re = 1;
        mpc_set_si_si(x[i], re, im, MPC_RNDNN);
    }
    gmp_randclear(st);
#pragma omp parallel
    {
        mpc_t acc, t; mpc_init2(acc, wp); mpc_init2(t, wp);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)n; i++) {
            mpc_set_ui(acc, 0, MPC_RNDNN);
            for (size_t j = 0; j < n; j++) {
                mpc_mul(t, A[(size_t)i * lda + j], x[j], MPC_RNDNN);
                mpc_add(acc, acc, t, MPC_RNDNN);
            }
            mpc_set(b[(size_t)i], acc, MPC_RNDNN);
        }
        mpc_clear(acc); mpc_clear(t);
    }
}

double zmat_fwd_err(const mpc_t *xc, const mpc_t *x, size_t n)
{
    mpfr_t d, r, num, den, a, bb;
    mpfr_inits2(160, d, r, num, den, a, bb, (mpfr_ptr)0);
    mpfr_set_zero(num, 1); mpfr_set_zero(den, 1);
    for (size_t i = 0; i < n; i++) {
        mpfr_sub(a, mpc_realref(xc[i]), mpc_realref(x[i]), MPFR_RNDN);
        mpfr_sub(bb, mpc_imagref(xc[i]), mpc_imagref(x[i]), MPFR_RNDN);
        mpfr_hypot(d, a, bb, MPFR_RNDN);
        if (mpfr_cmp(d, num) > 0) mpfr_set(num, d, MPFR_RNDN);
        mpc_abs(r, x[i], MPFR_RNDN);
        if (mpfr_cmp(r, den) > 0) mpfr_set(den, r, MPFR_RNDN);
    }
    double v = mpfr_zero_p(den) ? INFINITY
             : (mpfr_div(num, num, den, MPFR_RNDN), mpfr_get_d(num, MPFR_RNDN));
    mpfr_clears(d, r, num, den, a, bb, (mpfr_ptr)0);
    return v;
}

double zmat_rel_resid(const mpc_t *A, size_t n, size_t lda,
                      const mpc_t *xc, const mpc_t *b, mpfr_prec_t wp)
{
    double rmax = 0.0, amax = 0.0, xmax = 0.0;
    for (size_t i = 0; i < n; i++) {
        mpfr_t t; mpfr_init2(t, 64);
        mpc_abs(t, xc[i], MPFR_RNDN);
        double v = mpfr_get_d(t, MPFR_RNDN);
        if (v > xmax) xmax = v;
        mpfr_clear(t);
    }
#pragma omp parallel
    {
        mpc_t acc, t; mpfr_t m, arow;
        mpc_init2(acc, wp); mpc_init2(t, wp);
        mpfr_init2(m, 64); mpfr_init2(arow, 64);
        double lr = 0.0, la = 0.0;
#pragma omp for schedule(static) nowait
        for (long i = 0; i < (long)n; i++) {
            mpc_set(acc, b[(size_t)i], MPC_RNDNN);
            double s = 0.0;
            for (size_t j = 0; j < n; j++) {
                mpc_mul(t, A[(size_t)i * lda + j], xc[j], MPC_RNDNN);
                mpc_sub(acc, acc, t, MPC_RNDNN);
                mpc_abs(arow, A[(size_t)i * lda + j], MPFR_RNDN);
                s += mpfr_get_d(arow, MPFR_RNDN);
            }
            mpc_abs(m, acc, MPFR_RNDN);
            double v = mpfr_get_d(m, MPFR_RNDN);
            if (v > lr) lr = v;
            if (s > la) la = s;
        }
#pragma omp critical
        { if (lr > rmax) rmax = lr; if (la > amax) amax = la; }
        mpc_clear(acc); mpc_clear(t); mpfr_clear(m); mpfr_clear(arow);
    }
    return (amax > 0 && xmax > 0) ? rmax / (amax * xmax) : INFINITY;
}

double zmat_exp_range(const mpc_t *A, size_t n, size_t lda)
{
    mpfr_exp_t emin = 0, emax = 0; int any = 0;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            for (int c = 0; c < 2; c++) {
                mpfr_srcptr d = c ? mpc_imagref(A[i * lda + j])
                                  : mpc_realref(A[i * lda + j]);
                if (!mpfr_regular_p(d)) continue;
                mpfr_exp_t e = mpfr_get_exp(d);
                if (!any) { emin = emax = e; any = 1; }
                else { if (e < emin) emin = e; if (e > emax) emax = e; }
            }
        }
    return any ? (double)(emax - emin) : 0.0;
}

static int zcmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

double zmat_row_exp_range(const mpc_t *A, size_t n, size_t lda, double quantile)
{
    double *r = (double *)malloc(n * sizeof(double));
    if (!r) return -1.0;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) {
        mpfr_exp_t lo = 0, hi = 0; int any = 0;
        for (size_t j = 0; j < n; j++)
            for (int c = 0; c < 2; c++) {
                mpfr_srcptr d = c ? mpc_imagref(A[(size_t)i * lda + j])
                                  : mpc_realref(A[(size_t)i * lda + j]);
                if (!mpfr_regular_p(d)) continue;
                mpfr_exp_t e = mpfr_get_exp(d);
                if (!any) { lo = hi = e; any = 1; }
                else { if (e < lo) lo = e; if (e > hi) hi = e; }
            }
        r[i] = any ? (double)(hi - lo) : 0.0;
    }
    qsort(r, n, sizeof(double), zcmp_dbl);
    if (quantile < 0.0) quantile = 0.0;
    if (quantile > 1.0) quantile = 1.0;
    size_t k = (size_t)(quantile * (double)(n - 1) + 0.5);
    double v = r[k];
    free(r);
    return v;
}

int zmat_kms_inv(mpc_t *Ainv, size_t n, size_t lda, const zmat_opts *o)
{
    if (o->kind != ZMAT_KMS || n == 0) return -1;
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(Ainv[0]));
    mpc_t rho, cr, t;
    mpfr_t r2, den, one;
    mpc_init2(rho, p); mpc_init2(cr, p); mpc_init2(t, p);
    mpfr_init2(r2, p); mpfr_init2(den, p); mpfr_init2(one, p);
    {
        mpfr_t c, s, a;
        mpfr_init2(c, p); mpfr_init2(s, p); mpfr_init2(a, p);
        mpfr_set_d(a, o->rho_arg, MPFR_RNDN);
        mpfr_sin_cos(s, c, a, MPFR_RNDN);
        mpfr_set_d(a, o->rho_abs, MPFR_RNDN);
        mpfr_mul(c, c, a, MPFR_RNDN); mpfr_mul(s, s, a, MPFR_RNDN);
        mpc_set_fr_fr(rho, c, s, MPC_RNDNN);
        mpfr_clear(c); mpfr_clear(s); mpfr_clear(a);
    }
    mpc_conj(cr, rho, MPC_RNDNN);
    mpc_norm(r2, rho, MPFR_RNDN);              /* |rho|^2 */
    mpfr_set_ui(one, 1, MPFR_RNDN);
    mpfr_sub(den, one, r2, MPFR_RNDN);         /* 1 - |rho|^2 */
    if (mpfr_zero_p(den)) { mpc_clear(rho); mpc_clear(cr); mpc_clear(t);
                            mpfr_clear(r2); mpfr_clear(den); mpfr_clear(one);
                            return -1; }

#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++)
        for (size_t j = 0; j < n; j++)
            mpc_set_ui(Ainv[(size_t)i * lda + j], 0, MPC_RNDNN);

    for (size_t i = 0; i < n; i++) {
        /* diagonal: 1 at the two ends, 1 + |rho|^2 inside */
        if (i == 0 || i == n - 1) mpfr_set_ui(mpc_realref(t), 1, MPFR_RNDN);
        else mpfr_add(mpc_realref(t), one, r2, MPFR_RNDN);
        mpfr_set_zero(mpc_imagref(t), 1);
        mpc_div_fr(Ainv[i * lda + i], t, den, MPC_RNDNN);
        if (i + 1 < n) {
            mpc_neg(t, cr, MPC_RNDNN);                        /* super: -conj(rho) */
            mpc_div_fr(Ainv[i * lda + i + 1], t, den, MPC_RNDNN);
            mpc_neg(t, rho, MPC_RNDNN);                       /* sub:   -rho       */
            mpc_div_fr(Ainv[(i + 1) * lda + i], t, den, MPC_RNDNN);
        }
    }
    mpc_clear(rho); mpc_clear(cr); mpc_clear(t);
    mpfr_clear(r2); mpfr_clear(den); mpfr_clear(one);
    return 0;
}

double zmat_growth(const mpc_t *A, const mpc_t *LU, size_t n, size_t lda)
{
    double amax = 0.0, umax = 0.0;
#pragma omp parallel
    {
        mpfr_t m; mpfr_init2(m, 64);
        double la = 0.0, lu = 0.0;
#pragma omp for schedule(static) nowait
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_abs(m, A[(size_t)i * lda + j], MPFR_RNDN);
                double v = mpfr_get_d(m, MPFR_RNDN);
                if (v > la) la = v;
                if (j >= (size_t)i) {                 /* the U triangle */
                    mpc_abs(m, LU[(size_t)i * lda + j], MPFR_RNDN);
                    v = mpfr_get_d(m, MPFR_RNDN);
                    if (v > lu) lu = v;
                }
            }
#pragma omp critical
        { if (la > amax) amax = la; if (lu > umax) umax = lu; }
        mpfr_clear(m);
    }
    return amax > 0 ? umax / amax : -1.0;
}
