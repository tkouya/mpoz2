/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zctx.c -- modulus selection for the complex (2M / 3M / hybrid) scheme.
 *
 * The 2M method is due to P. Caday, "The 2M Multiplication Algorithm for
 * Complex Matrices", arXiv:2609.05419, 2026, which also proposes mixing in
 * non-2M moduli when the 2M ones run out.  The greedy planner below (and the
 * measured capacity of the INT8 table) is this implementation's own.
 *
 * The 2M method needs a square root of -1 modulo every modulus it uses, i.e.
 * every prime factor of the modulus must be = 1 (mod 4).  This file builds the
 * modulus set under that constraint, computes the per-modulus constants
 * (j, 2^-1, (2j)^-1) and plans which moduli run on 2M and which fall back to
 * 3M, by a greedy minimisation of the total GEMM-plane count.
 *
 * Plane cost per modulus:
 *              one-limb      two-limb (balanced base-128, 3 sub-GEMMs)
 *     2M           2               6
 *     3M           3               9
 * so the useful figure of merit is planes / log2(m), and the greedy order is
 * simply that ratio ascending.  For the binary64 back-end every modulus is
 * one-limb and the primes = 1 (mod 4) are half of all primes, so the plan is
 * pure 2M at every precision.  For the INT8 back-end the cheap one-limb
 * moduli are the prime powers <= 255, of which only those built on a prime
 * = 1 (mod 4) qualify; their product is ~2^160, so past t ~ 66 bits (K = 4096)
 * the planner has to start mixing.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "oz2_internal.h"
#include "oz2_complex.h"

const char *oz2_zmethod_name(oz2_zmethod mth)
{
    switch (mth) {
    case OZ2_Z4M:        return "4M";
    case OZ2_Z3M:        return "3M";
    case OZ2_Z2M:        return "2M";
    case OZ2_Z2M_HYBRID: return "2M/3M-hybrid";
    }
    return "?";
}

/* ------------------------------------------------------- modular utilities */
static uint64_t zpowmod(uint64_t a, uint64_t e, uint64_t m)
{
    uint64_t r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = r * a % m;
        a = a * a % m;
        e >>= 1;
    }
    return r;
}

/* modular inverse by the extended Euclidean algorithm; 0 if not invertible */
static uint32_t zinvmod(uint32_t a, uint32_t m)
{
    int64_t t = 0, nt = 1, r = (int64_t)m, nr = (int64_t)(a % m);
    while (nr != 0) {
        int64_t q = r / nr;
        int64_t tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr;         r = nr; nr = tmp;
    }
    if (r != 1) return 0;
    if (t < 0) t += m;
    return (uint32_t)t;
}

static uint32_t zsmallest_prime_factor(uint32_t n)
{
    if (n % 2 == 0) return 2;
    for (uint32_t d = 3; (uint64_t)d * d <= n; d += 2)
        if (n % d == 0) return d;
    return n;
}

/* A square root of -1 modulo m, or 0 if none exists.
 *
 * Our moduli are always a prime power p^k (the INT8 one-limb table and both
 * prime tables), so: -1 is a quadratic residue mod p^k iff p = 1 (mod 4).
 * Find the root mod p by exponentiation, then Hensel-lift it to p^k.
 * Note that p = 1 (mod 4) is the right test, not m = 1 (mod 4): m = 9 is
 * 1 mod 4 but -1 is not a square mod 9. */
static uint32_t oz2_sqrtm1(uint32_t m)
{
    if (m < 3) return 0;
    uint32_t p = zsmallest_prime_factor(m);
    if (p % 4 != 1) return 0;                 /* also rejects p = 2 */
    /* confirm m is a pure power of p (it always is for our tables) */
    { uint32_t q = m; while (q % p == 0) q /= p; if (q != 1) return 0; }

    uint64_t j = 0;
    for (uint32_t a = 2; a < 1000; a++) {
        uint64_t z = zpowmod(a, (uint64_t)(p - 1) / 4, p);
        if (z * z % p == (uint64_t)p - 1) { j = z; break; }
    }
    if (!j) return 0;
    if (m == p) return (uint32_t)j;

    /* Hensel: x <- x - (x^2+1) * (2x)^{-1}  doubles the exponent each step */
    for (;;) {
        uint64_t f = (j * j + 1) % m;
        if (f == 0) break;
        uint32_t inv = zinvmod((uint32_t)((2 * j) % m), m);
        if (!inv) return 0;
        uint64_t d = f % m * inv % m;
        j = (j + m - d) % m;
    }
    return (uint32_t)j;
}

/* ------------------------------------------------------------ modulus pool */
typedef struct {
    uint32_t m;
    uint8_t  nlimb;
    uint32_t j;        /* sqrt(-1) mod m, 0 if the modulus is 3M-only */
    double   bits;
    double   cost2;    /* planes per bit on the 2M plan (HUGE if impossible) */
    double   cost3;    /* planes per bit on the 3M plan                      */
} oz2_zcand;

static int oz2_is_prime_u32_local(uint32_t n)
{
    if (n < 2) return 0;
    if (n % 2 == 0) return n == 2;
    if (n % 3 == 0) return n == 3;
    for (uint32_t d = 5; (uint64_t)d * d <= n; d += 6)
        if (n % d == 0 || n % (d + 2) == 0) return 0;
    return 1;
}

/* The INT8 pool: prime powers <= 255 (one limb) then primes in (255, 16191]
 * (two limbs), both descending -- the same set the real context uses, kept
 * in the same order so that the two are directly comparable. */
static int oz2_zpool_int8(oz2_zcand *out, int maxn)
{
    enum { LIM = OZ2_M2_MAX };
    char *sieve = (char *)calloc(LIM + 1, 1);
    if (!sieve) return -1;
    for (int i = 2; (long)i * i <= LIM; i++)
        if (!sieve[i]) for (int j = i * i; j <= LIM; j += i) sieve[j] = 1;

    int n = 0;
    uint32_t buf1[512]; int n1 = 0;
    for (int p = 2; p <= OZ2_M1_MAX; p++) {
        if (sieve[p]) continue;
        long q = p;
        while (q * p <= OZ2_M1_MAX) q *= p;
        buf1[n1++] = (uint32_t)q;
    }
    for (int i = 0; i < n1; i++)
        for (int j = i + 1; j < n1; j++)
            if (buf1[j] > buf1[i]) { uint32_t t = buf1[i]; buf1[i] = buf1[j]; buf1[j] = t; }
    for (int i = 0; i < n1 && n < maxn; i++) { out[n].m = buf1[i]; out[n].nlimb = 1; n++; }
    for (int p = LIM; p > OZ2_M1_MAX && n < maxn; p--) {
        if (sieve[p]) continue;
        out[n].m = (uint32_t)p; out[n].nlimb = 2; n++;
    }
    free(sieve);
    return n;
}

/* The binary64 pool: primes below sqrt(2^55/K), descending. */
static int oz2_zpool_fp64(oz2_zcand *out, int maxn, size_t K)
{
    uint32_t m = oz2_fp64_mmax(K);
    int n = 0;
    if (m % 2 == 0) m--;
    for (; m > 3 && n < maxn; m -= 2)
        if (oz2_is_prime_u32_local(m)) { out[n].m = m; out[n].nlimb = 1; n++; }
    return n;
}

static void oz2_zcand_fill(oz2_zcand *c, int n)
{
    for (int i = 0; i < n; i++) {
        c[i].j    = oz2_sqrtm1(c[i].m);
        c[i].bits = log2((double)c[i].m);
        double p2 = (c[i].nlimb == 1) ? 2.0 : 6.0;
        double p3 = (c[i].nlimb == 1) ? 3.0 : 9.0;
        c[i].cost2 = c[i].j ? p2 / c[i].bits : 1e300;
        c[i].cost3 = p3 / c[i].bits;
    }
}

/* A selected modulus: which pool entry, and which plan it runs. */
typedef struct { int idx; int two_m; double cost; } oz2_zpick;

static int zpick_cmp(const void *a, const void *b)
{
    double x = ((const oz2_zpick *)a)->cost, y = ((const oz2_zpick *)b)->cost;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* ------------------------------------------------------------- capacities */
static unsigned oz2_zmax_t_generic(size_t K, oz2_backend backend, int limb1_only)
{
    const int POOL = 40000;
    oz2_zcand *c = (oz2_zcand *)malloc((size_t)POOL * sizeof *c);
    if (!c) return 0;
    int n = (backend == OZ2_FP64) ? oz2_zpool_fp64(c, POOL, K)
                                  : oz2_zpool_int8(c, POOL);
    if (n <= 0) { free(c); return 0; }
    oz2_zcand_fill(c, n);
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        if (!c[i].j) continue;
        if (limb1_only && c[i].nlimb != 1) continue;
        acc += c[i].bits;
    }
    free(c);
    double t = (acc - log2((double)K) - 3.0) / 2.0;
    return t > 0 ? (unsigned)t : 0;
}

unsigned oz2_zctx_max_t_2m(size_t K, oz2_backend backend)
{ return oz2_zmax_t_generic(K, backend, 0); }

unsigned oz2_zctx_max_t_2m_1limb(size_t K, oz2_backend backend)
{ return oz2_zmax_t_generic(K, backend, 1); }

/* ---------------------------------------------------------------- context */
/* Build the real context by hand so that the modulus order follows the plan
 * rather than the real scheme's plain descending order. */
static oz2_ctx *oz2_zbuild_real_ctx(size_t K, unsigned t_bits,
                                    oz2_backend backend,
                                    const oz2_zcand *pool,
                                    const oz2_zpick *pick, int L)
{
    oz2_ctx *c = (oz2_ctx *)calloc(1, sizeof *c);
    if (!c) return NULL;
    c->backend = backend;
    c->mmax = (backend == OZ2_FP64) ? oz2_fp64_mmax(K) : OZ2_M2_MAX;
    c->K = K; c->t = t_bits;
    c->nd = (t_bits + 1 + 15) / 16;
    c->nslice = 0;
    c->L = L;
    c->mod = (oz2_mod *)calloc((size_t)L, sizeof(oz2_mod));
    if (!c->mod) { free(c); return NULL; }
    int plane = 0;
    for (int i = 0; i < L; i++) {
        const oz2_zcand *e = &pool[pick[i].idx];
        c->mod[i].m     = e->m;
        c->mod[i].nlimb = e->nlimb;
        c->mod[i].dinv  = 1.0 / (double)e->m;
        c->mod[i].plane = (uint32_t)plane;
        /* GEMM planes for the *complex* product on this modulus */
        plane += (e->nlimb == 1 ? 1 : 3) * (pick[i].two_m ? 2 : 3);
    }
    c->nplane = plane;
    oz2_crt_setup(c);
    return c;
}

oz2_zctx *oz2_zctx_new(size_t K, unsigned t_bits, oz2_backend backend,
                       oz2_zmethod mth)
{
    if (K == 0 || t_bits == 0) return NULL;

    /* 4M runs four independent real GEMMs; it needs nothing complex-specific
     * beyond a real context, and its magnitude bound is the real one. */
    if (mth == OZ2_Z4M) {
        oz2_ctx *rc = oz2_ctx_new(K, t_bits, backend);
        if (!rc) return NULL;
        oz2_zctx *zc = (oz2_zctx *)calloc(1, sizeof *zc);
        if (!zc) { oz2_ctx_free(rc); return NULL; }
        zc->rc = rc; zc->zm = NULL; zc->method = OZ2_Z4M;
        zc->n2m = 0; zc->n3m = rc->L; zc->zplanes = 4 * rc->L;
        zc->bits_2m = 0.0;
        return zc;
    }

    /* Cr = sum Ar Br - sum Ai Bi can reach 2*K*2^(2t), so the CRT modulus
     * product must exceed 4*K*2^(2t): one bit more than the real scheme. */
    const double need = 2.0 * (double)t_bits + log2((double)K) + 3.0;

    /* Only search for as many primes as the request can possibly consume.
     * Sizing the binary64 pool at its full extent costs ~0.3 s of trial
     * division, which at LU panel sizes dwarfs the factorisation itself.
     * Headroom of 3x covers the = 1 (mod 4) filter (density 1/2 among the
     * primes) and the greedy overshoot. */
    int POOL;
    if (backend == OZ2_FP64) {
        double bits = log2((double)oz2_fp64_mmax(K));
        POOL = (int)(3.0 * need / (bits - 1.0)) + 32;
        if (POOL > OZ2_MAX_MODULI) POOL = OZ2_MAX_MODULI;
    } else {
        POOL = 4096;                 /* the whole INT8 table fits in this */
    }
    oz2_zcand *pool = (oz2_zcand *)malloc((size_t)POOL * sizeof *pool);
    if (!pool) return NULL;
    int np = (backend == OZ2_FP64) ? oz2_zpool_fp64(pool, POOL, K)
                                   : oz2_zpool_int8(pool, POOL);
    if (np <= 0) { free(pool); return NULL; }
    oz2_zcand_fill(pool, np);

    /* Build a candidate list for one plan rule, greedily take the cheapest
     * moduli until the CRT modulus product covers `need`, and report the
     * resulting plane count.  Returns L (0 if the pool cannot cover need). */
    struct zplan { oz2_zpick *c; int L; int planes; double acc; };
    #define ZPLAN_BUILD(plan, rule_2m_only, rule_hybrid)                        \
        do {                                                                    \
            (plan).c = (oz2_zpick *)malloc((size_t)np * sizeof(oz2_zpick));     \
            (plan).L = 0; (plan).planes = 0; (plan).acc = 0.0;                  \
            if (!(plan).c) break;                                               \
            int nc_ = 0;                                                        \
            for (int i = 0; i < np; i++) {                                      \
                int two_;                                                       \
                if (rule_2m_only) { if (!pool[i].j) continue; two_ = 1; }        \
                else if (rule_hybrid) two_ = pool[i].j != 0;                     \
                else two_ = 0;                                                  \
                (plan).c[nc_].idx = i; (plan).c[nc_].two_m = two_;              \
                (plan).c[nc_].cost = two_ ? pool[i].cost2 : pool[i].cost3;      \
                nc_++;                                                          \
            }                                                                   \
            qsort((plan).c, (size_t)nc_, sizeof(oz2_zpick), zpick_cmp);         \
            while ((plan).acc <= need && (plan).L < nc_) {                      \
                (plan).acc += pool[(plan).c[(plan).L].idx].bits; (plan).L++;    \
            }                                                                   \
            if ((plan).acc <= need) { (plan).L = 0; break; }                    \
            for (int i = 0; i < (plan).L; i++) {                                \
                const oz2_zcand *e_ = &pool[(plan).c[i].idx];                   \
                (plan).planes += (e_->nlimb == 1 ? 1 : 3)                       \
                               * ((plan).c[i].two_m ? 2 : 3);                   \
            }                                                                   \
        } while (0)

    struct zplan best = { NULL, 0, 0, 0.0 };
    if (mth == OZ2_Z3M) {
        ZPLAN_BUILD(best, 0, 0);
    } else if (mth == OZ2_Z2M) {
        ZPLAN_BUILD(best, 1, 0);
    } else {
        /* Hybrid.  The greedy "2M where possible" plan is normally best, but
         * it can overshoot `need` on its last, partly wasted modulus; the
         * pure-2M plan occasionally lands better.  Build both and keep the
         * cheaper, so that the hybrid is never worse than either pure plan. */
        struct zplan hy = { NULL, 0, 0, 0.0 }, p2 = { NULL, 0, 0, 0.0 };
        ZPLAN_BUILD(hy, 0, 1);
        ZPLAN_BUILD(p2, 1, 0);
        if (hy.L && (!p2.L || hy.planes <= p2.planes)) { best = hy; free(p2.c); }
        else if (p2.L)                                 { best = p2; free(hy.c); }
        else                                           { best = hy; free(p2.c); }
    }
    oz2_zpick *cand = best.c;
    int L = best.L;
    double acc = best.acc;
    #undef ZPLAN_BUILD

    if (!cand) { free(pool); return NULL; }
    if (L == 0) {
        /* Report the capacity of the pool this method may draw on. */
        double have = 0.0;
        for (int i = 0; i < np; i++)
            if (mth != OZ2_Z2M || pool[i].j) have += pool[i].bits;
        fprintf(stderr,
                "oz2z: %s needs %.0f bits of modulus product; the %s table "
                "offers %.0f (max t ~ %u bits at K=%zu)%s\n",
                oz2_zmethod_name(mth), need,
                backend == OZ2_FP64 ? "binary64" : "INT8", have,
                (unsigned)((have - log2((double)K) - 3.0) / 2.0), K,
                mth == OZ2_Z2M ? " -- use OZ2_Z2M_HYBRID" : "");
        free(cand); free(pool);
        return NULL;
    }
    (void)acc;

    oz2_ctx *rc = oz2_zbuild_real_ctx(K, t_bits, backend, pool, cand, L);
    if (!rc) { free(cand); free(pool); return NULL; }

    oz2_zctx *zc = (oz2_zctx *)calloc(1, sizeof *zc);
    oz2_zmod *zm = (oz2_zmod *)calloc((size_t)L, sizeof *zm);
    if (!zc || !zm) { free(zc); free(zm); oz2_ctx_free(rc);
                      free(cand); free(pool); return NULL; }

    for (int i = 0; i < L; i++) {
        const oz2_zcand *e = &pool[cand[i].idx];
        uint32_t m = e->m;
        zm[i].two_m = (uint8_t)cand[i].two_m;
        if (cand[i].two_m) {
            zm[i].j     = e->j;
            zm[i].inv2  = zinvmod(2, m);
            zm[i].inv2j = zinvmod((uint32_t)((2ull * e->j) % m), m);
            if (!zm[i].inv2 || !zm[i].inv2j) {
                fprintf(stderr, "oz2z: internal error building 2M constants for m=%u\n", m);
                free(zc); free(zm); oz2_ctx_free(rc); free(cand); free(pool);
                return NULL;
            }
            zc->n2m++; zc->bits_2m += e->bits;
        } else {
            zc->n3m++;
        }
    }
    zc->rc = rc;
    zc->zm = zm;
    zc->method = mth;
    zc->zplanes = rc->nplane;
    free(cand); free(pool);
    return zc;
}

oz2_zctx *oz2_zctx_new_opts(size_t M, size_t N, size_t K, unsigned t_bits,
                            const oz2_opts *o, oz2_zmethod mth)
{
    (void)M; (void)N;
    oz2_backend be = o ? o->backend : OZ2_FP64;
    return oz2_zctx_new(K, t_bits, be, mth);
}

void oz2_zctx_free(oz2_zctx *zc)
{
    if (!zc) return;
    oz2_ctx_free(zc->rc);
    free(zc->zm);
    free(zc);
}

void oz2_zctx_report(const oz2_zctx *zc, FILE *fp)
{
    const oz2_ctx *c = zc->rc;
    int n1 = 0, n2 = 0;
    for (int i = 0; i < c->L; i++) { if (c->mod[i].nlimb == 1) n1++; else n2++; }
    fprintf(fp, "  Ozaki-II complex context (%s backend, method %s)\n",
            c->backend == OZ2_FP64 ? "binary64 DGEMM" : "INT8 matrix engine",
            oz2_zmethod_name(zc->method));
    fprintf(fp, "    K                 : %zu\n", c->K);
    fprintf(fp, "    significand t     : %u bits (%u base-2^16 digits)\n", c->t, c->nd);
    fprintf(fp, "    moduli L          : %d  (%d one-limb, %d two-limb)\n", c->L, n1, n2);
    if (zc->method != OZ2_Z4M)
        fprintf(fp, "    plan              : %d on 2M (%.1f bits), %d on 3M\n",
                zc->n2m, zc->bits_2m, zc->n3m);
    fprintf(fp, "    real GEMM planes  : %d  (%.2f per modulus)\n",
            zc->zplanes, (double)zc->zplanes / (double)c->L);
    fprintf(fp, "    log2(P)           : %.1f bits (need > %.1f)\n",
            c->bits_P, 2.0 * c->t + log2((double)c->K) + 3.0);
    fprintf(fp, "    modulus range     : %u ... %u\n",
            c->mod[0].m, c->mod[c->L - 1].m);
}
