/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_ctx.c -- modulus selection and direct-CRT table construction. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/mman.h>
#include "oz2_internal.h"
#include "oz2_gpu.h"

/* Large buffers are 2 MiB-aligned and marked MADV_HUGEPAGE: the packed AMX
 * planes are written with non-temporal stores at large strides, which is
 * murderous on a 4 KiB-page DTLB. */
#define OZ2_HUGE (2u * 1024u * 1024u)

void *oz2_alloc(size_t n)
{
    void *p = NULL;
    if (n == 0) n = 64;
    if (n >= OZ2_HUGE) {
        size_t sz = OZ2_ALIGN(n, OZ2_HUGE);
        if (posix_memalign(&p, OZ2_HUGE, sz) != 0) return NULL;
        madvise(p, sz, MADV_HUGEPAGE);
        return p;
    }
    if (posix_memalign(&p, 64, OZ2_ALIGN(n, 64)) != 0) return NULL;
    return p;
}
void oz2_free(void *p) { free(p); }

double oz2_wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void oz2_opts_default(oz2_opts *o)
{
    memset(o, 0, sizeof *o);
    o->guard_bits = 16;
}

/* --------------------------------------------------------------- moduli */
/* 1-limb moduli: the largest power of p that is <= 255, for every prime
 * p <= 255.  Pairwise coprime, 54 of them, product ~ 2^361.8.
 * 2-limb moduli: the primes in (255, 16191], coprime to all of the above.  */

/* FP64 backend: the largest primes below sqrt(2^55/K), so that the exact
 * integer dot product q*(m/2)^2 still fits in the 53-bit binary64 mantissa. */
static int oz2_is_prime_u32(uint32_t n)
{
    if (n < 2) return 0;
    if (n % 2 == 0) return n == 2;
    if (n % 3 == 0) return n == 3;
    for (uint32_t d = 5; (uint64_t)d * d <= n; d += 6)
        if (n % d == 0 || n % (d + 2) == 0) return 0;
    return 1;
}

uint32_t oz2_fp64_mmax(size_t K)
{
    double m = sqrt(ldexp(1.0, 55) / (double)K);
    if (m > 4.0e9) m = 4.0e9;
    return (uint32_t)m;
}

static int oz2_build_modlist_fp64(uint32_t *out, uint8_t *nlimb, int maxn, size_t K)
{
    uint32_t m = oz2_fp64_mmax(K);
    int n = 0;
    if (m % 2 == 0) m--;
    for (; m > 3 && n < maxn; m -= 2)
        if (oz2_is_prime_u32(m)) { out[n] = m; nlimb[n] = 1; n++; }
    return n;
}

static int oz2_build_modlist(uint32_t *out, uint8_t *nlimb, int maxn)
{
    enum { LIM = OZ2_M2_MAX };
    static char *sieve = NULL;
    int n = 0;
    sieve = (char *)calloc(LIM + 1, 1);
    if (!sieve) return -1;
    for (int i = 2; (long)i * i <= LIM; i++)
        if (!sieve[i]) for (int j = i * i; j <= LIM; j += i) sieve[j] = 1;

    /* pass 1: prime powers <= 255, descending by value */
    uint32_t buf1[512]; int n1 = 0;
    for (int p = 2; p <= OZ2_M1_MAX; p++) {
        if (sieve[p]) continue;
        long q = p;
        while (q * p <= OZ2_M1_MAX) q *= p;
        buf1[n1++] = (uint32_t)q;
    }
    for (int i = 0; i < n1; i++)          /* descending */
        for (int j = i + 1; j < n1; j++)
            if (buf1[j] > buf1[i]) { uint32_t t = buf1[i]; buf1[i] = buf1[j]; buf1[j] = t; }
    for (int i = 0; i < n1 && n < maxn; i++) { out[n] = buf1[i]; nlimb[n] = 1; n++; }

    /* pass 2: primes in (255, 16191], descending */
    for (int p = LIM; p > OZ2_M1_MAX && n < maxn; p--) {
        if (sieve[p]) continue;
        out[n] = (uint32_t)p; nlimb[n] = 2; n++;
    }
    free(sieve);
    return n;
}

/* ---------------------------------------------------------------- context */
unsigned oz2_ctx_max_t(size_t K, oz2_backend backend)
{
    static uint32_t ml[OZ2_MAX_MODULI];
    static uint8_t  nl[OZ2_MAX_MODULI];
    int navail = (backend == OZ2_FP64)
               ? oz2_build_modlist_fp64(ml, nl, OZ2_MAX_MODULI, K)
               : oz2_build_modlist(ml, nl, OZ2_MAX_MODULI);
    if (navail <= 0) return 0;
    double acc = 0.0;
    for (int i = 0; i < navail; i++) acc += log2((double)ml[i]);
    double t = (acc - log2((double)K) - 2.0) / 2.0;
    return t > 0 ? (unsigned)t : 0;
}

oz2_ctx *oz2_ctx_new(size_t K, unsigned t_bits, oz2_backend backend)
{
    if (K == 0 || t_bits == 0) return NULL;

    double need = 2.0 * (double)t_bits + log2((double)K) + 2.0;  /* log2 P > this */

    static uint32_t mlist[OZ2_MAX_MODULI];
    static uint8_t  nlist[OZ2_MAX_MODULI];
    int navail;
    if (backend == OZ2_FP64) {
        /* only search for as many primes as the target precision needs */
        double bits = log2((double)oz2_fp64_mmax(K));
        int want = (int)(need / (bits - 0.02)) + 4;
        if (want > OZ2_MAX_MODULI) want = OZ2_MAX_MODULI;
        navail = oz2_build_modlist_fp64(mlist, nlist, want, K);
    } else {
        navail = oz2_build_modlist(mlist, nlist, OZ2_MAX_MODULI);
    }
    if (navail < 0) return NULL;

    int L = 0; double acc = 0.0;
    while (acc <= need && L < navail) { acc += log2((double)mlist[L]); L++; }
    if (acc <= need) {
        /* The INT8 table tops out near t = 11600 bits: its 2-limb balanced
         * base-128 encoding needs |r0 + q| <= 127, which caps the modulus at
         * OZ2_M2_MAX and hence the number of usable moduli. The binary64
         * backend has no such cap (its moduli run to sqrt(2^55/K), ~22 bits
         * each), so switch to it rather than failing. It is the CPU
         * construction of the original Ozaki-II paper, so this is a change of
         * engine, not of method; the caller can read ctx->backend to see it. */
        if (backend != OZ2_FP64) {
            static int warned = 0;
            if (!warned) {
                fprintf(stderr,
                        "oz2: t=%u bits exceeds the INT8 modulus table (%.0f bits, "
                        "need %.0f); switching to the binary64 backend\n",
                        t_bits, acc, need);
                warned = 1;
            }
            return oz2_ctx_new(K, t_bits, OZ2_FP64);
        }
        fprintf(stderr,
                "oz2: t=%u bits exceeds even the binary64 modulus table "
                "(%.0f bits total, need %.0f); max supported t for K=%zu is "
                "about %u bits\n",
                t_bits, acc, need, K, (unsigned)((acc - log2((double)K) - 2.0) / 2.0));
        return NULL;
    }

    oz2_ctx *c = (oz2_ctx *)calloc(1, sizeof *c);
    if (!c) return NULL;
    c->backend = backend;
    c->mmax = (backend == OZ2_FP64) ? oz2_fp64_mmax(K) : OZ2_M2_MAX;
    c->K = K; c->t = t_bits;
    c->nd = (t_bits + 1 + 15) / 16;
    c->L = L;
    c->mod = (oz2_mod *)calloc((size_t)L, sizeof(oz2_mod));
    if (!c->mod) { free(c); return NULL; }

    int plane = 0;
    for (int i = 0; i < L; i++) {
        c->mod[i].m     = mlist[i];
        c->mod[i].nlimb = nlist[i];
        c->mod[i].dinv  = 1.0 / (double)mlist[i];
        c->mod[i].plane = (uint32_t)plane;
        plane += (nlist[i] == 1) ? 1 : 3;   /* Karatsuba: A0B0, AsBs, A1B1 */
    }
    c->nplane = plane;
    oz2_crt_setup(c);
    return c;
}

/* ------------------------------------------------------------------ slice */
/* Build a context whose significand is cut into `nslice` chunks of w bits.
 * Each digit group is a product of two chunks, so a single CRT pass only has
 * to represent |sum_k v u| <= K * nslice * 2^(2w): the modulus set is sized
 * for that, not for the full 2t bits.  w is rounded up to a multiple of 16 so
 * that a chunk is a whole number of base-2^16 digits and the existing Horner
 * residue loop can be reused unchanged on a digit range. */
oz2_ctx *oz2_ctx_new_slice(size_t K, unsigned t_bits, oz2_backend backend,
                           int nslice)
{
    if (nslice <= 1) return oz2_ctx_new(K, t_bits, backend);
    if (K == 0 || t_bits == 0) return NULL;

    unsigned w = (t_bits + (unsigned)nslice - 1) / (unsigned)nslice;
    w = (w + 15u) & ~15u;                       /* whole base-2^16 digits */
    if (w == 0) return NULL;

    /* one CRT pass must hold sum_k of one digit group */
    double need = 2.0 * (double)w + log2((double)K) + log2((double)nslice) + 3.0;

    static uint32_t mlist[OZ2_MAX_MODULI];
    static uint8_t  nlist[OZ2_MAX_MODULI];
    int navail;
    if (backend == OZ2_FP64) {
        double bits = log2((double)oz2_fp64_mmax(K));
        int want = (int)(need / (bits - 0.02)) + 4;
        if (want > OZ2_MAX_MODULI) want = OZ2_MAX_MODULI;
        navail = oz2_build_modlist_fp64(mlist, nlist, want, K);
    } else {
        navail = oz2_build_modlist(mlist, nlist, OZ2_MAX_MODULI);
    }
    if (navail < 0) return NULL;

    int L = 0; double acc = 0.0;
    while (acc <= need && L < navail) { acc += log2((double)mlist[L]); L++; }
    if (acc <= need) return NULL;               /* caller falls back */

    oz2_ctx *c = (oz2_ctx *)calloc(1, sizeof *c);
    if (!c) return NULL;
    c->backend = backend;
    c->mmax = (backend == OZ2_FP64) ? oz2_fp64_mmax(K) : OZ2_M2_MAX;
    c->K = K; c->t = t_bits;
    c->nd = (t_bits + 1 + 15) / 16;
    c->nslice = nslice;
    c->w  = w;
    c->wd = w / 16;
    /* the chunks must cover the whole significand */
    if ((unsigned)nslice * c->wd < c->nd) c->nslice = (int)((c->nd + c->wd - 1) / c->wd);
    c->L = L;
    c->mod = (oz2_mod *)calloc((size_t)L, sizeof(oz2_mod));
    if (!c->mod) { free(c); return NULL; }
    int plane = 0;
    for (int i = 0; i < L; i++) {
        c->mod[i].m     = mlist[i];
        c->mod[i].nlimb = nlist[i];
        c->mod[i].dinv  = 1.0 / (double)mlist[i];
        c->mod[i].plane = (uint32_t)plane;
        plane += (nlist[i] == 1) ? 1 : 3;
    }
    c->nplane = plane;
    oz2_crt_setup(c);
    return c;
}

/* T(L) = A/L + B*L with A the conversion time and B the GEMM time at L = 1.
 * Both scale with the modulus count, so the ratio A/B is well approximated by
 * (conversion work) / (GEMM work) = (nd * L1) / (nplane1 * K) with the L = 1
 * tables.  Rather than model that from first principles we use the measured
 * crossover: conversion dominates by ~1.5 orders of magnitude at t ~ 1000 and
 * grows relative to the GEMM as t^1, so L* ~ sqrt(t/90) fits the measured
 * optima (L* = 3.4 at t = 1050, 7.8 at t = 8218). */
/* Slice count minimising the modelled runtime.
 *
 * With L slices the conversion cost falls as 1/L (the modulus count needed
 * to cover a chunk shrinks proportionally) while the GEMM cost grows as L
 * (the digit-group window widens), so
 *     T(L) ~ A/L + B L,   L* = sqrt(A/B).
 * A is proportional to nd*(M*K + K*N) and B to M*N*K, hence
 *     L* = sqrt(r * nd * (M + N) / (M * N)),
 * independent of the modulus count and of the precision except through nd.
 * r is the ratio of the machine's per-digit residue cost to its per-flop
 * DGEMM cost; r = 17.9 reproduces the measured optima on Arm/GB10
 *     p    = 1024 2048 4096 8192 16384   (n = 512)
 *     L*   =    2    3    4    6     8
 *     meas =    1    3    4    6     8
 * and the curve is flat enough near the minimum that being one slice off
 * costs a few per cent.  L* <= 2 never beat the single-pass path on either
 * measured machine -- the fixed costs of the sliced driver eat the small
 * modelled gain -- so it is reported as 1.  Override with OZ2_NSLICE (or
 * oz2_opts.nslice) when tuning a different machine.                        */
int oz2_slice_hint(size_t M, size_t N, size_t K, unsigned t_bits,
                   oz2_backend backend)
{
    (void)K;
    { const char *e = getenv("OZ2_NSLICE"); if (e) { int v = atoi(e); if (v > 0) return v; } }
    if (!M || !N) return 1;
    const double nd = ceil((double)t_bits / 16.0);
    /* r is larger for INT8: its matrix engine is ~15x faster per operation
     * than DGEMM on the measured machines while its 14-bit moduli make the
     * conversion ~1.65x heavier, so the balance point sits at more slices. */
    const double r  = (backend == OZ2_FP64) ? 17.9 : 30.0;
    int L = (int)(sqrt(r * nd * (double)(M + N) / ((double)M * (double)N)) + 0.5);
    if (L <= 2) return 1;
    if (L > 64) L = 64;
    return L;
}

void oz2_ctx_free(oz2_ctx *c)
{
    if (!c) return;
    free(c->mod); free(c->P); free(c->Phalf); free(c->Mi);
    free(c->P32); free(c->Ph32); free(c->Mi32);
    free(c);
}

/* ------------------------------------------------------------ CRT tables */
void oz2_crt_setup(oz2_ctx *c)
{
    mpz_t P, Mi, t;
    mpz_inits(P, Mi, t, NULL);
    mpz_set_ui(P, 1);
    for (int i = 0; i < c->L; i++) mpz_mul_ui(P, P, c->mod[i].m);

    c->bits_P = (double)mpz_sizeinbase(P, 2);
    c->np = (mp_size_t)mpz_size(P);

    c->P     = (mp_limb_t *)oz2_alloc((size_t)c->np * sizeof(mp_limb_t));
    c->Phalf = (mp_limb_t *)oz2_alloc((size_t)c->np * sizeof(mp_limb_t));
    c->Mi    = (mp_limb_t *)oz2_alloc((size_t)c->L * (size_t)c->np * sizeof(mp_limb_t));

    memset(c->P, 0, (size_t)c->np * sizeof(mp_limb_t));
    mpn_copyi(c->P, mpz_limbs_read(P), (mp_size_t)mpz_size(P));

    mpz_fdiv_q_2exp(t, P, 1);
    memset(c->Phalf, 0, (size_t)c->np * sizeof(mp_limb_t));
    mpn_copyi(c->Phalf, mpz_limbs_read(t), (mp_size_t)mpz_size(t));

    for (int i = 0; i < c->L; i++) {
        mp_limb_t *dst = c->Mi + (size_t)i * (size_t)c->np;
        mpz_divexact_ui(Mi, P, c->mod[i].m);
        memset(dst, 0, (size_t)c->np * sizeof(mp_limb_t));
        mpn_copyi(dst, mpz_limbs_read(Mi), (mp_size_t)mpz_size(Mi));

        unsigned long r = mpz_fdiv_ui(Mi, c->mod[i].m);   /* M_i mod m_i */
        mpz_set_ui(t, r);
        mpz_t mm; mpz_init_set_ui(mm, c->mod[i].m);
        if (mpz_invert(t, t, mm) == 0) { fprintf(stderr, "oz2: moduli not coprime\n"); abort(); }
        c->mod[i].uinv = (uint32_t)mpz_get_ui(t);
        mpz_clear(mm);
    }
    /* 32-bit digit mirrors.  Two extra digits of headroom: the running sum
     * S = sum_l v_l * (P/m_l) can reach P * sum_l m_l, i.e. up to ~21 bits
     * more than P itself, and unlike the scalar path there is no separate
     * top limb to catch it. */
    c->n32  = (int)(2 * c->np) + 2;
    c->P32  = (uint32_t *)oz2_alloc((size_t)c->n32 * sizeof(uint32_t));
    c->Ph32 = (uint32_t *)oz2_alloc((size_t)c->n32 * sizeof(uint32_t));
    c->Mi32 = (uint32_t *)oz2_alloc((size_t)c->L * (size_t)c->n32 * sizeof(uint32_t));
    for (int k = 0; k < c->n32; k++) {
        int inrange = (k / 2) < (int)c->np;
        c->P32[k] = inrange ? (uint32_t)(c->P[k / 2] >> (32 * (k & 1))) : 0;
        for (int l = 0; l < c->L; l++)
            c->Mi32[(size_t)l * c->n32 + k] = inrange
                ? (uint32_t)(c->Mi[(size_t)l * (size_t)c->np + k / 2] >> (32 * (k & 1))) : 0;
    }
    mpz_fdiv_q_2exp(t, P, 1);
    mpz_add_ui(t, t, 1);                       /* floor(P/2) + 1 */
    for (int k = 0; k < c->n32; k++) {
        mp_size_t li = k / 2;
        mp_limb_t w = (li < (mp_size_t)mpz_size(t)) ? mpz_limbs_read(t)[li] : 0;
        c->Ph32[k] = (uint32_t)(w >> (32 * (k & 1)));
    }
    mpz_clears(P, Mi, t, NULL);
}

void oz2_ctx_report(const oz2_ctx *c, FILE *fp)
{
    int n1 = 0, n2 = 0;
    for (int i = 0; i < c->L; i++) { if (c->mod[i].nlimb == 1) n1++; else n2++; }
    fprintf(fp, "  Ozaki-II context (%s backend)\n",
            c->backend == OZ2_FP64 ? "binary64 DGEMM" :
#if defined(__aarch64__)
            "INT8 i8mm/SMMLA");
#else
            "AMX-INT8");
#endif
    fprintf(fp, "    K                 : %zu\n", c->K);
    fprintf(fp, "    significand t     : %u bits (%u base-2^16 digits)\n", c->t, c->nd);
    fprintf(fp, "    moduli L          : %d  (%d one-limb, %d two-limb)\n", c->L, n1, n2);
    fprintf(fp, "    GEMM planes       : %d\n", c->nplane);
    fprintf(fp, "    log2(P)           : %.1f bits (need > %.1f)\n",
            c->bits_P, 2.0 * c->t + log2((double)c->K) + 2.0);
    fprintf(fp, "    CRT limbs (np)    : %ld\n", (long)c->np);
    fprintf(fp, "    modulus range     : %u ... %u\n",
            c->mod[0].m, c->mod[c->L - 1].m);
}

/* Context honouring oz2_opts.nslice: 0 selects the heuristic optimum, 1
 * forces the single-pass construction, >1 forces that slice count.  If the
 * requested slicing cannot be realised (no modulus set covers the chunk
 * width, or the backend has no sliced kernel) the single-pass context is
 * returned, so callers never lose a result to a tuning choice. */
oz2_ctx *oz2_ctx_new_opts(size_t M, size_t N, size_t K, unsigned t_bits,
                          const oz2_opts *o)
{
    int ns = o ? o->nslice : 0;
    oz2_backend be = o ? o->backend : OZ2_AMX_INT8;
    if (ns == 1) return oz2_ctx_new(K, t_bits, be);
    /* GPU: the whole single-pass pipeline (incl. CRT) runs on the device, so
     * slicing -- which trades a narrower CRT for more host work -- only pays
     * at very high precision (OZ2_GPU_SLICE_T, default 15000 bits: the single-pass GPU CRT holds P < 2^32768). */
    /* With Toom-ns on the device (OZ2_GPU_TOOM, default on) slicing pays on
     * the GPU from the same point as on the CPU (GB10: Lotkin n=2048,
     * p=12544 347 s single pass -> 111 s sliced), so the default threshold
     * drops to 2500 bits: measured on GB10 (random n=2048, LU2), slicing
     * still loses at p = 1696 (complex 29.7 vs 27.2 s) and wins from
     * p = 3392 (real 26.3 vs 37.8 s, complex 67.1 vs 76.4 s). */
    const int gpu_toom = !getenv("OZ2_GPU_TOOM") || atoi(getenv("OZ2_GPU_TOOM")) != 0;
    if (ns == 0 && be == OZ2_FP64 && !getenv("OZ2_NSLICE") && oz2_gpu_active()) {
        unsigned tmax = getenv("OZ2_GPU_SLICE_T") ? (unsigned)atoi(getenv("OZ2_GPU_SLICE_T")) : (gpu_toom ? 2500u : 15000u);
        if (t_bits <= tmax) return oz2_ctx_new(K, t_bits, be);
    }
    if (ns == 0) {
        ns = oz2_slice_hint(M, N, K, t_bits, be);
        /* the hint balances conversion (~1/ns) against a schoolbook GEMM
         * window (~ns/2 products per modulus); the binary64 sliced driver
         * multiplies the chunks by Toom-ns (2ns-1 products), so the GEMM
         * side grows far more slowly and more slices pay.  Factor and cap
         * measured on Lotkin n=2048, p=12544 (OZ2_TOOM_NSF, OZ2_TOOM_NSMAX);
         * thin products (L_b, the TRSM) lose with more slices, so square-ish
         * shapes only. */
        const char *e = getenv("OZ2_SLICE_MUL");
        if (ns > 1 && be == OZ2_FP64 && (M < N ? M : N) >= 512 && K >= 256 && !(e && atoi(e) == 0) && !getenv("OZ2_NSLICE") && (!oz2_gpu_active() || gpu_toom)) {
            double f = getenv("OZ2_TOOM_NSF") ? atof(getenv("OZ2_TOOM_NSF")) : 2.0;
            int mx = getenv("OZ2_TOOM_NSMAX") ? atoi(getenv("OZ2_TOOM_NSMAX")) : 12;
            int v = (int)(ns * f + 0.5);
            ns = v > mx ? (ns > mx ? ns : mx) : v;
        }
    }
    if (ns <= 1) return oz2_ctx_new(K, t_bits, be);
    oz2_ctx *c = oz2_ctx_new_slice(K, t_bits, be, ns);
    return c ? c : oz2_ctx_new(K, t_bits, be);
}
