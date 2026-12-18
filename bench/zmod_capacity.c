/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* zmod_capacity.c -- where the 2M modulus supply runs out.
 *
 * The 2M method needs a square root of -1 modulo every modulus it uses, i.e.
 * every prime factor of the modulus must be = 1 (mod 4).  That restriction
 * costs essentially nothing on the binary64 back-end (its moduli are drawn
 * from an unbounded supply of ~21-bit primes, half of which qualify) and a
 * great deal on the INT8 back-end, whose *cheap* one-limb moduli are the
 * prime powers <= 255.
 *
 * This tool prints, for both back-ends:
 *   - the largest internal significand width t a pure-2M modulus set reaches;
 *   - the plan the hybrid planner produces at a range of target precisions,
 *     i.e. how many moduli fall back to 3M and what that costs in GEMM planes.
 *
 * There is no counterpart to this in the real Ozaki scheme II: it is created
 * entirely by the 2M factorisation of x^2 + 1.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "oz2_complex.h"
#include "oz2_internal.h"

static void capacity_line(size_t K, oz2_backend be, const char *name)
{
    unsigned all = oz2_zctx_max_t_2m(K, be);
    unsigned l1  = oz2_zctx_max_t_2m_1limb(K, be);
    unsigned rl  = oz2_ctx_max_t(K, be);
    printf("  %-9s K=%-6zu  max t : real(any) %8u   2M(any) %8u   2M(1-limb) %8u\n",
           name, K, rl, all, l1);
}

/* p -> t the way the drivers do it: t = p + guard + ceil(log2 K) */
static unsigned tof(unsigned p, size_t K)
{ return p + 16u + (unsigned)ceil(log2((double)K)); }

static void plan_line(size_t K, unsigned p, oz2_backend be)
{
    unsigned t = tof(p, K);
    oz2_zctx *h = oz2_zctx_new(K, t, be, OZ2_Z2M_HYBRID);
    oz2_zctx *m3 = oz2_zctx_new(K, t, be, OZ2_Z3M);
    oz2_zctx *m2 = oz2_zctx_new(K, t, be, OZ2_Z2M);
    if (!h || !m3) { printf("  p=%-6u  (no context)\n", p); goto out; }
    printf("  p=%-6u t=%-6u | hybrid: L=%-4d 2M=%-4d 3M=%-4d planes=%-5d"
           " | pure 3M: planes=%-5d | pure 2M: %s",
           p, t, h->rc->L, h->n2m, h->n3m, h->zplanes, m3->zplanes,
           m2 ? "ok" : "EXHAUSTED");
    if (m2) printf(" planes=%d", m2->zplanes);
    printf("  | hybrid/3M = %.3f\n", (double)h->zplanes / (double)m3->zplanes);
out:
    oz2_zctx_free(h); oz2_zctx_free(m3); oz2_zctx_free(m2);
}

int main(int argc, char **argv)
{
    size_t K = (argc > 1) ? (size_t)strtoul(argv[1], NULL, 10) : 4096;

    printf("# 2M modulus capacity of the complex Ozaki-II scheme\n");
    printf("# 'max t' is the largest internal significand width the modulus\n");
    printf("# set can reconstruct; the usable output precision is about\n");
    printf("# t - 16 - ceil(log2 K).\n\n");
    capacity_line(K, OZ2_FP64,     "binary64");
    capacity_line(K, OZ2_AMX_INT8, "INT8");

    printf("\n# plan chosen by the hybrid planner (greedy on GEMM planes per bit)\n");
    printf("# 'planes' counts real GEMM planes over all moduli:\n");
    printf("#   one-limb modulus: 2 planes on 2M, 3 on 3M\n");
    printf("#   two-limb modulus: 6 planes on 2M, 9 on 3M (balanced base 128)\n");

    const unsigned PS[] = { 53, 106, 159, 212, 424, 848, 1024, 2048 };
    printf("\n## binary64 back-end, K = %zu\n", K);
    for (unsigned i = 0; i < sizeof PS / sizeof *PS; i++)
        plan_line(K, PS[i], OZ2_FP64);

    printf("\n## INT8 back-end, K = %zu\n", K);
    for (unsigned i = 0; i < sizeof PS / sizeof *PS; i++)
        plan_line(K, PS[i], OZ2_AMX_INT8);

    printf("\n## INT8, fine sweep across the exhaustion point\n");
    for (unsigned p = 40; p <= 200; p += 10) plan_line(K, p, OZ2_AMX_INT8);

    return 0;
}
