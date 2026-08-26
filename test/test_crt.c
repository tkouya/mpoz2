/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_crt.c -- AVX-512 batched CRT vs. the scalar GMP mpn reference. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "oz2.h"
#include "oz2_internal.h"

int main(void)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, 12345);
    int bad = 0;
    for (int bi = 0; bi < 2; bi++)
    for (unsigned t = 40; t <= 1120; t += 8) {
        oz2_backend be = bi ? OZ2_FP64 : OZ2_AMX_INT8;
        oz2_ctx *c = oz2_ctx_new(4096, t, be);
        if (!c) { printf("  t=%4u : no context\n", t); continue; }
        const int L = c->L;
        const size_t BS = 32;
        uint32_t *res = oz2_alloc(L * BS * sizeof(uint32_t));
        mp_limb_t *S  = oz2_alloc((size_t)(c->np + 2) * sizeof(mp_limb_t));
        mp_limb_t *x1 = oz2_alloc((size_t)(c->np + 2) * sizeof(mp_limb_t));
        uint64_t  *W  = oz2_alloc(oz2_crt_batch8_work(c) * sizeof(uint64_t));
        mp_limb_t *x8 = oz2_alloc(8 * (size_t)c->np * sizeof(mp_limb_t));
        int sg8[8];
        long ndiff = 0, nscal = 0, nvec = 0;

        for (int trial = 0; trial < 60; trial++) {
            /* pick a random signed integer |x| < P/2 and derive its residues */
            mpz_t x, P, r; mpz_inits(x, P, r, NULL);
            mpz_import(P, (size_t)c->np, -1, sizeof(mp_limb_t), 0, 0, c->P);
            for (int v = 0; v < 8; v++) {
                mpz_urandomm(x, st, P);
                mpz_fdiv_q_2exp(x, x, 1);
                if (gmp_urandomb_ui(st, 1)) mpz_neg(x, x);
                for (int l = 0; l < L; l++) {
                    mpz_mod_ui(r, x, c->mod[l].m);
                    res[(size_t)l * BS + v] = (uint32_t)mpz_get_ui(r);
                }
                int s1 = oz2_crt_one(c, res + v, BS, 1, S, x1);
                /* keep the scalar answer for lane v */
                mpz_t y; mpz_init(y);
                mpz_import(y, (size_t)c->np, -1, sizeof(mp_limb_t), 0, 0, x1);
                if (s1 < 0) mpz_neg(y, y);
                if (mpz_cmp(y, x) != 0) { ndiff++; nscal++; }
                mpz_clear(y);
            }
            oz2_crt_batch8(c, res, BS, 1, W, x8, sg8);
            for (int v = 0; v < 8; v++) {
                mpz_t y; mpz_init(y);
                mpz_import(y, (size_t)c->np, -1, sizeof(mp_limb_t), 0, 0,
                           x8 + (size_t)v * c->np);
                if (sg8[v] < 0) mpz_neg(y, y);
                int s1 = oz2_crt_one(c, res + v, BS, 1, S, x1);
                mpz_t z; mpz_init(z);
                mpz_import(z, (size_t)c->np, -1, sizeof(mp_limb_t), 0, 0, x1);
                if (s1 < 0) mpz_neg(z, z);
                if (mpz_cmp(y, z) != 0) { ndiff++; nvec++; if (nvec==1) gmp_printf("      first: batch=%Zd scalar=%Zd\n", y, z); }
                mpz_clears(y, z, NULL);
            }
            mpz_clears(x, P, r, NULL);
        }
        if (ndiff)
            printf("  t=%4u bits  L=%3d  np=%2ld n32=%3d : FAIL "
                   "(scalar-vs-truth %ld, batch-vs-scalar %ld)\n",
                   t, L, (long)c->np, c->n32, nscal, nvec);
        bad |= (ndiff != 0);
        oz2_free(res); oz2_free(S); oz2_free(x1); oz2_free(W); oz2_free(x8);
        oz2_ctx_free(c);
    }
    gmp_randclear(st);
    printf("  swept t = 40..1120 bits, both backends, both CRT paths vs. exact integers\n");
    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}
