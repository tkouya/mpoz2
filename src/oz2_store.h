/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
#ifndef OZ2_STORE_H
#define OZ2_STORE_H
#include "oz2_internal.h"
#include <mpfr.h>
#include <gmp.h>
#include <math.h>

/* magnitude limbs + sign + binary exponent -> one MPFR number */
static inline void oz2_store_mpfr(mpfr_t *dst, mp_limb_t *xmag, mp_size_t np,
                                  int sg, mpfr_exp_t ex)
{
    mp_size_t n = np;
    while (n > 0 && xmag[n - 1] == 0) n--;
    if (n == 0) { mpfr_set_zero(*dst, 1); return; }
    mpz_t z;
    mpz_roinit_n(z, xmag, sg < 0 ? -n : n);
    mpfr_set_z_2exp(*dst, z, ex, MPFR_RNDN);
}

/* magnitude limbs + sign + binary exponent -> one DD/TD/QD expansion.
 * Peels off nc doubles most-significant-first, each carrying <=53 bits, by
 * reading a 64-bit window below the current top bit. The result is a
 * non-overlapping expansion, i.e. exactly dtq/gdtq's representation, and
 * is produced without constructing any mpfr_t. */
static inline void oz2_store_exp(double *dst, int nc, const mp_limb_t *xmag,
                                 mp_size_t np, int sg, mpfr_exp_t ex)
{
    for (int c = 0; c < nc; c++) dst[c] = 0.0;
    mp_size_t n = np;
    while (n > 0 && xmag[n - 1] == 0) n--;
    if (n == 0) return;
    /* index of the most significant set bit */
    int top = 63; while (!((xmag[n - 1] >> top) & 1ULL)) top--;
    long msb = (long)(n - 1) * 64 + top;            /* value = X * 2^ex     */
    long pos = msb;                                  /* next bit to emit     */
    double sign = (sg < 0) ? -1.0 : 1.0;
    for (int c = 0; c < nc && pos >= 0; c++) {
        /* take the 53 bits ending at 'pos' */
        long lo = pos - 52; if (lo < 0) lo = 0;
        int nbits = (int)(pos - lo + 1);
        uint64_t chunk = 0;
        for (int b = nbits - 1; b >= 0; b--) {
            long bit = lo + b;
            mp_size_t w = (mp_size_t)(bit >> 6);
            int sh = (int)(bit & 63);
            chunk = (chunk << 1) | ((w < n) ? ((xmag[w] >> sh) & 1ULL) : 0ULL);
        }
        /* the last component absorbs everything below it: round it to
         * nearest instead of truncating, so the whole expansion carries at
         * most 0.5 ulp rather than 1 ulp of error (this is what makes the
         * direct path match mpfr_set_z_2exp(..., MPFR_RNDN) on the MPFR
         * path; without it the relative error is exactly twice as large). */
        if (c == nc - 1 && lo > 0) {
            long rb = lo - 1;                    /* first discarded bit */
            mp_size_t rw = (mp_size_t)(rb >> 6);
            int rs = (int)(rb & 63);
            if (rw < n && ((xmag[rw] >> rs) & 1ULL)) {
                chunk++;
                if (chunk >> 53) { chunk >>= 1; lo++; }  /* carried out of 53 bits */
            }
        }
        if (chunk) dst[c] = sign * ldexp((double)chunk, (int)(lo + (long)ex));
        pos = lo - 1;
        /* skip leading zeros so the next component starts at its own msb */
        while (pos >= 0) {
            mp_size_t w = (mp_size_t)(pos >> 6);
            int sh = (int)(pos & 63);
            if ((w < n) && ((xmag[w] >> sh) & 1ULL)) break;
            pos--;
        }
    }
}

#endif /* OZ2_STORE_H */
