/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_cuda_mp_io_test.cu -- round-trip correctness check for
// mpfr_to_cu_freal<PB>()/cu_freal_to_mpfr<PB>() (oz2_cuda_mp_io.cuh, Phase 5).
// Build: see Makefile target oz2_cuda_mp_io_test
#include <cstdio>
#include <cstdlib>
#include <gmp.h>
#include "oz2_cuda_mp_io.cuh"

template<int PB>
static double check(int trials)
{
    gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 7);
    mpfr_t v, back, diff;
    mpfr_init2(v, PB); mpfr_init2(back, PB); mpfr_init2(diff, PB + 64);
    double maxrel = 0.0;
    for (int t = 0; t < trials; t++) {
        mpfr_urandomb(v, rs);
        mpfr_mul_2si(v, v, (rand() % 41) - 20, MPFR_RNDN); // scatter exponent
        if (rand() & 1) mpfr_neg(v, v, MPFR_RNDN);
        cu_freal<PB> c;
        mpfr_to_cu_freal<PB>(c, v);
        cu_freal_to_mpfr<PB>(back, c);
        mpfr_sub(diff, back, v, MPFR_RNDN);
        double rel = mpfr_zero_p(v) ? (mpfr_zero_p(back) ? 0.0 : 1.0)
                                     : fabs(mpfr_get_d(diff, MPFR_RNDN) / mpfr_get_d(v, MPFR_RNDN));
        if (rel > maxrel) maxrel = rel;
    }
    mpfr_clear(v); mpfr_clear(back); mpfr_clear(diff);
    gmp_randclear(rs);
    return maxrel;
}

// optional CSV logging, cf. README.md "他プラットフォームでの検証"
static void csv_row(int pb, int trials, double relerr)
{
    const char *path = getenv("OZ2_CSV");
    if (!path) return;
    FILE *f = fopen(path, "r");
    bool need_header = !f || fseek(f, 0, SEEK_END) || ftell(f) == 0;
    if (f) fclose(f);
    f = fopen(path, "a");
    if (!f) return;
    if (need_header) fprintf(f, "platform,test,pb,trials,max_relerr\n");
    const char *platform = getenv("OZ2_PLATFORM");
    if (!platform) platform = "unknown";
    fprintf(f, "%s,mpfr_cufreal_roundtrip,%d,%d,%.3e\n", platform, pb, trials, relerr);
    fclose(f);
}

int main()
{
    srand(1);
    printf("PB    max |round-trip relerr|   (0 = bit-exact)\n");
    double r;
    r = check<128>(2000);  printf("%-5d %.3e\n", 128,  r); csv_row(128, 2000, r);
    r = check<256>(2000);  printf("%-5d %.3e\n", 256,  r); csv_row(256, 2000, r);
    r = check<512>(1000);  printf("%-5d %.3e\n", 512,  r); csv_row(512, 1000, r);
    r = check<1024>(500);  printf("%-5d %.3e\n", 1024, r); csv_row(1024, 500, r);
    return 0;
}
