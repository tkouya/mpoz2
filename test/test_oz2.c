/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_oz2.c -- accuracy of the AMX-INT8 Ozaki-II GEMM against MPFR. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "oz2.h"
#include "oz2_internal.h"

static gmp_randstate_t rst;

static mpfr_t *alloc_mat(size_t n, mpfr_prec_t p)
{
    mpfr_t *m = malloc(n * sizeof(mpfr_t));
    for (size_t i = 0; i < n; i++) mpfr_init2(m[i], p);
    return m;
}
static void free_mat(mpfr_t *m, size_t n)
{ for (size_t i = 0; i < n; i++) mpfr_clear(m[i]); free(m); }

/* random in [-1,1), optionally with a wide exponent spread */
static void fill(mpfr_t *m, size_t n, int spread)
{
    for (size_t i = 0; i < n; i++) {
        mpfr_urandomb(m[i], rst);
        mpfr_mul_2si(m[i], m[i], 1, MPFR_RNDN);
        mpfr_sub_ui(m[i], m[i], 1, MPFR_RNDN);
        if (spread) mpfr_mul_2si(m[i], m[i], (long)(gmp_urandomm_ui(rst, 2u*spread+1)) - spread, MPFR_RNDN);
    }
}

/* exact-ish reference: accumulate at prec + 128 bits */
static void ref_gemm(size_t M, size_t N, size_t K, const mpfr_t *A, const mpfr_t *B,
                     mpfr_t *R, mpfr_prec_t p)
{
#pragma omp parallel
    {
        mpfr_t acc, t;
        mpfr_init2(acc, p + 160); mpfr_init2(t, p + 160);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (size_t j = 0; j < N; j++) {
                mpfr_set_zero(acc, 1);
                for (size_t k = 0; k < K; k++) {
                    mpfr_mul(t, A[(size_t)i*K+k], B[k*N+j], MPFR_RNDN);
                    mpfr_add(acc, acc, t, MPFR_RNDN);
                }
                mpfr_set(R[(size_t)i*N+j], acc, MPFR_RNDN);
            }
        mpfr_clear(acc); mpfr_clear(t);
    }
}

/* max relative error, in units of 2^-p (ulp of the result) */
static double maxrelerr(const mpfr_t *C, const mpfr_t *R, size_t n, mpfr_prec_t p)
{
    double worst = 0.0;
    mpfr_t d, r;
    mpfr_init2(d, 128); mpfr_init2(r, 128);
    for (size_t i = 0; i < n; i++) {
        mpfr_sub(d, C[i], R[i], MPFR_RNDN);
        if (mpfr_zero_p(d)) continue;
        if (mpfr_zero_p(R[i])) { worst = INFINITY; break; }
        mpfr_div(r, d, R[i], MPFR_RNDN);
        double e = fabs(mpfr_get_d(r, MPFR_RNDN)) * ldexp(1.0, (int)p);
        if (e > worst) worst = e;
    }
    mpfr_clear(d); mpfr_clear(r);
    return worst;
}

static int run_be(size_t M, size_t N, size_t K, mpfr_prec_t p, int spread,
                  unsigned guard, oz2_backend be)
{
    mpfr_t *A = alloc_mat(M*K, p), *B = alloc_mat(K*N, p);
    mpfr_t *C = alloc_mat(M*N, p), *R = alloc_mat(M*N, p);
    fill(A, M*K, spread); fill(B, K*N, spread);

    oz2_opts o; oz2_opts_default(&o); o.guard_bits = guard; o.backend = be;
    double t0 = oz2_wtime();
    int rc = oz2_gemm(M, N, K, A, K, B, N, C, N, &o);
    double t1 = oz2_wtime();
    ref_gemm(M, N, K, A, B, R, p);
    double t2 = oz2_wtime();

    double err = maxrelerr(C, R, M*N, p);
    printf("  %-9s prec=%4ld M=%4zu N=%4zu K=%5zu spread=%2d : "
           "err = %8.2f ulp   oz2 %7.3fs  mpfr %8.3fs  (x%.1f)\n",
           be == OZ2_FP64 ? "FP64" : "AMX-INT8",
           (long)p, M, N, K, spread, err, t1-t0, t2-t1, (t2-t1)/(t1-t0));
    free_mat(A,M*K); free_mat(B,K*N); free_mat(C,M*N); free_mat(R,M*N);
    return rc != 0 || !(err < 64.0);
}

static int run(size_t M, size_t N, size_t K, mpfr_prec_t p, int spread, unsigned guard)
{
    int bad = run_be(M,N,K,p,spread,guard,OZ2_AMX_INT8);
    bad |= run_be(M,N,K,p,spread,guard,OZ2_FP64);
    return bad;
}

int main(int argc, char **argv)
{
    gmp_randinit_default(rst); gmp_randseed_ui(rst, 20260818);
    if (oz2_amx_enable()) { fprintf(stderr, "AMX not available\n"); return 77; }
    int bad = 0;
    printf("Ozaki-II / AMX-INT8 accuracy test (error in ulp of the target precision)\n");
    bad |= run( 32,  32,   64,  53, 0, 16);
    bad |= run( 64,  64,  256,  53, 0, 16);
    bad |= run( 64,  64,  256,  53, 8, 16);
    bad |= run( 64,  64,  256, 106, 0, 16);
    bad |= run( 64,  64,  256, 113, 0, 16);
    bad |= run( 64,  64,  256, 128, 4, 16);
    bad |= run( 64,  64,  256, 256, 0, 16);
    bad |= run( 64,  64,  256, 512, 0, 16);
    bad |= run( 48,  80,  333, 200, 3, 16);
    bad |= run(129,  65,  777,  53, 0, 16);
    bad |= run(256, 256, 1024, 106, 0, 16);
    (void)argc; (void)argv;
    printf(bad ? "FAILED\n" : "OK\n");
    gmp_randclear(rst);
    return bad;
}
