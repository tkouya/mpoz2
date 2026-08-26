/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* example.c -- minimal use of the AMX-INT8 Ozaki-II multiple-precision GEMM. */
#include <stdio.h>
#include <stdlib.h>
#include "oz2.h"

int main(void)
{
    const size_t M = 200, N = 180, K = 500;
    const mpfr_prec_t prec = 256;               /* 256-bit result */

    mpfr_t *A = malloc(M*K*sizeof(mpfr_t));
    mpfr_t *B = malloc(K*N*sizeof(mpfr_t));
    mpfr_t *C = malloc(M*N*sizeof(mpfr_t));
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, 42);

    for (size_t i = 0; i < M*K; i++) { mpfr_init2(A[i], prec); mpfr_urandomb(A[i], st); }
    for (size_t i = 0; i < K*N; i++) { mpfr_init2(B[i], prec); mpfr_urandomb(B[i], st); }
    for (size_t i = 0; i < M*N; i++)   mpfr_init2(C[i], prec);

    oz2_opts o;
    oz2_opts_default(&o);
    o.verbose = 1;                 /* print the context and a phase breakdown */
    o.guard_bits = 16;             /* extra internal bits over `prec`         */

    if (oz2_gemm(M, N, K, A, K, B, N, C, N, &o) != 0) {
        fprintf(stderr, "oz2_gemm failed\n");
        return 1;
    }
    mpfr_printf("C[0][0] = %.30Rg\nC[1][2] = %.30Rg\n", C[0], C[N+2]);

    for (size_t i = 0; i < M*K; i++) mpfr_clear(A[i]);
    for (size_t i = 0; i < K*N; i++) mpfr_clear(B[i]);
    for (size_t i = 0; i < M*N; i++) mpfr_clear(C[i]);
    free(A); free(B); free(C); gmp_randclear(st);
    return 0;
}
