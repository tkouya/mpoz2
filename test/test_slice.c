/* test_slice.c -- the sliced (digit-group) driver must reproduce the
 * single-pass result bit for bit, for both backends, across slice counts,
 * precisions and non-square shapes.  Reference is MPFR at 2p+64 bits.     */
#include "oz2.h"
#include "oz2_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpfr.h>

static int one(size_t M, size_t N, size_t K, unsigned p, oz2_backend be, int ns)
{
    mpfr_t *A = malloc(M*K*sizeof(mpfr_t)), *B = malloc(K*N*sizeof(mpfr_t));
    mpfr_t *C = malloc(M*N*sizeof(mpfr_t));
    gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 20260826u);
    for (size_t i = 0; i < M*K; i++) { mpfr_init2(A[i],p); mpfr_urandomb(A[i],rs);
        mpfr_mul_2si(A[i],A[i],1,MPFR_RNDN); mpfr_sub_ui(A[i],A[i],1,MPFR_RNDN); }
    for (size_t i = 0; i < K*N; i++) { mpfr_init2(B[i],p); mpfr_urandomb(B[i],rs);
        mpfr_mul_2si(B[i],B[i],1,MPFR_RNDN); mpfr_sub_ui(B[i],B[i],1,MPFR_RNDN); }
    for (size_t i = 0; i < M*N; i++) mpfr_init2(C[i],p);

    oz2_opts o; oz2_opts_default(&o);
    o.backend = be; o.guard_bits = 26; o.nslice = ns;
    if (oz2_gemm(M,N,K,A,K,B,N,C,N,&o) != 0) { printf("  gemm failed\n"); return 1; }

    mpfr_t s, t, d; mpfr_init2(s, 2*p+64); mpfr_init2(t, 2*p+64); mpfr_init2(d, p);
    int bad = 0;
    for (size_t q = 0; q < 32; q++) {
        size_t e = (q * 7919u) % (M*N), i = e / N, j = e % N;
        mpfr_set_zero(s,1);
        for (size_t k = 0; k < K; k++) { mpfr_mul(t,A[i*K+k],B[k*N+j],MPFR_RNDN);
                                         mpfr_add(s,s,t,MPFR_RNDN); }
        mpfr_set(d, s, MPFR_RNDN);
        if (!mpfr_equal_p(d, C[e])) bad++;
    }
    printf("  %-4s M=%-5zu N=%-5zu K=%-5zu p=%-6u nslice=%-3d : %s\n",
           be == OZ2_FP64 ? "fp64" : "int8", M, N, K, p, ns,
           bad ? "MISMATCH" : "exact");
    for (size_t i=0;i<M*K;i++) mpfr_clear(A[i]);
    for (size_t i=0;i<K*N;i++) mpfr_clear(B[i]);
    for (size_t i=0;i<M*N;i++) mpfr_clear(C[i]);
    mpfr_clear(s); mpfr_clear(t); mpfr_clear(d);
    free(A); free(B); free(C); gmp_randclear(rs);
    return bad;
}

int main(void)
{
    static const unsigned P[] = { 113, 256, 1024, 2048 };
    static const int NS[] = { 1, 2, 3, 5, 8, 0 };   /* 0 = heuristic */
    int bad = 0;
    printf("sliced driver vs MPFR reference\n");
    for (int b = 0; b < 2; b++) {
        oz2_backend be = b ? OZ2_FP64 : OZ2_AMX_INT8;
        for (size_t pi = 0; pi < sizeof P / sizeof *P; pi++)
            for (size_t si = 0; si < sizeof NS / sizeof *NS; si++)
                bad += one(96, 96, 128, P[pi], be, NS[si]);
        /* non-square, and a K that is not a multiple of the tile width */
        bad += one(48, 130, 333, 1024, be, 0);
        bad += one(130, 48, 333, 1024, be, 4);
        bad += one(64,  64,  17, 2048, be, 6);
    }
    printf(bad ? "FAILED (%d mismatching elements)\n" : "OK\n", bad);
    return bad != 0;
}
