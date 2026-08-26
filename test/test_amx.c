/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_amx.c -- exactness and speed of the AMX INT8 GEMM kernel. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "oz2.h"
#include "oz2_internal.h"

static uint64_t rs = 88172645463325252ull;
static int8_t rnd8(int lim) { rs ^= rs<<13; rs ^= rs>>7; rs ^= rs<<17;
                              return (int8_t)((int)(rs % (2u*lim+1)) - lim); }

static int one(size_t M, size_t N, size_t K, int lim, int check)
{
    size_t MP = OZ2_ALIGN(M,32), NP = OZ2_ALIGN(N,32);
    int8_t *A = malloc(M*K), *B = malloc(K*N);
    int8_t *PA = oz2_alloc(oz2_amx_packA_size(M,K));
    int8_t *PB = oz2_alloc(oz2_amx_packB_size(K,N));
    int32_t *C = oz2_alloc(MP*NP*sizeof(int32_t));
    for (size_t i=0;i<M*K;i++) A[i]=rnd8(lim);
    for (size_t i=0;i<K*N;i++) B[i]=rnd8(lim);
    oz2_amx_packA_ref(M,K,A,K,PA);
    oz2_amx_packB_ref(K,N,B,N,PB);

    double t0 = oz2_wtime();
    oz2_amx_gemm_i8(M,N,K,PA,PB,C);
    double dt = oz2_wtime()-t0;

    long bad = 0;
    if (check) {
#pragma omp parallel for reduction(+:bad)
        for (long i=0;i<(long)M;i++)
            for (size_t j=0;j<N;j++) {
                long s=0; for (size_t k=0;k<K;k++) s += (long)A[i*K+k]*B[k*N+j];
                if (s != C[i*NP+j]) bad++;
            }
    }
    printf("  M=%5zu N=%5zu K=%5zu |v|<=%3d : %8.4f s  %8.1f Gop/s  mismatches=%ld\n",
           M,N,K,lim,dt, 2.0*M*N*K/dt*1e-9, bad);
    free(A); free(B); oz2_free(PA); oz2_free(PB); oz2_free(C);
    return bad != 0;
}

int main(void)
{
    if (oz2_amx_enable()) { fprintf(stderr,"AMX not available\n"); return 77; }
    printf("AMX-INT8 exact GEMM test\n");
    int bad = 0;
    bad |= one(32,32,64,127,1);
    bad |= one(17,13,50,127,1);
    bad |= one(100,100,200,127,1);
    bad |= one(256,256,512,127,1);
    bad |= one(513,257,1000,127,1);
    bad |= one(1024,1024,1024,127,1);
    printf("performance (no check):\n");
    one(2048,2048,2048,127,0);
    one(4096,4096,4096,127,0);
    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}
