/* bench_thin.c -- Ozaki-II GEMM vs OpenMP MPFR on the thin shapes that
 * appear inside an LU panel (M x N x K with small N, K), at Lotkin
 * precision.  Decides the crossover K below which the recursive panel
 * should stay in plain MPFR.
 *
 *   ./bench/bench_thin p M "N,K list" ...      (see main)
 * Output columns: p M N K  t_naive  t_int8  t_fp64
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpfr.h>
#include "oz2.h"

static double now_s(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9*ts.tv_nsec; }

static void naive(size_t M, size_t N, size_t K, mpfr_t *A, mpfr_t *B, mpfr_t *C, unsigned p)
{
    #pragma omp parallel
    {
        mpfr_t t; mpfr_init2(t, p + 64);
        #pragma omp for collapse(2) schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (long j = 0; j < (long)N; j++)
                for (size_t h = 0; h < K; h++) {
                    mpfr_mul(t, A[i*K+h], B[h*N+j], MPFR_RNDN);
                    mpfr_sub(C[i*N+j], C[i*N+j], t, MPFR_RNDN);
                }
        mpfr_clear(t);
    }
}

static double run_oz(size_t M, size_t N, size_t K, mpfr_t *A, mpfr_t *B, mpfr_t *C,
                     unsigned p, oz2_backend be)
{
    oz2_opts o; oz2_opts_default(&o); o.backend = be;
    unsigned tb = p + 16 + (unsigned)ceil(log2((double)K));
    oz2_ctx *ctx = oz2_ctx_new_opts(M, N, K, tb, &o);   /* built once in the LU */
    double t0 = now_s();
    oz2_gemm_ctx(ctx, M, N, K, A, K, B, N, C, N, &o);
    double t = now_s() - t0;
    oz2_ctx_free(ctx);
    return t;
}

int main(int argc, char **argv)
{
    unsigned p = argc > 1 ? atoi(argv[1]) : 12544;
    size_t M   = argc > 2 ? atol(argv[2]) : 2048;
    for (int a = 3; a < argc; a++) {
        size_t N, K;
        if (sscanf(argv[a], "%zux%zu", &N, &K) != 2) continue;
        mpfr_t *A = malloc(M*K*sizeof(mpfr_t)), *B = malloc(K*N*sizeof(mpfr_t)),
               *C = malloc(M*N*sizeof(mpfr_t));
        gmp_randstate_t rs; gmp_randinit_default(rs);
        for (size_t e = 0; e < M*K; e++) { mpfr_init2(A[e], p); mpfr_urandomb(A[e], rs); }
        for (size_t e = 0; e < K*N; e++) { mpfr_init2(B[e], p); mpfr_urandomb(B[e], rs); }
        for (size_t e = 0; e < M*N; e++) { mpfr_init2(C[e], p); mpfr_set_zero(C[e], 1); }
        double tn = 0, t0; if (!getenv("NO_NAIVE")) { t0 = now_s(); naive(M, N, K, A, B, C, p); tn = now_s() - t0; }
        double ti = run_oz(M, N, K, A, B, C, p, OZ2_AMX_INT8);
        double tf = run_oz(M, N, K, A, B, C, p, OZ2_FP64);
        printf("%6u %6zu %6zu %6zu  naive %8.4f  int8 %8.4f  fp64 %8.4f   best/naive %.2f\n",
               p, M, N, K, tn, ti, tf, tn / (ti < tf ? ti : tf));
        fflush(stdout);
        for (size_t e = 0; e < M*K; e++) mpfr_clear(A[e]);
        for (size_t e = 0; e < K*N; e++) mpfr_clear(B[e]);
        for (size_t e = 0; e < M*N; e++) mpfr_clear(C[e]);
        free(A); free(B); free(C); gmp_randclear(rs);
    }
    return 0;
}
