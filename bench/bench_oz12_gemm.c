/* bench_oz12_gemm.c -- Ozaki-I vs Ozaki-II multiple-precision GEMM, real and
 * complex (Ozaki-II complex = 2M), against a plain MPFR/MPC reference.
 *
 *   ./bench/bench_oz12_gemm M N K p [cplx=0|1] [check=1]
 * Entries are uniform in (-1,1) at the full working precision p.  The error
 * is reported as correct bits = -log2(max |C - Cref| / max |Cref|).
 * env: OZ1_WDROP, OZ1_G (Ozaki-I slice width / group), OZ2_NSLICE
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "oz2.h"
#include "oz2_complex.h"
#include "oz1.h"

static double now_s(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

static gmp_randstate_t rs;

static double bits_real(size_t n, const mpfr_t *C, const mpfr_t *R, mpfr_prec_t p)
{
    mpfr_t d, mx, md; mpfr_init2(d, p + 64); mpfr_init2(mx, 64); mpfr_init2(md, 64);
    mpfr_set_zero(mx, 1); mpfr_set_zero(md, 1);
    for (size_t e = 0; e < n; e++) {
        mpfr_sub(d, C[e], R[e], MPFR_RNDN); mpfr_abs(d, d, MPFR_RNDN);
        if (mpfr_cmp(d, md) > 0) mpfr_set(md, d, MPFR_RNDU);
        if (mpfr_cmpabs(R[e], mx) > 0) mpfr_abs(mx, R[e], MPFR_RNDU);
    }
    double b = mpfr_zero_p(md) ? (double)p : (double)(mpfr_get_exp(mx) - mpfr_get_exp(md));
    mpfr_clear(d); mpfr_clear(mx); mpfr_clear(md);
    return b;
}

int main(int argc, char **argv)
{
    size_t M = argc > 1 ? atol(argv[1]) : 512, N = argc > 2 ? atol(argv[2]) : 512, K = argc > 3 ? atol(argv[3]) : 128;
    unsigned p = argc > 4 ? atoi(argv[4]) : 212;
    int cplx = argc > 5 ? atoi(argv[5]) : 0;
    int check = argc > 6 ? atoi(argv[6]) : 1;
    gmp_randinit_default(rs); gmp_randseed_ui(rs, 12345);
    oz2_opts opts; oz2_opts_default(&opts); if (getenv("OZ2_VERBOSE")) opts.verbose = 1; opts.backend = OZ2_FP64;
    unsigned t = p + 16 + (unsigned)ceil(log2((double)K));

    if (!cplx) {
        mpfr_t *A = malloc(M * K * sizeof(mpfr_t)), *B = malloc(K * N * sizeof(mpfr_t));
        mpfr_t *C1 = malloc(M * N * sizeof(mpfr_t)), *C2 = malloc(M * N * sizeof(mpfr_t)), *R = malloc(M * N * sizeof(mpfr_t));
        for (size_t e = 0; e < M * K; e++) { mpfr_init2(A[e], p); mpfr_urandomb(A[e], rs); mpfr_mul_2si(A[e], A[e], 1, MPFR_RNDN); mpfr_sub_ui(A[e], A[e], 1, MPFR_RNDN); }
        for (size_t e = 0; e < K * N; e++) { mpfr_init2(B[e], p); mpfr_urandomb(B[e], rs); mpfr_mul_2si(B[e], B[e], 1, MPFR_RNDN); mpfr_sub_ui(B[e], B[e], 1, MPFR_RNDN); }
        for (size_t e = 0; e < M * N; e++) { mpfr_init2(C1[e], p); mpfr_init2(C2[e], p); mpfr_init2(R[e], p + 64); }
        /* warm-up */
        oz1_gemm(M < 64 ? M : 64, N < 64 ? N : 64, K, A, K, B, N, C1, N, t, 0, NULL);
        if (getenv("OZ2_GPU")) {   /* one full-size pass: pinned/device buffers are grow-only */
            oz1_gemm(M, N, K, A, K, B, N, C1, N, t, 1, NULL);
            oz2_ctx *cw = oz2_ctx_new_opts(M, N, K, t, &opts);
            oz2_gemm_ctx(cw, M, N, K, A, K, B, N, C2, N, &opts); oz2_ctx_free(cw);
        }
        oz1_prof pf; memset(&pf, 0, sizeof pf);
        double t0 = now_s();
        oz1_gemm(M, N, K, A, K, B, N, C1, N, t, 0, &pf);
        double t1 = now_s() - t0;
        oz1_prof pfx; memset(&pfx, 0, sizeof pfx);
        t0 = now_s();
        oz1_gemm(M, N, K, A, K, B, N, R, N, t, 1, &pfx);   /* exact variant, timing only */
        double t1x = now_s() - t0;
        oz2_ctx *ctx = oz2_ctx_new_opts(M, N, K, t, &opts);
        t0 = now_s();
        oz2_gemm_ctx(ctx, M, N, K, A, K, B, N, C2, N, &opts);
        double t2 = now_s() - t0;
        int L = ctx->L, ns = ctx->nslice;
        oz2_ctx_free(ctx);
        double b1 = 0, b2 = 0;
        if (check) {
#pragma omp parallel
            {
                mpfr_t acc, tt; mpfr_init2(acc, 2 * p + 64); mpfr_init2(tt, 2 * p + 8);
#pragma omp for collapse(2) schedule(static)
                for (long i = 0; i < (long)M; i++)
                    for (long j = 0; j < (long)N; j++) {
                        mpfr_set_zero(acc, 1);
                        for (size_t h = 0; h < K; h++) { mpfr_mul(tt, A[i*K+h], B[h*N+j], MPFR_RNDN); mpfr_add(acc, acc, tt, MPFR_RNDN); }
                        mpfr_set(R[i*N+j], acc, MPFR_RNDN);
                    }
                mpfr_clear(acc); mpfr_clear(tt);
            }
            b1 = bits_real(M * N, C1, R, p); b2 = bits_real(M * N, C2, R, p);
        }
        printf("real M=%zu N=%zu K=%zu p=%u t=%u | OZ1 %.3f s (exact %.3f s) s=%d w=%d g=%d D=%d gemm=%ld split %.3f gemm %.3f acc %.3f out %.3f  %.1f GF/s bits %.1f"
               " | OZ2 %.3f s L=%d nslice=%d bits %.1f | OZ2/OZ1 %.2f\n",
               M, N, K, p, t, t1, t1x, pf.s, pf.w, pf.g, pf.D, pf.ngemm, pf.t_split, pf.t_gemm, pf.t_acc, pf.t_out,
               pf.flops / pf.t_gemm * 1e-9, b1, t2, L, ns, b2, t2 / t1);
    } else {
        mpc_t *A = malloc(M * K * sizeof(mpc_t)), *B = malloc(K * N * sizeof(mpc_t));
        mpc_t *C1 = malloc(M * N * sizeof(mpc_t)), *C2 = malloc(M * N * sizeof(mpc_t)), *R = malloc(M * N * sizeof(mpc_t));
        for (size_t e = 0; e < M * K; e++) { mpc_init2(A[e], p); mpc_urandom(A[e], rs); mpc_mul_2si(A[e], A[e], 1, MPC_RNDNN); mpc_sub_ui(A[e], A[e], 1, MPC_RNDNN); mpfr_sub_ui(mpc_imagref(A[e]), mpc_imagref(A[e]), 1, MPFR_RNDN); }
        for (size_t e = 0; e < K * N; e++) { mpc_init2(B[e], p); mpc_urandom(B[e], rs); mpc_mul_2si(B[e], B[e], 1, MPC_RNDNN); mpc_sub_ui(B[e], B[e], 1, MPC_RNDNN); mpfr_sub_ui(mpc_imagref(B[e]), mpc_imagref(B[e]), 1, MPFR_RNDN); }
        for (size_t e = 0; e < M * N; e++) { mpc_init2(C1[e], p); mpc_init2(C2[e], p); mpc_init2(R[e], p + 64); }
        oz1_zgemm(M < 64 ? M : 64, N < 64 ? N : 64, K, A, K, B, N, C1, N, t, 0, NULL);
        if (getenv("OZ2_GPU")) {
            oz1_zgemm(M, N, K, A, K, B, N, C1, N, t, 1, NULL);
            oz2_zctx *zw = oz2_zctx_new_opts(M, N, K, t, &opts, OZ2_Z2M);
            oz2_zgemm_ctx(zw, M, N, K, A, K, B, N, C2, N, &opts); oz2_zctx_free(zw);
        }
        oz1_prof pf; memset(&pf, 0, sizeof pf);
        double t0 = now_s();
        oz1_zgemm(M, N, K, A, K, B, N, C1, N, t, 0, &pf);
        double t1 = now_s() - t0;
        oz2_zctx *zc = oz2_zctx_new_opts(M, N, K, t, &opts, OZ2_Z2M);
        t0 = now_s();
        oz2_zgemm_ctx(zc, M, N, K, A, K, B, N, C2, N, &opts);
        double t2 = now_s() - t0;
        int L = zc->rc->L;
        oz2_zctx_free(zc);
        double b1 = 0, b2 = 0;
        if (check) {
            oz2_zgemm_ref(M, N, K, A, K, B, N, R, N, 64);
            mpfr_t *Rr = malloc(M * N * 2 * sizeof(mpfr_t)), *X1 = malloc(M * N * 2 * sizeof(mpfr_t)), *X2 = malloc(M * N * 2 * sizeof(mpfr_t));
            for (size_t e = 0; e < M * N; e++) {
                Rr[2*e][0] = mpc_realref(R[e])[0]; Rr[2*e+1][0] = mpc_imagref(R[e])[0];
                X1[2*e][0] = mpc_realref(C1[e])[0]; X1[2*e+1][0] = mpc_imagref(C1[e])[0];
                X2[2*e][0] = mpc_realref(C2[e])[0]; X2[2*e+1][0] = mpc_imagref(C2[e])[0];
            }
            b1 = bits_real(2 * M * N, X1, Rr, p); b2 = bits_real(2 * M * N, X2, Rr, p);
        }
        printf("cplx M=%zu N=%zu K=%zu p=%u t=%u | OZ1-3M %.3f s s=%d w=%d g=%d D=%d gemm=%ld split %.3f gemm %.3f acc %.3f out %.3f  %.1f GF/s bits %.1f"
               " | OZ2-2M %.3f s L=%d bits %.1f | OZ2/OZ1 %.2f\n",
               M, N, K, p, t, t1, pf.s, pf.w, pf.g, pf.D, pf.ngemm, pf.t_split, pf.t_gemm, pf.t_acc, pf.t_out,
               pf.flops / pf.t_gemm * 1e-9, b1, t2, L, b2, t2 / t1);
    }
    return 0;
}
