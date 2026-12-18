/* bench_oz1_f32.c -- Ozaki I on binary32 GEMMs (OZ1_GPU_F32=1..4) against
 * the binary64 GPU path, real and complex.  Run with OZ2_GPU=1.
 *
 *   ./bench/bench_oz1_f32 M N K p [cplx=0|1] [modes=01234] [reps=3]
 *
 * mode 0 = binary64 DGEMM (reference path), 1 = FP32 SIMT, 2 = TF32,
 * 3 = FP16, 4 = BF16 tensor cores.  For every mode:
 *   exact  : all anti-diagonals = exact product of the quantised operands;
 *            must be bit-identical to mode 0 (column "same").
 *   trunc  : the default (truncated) variant, best of reps, and its correct
 *            bits against the exact result of mode 0.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <gmp.h>
#include <mpfr.h>
#include <mpc.h>
#include "oz1.h"

static double now_s(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

static void setmode(int m)
{ if (m == 0) unsetenv("OZ1_GPU_F32"); else { char b[8]; snprintf(b, sizeof b, "%d", m); setenv("OZ1_GPU_F32", b, 1); } }

/* bits = -log2(max|X-R| / max|R|) over n mpfr values; also counts unequal */
static mpfr_t *gX, *gR; static mpc_t *gzX, *gzR;
static mpfr_ptr getv(int which, size_t e)
{
    if (gX) return which ? gR[e] : gX[e];
    mpc_t *z = which ? gzR : gzX;
    return (e & 1) ? mpc_imagref(z[e >> 1]) : mpc_realref(z[e >> 1]);
}
static double bits_cmp(size_t n, mpfr_prec_t p, size_t *neq)
{
    mpfr_t d, mx, md; mpfr_init2(d, p + 64); mpfr_init2(mx, 64); mpfr_init2(md, 64);
    mpfr_set_zero(mx, 1); mpfr_set_zero(md, 1);
    size_t q = 0;
    for (size_t e = 0; e < n; e++) {
        mpfr_ptr X = getv(0, e), R = getv(1, e);
        if (!mpfr_equal_p(X, R)) q++;
        mpfr_sub(d, X, R, MPFR_RNDN); mpfr_abs(d, d, MPFR_RNDN);
        if (mpfr_cmp(d, md) > 0) mpfr_set(md, d, MPFR_RNDU);
        if (mpfr_cmpabs(R, mx) > 0) mpfr_abs(mx, R, MPFR_RNDU);
    }
    double b = mpfr_zero_p(md) ? (double)p : (double)(mpfr_get_exp(mx) - mpfr_get_exp(md));
    mpfr_clear(d); mpfr_clear(mx); mpfr_clear(md);
    if (neq) *neq = q;
    return b;
}

int main(int argc, char **argv)
{
    size_t M = argc > 1 ? atol(argv[1]) : 512, N = argc > 2 ? atol(argv[2]) : 512, K = argc > 3 ? atol(argv[3]) : 128;
    unsigned p = argc > 4 ? atoi(argv[4]) : 212;
    int cplx = argc > 5 ? atoi(argv[5]) : 0;
    const char *modes = argc > 6 ? argv[6] : "01234";
    int reps = argc > 7 ? atoi(argv[7]) : 3;
    unsigned t = p + 16 + (unsigned)ceil(log2((double)K));
    gmp_randstate_t rs; gmp_randinit_default(rs); gmp_randseed_ui(rs, 12345);
    const size_t nA = M * K, nB = K * N, nC = M * N, nv = (cplx ? 2 : 1) * nC;

    mpfr_t *A = NULL, *B = NULL, *C = NULL, *R = NULL; mpc_t *zA = NULL, *zB = NULL, *zC = NULL, *zR = NULL;
    if (!cplx) {
        A = malloc(nA * sizeof(mpfr_t)); B = malloc(nB * sizeof(mpfr_t)); C = malloc(nC * sizeof(mpfr_t)); R = malloc(nC * sizeof(mpfr_t));
        for (size_t e = 0; e < nA; e++) { mpfr_init2(A[e], p); mpfr_urandomb(A[e], rs); mpfr_mul_2si(A[e], A[e], 1, MPFR_RNDN); mpfr_sub_ui(A[e], A[e], 1, MPFR_RNDN); }
        for (size_t e = 0; e < nB; e++) { mpfr_init2(B[e], p); mpfr_urandomb(B[e], rs); mpfr_mul_2si(B[e], B[e], 1, MPFR_RNDN); mpfr_sub_ui(B[e], B[e], 1, MPFR_RNDN); }
        for (size_t e = 0; e < nC; e++) { mpfr_init2(C[e], p); mpfr_init2(R[e], p); }
        gX = C; gR = R;
    } else {
        zA = malloc(nA * sizeof(mpc_t)); zB = malloc(nB * sizeof(mpc_t)); zC = malloc(nC * sizeof(mpc_t)); zR = malloc(nC * sizeof(mpc_t));
        for (size_t e = 0; e < nA; e++) { mpc_init2(zA[e], p); mpc_urandom(zA[e], rs); mpc_mul_2si(zA[e], zA[e], 1, MPC_RNDNN); mpc_sub_ui(zA[e], zA[e], 1, MPC_RNDNN); mpfr_sub_ui(mpc_imagref(zA[e]), mpc_imagref(zA[e]), 1, MPFR_RNDN); }
        for (size_t e = 0; e < nB; e++) { mpc_init2(zB[e], p); mpc_urandom(zB[e], rs); mpc_mul_2si(zB[e], zB[e], 1, MPC_RNDNN); mpc_sub_ui(zB[e], zB[e], 1, MPC_RNDNN); mpfr_sub_ui(mpc_imagref(zB[e]), mpc_imagref(zB[e]), 1, MPFR_RNDN); }
        for (size_t e = 0; e < nC; e++) {
            mpc_init2(zC[e], p); mpc_init2(zR[e], p);
        }
        gzX = zC; gzR = zR;
    }
#define RUN(exact, pf) (cplx ? oz1_zgemm(M, N, K, zA, K, zB, N, zC, N, t, exact, pf) \
                             : oz1_gemm(M, N, K, A, K, B, N, C, N, t, exact, pf))
#define RUNREF() (cplx ? oz1_zgemm(M, N, K, zA, K, zB, N, zR, N, t, 1, NULL) \
                       : oz1_gemm(M, N, K, A, K, B, N, R, N, t, 1, NULL))
    setmode(0);
    RUNREF(); RUNREF();      /* warm-up + reference: exact product on binary64 */
    double tref = 0;
    printf("%s M=%zu N=%zu K=%zu p=%u t=%u\n", cplx ? "cplx" : "real", M, N, K, p, t);
    for (const char *mc = modes; *mc; mc++) {
        int m = *mc - '0';
        setmode(m);
        oz1_prof px; memset(&px, 0, sizeof px);
        int rc = RUN(1, NULL);                      /* warm-up (buffers) */
        double t0 = now_s(); rc |= RUN(1, &px); double tx = now_s() - t0;
        size_t neq = 0; double bx = bits_cmp(nv, p, &neq);
        double tb = 1e30; oz1_prof pb; memset(&pb, 0, sizeof pb);
        for (int r = 0; r < reps; r++) {
            oz1_prof pf; memset(&pf, 0, sizeof pf);
            t0 = now_s(); rc |= RUN(0, &pf); double tt = now_s() - t0;
            if (tt < tb) { tb = tt; pb = pf; }
        }
        double bt = bits_cmp(nv, p, NULL);
        if (m == 0) tref = tb;
        printf("  mode %d %-5s rc=%d | exact %.3f s same=%s (neq %zu, bits %.1f) | trunc %.3f s s=%d w=%d Kc/g=%d D=%d gemm=%ld"
               " split %.3f gpu %.3f out %.3f  %.1f GF/s bits %.1f | x%.2f vs fp64\n",
               m, m == 0 ? "FP64" : m == 1 ? "FP32" : m == 2 ? "TF32" : m == 3 ? "FP16" : "BF16", rc,
               tx, neq ? "NO" : "yes", neq, bx, tb, pb.s, pb.w, pb.g, pb.D, pb.ngemm,
               pb.t_split, pb.t_gemm, pb.t_out, pb.flops / pb.t_gemm * 1e-9, bt, tref > 0 ? tref / tb : 0.0);
        fflush(stdout);
    }
    return 0;
}
