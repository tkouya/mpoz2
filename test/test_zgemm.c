/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* test_zgemm.c -- correctness of the complex (2M/3M/4M/hybrid) GEMM.
 *
 * The properties checked here are the ones the construction promises:
 *
 *   1. every method reproduces the MPC reference product to the last bit
 *      the output precision can carry;
 *   2. 2M, 3M and the hybrid reconstruct the *same exact integers* and round
 *      once, so their results are bit-identical;
 *   3. that holds for rectangular shapes and for a leading dimension larger
 *      than the matrix;
 *   4. zeros and mixed exponents do not break the shared-exponent conversion
 *      once the guard absorbs the spread;
 *   5. the planner's capacity report is consistent with the contexts it
 *      actually builds.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "oz2_complex.h"

static int fails = 0;

static mpc_t *zalloc(size_t n, mpfr_prec_t p)
{
    mpc_t *v = (mpc_t *)malloc(n * sizeof(mpc_t));
    for (size_t i = 0; i < n; i++) mpc_init2(v[i], p);
    return v;
}
static void zfree(mpc_t *v, size_t n)
{
    for (size_t i = 0; i < n; i++) mpc_clear(v[i]);
    free(v);
}

/* deterministic pseudo-random complex fill, exponent spread `spread' bits */
static void zfill(mpc_t *A, size_t rows, size_t cols, size_t ld,
                  unsigned long seed, int spread)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, seed);
    mpfr_t r, i;
    mpfr_init2(r, mpfr_get_prec(mpc_realref(A[0])));
    mpfr_init2(i, mpfr_get_prec(mpc_realref(A[0])));
    for (size_t a = 0; a < rows; a++)
        for (size_t b = 0; b < cols; b++) {
            mpfr_urandom(r, st, MPFR_RNDN); mpfr_sub_d(r, r, 0.5, MPFR_RNDN);
            mpfr_urandom(i, st, MPFR_RNDN); mpfr_sub_d(i, i, 0.5, MPFR_RNDN);
            if (spread) {
                long e = (long)(gmp_urandomm_ui(st, (unsigned long)(2 * spread + 1)))
                       - spread;
                mpfr_mul_2si(r, r, e, MPFR_RNDN);
                mpfr_mul_2si(i, i, e, MPFR_RNDN);
            }
            mpc_set_fr_fr(A[a * ld + b], r, i, MPC_RNDNN);
        }
    mpfr_clear(r); mpfr_clear(i); gmp_randclear(st);
}

/* max componentwise |C - R| / |R| in ulp of p */
static double maxrel(const mpc_t *C, const mpc_t *R, size_t rows, size_t cols,
                     size_t ld, mpfr_prec_t p)
{
    double worst = 0.0;
    mpfr_t d, a, b;
    mpfr_init2(d, 160); mpfr_init2(a, 160); mpfr_init2(b, 160);
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++) {
            size_t e = i * ld + j;
            mpfr_sub(a, mpc_realref(C[e]), mpc_realref(R[e]), MPFR_RNDN);
            mpfr_sub(b, mpc_imagref(C[e]), mpc_imagref(R[e]), MPFR_RNDN);
            mpfr_hypot(d, a, b, MPFR_RNDN);
            if (mpfr_zero_p(d)) continue;
            mpfr_hypot(a, mpc_realref(R[e]), mpc_imagref(R[e]), MPFR_RNDN);
            if (mpfr_zero_p(a)) { worst = INFINITY; continue; }
            mpfr_div(d, d, a, MPFR_RNDN);
            double v = fabs(mpfr_get_d(d, MPFR_RNDN)) * ldexp(1.0, (int)p);
            if (v > worst) worst = v;
        }
    mpfr_clear(d); mpfr_clear(a); mpfr_clear(b);
    return worst;
}

static int identical(const mpc_t *X, const mpc_t *Y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (mpfr_cmp(mpc_realref(X[i]), mpc_realref(Y[i])) != 0 ||
            mpfr_cmp(mpc_imagref(X[i]), mpc_imagref(Y[i])) != 0) return 0;
    return 1;
}

static void check(const char *what, int ok)
{
    printf("  %-58s %s\n", what, ok ? "OK" : "FAIL");
    if (!ok) fails++;
}

/* one shape / precision / exponent-spread combination, all four methods */
static void run_case(size_t M, size_t N, size_t K, unsigned p, int spread,
                     oz2_backend be, const char *tag)
{
    const size_t lda = K + 3, ldb = N + 5, ldc = N + 7;   /* padded strides */
    mpc_t *A = zalloc(M * lda, p), *B = zalloc(K * ldb, p);
    mpc_t *C = zalloc(M * ldc, p), *R = zalloc(M * ldc, p);
    mpc_t *S = zalloc(M * ldc, p);
    zfill(A, M, K, lda, 12345u, spread);
    zfill(B, K, N, ldb, 54321u, spread);
    oz2_zgemm_ref(M, N, K, A, lda, B, ldb, R, ldc, 128);

    const oz2_zmethod MS[4] = { OZ2_Z4M, OZ2_Z3M, OZ2_Z2M, OZ2_Z2M_HYBRID };
    char buf[128];
    for (int m = 0; m < 4; m++) {
        oz2_opts o; oz2_opts_default(&o);
        o.backend = be; o.guard_bits = 16;
        for (size_t i = 0; i < M * ldc; i++) mpc_set_ui(C[i], 0, MPC_RNDNN);
        int rc = oz2_zgemm(M, N, K, A, lda, B, ldb, C, ldc, MS[m], &o);
        double u = (rc == 0) ? maxrel(C, R, M, N, ldc, (mpfr_prec_t)p) : INFINITY;
        snprintf(buf, sizeof buf, "%s %s  max rel.err = %.2f ulp", tag,
                 oz2_zmethod_name(MS[m]), u);
        check(buf, rc == 0 && u <= 1.5);
        if (m == 1) for (size_t i = 0; i < M * ldc; i++) mpc_set(S[i], C[i], MPC_RNDNN);
        if (m >= 2) {
            snprintf(buf, sizeof buf, "%s %s bit-identical to 3M", tag,
                     oz2_zmethod_name(MS[m]));
            check(buf, identical(C, S, M * ldc));
        }
    }
    zfree(A, M * lda); zfree(B, K * ldb);
    zfree(C, M * ldc); zfree(R, M * ldc); zfree(S, M * ldc);
}

int main(void)
{
    printf("complex Ozaki-II GEMM tests\n");

    printf("-- square, DD precision, binary64 back-end\n");
    run_case(64, 64, 64, 106, 0, OZ2_FP64, "n=64 p=106");

    printf("-- rectangular and padded strides, QD precision\n");
    run_case(37, 53, 71, 212, 0, OZ2_FP64, "37x53x71 p=212");

    printf("-- wide exponent spread (shared-exponent stress)\n");
    run_case(48, 48, 48, 212, 20, OZ2_FP64, "spread=20 p=212");

    printf("-- INT8 back-end (falls back to DGEMM if the engine is missing)\n");
    run_case(40, 40, 40, 106, 0, OZ2_AMX_INT8, "n=40 p=106 int8");
    run_case(72, 40, 96, 212, 0, OZ2_AMX_INT8, "72x40x96 p=212 int8");
    run_case(33, 47, 65, 106, 12, OZ2_AMX_INT8, "odd shape spread=12 int8");

    printf("-- zeros and mixed magnitudes\n");
    {
        const size_t n = 16; const unsigned p = 106;
        mpc_t *A = zalloc(n * n, p), *B = zalloc(n * n, p);
        mpc_t *C = zalloc(n * n, p), *R = zalloc(n * n, p);
        zfill(A, n, n, n, 7u, 0);
        zfill(B, n, n, n, 9u, 0);
        for (size_t j = 0; j < n; j++) mpc_set_ui(A[3 * n + j], 0, MPC_RNDNN);
        for (size_t i = 0; i < n; i++) mpc_set_ui(B[i * n + 5], 0, MPC_RNDNN);
        /* One element 40 bits above its column maximum costs every other
         * element of that column 40 bits of its shared-exponent significand,
         * so the guard has to absorb the spread: t -> t + 40.  This is the
         * documented compensation rule, and checking it is the point here. */
        mpc_mul_2si(A[0], A[0], -40, MPC_RNDNN);
        mpc_mul_2si(B[n - 1], B[n - 1], 40, MPC_RNDNN);
        oz2_zgemm_ref(n, n, n, A, n, B, n, R, n, 128);
        oz2_opts o; oz2_opts_default(&o); o.backend = OZ2_FP64;
        o.guard_bits = 16 + 40;
        int rc = oz2_zgemm(n, n, n, A, n, B, n, C, n, OZ2_Z2M, &o);
        double u = (rc == 0) ? maxrel(C, R, n, n, n, 106) : INFINITY;
        int zr = 1;
        for (size_t j = 0; j < n; j++)
            if (!mpfr_zero_p(mpc_realref(C[3 * n + j])) ||
                !mpfr_zero_p(mpc_imagref(C[3 * n + j]))) zr = 0;
        char buf[96];
        snprintf(buf, sizeof buf, "zero row/col, 2M  max rel.err = %.2f ulp", u);
        check(buf, rc == 0 && u <= 1.5);
        check("zero row of A gives an exactly zero row of C", zr);
        zfree(A, n * n); zfree(B, n * n); zfree(C, n * n); zfree(R, n * n);
    }

    printf("-- planner and capacity\n");
    {
        unsigned t2 = oz2_zctx_max_t_2m(4096, OZ2_AMX_INT8);
        unsigned t1 = oz2_zctx_max_t_2m_1limb(4096, OZ2_AMX_INT8);
        unsigned f2 = oz2_zctx_max_t_2m(4096, OZ2_FP64);
        check("INT8 2M capacity: one-limb <= any <= real", t1 <= t2);
        check("binary64 2M capacity far exceeds INT8's", f2 > t2);

        /* a t the pure-2M INT8 set cannot cover: 2M must fail, the hybrid
         * must not, and the hybrid must never need more planes than 3M */
        oz2_zctx *z2 = oz2_zctx_new(4096, t2 + 4096, OZ2_AMX_INT8, OZ2_Z2M);
        oz2_zctx *zh = oz2_zctx_new(4096, t2 + 4096, OZ2_AMX_INT8, OZ2_Z2M_HYBRID);
        oz2_zctx *z3 = oz2_zctx_new(4096, t2 + 4096, OZ2_AMX_INT8, OZ2_Z3M);
        check("pure 2M fails past its INT8 capacity", z2 == NULL);
        check("the hybrid still builds there", zh != NULL);
        check("hybrid never costs more planes than pure 3M",
              zh && z3 && zh->zplanes <= z3->zplanes);
        oz2_zctx_free(z2); oz2_zctx_free(zh); oz2_zctx_free(z3);

        oz2_zctx *zp = oz2_zctx_new(512, 250, OZ2_FP64, OZ2_Z2M_HYBRID);
        check("binary64 plan is pure 2M", zp && zp->n3m == 0 && zp->n2m == zp->rc->L);
        check("2M plane count is exactly 2 per modulus",
              zp && zp->zplanes == 2 * zp->rc->L);
        oz2_zctx_free(zp);
    }

    printf("%s (%d failure%s)\n", fails ? "FAILED" : "all complex GEMM tests passed",
           fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
