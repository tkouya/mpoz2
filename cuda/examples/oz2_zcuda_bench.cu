/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_zcuda_bench.cu -- correctness and performance of the complex 2M/3M/4M
// Ozaki-II GEMM and HERK on the GPU (cuda/include/oz2_zcuda.cuh).
//
//   ./oz2_zcuda_bench check [n] [PB]              vs the CPU library (mpoz2)
//   ./oz2_zcuda_bench gemm  [sizes] [PBs]         timing table
//   ./oz2_zcuda_bench herk  [sizes] [PBs] [kfrac] timing table
//   ./oz2_zcuda_bench plan  [K]                   the modulus/chunk plans
//
// The check compares against oz2_zgemm()/oz2_zherk() run on the CPU at the
// same precision: both reconstruct the same exact integer product, so the
// only difference is that the GPU sums its chunk groups with one rounding per
// group, which is worth a few ulp and no more.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <mpfr.h>
#include <mpc.h>

#include "oz2_zcuda.cuh"
#include "oz2_cuda_mp_io.cuh"
extern "C" {
#include "oz2_complex.h"
}

// ------------------------------------------------------------------ helpers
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
static int parse_list(const char *s, long *out, int maxn)
{
    int n = 0;
    while (*s && n < maxn) {
        char *e; long v = strtol(s, &e, 10);
        if (e == s) break;
        out[n++] = v;
        s = (*e == ',') ? e + 1 : e;
    }
    return n;
}
// deterministic complex fill, exponent spread like the CPU ozrand generator
static void zfill(mpc_t *A, size_t rows, size_t cols, size_t ld,
                  unsigned long seed, double phi)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, seed);
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(A[0]));
    mpfr_t r, i; mpfr_init2(r, p); mpfr_init2(i, p);
    for (size_t a = 0; a < rows; a++)
        for (size_t b = 0; b < cols; b++) {
            mpfr_urandom(r, st, MPFR_RNDN); mpfr_sub_d(r, r, 0.5, MPFR_RNDN);
            mpfr_urandom(i, st, MPFR_RNDN); mpfr_sub_d(i, i, 0.5, MPFR_RNDN);
            if (phi > 0) {
                double u1 = (double)(gmp_urandomm_ui(st, 1000000) + 1) / 1000001.0;
                double u2 = (double)gmp_urandomm_ui(st, 1000000) / 1000000.0;
                double g = sqrt(-2.0 * log(u1)) * cos(2 * M_PI * u2);
                mpfr_mul_d(r, r, exp(phi * g), MPFR_RNDN);
                mpfr_mul_d(i, i, exp(phi * g), MPFR_RNDN);
            }
            mpc_set_fr_fr(A[a * ld + b], r, i, MPC_RNDNN);
        }
    mpfr_clear(r); mpfr_clear(i); gmp_randclear(st);
}

template<int PB>
static void upload(const mpc_t *H, size_t rows, size_t cols, size_t ld,
                   cu_fcomplex<PB> *dev)
{
    std::vector<cu_fcomplex<PB> > h(rows * cols);
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++) {
            mpfr_to_cu_freal<PB>(h[i * cols + j].re, mpc_realref(H[i * ld + j]));
            mpfr_to_cu_freal<PB>(h[i * cols + j].im, mpc_imagref(H[i * ld + j]));
        }
    CK(cudaMemcpy(dev, h.data(), h.size() * sizeof(cu_fcomplex<PB>),
                  cudaMemcpyHostToDevice));
}
template<int PB>
static void download(mpc_t *H, size_t rows, size_t cols, size_t ld,
                     const cu_fcomplex<PB> *dev)
{
    std::vector<cu_fcomplex<PB> > h(rows * cols);
    CK(cudaMemcpy(h.data(), dev, h.size() * sizeof(cu_fcomplex<PB>),
                  cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++) {
            cu_freal_to_mpfr<PB>(mpc_realref(H[i * ld + j]), h[i * cols + j].re);
            cu_freal_to_mpfr<PB>(mpc_imagref(H[i * ld + j]), h[i * cols + j].im);
        }
}

// max componentwise |C - R| / |R|, in ulp of PB
static double maxrel(const mpc_t *C, const mpc_t *R, size_t n, int PB)
{
    double worst = 0.0;
    mpfr_t d, a, b;
    mpfr_init2(d, 160); mpfr_init2(a, 160); mpfr_init2(b, 160);
    for (size_t e = 0; e < n; e++) {
        mpfr_sub(a, mpc_realref(C[e]), mpc_realref(R[e]), MPFR_RNDN);
        mpfr_sub(b, mpc_imagref(C[e]), mpc_imagref(R[e]), MPFR_RNDN);
        mpfr_hypot(d, a, b, MPFR_RNDN);
        if (mpfr_zero_p(d)) continue;
        mpfr_hypot(a, mpc_realref(R[e]), mpc_imagref(R[e]), MPFR_RNDN);
        if (mpfr_zero_p(a)) { worst = INFINITY; continue; }
        mpfr_div(d, d, a, MPFR_RNDN);
        double v = fabs(mpfr_get_d(d, MPFR_RNDN)) * ldexp(1.0, PB);
        if (v > worst) worst = v;
    }
    mpfr_clear(d); mpfr_clear(a); mpfr_clear(b);
    return worst;
}
/* ||C - R||_max / ||R||_max, in ulp of PB */
static double normrel(const mpc_t *C, const mpc_t *R, size_t n, int PB)
{
    mpfr_t d, a; mpfr_init2(d, 160); mpfr_init2(a, 160);
    mpc_t t; mpc_init2(t, 160);
    double num = 0.0, den = 0.0;
    for (size_t e = 0; e < n; e++) {
        mpc_sub(t, C[e], R[e], MPC_RNDNN);
        mpc_abs(d, t, MPFR_RNDN);
        double v = mpfr_get_d(d, MPFR_RNDN);
        if (v > num) num = v;
        mpc_abs(a, R[e], MPFR_RNDN);
        v = mpfr_get_d(a, MPFR_RNDN);
        if (v > den) den = v;
    }
    mpc_clear(t); mpfr_clear(d); mpfr_clear(a);
    return den > 0 ? num / den * ldexp(1.0, PB) : num;
}

static int identical(const mpc_t *X, const mpc_t *Y, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (mpfr_cmp(mpc_realref(X[i]), mpc_realref(Y[i])) != 0 ||
            mpfr_cmp(mpc_imagref(X[i]), mpc_imagref(Y[i])) != 0) return 0;
    return 1;
}

// ------------------------------------------------------------------- check
template<int PB>
static int check_mode(int n, int nfail_in)
{
    int nfail = nfail_in;
    const int k = n;
    mpc_t *A = zalloc((size_t)n * k, PB), *B = zalloc((size_t)k * n, PB);
    mpc_t *R = zalloc((size_t)n * n, PB), *G = zalloc((size_t)n * n, PB);
    mpc_t *S = zalloc((size_t)n * n, PB);
    zfill(A, n, k, k, 11u, 0.5);
    zfill(B, k, n, n, 22u, 0.5);

    cu_fcomplex<PB> *dA, *dB, *dC;
    CK(cudaMalloc(&dA, (size_t)n * k * sizeof(cu_fcomplex<PB>)));
    CK(cudaMalloc(&dB, (size_t)k * n * sizeof(cu_fcomplex<PB>)));
    CK(cudaMalloc(&dC, (size_t)n * n * sizeof(cu_fcomplex<PB>)));
    upload<PB>(A, n, k, k, dA);
    upload<PB>(B, k, n, n, dB);

    // CPU reference (exact product, one rounding) at the same precision
    oz2_opts o; oz2_opts_default(&o); o.backend = OZ2_FP64; o.guard_bits = 16;
    oz2_zgemm(n, n, k, A, k, B, n, R, n, OZ2_Z2M, &o);

    const int MS[4] = { OZ2Z_4M, OZ2Z_3M, OZ2Z_2M, OZ2Z_HYB };
    for (int i = 0; i < 4; i++) {
        oz2_zcuda_ctx<PB> cx;
        if (!cx.setup(MS[i], PB, n, n, k)) {
            printf("  %-4s GEMM: no plan\n", oz2_zcuda_method_name(MS[i]));
            nfail++; continue;
        }
        oz2_zcuda_gemm<PB>(cx, dA, k, dB, n, dC, n, n, n, k);
        CK(cudaDeviceSynchronize());
        download<PB>(G, n, n, n, dC);
        double u = maxrel(G, R, (size_t)n * n, PB);
        double un = normrel(G, R, (size_t)n * n, PB);
        /* 2M/3M/hybrid reconstruct Cr and Ci as exact integers and round once
         * per chunk group, so they are accurate componentwise.  The 4M
         * baseline adds its four real products *after* rounding each of them,
         * so Cr = ArBr - AiBi can cancel and only the normwise error is
         * bounded -- the same distinction the CPU driver avoids by combining
         * the four exact integers in MPFR. */
        int ok = (MS[i] == OZ2Z_4M) ? (un <= 8.0) : (u <= 8.0);
        printf("  %-4s GEMM  L=%-3d N=%-3d 2M=%-3d gemms=%-6ld  rel.err = %8.2f ulp"
               " (normwise %6.2f)  %s\n",
               oz2_zcuda_method_name(MS[i]), cx.chunks(), cx.moduli(), cx.n2m(),
               cx.gemm_calls(), u, un, ok ? "OK" : "FAIL");
        if (!ok) nfail++;
        if (MS[i] == OZ2Z_3M)
            for (size_t e = 0; e < (size_t)n * n; e++) mpc_set(S[e], G[e], MPC_RNDNN);
        if (MS[i] == OZ2Z_2M || MS[i] == OZ2Z_HYB) {
            /* 2M and 3M reconstruct the same exact integers, but the chunk
             * plans differ (the 2M modulus table is smaller), so they agree
             * to rounding rather than bit for bit unless L and N coincide. */
            int same = identical(G, S, (size_t)n * n);
            printf("        %s vs 3M: %s\n", oz2_zcuda_method_name(MS[i]),
                   same ? "bit-identical" : "differs (different chunk plan)");
        }
        cx.teardown();
    }

    // HERK
    oz2_zherk(n, k, A, k, R, n, OZ2_Z2M, &o);
    for (int i = 1; i < 4; i++) {
        oz2_zcuda_ctx<PB> cx;
        if (!cx.setup(MS[i], PB, n, n, k, /*herk=*/1)) {
            printf("  %-4s HERK: no plan\n", oz2_zcuda_method_name(MS[i]));
            nfail++; continue;
        }
        oz2_zcuda_herk<PB>(cx, dA, k, dC, n, n, k);
        CK(cudaDeviceSynchronize());
        download<PB>(G, n, n, n, dC);
        double u = maxrel(G, R, (size_t)n * n, PB);
        int herm = 1;
        for (int a = 0; a < n && herm; a++)
            for (int b = 0; b < n; b++) {
                if (mpfr_cmp(mpc_realref(G[a * n + b]), mpc_realref(G[b * n + a]))) { herm = 0; break; }
            }
        int ok = u <= 8.0 && herm;
        printf("  %-4s HERK  L=%-3d N=%-3d 2M=%-3d gemms=%-6ld  max rel.err = %8.2f ulp"
               "  Hermitian %s  %s\n",
               oz2_zcuda_method_name(MS[i]), cx.chunks(), cx.moduli(), cx.n2m(),
               cx.gemm_calls(), u, herm ? "yes" : "NO", ok ? "OK" : "FAIL");
        if (!ok) nfail++;
        cx.teardown();
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    zfree(A, (size_t)n * k); zfree(B, (size_t)k * n);
    zfree(R, (size_t)n * n); zfree(G, (size_t)n * n); zfree(S, (size_t)n * n);
    return nfail;
}

// ------------------------------------------------------------------- timing
template<int PB>
static void time_mode(int herk, int ns, const long *sizes, double kfrac)
{
    const int MS[4] = { OZ2Z_4M, OZ2Z_3M, OZ2Z_2M, OZ2Z_HYB };
    for (int is = 0; is < ns; is++) {
        int n = (int)sizes[is];
        int k = herk ? (int)(kfrac * n + 0.5) : n;
        if (k < 1) k = 1;
        mpc_t *A = zalloc((size_t)n * k, PB), *B = zalloc((size_t)k * n, PB);
        zfill(A, n, k, k, 11u, 0.5);
        if (!herk) zfill(B, k, n, n, 22u, 0.5);
        cu_fcomplex<PB> *dA, *dB = nullptr, *dC;
        CK(cudaMalloc(&dA, (size_t)n * k * sizeof(cu_fcomplex<PB>)));
        CK(cudaMalloc(&dC, (size_t)n * n * sizeof(cu_fcomplex<PB>)));
        upload<PB>(A, n, k, k, dA);
        if (!herk) {
            CK(cudaMalloc(&dB, (size_t)k * n * sizeof(cu_fcomplex<PB>)));
            upload<PB>(B, k, n, n, dB);
        }
        /* 3M runs first so every row can carry its ratio against it; the
         * rows are still printed in the 4M/3M/2M/hyb order. */
        double t3 = 0.0;
        const int ORD[4] = { 1, 0, 2, 3 };
        double rc_[4], rg_[4], rt_[4], rb_[4];
        int rl_[4], rn_[4], r2_[4], have_[4] = {0,0,0,0};
        long rgc_[4];
        for (int io = 0; io < 4; io++) {
            int i = ORD[io];
            if (herk && i == 0) continue;
            oz2_zcuda_ctx<PB> cx;
            if (!cx.setup(MS[i], PB, n, n, k, herk)) {
                printf("#  (no %s plan at n=%d)\n", oz2_zcuda_method_name(MS[i]), n);
                continue;
            }
            double best = 1e300, bg = 0, bc = 0, bt = 0;
            int reps = (n <= 1024) ? 3 : 2;
            for (int r = 0; r < reps; r++) {
                cx.t_conv = cx.t_gemm = cx.t_crt = 0;
                if (herk) oz2_zcuda_herk<PB>(cx, dA, k, dC, n, n, k);
                else      oz2_zcuda_gemm<PB>(cx, dA, k, dB, n, dC, n, n, n, k);
                CK(cudaDeviceSynchronize());
                double tot = cx.t_conv + cx.t_gemm + cx.t_crt;
                if (tot < best) { best = tot; bc = cx.t_conv; bg = cx.t_gemm; bt = cx.t_crt; }
            }
            if (i == 1) t3 = best;
            rc_[i] = bc; rg_[i] = bg; rt_[i] = bt; rb_[i] = best;
            rl_[i] = cx.chunks(); rn_[i] = cx.moduli(); r2_[i] = cx.n2m();
            rgc_[i] = cx.gemm_calls(); have_[i] = 1;
            cx.teardown();
        }
        for (int i = 0; i < 4; i++) {
            if (!have_[i]) continue;
            /* INT8 ops actually issued: 2*M*N*kpad per matmul */
            double kpad = (double)((k + 31) & ~31);
            double ops = 2.0 * n * n * kpad * (double)rgc_[i];
            printf("%6d%7d  %-6s%5d%5d%6d%9ld%10.2f%9.2f%9.2f%10.2f%8.3fx%9.1f\n",
                   n, PB, oz2_zcuda_method_name(MS[i]), rl_[i], rn_[i],
                   r2_[i], rgc_[i], rc_[i], rg_[i], rt_[i], rb_[i],
                   t3 > 0 ? t3 / rb_[i] : 0.0,
                   rg_[i] > 0 ? ops / (rg_[i] * 1e-3) * 1e-12 : 0.0);
            fflush(stdout);
        }
        printf("\n");
        cudaFree(dA); if (dB) cudaFree(dB); cudaFree(dC);
        zfree(A, (size_t)n * k); zfree(B, (size_t)k * n);
    }
}

static void plan_mode(int K)
{
    printf("# complex Ozaki-II plans on the GPU modulus table (prime powers <= 256)\n");
    printf("# 'gemms' is INT8 matmuls per product: terms * planes,"
           " terms = L(L+1)/2\n\n");
    printf("   PB  mode   method    L    N   2M   3M   planes     terms"
           "     gemms   vs 3M\n");
    const int PBS[3] = { 128, 192, 256 };
    for (int ip = 0; ip < 3; ip++) {
        for (int h = 0; h < 2; h++) {
            long g3 = 0;
            for (int i = 1; i < 4; i++) {
                const int MS[4] = { OZ2Z_4M, OZ2Z_3M, OZ2Z_2M, OZ2Z_HYB };
                ZPlan z = oz2z_make_plan(PBS[ip], K, MS[i], h);
                if (z.pl.L == 0) { printf("  %3d  %-5s  %-6s  (no plan)\n",
                                          PBS[ip], h ? "herk" : "gemm",
                                          oz2_zcuda_method_name(MS[i])); continue; }
                long gem = (long)z.pl.terms * z.NOPC;
                if (i == 1) g3 = gem;
                printf("  %3d  %-5s  %-6s %4d %4d %4d %4d %8d %9d %9ld %7.3fx\n",
                       PBS[ip], h ? "herk" : "gemm", oz2_zcuda_method_name(MS[i]),
                       z.pl.L, z.pl.N, z.n2m, z.n3m, z.NOPC, z.pl.terms, gem,
                       g3 > 0 ? (double)g3 / (double)gem : 0.0);
            }
            printf("\n");
        }
    }
}

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "check";
    long sizes[16], pbs[8];

    if (strcmp(mode, "plan") == 0) {
        plan_mode(argc > 2 ? atoi(argv[2]) : 1024);
        return 0;
    }

    if (strcmp(mode, "check") == 0) {
        int n = (argc > 2) ? atoi(argv[2]) : 128;
        int pb = (argc > 3) ? atoi(argv[3]) : 256;
        printf("complex Ozaki-II GPU checks (n = %d, PB = %d), against the CPU library\n",
               n, pb);
        int nf = 0;
        if (pb == 64)       nf = check_mode<64>(n, 0);
        else if (pb == 128) nf = check_mode<128>(n, 0);
        else if (pb == 192) nf = check_mode<192>(n, 0);
        else                nf = check_mode<256>(n, 0);
        printf("%s (%d failure%s)\n", nf ? "FAILED" : "all GPU complex checks passed",
               nf, nf == 1 ? "" : "s");
        return nf ? 1 : 0;
    }

    int herk = (strcmp(mode, "herk") == 0);
    int ns = parse_list(argc > 2 ? argv[2] : "1024,2048", sizes, 16);
    int np = parse_list(argc > 3 ? argv[3] : "128,256", pbs, 8);
    double kf = (argc > 4) ? atof(argv[4]) : 1.0;

    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    if (herk) {
        printf("# complex Ozaki-II HERK on the GPU: C = A A^H, A is n x k, k = %g n\n", kf);
        printf("# 2M needs ONE INT8 matmul per (modulus, chunk pair); the\n");
        printf("# symmetry-aware 3M/4M formulation needs three (there is no\n");
        printf("# INT8 SYRK, so its two rank-k terms cost a full matmul each)\n");
    } else {
        printf("# complex Ozaki-II GEMM on the GPU: C = A B, square n\n");
        printf("# 2M needs two INT8 matmuls per (modulus, chunk pair), 3M three,\n");
        printf("# 4M four real Ozaki-II GEMMs with independent exponents\n");
    }
    printf("# %s, cu_freal<PB> operands, INT8 tensor cores, times in ms\n", prop.name);
    printf("# 'gemms' is the number of INT8 matmuls actually issued\n\n");
    printf("     n     PB  method    L    N   2M     gemms      conv     gemm"
           "      crt     total    vs 3M    TOP/s\n");
    for (int i = 0; i < np; i++) {
        if (pbs[i] == 64)       time_mode<64>(herk, ns, sizes, kf);
        else if (pbs[i] == 128) time_mode<128>(herk, ns, sizes, kf);
        else if (pbs[i] == 192) time_mode<192>(herk, ns, sizes, kf);
        else                    time_mode<256>(herk, ns, sizes, kf);
    }
    return 0;
}
