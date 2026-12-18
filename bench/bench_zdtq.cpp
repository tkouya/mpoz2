/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* bench_zdtq.cpp -- complex GEMM and complex LU in dtq arithmetic over the
 * precision ladder (float, ds, ts, qs, double, dd, td, qd), on the CPU.
 *
 *   ./bench/bench_zdtq check [n]                correctness against MPC
 *   ./bench/bench_zdtq gemm  [sizes] [3m]       ZGEMM timing (3m=1: Karatsuba)
 *   ./bench/bench_zdtq lu    [sizes] [panel]    LU timing
 *
 * The column layouts match cuda/examples/gdtq_zbench.cu so the CPU and GPU
 * tables are parsed by the same code and can be read side by side.
 * The reference for `check' is computed in MPC from the inputs *as the dtq
 * type actually holds them*, so what is reported is the error of the dtq
 * arithmetic alone.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <mpfr.h>
#include <mpc.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cblas.h>
#include "zlinalg_dtq.h"
extern "C" {
#include "oz2_complex.h"
}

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
static void zfill(mpc_t *A, size_t rows, size_t cols, size_t ld, unsigned long seed)
{
    gmp_randstate_t st; gmp_randinit_default(st); gmp_randseed_ui(st, seed);
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(A[0]));
    mpfr_t r, i; mpfr_init2(r, p); mpfr_init2(i, p);
    for (size_t a = 0; a < rows; a++)
        for (size_t b = 0; b < cols; b++) {
            mpfr_urandom(r, st, MPFR_RNDN); mpfr_sub_d(r, r, 0.5, MPFR_RNDN);
            mpfr_urandom(i, st, MPFR_RNDN); mpfr_sub_d(i, i, 0.5, MPFR_RNDN);
            mpc_set_fr_fr(A[a * ld + b], r, i, MPC_RNDNN);
        }
    mpfr_clear(r); mpfr_clear(i); gmp_randclear(st);
}

/* mpfr <-> one dtq scalar */
template <class T> static void dz_from_mpfr(T &x, mpfr_srcptr v)
{
    typedef typename dz<T>::base base;
    mpfr_t r; mpfr_init2(r, mpfr_get_prec(v) + 64);
    mpfr_set(r, v, MPFR_RNDN);
    for (int i = 0; i < dz<T>::nc; i++) {
        double d = mpfr_get_d(r, MPFR_RNDN);
        base t = (base)d;
        dz<T>::set_comp(x, i, t);
        mpfr_sub_d(r, r, (double)t, MPFR_RNDN);       /* exact */
    }
    mpfr_clear(r);
}
template <class T> static void dz_to_mpfr(mpfr_ptr v, const T &x)
{
    mpfr_t acc; mpfr_init2(acc, mpfr_get_prec(v) + 64);
    mpfr_set_zero(acc, 1);
    for (int i = dz<T>::nc - 1; i >= 0; i--)
        mpfr_add_d(acc, acc, (double)dz<T>::comp(x, i), MPFR_RNDN);
    mpfr_set(v, acc, MPFR_RNDN);
    mpfr_clear(acc);
}
template <class T> static void to_dtq(const mpc_t *H, size_t rows, size_t cols,
                                      size_t ld, zc<T> *out, mpc_t *back)
{
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++) {
            dz_from_mpfr<T>(out[i * cols + j].re, mpc_realref(H[i * ld + j]));
            dz_from_mpfr<T>(out[i * cols + j].im, mpc_imagref(H[i * ld + j]));
            if (back) {
                dz_to_mpfr<T>(mpc_realref(back[i * cols + j]), out[i * cols + j].re);
                dz_to_mpfr<T>(mpc_imagref(back[i * cols + j]), out[i * cols + j].im);
            }
        }
}
template <class T> static void from_dtq(mpc_t *H, size_t n, const zc<T> *in)
{
    for (size_t i = 0; i < n; i++) {
        dz_to_mpfr<T>(mpc_realref(H[i]), in[i].re);
        dz_to_mpfr<T>(mpc_imagref(H[i]), in[i].im);
    }
}
static double relerr_ulp(const mpc_t *C, const mpc_t *R, size_t n, int bits)
{
    mpfr_t d, a; mpfr_init2(d, 200); mpfr_init2(a, 200);
    mpc_t t; mpc_init2(t, 200);
    double num = 0, den = 0;
    for (size_t e = 0; e < n; e++) {
        mpc_sub(t, C[e], R[e], MPC_RNDNN);
        mpc_abs(d, t, MPFR_RNDN);
        double v = mpfr_get_d(d, MPFR_RNDN); if (v > num) num = v;
        mpc_abs(a, R[e], MPFR_RNDN);
        v = mpfr_get_d(a, MPFR_RNDN); if (v > den) den = v;
    }
    mpc_clear(t); mpfr_clear(d); mpfr_clear(a);
    return den > 0 ? num / den * ldexp(1.0, bits) : num;
}

/* ------------------------------------------------------------------ check */
template <class T> static void check_one(int n, int &nfail)
{
    const mpfr_prec_t wp = 400;
    const size_t N = (size_t)n * n;
    mpc_t *A = zalloc(N, wp), *B = zalloc(N, wp);
    mpc_t *Ar = zalloc(N, wp), *Br = zalloc(N, wp);
    mpc_t *R = zalloc(N, wp), *G = zalloc(N, wp);
    zfill(A, n, n, n, 11u);
    zfill(B, n, n, n, 22u);

    std::vector<zc<T> > dA(N), dB(N), dC(N);
    to_dtq<T>(A, n, n, n, &dA[0], Ar);
    to_dtq<T>(B, n, n, n, &dB[0], Br);
    oz2_zgemm_ref(n, n, n, Ar, n, Br, n, R, n, 64);

    zgemm_dtq<T>(&dA[0], n, &dB[0], n, &dC[0], n, n, n, n);
    from_dtq<T>(G, N, &dC[0]);
    double e4 = relerr_ulp(G, R, N, dz<T>::bits);

    zgemm_dtq<T>(&dA[0], n, &dB[0], n, &dC[0], n, n, n, n, 0, /*m3=*/1);
    from_dtq<T>(G, N, &dC[0]);
    double e3 = relerr_ulp(G, R, N, dz<T>::bits);

    /* LU: solve A x = b with x a fixed Gaussian-integer vector */
    mpc_t *x = zalloc(n, wp), *bv = zalloc(n, wp), *xc = zalloc(n, wp);
    for (int i = 0; i < n; i++)
        mpc_set_si_si(x[i], (long)(i % 7) - 3, (long)(i % 5) - 2, MPC_RNDNN);
    {
        mpc_t t; mpc_init2(t, wp);
        for (int i = 0; i < n; i++) {
            mpc_set_ui(bv[i], 0, MPC_RNDNN);
            for (int j = 0; j < n; j++) {
                mpc_mul(t, Ar[(size_t)i * n + j], x[j], MPC_RNDNN);
                mpc_add(bv[i], bv[i], t, MPC_RNDNN);
            }
        }
        mpc_clear(t);
    }
    std::vector<zc<T> > dx(n);
    std::vector<int> ipiv(n);
    to_dtq<T>(A, n, n, n, &dA[0], 0);
    to_dtq<T>(bv, n, 1, 1, &dx[0], 0);
    zlu_dtq<T>(&dA[0], n, 16, &ipiv[0]);
    zlu_solve_dtq<T>(&dA[0], &ipiv[0], &dx[0], n);
    from_dtq<T>(xc, n, &dx[0]);
    double ex = relerr_ulp(xc, x, n, dz<T>::bits);

    int ok = (e4 < 64.0 * n) && (ex < ldexp(1.0, 24));
    printf("  %-7s (%3d bits)  gemm 4M %9.2f ulp   gemm 3M %9.2f ulp   "
           "lu solve %9.2f ulp   %s\n",
           dz<T>::name(), (int)dz<T>::bits, e4, e3, ex, ok ? "OK" : "FAIL");
    if (!ok) nfail++;
    zfree(A, N); zfree(B, N); zfree(Ar, N); zfree(Br, N);
    zfree(R, N); zfree(G, N); zfree(x, n); zfree(bv, n); zfree(xc, n);
}

/* ----------------------------------------------------------------- timing */
template <class T> static void gemm_one(int n, int m3)
{
    const size_t N = (size_t)n * n;
    std::vector<zc<T> > A(N), B(N), C(N);
    for (size_t i = 0; i < N; i++) {
        A[i].re = dz<T>::from_d(0.5 - (double)((i * 1103515245u + 12345u) % 1000) / 1000.0);
        A[i].im = dz<T>::from_d(0.5 - (double)((i * 69069u + 1u) % 1000) / 1000.0);
        B[i] = A[i];
    }
    zgemm_dtq<T>(&A[0], n, &B[0], n, &C[0], n, n, n, n, 0, m3);   /* warm up */
    int reps = (n <= 512) ? 3 : 1;
    double t0 = dtq_wtime();
    for (int r = 0; r < reps; r++)
        zgemm_dtq<T>(&A[0], n, &B[0], n, &C[0], n, n, n, n, 0, m3);
    double ms = (dtq_wtime() - t0) / reps * 1e3;
    double cflops = 8.0 * n * n * n / (ms * 1e-3) * 1e-9;
    printf("%6d  %-7s %3d %9.2f %10.2f %12.3f\n",
           n, dz<T>::name(), (int)dz<T>::bits, ms, cflops,
           cflops / 8.0 * dz<T>::nc * dz<T>::nc);
    fflush(stdout);
}

template <class T> static void lu_one(int n, int b)
{
    const size_t N = (size_t)n * n;
    std::vector<zc<T> > A(N);
    std::vector<int> ipiv(n);
    for (size_t i = 0; i < N; i++) {
        double r = 0.5 - (double)((i * 1103515245u + 12345u) % 1000) / 1000.0;
        double m = 0.5 - (double)((i * 69069u + 1u) % 1000) / 1000.0;
        if (i / (size_t)n == i % (size_t)n) r += (double)n;
        A[i].re = dz<T>::from_d(r);
        A[i].im = dz<T>::from_d(m);
    }
    double tp = 0, ts = 0;
    double t = zlu_dtq<T>(&A[0], n, b, &ipiv[0], &tp, &ts);
    double cflops = (8.0 / 3.0) * n * n * n / t * 1e-9;
    printf("%6d %4d  %-7s %3d %9.3f %9.3f %9.3f %10.2f\n",
           n, b, dz<T>::name(), (int)dz<T>::bits, t, tp, ts, cflops);
    fflush(stdout);
}

/* Tuned-BLAS reference for the two hardware precisions.  The expansion types
 * have no vendor kernel -- the blocked loop above IS the implementation one
 * would write -- but float and double do, and comparing a hand-written loop
 * against OpenBLAS would say more about the loop than about the arithmetic.
 * zc<float> is two contiguous floats, i.e. exactly a C99 float complex, so
 * the same buffers are passed straight through.
 *
 * The call is row-blocked under our own OpenMP with a single-threaded BLAS,
 * which is the same discipline src/oz2_zgemm.c uses (a multi-threaded BLAS
 * called from inside an OpenMP program inherits the calling thread's affinity
 * and collapses onto one core).  Without it OpenBLAS's zgemm here runs at
 * 17 GFlop/s -- one core's worth -- and the comparison would be meaningless. */
extern "C" void openblas_set_num_threads(int);
static void gemm_blas(int n, int dbl)
{
    const size_t N = (size_t)n * n;
    if (dbl) {
        std::vector<zc<double> > A(N), B(N), C(N);
        for (size_t i = 0; i < N; i++) {
            A[i].re = 0.5 - (double)((i * 1103515245u + 12345u) % 1000) / 1000.0;
            A[i].im = 0.5 - (double)((i * 69069u + 1u) % 1000) / 1000.0;
            B[i] = A[i];
        }
        double alpha[2] = {1.0, 0.0}, beta[2] = {0.0, 0.0};
        openblas_set_num_threads(1);
        int reps = (n <= 512) ? 3 : 1;
        double t0 = 0;
        for (int r = -1; r < reps; r++) {
            if (r == 0) t0 = dtq_wtime();
#pragma omp parallel
            {
                int id = 0, nt = 1;
#ifdef _OPENMP
                id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
                int i0 = (int)((long)n * id / nt), i1 = (int)((long)n * (id + 1) / nt);
                if (i1 > i0)
                    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                i1 - i0, n, n, alpha, &A[(size_t)i0 * n], n,
                                &B[0], n, beta, &C[(size_t)i0 * n], n);
            }
        }
        double ms = (dtq_wtime() - t0) / reps * 1e3;
        double cf = 8.0 * n * n * n / (ms * 1e-3) * 1e-9;
        printf("%6d  %-7s %3d %9.2f %10.2f %12.3f\n", n, "zgemm", 53, ms, cf, cf / 8.0);
    } else {
        std::vector<zc<float> > A(N), B(N), C(N);
        for (size_t i = 0; i < N; i++) {
            A[i].re = (float)(0.5 - (double)((i * 1103515245u + 12345u) % 1000) / 1000.0);
            A[i].im = (float)(0.5 - (double)((i * 69069u + 1u) % 1000) / 1000.0);
            B[i] = A[i];
        }
        float alpha[2] = {1.0f, 0.0f}, beta[2] = {0.0f, 0.0f};
        openblas_set_num_threads(1);
        int reps = (n <= 512) ? 3 : 1;
        double t0 = 0;
        for (int r = -1; r < reps; r++) {
            if (r == 0) t0 = dtq_wtime();
#pragma omp parallel
            {
                int id = 0, nt = 1;
#ifdef _OPENMP
                id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
                int i0 = (int)((long)n * id / nt), i1 = (int)((long)n * (id + 1) / nt);
                if (i1 > i0)
                    cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                i1 - i0, n, n, alpha, &A[(size_t)i0 * n], n,
                                &B[0], n, beta, &C[(size_t)i0 * n], n);
            }
        }
        double ms = (dtq_wtime() - t0) / reps * 1e3;
        double cf = 8.0 * n * n * n / (ms * 1e-3) * 1e-9;
        printf("%6d  %-7s %3d %9.2f %10.2f %12.3f\n", n, "cgemm", 24, ms, cf, cf / 8.0);
    }
    fflush(stdout);
}

#define FOR_ALL_TYPES(MACRO, ...) \
    MACRO<float>(__VA_ARGS__);    MACRO<ds_real>(__VA_ARGS__); \
    MACRO<ts_real>(__VA_ARGS__);  MACRO<qs_real>(__VA_ARGS__); \
    MACRO<double>(__VA_ARGS__);   MACRO<dd_real>(__VA_ARGS__); \
    MACRO<td_real>(__VA_ARGS__);  MACRO<qd_real>(__VA_ARGS__)

int main(int argc, char **argv)
{
    const char *mode = (argc > 1) ? argv[1] : "check";
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif

    if (strcmp(mode, "check") == 0) {
        int n = (argc > 2) ? atoi(argv[2]) : 64;
        int nfail = 0;
        printf("dtq complex GEMM / LU checks (n = %d, %d threads)\n", n, nthr);
        printf("# reference: MPC product of the inputs as each type holds them;\n"
               "# errors are normwise, in ulp of that type's significand\n");
        FOR_ALL_TYPES(check_one, n, nfail);
        printf("%s (%d failure%s)\n",
               nfail ? "FAILED" : "all dtq complex checks passed",
               nfail, nfail == 1 ? "" : "s");
        return nfail ? 1 : 0;
    }

    long sizes[16];
    int ns = parse_list(argc > 2 ? argv[2] : "256,512,1024", sizes, 16);

    if (strcmp(mode, "gemm") == 0) {
        int m3 = (argc > 3) ? atoi(argv[3]) : 0;
        printf("# complex GEMM in dtq arithmetic, %d threads\n", nthr);
        printf("# C = A*B, square n, %s complex product\n",
               m3 ? "Karatsuba (3 real mults)" : "textbook (4 real mults)");
        printf("# 'Gcflop/s' counts 8n^3 complex-arithmetic flops; the last\n"
               "# column scales that by the component count squared, i.e. it is\n"
               "# roughly the machine flop rate the expansion arithmetic sustains\n\n");
        printf("# the last two rows of each block are OpenBLAS cgemm/zgemm,\n"
               "# i.e. the tuned kernel for the two hardware precisions\n\n");
        printf("     n  type    bit      ms   Gcflop/s   ~Gflop/s(base)\n");
        for (int i = 0; i < ns; i++) {
            int n = (int)sizes[i];
            FOR_ALL_TYPES(gemm_one, n, m3);
            if (!m3) { gemm_blas(n, 0); gemm_blas(n, 1); }
            printf("\n");
        }
        return 0;
    }

    if (strcmp(mode, "lu") == 0) {
        int b = (argc > 3) ? atoi(argv[3]) : 64;
        printf("# complex blocked LU (partial pivoting) in dtq arithmetic, %d threads\n",
               nthr);
        printf("# panel = rank-1 updates, Schur update = the blocked complex GEMM\n\n");
        printf("     n    b  type    bit     total     panel     schur   Gcflop/s\n");
        for (int i = 0; i < ns; i++) {
            int n = (int)sizes[i];
            FOR_ALL_TYPES(lu_one, n, b);
            printf("\n");
        }
        return 0;
    }

    fprintf(stderr, "usage: %s check|gemm|lu ...\n", argv[0]);
    return 2;
}
