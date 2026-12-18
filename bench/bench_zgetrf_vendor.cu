// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Tomonori Kouya
// Part of mpoz2 -- Multiple Precision Ozaki scheme II.
//
// bench_zgetrf_vendor.cu -- vendor complex LU with partial pivoting in the
// hardware precisions, as the binary32/binary64 baseline of the complex LU
// comparison: LAPACK cgetrf/zgetrf (OpenBLAS) on the CPU and cuSOLVER
// Cgetrf/Zgetrf on the GPU.  Random entries uniform in [-0.5,0.5) + i[-0.5,0.5)
// as in LU2_MAT=rand; x = 1, b = A x; reports time and correct bits of x.
//
// build (GB10):
//   nvcc -O3 -arch=sm_121a -Xcompiler -fopenmp bench/bench_zgetrf_vendor.cu \
//     -I/opt/OpenBLAS/include -L/opt/OpenBLAS/lib -Xlinker -rpath=/opt/OpenBLAS/lib \
//     -lopenblas -lcusolver -lcublas -o bench/bench_zgetrf_vendor
// usage: bench_zgetrf_vendor n [reps]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <complex>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <lapacke.h>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#define CK(x) do { auto e_ = (x); if (e_ != 0) { fprintf(stderr, "%s:%d error %d\n", __FILE__, __LINE__, (int)e_); exit(1); } } while (0)

template <typename R>
static void gen(int n, std::vector<std::complex<R>> &A, std::vector<std::complex<R>> &b,
                const std::vector<std::complex<double>> &Ad)
{
    A.resize((size_t)n * n); b.assign(n, 0);
    for (size_t i = 0; i < A.size(); i++) A[i] = std::complex<R>(Ad[i]);
    // b = A * 1 in double (column-major: A[i + j n])
    std::vector<std::complex<double>> bd(n, 0.0);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) bd[i] += std::complex<double>(A[i + (size_t)j * n]);
    for (int i = 0; i < n; i++) b[i] = std::complex<R>(bd[i]);
}

template <typename R>
static double bits(const std::vector<std::complex<R>> &x)
{
    double e = 0;
    for (auto &v : x) e = std::max(e, (double)std::abs(std::complex<double>(v) - 1.0));
    return e > 0 ? -std::log2(e) : 999.0;
}

template <typename R> struct cus;
template <> struct cus<float> {
    typedef cuComplex T;
    static int buf(cusolverDnHandle_t h, int n, T *A, int *lw) { return cusolverDnCgetrf_bufferSize(h, n, n, A, n, lw); }
    static int f(cusolverDnHandle_t h, int n, T *A, T *w, int *ip, int *info) { return cusolverDnCgetrf(h, n, n, A, n, w, ip, info); }
    static int s(cusolverDnHandle_t h, int n, T *A, int *ip, T *b, int *info) { return cusolverDnCgetrs(h, CUBLAS_OP_N, n, 1, A, n, ip, b, n, info); }
    static int lf(int n, std::complex<float> *A, int *ip) { return LAPACKE_cgetrf(LAPACK_COL_MAJOR, n, n, (lapack_complex_float *)A, n, ip); }
    static int ls(int n, std::complex<float> *A, int *ip, std::complex<float> *b) { return LAPACKE_cgetrs(LAPACK_COL_MAJOR, 'N', n, 1, (lapack_complex_float *)A, n, ip, (lapack_complex_float *)b, n); }
    static const char *name() { return "binary32 (cgetrf)"; }
};
template <> struct cus<double> {
    typedef cuDoubleComplex T;
    static int buf(cusolverDnHandle_t h, int n, T *A, int *lw) { return cusolverDnZgetrf_bufferSize(h, n, n, A, n, lw); }
    static int f(cusolverDnHandle_t h, int n, T *A, T *w, int *ip, int *info) { return cusolverDnZgetrf(h, n, n, A, n, w, ip, info); }
    static int s(cusolverDnHandle_t h, int n, T *A, int *ip, T *b, int *info) { return cusolverDnZgetrs(h, CUBLAS_OP_N, n, 1, A, n, ip, b, n, info); }
    static int lf(int n, std::complex<double> *A, int *ip) { return LAPACKE_zgetrf(LAPACK_COL_MAJOR, n, n, (lapack_complex_double *)A, n, ip); }
    static int ls(int n, std::complex<double> *A, int *ip, std::complex<double> *b) { return LAPACKE_zgetrs(LAPACK_COL_MAJOR, 'N', n, 1, (lapack_complex_double *)A, n, ip, (lapack_complex_double *)b, n); }
    static const char *name() { return "binary64 (zgetrf)"; }
};

template <typename R>
static void run(int n, int reps, const std::vector<std::complex<double>> &Ad)
{
    typedef typename cus<R>::T T;
    std::vector<std::complex<R>> A0, b0;
    gen<R>(n, A0, b0, Ad);
    // ---- CPU (LAPACK) ----
    double best = 1e30, bt = 0;
    std::vector<int> ip(n);
    for (int r = 0; r < reps; r++) {
        auto A = A0; auto b = b0;
        double t0 = now();
        CK(cus<R>::lf(n, A.data(), ip.data()));
        double t = now() - t0;
        CK(cus<R>::ls(n, A.data(), ip.data(), b.data()));
        if (t < best) { best = t; bt = bits(b); }
    }
    printf("  CPU  %-18s n=%d  getrf %8.4f s  bits %5.1f\n", cus<R>::name(), n, best, bt);
    // ---- GPU (cuSOLVER), time includes no host<->device copies ----
    cusolverDnHandle_t h; CK(cusolverDnCreate(&h));
    T *dA, *dA0, *db, *dw; int *dip, *dinfo, lw = 0;
    size_t nn = (size_t)n * n;
    CK(cudaMalloc(&dA, nn * sizeof(T))); CK(cudaMalloc(&dA0, nn * sizeof(T)));
    CK(cudaMalloc(&db, n * sizeof(T))); CK(cudaMalloc(&dip, n * sizeof(int)));
    CK(cudaMalloc(&dinfo, sizeof(int)));
    CK(cudaMemcpy(dA0, A0.data(), nn * sizeof(T), cudaMemcpyHostToDevice));
    CK(cus<R>::buf(h, n, dA0, &lw));
    CK(cudaMalloc(&dw, (size_t)lw * sizeof(T)));
    best = 1e30;
    for (int r = 0; r < reps + 1; r++) {   // first run is warm-up
        CK(cudaMemcpy(dA, dA0, nn * sizeof(T), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(db, b0.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        double t0 = now();
        CK(cus<R>::f(h, n, dA, dw, dip, dinfo));
        CK(cudaDeviceSynchronize());
        double t = now() - t0;
        CK(cus<R>::s(h, n, dA, dip, db, dinfo));
        std::vector<std::complex<R>> x(n);
        CK(cudaMemcpy(x.data(), db, n * sizeof(T), cudaMemcpyDeviceToHost));
        if (r > 0 && t < best) { best = t; bt = bits(x); }
    }
    printf("  GPU  %-18s n=%d  getrf %8.4f s  bits %5.1f\n", cus<R>::name(), n, best, bt);
    cudaFree(dA); cudaFree(dA0); cudaFree(db); cudaFree(dw); cudaFree(dip); cudaFree(dinfo);
    cusolverDnDestroy(h);
}

int main(int argc, char **argv)
{
    int n = argc > 1 ? atoi(argv[1]) : 2048, reps = argc > 2 ? atoi(argv[2]) : 3;
    std::vector<std::complex<double>> Ad((size_t)n * n);
    srand48(20261217);
    for (auto &v : Ad) { double re = drand48() - 0.5, im = drand48() - 0.5; v = {re, im}; }
    cudaDeviceProp pr; cudaGetDeviceProperties(&pr, 0);
    printf("# vendor complex LU (partial pivoting), random [-0.5,0.5)+i[-0.5,0.5), x=1; GPU %s\n", pr.name);
    run<float>(n, reps, Ad);
    run<double>(n, reps, Ad);
    return 0;
}
