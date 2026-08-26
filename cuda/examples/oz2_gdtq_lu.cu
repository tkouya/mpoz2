/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_gdtq_lu.cu -- GPU LU decomposition on gdtq's multi-component types
// (gdd_real/gtd_real/gqd_real), comparing:
//   gdtq   : panel AND Schur-complement update in native gdtq arithmetic
//   ozaki2 : the SAME panel code, Schur update by Ozaki-II operating
//            directly on the expansion (src/oz2_gdtq.cuh) -- no cu_freal,
//            no MPFR anywhere.
// This is the GPU counterpart of bench/bench_oz2_lu_ddtdqd.cpp on the CPU.
//
// Build: make oz2_gdtq_lu
// Run:   ./src/oz2_gdtq_lu [n] [b] [prec]   prec: 2=DD 3=TD 4=QD 0=all
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "oz2_cuda_compat.cuh"   // must precede gqd.cu (see header)
#include "gqd.cu"
#include "oz2_gdtq.cuh"

// ---- expansion view helpers: a gdd_real* is exactly a double* with nc=2 ----
template <class T> struct NC;
template <> struct NC<gdd_real> { enum { n = 2 }; };
template <> struct NC<gtd_real> { enum { n = 3 }; };
template <> struct NC<gqd_real> { enum { n = 4 }; };

// ---------------------------------------------------------------- kernels
template <class T> __global__ void kg_pivot(const T *A, int n, int k, int *ipiv)
{
    int best = k;
    double bv = fabs(((const double *)(A + (size_t)k * n + k))[0]);
    for (int i = k + 1; i < n; i++) {
        double v = fabs(((const double *)(A + (size_t)i * n + k))[0]);
        if (v > bv) { bv = v; best = i; }
    }
    ipiv[k] = best;
}

template <class T> __global__ void kg_swap(T *A, int n, int k, const int *ipiv,
                                           int j0, int j1)
{
    int p = ipiv[k];
    if (p == k) return;
    GRID_STRIDE(e, (long)(j1 - j0)) {
        int j = j0 + (int)e;
        T t = A[(size_t)k * n + j];
        A[(size_t)k * n + j] = A[(size_t)p * n + j];
        A[(size_t)p * n + j] = t;
    }
}

template <class T> __global__ void kg_div(T *A, int n, int k)
{
    GRID_STRIDE(e, (long)(n - k - 1)) {
        int i = k + 1 + (int)e;
        A[(size_t)i * n + k] = A[(size_t)i * n + k] / A[(size_t)k * n + k];
    }
}

template <class T> __global__ void kg_rank1(T *A, int n, int k,
                                            int ilo, int ihi, int jlo, int jhi)
{
    long mm = ihi - ilo, nn = jhi - jlo;
    GRID_STRIDE(e, mm * nn) {
        int i = ilo + (int)(e / nn), j = jlo + (int)(e % nn);
        A[(size_t)i * n + j] = A[(size_t)i * n + j]
                             - A[(size_t)i * n + k] * A[(size_t)k * n + j];
    }
}

// native gdtq Schur update: A22 -= L21*U12
template <class T> __global__ void kg_schur(T *A, int n, int k0, int r0, int kb)
{
    long m = n - r0;
    GRID_STRIDE(e, m * m) {
        int i = r0 + (int)(e / m), j = r0 + (int)(e % m);
        T s = A[(size_t)i * n + j];
        for (int h = k0; h < r0; h++)
            s = s - A[(size_t)i * n + h] * A[(size_t)h * n + j];
        A[(size_t)i * n + j] = s;
    }
}

// A22 -= U  (U is the Ozaki-II result, same expansion layout)
template <class T> __global__ void kg_subU(T *A, int n, int r0, const T *U, int m)
{
    GRID_STRIDE(e, (long)m * m) {
        int i = (int)(e / m), j = (int)(e % m);
        A[(size_t)(r0 + i) * n + (r0 + j)] =
            A[(size_t)(r0 + i) * n + (r0 + j)] - U[(size_t)i * m + j];
    }
}

template <class T> __global__ void kg_from_double(T *A, const double *s, long cnt)
{
    GRID_STRIDE(e, cnt) {
        double *d = (double *)(A + e);
        d[0] = s[e];
        for (int c = 1; c < NC<T>::n; c++) d[c] = 0.0;
    }
}

// b = A * (1,...,1) in native multi-component arithmetic, so the RHS is
// accurate to the working precision rather than to binary64.
template <class T> __global__ void kg_rowsum(const T *A, T *b, int n)
{
    GRID_STRIDE(e, (long)n) {
        int i = (int)e;
        T s = A[(size_t)i * n];
        for (int j = 1; j < n; j++) s = s + A[(size_t)i * n + j];
        b[i] = s;
    }
}

template <class T> __global__ void kg_solve_fwd(const T *LU, T *x, int n, int j)
{
    GRID_STRIDE(e, (long)(n - j - 1)) {
        int i = j + 1 + (int)e;
        x[i] = x[i] - LU[(size_t)i * n + j] * x[j];
    }
}
template <class T> __global__ void kg_solve_div(const T *LU, T *x, int n, int j)
{ if (threadIdx.x == 0 && blockIdx.x == 0) x[j] = x[j] / LU[(size_t)j * n + j]; }
template <class T> __global__ void kg_solve_bwd(const T *LU, T *x, int n, int j)
{
    GRID_STRIDE(e, (long)j) {
        int i = (int)e;
        x[i] = x[i] - LU[(size_t)i * n + j] * x[j];
    }
}
template <class T> __global__ void kg_permute(T *x, const int *ipiv, int n)
{
    if (threadIdx.x || blockIdx.x) return;
    for (int k = 0; k < n; k++) {
        int p = ipiv[k];
        if (p != k) { T t = x[k]; x[k] = x[p]; x[p] = t; }
    }
}

// ------------------------------------------------------------------ LU
// use_oz != 0 -> Schur update via Ozaki-II on the expansion directly
template <class T>
static double lu_run(T *dA, int n, int b, int *dipiv, OzgCtx *cx, T *dU,
                     float *t_panel, float *t_schur)
{
    const int TH = 128;
    OzTimer tt, tp; tt.start();
    *t_panel = 0; *t_schur = 0;
    for (int k0 = 0; k0 < n; k0 += b) {
        int kb = (k0 + b <= n) ? b : (n - k0);
        int r0 = k0 + kb;
        tp.start();
        for (int k = k0; k < r0; k++) {
            kg_pivot<T><<<1, 1>>>(dA, n, k, dipiv);
            kg_swap<T><<<nblk(n, TH), TH>>>(dA, n, k, dipiv, 0, n);
            if (k < n - 1) kg_div<T><<<nblk(n - k - 1, TH), TH>>>(dA, n, k);
            if (k + 1 < r0)
                kg_rank1<T><<<nblk((long)(n - k - 1) * (r0 - k - 1), TH), TH>>>(
                    dA, n, k, k + 1, n, k + 1, r0);
        }
        if (r0 < n)
            for (int k = k0; k < r0 - 1; k++)
                kg_rank1<T><<<nblk((long)(r0 - k - 1) * (n - r0), TH), TH>>>(
                    dA, n, k, k + 1, r0, r0, n);
        *t_panel += tp.stop();

        if (r0 >= n) break;
        int m = n - r0;
        tp.start();
        if (cx) {
            ozg_gemm(*cx,
                     (const double *)(dA + (size_t)r0 * n + k0), n, 1,
                     (const double *)(dA + (size_t)k0 * n + r0), 1, n,
                     m, m, kb, (double *)dU, m);
            kg_subU<T><<<nblk((long)m * m, TH), TH>>>(dA, n, r0, dU, m);
        } else {
            kg_schur<T><<<nblk((long)m * m, TH), TH>>>(dA, n, k0, r0, kb);
        }
        *t_schur += tp.stop();
    }
    float ms = tt.stop();
    CK(cudaGetLastError());
    return ms * 1e-3;
}

// ---------------------------------------------------------------- driver
static void csv_row(const char *variant, const char *pn, int n, int p, int b,
                    double t, double tp, double ts, double bits, double relerr)
{
    const char *path = getenv("OZ2_CSV");
    if (!path) return;
    FILE *f = fopen(path, "r");
    int need = !f || fseek(f, 0, SEEK_END) || ftell(f) == 0;
    if (f) fclose(f);
    f = fopen(path, "a");
    if (!f) return;
    if (need) fprintf(f, "platform,test,variant,prec_name,n,p_bits,b,time_s,panel_s,schur_s,correct_bits,rel_err\n");
    const char *pl = getenv("OZ2_PLATFORM"); if (!pl) pl = "unknown";
    fprintf(f, "%s,gpu_lu_gdtq,%s,%s,%d,%d,%d,%.6f,%.6f,%.6f,%.2f,%.3e\n",
            pl, variant, pn, n, p, b, t, tp, ts, bits, relerr);
    fclose(f);
}

template <class T>
static void run_case(const char *pn, int n, int b)
{
    const int nc = NC<T>::n;
    const int p = nc * 53;

    /* well-conditioned diagonally dominant random matrix (same generator as
       the CPU benchmark), true solution x = 1 */
    std::vector<double> ha((size_t)n * n);
    unsigned long st = 88172645463325252UL;
    auto rnd = [&]() {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        return (double)(st >> 11) / 9007199254740992.0 * 2.0 - 1.0;
    };
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            double v = rnd();
            ha[(size_t)i * n + j] = (i == j) ? v + (double)n : v;
        }
    std::vector<double> hb(n, 0.0);
    for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += ha[(size_t)i*n+j]; hb[i] = s; }

    double *dv; CK(cudaMalloc(&dv, (size_t)n * n * 8));
    CK(cudaMemcpy(dv, ha.data(), (size_t)n * n * 8, cudaMemcpyHostToDevice));
    double *dbv; CK(cudaMalloc(&dbv, (size_t)n * 8));
    CK(cudaMemcpy(dbv, hb.data(), (size_t)n * 8, cudaMemcpyHostToDevice));

    T *dA, *dU, *dx;
    int *dipiv;
    CK(cudaMalloc(&dA, (size_t)n * n * sizeof(T)));
    CK(cudaMalloc(&dU, (size_t)n * n * sizeof(T)));
    CK(cudaMalloc(&dx, (size_t)n * sizeof(T)));
    CK(cudaMalloc(&dipiv, n * 4));

    /* variant 0 = gdtq native, 1 = Ozaki-II/INT8, 2 = Ozaki-II/FP16 */
    for (int variant = 0; variant < 5; variant++) {
        kg_from_double<T><<<nblk((long)n * n, 128), 128>>>(dA, dv, (long)n * n);
        kg_rowsum<T><<<nblk((long)n, 128), 128>>>(dA, dx, n);

        OzgCtx cx; bool have = false;
        if (variant >= 1) {
            ozg_backend bk = (variant == 2) ? OZG_FP16 : (variant == 3) ? OZG_FP8
                           : (variant == 4) ? OZG_FP64 : OZG_INT8;
            have = cx.setup(p, nc, b, n, n, bk);
            if (!have) {
                printf("  %-8s %-3s n=%-5d b=%-4d p=%-4d : no plan (FP32 accumulator "
                       "limit or capacity)\n",
                       variant == 2 ? "oz2-fp16" : variant == 3 ? "oz2-fp8"
                       : variant == 4 ? "oz2-fp64" : "oz2-int8",
                       pn, n, b, p);
                continue;
            }
        }
        /* warm-up pass: cuBLASLt algorithm selection / kernel load is
           per-(dtype,shape) and would otherwise be charged to whichever
           variant runs first. Time the second pass. */
        float tp = 0, ts = 0;
        lu_run<T>(dA, n, b, dipiv, have ? &cx : nullptr, dU, &tp, &ts);
        CK(cudaDeviceSynchronize());
        kg_from_double<T><<<nblk((long)n * n, 128), 128>>>(dA, dv, (long)n * n);
        kg_rowsum<T><<<nblk((long)n, 128), 128>>>(dA, dx, n);
        cx.t_conv = cx.t_gemm = cx.t_crt = 0;
        double t = lu_run<T>(dA, n, b, dipiv, have ? &cx : nullptr, dU, &tp, &ts);
        CK(cudaDeviceSynchronize());

        /* solve and measure correct bits of x vs 1 */
        kg_permute<T><<<1, 1>>>(dx, dipiv, n);
        for (int j = 0; j < n - 1; j++)
            kg_solve_fwd<T><<<nblk(n - j - 1, 128), 128>>>(dA, dx, n, j);
        for (int j = n - 1; j >= 0; j--) {
            kg_solve_div<T><<<1, 1>>>(dA, dx, n, j);
            if (j > 0) kg_solve_bwd<T><<<nblk(j, 128), 128>>>(dA, dx, n, j);
        }
        CK(cudaDeviceSynchronize());
        std::vector<T> hx(n);
        CK(cudaMemcpy(hx.data(), dx, (size_t)n * sizeof(T), cudaMemcpyDeviceToHost));
        double worst = p, relerr = 0.0;
        for (int i = 0; i < n; i++) {
            const double *c = (const double *)&hx[i];
            /* c[0]-1 is exact by Sterbenz when c[0] is near 1; the residual
               error magnitude is then the first nonzero term of the
               expansion (c[0]-1, c[1], c[2], ...) -- taking the magnitude
               this way avoids needing >212-bit host arithmetic. */
            double e0 = c[0] - 1.0, mag = 0.0;
            if (e0 != 0.0) mag = fabs(e0);
            else for (int q = 1; q < nc; q++) if (c[q] != 0.0) { mag = fabs(c[q]); break; }
            double bits = (mag == 0.0) ? p : -log2(mag);
            if (bits > p) bits = p;
            if (bits < worst) worst = bits;
            if (mag > relerr) relerr = mag;   /* x_i ~ 1, so |dx| is relative */
        }
        const char *vn = (variant == 0) ? "gdtq" : (variant == 1) ? "oz2-int8"
                       : (variant == 2) ? "oz2-fp16" : (variant == 3) ? "oz2-fp8"
                       : "oz2-fp64";
        printf("  %-8s %-3s n=%-5d b=%-4d p=%-4d : %8.4f s  (panel %7.4f + schur %7.4f)"
               "  correct bits: %6.1f  rel.err: %8.2e\n",
               vn, pn, n, b, p, t, tp * 1e-3, ts * 1e-3, worst, relerr);
        fflush(stdout);
        csv_row(vn, pn, n, p, b, t, tp * 1e-3, ts * 1e-3, worst, relerr);
        if (have) cx.teardown();
    }
    cudaFree(dv); cudaFree(dbv); cudaFree(dA); cudaFree(dU); cudaFree(dx); cudaFree(dipiv);
}

int main(int argc, char **argv)
{
    int n = (argc > 1) ? atoi(argv[1]) : 512;
    int b = (argc > 2) ? atoi(argv[2]) : 256;
    int which = (argc > 3) ? atoi(argv[3]) : 0;

    CK(cudaSetDevice(0));
    CK(cudaDeviceSetLimit(cudaLimitStackSize, (size_t)32 * 1024));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("device: %s  sm_%d%d\n", pr.name, pr.major, pr.minor);
    printf("GPU LU on gdtq multi-component types (well-conditioned random), n=%d b=%d\n", n, b);
    GDDStart(0); GTDStart(0); GQDStart(0);
    if (which == 0 || which == 2) run_case<gdd_real>("DD", n, b);
    if (which == 0 || which == 3) run_case<gtd_real>("TD", n, b);
    if (which == 0 || which == 4) run_case<gqd_real>("QD", n, b);
    return 0;
}
