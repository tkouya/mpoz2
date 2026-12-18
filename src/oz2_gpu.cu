/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz2_gpu.cu -- CUDA offload of the binary64 products of Ozaki I and II.
 * See src/oz2_gpu.h for the division of labour.  Portable CUDA + cuBLAS
 * only (no inline PTX, no arch-specific intrinsics): builds for sm_90 (H100)
 * and sm_121a (GB10) alike; choose with CUDA_ARCH. */
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "oz2_gpu.h"

#define BS 32u   /* OZ2_BS: residue tile of the CPU CRT */

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_state = -1;           /* -1 unknown, 0 off, 1 on */
static cublasHandle_t g_h;
static cudaStream_t g_st;
static cudaEvent_t g_ev[2];
static int g_evrec[2];

#define NSLOT 24
static void  *g_pin[NSLOT];
static size_t g_pinsz[NSLOT];

/* device buffers, grow-only */
enum { D_A, D_B, D_C, D_R0, D_R1, D_S, D_S2, D_OUT, D_OUT2, D_X1, D_X2, D_X3, D_X4,
       D_DIG0, D_DIG1, D_DIG2, D_DIG3, D_SG0, D_SG1, D_SG2, D_SG3, D_TAB, D_XR, D_XI, D_SR, D_SI,
       D_V, D_CC, D_MI16, D_AL,
       D_XA0, D_XA1, D_XB0, D_XB1, D_YA0, D_YA1, D_YB0, D_YB1, D_PW2, D_TA, D_TB, D_TP, D_TT,
       D_FA0, D_FA1, D_FA2, D_FB0, D_FB1, D_FB2, D_HA0, D_HA1, D_HA2, D_HB0, D_HB1, D_HB2, D_FT, ND };
static void  *g_dev[ND];
static size_t g_devsz[ND];

static double wt(void) { struct timeval tv; gettimeofday(&tv, NULL); return tv.tv_sec + 1e-6 * tv.tv_usec; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "oz2_gpu: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return -1; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "oz2_gpu: cuBLAS status %d at %s:%d\n", (int)s_, __FILE__, __LINE__); return -1; } } while (0)

static int init_locked(void)
{
    if (g_state >= 0) return g_state;
    g_state = 0;
    const char *e = getenv("OZ2_GPU");
    if (!e || atoi(e) == 0) return 0;
    int dev = getenv("OZ2_GPU_DEV") ? atoi(getenv("OZ2_GPU_DEV")) : 0, nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= dev) {
        fprintf(stderr, "oz2_gpu: no CUDA device %d; staying on the CPU\n", dev); return 0;
    }
    if (cudaSetDevice(dev) != cudaSuccess) return 0;
    if (cublasCreate(&g_h) != CUBLAS_STATUS_SUCCESS) return 0;
    cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking);
    cublasSetStream(g_h, g_st);
    /* exact integer products: never let cuBLAS pick an emulated or reduced
     * precision path for DGEMM */
    cublasSetMathMode(g_h, CUBLAS_PEDANTIC_MATH);
    cudaEventCreateWithFlags(&g_ev[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&g_ev[1], cudaEventDisableTiming);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    fprintf(stderr, "oz2_gpu: using device %d (%s, sm_%d%d)\n", dev, p.name, p.major, p.minor);
    g_state = 1;
    return 1;
}

extern "C" int oz2_gpu_active(void)
{
    pthread_mutex_lock(&g_lock);
    int r = init_locked();
    pthread_mutex_unlock(&g_lock);
    return r;
}

static void *pinned_locked(int slot, size_t bytes)
{
    if (slot < 0 || slot >= NSLOT) return NULL;
    if (bytes == 0) bytes = 1;
    if (g_pinsz[slot] < bytes) {
        if (g_pin[slot]) cudaFreeHost(g_pin[slot]);
        g_pin[slot] = NULL; g_pinsz[slot] = 0;
        size_t sz = bytes + bytes / 8;          /* some head-room */
        if (cudaMallocHost(&g_pin[slot], sz) != cudaSuccess) { g_pin[slot] = NULL; return NULL; }
        g_pinsz[slot] = sz;
    }
    return g_pin[slot];
}

extern "C" void *oz2_gpu_pinned(int slot, size_t bytes)
{
    pthread_mutex_lock(&g_lock);
    void *p = (init_locked() == 1) ? pinned_locked(slot, bytes) : NULL;
    pthread_mutex_unlock(&g_lock);
    return p;
}

static void *dev_buf(int id, size_t bytes)
{
    if (bytes == 0) bytes = 8;
    if (g_devsz[id] < bytes) {
        if (g_dev[id]) cudaFree(g_dev[id]);
        g_dev[id] = NULL; g_devsz[id] = 0;
        if (cudaMalloc(&g_dev[id], bytes) != cudaSuccess) {
            fprintf(stderr, "oz2_gpu: cudaMalloc(%zu MB) failed\n", bytes >> 20); return NULL;
        }
        g_devsz[id] = bytes;
    }
    return g_dev[id];
}

/* --------------------------------------------------------------- kernels */
__device__ __forceinline__ long long zmod_d(double c, long long m, double dinv)
{
    long long r = (long long)c - (long long)(c * dinv) * m;
    r += (r < 0) ? m : 0;
    r -= (r >= m) ? m : 0;
    r += (r < 0) ? m : 0;
    return r;
}
__device__ __forceinline__ long long zmulmod(long long a, long long b, long long m, double dinv)
{
    long long v = a * b;
    long long r = v - (long long)((double)v * dinv) * m;
    r -= (r >= m) ? m : 0; r -= (r >= m) ? m : 0;
    r += (r < 0) ? m : 0;  r += (r < 0) ? m : 0;
    return r;
}
__device__ __forceinline__ size_t ridx(size_t e, int L, int l)
{ return ((e / BS) * (size_t)L + (size_t)l) * BS + (e % BS); }

__global__ void k_red1(const double *C, size_t n, int L, int l, long long m, double dinv, unsigned *res)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e < n) res[ridx(e, L, l)] = (unsigned)zmod_d(C[e], m, dinv);
}
__global__ void k_red2m(const double *C0, const double *C1, size_t n, int L, int l, long long m,
                        double dinv, long long i2, long long i2j, unsigned *rr, unsigned *ri)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long hp = zmod_d(C0[e], m, dinv), hm = zmod_d(C1[e], m, dinv);
    long long s = hp + hm;     s -= (s >= m) ? m : 0;
    long long d = hp - hm + m; d -= (d >= m) ? m : 0;
    size_t o = ridx(e, L, l);
    rr[o] = (unsigned)zmulmod(s, i2, m, dinv);
    ri[o] = (unsigned)zmulmod(d, i2j, m, dinv);
}
__global__ void k_red3m(const double *C1, const double *C2, const double *C3, size_t n, int L, int l,
                        long long m, double dinv, unsigned *rr, unsigned *ri)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long t1 = zmod_d(C1[e], m, dinv), t2 = zmod_d(C2[e], m, dinv), t3 = zmod_d(C3[e], m, dinv);
    long long cr = t1 - t2 + m;          cr -= (cr >= m) ? m : 0;
    long long ci = t3 - t1 - t2 + 2 * m; ci -= (ci >= m) ? m : 0; ci -= (ci >= m) ? m : 0;
    size_t o = ridx(e, L, l);
    rr[o] = (unsigned)cr; ri[o] = (unsigned)ci;
}
/* Ozaki I: S (+)= (int64) T ; complex: SR (+)= T1 - T2, SI (+)= T3 - T1 - T2 */
__global__ void k_acc1(const double *T, long long *S, size_t n, int first)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long v = (long long)T[e];
    S[e] = first ? v : S[e] + v;
}
__global__ void k_acc3(const double *T1, const double *T2, const double *T3,
                       long long *SR, long long *SI, size_t n, int first)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long a = (long long)T1[e], b = (long long)T2[e], c = (long long)T3[e];
    long long re = a - b, im = c - a - b;
    if (first) { SR[e] = re; SI[e] = im; } else { SR[e] += re; SI[e] += im; }
}
/* V = sum_d S_d 2^((D-1-d) w) -> nl low limbs + final carry (cf. combine()) */
__global__ void k_combine(const long long *S, size_t sstride, size_t n, int D, int w,
                          unsigned nl, unsigned long long *out)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long *lb = out + e * (size_t)(nl + 1);
    for (unsigned i = 0; i < nl; i++) lb[i] = 0;
    const unsigned long long mask = (1ULL << w) - 1;
    __int128 acc = 0;
    for (int d = D - 1; d >= 0; d--) {
        acc += (__int128)S[(size_t)d * sstride + e];
        unsigned long long dig = (unsigned long long)acc & mask;
        acc >>= w;
        unsigned pos = (unsigned)((D - 1 - d) * w);
        unsigned li = pos >> 6, off = pos & 63;
        lb[li] |= dig << off;
        if (off + (unsigned)w > 64) lb[li + 1] |= dig >> (64 - off);
    }
    lb[nl] = (unsigned long long)(long long)acc;
}

static inline unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }

/* row-major C(M,N) = A(M,K;lda) B(K,N;ldb) (+beta C) on the stream */
static int dgemm_rm(size_t M, size_t N, size_t K, const double *A, size_t lda,
                    const double *B, size_t ldb, double beta, double *C, size_t ldc)
{
    const double one = 1.0;
    CB(cublasDgemm(g_h, CUBLAS_OP_N, CUBLAS_OP_N, (int)N, (int)M, (int)K, &one,
                   B, (int)ldb, A, (int)lda, &beta, C, (int)ldc));
    return 0;
}

/* ---------------------------------------------------------- Ozaki II loop */
static int modloop_locked(int L, const oz2g_mod *mods, size_t M, size_t N, size_t K,
                          int na, int nb, int ns, int g0, int ng,
                          oz2g_fill_fn fill, void *arg, uint32_t *res0, uint32_t *res1)
{
    const size_t MN = M * N, ntile = (MN + BS - 1) / BS;
    const size_t gstride = ntile * (size_t)L * BS;
    const size_t szA = (size_t)na * M * K, szB = (size_t)nb * K * N;
    int nc = 1;
    for (int l = 0; l < L; l++) nc = mods[l].kind == OZ2G_Z3M ? 3 : (mods[l].kind == OZ2G_Z2M && nc < 2 ? 2 : nc);
    const int cplx = (mods[0].kind == OZ2G_Z2M || mods[0].kind == OZ2G_Z3M);
    const int nres = (mods[0].kind == OZ2G_SLICE) ? ng : 1;
    double *hA[2], *hB[2];
    for (int b = 0; b < 2; b++) {
        hA[b] = (double *)pinned_locked(2 + b, szA * sizeof(double));
        hB[b] = (double *)pinned_locked(4 + b, szB * sizeof(double));
        if (!hA[b] || !hB[b]) return -1;
    }
    double *dA = (double *)dev_buf(D_A, szA * sizeof(double));
    double *dB = (double *)dev_buf(D_B, szB * sizeof(double));
    double *dC = (double *)dev_buf(D_C, (size_t)nc * MN * sizeof(double));
    unsigned *dR0 = (unsigned *)dev_buf(D_R0, (size_t)nres * gstride * sizeof(unsigned));
    unsigned *dR1 = cplx ? (unsigned *)dev_buf(D_R1, gstride * sizeof(unsigned)) : NULL;
    if (!dA || !dB || !dC || !dR0 || (cplx && !dR1)) return -1;
    /* the tail of the last tile is never written: zero it like the CPU */
    CK(cudaMemsetAsync(dR0, 0, (size_t)nres * gstride * sizeof(unsigned), g_st));
    if (cplx) CK(cudaMemsetAsync(dR1, 0, gstride * sizeof(unsigned), g_st));
    g_evrec[0] = g_evrec[1] = 0;

    for (int l = 0; l < L; l++) {
        const int b = l & 1;
        if (g_evrec[b]) CK(cudaEventSynchronize(g_ev[b]));
        fill(arg, l, hA[b], hB[b]);
        CK(cudaMemcpyAsync(dA, hA[b], szA * sizeof(double), cudaMemcpyHostToDevice, g_st));
        CK(cudaMemcpyAsync(dB, hB[b], szB * sizeof(double), cudaMemcpyHostToDevice, g_st));
        CK(cudaEventRecord(g_ev[b], g_st)); g_evrec[b] = 1;
        const long long m = mods[l].m; const double dinv = 1.0 / (double)m;
        switch (mods[l].kind) {
        case OZ2G_REAL:
            if (dgemm_rm(M, N, K, dA, K, dB, N, 0.0, dC, N)) return -1;
            k_red1<<<nblk(MN), 256, 0, g_st>>>(dC, MN, L, l, m, dinv, dR0);
            break;
        case OZ2G_SLICE:
            for (int gi = 0; gi < ng; gi++) {
                const int g = g0 + gi; double beta = 0.0;
                for (int ta = 0; ta < ns; ta++) {
                    int tb = g - ta;
                    if (tb < 0 || tb >= ns) continue;
                    if (dgemm_rm(M, N, K, dA + (size_t)ta * M * K, K, dB + (size_t)tb * K * N, N,
                                 beta, dC, N)) return -1;
                    beta = 1.0;
                }
                if (beta == 0.0) CK(cudaMemsetAsync(dC, 0, MN * sizeof(double), g_st));
                k_red1<<<nblk(MN), 256, 0, g_st>>>(dC, MN, L, l, m, dinv, dR0 + (size_t)gi * gstride);
            }
            break;
        case OZ2G_Z2M:
            if (dgemm_rm(M, N, K, dA, K, dB, N, 0.0, dC, N)) return -1;
            if (dgemm_rm(M, N, K, dA + M * K, K, dB + K * N, N, 0.0, dC + MN, N)) return -1;
            k_red2m<<<nblk(MN), 256, 0, g_st>>>(dC, dC + MN, MN, L, l, m, dinv,
                                                mods[l].inv2, mods[l].inv2j, dR0, dR1);
            break;
        case OZ2G_Z3M:
            for (int q = 0; q < 3; q++)
                if (dgemm_rm(M, N, K, dA + q * M * K, K, dB + q * K * N, N, 0.0, dC + q * MN, N)) return -1;
            k_red3m<<<nblk(MN), 256, 0, g_st>>>(dC, dC + MN, dC + 2 * MN, MN, L, l, m, dinv, dR0, dR1);
            break;
        }
        CK(cudaGetLastError());
    }
    CK(cudaMemcpyAsync(res0, dR0, (size_t)nres * gstride * sizeof(unsigned), cudaMemcpyDeviceToHost, g_st));
    if (cplx) CK(cudaMemcpyAsync(res1, dR1, gstride * sizeof(unsigned), cudaMemcpyDeviceToHost, g_st));
    CK(cudaStreamSynchronize(g_st));
    return 0;
}

extern "C" int oz2_gpu_modloop(int L, const oz2g_mod *mods, size_t M, size_t N, size_t K,
                               int na, int nb, int ns, int g0, int ng,
                               oz2g_fill_fn fill, void *arg,
                               uint32_t *res0, uint32_t *res1, double *t_gemm)
{
    pthread_mutex_lock(&g_lock);
    int rc = -1;
    double t0 = wt();
    if (init_locked() == 1)
        rc = modloop_locked(L, mods, M, N, K, na, nb, ns, g0, ng, fill, arg, res0, res1);
    if (t_gemm) *t_gemm += wt() - t0;
    if (getenv("OZ2_GPU_TRACE")) fprintf(stderr, "gpu modloop kind=%d M=%zu N=%zu K=%zu L=%d ns=%d ng=%d rc=%d %.4fs\n", mods[0].kind, M, N, K, L, ns, ng, rc, wt() - t0);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* ---------------------------------------------------------------- Ozaki I */
static int oz1_locked(int cplx, size_t M, size_t N, size_t K, int s, int w, int D, int g,
                      const double *Ar, const double *Br, const double *Ai, const double *Bi,
                      const double *As, const double *Bs, unsigned nl,
                      uint64_t *outR, uint64_t *outI)
{
    const size_t sK = (size_t)s * K;
    const size_t szA = M * sK, szB = sK * N;
    const int nop = cplx ? 3 : 1;
    const double *hAp[3] = { Ar, Ai, As }, *hBp[3] = { Br, Bi, Bs };
    double *dAp[3], *dBp[3];
    for (int q = 0; q < nop; q++) {
        dAp[q] = (double *)dev_buf(q == 0 ? D_A : (q == 1 ? D_X1 : D_X3), szA * sizeof(double));
        dBp[q] = (double *)dev_buf(q == 0 ? D_B : (q == 1 ? D_X2 : D_X4), szB * sizeof(double));
        if (!dAp[q] || !dBp[q]) return -1;
        CK(cudaMemcpyAsync(dAp[q], hAp[q], szA * sizeof(double), cudaMemcpyHostToDevice, g_st));
        CK(cudaMemcpyAsync(dBp[q], hBp[q], szB * sizeof(double), cudaMemcpyHostToDevice, g_st));
    }
    /* row blocking bounds the D int64 partial-sum planes (default 8 GB) */
    double capgb = getenv("OZ2_GPU_SCAP_GB") ? atof(getenv("OZ2_GPU_SCAP_GB")) : 8.0;
    size_t Mb = (size_t)(capgb * 1073741824.0 / ((double)D * N * 8.0 * (cplx ? 2 : 1)));
    if (Mb < 32) Mb = 32;
    if (Mb > M) Mb = M;
    long long *dS  = (long long *)dev_buf(D_S, (size_t)D * Mb * N * sizeof(long long));
    long long *dS2 = cplx ? (long long *)dev_buf(D_S2, (size_t)D * Mb * N * sizeof(long long)) : NULL;
    double *dT = (double *)dev_buf(D_C, (size_t)nop * Mb * N * sizeof(double));
    unsigned long long *dO  = (unsigned long long *)dev_buf(D_OUT, Mb * N * (nl + 1) * sizeof(unsigned long long));
    unsigned long long *dO2 = cplx ? (unsigned long long *)dev_buf(D_OUT2, Mb * N * (nl + 1) * sizeof(unsigned long long)) : NULL;
    if (!dS || !dT || !dO || (cplx && (!dS2 || !dO2))) return -1;

    for (size_t r0 = 0; r0 < M; r0 += Mb) {
        const size_t mb = (r0 + Mb <= M) ? Mb : M - r0, n = mb * N, sstr = Mb * N;
        for (int d = 0; d < D; d++) {
            int ilo = d - (s - 1) > 0 ? d - (s - 1) : 0, ihi = d < s - 1 ? d : s - 1;
            for (int q0 = ilo; q0 <= ihi; q0 += g) {
                int q1 = q0 + g - 1 < ihi ? q0 + g - 1 : ihi;
                size_t kin = (size_t)(q1 - q0 + 1) * K;
                size_t ao = r0 * sK + (size_t)q0 * K, bo = (size_t)(s - 1 - d + q0) * K * N;
                for (int q = 0; q < nop; q++)
                    if (dgemm_rm(mb, N, kin, dAp[q] + ao, sK, dBp[q] + bo, N, 0.0, dT + (size_t)q * n, N)) return -1;
                const int first = (q0 == ilo);
                if (!cplx) k_acc1<<<nblk(n), 256, 0, g_st>>>(dT, dS + (size_t)d * sstr, n, first);
                else k_acc3<<<nblk(n), 256, 0, g_st>>>(dT, dT + n, dT + 2 * n, dS + (size_t)d * sstr,
                                                        dS2 + (size_t)d * sstr, n, first);
            }
        }
        k_combine<<<nblk(n), 256, 0, g_st>>>(dS, sstr, n, D, w, nl, dO);
        if (cplx) k_combine<<<nblk(n), 256, 0, g_st>>>(dS2, sstr, n, D, w, nl, dO2);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(outR + r0 * N * (nl + 1), dO, n * (nl + 1) * 8, cudaMemcpyDeviceToHost, g_st));
        if (cplx) CK(cudaMemcpyAsync(outI + r0 * N * (nl + 1), dO2, n * (nl + 1) * 8, cudaMemcpyDeviceToHost, g_st));
    }
    CK(cudaStreamSynchronize(g_st));
    return 0;
}

extern "C" int oz1_gpu_gemm(int cplx, size_t M, size_t N, size_t K, int s, int w, int D, int g,
                            const double *Ar, const double *Br,
                            const double *Ai, const double *Bi,
                            const double *As, const double *Bs,
                            unsigned nl, uint64_t *outR, uint64_t *outI, double *t_gemm)
{
    pthread_mutex_lock(&g_lock);
    int rc = -1;
    double t0 = wt();
    if (init_locked() == 1)
        rc = oz1_locked(cplx, M, N, K, s, w, D, g, Ar, Br, Ai, Bi, As, Bs, nl, outR, outI);
    if (t_gemm) *t_gemm += wt() - t0;
    if (getenv("OZ2_GPU_TRACE")) fprintf(stderr, "gpu oz1 %c M=%zu N=%zu K=%zu s=%d D=%d rc=%d %.4fs\n", cplx ? 'z' : 'r', M, N, K, s, D, rc, wt() - t0);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* ------------------------------------------------- Ozaki I on binary32 */
/* Slices of w <= 9 bits; every anti-diagonal i + j = d is ONE contiguous
 * inner range of length (ihi-ilo+1) K in both operands (A slices side by
 * side, B slices stacked in reverse), cut into chunks of Kc with
 * Kc 2^(2w-2+c2) <= 2^24: each chunk product is an exact integer in binary32
 * whatever the summation order.  The chunks of a diagonal run as one
 * strided-batched GEMM into nc float planes, folded into the int64 plane S_d
 * by one kernel.  mode: 1 FP32 SIMT (pedantic), 2 TF32 tensor cores,
 * 3 FP16 x FP16 -> FP32, 4 BF16 x BF16 -> FP32 (operands converted on the
 * device; all exact because |slice| <= 2^(w-1), |3M sum| <= 2^w fit in the
 * input significand: 11 bits TF32/FP16, 8 bits BF16 -> w <= 8 for complex). */
__global__ void k_accf(const float *T, size_t pstr, int nc, long long *S, size_t n, int first)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long v = first ? 0 : S[e];
    for (int c = 0; c < nc; c++) v += (long long)T[(size_t)c * pstr + e];
    S[e] = v;
}
__global__ void k_acc3f(const float *T, size_t pstr, size_t qstr, int nc,
                        long long *SR, long long *SI, size_t n, int first)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    long long a = 0, b = 0, c3 = 0;
    for (int c = 0; c < nc; c++) {
        size_t o = (size_t)c * pstr + e;
        a += (long long)T[o]; b += (long long)T[qstr + o]; c3 += (long long)T[2 * qstr + o];
    }
    long long re = a - b, im = c3 - a - b;
    if (first) { SR[e] = re; SI[e] = im; } else { SR[e] += re; SI[e] += im; }
}
__global__ void k_f2h(const float *x, __half *y, size_t n)
{ size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (e < n) y[e] = __float2half_rn(x[e]); }
__global__ void k_f2bf(const float *x, __nv_bfloat16 *y, size_t n)
{ size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (e < n) y[e] = __float2bfloat16_rn(x[e]); }

/* row-major: planes c = 0..nb-1 of C (mb x N, stride pstr) = A(:, c kc + ..) B(c kc + .., :) */
static int gemm32_rm(int mode, size_t mb, size_t N, size_t kc, int nb,
                     const void *A, size_t lda, const void *B, size_t ldb, float *C, size_t pstr)
{
    const float one = 1.0f, zero = 0.0f;
    cudaDataType_t ty = mode == 3 ? CUDA_R_16F : (mode == 4 ? CUDA_R_16BF : CUDA_R_32F);
    cublasComputeType_t ct = mode == 1 ? CUBLAS_COMPUTE_32F_PEDANTIC
                           : (mode == 2 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F);
    if (nb == 1)
        CB(cublasGemmEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, (int)N, (int)mb, (int)kc, &one,
                        B, ty, (int)ldb, A, ty, (int)lda, &zero, C, CUDA_R_32F, (int)N, ct, CUBLAS_GEMM_DEFAULT));
    else
        CB(cublasGemmStridedBatchedEx(g_h, CUBLAS_OP_N, CUBLAS_OP_N, (int)N, (int)mb, (int)kc, &one,
                        B, ty, (int)ldb, (long long)(kc * ldb), A, ty, (int)lda, (long long)kc,
                        &zero, C, CUDA_R_32F, (int)N, (long long)pstr, nb, ct, CUBLAS_GEMM_DEFAULT));
    return 0;
}

static int oz1_32_locked(int cplx, int mode, size_t M, size_t N, size_t K, int s, int w, int D,
                         size_t Kc, const float *Ar, const float *Br, const float *Ai, const float *Bi,
                         const float *As, const float *Bs, unsigned nl,
                         uint64_t *outR, uint64_t *outI, long *ngemm)
{
    const size_t sK = (size_t)s * K;
    const size_t szA = M * sK, szB = sK * N;
    const int nop = cplx ? 3 : 1;
    const size_t esz = mode >= 3 ? 2 : 4;
    const float *hAp[3] = { Ar, Ai, As }, *hBp[3] = { Br, Bi, Bs };
    const void *dAp[3], *dBp[3];
    /* FP32/TF32: whole float slices on the device.  FP16/BF16: stream the
     * float slices through one staging buffer (OZ1_F32_STAGE_MB, default
     * 512 MB) and keep only the 16-bit copies, which halves the footprint. */
    const size_t stg = (size_t)(getenv("OZ1_F32_STAGE_MB") ? atol(getenv("OZ1_F32_STAGE_MB")) : 512) << 18; /* floats */
    for (int q = 0; q < nop; q++) {
        if (mode >= 3) {
            void *ha = dev_buf(D_HA0 + q, szA * esz), *hb = dev_buf(D_HB0 + q, szB * esz);
            const size_t cap = stg < (szA > szB ? szA : szB) ? stg : (szA > szB ? szA : szB);
            float *ft = (float *)dev_buf(D_FA0, cap * sizeof(float));
            if (!ha || !hb || !ft) return -1;
            for (int ab = 0; ab < 2; ab++) {
                const float *src = ab ? hBp[q] : hAp[q];
                const size_t tot = ab ? szB : szA;
                char *dst = (char *)(ab ? hb : ha);
                for (size_t o = 0; o < tot; o += cap) {
                    const size_t n = tot - o < cap ? tot - o : cap;
                    CK(cudaMemcpyAsync(ft, src + o, n * sizeof(float), cudaMemcpyHostToDevice, g_st));
                    if (mode == 3) k_f2h<<<nblk(n), 256, 0, g_st>>>(ft, (__half *)(dst + o * esz), n);
                    else k_f2bf<<<nblk(n), 256, 0, g_st>>>(ft, (__nv_bfloat16 *)(dst + o * esz), n);
                }
            }
            dAp[q] = ha; dBp[q] = hb;
        } else {
            float *fa = (float *)dev_buf(D_FA0 + q, szA * sizeof(float));
            float *fb = (float *)dev_buf(D_FB0 + q, szB * sizeof(float));
            if (!fa || !fb) return -1;
            CK(cudaMemcpyAsync(fa, hAp[q], szA * sizeof(float), cudaMemcpyHostToDevice, g_st));
            CK(cudaMemcpyAsync(fb, hBp[q], szB * sizeof(float), cudaMemcpyHostToDevice, g_st));
            dAp[q] = fa; dBp[q] = fb;
        }
    }
    double capgb = getenv("OZ2_GPU_SCAP_GB") ? atof(getenv("OZ2_GPU_SCAP_GB")) : 8.0;
    size_t Mb = (size_t)(capgb * 1073741824.0 / ((double)D * N * 8.0 * (cplx ? 2 : 1)));
    if (Mb < 32) Mb = 32;
    if (Mb > M) Mb = M;
    /* float planes per fold: OZ1_F32_NC (default 16) */
    int NC = getenv("OZ1_F32_NC") ? atoi(getenv("OZ1_F32_NC")) : 16;
    if (NC < 1) NC = 1;
    long long *dS  = (long long *)dev_buf(D_S, (size_t)D * Mb * N * sizeof(long long));
    long long *dS2 = cplx ? (long long *)dev_buf(D_S2, (size_t)D * Mb * N * sizeof(long long)) : NULL;
    float *dT = (float *)dev_buf(D_FT, (size_t)nop * NC * Mb * N * sizeof(float));
    unsigned long long *dO  = (unsigned long long *)dev_buf(D_OUT, Mb * N * (nl + 1) * sizeof(unsigned long long));
    unsigned long long *dO2 = cplx ? (unsigned long long *)dev_buf(D_OUT2, Mb * N * (nl + 1) * sizeof(unsigned long long)) : NULL;
    if (!dS || !dT || !dO || (cplx && (!dS2 || !dO2))) return -1;
    if (mode != 1) cublasSetMathMode(g_h, CUBLAS_DEFAULT_MATH);
    int rc = 0;
    long ng = 0;
    for (size_t r0 = 0; r0 < M && !rc; r0 += Mb) {
        const size_t mb = (r0 + Mb <= M) ? Mb : M - r0, n = mb * N, sstr = Mb * N;
        const size_t pstr = n, qstr = (size_t)NC * n;
        for (int d = 0; d < D && !rc; d++) {
            int ilo = d - (s - 1) > 0 ? d - (s - 1) : 0, ihi = d < s - 1 ? d : s - 1;
            const size_t len = (size_t)(ihi - ilo + 1) * K;
            const size_t a0 = r0 * sK + (size_t)ilo * K, b0 = (size_t)(s - 1 - d + ilo) * K * N;
            const size_t nchunk = (len + Kc - 1) / Kc;
            for (size_t c0 = 0; c0 < nchunk && !rc; c0 += (size_t)NC) {
                size_t c1 = c0 + (size_t)NC < nchunk ? c0 + (size_t)NC : nchunk;
                /* full chunks c0..cf-1 batched, the last one (maybe short) alone */
                size_t cf = c1;
                if (c1 == nchunk && len % Kc) cf = c1 - 1;
                for (int q = 0; q < nop && !rc; q++) {
                    float *Tq = dT + (size_t)q * qstr;
                    if (cf > c0) {
                        rc = gemm32_rm(mode, mb, N, Kc, (int)(cf - c0),
                                       (const char *)dAp[q] + (a0 + c0 * Kc) * esz, sK,
                                       (const char *)dBp[q] + (b0 + c0 * Kc * N) * esz, N, Tq, pstr);
                        ng++;
                    }
                    if (cf < c1 && !rc) {
                        rc = gemm32_rm(mode, mb, N, len - cf * Kc, 1,
                                       (const char *)dAp[q] + (a0 + cf * Kc) * esz, sK,
                                       (const char *)dBp[q] + (b0 + cf * Kc * N) * esz, N,
                                       Tq + (cf - c0) * pstr, pstr);
                        ng++;
                    }
                }
                if (rc) break;
                const int first = (c0 == 0), nc = (int)(c1 - c0);
                if (!cplx) k_accf<<<nblk(n), 256, 0, g_st>>>(dT, pstr, nc, dS + (size_t)d * sstr, n, first);
                else k_acc3f<<<nblk(n), 256, 0, g_st>>>(dT, pstr, qstr, nc, dS + (size_t)d * sstr,
                                                         dS2 + (size_t)d * sstr, n, first);
            }
        }
        if (rc) break;
        k_combine<<<nblk(n), 256, 0, g_st>>>(dS, sstr, n, D, w, nl, dO);
        if (cplx) k_combine<<<nblk(n), 256, 0, g_st>>>(dS2, sstr, n, D, w, nl, dO2);
        if (cudaGetLastError() != cudaSuccess) { rc = -1; break; }
        if (cudaMemcpyAsync(outR + r0 * N * (nl + 1), dO, n * (nl + 1) * 8, cudaMemcpyDeviceToHost, g_st) != cudaSuccess) { rc = -1; break; }
        if (cplx && cudaMemcpyAsync(outI + r0 * N * (nl + 1), dO2, n * (nl + 1) * 8, cudaMemcpyDeviceToHost, g_st) != cudaSuccess) { rc = -1; break; }
    }
    if (mode != 1) cublasSetMathMode(g_h, CUBLAS_PEDANTIC_MATH);
    if (cudaStreamSynchronize(g_st) != cudaSuccess) rc = -1;
    if (ngemm) *ngemm = ng;
    return rc;
}

extern "C" int oz1_gpu_gemm32(int cplx, int mode, size_t M, size_t N, size_t K, int s, int w, int D,
                              size_t Kc, const float *Ar, const float *Br,
                              const float *Ai, const float *Bi, const float *As, const float *Bs,
                              unsigned nl, uint64_t *outR, uint64_t *outI, double *t_gemm, long *ngemm)
{
    pthread_mutex_lock(&g_lock);
    int rc = -1;
    double t0 = wt();
    if (init_locked() == 1)
        rc = oz1_32_locked(cplx, mode, M, N, K, s, w, D, Kc, Ar, Br, Ai, Bi, As, Bs, nl, outR, outI, ngemm);
    if (t_gemm) *t_gemm += wt() - t0;
    if (getenv("OZ2_GPU_TRACE")) fprintf(stderr, "gpu oz1/f32 mode=%d %c M=%zu N=%zu K=%zu s=%d w=%d D=%d Kc=%zu rc=%d %.4fs\n", mode, cplx ? 'z' : 'r', M, N, K, s, w, D, Kc, rc, wt() - t0);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* ===================================================== full Ozaki-II GEMM */
#define CRT_N32MAX 256     /* slice kernel: p up to ~8000 bits per CRT */
#define CRT_LMAX   640
#define CRTF_N32MAX 1024   /* single-pass kernel: P up to ~32 kbit (complex Lotkin p=12544) */
#define CRTF_LMAX   1280

/* centred residue of rows x cols digit matrix ([r][d][c]) mod m */
__device__ __forceinline__ int res_one(const unsigned short *dig, const unsigned char *sgn,
                                       size_t r, size_t c, size_t cols, unsigned nd,
                                       const unsigned *pw, long long m, double dinv,
                                       unsigned ndr = 0, unsigned doff = 0)
{
    if (!ndr) ndr = nd;
    const unsigned short *p = dig + r * (size_t)ndr * cols + (size_t)doff * cols + c;
    unsigned long long acc = 0;
    for (unsigned d = 0; d < nd; d++) acc += (unsigned long long)p[(size_t)d * cols] * pw[d];
    long long q = (long long)((double)acc * dinv);
    long long v = (long long)acc - q * m;
    v -= (v >= m) ? m : 0; v -= (v >= m) ? m : 0;
    v += (v < 0) ? m : 0;  v += (v < 0) ? m : 0;
    if (sgn[r * cols + c] && v) v = m - v;
    return (int)((v > (m >> 1)) ? v - m : v);
}
__device__ __forceinline__ int zred_c(long long v, long long m, double dinv)
{
    long long q = (long long)((double)v * dinv);
    long long r = v - q * m;
    r -= (r >= m) ? m : 0; r -= (r >= m) ? m : 0;
    r += (r < 0) ? m : 0;  r += (r < 0) ? m : 0;
    return (int)((r > (m >> 1)) ? r - m : r);
}
/* mode 0 real; 1 = 2M (o0 = r + j i, o1 = r - j i); 2 = 3M (r, i, r+i) */
__global__ void k_res(const unsigned short *dR, const unsigned char *sR,
                      const unsigned short *dI, const unsigned char *sI,
                      size_t rows, size_t cols, unsigned nd, const unsigned *pw,
                      long long m, int mode, long long jr, double *o0, double *o1, double *o2)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    size_t r = e / cols, c = e % cols;
    const double dinv = 1.0 / (double)m;
    int rr = res_one(dR, sR, r, c, cols, nd, pw, m, dinv);
    if (mode == 0) { o0[e] = (double)rr; return; }
    int ri = res_one(dI, sI, r, c, cols, nd, pw, m, dinv);
    if (mode == 1) {
        long long ja = jr * (long long)ri;
        o0[e] = (double)zred_c((long long)rr + ja, m, dinv);
        o1[e] = (double)zred_c((long long)rr - ja, m, dinv);
    } else {
        int sm = rr + ri, half = (int)(m >> 1);
        sm -= (sm > half) ? (int)m : 0; sm += (sm < -half) ? (int)m : 0;
        o0[e] = (double)rr; o1[e] = (double)ri; o2[e] = (double)sm;
    }
}

/* ---- residues on the tensor cores: for every row r,
 *   Y_r (cols x 2lb) = X_r (cols x nd) * PW2 (nd x 2lb),  PW2 = 16-bit halves of pw,
 * every product < 2^32 and every sum < nd 2^32 < 2^53: exact. */
__global__ void k_u16d(const unsigned short *in, size_t n, double *out)
{
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) out[i] = (double)in[i];
}
__global__ void k_pw2(const unsigned *pw, int nd, int L, double *out)
{
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (t >= (size_t)nd * 2 * L) return;
    size_t d = t % nd, col = t / nd, l = col >> 1;
    unsigned v = pw[l * nd + d];
    out[t] = (double)((col & 1) ? (v >> 16) : (v & 0xFFFFu));
}
__device__ __forceinline__ int res_y(const double *Y, const unsigned char *sgn, size_t r, size_t c,
                                     size_t cols, int lb, int li, long long m)
{
    size_t idx = r * cols * 2 * (size_t)lb + c + (size_t)(2 * li) * cols;
    unsigned long long acc = (unsigned long long)Y[idx] + ((unsigned long long)Y[idx + cols] << 16);
    long long v = (long long)(acc % (unsigned long long)m);
    if (sgn[r * cols + c] && v) v = m - v;
    return (int)((v > (m >> 1)) ? v - m : v);
}
__global__ void k_res2(const double *YR, const unsigned char *sR, const double *YI, const unsigned char *sI,
                       size_t rows, size_t cols, int lb, int li,
                       long long m, int mode, long long jr, double *o0, double *o1, double *o2)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    size_t r = e / cols, c = e % cols;
    const double dinv = 1.0 / (double)m;
    int rr = res_y(YR, sR, r, c, cols, lb, li, m);
    if (mode == 0) { o0[e] = (double)rr; return; }
    int ri = res_y(YI, sI, r, c, cols, lb, li, m);
    if (mode == 1) {
        long long ja = jr * (long long)ri;
        o0[e] = (double)zred_c((long long)rr + ja, m, dinv);
        o1[e] = (double)zred_c((long long)rr - ja, m, dinv);
    } else {
        int sm = rr + ri, half = (int)(m >> 1);
        sm -= (sm > half) ? (int)m : 0; sm += (sm < -half) ? (int)m : 0;
        o0[e] = (double)rr; o1[e] = (double)ri; o2[e] = (double)sm;
    }
}
static int res_gemm(const double *X, size_t rows, size_t cols, int nd, const double *PW2, int l0, int lb, double *Y)
{
    const double one = 1.0, zero = 0.0;
    CB(cublasDgemmStridedBatched(g_h, CUBLAS_OP_N, CUBLAS_OP_N, (int)cols, 2 * lb, nd, &one,
                                 X, (int)cols, (long long)nd * (long long)cols,
                                 PW2 + (size_t)2 * l0 * nd, nd, 0,
                                 &zero, Y, (int)cols, (long long)cols * 2 * lb, (int)rows));
    return 0;
}

/* S (n32+1 words, S < L P) -> x = S - alpha P reduced into (-P/2, P/2] */
__device__ __forceinline__ void crt_tail(unsigned *S, unsigned long long alpha, int n32,
                                         const unsigned *P32, const unsigned *Ph32,
                                         signed char *sgo, unsigned long long *xo, int np)
{
    if (alpha) {
        long long br = 0; unsigned long long mc = 0;
        for (int k = 0; k <= n32; k++) {
            unsigned long long pk = (k < n32) ? P32[k] : 0;
            unsigned long long prod = alpha * pk + mc;
            mc = prod >> 32;
            long long d = (long long)S[k] - (long long)(unsigned)prod - br;
            br = d < 0; S[k] = (unsigned)(d + (br ? (1LL << 32) : 0));
        }
    }
    for (int it = 0; it < 4; it++) {
        int ge = S[n32] != 0;
        if (!ge) {
            ge = 1;
            for (int k = n32 - 1; k >= 0; k--)
                if (S[k] != P32[k]) { ge = S[k] > P32[k]; break; }
        }
        if (!ge) break;
        long long br = 0;
        for (int k = 0; k <= n32; k++) {
            long long d = (long long)S[k] - (long long)(k < n32 ? P32[k] : 0) - br;
            br = d < 0; S[k] = (unsigned)(d + (br ? (1LL << 32) : 0));
        }
    }
    /* Ph32 = floor(P/2)+1: negative iff S >= Ph32 (as in oz2_crt.c) */
    int gt = 1;
    for (int k = n32 - 1; k >= 0; k--)
        if (S[k] != Ph32[k]) { gt = S[k] > Ph32[k]; break; }
    if (gt) {
        long long br = 0;
        for (int k = 0; k < n32; k++) {
            long long d = (long long)P32[k] - (long long)S[k] - br;
            br = d < 0; S[k] = (unsigned)(d + (br ? (1LL << 32) : 0));
        }
    }
    *sgo = gt ? -1 : 1;
    for (int i = 0; i < np; i++)
        xo[i] = (unsigned long long)S[2 * i] | ((unsigned long long)S[2 * i + 1] << 32);
}

/* direct CRT, one element per thread (the scalar algorithm of oz2_crt.c) */
__global__ void k_crt(const unsigned *res, size_t n, int L, int n32,
                      const unsigned *mm, const unsigned *uinv, const unsigned *Mi32,
                      const unsigned *P32, const unsigned *Ph32,
                      unsigned long long *x, signed char *sg, int np)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned v[CRTF_LMAX];
    unsigned S[CRTF_N32MAX + 1];
    double frac = 0.0;
    const unsigned *rp = res + (e / BS) * (size_t)L * BS + (e % BS);
    for (int l = 0; l < L; l++) {
        unsigned long long m = mm[l];
        unsigned long long pr = (unsigned long long)rp[(size_t)l * BS] * uinv[l];
        unsigned vv = (unsigned)(pr % m);
        v[l] = vv;
        frac += (double)vv / (double)m;
    }
    /* S = sum_l v_l Mi_l, word by word with a 128-bit column accumulator */
    unsigned __int128 carry = 0;
    for (int k = 0; k < n32; k++) {
        unsigned __int128 acc = carry;
        for (int l = 0; l < L; l++)
            acc += (unsigned long long)v[l] * Mi32[(size_t)l * n32 + k];
        S[k] = (unsigned)acc;
        carry = acc >> 32;
    }
    S[n32] = (unsigned)carry;          /* S < L P, top word small */
    double a = floor(frac);
    unsigned long long alpha = (a >= 1.0) ? (unsigned long long)(a - 1.0) : 0;
    crt_tail(S, alpha, n32, P32, Ph32, sg + e, x + e * (size_t)np, np);
}


/* ---- CRT with the big sum on the tensor cores:
 *   S = sum_l v_l Mi_l  =  V (E x L) * Mi16 (L x 2 n32)  with 16-bit pieces,
 * every product < 2^32 and every sum < L 2^32 < 2^53, so DGEMM is exact. */
__global__ void k_crt_v(const unsigned *res, size_t e0, size_t ne, int L,
                        const unsigned *mm, const unsigned *uinv, double *V, unsigned *al)
{
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= ne) return;
    size_t e = e0 + i;
    const unsigned *rp = res + (e / BS) * (size_t)L * BS + (e % BS);
    double frac = 0.0;
    for (int l = 0; l < L; l++) {
        unsigned long long m = mm[l];
        unsigned vv = (unsigned)(((unsigned long long)rp[(size_t)l * BS] * uinv[l]) % m);
        frac += (double)vv / (double)m;
        V[i + (size_t)l * 2 * ne] = (double)(vv & 0xFFFFu);
        V[ne + i + (size_t)l * 2 * ne] = (double)(vv >> 16);
    }
    double a = floor(frac);
    al[i] = (a >= 1.0) ? (unsigned)(a - 1.0) : 0u;
}
__global__ void k_mi16(const unsigned *Mi32, int L, int n32, double *out)
{
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (t >= (size_t)L * 2 * n32) return;
    size_t l = t % L, h = t / L;
    out[t] = (double)((Mi32[l * n32 + h / 2] >> (16 * (h & 1))) & 0xFFFFu);
}
__global__ void k_crt_fin(const double *C, size_t e0, size_t ne, int n32, const unsigned *al,
                          const unsigned *P32, const unsigned *Ph32,
                          unsigned long long *x, signed char *sg, int np)
{
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= ne) return;
    unsigned S[CRTF_N32MAX + 1];
    const size_t ld = 2 * ne;
    unsigned long long acc = 0;
    unsigned h0 = 0;
    for (int t = 0; t <= 2 * n32; t++) {
        if (t < 2 * n32) acc += (unsigned long long)C[i + (size_t)t * ld];
        if (t > 0) acc += (unsigned long long)C[ne + i + (size_t)(t - 1) * ld];
        unsigned h = (unsigned)(acc & 0xFFFFu); acc >>= 16;
        if (t & 1) S[t >> 1] = h0 | (h << 16); else h0 = h;
    }
    S[n32] = h0 | (unsigned)(acc << 16);
    size_t e = e0 + i;
    crt_tail(S, al[i], n32, P32, Ph32, sg + e, x + e * (size_t)np, np);
}
static int crt_gemm(const unsigned *dR, size_t MN, int L, int n32, const unsigned *d_m, const unsigned *d_ui,
                    const unsigned *d_Mi, const unsigned *d_P, const unsigned *d_Ph,
                    unsigned long long *dX, signed char *dS, int np)
{
    double *mi16 = (double *)dev_buf(D_MI16, (size_t)L * 2 * n32 * 8);
    if (!mi16) return -1;
    k_mi16<<<nblk((size_t)L * 2 * n32), 256, 0, g_st>>>(d_Mi, L, n32, mi16);
    const char *eb = getenv("OZ2_GPU_CRT_MB");
    size_t budget = (size_t)(eb ? atof(eb) : 2048.0) * 1048576.0;
    size_t per = (size_t)2 * L * 8 + (size_t)4 * n32 * 8 + 4;
    size_t ne = budget / per; if (ne < 256) ne = 256;
    ne = (ne + 31) & ~(size_t)31; if (ne > MN) ne = MN;
    double *V = (double *)dev_buf(D_V, 2 * ne * (size_t)L * 8);
    double *C = (double *)dev_buf(D_CC, 2 * ne * 2 * (size_t)n32 * 8);
    unsigned *al = (unsigned *)dev_buf(D_AL, ne * 4);
    if (!V || !C || !al) return -1;
    const double one = 1.0, zero = 0.0;
    for (size_t e0 = 0; e0 < MN; e0 += ne) {
        size_t nc = (MN - e0 < ne) ? MN - e0 : ne;
        /* the chunk keeps the stride ne: V is (2nc rows used of 2ne) -> use ld = 2nc */
        k_crt_v<<<nblk(nc), 256, 0, g_st>>>(dR, e0, nc, L, d_m, d_ui, V, al);
        if (cublasDgemm(g_h, CUBLAS_OP_N, CUBLAS_OP_N, (int)(2 * nc), 2 * n32, L, &one,
                        V, (int)(2 * nc), mi16, L, &zero, C, (int)(2 * nc)) != CUBLAS_STATUS_SUCCESS) return -1;
        k_crt_fin<<<(unsigned)((nc + 127) / 128), 128, 0, g_st>>>(C, e0, nc, n32, al, d_P, d_Ph, dX, dS, np);
        CK(cudaGetLastError());
    }
    return 0;
}

static int full_locked(int cplx, const oz2g_crt *cr, const oz2g_mod *mods, const unsigned *jr,
                       size_t M, size_t N, size_t K, const oz2g_dig *A, const oz2g_dig *B,
                       uint64_t **xr, int8_t **sr, uint64_t **xi, int8_t **si)
{
    const int L = cr->L, nd = cr->nd, n32 = cr->n32, np = cr->np;
    if (n32 > CRTF_N32MAX || L > CRTF_LMAX || 2 * np > n32) return 1;
    const size_t MN = M * N, ntile = (MN + BS - 1) / BS, gstride = ntile * (size_t)L * BS;
    const int nop = cplx ? 3 : 1;
    const int nv = cplx ? 2 : 1;
    /* digits */
    unsigned short *dDA[2], *dDB[2]; unsigned char *dSA[2], *dSB[2];
    for (int q = 0; q < nv; q++) {
        dDA[q] = (unsigned short *)dev_buf(D_DIG0 + q, M * nd * K * 2);
        dDB[q] = (unsigned short *)dev_buf(D_DIG2 + q, K * nd * N * 2);
        dSA[q] = (unsigned char *)dev_buf(D_SG0 + q, M * K);
        dSB[q] = (unsigned char *)dev_buf(D_SG2 + q, K * N);
        if (!dDA[q] || !dDB[q] || !dSA[q] || !dSB[q]) return -1;
        CK(cudaMemcpyAsync(dDA[q], A[q].dig, M * nd * K * 2, cudaMemcpyHostToDevice, g_st));
        CK(cudaMemcpyAsync(dDB[q], B[q].dig, K * nd * N * 2, cudaMemcpyHostToDevice, g_st));
        CK(cudaMemcpyAsync(dSA[q], A[q].sgn, M * K, cudaMemcpyHostToDevice, g_st));
        CK(cudaMemcpyAsync(dSB[q], B[q].sgn, K * N, cudaMemcpyHostToDevice, g_st));
    }
    /* tables: pw [L nd] | m [L] | uinv [L] | Mi32 [L n32] | P32 | Ph32 */
    const size_t ntab = (size_t)L * nd + 2 * (size_t)L + (size_t)L * n32 + 2 * (size_t)n32;
    unsigned *htab = (unsigned *)pinned_locked(20, ntab * 4);
    unsigned *dtab = (unsigned *)dev_buf(D_TAB, ntab * 4);
    if (!htab || !dtab) return -1;
    {
        unsigned *p = htab;
        memcpy(p, cr->pw, (size_t)L * nd * 4); p += (size_t)L * nd;
        memcpy(p, cr->m, (size_t)L * 4); p += L;
        memcpy(p, cr->uinv, (size_t)L * 4); p += L;
        memcpy(p, cr->Mi32, (size_t)L * n32 * 4); p += (size_t)L * n32;
        memcpy(p, cr->P32, (size_t)n32 * 4); p += n32;
        memcpy(p, cr->Ph32, (size_t)n32 * 4);
    }
    CK(cudaMemcpyAsync(dtab, htab, ntab * 4, cudaMemcpyHostToDevice, g_st));
    const unsigned *d_pw = dtab, *d_m = dtab + (size_t)L * nd, *d_ui = d_m + L, *d_Mi = d_ui + L,
                   *d_P = d_Mi + (size_t)L * n32, *d_Ph = d_P + n32;
    double *dA = (double *)dev_buf(D_A, (size_t)nop * M * K * 8);
    double *dB = (double *)dev_buf(D_B, (size_t)nop * K * N * 8);
    double *dC = (double *)dev_buf(D_C, (size_t)nop * MN * 8);
    unsigned *dR0 = (unsigned *)dev_buf(D_R0, gstride * 4);
    unsigned *dR1 = cplx ? (unsigned *)dev_buf(D_R1, gstride * 4) : NULL;
    if (!dA || !dB || !dC || !dR0 || (cplx && !dR1)) return -1;
    CK(cudaMemsetAsync(dR0, 0, gstride * 4, g_st));
    if (cplx) CK(cudaMemsetAsync(dR1, 0, gstride * 4, g_st));
    const size_t MK = M * K, KN = K * N;
    /* residues by DGEMM (digits x powers) when the Horner loop would be long */
    const char *rge = getenv("OZ2_GPU_RESGEMM");
    const int use_rg = rge ? atoi(rge) : (nd >= 48 && (size_t)nd * L >= 4096);
    double *XA[2] = {0, 0}, *XB[2] = {0, 0}, *YA[2] = {0, 0}, *YB[2] = {0, 0}, *PW2 = NULL;
    int LB = L;
    if (use_rg) {
        const char *eb = getenv("OZ2_GPU_RES_MB");
        size_t budget = (size_t)(eb ? atof(eb) : 1536.0) * 1048576.0;
        size_t per = (MK + KN) * 2 * 8 * (size_t)nv;
        LB = (int)(budget / per); if (LB < 1) LB = 1; if (LB > L) LB = L;
        PW2 = (double *)dev_buf(D_PW2, (size_t)nd * 2 * L * 8);
        if (!PW2) return -1;
        k_pw2<<<nblk((size_t)nd * 2 * L), 256, 0, g_st>>>(d_pw, nd, L, PW2);
        for (int q = 0; q < nv; q++) {
            XA[q] = (double *)dev_buf(D_XA0 + q, MK * nd * 8);
            XB[q] = (double *)dev_buf(D_XB0 + q, KN * nd * 8);
            YA[q] = (double *)dev_buf(D_YA0 + q, MK * 2 * (size_t)LB * 8);
            YB[q] = (double *)dev_buf(D_YB0 + q, KN * 2 * (size_t)LB * 8);
            if (!XA[q] || !XB[q] || !YA[q] || !YB[q]) return -1;
            k_u16d<<<nblk(MK * nd), 256, 0, g_st>>>(dDA[q], MK * nd, XA[q]);
            k_u16d<<<nblk(KN * nd), 256, 0, g_st>>>(dDB[q], KN * nd, XB[q]);
        }
    }
    for (int l = 0; l < L; l++) {
        const long long m = mods[l].m; const double dinv = 1.0 / (double)m;
        const int mode = !cplx ? 0 : (mods[l].kind == OZ2G_Z2M ? 1 : 2);
        const long long j = cplx ? jr[l] : 0;
        if (use_rg) {
            const int l0 = (l / LB) * LB, lb = (L - l0 < LB) ? L - l0 : LB;
            if (l == l0)
                for (int q = 0; q < nv; q++) {
                    if (res_gemm(XA[q], M, K, nd, PW2, l0, lb, YA[q])) return -1;
                    if (res_gemm(XB[q], K, N, nd, PW2, l0, lb, YB[q])) return -1;
                }
            k_res2<<<nblk(MK), 256, 0, g_st>>>(YA[0], dSA[0], cplx ? YA[1] : NULL, cplx ? dSA[1] : NULL,
                                               M, K, lb, l - l0, m, mode, j, dA, dA + MK, dA + 2 * MK);
            k_res2<<<nblk(KN), 256, 0, g_st>>>(YB[0], dSB[0], cplx ? YB[1] : NULL, cplx ? dSB[1] : NULL,
                                               K, N, lb, l - l0, m, mode, j, dB, dB + KN, dB + 2 * KN);
        } else {
        k_res<<<nblk(MK), 256, 0, g_st>>>(dDA[0], dSA[0], cplx ? dDA[1] : NULL, cplx ? dSA[1] : NULL,
                                          M, K, nd, d_pw + (size_t)l * nd, m, mode, j, dA, dA + MK, dA + 2 * MK);
        k_res<<<nblk(KN), 256, 0, g_st>>>(dDB[0], dSB[0], cplx ? dDB[1] : NULL, cplx ? dSB[1] : NULL,
                                          K, N, nd, d_pw + (size_t)l * nd, m, mode, j, dB, dB + KN, dB + 2 * KN);
        }
        const int ng = mode == 0 ? 1 : (mode == 1 ? 2 : 3);
        for (int q = 0; q < ng; q++)
            if (dgemm_rm(M, N, K, dA + q * MK, K, dB + q * KN, N, 0.0, dC + q * MN, N)) return -1;
        if (mode == 0) k_red1<<<nblk(MN), 256, 0, g_st>>>(dC, MN, L, l, m, dinv, dR0);
        else if (mode == 1) k_red2m<<<nblk(MN), 256, 0, g_st>>>(dC, dC + MN, MN, L, l, m, dinv,
                                                               mods[l].inv2, mods[l].inv2j, dR0, dR1);
        else k_red3m<<<nblk(MN), 256, 0, g_st>>>(dC, dC + MN, dC + 2 * MN, MN, L, l, m, dinv, dR0, dR1);
        CK(cudaGetLastError());
    }
    /* CRT */
    unsigned long long *dXr = (unsigned long long *)dev_buf(D_XR, MN * np * 8);
    signed char *dSr = (signed char *)dev_buf(D_SR, MN);
    unsigned long long *dXi = cplx ? (unsigned long long *)dev_buf(D_XI, MN * np * 8) : NULL;
    signed char *dSi = cplx ? (signed char *)dev_buf(D_SI, MN) : NULL;
    *xr = (uint64_t *)pinned_locked(16, MN * np * 8); *sr = (int8_t *)pinned_locked(17, MN);
    if (cplx) { *xi = (uint64_t *)pinned_locked(18, MN * np * 8); *si = (int8_t *)pinned_locked(19, MN); }
    if (!dXr || !dSr || !*xr || !*sr || (cplx && (!dXi || !dSi || !*xi || !*si))) return -1;
    const int tpb = 128;
    const char *cg = getenv("OZ2_GPU_CRTGEMM");   /* 1 force, 0 off, unset: by size */
    int use_cg = cg ? atoi(cg) : ((size_t)L * n32 >= 4096 && MN >= 4096);
    if (use_cg) {
        if (crt_gemm(dR0, MN, L, n32, d_m, d_ui, d_Mi, d_P, d_Ph, dXr, dSr, np)) return -1;
        if (getenv("OZ2_GPU_CRTCHK")) {
            size_t nb = MN * np;
            unsigned long long *h1 = (unsigned long long *)malloc(nb * 8), *h2 = (unsigned long long *)malloc(nb * 8);
            signed char *s1 = (signed char *)malloc(MN), *s2 = (signed char *)malloc(MN);
            CK(cudaStreamSynchronize(g_st));
            CK(cudaMemcpy(h1, dXr, nb * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s1, dSr, MN, cudaMemcpyDeviceToHost));
            k_crt<<<(unsigned)((MN + tpb - 1) / tpb), tpb, 0, g_st>>>(dR0, MN, L, n32, d_m, d_ui, d_Mi, d_P, d_Ph, dXr, dSr, np);
            CK(cudaStreamSynchronize(g_st));
            CK(cudaMemcpy(h2, dXr, nb * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s2, dSr, MN, cudaMemcpyDeviceToHost));
            size_t bad = 0;
            for (size_t e = 0; e < MN; e++) {
                int d = s1[e] != s2[e];
                for (int w = 0; w < np; w++) d |= h1[e * np + w] != h2[e * np + w];
                if (d && bad++ < 3) { fprintf(stderr, "e=%zu sg %d %d\n", e, s1[e], s2[e]);
                    for (int w = 0; w < np; w++) if (h1[e*np+w] != h2[e*np+w]) fprintf(stderr, "  w%d %016llx %016llx\n", w, h1[e*np+w], h2[e*np+w]); }
            }
            fprintf(stderr, "crtchk: %zu / %zu bad\n", bad, MN);
            free(h1); free(h2); free(s1); free(s2);
        }
        if (cplx && crt_gemm(dR1, MN, L, n32, d_m, d_ui, d_Mi, d_P, d_Ph, dXi, dSi, np)) return -1;
    } else {
    k_crt<<<(unsigned)((MN + tpb - 1) / tpb), tpb, 0, g_st>>>(dR0, MN, L, n32, d_m, d_ui, d_Mi, d_P, d_Ph, dXr, dSr, np);
    if (cplx) k_crt<<<(unsigned)((MN + tpb - 1) / tpb), tpb, 0, g_st>>>(dR1, MN, L, n32, d_m, d_ui, d_Mi, d_P, d_Ph, dXi, dSi, np);
    }
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(*xr, dXr, MN * np * 8, cudaMemcpyDeviceToHost, g_st));
    CK(cudaMemcpyAsync(*sr, dSr, MN, cudaMemcpyDeviceToHost, g_st));
    if (cplx) {
        CK(cudaMemcpyAsync(*xi, dXi, MN * np * 8, cudaMemcpyDeviceToHost, g_st));
        CK(cudaMemcpyAsync(*si, dSi, MN, cudaMemcpyDeviceToHost, g_st));
    }
    CK(cudaStreamSynchronize(g_st));
    return 0;
}

extern "C" int oz2_gpu_gemm_full(int cplx, const oz2g_crt *cr, const oz2g_mod *mods, const uint32_t *jr,
                                 size_t M, size_t N, size_t K, const oz2g_dig *A, const oz2g_dig *B,
                                 uint64_t **xr, int8_t **sr, uint64_t **xi, int8_t **si, double *t_gemm)
{
    pthread_mutex_lock(&g_lock);
    int rc = -1;
    double t0 = wt();
    if (init_locked() == 1) rc = full_locked(cplx, cr, mods, jr, M, N, K, A, B, xr, sr, xi, si);
    if (t_gemm) *t_gemm += wt() - t0;
    if (getenv("OZ2_GPU_TRACE")) fprintf(stderr, "gpu full %c M=%zu N=%zu K=%zu L=%d rc=%d %.4fs\n", cplx ? 'z' : 'r', M, N, K, cr->L, rc, wt() - t0);
    pthread_mutex_unlock(&g_lock);
    return rc;
}

/* ============================================ sliced Ozaki-II on the device */
#define ACC_MAX 1280       /* 32-bit words of the wide accumulator (~40 kbit) */

/* slice t of every element: digits [t wd, t wd + ndc) (cf. residue_dense_*_slices) */
__global__ void k_res_slice(const unsigned short *dig, const unsigned char *sgn, size_t rows, size_t cols,
                            unsigned nd, unsigned wd, int ns, const unsigned *pw, long long m, double *out)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= rows * cols) return;
    size_t r = e / cols, c = e % cols;
    const double dinv = 1.0 / (double)m;
    for (int t = 0; t < ns; t++) {
        unsigned d0 = (unsigned)t * wd;
        unsigned ndc = (d0 >= nd) ? 0 : ((d0 + wd <= nd) ? wd : nd - d0);
        out[(size_t)t * rows * cols + e] = ndc ? (double)res_one(dig, sgn, r, c, cols, ndc, pw, m, dinv, nd, d0) : 0.0;
    }
}

/* per-group CRT, then  sum_g sign_g |x_g| 2^(w g)  in a two's-complement
 * accumulator of nacc words; output |sum| as nw 64-bit limbs + sign */
__global__ void k_crt_slice(const unsigned *res, size_t gstride, int ng, unsigned w,
                            size_t n, int L, int n32,
                            const unsigned *mm, const unsigned *uinv, const unsigned *Mi32,
                            const unsigned *P32, const unsigned *Ph32,
                            int nw, unsigned long long *x, signed char *sg)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned v[CRT_LMAX];
    unsigned S[CRT_N32MAX + 1];
    unsigned A[ACC_MAX];
    const int nacc = 2 * nw;
    for (int k = 0; k < nacc; k++) A[k] = 0;
    for (int gi = 0; gi < ng; gi++) {
        const unsigned *rp = res + (size_t)gi * gstride + (e / BS) * (size_t)L * BS + (e % BS);
        double frac = 0.0;
        for (int l = 0; l < L; l++) {
            unsigned long long m = mm[l];
            unsigned vv = (unsigned)(((unsigned long long)rp[(size_t)l * BS] * uinv[l]) % m);
            v[l] = vv; frac += (double)vv / (double)m;
        }
        unsigned __int128 carry = 0;
        for (int k = 0; k < n32; k++) {
            unsigned __int128 acc = carry;
            for (int l = 0; l < L; l++) acc += (unsigned long long)v[l] * Mi32[(size_t)l * n32 + k];
            S[k] = (unsigned)acc; carry = acc >> 32;
        }
        S[n32] = (unsigned)carry;
        double a = floor(frac);
        unsigned long long alpha = (a >= 1.0) ? (unsigned long long)(a - 1.0) : 0;
        if (alpha) {
            long long br = 0; unsigned long long mc = 0;
            for (int k = 0; k <= n32; k++) {
                unsigned long long prod = alpha * (unsigned long long)(k < n32 ? P32[k] : 0) + mc;
                mc = prod >> 32;
                long long d = (long long)S[k] - (long long)(unsigned)prod - br;
                br = d < 0; S[k] = (unsigned)(d + (br ? (1LL << 32) : 0));
            }
        }
        for (int it = 0; it < 4; it++) {
            int ge = S[n32] != 0;
            if (!ge) { ge = 1; for (int k = n32 - 1; k >= 0; k--) if (S[k] != P32[k]) { ge = S[k] > P32[k]; break; } }
            if (!ge) break;
            long long br = 0;
            for (int k = 0; k <= n32; k++) {
                long long d = (long long)S[k] - (long long)(k < n32 ? P32[k] : 0) - br;
                br = d < 0; S[k] = (unsigned)(d + (br ? (1LL << 32) : 0));
            }
        }
        int neg = 1;
        for (int k = n32 - 1; k >= 0; k--) if (S[k] != Ph32[k]) { neg = S[k] > Ph32[k]; break; }
        if (neg) {
            long long br = 0;
            for (int k = 0; k < n32; k++) {
                long long d = (long long)P32[k] - (long long)S[k] - br;
                br = d < 0; S[k] = (unsigned)(d + (br ? (1LL << 32) : 0));
            }
        }
        S[n32] = 0;
        /* A += (-1)^neg * S * 2^(w gi) */
        const unsigned sh = w * (unsigned)gi, wo = sh >> 5, bo = sh & 31;
        unsigned long long cy = 0;       /* carry (add) or borrow (sub) */
        int k = 0;
        for (; k <= n32 && (int)wo + k < nacc; k++) {
            unsigned lo = S[k] << bo;
            unsigned hi = (bo && k > 0) ? (S[k - 1] >> (32 - bo)) : 0;
            unsigned long long piece = (unsigned long long)(lo | hi);
            unsigned long long cur = A[wo + k];
            if (!neg) { unsigned long long t = cur + piece + cy; A[wo + k] = (unsigned)t; cy = t >> 32; }
            else { long long t = (long long)cur - (long long)piece - (long long)cy; cy = t < 0; A[wo + k] = (unsigned)(t + (cy ? (1LL << 32) : 0)); }
        }
        if (bo && (int)wo + k < nacc) {   /* spill of the top word */
            unsigned long long piece = S[n32] >> (32 - bo);
            unsigned long long cur = A[wo + k];
            if (!neg) { unsigned long long t = cur + piece + cy; A[wo + k] = (unsigned)t; cy = t >> 32; }
            else { long long t = (long long)cur - (long long)piece - (long long)cy; cy = t < 0; A[wo + k] = (unsigned)(t + (cy ? (1LL << 32) : 0)); }
            k++;
        }
        for (; cy && (int)wo + k < nacc; k++) {
            if (!neg) { unsigned long long t = (unsigned long long)A[wo + k] + cy; A[wo + k] = (unsigned)t; cy = t >> 32; }
            else { long long t = (long long)A[wo + k] - (long long)cy; cy = t < 0; A[wo + k] = (unsigned)(t + (cy ? (1LL << 32) : 0)); }
        }
    }
    int sneg = (A[nacc - 1] >> 31) & 1;
    if (sneg) {   /* two's complement negate */
        unsigned long long cy = 1;
        for (int k = 0; k < nacc; k++) { unsigned long long t = (unsigned long long)(~A[k]) + cy; A[k] = (unsigned)t; cy = t >> 32; }
    }
    sg[e] = sneg ? -1 : 1;
    unsigned long long *xo = x + e * (size_t)nw;
    for (int i = 0; i < nw; i++) xo[i] = (unsigned long long)A[2 * i] | ((unsigned long long)A[2 * i + 1] << 32);
}

/* ---- Toom-ns on the device (cf. src/oz2_slice.c): evaluate the ns slices
 * of A and B at q = 0..2ns-2 mod m (centred), multiply pointwise (one
 * batched DGEMM), interpolate the retained groups with V^{-1} mod m.  The
 * exactness bound K (m/2)^2 <= 2^53 of the schoolbook form is unchanged. */
__global__ void k_toom_eval(const double *X, int ns, int npt, size_t cnt,
                            const long long *pwq, long long m, double *E)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= cnt) return;
    long long x[32];
    for (int t = 0; t < ns; t++) x[t] = (long long)X[(size_t)t * cnt + e];
    for (int q = 0; q < npt; q++) {
        const long long *pq = pwq + (size_t)q * ns;
        long long a = 0;
        for (int t = 0; t < ns; t++) a = (a + x[t] * pq[t]) % m;
        if (a < 0) a += m;
        if (a > m / 2) a -= m;
        E[(size_t)q * cnt + e] = (double)a;
    }
}
__global__ void k_toom_interp(const double *PQ, int npt, size_t n, const unsigned long long *Vi,
                              int g0, int ng, int L, int l, long long m, double dinv,
                              unsigned *dR, size_t gstride)
{
    size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (e >= n) return;
    unsigned long long r[64];
    for (int q = 0; q < npt; q++) r[q] = (unsigned long long)zmod_d(PQ[(size_t)q * n + e], m, dinv);
    const size_t ri = ridx(e, L, l);
    for (int gi = 0; gi < ng; gi++) {
        const unsigned long long *vg = Vi + (size_t)(g0 + gi) * npt;
        unsigned long long a = 0;
        for (int q = 0; q < npt; q++) a = (a + vg[q] * r[q]) % (unsigned long long)m;
        dR[(size_t)gi * gstride + ri] = (unsigned)a;
    }
}
static unsigned long long h_powmod(unsigned long long a, unsigned long long e, unsigned long long m)
{
    unsigned long long r = 1 % m; a %= m;
    while (e) { if (e & 1) r = r * a % m; a = a * a % m; e >>= 1; }
    return r;
}
/* inverse Vandermonde V[q][g] = q^g mod m, Vi[g][q]; 0 on success */
static int h_vander_inv(int npt, unsigned long long m, unsigned long long *Vi)
{
    const int W2 = 2 * npt;
    unsigned long long *W = (unsigned long long *)malloc((size_t)npt * W2 * sizeof(unsigned long long));
    if (!W) return -1;
    for (int q = 0; q < npt; q++)
        for (int g = 0; g < W2; g++)
            W[(size_t)q * W2 + g] = g < npt ? h_powmod((unsigned long long)q, (unsigned long long)g, m) : (unsigned long long)(g - npt == q);
    for (int c = 0; c < npt; c++) {
        int pr = c;
        while (pr < npt && W[(size_t)pr * W2 + c] == 0) pr++;
        if (pr == npt) { free(W); return -1; }
        if (pr != c) for (int g = 0; g < W2; g++) { unsigned long long t = W[(size_t)c * W2 + g]; W[(size_t)c * W2 + g] = W[(size_t)pr * W2 + g]; W[(size_t)pr * W2 + g] = t; }
        unsigned long long iv = h_powmod(W[(size_t)c * W2 + c], m - 2, m);
        for (int g = 0; g < W2; g++) W[(size_t)c * W2 + g] = W[(size_t)c * W2 + g] * iv % m;
        for (int r = 0; r < npt; r++) {
            if (r == c) continue;
            unsigned long long f = W[(size_t)r * W2 + c];
            if (!f) continue;
            for (int g = 0; g < W2; g++) W[(size_t)r * W2 + g] = (W[(size_t)r * W2 + g] + m - f * W[(size_t)c * W2 + g] % m) % m;
        }
    }
    for (int g = 0; g < npt; g++) for (int q = 0; q < npt; q++) Vi[(size_t)g * npt + q] = W[(size_t)g * W2 + npt + q];
    free(W);
    return 0;
}

static int slice_full_locked(const oz2g_crt *cr, unsigned wd, int ns, int g0, int ng, unsigned w, int nw,
                             size_t M, size_t N, size_t K, const oz2g_dig *A, const oz2g_dig *B,
                             uint64_t **x, int8_t **sg)
{
    const int L = cr->L, nd = cr->nd, n32 = cr->n32;
    if (n32 > CRT_N32MAX || L > CRT_LMAX || 2 * nw > ACC_MAX) return 1;
    const size_t MN = M * N, ntile = (MN + BS - 1) / BS, gstride = ntile * (size_t)L * BS;
    unsigned short *dDA = (unsigned short *)dev_buf(D_DIG0, M * nd * K * 2);
    unsigned short *dDB = (unsigned short *)dev_buf(D_DIG2, K * nd * N * 2);
    unsigned char *dSA = (unsigned char *)dev_buf(D_SG0, M * K), *dSB = (unsigned char *)dev_buf(D_SG2, K * N);
    if (!dDA || !dDB || !dSA || !dSB) return -1;
    CK(cudaMemcpyAsync(dDA, A->dig, M * nd * K * 2, cudaMemcpyHostToDevice, g_st));
    CK(cudaMemcpyAsync(dDB, B->dig, K * nd * N * 2, cudaMemcpyHostToDevice, g_st));
    CK(cudaMemcpyAsync(dSA, A->sgn, M * K, cudaMemcpyHostToDevice, g_st));
    CK(cudaMemcpyAsync(dSB, B->sgn, K * N, cudaMemcpyHostToDevice, g_st));
    const size_t ntab = (size_t)L * nd + 2 * (size_t)L + (size_t)L * n32 + 2 * (size_t)n32;
    unsigned *htab = (unsigned *)pinned_locked(20, ntab * 4);
    unsigned *dtab = (unsigned *)dev_buf(D_TAB, ntab * 4);
    if (!htab || !dtab) return -1;
    {
        unsigned *p = htab;
        memcpy(p, cr->pw, (size_t)L * nd * 4); p += (size_t)L * nd;
        memcpy(p, cr->m, (size_t)L * 4); p += L;
        memcpy(p, cr->uinv, (size_t)L * 4); p += L;
        memcpy(p, cr->Mi32, (size_t)L * n32 * 4); p += (size_t)L * n32;
        memcpy(p, cr->P32, (size_t)n32 * 4); p += n32;
        memcpy(p, cr->Ph32, (size_t)n32 * 4);
    }
    CK(cudaMemcpyAsync(dtab, htab, ntab * 4, cudaMemcpyHostToDevice, g_st));
    const unsigned *d_pw = dtab, *d_m = dtab + (size_t)L * nd, *d_ui = d_m + L, *d_Mi = d_ui + L,
                   *d_P = d_Mi + (size_t)L * n32, *d_Ph = d_P + n32;
    double *dA = (double *)dev_buf(D_A, (size_t)ns * M * K * 8);
    double *dB = (double *)dev_buf(D_B, (size_t)ns * K * N * 8);
    double *dC = (double *)dev_buf(D_C, MN * 8);
    unsigned *dR = (unsigned *)dev_buf(D_R0, (size_t)ng * gstride * 4);
    if (!dA || !dB || !dC || !dR) return -1;
    CK(cudaMemsetAsync(dR, 0, (size_t)ng * gstride * 4, g_st));
    /* Toom-ns when it issues fewer products than the schoolbook window
     * (OZ2_GPU_TOOM=0 restores the schoolbook; OZ2_GPU_TOOM_KMIN) */
    const int npt = 2 * ns - 1;
    int nschool = 0;
    for (int g = g0; g < g0 + ng; g++) for (int ta = 0; ta < ns; ta++) if (g - ta >= 0 && g - ta < ns) nschool++;
    const size_t tkmin = getenv("OZ2_GPU_TOOM_KMIN") ? (size_t)atol(getenv("OZ2_GPU_TOOM_KMIN")) : 0;
    int use_toom = npt < nschool && ns <= 32 && K >= tkmin;
    { const char *e = getenv("OZ2_GPU_TOOM"); if (e) use_toom = use_toom && atoi(e) != 0; }
    if (use_toom) {
        const size_t tsz = (size_t)npt * ns + (size_t)npt * npt;
        unsigned long long *ht = (unsigned long long *)pinned_locked(21, (size_t)L * tsz * 8);
        unsigned long long *dt = (unsigned long long *)dev_buf(D_TT, (size_t)L * tsz * 8);
        double *dEA = (double *)dev_buf(D_TA, (size_t)npt * M * K * 8);
        double *dEB = (double *)dev_buf(D_TB, (size_t)npt * K * N * 8);
        double *dPQ = (double *)dev_buf(D_TP, (size_t)npt * MN * 8);
        if (!ht || !dt || !dEA || !dEB || !dPQ) return -1;
        for (int l = 0; l < L; l++) {
            unsigned long long *pq = ht + (size_t)l * tsz, *vi = pq + (size_t)npt * ns;
            const unsigned long long m = cr->m[l];
            for (int q = 0; q < npt; q++) for (int t = 0; t < ns; t++) pq[(size_t)q * ns + t] = h_powmod((unsigned long long)q, (unsigned long long)t, m);
            if (h_vander_inv(npt, m, vi)) return 1;
        }
        CK(cudaMemcpyAsync(dt, ht, (size_t)L * tsz * 8, cudaMemcpyHostToDevice, g_st));
        const double one = 1.0, zero = 0.0;
        for (int l = 0; l < L; l++) {
            const long long m = cr->m[l]; const double dinv = 1.0 / (double)m;
            const long long *pq = (const long long *)(dt + (size_t)l * tsz);
            const unsigned long long *vi = dt + (size_t)l * tsz + (size_t)npt * ns;
            k_res_slice<<<nblk(M * K), 256, 0, g_st>>>(dDA, dSA, M, K, nd, wd, ns, d_pw + (size_t)l * nd, m, dA);
            k_res_slice<<<nblk(K * N), 256, 0, g_st>>>(dDB, dSB, K, N, nd, wd, ns, d_pw + (size_t)l * nd, m, dB);
            k_toom_eval<<<nblk(M * K), 256, 0, g_st>>>(dA, ns, npt, M * K, pq, m, dEA);
            k_toom_eval<<<nblk(K * N), 256, 0, g_st>>>(dB, ns, npt, K * N, pq, m, dEB);
            CB(cublasDgemmStridedBatched(g_h, CUBLAS_OP_N, CUBLAS_OP_N, (int)N, (int)M, (int)K, &one,
                                         dEB, (int)N, (long long)(K * N), dEA, (int)K, (long long)(M * K),
                                         &zero, dPQ, (int)N, (long long)MN, npt));
            k_toom_interp<<<nblk(MN), 256, 0, g_st>>>(dPQ, npt, MN, vi, g0, ng, L, l, m, dinv, dR, gstride);
            CK(cudaGetLastError());
        }
    } else
    for (int l = 0; l < L; l++) {
        const long long m = cr->m[l]; const double dinv = 1.0 / (double)m;
        k_res_slice<<<nblk(M * K), 256, 0, g_st>>>(dDA, dSA, M, K, nd, wd, ns, d_pw + (size_t)l * nd, m, dA);
        k_res_slice<<<nblk(K * N), 256, 0, g_st>>>(dDB, dSB, K, N, nd, wd, ns, d_pw + (size_t)l * nd, m, dB);
        for (int gi = 0; gi < ng; gi++) {
            const int g = g0 + gi; double beta = 0.0;
            for (int ta = 0; ta < ns; ta++) {
                int tb = g - ta;
                if (tb < 0 || tb >= ns) continue;
                if (dgemm_rm(M, N, K, dA + (size_t)ta * M * K, K, dB + (size_t)tb * K * N, N, beta, dC, N)) return -1;
                beta = 1.0;
            }
            if (beta == 0.0) CK(cudaMemsetAsync(dC, 0, MN * 8, g_st));
            k_red1<<<nblk(MN), 256, 0, g_st>>>(dC, MN, L, l, m, dinv, dR + (size_t)gi * gstride);
        }
        CK(cudaGetLastError());
    }
    unsigned long long *dX = (unsigned long long *)dev_buf(D_XR, MN * (size_t)nw * 8);
    signed char *dS = (signed char *)dev_buf(D_SR, MN);
    *x = (uint64_t *)pinned_locked(16, MN * (size_t)nw * 8); *sg = (int8_t *)pinned_locked(17, MN);
    if (!dX || !dS || !*x || !*sg) return -1;
    const int tpb = 64;
    k_crt_slice<<<(unsigned)((MN + tpb - 1) / tpb), tpb, 0, g_st>>>(dR, gstride, ng, w, MN, L, n32,
                                                                   d_m, d_ui, d_Mi, d_P, d_Ph, nw, dX, dS);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(*x, dX, MN * (size_t)nw * 8, cudaMemcpyDeviceToHost, g_st));
    CK(cudaMemcpyAsync(*sg, dS, MN, cudaMemcpyDeviceToHost, g_st));
    CK(cudaStreamSynchronize(g_st));
    return 0;
}

extern "C" int oz2_gpu_gemm_slice_full(const oz2g_crt *cr, unsigned wd, int ns, int g0, int ng,
                                       unsigned w, int nw, size_t M, size_t N, size_t K,
                                       const oz2g_dig *A, const oz2g_dig *B,
                                       uint64_t **x, int8_t **sg, double *t_gemm)
{
    pthread_mutex_lock(&g_lock);
    int rc = -1;
    double t0 = wt();
    if (init_locked() == 1) rc = slice_full_locked(cr, wd, ns, g0, ng, w, nw, M, N, K, A, B, x, sg);
    if (t_gemm) *t_gemm += wt() - t0;
    if (getenv("OZ2_GPU_TRACE")) fprintf(stderr, "gpu slicefull r M=%zu N=%zu K=%zu L=%d ns=%d ng=%d rc=%d %.4fs\n", M, N, K, cr->L, ns, ng, rc, wt() - t0);
    pthread_mutex_unlock(&g_lock);
    return rc;
}
