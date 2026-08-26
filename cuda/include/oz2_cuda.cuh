/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_cuda.cuh -- standalone Ozaki-II GEMM API for GPU (GB10, Blackwell
// sm_121a), extracted from the Schur-update core already implemented in
// mpc_cuda_lu.cuh (OzakiCtx<PB>/ozaki_gemm_acc<PB>), per Phase 2 of
// doc/oz2_gemm_lib_note.tex.  No LU/pivoting code is pulled in: this file
// depends only on mpc_cuda_lu.cuh's GEMM core, the modulus/plan/CRT setup,
// and cu_freal<PB>.
//
// C(M,N) = A(M,K) * B(K,N), row-major device pointers, cu_freal<PB> elements.
//
//   oz2_cuda_ctx<PB> ctx;
//   ctx.setup(OZ2_CUDA_INT8, p_bits, M, N, K);   // or OZ2_CUDA_FP4
//   oz2_cuda_gemm<PB>(ctx, dA, lda, dB, ldb, dC, ldc, M, N, K);
//   ctx.teardown();
//
// Copyright (C) 2026 Tomonori Kouya
#ifndef OZ2_CUDA_CUH
#define OZ2_CUDA_CUH

#include "mpc_cuda_lu.cuh"

enum oz2_cuda_backend { OZ2_CUDA_INT8 = 0, OZ2_CUDA_FP4 = 1 };

template<int PB>
struct oz2_cuda_ctx {
    OzakiCtx<PB> cx;
    Crt crt;
    Plan pl;

    // p_bits: target output precision (bit). K: GEMM inner dimension.
    // mmax/nmax: largest M/N this context will be called with.
    bool setup(oz2_cuda_backend backend, int p_bits, int mmax, int nmax, int K,
               int gextra = 0)
    {
        pl = (backend == OZ2_CUDA_FP4) ? make_plan_fp4(p_bits, K, gextra)
                                        : make_plan(p_bits, K, gextra);
        if (pl.L == 0) return false;
        crt = make_crt(pl.N, backend == OZ2_CUDA_FP4 ? MODS_FP4 : MODS_BASE);
        cx.setup(pl, crt, K, mmax, nmax);
        return true;
    }
    void teardown() { cx.teardown(); }

    // diagnostics (moduli L, chunk count N, GEMM calls per invocation)
    int limb_count()   const { return pl.L; }
    int moduli_count()  const { return pl.N; }
    int gemm_calls()   const { return pl.terms * pl.N * (pl.fp4 ? 4 : 1); }
};

// FP4 (E2M1) Tensor Core GEMM exists only on Blackwell (sm_100+); on
// Hopper (e.g. H100, sm_90) and earlier, cuBLASLt returns no algorithm
// for it. ozaki_gemm_acc()'s FP4 path calls exit(1) in that case (it was
// written LU-side, where FP4 is opt-in), which is unusable in an
// automated multi-platform sweep -- so callers that want to include FP4
// in a sweep (e.g. bench/run_all.sh via oz2_cuda_bench) MUST check this
// first and skip the FP4 backend if it returns false.
static bool oz2_cuda_fp4_available()
{
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    void *dScale; CK(cudaMalloc(&dScale, 4096));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dScale, sizeof(dScale));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dScale, sizeof(dScale));
    const int n = 32;
    cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, n, n, n);
    cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, n, n, n);
    cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, n, n);
    void *ws; size_t wsz = 4u << 20; CK(cudaMalloc(&ws, wsz));
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                          &wsz, sizeof(wsz));
    cublasLtMatmulHeuristicResult_t heur; int nheur = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, lc, lc, pref, 1, &heur, &nheur);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc); cublasLtMatmulDescDestroy(op);
    cudaFree(dScale); cudaFree(ws); cublasLtDestroy(lt);
    return nheur > 0;
}

// C(M,N) = A(M,K) * B(K,N), row-major device pointers (lda/ldb/ldc in elements).
template<int PB>
static void oz2_cuda_gemm(oz2_cuda_ctx<PB>& ctx,
                          const cu_freal<PB>* dA, long lda,
                          const cu_freal<PB>* dB, long ldb,
                          cu_freal<PB>* dC, long ldc,
                          int M, int N, int K)
{
    const int TH = 128;
    // zero the full M x ldc extent (not just M*N): dC's row stride is ldc,
    // so trailing padding columns [N,ldc) per row must be included in the
    // buffer this covers even though ozaki_gemm_acc never writes them.
    k_zeroF<PB><<<nblk((long)M * ldc, TH), TH>>>(dC, (long)M * ldc);
    // row-major (i,h)->A[i*lda+h]: AsIdx=lda, AsScan=1
    // row-major (h,j)->B[h*ldb+j], viewed as (j,h)->Bbase[j*BsIdx+h*BsScan]: BsIdx=1, BsScan=ldb
    ozaki_gemm_acc<PB>(ctx.cx, dA, lda, 1, dB, 1, ldb, M, N, K, dC, ldc);
}

#endif // OZ2_CUDA_CUH
