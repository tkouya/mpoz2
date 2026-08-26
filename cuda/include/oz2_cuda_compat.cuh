/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_cuda_compat.cuh -- stand-in for gdtq's cuda_header.cu.
//
// gdtq's common.cu / common_s.cu use CUDA_SAFE_CALL, cutilSafeCall and
// getLastCudaError, which gdtq supplies in inc/cuda_header.cu. That file was
// only added in recent gdtq releases, so on a machine with an older gdtq the
// build fails with "cuda_header.cu: No such file or directory".
//
// Including this header first defines the same symbols (and the include
// guard gdtq itself uses), so gdtq's own copy is skipped when present and
// substituted when absent. Either way the definitions below are used.
#ifndef OZ2_CUDA_COMPAT_CUH
#define OZ2_CUDA_COMPAT_CUH

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

/* Claim gdtq's guard so its cuda_header.cu becomes a no-op if it is found. */
#ifndef _CUDA_HEADER_CU_
#define _CUDA_HEADER_CU_
#endif

static inline void oz2_last_cuda_error(const char *msg)
{
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error after %s: %s\n", msg, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

#ifndef getLastCudaError
#define getLastCudaError oz2_last_cuda_error
#endif
#ifndef cutilCheckMsg
#define cutilCheckMsg getLastCudaError
#endif

/* cudaError_t is [[nodiscard]] in CUDA 12+/13; make the discard explicit. */
#ifndef CUT_SAFE_CALL
#define CUT_SAFE_CALL(function)  ((void)(function))
#endif
#ifndef CUDA_SAFE_CALL
#define CUDA_SAFE_CALL(function) ((void)(function))
#endif
#ifndef cutilSafeCall
#define cutilSafeCall(function)  ((void)(function))
#endif

/* kernel-side helpers gdtq's common.cu expects */
#ifndef NUM_TOTAL_THREAD
#define NUM_TOTAL_THREAD (gridDim.x * blockDim.x)
#endif
#ifndef GLOBAL_THREAD_OFFSET
#define GLOBAL_THREAD_OFFSET (blockDim.x * blockIdx.x + threadIdx.x)
#endif

/* memory helpers (gdtq's common.cu allocates its constant tables with these) */
#ifndef GPUMALLOC
#define GPUMALLOC(D_DATA, MEM_SIZE) cutilSafeCall(cudaMalloc(D_DATA, MEM_SIZE))
#endif
#ifndef TOGPU
#define TOGPU(D_DATA, H_DATA, MEM_SIZE) \
    cutilSafeCall(cudaMemcpy(D_DATA, H_DATA, MEM_SIZE, cudaMemcpyHostToDevice))
#endif
#ifndef FROMGPU
#define FROMGPU(H_DATA, D_DATA, MEM_SIZE) \
    cutilSafeCall(cudaMemcpy(H_DATA, D_DATA, MEM_SIZE, cudaMemcpyDeviceToHost))
#endif
#ifndef GPUTOGPU
#define GPUTOGPU(DEST, SRC, MEM_SIZE) \
    cutilSafeCall(cudaMemcpy(DEST, SRC, MEM_SIZE, cudaMemcpyDeviceToDevice))
#endif
#ifndef GPUFREE
#define GPUFREE(MEM) cutilSafeCall(cudaFree(MEM))
#endif

/* CUDA-event based stand-in for the legacy helper_timer.h interface */
#ifndef OZ2_HAVE_STOPWATCH
#define OZ2_HAVE_STOPWATCH
struct StopWatchInterface { cudaEvent_t start, stop; };
static inline void startTimer(StopWatchInterface **timer)
{
    *timer = new StopWatchInterface();
    cudaEventCreate(&((*timer)->start));
    cudaEventCreate(&((*timer)->stop));
    cudaEventRecord((*timer)->start, 0);
}
static inline float endTimer(StopWatchInterface **timer)
{
    cudaEventRecord((*timer)->stop, 0);
    cudaEventSynchronize((*timer)->stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, (*timer)->start, (*timer)->stop);
    cudaEventDestroy((*timer)->start);
    cudaEventDestroy((*timer)->stop);
    delete *timer; *timer = nullptr;
    return ms;
}
#endif

#endif /* OZ2_CUDA_COMPAT_CUH */
