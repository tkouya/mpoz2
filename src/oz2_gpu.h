/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz2_gpu.h -- optional CUDA offload of the residue / slice products.
 *
 * Built only with `make GPU=1` (defines MPOZ2_GPU and compiles
 * src/oz2_gpu.cu).  Activated at run time by OZ2_GPU=1 (OZ2_GPU_DEV selects
 * the device).  Without GPU=1 every entry point is a stub that reports
 * "inactive", so the CPU library is unchanged.
 *
 * Division of labour (identical on H100 and GB10; only the cuBLAS DGEMM
 * throughput differs):
 *   CPU : MPFR -> digits, digits -> residues (Ozaki II) or slices (Ozaki I),
 *         CRT (Ozaki II) / mpz assembly (Ozaki I), MPFR output.
 *   GPU : all binary64 products (cuBLAS DGEMM), the reduction mod m
 *         (Ozaki II) or the int64 accumulation and the carry chain into
 *         limbs (Ozaki I).  Only residues / limbs travel back.
 * The CPU fills the operands of modulus l+1 while the GPU multiplies l.   */
#ifndef OZ2_GPU_H
#define OZ2_GPU_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* job kinds of oz2_gpu_modloop */
enum { OZ2G_REAL = 0,     /* res0 = A0 B0 mod m                              */
       OZ2G_SLICE = 1,    /* res0[g-g0] = sum_{ta+tb=g} A_ta B_tb mod m      */
       OZ2G_Z2M = 2,      /* (A0B0, A1B1) -> Cr, Ci via inv2, inv2j          */
       OZ2G_Z3M = 3 };    /* (A0B0, A1B1, A2B2) -> Cr, Ci                     */

typedef struct {
    uint32_t m;
    int      kind;        /* OZ2G_*, may differ per modulus for complex       */
    int64_t  inv2, inv2j; /* Z2M only                                          */
} oz2g_mod;

/* Fill the na operand planes of A (each M x K, row-major, contiguous) and the
 * nb planes of B (each K x N) for modulus l.  Called on the host thread. */
typedef void (*oz2g_fill_fn)(void *arg, int l, double *hA, double *hB);

/* Everything of one Ozaki-II GEMM except the digit split and the MPFR store:
 * digits -> residues -> DGEMM -> mod m -> CRT on the device.  Digit matrices
 * in the oz2_digmat layout ([row][digit][col] uint16 + uint8 signs).  Output:
 * per element np 64-bit limbs of |x| (element-major) and the sign (+1/-1).
 * Returns 1 if the CRT width exceeds the device kernel (caller falls back).  */
typedef struct {
    int L, nd, np, n32;
    const uint32_t *m, *uinv;         /* [L] */
    const uint32_t *Mi32;             /* [L][n32]  P/m_l in 32-bit words */
    const uint32_t *P32, *Ph32;       /* [n32] */
    const uint32_t *pw;               /* [L][nd]  2^(16d) mod m_l */
} oz2g_crt;
typedef struct {
    const uint16_t *dig; const uint8_t *sgn;
} oz2g_dig;

#ifdef MPOZ2_GPU
int   oz2_gpu_active(void);
/* cplx = 0: A[0], B[0] only, mods[l].kind == OZ2G_REAL.
 * cplx = 1: A[0..1] = (re, im), mods[l].kind in {Z2M, Z3M}; j[l] = sqrt(-1) mod m_l. */
/* sliced form: per-modulus slices of wd digits, groups g0..g0+ng-1, per-group
 * CRT and the shifted signed sum on the device; output nw limbs + sign of
 * sum_g S_g 2^(w (g-g0)).  Returns 1 if too wide for the device kernel.   */
int   oz2_gpu_gemm_slice_full(const oz2g_crt *cr, unsigned wd, int ns, int g0, int ng,
                              unsigned w, int nw, size_t M, size_t N, size_t K,
                              const oz2g_dig *A, const oz2g_dig *B,
                              uint64_t **x, int8_t **sg, double *t_gemm);
int   oz2_gpu_gemm_full(int cplx, const oz2g_crt *cr, const oz2g_mod *mods, const uint32_t *jr,
                        size_t M, size_t N, size_t K, const oz2g_dig *A, const oz2g_dig *B,
                        uint64_t **xr, int8_t **sr, uint64_t **xi, int8_t **si, double *t_gemm);
/* grow-only pinned host buffer; slot 0..7; never freed by the caller */
void *oz2_gpu_pinned(int slot, size_t bytes);
/* res0/res1: host arrays (preferably oz2_gpu_pinned) in the OZ2_BS-tiled
 * residue layout [(g-g0)][tile][L][BS] (res1 only for the complex kinds).  */
int   oz2_gpu_modloop(int L, const oz2g_mod *mods, size_t M, size_t N, size_t K,
                      int na, int nb, int ns, int g0, int ng,
                      oz2g_fill_fn fill, void *arg,
                      uint32_t *res0, uint32_t *res1, double *t_gemm);
/* Ozaki I: As (M x sK), Bs (sK x N, slice j at rows (s-1-j)K) as built by
 * oz1_gemm; cplx adds Ai/Bi and the 3M sums As/Bs = Ar+Ai, Br+Bi.  Output per
 * element: nl limbs of sum_d S_d 2^((D-1-d)w) (low part) and the final carry
 * (int64) in slot nl, element-major (nl+1 words per element).             */
int   oz1_gpu_gemm(int cplx, size_t M, size_t N, size_t K, int s, int w, int D, int g,
                   const double *Ar, const double *Br,
                   const double *Ai, const double *Bi,
                   const double *As, const double *Bs,
                   unsigned nl, uint64_t *outR, uint64_t *outI, double *t_gemm);
/* Ozaki I on binary32 GEMMs (same layout, float slices of w <= 9 bits, inner
 * chunks of Kc).  mode 1 FP32 SIMT, 2 TF32, 3 FP16, 4 BF16 tensor cores.  */
int   oz1_gpu_gemm32(int cplx, int mode, size_t M, size_t N, size_t K, int s, int w, int D,
                     size_t Kc, const float *Ar, const float *Br,
                     const float *Ai, const float *Bi, const float *As, const float *Bs,
                     unsigned nl, uint64_t *outR, uint64_t *outI, double *t_gemm, long *ngemm);
#else
static inline int   oz1_gpu_gemm32(int cplx, int mode, size_t M, size_t N, size_t K, int s, int w, int D,
                     size_t Kc, const float *Ar, const float *Br,
                     const float *Ai, const float *Bi, const float *As, const float *Bs,
                     unsigned nl, uint64_t *outR, uint64_t *outI, double *t_gemm, long *ngemm)
{ (void)cplx; (void)mode; (void)M; (void)N; (void)K; (void)s; (void)w; (void)D; (void)Kc; (void)Ar;
  (void)Br; (void)Ai; (void)Bi; (void)As; (void)Bs; (void)nl; (void)outR; (void)outI; (void)t_gemm;
  (void)ngemm; return -1; }
static inline int   oz2_gpu_gemm_full(int cplx, const oz2g_crt *cr, const oz2g_mod *mods, const uint32_t *jr,
                        size_t M, size_t N, size_t K, const oz2g_dig *A, const oz2g_dig *B,
                        uint64_t **xr, int8_t **sr, uint64_t **xi, int8_t **si, double *t_gemm)
{ (void)cplx; (void)cr; (void)mods; (void)jr; (void)M; (void)N; (void)K; (void)A; (void)B;
  (void)xr; (void)sr; (void)xi; (void)si; (void)t_gemm; return -1; }
static inline int   oz2_gpu_gemm_slice_full(const oz2g_crt *cr, unsigned wd, int ns, int g0, int ng,
                              unsigned w, int nw, size_t M, size_t N, size_t K,
                              const oz2g_dig *A, const oz2g_dig *B,
                              uint64_t **x, int8_t **sg, double *t_gemm)
{ (void)cr; (void)wd; (void)ns; (void)g0; (void)ng; (void)w; (void)nw; (void)M; (void)N; (void)K;
  (void)A; (void)B; (void)x; (void)sg; (void)t_gemm; return -1; }
static inline int   oz2_gpu_active(void) { return 0; }
static inline void *oz2_gpu_pinned(int slot, size_t bytes) { (void)slot; (void)bytes; return NULL; }
static inline int   oz2_gpu_modloop(int L, const oz2g_mod *mods, size_t M, size_t N, size_t K,
                      int na, int nb, int ns, int g0, int ng, oz2g_fill_fn fill, void *arg,
                      uint32_t *res0, uint32_t *res1, double *t_gemm)
{ (void)L; (void)mods; (void)M; (void)N; (void)K; (void)na; (void)nb; (void)ns; (void)g0;
  (void)ng; (void)fill; (void)arg; (void)res0; (void)res1; (void)t_gemm; return -1; }
static inline int   oz1_gpu_gemm(int cplx, size_t M, size_t N, size_t K, int s, int w, int D, int g,
                   const double *Ar, const double *Br, const double *Ai, const double *Bi,
                   const double *As, const double *Bs, unsigned nl, uint64_t *outR,
                   uint64_t *outI, double *t_gemm)
{ (void)cplx; (void)M; (void)N; (void)K; (void)s; (void)w; (void)D; (void)g; (void)Ar; (void)Br;
  (void)Ai; (void)Bi; (void)As; (void)Bs; (void)nl; (void)outR; (void)outI; (void)t_gemm; return -1; }
#endif

#ifdef __cplusplus
}
#endif
#endif
