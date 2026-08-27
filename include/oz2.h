/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2.h -- Multiple-precision GEMM by the Ozaki scheme II on Intel AMX-INT8.
 *
 * Method (as described in "Oz-FP4 の精度拡張", sections 10-12):
 *
 *   MPFR input -> shared-exponent integer significands (t bits)
 *              -> centered residues modulo a set of small coprime moduli
 *              -> exact INT8 x INT8 -> INT32 GEMM on AMX (TDPBSSD)
 *              -> direct CRT reconstruction with GMP mpn
 *              -> signed recovery, rescale, round to MPFR
 *
 * The FP4/base-13 limb decomposition of the original Oz-FP4 is not needed:
 * a centered residue of a modulus m <= 255 fits directly in one signed byte,
 * so one modulus costs exactly one AMX GEMM.  For precisions beyond what the
 * m <= 255 coprime set can cover (~362 bits of CRT modulus product), moduli
 * up to 16191 are added, whose centered residues are split into two balanced
 * base-128 bytes and handled with 3 GEMMs (Karatsuba) per modulus.
 */
#ifndef OZ2_H
#define OZ2_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <gmp.h>
#include <mpfr.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --------------------------------------------------------------- backends */
/* OZ2_AMX_INT8: centered residues in one (or two) signed bytes, exact
 *   INT8xINT8->INT32 GEMM on AMX.   m <= 255 (1 limb) or <= 16191 (2 limbs).
 * OZ2_FP64:     the CPU construction of the original Ozaki scheme II paper --
 *   residues are integers held exactly in binary64 and multiplied by an
 *   ordinary optimised DGEMM.  The modulus bound is q*m^2 <= 4/u with
 *   u = 2^-53, i.e. m <= sqrt(2^55 / K), about 21.5 bits at K = 4096.       */
typedef enum { OZ2_AMX_INT8 = 0, OZ2_FP64 = 1 } oz2_backend;

/* ---------------------------------------------------------------- limits */
#define OZ2_M1_MAX      255    /* 1-limb modulus bound: |centered r| <= 127  */
#define OZ2_M2_MAX      16191  /* 2-limb modulus bound (balanced base 128)   */
#define OZ2_MAX_MODULI  32768  /* binary64 backend needs many ~22-bit moduli */
#define OZ2_KMAX        133000 /* INT32 accumulator limit: K*127*127 < 2^31  */

/* ------------------------------------------------------------ CRT context */
typedef struct {
    uint32_t  m;        /* the modulus                                      */
    uint8_t   nlimb;    /* 1 or 2 signed-byte limbs per centered residue    */
    uint32_t  plane;    /* index of its first GEMM plane                    */
    uint32_t  uinv;     /* (P/m mod m)^{-1} mod m                           */
    double    dinv;     /* 1.0/m, for fast reduction                        */
} oz2_mod;

typedef struct {
    oz2_backend backend;
    uint32_t   mmax;        /* modulus bound actually used                  */
    size_t     K;           /* inner dimension                              */
    unsigned   t;           /* internal significand width in bits           */
    unsigned   nd;          /* number of base-2^16 digits per significand   */
    int        L;           /* number of moduli                             */
    /* Slice splitting (GPU-style).  nslice == 1 reproduces the original
     * single-pass construction: one CRT over a large modulus set.  For
     * nslice > 1 the t-bit significand is cut into nslice chunks of w bits
     * (w a multiple of 16, so a chunk is a whole number of base-2^16
     * digits) and each digit group is reconstructed separately, which makes
     * the per-element conversion cost fall as 1/nslice at the price of a
     * GEMM count that grows with nslice. */
    int        nslice;      /* number of chunks (1 = no slicing)            */
    unsigned   w;           /* chunk width in bits (multiple of 16)         */
    unsigned   wd;          /* w/16 : base-2^16 digits per chunk            */
    int        nplane;      /* number of INT8 GEMM planes                   */
    oz2_mod   *mod;         /* [L]                                          */

    /* CRT tables (GMP mpn, little-endian limb arrays) */
    mp_size_t  np;          /* limbs of P                                   */
    mp_limb_t *P;           /* [np]      product of all moduli              */
    mp_limb_t *Phalf;       /* [np]      floor(P/2)                         */
    mp_limb_t *Mi;          /* [L*np]    P/m_l                              */
    double     bits_P;      /* log2(P)                                      */

    /* 32-bit digit mirrors of the same tables, for the AVX-512 batched CRT */
    int        n32;         /* = 2*np                                       */
    uint32_t  *P32;         /* [n32]                                        */
    uint32_t  *Ph32;        /* [n32]     floor(P/2)+1                       */
    uint32_t  *Mi32;        /* [L*n32]                                      */
} oz2_ctx;

/* --------------------------------------------------------------- options */
typedef struct {
    unsigned t_bits;     /* internal significand width; 0 => auto           */
    unsigned guard_bits; /* extra bits over the output precision (auto mode) */
    int      nthreads;   /* 0 => omp default                                */
    int      verbose;    /* 1 => print a per-phase timing report            */
    int      force_ref_crt; /* 1 => scalar GMP mpn CRT (reference path)     */
    oz2_backend backend;    /* OZ2_AMX_INT8 (default) or OZ2_FP64           */
    /* Slice splitting.  0 => pick with oz2_slice_hint(); 1 => single pass
     * (the original construction); >1 => that many chunks.  Only the
     * OZ2_FP64 backend implements slicing at present.                      */
    int      nslice;
} oz2_opts;

void oz2_opts_default(oz2_opts *o);

/* Phase 6 backend auto-selection: nearest-neighbour lookup (log N, log p)
 * over the OzII-INT8 vs OzII-FP64 wall-time crossover table measured on
 * this machine (README.md, GB10 aarch64/i8mm section, K=4096). */
oz2_backend oz2_auto_select(size_t N, unsigned p_bits);

/* --------------------------------------------------------------- context */
/* Build a context able to reconstruct |c| < K * 2^(2*t) exactly.           */
oz2_ctx *oz2_ctx_new(size_t K, unsigned t_bits, oz2_backend backend);
/* Same, but split the significand into `nslice` chunks (see oz2_ctx.nslice).
 * nslice <= 1 is identical to oz2_ctx_new().  Returns NULL if no modulus set
 * covers a chunk pair at this width. */
oz2_ctx *oz2_ctx_new_opts(size_t M, size_t N, size_t K, unsigned t_bits,
                          const oz2_opts *o);
oz2_ctx *oz2_ctx_new_slice(size_t K, unsigned t_bits, oz2_backend backend,
                           int nslice);
/* Slice count minimising the simple model T(L) = A/L + B*L, from the
 * measured conversion/GEMM split.  Returns 1 when slicing does not pay. */
int oz2_slice_hint(size_t M, size_t N, size_t K, unsigned t_bits,
                   oz2_backend backend);

/* Largest internal significand width t (bits) the built-in modulus table can
 * reconstruct for this K/backend; 0 if none. The usable output precision is
 * about t - guard_bits - ceil(log2 K). The INT8 table tops out near
 * t = 11600 bits (its 2-limb balanced base-128 encoding caps the modulus at
 * OZ2_M2_MAX); above that oz2_ctx_new() transparently switches to the
 * binary64 backend, which reaches t of several hundred thousand bits.
 * ctx->backend reports which engine was actually selected. */
unsigned oz2_ctx_max_t(size_t K, oz2_backend backend);
void     oz2_ctx_free(oz2_ctx *c);
void     oz2_ctx_report(const oz2_ctx *c, FILE *fp);

/* ------------------------------------------------------------------ gemm */
/* C(M,N) = A(M,K) * B(K,N), all row-major arrays of mpfr_t.
 * Returns 0 on success, negative on error. */
int oz2_gemm(size_t M, size_t N, size_t K,
             const mpfr_t *A, size_t lda,
             const mpfr_t *B, size_t ldb,
             mpfr_t *C, size_t ldc,
             const oz2_opts *opts);

/* Same, with a caller-supplied context (lets the context be reused). */
int oz2_gemm_ctx(oz2_ctx *ctx,
                 size_t M, size_t N, size_t K,
                 const mpfr_t *A, size_t lda,
                 const mpfr_t *B, size_t ldb,
                 mpfr_t *C, size_t ldc,
                 const oz2_opts *opts);

/* ---------------------------------------------------------------- LU
 * Blocked right-looking LU (partial pivoting), Schur update pluggable
 * between plain OpenMP MPFR ("naive") and oz2_gemm() ("ozaki"). See
 * src/oz2_lu.c and doc/asia27_ja.tex. */
typedef enum { OZ2_LU_SCHUR_NAIVE = 0, OZ2_LU_SCHUR_OZAKI = 1 } oz2_lu_schur;

/* A is n x n row-major mpfr_t, overwritten with L (unit lower, diag
 * implicit) and U (upper). ipiv[k] = row swapped with row k at step k
 * (LAPACK convention). b = panel width (0 => b = n, fully naive/unblocked
 * when schur is irrelevant since there is no Schur update). Returns 0, or
 * -1 on an exact-zero pivot (singular to working precision). */
int oz2_lu(size_t n, mpfr_t *A, size_t lda, int *ipiv, size_t b,
          oz2_lu_schur schur, const oz2_opts *opts);

/* same, plus phase timing (seconds; pass NULL to ignore, cf. bench/bench_oz2_lu.c) */
int oz2_lu_timed(size_t n, mpfr_t *A, size_t lda, int *ipiv, size_t b,
                 oz2_lu_schur schur, const oz2_opts *opts,
                 double *t_panel, double *t_schur);

/* Solve using the LU factors from oz2_lu(): x holds b on input, the
 * solution on output (in-place, Pb -> Ly=Pb -> Ux=y). */
void oz2_lu_solve(size_t n, const mpfr_t *LU, size_t ld, const int *ipiv, mpfr_t *x);

/* Direct DD/TD/QD (nc=2/3/4) or binary64 (nc=1) GEMM: A/B/C are row-major
 * arrays of double[nc] expansions (dtq's c_dd/c_td/c_qd and gdtq's
 * gdd_real/gtd_real/gqd_real layout). Unlike oz2_gemm_dd/td/qd() below,
 * these convert the expansion straight to the internal fixed-point form,
 * with no mpfr_t intermediate and no per-element heap allocation. */
int oz2_gemm_exp(size_t M, size_t N, size_t K,
                 const double *A, size_t lda,
                 const double *B, size_t ldb,
                 double *C, size_t ldc,
                 int nc, const oz2_opts *opts);
int oz2_gemm_exp_ctx(oz2_ctx *ctx,
                     size_t M, size_t N, size_t K,
                     const double *A, size_t lda,
                     const double *B, size_t ldb,
                     double *C, size_t ldc,
                     int nc, const oz2_opts *opts);

/* --------------------------------------------------- binary64/DD/TD/QD I/O
 * Thin wrappers around oz2_gemm() that convert through mpfr_t at the edge.
 * DD/TD/QD matrices are row-major arrays of double[2]/[3]/[4] "expansions"
 * (hi, lo, ...), the layout shared by dtq's c_dd/c_td/c_qd C API and by
 * gdtq's gdd_real/gtd_real/gqd_real (double2/double3/double4); no dtq/gdtq
 * function is required to use these.  Internal working precision is
 * n*53 bits (DD~106, TD~159, QD~212), matching this project's convention. */
int oz2_gemm_d (size_t M, size_t N, size_t K,
                const double *A, size_t lda,
                const double *B, size_t ldb,
                double *C, size_t ldc, const oz2_opts *opts);

int oz2_gemm_dd(size_t M, size_t N, size_t K,
                const double (*A)[2], size_t lda,
                const double (*B)[2], size_t ldb,
                double (*C)[2], size_t ldc, const oz2_opts *opts);

int oz2_gemm_td(size_t M, size_t N, size_t K,
                const double (*A)[3], size_t lda,
                const double (*B)[3], size_t ldb,
                double (*C)[3], size_t ldc, const oz2_opts *opts);

int oz2_gemm_qd(size_t M, size_t N, size_t K,
                const double (*A)[4], size_t lda,
                const double (*B)[4], size_t ldb,
                double (*C)[4], size_t ldc, const oz2_opts *opts);

/* ------------------------------------------------------- AMX INT8 kernel */
int  oz2_amx_enable(void);          /* per-process XTILEDATA permission     */
void oz2_amx_tileconfig(void);      /* per-thread tile configuration        */

size_t oz2_amx_packA_size(size_t M, size_t K);
size_t oz2_amx_packB_size(size_t K, size_t N);

/* Exact INT8 GEMM:  C[MP x NP] (int32) = Apack * Bpack, C row-major ld=NP. */
void oz2_amx_gemm_i8(size_t M, size_t N, size_t K,
                     const int8_t *Apack, const int8_t *Bpack,
                     int32_t *C);
/* single-threaded variant (caller provides the parallelism) */
void oz2_amx_gemm_i8_serial(size_t M, size_t N, size_t K,
                            const int8_t *Apack, const int8_t *Bpack,
                            int32_t *C);
/* ... and its accumulating form, C += Apack*Bpack when acc != 0, used by
 * the sliced driver to sum the (chunk_A, chunk_B) terms of a digit group */
void oz2_amx_gemm_i8_serial_acc(size_t M, size_t N, size_t K,
                                const int8_t *Apack, const int8_t *Bpack,
                                int32_t *C, int acc);
/* internally parallel accumulating form: preferred when M*N is large enough
 * that one C tile per thread no longer fits the shared cache */
void oz2_amx_gemm_i8_acc(size_t M, size_t N, size_t K,
                         const int8_t *Apack, const int8_t *Bpack,
                         int32_t *C, int acc);

#ifdef __cplusplus
}
#endif
#endif /* OZ2_H */
