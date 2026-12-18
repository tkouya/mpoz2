/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zherk.c -- Hermitian rank-k update C = A A^H by Ozaki scheme II.
 *
 * This is where the 2M method pays best, and the reason is a corollary in
 * Caday, "The 2M Multiplication Algorithm for Complex Matrices"
 * (arXiv:2609.05419).  Write B = A^H, so Br = Ar^T and Bi = -Ai^T.  Then
 *
 *     Bhat   = Br + j Bi = Ar^T - j Ai^T = (Ar - j Ai)^T = Acheck^T
 *     Bcheck = Br - j Bi = Ar^T + j Ai^T = (Ar + j Ai)^T = Ahat^T
 *
 * so the two 2M products are
 *
 *     Chat   = Ahat   Bhat   = Ahat Acheck^T
 *     Ccheck = Acheck Bcheck = Acheck Ahat^T = Chat^T,
 *
 * and the second one is free: ONE real GEMM per modulus reconstructs both
 * halves.  The postprocessing then reads the symmetric and antisymmetric
 * parts of that single product,
 *
 *     Cr = (Chat + Chat^T) / 2,      Ci = (Chat - Chat^T) / (2j)   (mod m),
 *
 * which is exactly the statement that C = A A^H is Hermitian.
 *
 * The comparison is against the best *symmetry-aware* 3M/4M formulation,
 * not against running A A^H through a general complex GEMM.  Expanding
 * C = (Ar + i Ai)(Ar^T - i Ai^T) gives
 *
 *     Cr = Ar Ar^T + Ai Ai^T          (two real SYRKs,  n^2 k flops each)
 *     Ci = Ai Ar^T - (Ai Ar^T)^T      (one real GEMM,  2 n^2 k flops)
 *
 * for 4 n^2 k per modulus.  Karatsuba buys nothing here: (Ar+Ai)(Ar+Ai)^T
 * yields the *symmetric* cross term Ar Ai^T + Ai Ar^T, while Ci needs the
 * *antisymmetric* one, so 3M and 4M coincide for HERK.  2M needs a single
 * rectangular GEMM, 2 n^2 k, hence the expected factor of two.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cblas.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_zinternal.h"

extern void openblas_set_num_threads(int);
extern int  openblas_get_num_threads(void);

/* ---------------------------------------------------------- BLAS wrappers */

/* Lower triangle of C = A A^T, A being n x k, under our own OpenMP with a
 * single-threaded BLAS.  Rows [i0,i1) of the lower triangle are exactly
 * A[i0:i1, :] * A[0:i1, :]^T, an ordinary rectangular DGEMM, so no triangular
 * kernel is needed.  Row i costs O(i), so the cut points follow a sqrt
 * profile to balance the threads. */
void oz2_zsyrk_lower(size_t n, size_t k, const double *A, double *C)
{
#pragma omp parallel
    {
        int id = 0, nt = 1;
#ifdef _OPENMP
        id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        size_t i0 = (size_t)((double)n * sqrt((double)id / (double)nt));
        size_t i1 = (size_t)((double)n * sqrt((double)(id + 1) / (double)nt));
        if (id == nt - 1) i1 = n;
        if (i1 > i0)
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)(i1 - i0), (int)i1, (int)k, 1.0,
                        A + i0 * k, (int)k, A, (int)k, 0.0, C + i0 * n, (int)n);
    }
}

/* C(n,n) = A(n,k) B(n,k)^T */
static void zgemm_nt(size_t n, size_t k, const double *A, const double *B,
                     double *C)
{
#pragma omp parallel
    {
        int id = 0, nt = 1;
#ifdef _OPENMP
        id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        size_t i0 = n * (size_t)id / (size_t)nt;
        size_t i1 = n * (size_t)(id + 1) / (size_t)nt;
        if (i1 > i0)
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)(i1 - i0), (int)n, (int)k, 1.0,
                        A + i0 * k, (int)k, B, (int)k, 0.0, C + i0 * n, (int)n);
    }
}

#define ZTT 64u   /* transpose tile */

void oz2_ztranspose(size_t n, const double *src, double *dst)
{
#pragma omp parallel for schedule(static)
    for (long jb = 0; jb < (long)((n + ZTT - 1) / ZTT); jb++) {
        size_t j0 = (size_t)jb * ZTT, j1 = OZ2_MIN(j0 + ZTT, n);
        for (size_t i0 = 0; i0 < n; i0 += ZTT) {
            size_t i1 = OZ2_MIN(i0 + ZTT, n);
            for (size_t j = j0; j < j1; j++)
                for (size_t i = i0; i < i1; i++)
                    dst[j * n + i] = src[i * n + j];
        }
    }
}

/* ---------------------------------------------------------------- reducers */

/* 2M: one product G = Ahat Acheck^T, with Gt = G^T supplied. */
static void zherk_reduce_2m(size_t n, int L, int l,
                            const double *G, const double *Gt,
                            const oz2_mod *md, const oz2_zmod *zm,
                            uint32_t *resR, uint32_t *resI)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
    const int64_t i2 = (int64_t)zm->inv2, i2j = (int64_t)zm->inv2j;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) {
        const double *g = G + (size_t)i * n, *gt = Gt + (size_t)i * n;
        for (size_t j = 0; j < n; j++) {
            int64_t hp = oz2_zmod_d(g[j],  m, dinv);   /* Chat[i][j]   */
            int64_t hm = oz2_zmod_d(gt[j], m, dinv);   /* Chat[j][i]   */
            int64_t s = hp + hm;      s -= (s >= m) ? m : 0;
            int64_t d = hp - hm + m;  d -= (d >= m) ? m : 0;
            size_t e = (size_t)i * n + j;
            resR[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)oz2_zmulmod(s, i2,  m, dinv);
            resI[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)oz2_zmulmod(d, i2j, m, dinv);
        }
    }
}

/* 3M/4M (symmetry aware): S1 = Ar Ar^T and S2 = Ai Ai^T are lower triangles,
 * M = Ai Ar^T is full and Mt = M^T is supplied. */
static void zherk_reduce_syrk(size_t n, int L, int l,
                              const double *S1, const double *S2,
                              const double *M, const double *Mt,
                              const oz2_mod *md,
                              uint32_t *resR, uint32_t *resI)
{
    const int64_t mm = (int64_t)md->m;
    const double dinv = md->dinv;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)n; i++) {
        for (size_t j = 0; j < n; j++) {
            /* Cr is symmetric and only the lower triangle of S1,S2 was formed */
            size_t a = ((size_t)i >= j) ? (size_t)i : j;
            size_t b = ((size_t)i >= j) ? j : (size_t)i;
            int64_t s1 = oz2_zmod_d(S1[a * n + b], mm, dinv);
            int64_t s2 = oz2_zmod_d(S2[a * n + b], mm, dinv);
            int64_t cr = s1 + s2; cr -= (cr >= mm) ? mm : 0;
            int64_t u  = oz2_zmod_d(M [(size_t)i * n + j], mm, dinv);
            int64_t v  = oz2_zmod_d(Mt[(size_t)i * n + j], mm, dinv);
            int64_t ci = u - v + mm; ci -= (ci >= mm) ? mm : 0;
            size_t e = (size_t)i * n + j;
            resR[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)cr;
            resI[OZ2_ZRES_IDX(e, L, l)] = (uint32_t)ci;
        }
    }
}

/* ------------------------------------------------------------- main driver */
static int zherk_run(oz2_zctx *zc, size_t n, size_t k,
                     const mpc_t *A, size_t lda,
                     mpc_t *C, size_t ldc,
                     const oz2_opts *opts, oz2_zprof *prof)
{
    oz2_ctx *c = zc->rc;
    const int L = c->L;
    const unsigned nd = c->nd, t = c->t;
    /* 4M has no separate HERK formulation: it coincides with 3M here, and
     * both need shared exponents so that Cr and Ci land on one CRT pair. */
    const int use2m_any = (zc->method != OZ2_Z4M && zc->method != OZ2_Z3M);
    const size_t nblk = (n * n + OZ2_BS - 1) / OZ2_BS;
    const size_t resz = nblk * (size_t)L * OZ2_BS;
    double *Ad[2] = {0}, *W[4] = {0};
    uint32_t *res[2] = {0};
    uint32_t *pwtab = NULL;
    int obl_save = -1;
    oz2_zprof pr; memset(&pr, 0, sizeof pr);
    double T0 = oz2_wtime(), tt;
    int rc = 0;

    if (k > OZ2_KMAX) { fprintf(stderr, "oz2z: k=%zu exceeds OZ2_KMAX\n", k); return -2; }
    /* INT8 engine, if this build has one and the plan is 2M/3M (the 4M
     * context carries no per-modulus complex data).  The HERK trick needs an
     * A-packed operand to be usable as the kernel's B argument, which holds
     * on aarch64 i8mm but not on x86-64 AMX -- see oz2_zi8.c. */
    int use_i8 = 0;
    if (c->backend == OZ2_AMX_INT8 && zc->zm) {
        const char *fz = getenv("OZ2_ZFORCE_F64");
        use_i8 = (oz2_amx_enable() == 0) && oz2_zherk_i8_supported()
                 && !(fz && atoi(fz));
        if (!use_i8) {
            static int warned = 0;
            if (!warned) {
                fprintf(stderr, "oz2z: no INT8 HERK path here; "
                                "running the INT8 plan on DGEMM\n");
                warned = 1;
            }
        }
    }
    if (!use_i8 &&
        (uint64_t)k * (uint64_t)c->mmax * (uint64_t)c->mmax > (1ULL << 55)) {
        fprintf(stderr, "oz2z: FP64 modulus bound violated\n"); return -2;
    }

    /* ---- 1. mpc_t -> shared-exponent significands (one per row of A) --- */
    tt = oz2_wtime();
    oz2_digmat DAr, DAi;
    if (oz2_zdigmat_A(&DAr, &DAi, n, k, A, lda, t, nd, 1) < 0) return -1;
    pr.t_split = oz2_wtime() - tt;

    /* ---- 2. buffers ---------------------------------------------------- */
    pwtab = (uint32_t *)oz2_alloc((size_t)L * nd * sizeof(uint32_t));
    if (!pwtab) { rc = -1; goto done; }
    if (!use_i8) {
        for (int p = 0; p < 2; p++) {
            Ad[p] = (double *)oz2_alloc(n * k * sizeof(double));
            if (!Ad[p]) { rc = -1; goto done; }
        }
        /* 2M needs G and Gt; the SYRK path needs S1, S2, M, Mt */
        int nw = use2m_any ? (zc->n3m ? 4 : 2) : 4;
        for (int p = 0; p < nw; p++) {
            W[p] = (double *)oz2_alloc(n * n * sizeof(double));
            if (!W[p]) { rc = -1; goto done; }
        }
    }
    for (int p = 0; p < 2; p++) {
        res[p] = (uint32_t *)oz2_alloc(resz * sizeof(uint32_t));
        if (!res[p]) { rc = -1; goto done; }
        if (nblk) memset(res[p] + (nblk - 1) * (size_t)L * OZ2_BS, 0,
                         (size_t)L * OZ2_BS * sizeof(uint32_t));
    }
    for (int l = 0; l < L; l++) oz2_zpow16_table(c->mod[l].m, nd, pwtab + (size_t)l * nd);

    if (use_i8) {
        rc = oz2_zherk_i8_run(zc, n, k, &DAr, &DAi, pwtab, res[0], res[1], &pr);
        if (rc) goto done;
        goto crt;
    }

    obl_save = openblas_get_num_threads();
    openblas_set_num_threads(1);

    /* ---- 3. modulus loop ------------------------------------------------ */
    for (int l = 0; l < L; l++) {
        const oz2_mod *md = &c->mod[l];
        const uint32_t *pw = pwtab + (size_t)l * nd;
        const int two = use2m_any && zc->zm[l].two_m;

        tt = oz2_wtime();
        if (two)
            oz2_zres_2m_A(&DAr, &DAi, n, k, md, pw, zc->zm[l].j, Ad[0], Ad[1]);
        else {
            oz2_residue_dense_A(&DAr, n, k, md, pw, Ad[0]);
            oz2_residue_dense_A(&DAi, n, k, md, pw, Ad[1]);
        }
        pr.t_res += oz2_wtime() - tt;

        tt = oz2_wtime();
        if (two) {
            zgemm_nt(n, k, Ad[0], Ad[1], W[0]);       /* Ahat Acheck^T */
            oz2_ztranspose(n, W[0], W[1]);
            pr.planes += 1;
            pr.gemm_ops += 2.0 * (double)n * (double)n * (double)k;
        } else {
            oz2_zsyrk_lower(n, k, Ad[0], W[0]);       /* Ar Ar^T, lower */
            oz2_zsyrk_lower(n, k, Ad[1], W[1]);       /* Ai Ai^T, lower */
            zgemm_nt(n, k, Ad[1], Ad[0], W[2]);       /* Ai Ar^T        */
            oz2_ztranspose(n, W[2], W[3]);
            pr.planes += 2;                            /* in GEMM equivalents */
            pr.gemm_ops += 4.0 * (double)n * (double)n * (double)k;
        }
        pr.t_gemm += oz2_wtime() - tt;

        tt = oz2_wtime();
        if (two)
            zherk_reduce_2m(n, L, l, W[0], W[1], md, &zc->zm[l], res[0], res[1]);
        else
            zherk_reduce_syrk(n, L, l, W[0], W[1], W[2], W[3], md, res[0], res[1]);
        pr.t_red += oz2_wtime() - tt;
    }

    for (int p = 0; p < 2; p++) { oz2_free(Ad[p]); Ad[p] = NULL; }
    for (int p = 0; p < 4; p++) { oz2_free(W[p]);  W[p]  = NULL; }
    openblas_set_num_threads(obl_save); obl_save = -1;

    /* ---- 4. CRT + output ------------------------------------------------ */
crt:
    tt = oz2_wtime();
    oz2_zcrt_shared(c, n, n, res[0], res[1], DAr.e, DAr.e, t, C, ldc);
    pr.t_crt = oz2_wtime() - tt;
    pr.t_total = oz2_wtime() - T0;

    if (opts && opts->verbose)
        fprintf(stderr, "  [oz2z herk %-8s] split %.3f  res %.3f  gemm %.3f "
                        "(%.1f Gflop/s)  red %.3f  crt %.3f  total %.3f\n",
                oz2_zmethod_name(zc->method), pr.t_split, pr.t_res, pr.t_gemm,
                pr.t_gemm > 0 ? pr.gemm_ops / pr.t_gemm * 1e-9 : 0.0,
                pr.t_red, pr.t_crt, pr.t_total);

done:
    if (obl_save >= 0) openblas_set_num_threads(obl_save);
    for (int p = 0; p < 2; p++) { oz2_free(Ad[p]); oz2_free(res[p]); }
    for (int p = 0; p < 4; p++) oz2_free(W[p]);
    oz2_free(pwtab);
    oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi);
    if (prof) *prof = pr;
    return rc;
}

int oz2_zherk_ctx_prof(oz2_zctx *zc, size_t n, size_t k,
                       const mpc_t *A, size_t lda,
                       mpc_t *C, size_t ldc,
                       const oz2_opts *opts, oz2_zprof *prof)
{
    if (!zc || !zc->rc) return -2;
    if (n == 0 || k == 0) return 0;
    return zherk_run(zc, n, k, A, lda, C, ldc, opts, prof);
}

int oz2_zherk_ctx(oz2_zctx *zc, size_t n, size_t k,
                  const mpc_t *A, size_t lda,
                  mpc_t *C, size_t ldc, const oz2_opts *opts)
{
    return oz2_zherk_ctx_prof(zc, n, k, A, lda, C, ldc, opts, NULL);
}

int oz2_zherk(size_t n, size_t k, const mpc_t *A, size_t lda,
              mpc_t *C, size_t ldc, oz2_zmethod mth, const oz2_opts *opts)
{
    oz2_opts def;
    if (!opts) { oz2_opts_default(&def); def.backend = OZ2_FP64; opts = &def; }
    unsigned t = opts->t_bits;
    if (t == 0) {
        unsigned p = (unsigned)mpfr_get_prec(mpc_realref(C[0]));
        unsigned g = opts->guard_bits ? opts->guard_bits : 16;
        t = p + g + (unsigned)ceil(log2((double)k));
    }
    oz2_zctx *zc = oz2_zctx_new_opts(n, n, k, t, opts, mth);
    if (!zc) { fprintf(stderr, "oz2z: cannot build a %s context for t=%u\n",
                       oz2_zmethod_name(mth), t); return -1; }
    if (opts->verbose) oz2_zctx_report(zc, stderr);
    int rc = oz2_zherk_ctx(zc, n, k, A, lda, C, ldc, opts);
    oz2_zctx_free(zc);
    return rc;
}

/* ----------------------------------------------------------- MPC reference */
void oz2_zherk_ref(size_t n, size_t k, const mpc_t *A, size_t lda,
                   mpc_t *C, size_t ldc, mpfr_prec_t extra)
{
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(C[0]));
#pragma omp parallel
    {
        mpc_t acc, tv, cj;
        mpc_init2(acc, p + extra); mpc_init2(tv, p + extra); mpc_init2(cj, p + extra);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)n; i++)
            for (size_t j = 0; j < n; j++) {
                mpc_set_ui(acc, 0, MPC_RNDNN);
                for (size_t q = 0; q < k; q++) {
                    mpc_conj(cj, A[j * lda + q], MPC_RNDNN);
                    mpc_mul(tv, A[(size_t)i * lda + q], cj, MPC_RNDNN);
                    mpc_add(acc, acc, tv, MPC_RNDNN);
                }
                mpc_set(C[(size_t)i * ldc + j], acc, MPC_RNDNN);
            }
        mpc_clear(acc); mpc_clear(tv); mpc_clear(cj);
    }
}
