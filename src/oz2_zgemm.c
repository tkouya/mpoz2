/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_zgemm.c -- complex multiple-precision GEMM by Ozaki scheme II.
 *
 * One pass over the moduli.  For each modulus m the two significand matrices
 * (real, imaginary) are turned into dense binary64 operands, the real GEMMs
 * are run, and the outputs are recombined into the residues of Cr and Ci
 * modulo m.  CRT reconstruction then produces the exact integer real and
 * imaginary parts, which are rounded once on output.
 *
 *   method  operand matrices per side   real GEMMs   CRT passes
 *     2M           2                        2            2
 *     3M           3                        3            2
 *     4M           2                        4            4
 *
 * The residue generation is two Horner digit sweeps per side in every case,
 * so the 2M advantage over 3M is exactly one saved GEMM out of three, and it
 * shows up undiluted whenever the GEMM dominates (large n, modest precision).
 *
 * Both back-ends are implemented.  With OZ2_FP64 the operands are dense
 * binary64 matrices multiplied by DGEMM (below); with OZ2_AMX_INT8 they are
 * packed INT8 tiles multiplied by the AMX / i8mm kernel (src/oz2_zpack.c and
 * src/oz2_zi8.c), which is what this file dispatches to.  The modulus plan is
 * the same in both cases -- the planner in oz2_zctx.c is back-end agnostic --
 * but the INT8 one-limb table is small enough that its 2M-capable subset runs
 * out early, so the two back-ends pick very different plans at the same
 * precision.  If the INT8 engine is not usable at run time the INT8 plan is
 * executed on DGEMM instead (reported once), so nothing ever fails for want
 * of a matrix engine.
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
#include "oz2_gpu.h"

extern void openblas_set_num_threads(int);
extern int  openblas_get_num_threads(void);

/* ------------------------------------------------------------- small utils */
/* zmod_d(), zmulmod(), zstore_mpfr() and ZRES_IDX now live in
 * oz2_zinternal.h so that the HERK driver can share them. */
#define zmod_d(c, m, dinv)        oz2_zmod_d((c), (m), (dinv))
#define zmulmod(a, b, m, dinv)    oz2_zmulmod((a), (b), (m), (dinv))
#define zstore_mpfr(d, x, np, sg, ex)  oz2_zstore_mpfr((d), (x), (np), (sg), (ex))
#define ZRES_IDX(e, L, l)         OZ2_ZRES_IDX((e), (L), (l))

void oz2_zpow16_table(uint32_t m, unsigned nd, uint32_t *pw)
{
    uint64_t x = 1 % m;
    for (unsigned d = 0; d < nd; d++) { pw[d] = (uint32_t)x; x = (x << 16) % m; }
}

/* row-blocked DGEMM under our own OpenMP with a single-threaded BLAS (a
 * multi-threaded BLAS would inherit the calling thread's affinity mask). */
void oz2_zdgemm(size_t M, size_t N, size_t K,
                const double *A, const double *B, double *C)
{
#pragma omp parallel
    {
        int id = 0, nt = 1;
#ifdef _OPENMP
        id = omp_get_thread_num(); nt = omp_get_num_threads();
#endif
        size_t i0 = M * (size_t)id / (size_t)nt;
        size_t i1 = M * (size_t)(id + 1) / (size_t)nt;
        if (i1 > i0)
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)(i1 - i0), (int)N, (int)K, 1.0,
                        A + i0 * K, (int)K, B, (int)N, 0.0, C + i0 * N, (int)N);
    }
}

/* ---------------------------------------------------------------- reducers */

/* 2M: Chat, Ccheck -> residues of Cr and Ci. */
static void zreduce_2m(size_t M, size_t N, int L, int l,
                       const double *Cp, const double *Cm,
                       const oz2_mod *md, const oz2_zmod *zm,
                       uint32_t *resR, uint32_t *resI)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
    const int64_t i2 = (int64_t)zm->inv2, i2j = (int64_t)zm->inv2j;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M; i++) {
        const double *cp = Cp + (size_t)i * N, *cm = Cm + (size_t)i * N;
        for (size_t j = 0; j < N; j++) {
            int64_t hp = zmod_d(cp[j], m, dinv);
            int64_t hm = zmod_d(cm[j], m, dinv);
            /* both sums are already below 2m, so one conditional subtract
             * brings them into [0,m) and only the scaling needs a reduction */
            int64_t s = hp + hm;      s -= (s >= m) ? m : 0;
            int64_t d = hp - hm + m;  d -= (d >= m) ? m : 0;
            int64_t cr = zmulmod(s, i2,  m, dinv);       /* (Chat+Ccheck)/2    */
            int64_t ci = zmulmod(d, i2j, m, dinv);       /* (Chat-Ccheck)/(2j) */
            size_t e = (size_t)i * N + j;
            resR[ZRES_IDX(e, L, l)] = (uint32_t)cr;
            resI[ZRES_IDX(e, L, l)] = (uint32_t)ci;
        }
    }
}

/* 3M: T1 = Ar Br, T2 = Ai Bi, T3 = (Ar+Ai)(Br+Bi) -> residues of Cr and Ci. */
static void zreduce_3m(size_t M, size_t N, int L, int l,
                       const double *C1, const double *C2, const double *C3,
                       const oz2_mod *md, uint32_t *resR, uint32_t *resI)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M; i++) {
        const double *c1 = C1 + (size_t)i * N, *c2 = C2 + (size_t)i * N,
                     *c3 = C3 + (size_t)i * N;
        for (size_t j = 0; j < N; j++) {
            int64_t t1 = zmod_d(c1[j], m, dinv);
            int64_t t2 = zmod_d(c2[j], m, dinv);
            int64_t t3 = zmod_d(c3[j], m, dinv);
            /* t1,t2,t3 in [0,m): the combinations need no division at all */
            int64_t cr = t1 - t2 + m;          cr -= (cr >= m) ? m : 0;
            int64_t ci = t3 - t1 - t2 + 2 * m;
            ci -= (ci >= m) ? m : 0;
            ci -= (ci >= m) ? m : 0;
            size_t e = (size_t)i * N + j;
            resR[ZRES_IDX(e, L, l)] = (uint32_t)cr;
            resI[ZRES_IDX(e, L, l)] = (uint32_t)ci;
        }
    }
}

/* 4M: one product straight into its own residue plane. */
static void zreduce_1(size_t M, size_t N, int L, int l, const double *Cd,
                      const oz2_mod *md, uint32_t *res)
{
    const int64_t m = (int64_t)md->m;
    const double dinv = md->dinv;
#pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)M; i++) {
        const double *cd = Cd + (size_t)i * N;
        for (size_t j = 0; j < N; j++) {
            size_t e = (size_t)i * N + j;
            res[ZRES_IDX(e, L, l)] = (uint32_t)zmod_d(cd[j], m, dinv);
        }
    }
}

/* --------------------------------------------------------------- CRT stage */

/* 2M / 3M: Cr and Ci share the exponent ea[i] + eb[j], so both planes can be
 * written straight into the mpc_t.  mpc_t is layout-compatible with
 * mpfr_t[2], hence the element stride of 2 on the mpfr view. */
void oz2_zcrt_shared(const oz2_ctx *c, size_t M, size_t N,
                     const uint32_t *resR, const uint32_t *resI,
                     const mpfr_exp_t *ea, const mpfr_exp_t *eb,
                     unsigned t, mpc_t *C, size_t ldc)
{
    const int L = c->L;
    const size_t nblk = (M * N + OZ2_BS - 1) / OZ2_BS, nelem = M * N;
#pragma omp parallel
    {
        uint64_t  *W  = (uint64_t *)oz2_alloc(oz2_crt_batch8_work(c) * sizeof(uint64_t));
        mp_limb_t *xr = (mp_limb_t *)oz2_alloc(8 * (size_t)(c->np + 1) * sizeof(mp_limb_t));
        mp_limb_t *xi = (mp_limb_t *)oz2_alloc(8 * (size_t)(c->np + 1) * sizeof(mp_limb_t));
        int sr[8], si[8];
#pragma omp for schedule(static)
        for (long b = 0; b < (long)nblk; b++) {
            const uint32_t *rr = resR + (size_t)b * (size_t)L * OZ2_BS;
            const uint32_t *ri = resI + (size_t)b * (size_t)L * OZ2_BS;
            for (unsigned e0 = 0; e0 < OZ2_BS; e0 += 8) {
                oz2_crt_batch8(c, rr + e0, OZ2_BS, 1, W, xr, sr);
                oz2_crt_batch8(c, ri + e0, OZ2_BS, 1, W, xi, si);
                for (int v = 0; v < 8; v++) {
                    size_t e = (size_t)b * OZ2_BS + e0 + (unsigned)v;
                    if (e >= nelem) break;
                    size_t i = e / N, j = e % N;
                    mpfr_exp_t ex = ea[i] + eb[j] - 2 * (mpfr_exp_t)t;
                    mpc_ptr z = C[i * ldc + j];
                    zstore_mpfr(mpc_realref(z), xr + (size_t)v * c->np, c->np, sr[v], ex);
                    zstore_mpfr(mpc_imagref(z), xi + (size_t)v * c->np, c->np, si[v], ex);
                }
            }
        }
        oz2_free(W); oz2_free(xr); oz2_free(xi);
    }
}

/* 4M: four planes reconstructed at four different exponents and combined in
 * MPFR.  Done block by block so that no full-size mpfr_t temporary matrix is
 * ever materialised. */
static void zcrt_4m(const oz2_ctx *c, size_t M, size_t N,
                    uint32_t *const res[4],
                    const mpfr_exp_t *const EA[4], const mpfr_exp_t *const EB[4],
                    unsigned t, mpc_t *C, size_t ldc)
{
    const int L = c->L;
    const size_t nblk = (M * N + OZ2_BS - 1) / OZ2_BS, nelem = M * N;
    const mpfr_prec_t wp = mpfr_get_prec(mpc_realref(C[0])) + 64;
#pragma omp parallel
    {
        uint64_t *W = (uint64_t *)oz2_alloc(oz2_crt_batch8_work(c) * sizeof(uint64_t));
        mp_limb_t *x[4];
        mpfr_t tv[4];
        int sg[4][8];
        for (int p = 0; p < 4; p++) {
            x[p] = (mp_limb_t *)oz2_alloc(8 * (size_t)(c->np + 1) * sizeof(mp_limb_t));
            mpfr_init2(tv[p], wp);
        }
#pragma omp for schedule(static)
        for (long b = 0; b < (long)nblk; b++) {
            for (unsigned e0 = 0; e0 < OZ2_BS; e0 += 8) {
                for (int p = 0; p < 4; p++)
                    oz2_crt_batch8(c, res[p] + (size_t)b * (size_t)L * OZ2_BS + e0,
                                   OZ2_BS, 1, W, x[p], sg[p]);
                for (int v = 0; v < 8; v++) {
                    size_t e = (size_t)b * OZ2_BS + e0 + (unsigned)v;
                    if (e >= nelem) break;
                    size_t i = e / N, j = e % N;
                    for (int p = 0; p < 4; p++)
                        zstore_mpfr(tv[p], x[p] + (size_t)v * c->np, c->np, sg[p][v],
                                    EA[p][i] + EB[p][j] - 2 * (mpfr_exp_t)t);
                    mpc_ptr z = C[i * ldc + j];
                    mpfr_sub(mpc_realref(z), tv[0], tv[1], MPFR_RNDN); /* ArBr - AiBi */
                    mpfr_add(mpc_imagref(z), tv[2], tv[3], MPFR_RNDN); /* ArBi + AiBr */
                }
            }
        }
        for (int p = 0; p < 4; p++) { oz2_free(x[p]); mpfr_clear(tv[p]); }
        oz2_free(W);
    }
}

/* GPU offload: host fills the 2M / 3M operand planes of one modulus */
typedef struct { const oz2_digmat *DAr, *DAi, *DBr, *DBi; size_t M, N, K;
                 const oz2_zctx *zc; const uint32_t *pwtab; } zgpu_arg;
static void zgpu_fill(void *a_, int l, double *hA, double *hB)
{
    const zgpu_arg *a = (const zgpu_arg *)a_;
    const oz2_ctx *c = a->zc->rc;
    const oz2_mod *md = &c->mod[l];
    const uint32_t *pw = a->pwtab + (size_t)l * c->nd;
    const size_t MK = a->M * a->K, KN = a->K * a->N;
    if (a->zc->zm[l].two_m) {
        oz2_zres_2m_A(a->DAr, a->DAi, a->M, a->K, md, pw, a->zc->zm[l].j, hA, hA + MK);
        oz2_zres_2m_B(a->DBr, a->DBi, a->K, a->N, md, pw, a->zc->zm[l].j, hB, hB + KN);
    } else {
        oz2_zres_3m_A(a->DAr, a->DAi, a->M, a->K, md, pw, hA, hA + MK, hA + 2 * MK);
        oz2_zres_3m_B(a->DBr, a->DBi, a->K, a->N, md, pw, hB, hB + KN, hB + 2 * KN);
    }
}

/* ------------------------------------------------------------- main driver */
static int zgemm_run(oz2_zctx *zc, size_t M, size_t N, size_t K,
                     const mpc_t *A, size_t lda,
                     const mpc_t *B, size_t ldb,
                     mpc_t *C, size_t ldc,
                     const oz2_opts *opts, oz2_zprof *prof)
{
    oz2_ctx *c = zc->rc;
    const int L = c->L;
    const unsigned nd = c->nd, t = c->t;
    const int four = (zc->method == OZ2_Z4M);
    const size_t nblk = (M * N + OZ2_BS - 1) / OZ2_BS;
    const size_t resz = nblk * (size_t)L * OZ2_BS;
    const int nop  = (four || zc->n3m == 0) ? 2 : 3;  /* operand planes / side */
    const int nout = four ? 4 : 2;                    /* residue planes        */
    const int ncbuf = four ? 4 : nop;
    double *Ad[3] = {0}, *Bd[3] = {0}, *Cd[4] = {0};
    uint32_t *res[4] = {0};
    uint32_t *pwtab = NULL;
    int obl_save = -1;
    oz2_zprof pr; memset(&pr, 0, sizeof pr);
    double T0 = oz2_wtime(), tt;
    int rc = 0;

    if (K > OZ2_KMAX) { fprintf(stderr, "oz2z: K=%zu exceeds OZ2_KMAX\n", K); return -2; }
    /* INT8 plan on a machine whose matrix engine is actually usable: run it
     * there (oz2_zi8.c).  If the engine is missing -- an x86 CPU without AMX,
     * or a kernel that refuses XTILEDATA -- fall back to DGEMM rather than
     * failing, exactly as the real driver does, and say so once.
     * OZ2_ZFORCE_F64=1 forces the fallback for A/B comparisons. */
    int use_i8 = 0;
    if (c->backend == OZ2_AMX_INT8) {
        const char *fz = getenv("OZ2_ZFORCE_F64");
        use_i8 = (oz2_amx_enable() == 0) && !(fz && atoi(fz));
        if (!use_i8) {
            static int warned = 0;
            if (!warned) {
                fprintf(stderr, "oz2z: no usable INT8 matrix engine; "
                                "running the INT8 plan on DGEMM\n");
                warned = 1;
            }
        }
    }
    if (!use_i8 &&
        (uint64_t)K * (uint64_t)c->mmax * (uint64_t)c->mmax > (1ULL << 55)) {
        fprintf(stderr, "oz2z: FP64 modulus bound violated\n"); return -2;
    }

    /* ---- 1. mpc_t -> shared (4M: independent) exponent significands ----- */
    tt = oz2_wtime();
    oz2_digmat DAr, DAi, DBr, DBi;
    if (oz2_zdigmat_A(&DAr, &DAi, M, K, A, lda, t, nd, !four) < 0) return -1;
    if (oz2_zdigmat_B(&DBr, &DBi, K, N, B, ldb, t, nd, !four) < 0) {
        oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi); return -1;
    }
    pr.t_split = oz2_wtime() - tt;

    /* ---- 2. buffers ----------------------------------------------------- */
    pwtab = (uint32_t *)oz2_alloc((size_t)L * nd * sizeof(uint32_t));
    if (!pwtab) { rc = -1; goto done; }
    if (!use_i8 && !four && oz2_gpu_active()) {
        for (int l = 0; l < L; l++) oz2_zpow16_table(c->mod[l].m, nd, pwtab + (size_t)l * nd);
        uint32_t *gr0 = (uint32_t *)oz2_gpu_pinned(0, resz * sizeof(uint32_t));
        uint32_t *gr1 = (uint32_t *)oz2_gpu_pinned(1, resz * sizeof(uint32_t));
        oz2g_mod *gm = (oz2g_mod *)malloc((size_t)L * sizeof(oz2g_mod));
        if (!gr0 || !gr1 || !gm) { free(gm); rc = -1; goto done; }
        for (int l = 0; l < L; l++) {
            gm[l].m = c->mod[l].m;
            gm[l].kind = zc->zm[l].two_m ? OZ2G_Z2M : OZ2G_Z3M;
            gm[l].inv2 = (int64_t)zc->zm[l].inv2; gm[l].inv2j = (int64_t)zc->zm[l].inv2j;
            pr.planes += zc->zm[l].two_m ? 2 : 3;
            pr.gemm_ops += (zc->zm[l].two_m ? 4.0 : 6.0) * (double)M * (double)N * (double)K;
        }
        if (!getenv("OZ2_GPU_HOSTCRT")) {
            uint32_t *mm = (uint32_t *)malloc((size_t)L * 4), *ui = (uint32_t *)malloc((size_t)L * 4),
                     *jr = (uint32_t *)malloc((size_t)L * 4);
            for (int l = 0; l < L; l++) { mm[l] = c->mod[l].m; ui[l] = c->mod[l].uinv; jr[l] = zc->zm[l].j; }
            oz2g_crt cr = { L, (int)nd, (int)c->np, c->n32, mm, ui, c->Mi32, c->P32, c->Ph32, pwtab };
            oz2g_dig gA[2] = { { DAr.dig, DAr.sgn }, { DAi.dig, DAi.sgn } };
            oz2g_dig gB[2] = { { DBr.dig, DBr.sgn }, { DBi.dig, DBi.sgn } };
            uint64_t *xr = NULL, *xi = NULL; int8_t *sr = NULL, *si = NULL;
            tt = oz2_wtime();
            int grc = oz2_gpu_gemm_full(1, &cr, gm, jr, M, N, K, gA, gB, &xr, &sr, &xi, &si, NULL);
            pr.t_gemm += oz2_wtime() - tt;
            free(mm); free(ui); free(jr);
            if (grc < 0) { free(gm); rc = -1; goto done; }
            if (grc == 0) {
                free(gm);
                tt = oz2_wtime();
                const mp_size_t np = c->np;
#pragma omp parallel for schedule(static)
                for (long i = 0; i < (long)M; i++)
                    for (size_t j = 0; j < N; j++) {
                        size_t e = (size_t)i * N + j;
                        mpfr_exp_t ex = DAr.e[i] + DBr.e[j] - 2 * (mpfr_exp_t)t;
                        mpc_ptr z = C[i * ldc + j];
                        zstore_mpfr(mpc_realref(z), (mp_limb_t *)xr + e * np, np, sr[e], ex);
                        zstore_mpfr(mpc_imagref(z), (mp_limb_t *)xi + e * np, np, si[e], ex);
                    }
                pr.t_crt = oz2_wtime() - tt;
                pr.t_total = oz2_wtime() - T0;
                if (opts && opts->verbose)
                    fprintf(stderr, "  [oz2z %-12s GPU] split %.3f  gpu(res+gemm+red+crt) %.3f  store %.3f  total %.3f\n",
                            oz2_zmethod_name(zc->method), pr.t_split, pr.t_gemm, pr.t_crt, pr.t_total);
                goto done;
            }
        }
        zgpu_arg ga = { &DAr, &DAi, &DBr, &DBi, M, N, K, zc, pwtab };
        tt = oz2_wtime();
        rc = oz2_gpu_modloop(L, gm, M, N, K, nop, nop, 1, 0, 1, zgpu_fill, &ga, gr0, gr1, NULL);
        pr.t_gemm += oz2_wtime() - tt;
        free(gm);
        if (rc) goto done;
        tt = oz2_wtime();
        oz2_zcrt_shared(c, M, N, gr0, gr1, DAr.e, DBr.e, t, C, ldc);
        pr.t_crt = oz2_wtime() - tt;
        pr.t_total = oz2_wtime() - T0;
        if (opts && opts->verbose)
            fprintf(stderr, "  [oz2z %-12s GPU] split %.3f  res+gemm+red %.3f  crt %.3f  total %.3f\n",
                    oz2_zmethod_name(zc->method), pr.t_split, pr.t_gemm, pr.t_crt, pr.t_total);
        goto done;
    }
    if (!use_i8) {
        for (int p = 0; p < nop; p++) {
            Ad[p] = (double *)oz2_alloc(M * K * sizeof(double));
            Bd[p] = (double *)oz2_alloc(K * N * sizeof(double));
            if (!Ad[p] || !Bd[p]) { rc = -1; goto done; }
        }
        for (int p = 0; p < ncbuf; p++) {
            Cd[p] = (double *)oz2_alloc(M * N * sizeof(double));
            if (!Cd[p]) { rc = -1; goto done; }
        }
    }
    for (int p = 0; p < nout; p++) {
        res[p] = (uint32_t *)oz2_alloc(resz * sizeof(uint32_t));
        if (!res[p]) { rc = -1; goto done; }
        /* Only the tail of the last block is never written by the modulus
         * loop; zero it so the CRT never reads uninitialised residues. */
        if (nblk) memset(res[p] + (nblk - 1) * (size_t)L * OZ2_BS, 0,
                         (size_t)L * OZ2_BS * sizeof(uint32_t));
    }
    for (int l = 0; l < L; l++) oz2_zpow16_table(c->mod[l].m, nd, pwtab + (size_t)l * nd);

    if (use_i8) {
        uint32_t *const rp[4] = { res[0], res[1], res[2], res[3] };
        rc = oz2_zgemm_i8_run(zc, M, N, K, &DAr, &DAi, &DBr, &DBi, pwtab, rp, &pr);
        if (rc) goto done;
        goto crt;
    }

    obl_save = openblas_get_num_threads();
    openblas_set_num_threads(1);

    /* ---- 3. modulus loop ------------------------------------------------ */
    for (int l = 0; l < L; l++) {
        const oz2_mod *md = &c->mod[l];
        const uint32_t *pw = pwtab + (size_t)l * nd;

        if (four) {
            tt = oz2_wtime();
            oz2_residue_dense_A(&DAr, M, K, md, pw, Ad[0]);
            oz2_residue_dense_A(&DAi, M, K, md, pw, Ad[1]);
            oz2_residue_dense_B(&DBr, K, N, md, pw, Bd[0]);
            oz2_residue_dense_B(&DBi, K, N, md, pw, Bd[1]);
            pr.t_res += oz2_wtime() - tt;

            tt = oz2_wtime();
            oz2_zdgemm(M, N, K, Ad[0], Bd[0], Cd[0]);   /* Ar Br */
            oz2_zdgemm(M, N, K, Ad[1], Bd[1], Cd[1]);   /* Ai Bi */
            oz2_zdgemm(M, N, K, Ad[0], Bd[1], Cd[2]);   /* Ar Bi */
            oz2_zdgemm(M, N, K, Ad[1], Bd[0], Cd[3]);   /* Ai Br */
            pr.t_gemm += oz2_wtime() - tt;
            pr.planes += 4;
            pr.gemm_ops += 8.0 * (double)M * (double)N * (double)K;

            tt = oz2_wtime();
            for (int p = 0; p < 4; p++) zreduce_1(M, N, L, l, Cd[p], md, res[p]);
            pr.t_red += oz2_wtime() - tt;
        } else if (zc->zm[l].two_m) {
            tt = oz2_wtime();
            oz2_zres_2m_A(&DAr, &DAi, M, K, md, pw, zc->zm[l].j, Ad[0], Ad[1]);
            oz2_zres_2m_B(&DBr, &DBi, K, N, md, pw, zc->zm[l].j, Bd[0], Bd[1]);
            pr.t_res += oz2_wtime() - tt;

            tt = oz2_wtime();
            oz2_zdgemm(M, N, K, Ad[0], Bd[0], Cd[0]);   /* Ahat   Bhat   */
            oz2_zdgemm(M, N, K, Ad[1], Bd[1], Cd[1]);   /* Acheck Bcheck */
            pr.t_gemm += oz2_wtime() - tt;
            pr.planes += 2;
            pr.gemm_ops += 4.0 * (double)M * (double)N * (double)K;

            tt = oz2_wtime();
            zreduce_2m(M, N, L, l, Cd[0], Cd[1], md, &zc->zm[l], res[0], res[1]);
            pr.t_red += oz2_wtime() - tt;
        } else {
            tt = oz2_wtime();
            oz2_zres_3m_A(&DAr, &DAi, M, K, md, pw, Ad[0], Ad[1], Ad[2]);
            oz2_zres_3m_B(&DBr, &DBi, K, N, md, pw, Bd[0], Bd[1], Bd[2]);
            pr.t_res += oz2_wtime() - tt;

            tt = oz2_wtime();
            oz2_zdgemm(M, N, K, Ad[0], Bd[0], Cd[0]);   /* Ar Br          */
            oz2_zdgemm(M, N, K, Ad[1], Bd[1], Cd[1]);   /* Ai Bi          */
            oz2_zdgemm(M, N, K, Ad[2], Bd[2], Cd[2]);   /* (Ar+Ai)(Br+Bi) */
            pr.t_gemm += oz2_wtime() - tt;
            pr.planes += 3;
            pr.gemm_ops += 6.0 * (double)M * (double)N * (double)K;

            tt = oz2_wtime();
            zreduce_3m(M, N, L, l, Cd[0], Cd[1], Cd[2], md, res[0], res[1]);
            pr.t_red += oz2_wtime() - tt;
        }
    }

    for (int p = 0; p < 3; p++) { oz2_free(Ad[p]); Ad[p] = NULL;
                                  oz2_free(Bd[p]); Bd[p] = NULL; }
    for (int p = 0; p < 4; p++) { oz2_free(Cd[p]); Cd[p] = NULL; }
    openblas_set_num_threads(obl_save); obl_save = -1;

    /* ---- 4. CRT + output ------------------------------------------------ */
crt:
    tt = oz2_wtime();
    if (!four) {
        oz2_zcrt_shared(c, M, N, res[0], res[1], DAr.e, DBr.e, t, C, ldc);
    } else {
        const mpfr_exp_t *EA[4] = { DAr.e, DAi.e, DAr.e, DAi.e };
        const mpfr_exp_t *EB[4] = { DBr.e, DBi.e, DBi.e, DBr.e };
        zcrt_4m(c, M, N, res, EA, EB, t, C, ldc);
    }
    pr.t_crt = oz2_wtime() - tt;
    pr.t_total = oz2_wtime() - T0;

    if (opts && opts->verbose)
        fprintf(stderr, "  [oz2z %-12s] split %.3f  res %.3f  gemm %.3f "
                        "(%.1f Gflop/s, %d planes)  red %.3f  crt %.3f  total %.3f\n",
                oz2_zmethod_name(zc->method), pr.t_split, pr.t_res, pr.t_gemm,
                pr.t_gemm > 0 ? pr.gemm_ops / pr.t_gemm * 1e-9 : 0.0, pr.planes,
                pr.t_red, pr.t_crt, pr.t_total);

done:
    if (obl_save >= 0) openblas_set_num_threads(obl_save);
    for (int p = 0; p < 3; p++) { oz2_free(Ad[p]); oz2_free(Bd[p]); }
    for (int p = 0; p < 4; p++) { oz2_free(Cd[p]); oz2_free(res[p]); }
    oz2_free(pwtab);
    oz2_digmat_clear(&DAr); oz2_digmat_clear(&DAi);
    oz2_digmat_clear(&DBr); oz2_digmat_clear(&DBi);
    if (prof) *prof = pr;
    return rc;
}

int oz2_zgemm_ctx_prof(oz2_zctx *zc,
                       size_t M, size_t N, size_t K,
                       const mpc_t *A, size_t lda,
                       const mpc_t *B, size_t ldb,
                       mpc_t *C, size_t ldc,
                       const oz2_opts *opts, oz2_zprof *prof)
{
    if (!zc || !zc->rc) return -2;
    if (M == 0 || N == 0 || K == 0) return 0;
    return zgemm_run(zc, M, N, K, A, lda, B, ldb, C, ldc, opts, prof);
}

int oz2_zgemm_ctx(oz2_zctx *zc,
                  size_t M, size_t N, size_t K,
                  const mpc_t *A, size_t lda,
                  const mpc_t *B, size_t ldb,
                  mpc_t *C, size_t ldc,
                  const oz2_opts *opts)
{
    return oz2_zgemm_ctx_prof(zc, M, N, K, A, lda, B, ldb, C, ldc, opts, NULL);
}

int oz2_zgemm(size_t M, size_t N, size_t K,
              const mpc_t *A, size_t lda,
              const mpc_t *B, size_t ldb,
              mpc_t *C, size_t ldc,
              oz2_zmethod mth, const oz2_opts *opts)
{
    oz2_opts def;
    if (!opts) { oz2_opts_default(&def); def.backend = OZ2_FP64; opts = &def; }
    unsigned t = opts->t_bits;
    if (t == 0) {
        unsigned p = (unsigned)mpfr_get_prec(mpc_realref(C[0]));
        unsigned g = opts->guard_bits ? opts->guard_bits : 16;
        t = p + g + (unsigned)ceil(log2((double)K));
    }
    oz2_zctx *zc = oz2_zctx_new_opts(M, N, K, t, opts, mth);
    if (!zc) { fprintf(stderr, "oz2z: cannot build a %s context for t=%u\n",
                       oz2_zmethod_name(mth), t); return -1; }
    if (opts->verbose) oz2_zctx_report(zc, stderr);
    int rc = oz2_zgemm_ctx(zc, M, N, K, A, lda, B, ldb, C, ldc, opts);
    oz2_zctx_free(zc);
    return rc;
}

/* ----------------------------------------------------------- MPC reference */
void oz2_zgemm_ref(size_t M, size_t N, size_t K,
                   const mpc_t *A, size_t lda,
                   const mpc_t *B, size_t ldb,
                   mpc_t *C, size_t ldc, mpfr_prec_t extra)
{
    mpfr_prec_t p = mpfr_get_prec(mpc_realref(C[0]));
#pragma omp parallel
    {
        mpc_t acc, tv;
        mpc_init2(acc, p + extra); mpc_init2(tv, p + extra);
#pragma omp for schedule(static)
        for (long i = 0; i < (long)M; i++)
            for (size_t j = 0; j < N; j++) {
                mpc_set_ui(acc, 0, MPC_RNDNN);
                for (size_t k = 0; k < K; k++) {
                    mpc_mul(tv, A[(size_t)i * lda + k], B[k * ldb + j], MPC_RNDNN);
                    mpc_add(acc, acc, tv, MPC_RNDNN);
                }
                mpc_set(C[(size_t)i * ldc + j], acc, MPC_RNDNN);
            }
        mpc_clear(acc); mpc_clear(tv);
    }
}
