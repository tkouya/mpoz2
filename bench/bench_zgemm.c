/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* bench_zgemm.c -- complex Ozaki-II GEMM: 2M vs 3M vs 4M.
 *
 *   ./bench/bench_zgemm [sizes] [precs] [phi] [backend]
 *
 *     sizes    comma-separated square sizes,  default 512,1024
 *     precs    comma-separated precisions,    default 106,212
 *     phi      ozrand exponent spread,        default 0.5
 *     backend  fp64 (default) or int8
 *
 * The three methods reconstruct the same exact integers and round once, so
 * the results are bit-identical and only the cost differs; the run therefore
 * reports timings and checks the bit-identity rather than an error.  The
 * `gemm' column is the real GEMM part alone -- the O(n^3) term the plane
 * count acts on -- and is what the 3/2 (2M vs 3M) prediction applies to.
 * The `total' column additionally carries the O(n^2) conversion costs, which
 * are the same for both methods and therefore dilute the advantage.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "oz2_complex.h"
#include "zmatgen.h"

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

/* C and R bit-identical? */
static int same_matrix(const mpc_t *C, const mpc_t *R, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (mpfr_cmp(mpc_realref(C[i]), mpc_realref(R[i])) != 0 ||
            mpfr_cmp(mpc_imagref(C[i]), mpc_imagref(R[i])) != 0) return 0;
    return 1;
}

int main(int argc, char **argv)
{
    long sizes[16], precs[16];
    int ns = parse_list(argc > 1 ? argv[1] : "512,1024", sizes, 16);
    int np = parse_list(argc > 2 ? argv[2] : "106,212",  precs, 16);
    double phi = (argc > 3) ? atof(argv[3]) : 0.5;
    int int8 = (argc > 4 && strcmp(argv[4], "int8") == 0);
    int nthr = 1;
#ifdef _OPENMP
    nthr = omp_get_max_threads();
#endif

    printf("# complex Ozaki-II GEMM: 2M vs 3M vs 4M   (%s back-end)\n",
           int8 ? "INT8" : "binary64");
    printf("# C = A*B, square n, guard=16, ozrand phi=%g, %d threads\n", phi, nthr);
    printf("# times in seconds; 'gemm' is the real-GEMM part alone\n\n");
    printf("     n   prec  method    L plane     split      res     gemm"
           "      red      crt      total    vs 3M  TFlop/s\n");

    /* The hybrid is included because on the INT8 back-end the pure-2M plan
     * has to buy its = 1 (mod 4) moduli partly from the expensive two-limb
     * table, and the planner can do better by mixing in 3M moduli. */
    const oz2_zmethod MTH[4] = { OZ2_Z4M, OZ2_Z3M, OZ2_Z2M, OZ2_Z2M_HYBRID };

    for (int ip = 0; ip < np; ip++) {
        unsigned p = (unsigned)precs[ip];
        for (int is = 0; is < ns; is++) {
            size_t n = (size_t)sizes[is];
            zmat_opts oa, ob;
            zmat_opts_default(&oa, ZMAT_OZRAND);
            oa.phi_r = oa.phi_i = phi; oa.seed = 20260923u;
            ob = oa; ob.seed = 20260924u;

            mpc_t *A = zalloc(n * n, p), *B = zalloc(n * n, p);
            mpc_t *C = zalloc(n * n, p), *R = zalloc(n * n, p);
            zmat_gen(A, n, n, &oa);
            zmat_gen(B, n, n, &ob);

            int reps = (n <= 1024) ? 5 : (n <= 2048 ? 3 : 1);
            /* 3M is measured first so that every row can carry its ratio
             * against it; the rows are printed in the 4M/3M/2M order. */
            const int ORD[4] = { 1, 0, 2, 3 };
            oz2_zprof best[4]; int Lm[4], plm[4], have[4] = {0,0,0,0};
            memset(best, 0, sizeof best);
            for (int io = 0; io < 4; io++) {
                int im = ORD[io];
                oz2_opts opts; oz2_opts_default(&opts);
                opts.backend = int8 ? OZ2_AMX_INT8 : OZ2_FP64;
                opts.guard_bits = 16;
                unsigned t = p + 16u + (unsigned)ceil(log2((double)n));
                oz2_zctx *zc = oz2_zctx_new_opts(n, n, n, t, &opts, MTH[im]);
                if (!zc) { printf("#  (no %s context at p=%u)\n",
                                  oz2_zmethod_name(MTH[im]), p); continue; }
                for (int r = 0; r < reps; r++) {
                    oz2_zprof pr;
                    oz2_zgemm_ctx_prof(zc, n, n, n, A, n, B, n, C, n, &opts, &pr);
                    if (r == 0 || pr.t_total < best[im].t_total) best[im] = pr;
                }
                if (im == 1)
                    for (size_t i = 0; i < n * n; i++) mpc_set(R[i], C[i], MPC_RNDNN);
                else if (im >= 2 && !same_matrix(C, R, n * n))
                    printf("#  *** 2M and 3M disagree at n=%zu p=%u ***\n", n, p);
                Lm[im] = zc->rc->L; plm[im] = zc->zplanes; have[im] = 1;
                oz2_zctx_free(zc);
            }
            double t3 = have[1] ? best[1].t_total : 0.0;
            for (int im = 0; im < 4; im++) {
                if (!have[im]) continue;
                printf("%6zu%7u  %-6s%5d%6d%10.3f%9.3f%9.3f%9.3f%9.3f%11.3f"
                       "%8.3fx%9.3f\n",
                       n, p, im == 3 ? "hyb" : oz2_zmethod_name(MTH[im]),
                       Lm[im], plm[im],
                       best[im].t_split, best[im].t_res, best[im].t_gemm,
                       best[im].t_red, best[im].t_crt, best[im].t_total,
                       t3 > 0 ? t3 / best[im].t_total : 0.0,
                       best[im].t_gemm > 0
                           ? best[im].gemm_ops / best[im].t_gemm * 1e-12 : 0.0);
            }
            fflush(stdout);
            printf("\n");
            zfree(A, n * n); zfree(B, n * n); zfree(C, n * n); zfree(R, n * n);
        }
    }
    return 0;
}
