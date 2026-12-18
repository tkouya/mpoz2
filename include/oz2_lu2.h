/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 */
/* oz2_lu2.h -- LU with partial pivoting where, besides the Schur update,
 * the panel factorisation and the U12 triangular solve also go through
 * Ozaki scheme II.
 *
 *  panel = OZ2_PANEL_CLASSIC : the original right-looking MPFR panel
 *          OZ2_PANEL_PRED    : (1) predict the pivot rows by GEPP in a low
 *              precision p_lo, chosen adaptively from the cancellation depth
 *              seen in that run; (2) factor the selected b x b block
 *              B_t = L_t U_t at the target precision without pivoting, with
 *              the triangular inverses L_t^{-1}, U_t^{-1} built recursively
 *              by Ozaki-II products; (3) L_b = B_b U_t^{-1} by one Ozaki-II
 *              GEMM; (4) verify that every computed multiplier (strict
 *              lower part of L_t and all of L_b) satisfies |l_ij| <= tau,
 *              i.e. threshold partial pivoting: in exact arithmetic every
 *              pivot is within a factor tau of the largest candidate of its
 *              column, so the rows may differ from those of GEPP when
 *              candidates are nearly equal, but the growth factor obeys
 *              (1 + tau)^(n-1); fall back to the classic panel otherwise.
 *  trsm  = OZ2_TRSM_CLASSIC  : U12 by rank-1 MPFR updates
 *          OZ2_TRSM_INV      : U12 = L_t^{-1} A12 by one Ozaki-II GEMM
 */
#ifndef OZ2_LU2_H
#define OZ2_LU2_H
#include "oz2.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { OZ2_PANEL_CLASSIC = 0, OZ2_PANEL_PRED = 1 } oz2_panel_mode;
typedef enum { OZ2_TRSM_CLASSIC = 0, OZ2_TRSM_INV = 1 } oz2_trsm_mode;
/* OZ2_FORM_RIGHT: right-looking, one (n-r0)^2 x b Schur update per panel.
 * OZ2_FORM_CROUT: left-looking (Crout); before panel j its block column and
 *   block row are updated by all previous panels at once (inner dim k0).
 *   Ozaki-II pays a CRT per output element, so touching every element
 *   about twice with a large K beats touching it n/b times with K = b.   */
enum { OZ2_ENGINE_OZ2 = 0, OZ2_ENGINE_OZ1 = 1, OZ2_ENGINE_STRASSEN = 2 };
typedef enum { OZ2_FORM_RIGHT = 0, OZ2_FORM_CROUT = 1 } oz2_lu_form;

typedef struct {
    oz2_panel_mode panel;
    oz2_trsm_mode  trsm;
    oz2_lu_form    form;
    size_t   nb_outer;  /* RIGHT form: outer block width B (0 => B = b).  The
                           inner panels of width b are predicted/factored;
                           the trailing update outside the outer block has
                           inner dimension B.                               */
    size_t   leaf;      /* leaf width of the recursive LU/inverse (default 256) */
    unsigned plo;       /* initial pivot-prediction precision, 0 = auto (128)  */
    unsigned plo_margin;/* required bits above the observed cancellation (128) */
    double   tau;       /* acceptance bound on max|l_ij| (default 1 + 2^-20)   */
    size_t   kmin;      /* products with K < kmin stay in MPFR (default 8)     */
    int      xbits;     /* extra working bits for B_t = L_t U_t, the inverses
                           and L_b: -1 = auto (observed cancellation depth),
                           0 = none, > 0 fixed                               */
    int      verbose;
    int      engine;    /* GEMM engine of every product: 0 = Ozaki-II (default),
                           1 = Ozaki-I (binary64 slices, src/oz1_gemm.c),
                           2 = Strassen in MPFR (accuracy experiments)       */
} oz2_lu2_opts;

typedef struct {
    double t_pred;      /* low-precision pivot prediction                     */
    double t_fact;      /* B_t = L_t U_t and the triangular inverses          */
    double t_lb;        /* L_b = B_b U_t^{-1} + verification                  */
    double t_panel_classic; /* classic panel (mode CLASSIC, or fallbacks)    */
    double t_laswp;
    double t_trsm;
    double t_schur;     /* right-looking: Schur updates; Crout: the block
                           column and block row updates                    */
    double t_total;
    int    npanel, nfallback, nretry;
    unsigned plo_max;   /* largest prediction precision used                  */
    unsigned plo_last;  /* (internal) precision accepted for the last panel   */
    double maxl;        /* largest |l_ij| accepted (as a double)              */
} oz2_lu2_stats;

void oz2_lu2_opts_default(oz2_lu2_opts *o);

int oz2_lu2(size_t n, mpfr_t *A, size_t lda, int *ipiv, size_t b,
            const oz2_opts *opts, const oz2_lu2_opts *lo, oz2_lu2_stats *st);

#ifdef __cplusplus
}
#endif
#endif
