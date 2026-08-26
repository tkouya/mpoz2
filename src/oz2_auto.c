/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* oz2_auto.c -- backend auto-selection (Phase 6, doc/oz2_gemm_lib_note.tex
 * S6).  CPU: choose between OZ2_AMX_INT8 (== i8mm on this aarch64 build)
 * and OZ2_FP64, from the (N, target precision) crossover table already
 * measured on this machine (README.md, GB10 aarch64/i8mm section:
 * OzII-INT8 vs OzII-FP64 wall time at K=4096, N in {256,...,4096},
 * prec in {53,212,1024} bit).  This is a calibration table lookup, not an
 * analytic cost model: it is only as good as the (sparse) measured grid,
 * and it does not yet vary with K.  Nearest sample is used outside the
 * measured range.
 */
#include <stdlib.h>
#include "oz2.h"

struct oz2_cal_point { size_t n; unsigned p; oz2_backend b; };

/* winner at each measured (N, p) cell, from README.md's aarch64 table */
static const struct oz2_cal_point OZ2_CAL[] = {
    {256,   53, OZ2_AMX_INT8},   /* 0.003 vs 0.004 */
    {256,  212, OZ2_FP64},       /* 0.018 vs 0.010 */
    {256, 1024, OZ2_FP64},       /* 0.145 vs 0.076 */
    {512,   53, OZ2_AMX_INT8},   /* 0.024 vs 0.033 */
    {512,  212, OZ2_AMX_INT8},   /* 0.060 vs 0.063 */
    {512, 1024, OZ2_AMX_INT8},   /* 0.412 vs 0.426 */
    {1024,  53, OZ2_AMX_INT8},   /* 0.070 vs 0.112 */
    {1024, 212, OZ2_AMX_INT8},   /* 0.205 vs 0.241 */
    {1024,1024, OZ2_FP64},       /* 1.523 vs 1.380 */
    {2048,  53, OZ2_AMX_INT8},   /* 0.252 vs 0.464 */
    {2048, 212, OZ2_AMX_INT8},   /* 0.762 vs 1.289 */
    {2048,1024, OZ2_AMX_INT8},   /* 5.850 vs 6.910 */
    {4096,  53, OZ2_AMX_INT8},   /* 1.069 vs 3.460 */
    {4096, 212, OZ2_AMX_INT8},   /* 3.925 vs 8.708 */
};
#define OZ2_CAL_N (sizeof(OZ2_CAL)/sizeof(OZ2_CAL[0]))

oz2_backend oz2_auto_select(size_t N, unsigned p_bits)
{
    /* nearest-neighbour in log(N)+log(p) space over the measured grid */
    double best_d = -1.0;
    oz2_backend best = OZ2_AMX_INT8;
    double ln = (N > 0) ? (double)N : 1.0;
    double lp = (p_bits > 0) ? (double)p_bits : 1.0;
    for (size_t i = 0; i < OZ2_CAL_N; i++) {
        double dn = (double)OZ2_CAL[i].n, dp = (double)OZ2_CAL[i].p;
        /* log-scale distance: both axes span >1 decade */
        double d = 0.0, t;
        t = __builtin_log(ln) - __builtin_log(dn); d += t * t;
        t = __builtin_log(lp) - __builtin_log(dp); d += t * t;
        if (best_d < 0.0 || d < best_d) { best_d = d; best = OZ2_CAL[i].b; }
    }
    return best;
}
