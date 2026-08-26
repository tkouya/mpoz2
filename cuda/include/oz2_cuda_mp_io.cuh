/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
// oz2_cuda_mp_io.cuh -- host-side I/O bridges for the GPU Ozaki-II GEMM
// (oz2_cuda.cuh), Phase 5 of doc/oz2_gemm_lib_note.tex:
//   MPFR arbitrary precision  <->  cu_freal<PB>   (mpfr_to_cu_freal / cu_freal_to_mpfr)
//   MPFR arbitrary precision  <->  gdd_real/gtd_real/gqd_real (gdtq types)
//       (expansion_to_mpfr / expansion_from_mpfr -- identical algorithm to
//        src/oz2_mp_io.c on the CPU side; no gdtq/MPC_CUDA function is
//        needed for this direction, only the type layout)
//
// MPFR<->cu_freal both run on the HOST (cu_fadd/cu_fmul/from_double/
// to_double are __host__ __device__, cf. /usr/local/include/mpc_cuda/
// cu_freal.cuh), by decomposing into ceil(PB/53) doubles the same way the
// CPU DD/TD/QD conversion decomposes into ceil(n*53/53)=n doubles -- this
// keeps the GPU I/O boundary symmetric with the CPU one and needs no new
// device kernels.
//
// Copyright (C) 2026 Tomonori Kouya
#ifndef OZ2_CUDA_MP_IO_CUH
#define OZ2_CUDA_MP_IO_CUH

#include <mpfr.h>
#include "mpc_cuda/cu_freal.cuh"

using cu_fp::cu_freal;

// ---- MPFR <-> cu_freal<PB> (host only) ------------------------------------
template<int PB>
static void mpfr_to_cu_freal(cu_freal<PB>& out, mpfr_srcptr v)
{
    typedef cu_freal<PB> F;
    if (mpfr_zero_p(v)) { out.set_zero(); return; }
    const int n = (PB + 52) / 53;               // ceil(PB/53) doubles cover >= PB bits
    mpfr_t r; mpfr_init2(r, mpfr_get_prec(v) + 64);
    mpfr_set(r, v, MPFR_RNDN);
    F acc; acc.set_zero();
    for (int i = 0; i < n; i++) {
        double d = mpfr_get_d(r, MPFR_RNDN);
        if (d != 0.0) acc = cu_fp::cu_fadd<PB>(acc, F::from_double(d));
        mpfr_sub_d(r, r, d, MPFR_RNDN);          // exact
    }
    mpfr_clear(r);
    out = acc;
}

template<int PB>
static void cu_freal_to_mpfr(mpfr_ptr v, const cu_freal<PB>& x)
{
    typedef cu_freal<PB> F;
    mpfr_t acc; mpfr_init2(acc, mpfr_get_prec(v) + 64);
    mpfr_set_zero(acc, 1);
    if (!x.is_zero()) {
        F r = x;
        const int n = (PB + 52) / 53;
        for (int i = 0; i < n && !r.is_zero(); i++) {
            double d = r.to_double();
            mpfr_add_d(acc, acc, d, MPFR_RNDN);   // exact
            F neg = F::from_double(d);
            if (!neg.is_zero()) neg.sign = -neg.sign;
            r = cu_fp::cu_fadd<PB>(r, neg);       // exact (r -= d)
        }
    }
    mpfr_set(v, acc, MPFR_RNDN);
    mpfr_clear(acc);
}

// ---- MPFR <-> gdtq expansion types (double[2]/[3]/[4], no gdtq call) ------
// identical algorithm to src/oz2_mp_io.c's oz2_expansion_{to,from}_mpfr.
static void oz2_cuda_expansion_from_mpfr(double *x, int n, mpfr_srcptr v)
{
    mpfr_t r;
    mpfr_init2(r, mpfr_get_prec(v) + 64);
    mpfr_set(r, v, MPFR_RNDN);
    for (int i = 0; i < n; i++) {
        x[i] = mpfr_get_d(r, MPFR_RNDN);
        if (i + 1 < n) mpfr_sub_d(r, r, x[i], MPFR_RNDN);
    }
    mpfr_clear(r);
}

static void oz2_cuda_expansion_to_mpfr(mpfr_ptr v, const double *x, int n)
{
    mpfr_t acc;
    mpfr_init2(acc, mpfr_get_prec(v) + 64);
    mpfr_set_d(acc, x[0], MPFR_RNDN);
    for (int i = 1; i < n; i++) mpfr_add_d(acc, acc, x[i], MPFR_RNDN);
    mpfr_set(v, acc, MPFR_RNDN);
    mpfr_clear(acc);
}

#endif // OZ2_CUDA_MP_IO_CUH
