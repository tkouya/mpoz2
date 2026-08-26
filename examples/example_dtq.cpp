/* SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 Tomonori Kouya
 * Part of mpoz2 -- Multiple Precision Ozaki scheme II.
 * https://github.com/tkouya/mpoz2
 */
/* example_dtq.cpp -- interoperability with the dtq library.
 *
 * mpoz2 never includes a dtq header.  dtq's dd_real / td_real / qd_real hold
 * their components in a contiguous double x[nc], so an array of them *is* an
 * array of double[nc] and can be handed to oz2_gemm_{dd,td,qd} directly, with
 * no conversion and no copy.  This program checks that against a naive
 * qd_real GEMM.
 *
 * Build:  make dtq-example DTQ_PREFIX=/usr/local
 */
#include <qd/qd_real.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
extern "C" {
#include "mpoz2.h"
}

int main(int argc, char **argv)
{
    const size_t n = (argc > 1) ? (size_t)atol(argv[1]) : 128;

    std::vector<qd_real> A(n * n), B(n * n), C(n * n), R(n * n);
    for (size_t i = 0; i < n * n; i++) {
        A[i] = qd_real(drand48() * 2.0 - 1.0);
        B[i] = qd_real(drand48() * 2.0 - 1.0);
    }

    /* qd_real stores its four components as a contiguous double x[4], so the
     * array can be reinterpreted as double(*)[4] with no conversion. */
    oz2_opts opts;
    oz2_opts_default(&opts);
    int rc = oz2_gemm_qd(n, n, n,
                         reinterpret_cast<const double (*)[4]>(A.data()), n,
                         reinterpret_cast<const double (*)[4]>(B.data()), n,
                         reinterpret_cast<double (*)[4]>(C.data()), n, &opts);
    if (rc != 0) { fprintf(stderr, "oz2_gemm_qd failed (rc=%d)\n", rc); return 1; }

    /* naive reference */
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            qd_real acc = 0.0;
            for (size_t k = 0; k < n; k++) acc += A[i * n + k] * B[k * n + j];
            R[i * n + j] = acc;
        }

    double worst = 0.0;
    for (size_t e = 0; e < n * n; e++) {
        double d = std::abs(to_double(C[e] - R[e]));
        double r = std::abs(to_double(R[e]));
        if (r > 0.0 && d / r > worst) worst = d / r;
    }
    printf("n=%zu  max relative difference vs naive qd_real GEMM: %.3e\n", n, worst);
    printf("(mpoz2 rounds once, the naive GEMM rounds at each of the %zu\n"
           " multiply-adds, so any difference is at the level of the naive\n"
           " implementation's accumulated rounding, not of mpoz2's.)\n", n);
    return 0;
}
