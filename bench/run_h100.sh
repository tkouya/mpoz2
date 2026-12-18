#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# The complex Ozaki-II suite for an H100 machine (x86-64 host + NVIDIA H100).
#
#   sh bench/run_h100.sh [results_dir]        (default results/h100)
#   GPU_ONLY=1 sh bench/run_h100.sh           (just the GPU measurements)
#   CPU_ONLY=1 sh bench/run_h100.sh
#
# Same measurements as bench/run_gb10.sh, so the two can be tabulated side by
# side.  Build first:
#
#   make GMP_PREFIX=... BLAS_PREFIX=...          # libmpoz2.a
#   make check                                   # MUST pass before measuring
#   make bench
#   make -C cuda CUDA_ARCH=sm_90 MPC_CUDA_INC=... GDTQ_INC=...
#
# Every stage is independent: a stage that fails is reported and the rest
# still runs (an earlier version used `set -e' and lost the whole tail of the
# suite, including all the GPU numbers, to one failing CPU stage).  Each
# stage keeps its standard error in <name>.err, so a failure leaves evidence.
# The GPU stages run FIRST because GPU time is usually the scarce resource.
#
# Note on the CPU INT8 back-end: it needs AMX-INT8 (Sapphire Rapids or later).
# On an older Xeon/EPYC the library says so once (look in the .err files) and
# runs the INT8 *plan* on DGEMM, which is not a meaningful measurement.
# oz2_zherk()'s INT8 path is aarch64-only, so on x86-64 zherk_int8 always
# falls back -- that file is expected to carry the warning.
OUT=${1:-results/h100}
mkdir -p "$OUT"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
export OMP_PROC_BIND=close
export OMP_PLACES=cores

fail=0
run() {                      # run <name> <command...>
    name=$1; shift
    printf '  %-22s' "$name"
    if "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"; then
        if [ -s "$OUT/$name.err" ]; then
            echo "ok (note: $name.err is not empty)"
        else
            echo "ok"
        fi
    else
        rc=$?
        echo "*** FAILED (exit $rc), see $OUT/$name.err -- continuing"
        fail=$((fail + 1))
    fi
}

uname -a                                   >  "$OUT/env.txt"
(lscpu || true)                            >> "$OUT/env.txt" 2>/dev/null
(nvidia-smi || true)                       >> "$OUT/env.txt" 2>/dev/null
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"    >> "$OUT/env.txt"

if [ -z "$CPU_ONLY" ]; then
  if [ -x cuda/examples/oz2_zcuda_bench ]; then
    echo "== GPU: plans, correctness, GEMM and HERK =="
    run gpu_plan       ./cuda/examples/oz2_zcuda_bench plan 4096
    run gpu_check      ./cuda/examples/oz2_zcuda_bench check 128 256
    run gpu_zgemm      ./cuda/examples/oz2_zcuda_bench gemm 1024,2048,4096 128,256
    run gpu_zherk      ./cuda/examples/oz2_zcuda_bench herk 1024,2048,4096 128,256 1.0
    run gpu_zherk_thin ./cuda/examples/oz2_zcuda_bench herk 2048,4096 256 0.125
  fi
  if [ -x cuda/examples/gdtq_zbench ]; then
    echo "== GPU: gdtq multi-component complex GEMM / LU (the baseline) =="
    run gdtq_check    ./cuda/examples/gdtq_zbench check 64
    run gdtq_zgemm    ./cuda/examples/gdtq_zbench gemm 256,512,1024,2048
    run gdtq_zgemm_3m ./cuda/examples/gdtq_zbench gemm 1024 1
    run gdtq_zlu      ./cuda/examples/gdtq_zbench lu 256,512,1024 64
  else
    echo "== GPU: cuda/examples/oz2_zcuda_bench not built, skipping =="
    echo "   (make -C cuda CUDA_ARCH=sm_90 examples/oz2_zcuda_bench)"
  fi
fi
[ -n "$GPU_ONLY" ] && { echo "done (GPU only); see $OUT/"; exit 0; }

echo "== CPU: ZGEMM sweep, binary64 vs INT8 =="
run zgemm_fp64  ./bench/bench_zgemm 512,1024,2048,4096 106,212 0.5
run zgemm_int8  ./bench/bench_zgemm 512,1024,2048,4096 106,212 0.5 int8

echo "== CPU: HERK, binary64 and INT8 =="
run zherk_fp64  ./bench/bench_zherk herk 512,1024,2048,4096 106,212 1.0
run zherk_int8  ./bench/bench_zherk herk 512,1024,2048,4096 106,212 1.0 int8

echo "== CPU: LU panel sweep =="
run zlu_panel_fp64  ./bench/bench_zlu panel 1024 212 0
run zlu_panel_int8  ./bench/bench_zlu panel 1024 212 0 int8

echo "== CPU: LU over the kappa ladder =="
run zlu_kappa_fp64  ./bench/bench_zlu kappa 512,1024 212 256
run zlu_kappa_int8  ./bench/bench_zlu kappa 512,1024 212 256 int8

echo "== CPU: Cholesky =="
run zpotrf_panel   ./bench/bench_zherk potrf  1024 212
run zpotrf_family  ./bench/bench_zherk family 512  212 128

if [ -x bench/bench_zdtq ]; then
  echo "== CPU: dtq multi-component complex GEMM / LU (the baseline) =="
  run dtq_check    ./bench/bench_zdtq check 64
  run dtq_zgemm    ./bench/bench_zdtq gemm 256,512,1024,2048
  run dtq_zgemm_3m ./bench/bench_zdtq gemm 1024 1
  run dtq_zlu      ./bench/bench_zdtq lu 256,512,1024 64
else
  echo "== CPU: bench/bench_zdtq not built (needs dtq), skipping =="
  echo "   (make bench-dtq DTQ_PREFIX=...)"
fi

echo "== CPU: modulus capacity and the exponent-range axis =="
run zmod_capacity_K4096  ./bench/zmod_capacity 4096
run zphi_scan            ./bench/zphi_scan 512 212

if [ "$fail" -gt 0 ]; then
    echo "done with $fail failed stage(s); the rest is in $OUT/"
else
    echo "done; tar up $OUT/ and send it back"
fi
