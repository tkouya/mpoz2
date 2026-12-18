#!/bin/sh
# SPDX-License-Identifier: BSD-3-Clause
# Run the complex Ozaki-II benchmark suite and drop the raw output in results/.
#
#   sh bench/run_all.sh [results_dir]
#
# Each run is independent; re-run a single line to refresh one table.
set -e
OUT=${1:-results}
mkdir -p "$OUT"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$(nproc)}
export OMP_PROC_BIND=close
export OMP_PLACES=cores

echo "== modulus capacity =="
for K in 128 512 4096; do
    ./bench/zmod_capacity $K > "$OUT/zmod_capacity_K$K.txt"
done

echo "== ZGEMM sweep: 2M vs 3M vs 4M =="
./bench/bench_zgemm 512,1024,2048,4096 106,212,424 0.5 > "$OUT/zgemm_sweep.txt"

echo "== the exponent-range axis (phi) and what it costs the 2M plan =="
./bench/zphi_scan 512 212 > "$OUT/zphi_scan.txt"

echo "== LU: panel-width sweep =="
: > "$OUT/zlu_panel.txt"
./bench/bench_zlu panel 1024 212 0 >> "$OUT/zlu_panel.txt"
./bench/bench_zlu panel 2048 212 0 >> "$OUT/zlu_panel.txt"

echo "== LU: the five matrix families =="
./bench/bench_zlu kappa    512,1024 212 256 > "$OUT/zlu_kappa.txt"
./bench/bench_zlu kms      512,1024 212 256 > "$OUT/zlu_kms.txt"
./bench/bench_zlu cauchy   512      212 256 > "$OUT/zlu_cauchy.txt"
./bench/bench_zlu phi      512,1024 212 256 > "$OUT/zlu_phi.txt"
./bench/bench_zlu nearreal 512      212 256 > "$OUT/zlu_nearreal.txt"
./bench/bench_zlu extra    256      212  64 > "$OUT/zlu_extra.txt"

echo "== LU: precision ladder on randsvd (DD -> TD -> QD -> beyond) =="
./bench/bench_zlu kappa 512 106,212,424 256 > "$OUT/zlu_prec.txt"

echo "== HERK: 2M vs the symmetry-aware 3M/4M =="
./bench/bench_zherk herk 512,1024,2048,4096 106,212 1.0   > "$OUT/zherk_square.txt"
./bench/bench_zherk herk 1024,2048,4096     212     0.125 > "$OUT/zherk_thin.txt"

echo "== Cholesky: panel-width sweep and the HPD families =="
./bench/bench_zherk potrf  1024,2048 212     > "$OUT/zpotrf_panel.txt"
./bench/bench_zherk family 512,1024  212 128 > "$OUT/zpotrf_family.txt"

echo "done; see $OUT/"
