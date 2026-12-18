# Building and running the complex Ozaki-II suite on an H100 machine

This tree contains the CPU library (`libmpoz2.a`), the complex 2M/3M/4M
implementation for both CPU back-ends, the CUDA implementation of the complex
scheme, the benchmark drivers and the report sources.  It was developed and
measured on an NVIDIA DGX Spark (GB10, aarch64); this file is the recipe for
reproducing the same measurements on an x86-64 host with an H100.

## 1. Dependencies

| Package | Why | Where the build looks |
|---|---|---|
| GMP, MPFR | the `mpfr_t` interface and the CRT | `GMP_PREFIX` (default `/usr/local`) |
| MPC | the `mpc_t` complex interface | `MPC_PREFIX` (defaults to `GMP_PREFIX`) |
| OpenBLAS (or any CBLAS) | `cblas_dgemm` for the binary64 back-end | `BLAS_PREFIX` (default `/usr/local` on x86-64) |
| CUDA 12+ with cuBLASLt | the GPU part | `nvcc` on `$PATH` |
| [MPC_CUDA](https://github.com/tkouya/mpc_cuda) | `cu_freal<PB>` / `cu_fcomplex<PB>` | `MPC_CUDA_INC` (default `/usr/local/include`) |
| [gdtq](https://github.com/tkouya/gdtq) | only for the *real* GPU examples | `GDTQ_INC` (default `/usr/local/include/gdtq`) |

A C11 compiler with OpenMP is required.  GCC 11+ or icx both work; on GCC 9
the `-march=sapphirerapids`/AMX intrinsics are missing, so use a newer one.

## 2. Build

```sh
make GMP_PREFIX=$HOME/local BLAS_PREFIX=/opt/OpenBLAS       # libmpoz2.a
make check                                                  # MUST pass
make bench                                                  # benchmark drivers
make -C cuda CUDA_ARCH=sm_90 MPC_CUDA_INC=$HOME/local/include \
             GDTQ_INC=$HOME/local/include/gdtq
```

`make check` is the gate for the CPU INT8 complex path: `test/test_zgemm`,
`test/test_zlu` and `test/test_zherk` all run the INT8 plan and compare
against an MPC reference, so a mistake in the x86-64 (AMX/VNNI) operand
packing shows up there.  That packing could not be exercised on the development machine (aarch64); it
has since been run on an AMX host and its 2M/3M results agree bit for bit,
but the `make check` comparison against the MPC reference has still not been
collected — please send that output too.  **If the INT8 tests fail, report it and rerun the
sweep with `OZ2_ZFORCE_F64=1` set**, which runs the INT8 *plan* on DGEMM and
keeps everything else meaningful.

Two GPU drivers are measured: `oz2_zcuda_bench` (Ozaki-II) and `gdtq_zbench`
(the gdtq multi-component baseline).  Both link `libmpoz2.a` and MPC because
they check themselves against the CPU library; `gdtq_zbench` additionally
needs gdtq.  Build them individually if the other dependencies are missing:

```sh
make -C cuda CUDA_ARCH=sm_90 examples/oz2_zcuda_bench
make -C cuda CUDA_ARCH=sm_90 examples/gdtq_zbench
```

**`gdtq_zbench` must be built with `-fmad=false`** (the Makefile rule does
it).  gdtq's expansion arithmetic is a chain of error-free transformations and
nvcc's default FMA contraction breaks them: on GB10 that cost `td` and `qd`
division about a hundred bits, silently.  `gdtq_zbench check 64` is the guard
— every type must come out at a few ulp.

**A prediction that was checked on the H100 (answered: both parts inverted).**
On GB10 the float-based expansions beat the double-based ones at equal
precision by 4-6x, because that GPU's FP64 throughput is a small fraction of
its FP32.  The H100's 1:2 ratio inverts it: `dd` is 6.7x *faster* than `qs`
while also carrying more bits, and `double` is 4.2x faster than `ds` (against
`ds` being 4.3x faster on GB10 — a near-symmetric flip).  Ozaki-II's margin
over the native expansion arithmetic moves the same way: 210x at `qd` on GB10,
9.9x on the H100.  The measured comparison is in `results/h100/gdtq_vs_gb10.txt`
and in section 13 of the report.

## 3. Sanity checks before measuring

```sh
./cuda/examples/oz2_zcuda_bench check 128 256     # GPU vs the CPU library
./cuda/examples/oz2_zcuda_bench plan 4096         # the plans (machine independent)
```

The check must print `all GPU complex checks passed`.  Expected on GB10:
3M and the hybrid agree with the CPU to 2 ulp, pure 2M to 0 ulp, and the 4M
baseline is accurate normwise only (it adds the four real products after
rounding them).

## 4. Run the suite

```sh
sh bench/run_h100.sh results/h100          # everything (GPU first, then CPU)
tar czf h100-results.tar.gz results/h100
```

The GPU stages run first, because GPU time is usually the scarce resource, and
**every stage is independent**: one that fails is reported and the rest still
runs.  Each stage keeps its standard error in `<name>.err`, so a failure leaves
evidence.  (An earlier version of this script used `set -e`; one failing CPU
stage then took the whole tail of the suite with it, including all the GPU
measurements, and left nothing to diagnose.)  To measure only one side:

```sh
GPU_ONLY=1 sh bench/run_h100.sh results/h100
CPU_ONLY=1 sh bench/run_h100.sh results/h100
```

Check the `.err` files before using the numbers.  Two are expected to be
non-empty on an x86-64 host: `zherk_int8.err` carries "no INT8 HERK path here"
(the trick is aarch64-only, see below), and on a CPU without AMX
`zgemm_int8.err` carries "no usable INT8 matrix engine".  A non-empty
`.err` anywhere else, or a stage reported as FAILED, is worth sending back
even if the rest looks fine.

Roughly an hour on a 32-core host; the `n = 4096` CPU cases dominate.

**Memory.**  The INT8 CPU path holds one packed operand plane per (modulus,
operand) for the whole product, so `n = 4096` at `p = 212` needs on the order
of 10-20 GB of RAM (the 4M baseline is the worst case: four plane arrays of
~90 planes x 16 MB).  The binary64 path needs a few GB.  On the GPU, `n =
4096` at `PB = 256` uses roughly 8 GB of device memory; the DGX Spark has 128
GB of unified memory, so if the H100 has 80 GB this still fits, but do not
extend the sweep past 4096 without checking.  Drop `4096` from the size lists
in `bench/run_h100.sh` if memory is tight.
`results/h100/env.txt` records `uname`, `lscpu` and `nvidia-smi` so the
report can state the machine exactly.

## 5. Regenerating the report

```sh
python3 doc/make_tables.py results doc      # tables from results/ and results/gb10
cd doc && uplatex oz2_complex_ja.tex && uplatex oz2_complex_ja.tex \
       && dvipdfmx oz2_complex_ja.dvi
```

(needs uplatex + dvipdfmx and a Japanese font map: `kanji-config-updmap ipaex`).
`doc/make_tables.py` reads `results/` for the original EPYC numbers and
`results/gb10/` for the DGX Spark ones; the H100 numbers go in
`results/h100/` and the corresponding table generators are added the same way
(`gb10_tables()` in `doc/make_tables.py` is the template — it is parameterised
by directory, so an `h100_tables()` is a copy with `GB10` replaced).

## 6. What is measured

| File | Driver | What |
|---|---|---|
| `zgemm_fp64.txt`, `zgemm_int8.txt` | `bench/bench_zgemm` | ZGEMM, 4M/3M/2M/hybrid, both CPU back-ends |
| `zherk_fp64.txt` | `bench/bench_zherk herk` | HERK, 2M vs the symmetry-aware 3M/4M |
| `zlu_panel_*.txt`, `zlu_kappa_*.txt` | `bench/bench_zlu` | blocked LU, Schur engine swapped |
| `zpotrf_*.txt` | `bench/bench_zherk potrf/family` | blocked Cholesky |
| `gpu_plan.txt` | `oz2_zcuda_bench plan` | chunk/modulus plans and GEMM counts |
| `gpu_zgemm.txt`, `gpu_zherk*.txt` | `oz2_zcuda_bench` | GPU ZGEMM and HERK |
| `gdtq_zgemm.txt`, `gdtq_zlu.txt`, `gdtq_check.txt` | `gdtq_zbench` | the gdtq baseline over eight precisions, plus cuBLAS `cgemm`/`zgemm` |
| `gpu_check.txt` | `oz2_zcuda_bench check` | GPU vs CPU correctness |

### Re-running the gdtq GEMM sweep

`gdtq_zbench gemm` now appends two rows per size, `cgemm` and `zgemm`, which
are `cublasCgemm`/`cublasZgemm` on the same matrices.  They are the honest
baseline at the two hardware precisions: the eight gdtq rows all use the same
hand-written tile kernel, which is about 2x off cuBLAS on GB10, so without
these rows a "crossover in bits" reads too favourably for the expansions.
The H100 numbers in the report predate them, so `results/h100/gdtq_zgemm.txt`
has the eight rows only.  Re-running just

```sh
./cuda/examples/gdtq_zbench gemm 256,512,1024,2048 > results/h100/gdtq_zgemm.txt
```

adds them there too (it takes a couple of minutes; nothing else needs redoing).

## 7. Known limitations on this revision

- `oz2_zherk()`'s INT8 path is aarch64-only.  The 2M HERK trick needs the
  second operand in the A-side tile layout, which coincides with the B-side
  layout on aarch64 i8mm but not in the x86-64 AMX/VNNI order.  **On the H100
  host the `zherk_int8.txt` run will therefore fall back to DGEMM and is not a
  measurement** — `bench/run_h100.sh` keeps the line but writes the warning to
  `zherk_int8.err`; check that file before using the numbers.
- There is no complex LU on the GPU; the GPU part implements ZGEMM and HERK.
- The GPU 4M baseline accumulates its four real products after rounding, so it
  is a performance reference, not an accuracy one.
