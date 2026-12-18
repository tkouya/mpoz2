# mpoz2 — Multiple Precision Ozaki scheme II

`mpoz2` is a C library that computes **multiple-precision GEMM and LU
decomposition** by mapping the arithmetic onto the low-precision matrix
engines of modern hardware (Intel AMX-INT8, Arm SVE2 i8mm, NVIDIA tensor
cores), using **Ozaki scheme II**: exact integer modular products followed by
an explicit CRT reconstruction, with a single rounding at the end.

Because the low-precision products are exact and only the final result is
rounded, the computed matrix product is *more accurate* than a naive
multiple-precision GEMM, which rounds at each of the `K` multiply-adds — while
also being faster.

## Features

- **Arbitrary precision** through MPFR (`mpfr_t` in, `mpfr_t` out).
- **Multi-component precision** (DD/TD/QD) with a *direct* conversion between
  the non-overlapping expansion format and the internal fixed-point
  representation — no MPFR round trip, no per-element heap allocation.
- **Blocked LU decomposition** with partial pivoting (LAPACK `getrf` style),
  where only the Schur complement update goes through Ozaki scheme II, and
  **LU2** (`oz2_lu2()`, `oz2_zlu2()`), where the panel factorization and the
  triangular solves are Ozaki-II products as well.
- **binary64 Ozaki II on NVIDIA GPUs** (`make GPU=1`, `OZ2_GPU=1`): the
  residues, DGEMMs and CRT of the MPFR/MPC drivers run on the device.
- **Slice splitting with modular Toom-Cook** for very high precision, and an
  **Ozaki scheme I** engine (`include/oz1.h`, binary64 or, on the GPU,
  binary32/TF32/FP16/BF16 slices) for comparison.
- **Selectable back-ends**: INT8 (default), binary64, and, on the GPU, FP16,
  FP8 (E4M3) and FP4 (E2M1).  The INT8 back-end switches to binary64
  automatically when the target precision exceeds its modulus-table capacity.
- **CPU kernels** for x86-64 (AMX-INT8, `TDPBSSD`) and aarch64 (SVE2 i8mm,
  `SMMLA`), selected at build time from `uname -m`.
- **GPU support** as header-only CUDA (`cuda/*.cuh`), operating directly on
  `gdd_real`/`gtd_real`/`gqd_real` of gdtq and on `cu_freal<PB>` of MPC_CUDA.

- **Complex GEMM and LU by the 2M method** (`include/oz2_complex.h`), after
  [Caday, arXiv:2609.05419](https://arxiv.org/abs/2609.05419).  A complex
  product is a polynomial product modulo `x^2 + 1`, which over the integers
  forces Karatsuba's three real products.  Ozaki scheme II works modulo small
  moduli, though, and modulo a modulus whose prime factors are all
  `= 1 (mod 4)` the polynomial splits as `(x-j)(x+j)` with `j^2 = -1`, so
  **two** real GEMMs per modulus suffice.  That is a 1.5x cut of the `O(n^3)`
  term relative to 3M and a 2x cut relative to 4M, with no change to the
  exactness bounds.
- **Complex HERK and Cholesky** on top of it.  For `C = A A^H` the two 2M
  products are transposes of each other, so *one* real GEMM per modulus
  suffices and the advantage over the best 3M/4M formulation becomes **2x**
  rather than 1.5x.  Blocked `oz2_zpotrf()` inherits that, and its panel is
  far lighter than LU's, so Cholesky is where the 2M method pays the most.

## Requirements

mpoz2 is split into a **CPU library**, which is self-contained, and an
**optional CUDA part** under `cuda/`.  Nothing in the CPU library depends on
the GPU packages, so the CPU side can be built and used on a machine with no
GPU and no CUDA toolkit at all.

### CPU library (required)

| Package | Purpose | Make variable | Default |
|---|---|---|---|
| [GMP](https://gmplib.org/) | multiple-precision integers behind MPFR and the CRT | `GMP_PREFIX` | `/usr/local` |
| [MPFR](https://www.mpfr.org/) | arbitrary-precision input/output type (`mpfr_t`) | `GMP_PREFIX` | `/usr/local` |
| [OpenBLAS](http://www.openblas.net/) | `cblas_dgemm` for the binary64 back-end | `BLAS_PREFIX` | `/opt/OpenBLAS` (aarch64), `/usr/local` (x86-64) |

A C11 compiler with OpenMP is also required.  For the INT8 back-end the CPU
needs AMX-INT8 (x86-64, Sapphire Rapids or later) or SVE2 with the i8mm
extension (aarch64); the kernel is chosen at build time from `uname -m`.  If
the matrix engine turns out to be unavailable at run time, the library reports
this once and falls back to the binary64 back-end.

```sh
make GMP_PREFIX=$HOME/local BLAS_PREFIX=/opt/OpenBLAS
```

### dtq interoperability (optional)

| Package | Purpose | Make variable | Default |
|---|---|---|---|
| [dtq](https://github.com/tkouya/dtq) | `dd_real` / `td_real` / `qd_real` | `DTQ_PREFIX` | `/usr/local` |

mpoz2 never includes a dtq header.  dtq stores the components of its types in
a contiguous `double x[nc]`, so an array of `qd_real` *is* an array of
`double[4]` and can be passed to `oz2_gemm_qd()` by a reinterpret cast, with
no conversion and no copy.  `examples/example_dtq.cpp` demonstrates and checks
this:

```sh
make dtq-example DTQ_PREFIX=$HOME/local
./examples/example_dtq 256
```

### CUDA part (optional, `cuda/`)

| Package | Purpose | Make variable | Default |
|---|---|---|---|
| CUDA 12+ | `nvcc`, cuBLASLt | `CUDA_ARCH` | `sm_90` |
| [MPC_CUDA](https://github.com/tkouya/mpc_cuda) | `cu_freal<PB>`, the GPU fixed-precision type | `MPC_CUDA_INC` | `/usr/local/include` |
| [gdtq](https://github.com/tkouya/gdtq) | `gdd_real` / `gtd_real` / `gqd_real` | `GDTQ_INC` | `/usr/local/include/gdtq` |
| MPFR / GMP | host-side conversion and reference | `GMP_PREFIX` | `/usr/local` |

```sh
make -C cuda CUDA_ARCH=sm_90 MPC_CUDA_INC=$HOME/local/include \
             GDTQ_INC=$HOME/local/include/gdtq
sudo make install-cuda            # installs cuda/include/*.cuh
```

`cuda/` is header-only; `make -C cuda` builds the example drivers only.

## Build and install

```sh
make                               # builds libmpoz2.a (CPU only)
make check                         # runs the CPU test suite
sudo make install PREFIX=/usr/local
```

The CUDA part is built separately and is never required:

```sh
make -C cuda                       # optional
```

## Quick start

```c
#include <mpoz2.h>

mpfr_t *A, *B, *C;              /* M*K, K*N, M*N arrays, precision p */
oz2_opts opts;
oz2_opts_default(&opts);        /* INT8 back-end, 16 guard bits,
                                   automatic slice count */

oz2_gemm(M, N, K, A, K, B, N, C, N, &opts);
```

### Slice splitting

The significand is cut into `opts.nslice` chunks of `w` bits and each digit
group is reconstructed separately.  The conversion cost (residue computation
and CRT) falls as `1/nslice` because fewer moduli are needed per pass, while
the number of low-precision GEMMs grows with `nslice`, so there is an
interior optimum.  `opts.nslice = 0` (the default) picks it from a measured
cost model; `1` reproduces the original single-pass construction; a larger
value forces that many slices.  `OZ2_NSLICE` overrides the heuristic at run
time.

Slice splitting also removes the capacity ceiling of the INT8 back-end
(previously `t <~ 11607` bits), because the chunk width is set by the slice
count rather than by the target precision.

Two notes on accuracy.  With `nslice = 1` the product is reconstructed
exactly by the CRT, so the result is correct regardless of cancellation in
the inner products.  With `nslice > 1` the low-order digit groups are
truncated, and the truncation is bounded relative to `K * 2^(2t)` rather
than to the computed value; problems with severe cancellation therefore need
`opts.guard_bits` (or the retained group count, `OZ2_EXTRA_GROUPS`) raised
accordingly.  One extra guard bit buys one bit of accuracy, one extra
retained group buys about `w` bits.

For DD/TD/QD, pass the expansion arrays directly — the components of
`dd_real`/`td_real`/`qd_real` are contiguous `double`s, so an array of them is
an array of `double[nc]`:

```c
oz2_gemm_qd(M, N, K, (const double (*)[4])A, K,
                     (const double (*)[4])B, N,
                     (double (*)[4])C, N, &opts);
```

Blocked LU with partial pivoting:

```c
oz2_lu(n, A, lda, ipiv, /*panel width*/ 256, OZ2_LU_SCHUR_OZAKI, &opts);
oz2_lu_solve(n, A, lda, ipiv, x);
```

See `examples/example.c` for a complete program.

## Complex matrices: the 2M method

```c
#include <oz2_complex.h>

mpc_t *A, *B, *C;               /* row-major, precision p */
oz2_opts opts; oz2_opts_default(&opts);
opts.backend = OZ2_FP64;

oz2_zgemm(M, N, K, A, K, B, N, C, N, OZ2_Z2M, &opts);

/* Hermitian rank-k update and Cholesky */
oz2_zherk(n, k, A, k, C, n, OZ2_Z2M, &opts);          /* C = A A^H     */
oz2_zpotrf(n, A, lda, /*panel*/ 128, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &opts);
oz2_zpotrf_solve(n, A, lda, x);

/* LU with partial pivoting */
oz2_zlu(n, A, lda, ipiv, /*panel*/ 128, OZ2_LU_SCHUR_OZAKI, OZ2_Z2M, &opts);
oz2_zlu_solve(n, A, lda, ipiv, x);
```

**HERK is where 2M pays best.**  With `B = A^H` the second 2M product is the
transpose of the first, so *one* real GEMM per modulus reconstructs both
halves.  The fair baseline is the symmetry-aware 3M/4M formulation -- two real
SYRKs for `Cr = Ar Ar^T + Ai Ai^T` plus one real GEMM for the antisymmetric
`Ci` -- which is `4 n^2 k` against 2M's `2 n^2 k`.  Karatsuba buys nothing for
HERK, so 3M and 4M coincide there.  Measured: `2.12-2.54x` on the GEMM term
and up to `2.16x` end to end at `n = 4096` (2M also runs at higher throughput,
because it is one large rectangular GEMM rather than two row-blocked SYRKs).
Since the Schur update of a blocked Cholesky *is* a HERK -- and its panel is
much lighter than LU's, with no pivot search and only one triangle touched --
Cholesky is the operation where the 2M method is worth the most.

`oz2_zmethod` selects the plan.  All four plans are **one Ozaki scheme II
run**: the same t-bit integerisation, the same CRT, one rounding at the end.
What the plan changes is how many *modular* real GEMMs are issued per modulus
(these are what the tables below and in `doc/` count, and what the `gemm`
timing column measures — not a count of multiple-precision GEMM calls) and how
many CRT passes the output needs:

| method | real GEMM planes per modulus | CRT passes | notes |
|---|---|---|---|
| `OZ2_Z4M` | 4 | 4 | the real and imaginary parts keep **separate** exponents; the accuracy reference |
| `OZ2_Z3M` | 3 | 2 | Karatsuba; works with any modulus |
| `OZ2_Z2M` | 2 | 2 | needs `sqrt(-1) mod m`, i.e. every prime factor `= 1 (mod 4)` |
| `OZ2_Z2M_HYBRID` | 2 or 3, per modulus | 2 | 2M where the modulus allows it, 3M elsewhere; never worse than either pure plan |

2M, 3M and the hybrid reconstruct the *same exact integers* and round once, so
their results are bit-identical; only the cost differs.

Two things are worth knowing before choosing:

- **Shared scaling.**  2M and 3M mix the real and imaginary parts before the
  product (`Ar ± j Ai`, `Ar + Ai`), so both parts of a row must be quantised
  against one shared exponent.  For a nearly real matrix `A = Ar + i eps Ai`
  the imaginary part then loses `log2(1/eps)` bits of relative accuracy.  4M
  does not couple them and stays exact.  Use `OZ2_Z4M` when the imaginary part
  is both tiny and interesting.
- **Modulus supply.**  The `= 1 (mod 4)` restriction is free on the binary64
  back-end (its moduli are ~21-bit primes from an unbounded supply, half of
  which qualify -- the plan is pure 2M at every precision, exactly 2/3 the
  planes of 3M).  On the INT8 back-end the cheap one-limb moduli are the prime
  powers `<= 255`, and only those built on a prime `= 1 (mod 4)` qualify;
  their product tops out near `2^160`, i.e. `t ~ 72` bits at `K = 4096`.  Past
  that the planner has to mix in 3M moduli or expensive two-limb ones, and the
  saving falls from 33% to 15-30%.  `bench/zmod_capacity` prints the whole
  picture; this is a phenomenon with no counterpart in the real scheme.

The complex driver implements **both CPU back-ends**.  `OZ2_FP64` multiplies
dense binary64 operands with DGEMM; `OZ2_AMX_INT8` packs the 2M/3M operands
straight into the AMX / i8mm tile layout (`src/oz2_zpack.c`) and runs them on
the INT8 matrix engine (`src/oz2_zi8.c`).  If no INT8 engine is available at
run time the INT8 plan is executed on DGEMM instead, so nothing fails for want
of one.  `oz2_zherk()` runs on INT8 too, but only on aarch64: the 2M HERK trick needs
the second operand in the *A*-side tile layout, and that layout coincides with
the B-side one on i8mm (both put 8 consecutive `k` values innermost) but not
in the x86-64 AMX/VNNI order.  Elsewhere the INT8 HERK plan falls back to
DGEMM, which the library reports once.

### Complex on the GPU

`cuda/include/oz2_zcuda.cuh` is the GPU counterpart: complex ZGEMM and HERK on
INT8 tensor cores through cuBLASLt, operating on `cu_fcomplex<PB>` device
arrays.

```cpp
#include "oz2_zcuda.cuh"

oz2_zcuda_ctx<256> cx;
cx.setup(OZ2Z_HYB, /*p_bits*/ 256, M, N, K);       // or OZ2Z_2M / 3M / 4M
oz2_zcuda_gemm<256>(cx, dA, lda, dB, ldb, dC, ldc, M, N, K);
oz2_zcuda_herk<256>(cx, dA, lda, dC, ldc, n, k);   // C = A A^H
cx.teardown();
```

The GPU construction cuts the significand into `L` chunks and pairs them, so a
product costs `L(L+1)/2` chunk-pair groups times the GEMM planes per modulus.
That changes which plan wins: the 2M-capable subset of the GPU modulus table
(prime powers <= 256 built on a prime `= 1 mod 4`) carries only 160.5 of the
table's 362.8 bits, so a *pure* 2M plan needs more chunks, and the quadratic
growth of the chunk-pair count outweighs the 2/3 saving.  **`OZ2Z_HYB` is the
plan to use on the GPU**: it keeps the 3M chunk plan and pays 2 GEMMs instead
of 3 on every modulus that admits `sqrt(-1)`.  For HERK the same trick as on
the CPU applies and needs no transpose at all, because the residues of both
2M operands are already laid out the way cuBLASLt wants the transposed
right-hand side.

### Complex in dtq/gdtq multi-component arithmetic (the baseline)

The same two operations, implemented the plain way in multi-component
arithmetic over the whole precision ladder — `float`, `ds`, `ts`, `qs` (1-4
floats) and `double`, `dd`, `td`, `qd` (1-4 doubles) — on both sides:

| | header | driver | build |
|---|---|---|---|
| CPU ([dtq](https://github.com/tkouya/dtq)) | `bench/zlinalg_dtq.h` | `bench/bench_zdtq.cpp` | `make bench-dtq DTQ_PREFIX=...` |
| GPU ([gdtq](https://github.com/tkouya/gdtq)) | `cuda/include/gdtq_zlinalg.cuh` | `cuda/examples/gdtq_zbench.cu` | `make -C cuda` |

Same algorithms (blocked GEMM, right-looking blocked LU with partial
pivoting), same column layouts, so the two sides can be read against each
other.  No Ozaki scheme II, no integers, no CRT: this is what tells you when
the Ozaki-II machinery is worth its fixed cost.

```sh
./bench/bench_zdtq check 64                      # vs an MPC reference
./bench/bench_zdtq gemm 256,512,1024,2048
./bench/bench_zdtq lu   256,512,1024 64
```

On the CPU (GB10, 20 cores) Ozaki-II beats the expansion types at **every**
precision measured — 4.8x at `ds` (48 bits) up to **50x** at `qd` (212 bits),
n = 2048, against the INT8 back-end — because it hands the O(n^3) to OpenBLAS
or the i8mm tile kernel while the expansion arithmetic stays a scalar chain.

The sweep also runs OpenBLAS `cblas_cgemm`/`cblas_zgemm` on the same matrices
(rows `cgemm`/`zgemm`), because at the two hardware precisions those, not the
hand-written kernel, are what you would actually use.  At n = 2048 the tuned
`zgemm` takes 0.205 s against Ozaki-II's 0.563 s at p = 53, so **the CPU
crossover sits exactly at binary64**: below or at it use ZGEMM, above it use
Ozaki-II (`dd`, 106 bits: 5.32 s expansion vs 1.16 s Ozaki-II).  The 53-bit
comparison is not like-for-like, though — `zgemm` accumulates O(n eps) error
while Ozaki-II at p = 53 rounds once, so the 2.7x is the price of that.

### The GPU side in detail

`cuda/include/gdtq_zlinalg.cuh` implements the same two operations the plain
way — complex GEMM (tiled, shared memory) and blocked complex LU with partial
pivoting — in [gdtq](https://github.com/tkouya/gdtq)'s arithmetic, across the
whole precision ladder: `float`, `ds`, `ts`, `qs` (1-4 floats) and `double`,
`dd`, `td`, `qd` (1-4 doubles).  No Ozaki scheme II, no integers, no CRT.  It
is what tells you when the Ozaki-II machinery is worth its fixed cost.

**Build it with `-fmad=false`.**  gdtq's expansion arithmetic is a chain of
error-free transformations, and nvcc's default `-fmad=true` fuses `a*b+c` into
an FMA, which silently destroys the low-order components: measured here, `td`
and `qd` division fall to ~dd accuracy and `qs` multiplication to float
accuracy.  `cuda/Makefile` passes the flag; if you build by hand, do the same.

```sh
./cuda/examples/gdtq_zbench check 64                  # vs an MPC reference
./cuda/examples/gdtq_zbench gemm 256,512,1024,2048    # all eight types
./cuda/examples/gdtq_zbench lu   256,512,1024 64
```

Measured on GB10, complex GEMM at n = 2048, Ozaki-II (hybrid, INT8 tensor
cores) against gdtq at the nearest precision at or above it:

| gdtq type | bits | gdtq | Ozaki-II | ratio |
|---|---|---|---|---|
| `ds` | 48 | 82 ms | 57 ms (PB=64) | 1.4x |
| `qs` | 96 | 763 ms | 104 ms (PB=128) | 7.3x |
| `dd` | 106 | 4.6 s | 104 ms (PB=128) | 44x |
| `td` | 159 | 21.3 s | 165 ms (PB=192) | 129x |
| `qd` | 212 | 46.4 s | 221 ms (PB=256) | **210x** |

so against the hand-written kernels the crossover is around 50-70 bits.
Measured against cuBLAS instead — `gdtq_zbench gemm` also emits `cgemm` and
`zgemm` rows — it moves down: at n = 2048 `cublasCgemm` takes 5.67 ms (10x
faster than Ozaki-II at PB=64) but `cublasZgemm` takes 170 ms (3.0x slower),
so **on GB10 the crossover is between 24 and 48 bits** (`ds`, 48 bits, is
already 1.4x slower than Ozaki-II), i.e. just above binary32.  That is where GB10's crippled FP64 puts it; on the H100 and on the
CPU the same measurement puts it just above binary64.  The rule that holds
across all three: the crossover sits at the best precision the machine runs
cheaply, and anything beyond that precision belongs to Ozaki-II.

**Both of those numbers are properties of the GPU, not of the method.**  The
same sweep on an H100 NVL (FP64:FP32 = 1:2, against GB10's 1:30):

| | GB10 | H100 |
|---|---|---|
| `qs` (96b) vs `dd` (106b) | qs faster by 6.1x | **dd** faster by 6.7x |
| `ds` (48b) vs `double` (53b) | ds faster by 4.3x | **double** faster by 4.2x |
| Ozaki-II vs gdtq at `qd`, n=2048 | 210x | 9.9x |
| Ozaki-II vs gdtq at `dd`, n=2048 | 44x | 1.9x |

Pick the base type from the GPU's FP64:FP32 ratio, not from the precision you
want: float-based expansions on a weak-FP64 GPU, double-based ones on a 1:2
GPU (where they are both faster *and* more accurate).  And expect Ozaki-II's
margin over native expansion arithmetic to scale with how weak that GPU's FP64
is — it is large everywhere measured, but it is 210x on one machine and 10x on
the other.

```sh
make -C cuda CUDA_ARCH=sm_121a          # sm_90 for H100
./cuda/examples/oz2_zcuda_bench plan 4096      # the plans and their GEMM counts
./cuda/examples/oz2_zcuda_bench check 128 256  # against the CPU library
./cuda/examples/oz2_zcuda_bench gemm 1024,2048,4096 128,256
./cuda/examples/oz2_zcuda_bench herk 1024,2048,4096 128,256 1.0
```

`bench/` holds the benchmark drivers and the complex test-matrix generators
(`bench/zmatgen.h`): randsvd with an exactly prescribed condition number,
Kac-Murdock-Szego, complex Cauchy, the Uchino-style `exp(phi*randn)` random
family that drives the exponent-range axis, nearly-real matrices, Vandermonde
on an arc, a complex Hilbert variant and the Wilkinson growth matrix.

```sh
make bench
sh bench/run_gb10.sh results/gb10              # CPU (both back-ends) + GPU
./bench/zmat_check 64                          # generator self-checks
./bench/zmod_capacity 4096                     # where the 2M supply runs out
./bench/zphi_scan 512 212                      # the exponent-range axis
./bench/bench_zgemm 512,1024,2048 106,212,424  # 2M vs 3M vs 4M
./bench/bench_zlu kappa 512,1024 212 256       # LU over the kappa ladder
sh bench/run_all.sh results                    # the whole suite
```

Measured on an AMD EPYC 9354P (Zen 4, 32 cores, no AMX), binary64 back-end:
the real-GEMM term of a complex `n = 4096` product runs in exactly 2/3 of the
3M time, as the plane count predicts, and the whole ZGEMM in 1.36-1.40x.  In
blocked LU the Ozaki Schur update is dramatically faster than a plain MPC one,
but it is a *thin* GEMM (`K` = panel width), so its `O(M N)` fixed costs
(residue recombination, CRT) dominate and the 2M advantage is diluted unless
the panel is wide.  `doc/oz2_complex_ja.tex` reports this in full.

On an NVIDIA DGX Spark (GB10: Arm Cortex-X925/A725, 20 cores, SVE2 i8mm, plus
a Blackwell GB10 GPU) the same sweep runs on three engines.  The sweep has
also been run end to end on an x86-64 AMX host with an H100 (2x Intel Xeon
Gold 6526Y + NVIDIA H100 NVL): `make check` passes there with 0 skipped, the
AMX path reaches 40.8 TOP/s (19x that machine's own DGEMM) and the H100's INT8
tensor cores 917 TOP/s.  Across the seven engines measured, 2M's end-to-end
speedup ranges from 1.48x down to 1.00x, and the whole spread is Amdahl's law
on one stage: the GEMM-stage ratio is structural (1.23-1.58, set by the plane
count) while the GEMM's share of the run is what the machine decides (84% down
to 16%).  **Use 2M when the matrix engine is more than half the runtime**; past
that point the conversion and the CRT are what to optimise.  The INT8 CPU
back-end needs 4-5x more GEMM planes than binary64 -- its one-limb moduli are
small, so the modulus count grows -- but the engine is ~18x faster per plane,
and it wins end to end.  On the GPU the conversion and the CRT dominate at
these sizes, so the plane saving shows up on the matmul term (1.2x for ZGEMM,
1.6x for HERK) and is diluted end to end (1.06-1.21x).  `doc/` reports the
whole sweep.

## LU with the panel on Ozaki II (LU2)

```c
#include <oz2_complex.h>           /* also includes oz2_lu2.h */

oz2_opts o;      oz2_opts_default(&o);      o.backend = OZ2_FP64;
oz2_lu2_opts lo; oz2_lu2_opts_default(&lo); lo.nb_outer = 512;
oz2_lu2_stats st;
int rc = oz2_zlu2(n, A, n, ipiv, 128, OZ2_Z2M, &o, &lo, &st);   /* complex */
/* oz2_lu2(n, A, n, ipiv, 128, &o, &lo, &st) for mpfr_t; the factors are
   compatible with oz2_zlu_solve() / oz2_lu_solve().                      */
```

For every panel of width `b`:

1. the pivot rows are predicted by GEPP in binary64 (complex: on `|z|^2`);
   if the cancellation depth `d` (largest drop of a pivot below the largest
   original entry of its column) exceeds 53 - 20 bits, the prediction is
   repeated in MPFR/MPC from 128 bits, at least doubling until `d + 128`
   fits (at most the target precision; otherwise the panel falls back);
2. the selected `b x b` block `B_t = L_t U_t` is factored without pivoting at
   the target precision, with `L_t^{-1}`, `U_t^{-1}` built recursively;
3. `L_b = B_b U_t^{-1}` and `U12 = L_t^{-1} A12` are single Ozaki-II
   products;
4. the panel is accepted if every computed multiplier satisfies
   `|l_ij| <= tau = 1 + 2^-20` (*threshold* partial pivoting: the rows may
   differ from those of GEPP for nearly equal candidates, the growth factor
   obeys `(1 + tau)^(n-1)`); otherwise the classic panel is used.

Panels of width `b` sit inside outer blocks of width `nb_outer` (`B`), so the
trailing update outside them has inner dimension `B`.  `st.nfallback`,
`st.nretry` and `st.plo_max` report fallbacks and re-predictions.
`bench/bench_zlu2` and `bench/bench_lu2` are the drivers
(`LU2_CHECK=1` prints the backward error `||PA-LU|| / ||A||`).

At very high precision (`t >= 2500` bits by default, `OZ2_ZSLICE_T`) the
complex products are done as real products of the embedding
`[Ar -Ai; Ai Ar]`, so that the real driver can slice the significand into
`n_s` chunks and multiply the chunk polynomials by Toom-`n_s` modulo each
prime (`n_s` from a cost model, or `OZ2_NSLICE`).  Low-order coefficients
whose total is below `K 2^(t-8)` are dropped, so this path is accurate, not
exact (`OZ2_EXTRA_GROUPS` keeps more).  The threshold was tuned on a GB10,
whose FP64 is weak; on GPUs with strong FP64 (H100) it is better raised.

## The binary64 GPU back-end

Build with `make GPU=1` (`CUDA_ARCH=sm_90` for H100, `sm_121a` for GB10) and
run with `OZ2_GPU=1` (`OZ2_GPU_DEV=n` picks the device).  With the binary64
back-end every Ozaki-II product of the MPFR/MPC drivers -- GEMM, HERK, LU,
LU2, Cholesky -- then runs its residues, DGEMMs (cuBLAS in pedantic math
mode, so the integer products stay exact) and CRT on the device; the results
are bit-identical to the CPU.  `OZ2_GPU_SLICE_T` (default 2500 bits with
Toom on the device, `OZ2_GPU_TOOM=1`) sets where the GPU starts slicing.

`OZ1_GPU_F32=1..4` switches the Ozaki-I engine to binary32 SIMT, TF32, FP16
or BF16 tensor-core slices (`bench/bench_oz1_f32`); the exact variant is
bit-identical to the binary64 path.

## Layout

| Path | Contents | Needs |
|---|---|---|
| `include/` | Public headers (`oz2.h`, `mpoz2.h`, `oz2_complex.h`, `oz2_lu2.h`, `oz1.h`) | --- |
| `src/` | CPU implementation (context, split, CRT, GEMM, LU, I/O, kernels) | GMP, MPFR, CBLAS |
| `src/oz2_z*.c` | Complex 2M/3M/4M context, split, GEMM, HERK, LU, Cholesky | + MPC |
| `src/oz2_zpack.c`, `src/oz2_zi8.c` | Complex operands on the INT8 matrix engines | as above |
| `src/oz2_lu2.c`, `src/oz2_zlu2.c` | LU2: panel and triangular solves on Ozaki II | as above |
| `src/oz2_gpu.cu`, `src/oz2_gpu.h` | binary64 Ozaki II (and binary32 Ozaki I) on the GPU | CUDA, cuBLAS (`GPU=1`) |
| `src/oz1_gemm.c` | Ozaki scheme I engine (comparison) | as above |
| `cuda/include/oz2_zcuda.cuh` | Complex ZGEMM/HERK on INT8 tensor cores | CUDA, MPC_CUDA |
| `cuda/include/gdtq_zlinalg.cuh` | Complex GEMM/LU in gdtq arithmetic, 8 precisions | CUDA, gdtq |
| `bench/zlinalg_dtq.h`, `bench/bench_zdtq.cpp` | the same on the CPU, in dtq arithmetic | dtq |
| `bench/` | Benchmark drivers and complex test-matrix generators | as above |
| `test/` | Correctness tests (`make check`) | as above |
| `examples/` | `example.c` (MPFR), `example_dtq.cpp` (dtq interop) | dtq for the latter |
| `cuda/include/` | Header-only CUDA implementation | CUDA, MPC_CUDA, gdtq |
| `cuda/examples/` | GPU LU drivers | as above |

## Choosing a back-end

The right back-end is the one that maximises *bits per modulus* × *engine
throughput*, and it changes with the machine and the target precision:

- **DD/TD/QD**: INT8 is normally fastest; on GPUs with strong FP64 the
  binary64 back-end can win at QD.
- **Arbitrary precision on the CPU**: binary64 is faster than INT8 at every
  precision we measured (`p ≥ 1024`), because INT8's two-digit moduli need
  three GEMM planes each.
- **Arbitrary precision on the GPU**: INT8.
- **FP4**: not recommended; its base-13 two-digit decomposition costs four
  sub-GEMMs per modulus.

`oz2_auto_select()` provides a first-cut choice from `N` and the target
precision.

## Citing

If you use mpoz2 in your research, please cite:

```bibtex
@misc{mpoz2,
  author = {Tomonori Kouya},
  title  = {mpoz2: Multiple Precision Ozaki scheme II},
  version= {0.0.1},
  year   = {2026},
  url    = {https://github.com/tkouya/mpoz2}
}
```

and the algorithms it implements:

> K. Ozaki, Y. Uchino and T. Imamura, "Ozaki Scheme II: A GEMM-oriented
> emulation of floating-point matrix multiplication using an integer modular
> technique", arXiv:2504.08009, 2025.

For the complex part (`oz2_complex.h`):

> P. Caday, "The 2M Multiplication Algorithm for Complex Matrices",
> arXiv:2609.05419, 2026.

> Y. Uchino, Q. Ma, T. Imamura, K. Ozaki and P. L. Gutsche, "Emulation of
> Complex Matrix Multiplication based on the Chinese Remainder Theorem",
> arXiv:2512.08321, 2025.

## License

Modified BSD (3-clause).  See [LICENSE](LICENSE).  Note that GMP and MPFR are
LGPL v3, so redistributing binaries requires complying with their terms too.

## Acknowledgements

Supported by JSPS KAKENHI Grant Number JP26K14846.
