# LU2 + Ozaki I/II with the GPU offload: build and benchmark (H100 / GB10)

The CPU library is unchanged unless it is built with `GPU=1`.  With `GPU=1`
`src/oz2_gpu.cu` is compiled in, and **`OZ2_GPU=1` at run time** moves every
binary64 product of Ozaki I and II to the GPU:

| step | Ozaki II (real, complex 2M/3M, sliced) | Ozaki I (real, complex 3M) |
|---|---|---|
| MPFR/MPC -> integer digits | CPU | CPU |
| digits -> residues / slices | **GPU** (DGEMM at nd >= 48) | CPU (slices are uploaded) |
| products | **GPU** (cuBLAS DGEMM) | **GPU** (cuBLAS DGEMM) |
| mod m / int64 accumulation | **GPU** | **GPU** |
| CRT (per group + shifted sum when sliced) / carry chain | **GPU** (sum on DGEMM) | **GPU** |
| limbs -> MPFR/MPC | CPU | CPU |

Only limbs travel back.  The results are bit-identical to the CPU build
(`test/test_slice`, `bench_oz12_gemm ... 1`, and the `bits` column of every LU run).
Without `OZ2_GPU` a `GPU=1` binary behaves exactly as the CPU build.

## Build

```sh
# H100 (x86-64)
make GPU=1 CUDA_ARCH=sm_90 GMP_PREFIX=$HOME/local BLAS_PREFIX=$HOME/local
make GPU=1 CUDA_ARCH=sm_90 GMP_PREFIX=$HOME/local BLAS_PREFIX=$HOME/local \
     bench/bench_lu2 bench/bench_zlu2 bench/bench_oz12_gemm test/test_slice

# GB10 / DGX Spark (aarch64, unified memory)
# a tree copied from the x86 host carries x86 objects with newer time stamps:
make clean
make GPU=1 CUDA_ARCH=sm_121a GMP_PREFIX=$HOME/local BLAS_PREFIX=/opt/OpenBLAS
make GPU=1 CUDA_ARCH=sm_121a GMP_PREFIX=$HOME/local BLAS_PREFIX=/opt/OpenBLAS \
     bench/bench_lu2 bench/bench_zlu2 bench/bench_oz12_gemm test/test_slice
```

`CUDA_HOME` defaults to `/usr/local/cuda`.  The GPU code is plain CUDA C++ +
cuBLAS (no inline PTX); `__int128` is used in device code (CUDA >= 11.5).

## Sanity checks (GPU must agree bit for bit)

```sh
OZ2_GPU=1 ./test/test_slice                          # sliced vs single pass, all "exact"
OZ2_GPU=1 ./bench/bench_oz12_gemm 512 512 128 212 0 1   # bits 213 for OZ1 and OZ2
OZ2_GPU=1 ./bench/bench_oz12_gemm 512 512 128 212 1 1   # complex
```

## Benchmark sweep (the tables of doc/oz12_lu_ja.tex)

```sh
results/oz12_xeon/run_suite.sh results/oz12_gb10                       # CPU
OZ2_GPU=1 SKIP_NAIVE=1 SKIP_STR=1 SCALE_ENGINES="0 1" \
  PARTS="real cplx gemm lotkin scale nopiv lotkin_oz1" \
  results/oz12_xeon/run_suite.sh results/oz12_gb10_gpu                   # GPU
python3 results/oz12_xeon/summarize.py results/oz12 results/oz12_xeon results/oz12_h100 \
        results/oz12_gb10 results/oz12_gb10_gpu
```

(The script name says "xeon" only because it was written there; it takes the
output directory as its argument and records the host in `host.txt`.)
On the H100 host the whole sweep took about 1 h (CPU) + 1 h (GPU); the GB10
GPU part may be much longer because of its binary64 rate (see below), and
`lotkin_oz1` can be dropped from `PARTS` if it takes too long.

## Knobs

| variable | meaning |
|---|---|
| `OZ2_GPU=1`, `OZ2_GPU_DEV=n` | enable the offload / choose the device |
| `OZ2_GPU_SLICE_T` (15000) | on the GPU, Ozaki II stays single-pass up to this many bits (the device CRT holds P < 2^32768) |
| `OZ2_GPU_RESGEMM` (auto: nd >= 48) | residues as DGEMM `digits x 16-bit halves of 2^(16d) mod m` (exact); 0 = Horner kernel |
| `OZ2_GPU_CRTGEMM` (auto: L n32 >= 4096) | CRT sum `sum_l v_l M_l` as DGEMM with 16-bit pieces (exact); 0 = one thread per element |
| `OZ2_GPU_RES_MB` (1536), `OZ2_GPU_CRT_MB` (2048) | device work-space of the two DGEMM stages (chunked over moduli / elements) |
| `OZ2_GPU_CRTCHK=1` | debug: compare the DGEMM CRT with the per-element kernel |
| `OZ2_GPU_HOSTCRT=1` | CRT on the host (residues only are downloaded) -- for comparison |
| `OZ1_GPU_WDROP` (0) | narrower Ozaki-I slices on the GPU (measured: 0 is best in LU) |
| `OZ2_GPU_SCAP_GB` (8) | device memory for the Ozaki-I partial sums per row block |
| `OZ2_GPU_TRACE=1` | one line per offloaded product |
| `LU2_ZWS` (1), `LU2_ZWS_PMIN` (1024), `LU2_ZWS_PMAX` (9000) | allocation-free complex panel kernels (per-thread temporaries, mpfr_fmma) in this precision range; 0 = mpc_mul/mpc_div |
| `LU2_NOWARM=1` | skip the untimed warm-up LU of `bench_lu2/bench_zlu2` under `OZ2_GPU` |

The benchmark drivers run one untimed LU first when `OZ2_GPU` is set: the
pinned host buffers and device buffers are grow-only and are allocated on
first use (a one-off of up to a few tenths of a second).

## What to expect on GB10

Everything offloaded is binary64 DGEMM.  On the H100 (FP64 tensor cores,
~60 TFLOP/s) this makes the products nearly free and Ozaki I, whose cost is
~s^2/2 DGEMMs, gains the most.  GB10's FP64 rate is a small fraction of its
FP32 rate, so the DGEMM part will be slow there and Ozaki I is expected to
lose most of its GPU advantage; Ozaki II still moves residues/CRT to the GPU.
An INT8 (IMMA) form of the residue products would be the natural GB10 path
and is not implemented yet.

The residue and CRT stages of Ozaki II also run as DGEMMs on the GPU
(`OZ2_GPU_RESGEMM`, `OZ2_GPU_CRTGEMM`; on the H100 they made the complex
p=12544 product 6x faster).  On GB10 compare them with the integer kernels
once, e.g.

```sh
for r in 0 1; do for c in 0 1; do OZ2_GPU=1 OZ2_GPU_RESGEMM=$r OZ2_GPU_CRTGEMM=$c \
  ./bench/bench_oz12_gemm 512 384 128 12544 1 0; done; done
```

and set the faster pair in the environment for the sweep.
