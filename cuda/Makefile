# mpoz2 -- CUDA part (optional)
#
# This directory is NOT required to use the CPU library.  It is header-only
# and depends on three external packages:
#
#   CUDA_ARCH     target architecture, e.g. sm_90 (H100) / sm_121a (GB10)
#   MPC_CUDA_INC  MPC_CUDA headers  -- https://github.com/tkouya/mpc_cuda
#   GDTQ_INC      gdtq headers      -- https://github.com/tkouya/gdtq
#   GMP_PREFIX    GMP and MPFR
#
# e.g.  make -C cuda CUDA_ARCH=sm_90 MPC_CUDA_INC=$HOME/local/include \
#                    GDTQ_INC=$HOME/local/include/gdtq

NVCC         ?= nvcc
PREFIX       ?= /usr/local
CUDA_ARCH    ?= sm_90
GMP_PREFIX   ?= /usr/local
MPC_CUDA_INC ?= /usr/local/include
GDTQ_INC     ?= /usr/local/include/gdtq

NVCCFLAGS := -O3 -arch=$(CUDA_ARCH) -std=c++17 -Xcompiler -fopenmp \
             -I include -I $(MPC_CUDA_INC) -I $(GDTQ_INC) -I $(GMP_PREFIX)/include
NVCCLIBS  := -L $(GMP_PREFIX)/lib -lcublasLt -lcublas -lmpfr -lgmp

EXAMPLES := examples/mpc_cuda_lu examples/oz2_gdtq_lu examples/oz2_cuda_mp_io_test \
            examples/oz2_zcuda_bench examples/gdtq_zbench

.PHONY: all install clean
all: $(EXAMPLES)

examples/%: examples/%.cu $(wildcard include/*.cuh)
	$(NVCC) $(NVCCFLAGS) $< $(NVCCLIBS) -o $@

# The complex GPU benchmark checks itself against the CPU library, so it also
# links libmpoz2.a and MPC.  Build the CPU library first (make -C .. ).
MPOZ2_LIB  ?= ../libmpoz2.a
BLAS_PREFIX ?= $(shell [ -d /opt/OpenBLAS ] && echo /opt/OpenBLAS || echo /usr/local)
examples/oz2_zcuda_bench: examples/oz2_zcuda_bench.cu $(wildcard include/*.cuh) $(MPOZ2_LIB)
	$(NVCC) $(NVCCFLAGS) -I ../include -I ../src $< $(MPOZ2_LIB) \
	    -L $(BLAS_PREFIX)/lib -Xlinker -rpath -Xlinker $(BLAS_PREFIX)/lib \
	    $(NVCCLIBS) -lmpc -lopenblas -o $@

# gdtq's expansion arithmetic is a chain of error-free transformations, which
# nvcc's default -fmad=true breaks by fusing a*b+c into an FMA: measured, that
# costs td and qd division ~100 bits and qs multiplication ~50.  Everything
# that does arithmetic in gdtq types is therefore built with -fmad=false.
# (The Ozaki-II drivers are not affected -- they multiply integers -- but the
# flag is harmless there, so oz2_gdtq_lu gets it too, as insurance.)
examples/gdtq_zbench: examples/gdtq_zbench.cu $(wildcard include/*.cuh) $(MPOZ2_LIB)
	$(NVCC) $(NVCCFLAGS) -fmad=false -I ../include -I ../src $< $(MPOZ2_LIB) \
	    -L $(BLAS_PREFIX)/lib -Xlinker -rpath -Xlinker $(BLAS_PREFIX)/lib \
	    $(NVCCLIBS) -lmpc -lopenblas -o $@

examples/oz2_gdtq_lu: examples/oz2_gdtq_lu.cu $(wildcard include/*.cuh)
	$(NVCC) $(NVCCFLAGS) -fmad=false $< $(NVCCLIBS) -o $@

install:
	install -d $(PREFIX)/include/mpoz2
	install -m 644 include/*.cuh $(PREFIX)/include/mpoz2/

clean:
	rm -f $(EXAMPLES)
