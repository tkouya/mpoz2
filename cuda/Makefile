# mpoz2 -- CUDA part (optional)
#
# This directory is NOT required to use the CPU library.  It is header-only
# and depends on three external packages:
#
#   CUDA_ARCH     target architecture, e.g. sm_90 (Hopper) / sm_121a (GB10)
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

EXAMPLES := examples/mpc_cuda_lu examples/oz2_gdtq_lu examples/oz2_cuda_mp_io_test

.PHONY: all install clean
all: $(EXAMPLES)

examples/%: examples/%.cu $(wildcard include/*.cuh)
	$(NVCC) $(NVCCFLAGS) $< $(NVCCLIBS) -o $@

install:
	install -d $(PREFIX)/include/mpoz2
	install -m 644 include/*.cuh $(PREFIX)/include/mpoz2/

clean:
	rm -f $(EXAMPLES)
