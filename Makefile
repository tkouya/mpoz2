# mpoz2 -- Multiple Precision Ozaki scheme II
#
# The CPU library is self-contained: it needs only GMP, MPFR and a CBLAS
# (OpenBLAS).  The CUDA part is optional and lives in cuda/ with its own
# Makefile; nothing here depends on it.
#
#   make                 build libmpoz2.a          (CPU, required deps only)
#   make check           run the CPU test suite
#   make dtq-example     build the dtq interop example (needs dtq)
#   make install         install headers + libmpoz2.a
#   make -C cuda         build the CUDA examples   (needs CUDA, MPC_CUDA, gdtq)
#
# Dependency prefixes -- override on the command line if they differ:
#
#   GMP_PREFIX   GMP and MPFR                 (required)
#   BLAS_PREFIX  OpenBLAS / any CBLAS         (required)
#   DTQ_PREFIX   dtq                          (only for `make dtq-example`)
#
# e.g.  make GMP_PREFIX=$HOME/local BLAS_PREFIX=/opt/OpenBLAS

CC      ?= gcc
AR      ?= ar
PREFIX  ?= /usr/local
UNAME_M := $(shell uname -m)

GMP_PREFIX  ?= $(HOME)/local
DTQ_PREFIX  ?= /usr/local

ifeq ($(UNAME_M),aarch64)
BLAS_PREFIX ?= /opt/OpenBLAS
ARCHFLAGS   ?= -march=armv9-a+i8mm
KERNEL      := src/oz2_i8mm.c
else
BLAS_PREFIX ?= $(HOME)/local
ARCHFLAGS   ?= -march=native -mamx-tile -mamx-int8
KERNEL      := src/oz2_amx.c
endif

CFLAGS  ?= -O3
CFLAGS  += $(ARCHFLAGS) -fopenmp -Wall -Wextra -Wno-unused-parameter \
           -I include -I src -I $(GMP_PREFIX)/include -I $(BLAS_PREFIX)/include
LDFLAGS += -L $(BLAS_PREFIX)/lib -Wl,-rpath,$(BLAS_PREFIX)/lib \
           -L $(GMP_PREFIX)/lib -Wl,-rpath,$(GMP_PREFIX)/lib
LDLIBS  += -lmpfr -lgmp -lopenblas -lm

SRC := src/oz2_ctx.c $(KERNEL) src/oz2_split.c src/oz2_crt.c src/oz2_gemm.c src/oz2_slice.c \
       src/oz2_mp_io.c src/oz2_auto.c src/oz2_lu.c src/oz2_lu2.c \
       src/oz2_zctx.c src/oz2_zsplit.c src/oz2_zgemm.c src/oz2_zherk.c \
       src/oz2_zlu.c src/oz2_zlu2.c src/oz1_gemm.c src/oz2_zpotrf.c src/oz2_zpack.c src/oz2_zi8.c
OBJ := $(SRC:.c=.o)

# ---- optional GPU offload of the binary64 products (src/oz2_gpu.cu) -----
#   make GPU=1                         H100 (sm_90, default)
#   make GPU=1 CUDA_ARCH=sm_121a       GB10 (DGX Spark)
# Run time: OZ2_GPU=1 (OZ2_GPU_DEV=n picks the device).  Without GPU=1 the
# library and every binary are exactly the CPU build.
GPU       ?= 0
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= sm_90
NVCC      ?= $(CUDA_HOME)/bin/nvcc
ifeq ($(GPU),1)
CFLAGS  += -DMPOZ2_GPU
OBJ     += src/oz2_gpu.o
LDFLAGS += -L $(CUDA_HOME)/lib64 -L $(CUDA_HOME)/lib -Wl,-rpath,$(CUDA_HOME)/lib64
LDLIBS  += -lcublas -lcudart -lstdc++ -lpthread
endif
src/oz2_gpu.o: src/oz2_gpu.cu src/oz2_gpu.h
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -std=c++17 -DMPOZ2_GPU -Xcompiler -fPIC -c $< -o $@
LIB := libmpoz2.a

# The complex part (src/oz2_z*.c, include/oz2_complex.h) additionally needs
# MPC, which lives alongside GMP/MPFR under $(GMP_PREFIX) in every build we
# have seen; override MPC_PREFIX if not.
MPC_PREFIX ?= $(GMP_PREFIX)
CFLAGS  += -I $(MPC_PREFIX)/include
LDFLAGS += -L $(MPC_PREFIX)/lib -Wl,-rpath,$(MPC_PREFIX)/lib
LDLIBS  := -lmpc $(LDLIBS)

TESTS := test/test_oz2 test/test_crt test/test_amx test/test_exp_gemm \
         test/test_slice test/test_zgemm test/test_zlu test/test_zherk
BENCH := bench/bench_zgemm bench/bench_zlu bench/bench_zherk bench/bench_lu2 bench/bench_zlu2 bench/bench_thin \
         bench/zmod_capacity bench/zphi_scan \
         bench/zmat_check bench/bench_oz1_f32 bench/blas_rate
DEMOS := examples/example

.PHONY: all check bench bench-dtq doc dist dtq-example install uninstall clean distclean cuda

all: $(LIB) $(DEMOS)

$(LIB): $(OBJ)
	$(AR) rcs $@ $^

%.o: %.c include/oz2.h include/oz2_lu2.h include/oz1.h src/oz2_internal.h src/oz2_gpu.h
	$(CC) $(CFLAGS) -c $< -o $@

test/%: test/%.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

bench: $(BENCH)
bench/%: bench/%.c bench/zmatgen.c bench/zmatgen.h $(LIB)
	$(CC) $(CFLAGS) $< bench/zmatgen.c $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

examples/%: examples/%.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

# Exit code 77 is the usual "skipped" convention: test/test_oz2 and
# test/test_amx need a real INT8 matrix engine and bail out with 77 on a CPU
# without one.  Everything else runs anywhere, because the library falls back
# to the binary64 back-end.
check: $(TESTS)
	@skip=0; \
	for t in $(TESTS); do \
	    echo "--- $$t ---"; \
	    ./$$t; rc=$$?; \
	    if [ $$rc -eq 77 ]; then skip=$$((skip+1)); \
	    elif [ $$rc -ne 0 ]; then echo "FAILED: $$t (exit $$rc)"; exit 1; fi; \
	done; \
	echo "all tests passed ($$skip skipped)"

# ---- optional: the dtq multi-component complex baseline -----------------
# bench/bench_zdtq measures complex GEMM and complex LU in dtq's arithmetic
# over the whole precision ladder (float/ds/ts/qs/double/dd/td/qd).  It is the
# CPU counterpart of cuda/examples/gdtq_zbench.cu and needs dtq (-lqd).
#
#   make bench-dtq DTQ_PREFIX=$HOME/local
#
# -ffp-contract=off: dtq's two_prod calls __builtin_fma explicitly so it is
# immune to contraction, but the other error-free transformations are plain
# expressions -- and on the GPU side exactly this cost td/qd about a hundred
# bits (see cuda/include/gdtq_zlinalg.cuh).  The flag is cheap insurance;
# `bench/bench_zdtq check' is what actually verifies the arithmetic.
bench-dtq: bench/bench_zdtq
bench/bench_zdtq: bench/bench_zdtq.cpp bench/zlinalg_dtq.h $(LIB)
	$(CXX) $(CFLAGS) -ffp-contract=off -I $(DTQ_PREFIX)/include $< $(LIB) \
	    -L $(DTQ_PREFIX)/lib -Wl,-rpath,$(DTQ_PREFIX)/lib -lqd \
	    $(LDFLAGS) $(LDLIBS) -o $@

# ---- optional: interoperability with the dtq library --------------------
# dtq provides dd_real / td_real / qd_real.  mpoz2 itself never includes a
# dtq header: the expansions are passed as plain double[nc] arrays.  This
# example shows that the two line up exactly.
CXX ?= g++
dtq-example: examples/example_dtq
examples/example_dtq: examples/example_dtq.cpp $(LIB)
	$(CXX) $(CFLAGS) -I $(DTQ_PREFIX)/include $< $(LIB) \
	    -L $(DTQ_PREFIX)/lib -Wl,-rpath,$(DTQ_PREFIX)/lib -lqd \
	    $(LDFLAGS) $(LDLIBS) -o $@

cuda:
	$(MAKE) -C cuda

# ---- the complex-scheme report -----------------------------------------
# Regenerates the measured tables from results/ and typesets doc/.
# Needs uplatex + dvipdfmx and a Japanese font map (kanji-config-updmap ipaex).
DOCNAME := oz2_complex_ja
doc: doc/$(DOCNAME).pdf
DOCSRC := $(wildcard doc/*.tex)
doc/$(DOCNAME).pdf: $(DOCSRC) doc/make_tables.py
	python3 doc/make_tables.py results doc
	cd doc && uplatex -interaction=nonstopmode $(DOCNAME).tex >/dev/null
	cd doc && uplatex -interaction=nonstopmode $(DOCNAME).tex >/dev/null
	cd doc && dvipdfmx -q $(DOCNAME).dvi

# ---- source distribution for another machine (e.g. the H100 box) --------
# Everything needed to build, test, benchmark and re-typeset the report:
# sources, benchmark drivers, the CUDA part, doc/ and the measured results so
# far.  Object files, libraries, built binaries and .git are left out.
DIST ?= mpoz2-complex-$(shell date +%Y%m%d)
dist:
	rm -rf /tmp/$(DIST)
	mkdir -p /tmp/$(DIST)
	tar cf - --exclude='.git' --exclude='*.o' --exclude='*.a' \
	         --exclude='*.aux' --exclude='*.log' --exclude='*.dvi' \
	         --exclude='*.toc' --exclude='*.tar.gz' \
	         Makefile README.md BUILD_H100.md LICENSE AUTHORS NEWS .gitignore \
	         include src test bench examples cuda doc results \
	  | (cd /tmp/$(DIST) && tar xf -)
	@# built binaries must not travel (they are for this architecture);
	@# detect them as ELF rather than by name -- the sources next to them
	@# have the same stems, and a glob would take those too.
	find /tmp/$(DIST) -type f -exec sh -c \
	    'file -b "$$1" | grep -q "^ELF"' _ {} \; -print -delete | \
	    sed 's|^/tmp/$(DIST)/|  dropped: |'
	tar czf $(DIST).tar.gz -C /tmp $(DIST)
	rm -rf /tmp/$(DIST)
	@echo "wrote $(DIST).tar.gz"
	@tar tzf $(DIST).tar.gz | wc -l | sed 's/^/  files: /'

install: $(LIB)
	install -d $(PREFIX)/lib $(PREFIX)/include
	install -m 644 $(LIB) $(PREFIX)/lib/
	install -m 644 include/oz2.h include/mpoz2.h $(PREFIX)/include/

install-cuda:
	$(MAKE) -C cuda install PREFIX=$(PREFIX)

uninstall:
	rm -f $(PREFIX)/lib/$(LIB) $(PREFIX)/include/oz2.h $(PREFIX)/include/mpoz2.h
	rm -rf $(PREFIX)/include/mpoz2

clean:
	rm -f $(OBJ) src/oz2_gpu.o $(TESTS) $(BENCH) $(DEMOS) examples/example_dtq bench/bench_zdtq
	-$(MAKE) -C cuda clean

distclean: clean
	rm -f $(LIB)
	rm -f doc/$(DOCNAME).aux doc/$(DOCNAME).log doc/$(DOCNAME).dvi doc/$(DOCNAME).toc
