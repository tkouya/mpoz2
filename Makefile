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

GMP_PREFIX  ?= /usr/local
DTQ_PREFIX  ?= /usr/local

ifeq ($(UNAME_M),aarch64)
BLAS_PREFIX ?= /opt/OpenBLAS
ARCHFLAGS   ?= -march=armv9-a+i8mm
KERNEL      := src/oz2_i8mm.c
else
BLAS_PREFIX ?= /usr/local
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
       src/oz2_mp_io.c src/oz2_auto.c src/oz2_lu.c
OBJ := $(SRC:.c=.o)
LIB := libmpoz2.a

TESTS := test/test_oz2 test/test_crt test/test_amx test/test_exp_gemm \
         test/test_slice
DEMOS := examples/example

.PHONY: all check dtq-example install uninstall clean distclean cuda

all: $(LIB) $(DEMOS)

$(LIB): $(OBJ)
	$(AR) rcs $@ $^

%.o: %.c include/oz2.h src/oz2_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

test/%: test/%.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

examples/%: examples/%.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDFLAGS) $(LDLIBS) -o $@

check: $(TESTS)
	@for t in $(TESTS); do echo "--- $$t ---"; ./$$t || exit 1; done
	@echo "all tests passed"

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
	rm -f $(OBJ) $(TESTS) $(DEMOS) examples/example_dtq
	-$(MAKE) -C cuda clean

distclean: clean
	rm -f $(LIB)
