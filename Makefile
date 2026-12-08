# neon-gemm -- build, test and benchmark SGEMM kernels on Apple silicon.
#
#   make build   compile library, tests, benchmark (warnings are errors)
#   make test    correctness tests: optimised build + ASan/UBSan build + Python binding
#   make bench   run the benchmark, write results/bench.csv and results/bench.md
#   make clean   remove build/

# Use clang unless the caller passes CC=...
ifeq ($(origin CC),default)
CC      := clang
endif

WARN    := -Wall -Wextra -Wpedantic -Werror
CFLAGS  := -std=c11 -O3 -mcpu=native $(WARN) -Iinclude
SANFLAGS := -std=c11 -O1 -g -fno-omit-frame-pointer \
            -fsanitize=address,undefined -fno-sanitize-recover=all $(WARN) -Iinclude
LDLIBS  := -lpthread

PYTHON  ?= python3

SRCS    := src/gemm_naive.c src/gemm_reorder.c src/gemm_tiled.c \
           src/gemm_neon.c src/gemm_threaded.c
HDRS    := include/gemm.h src/gemm_internal.h
OBJS    := $(SRCS:src/%.c=build/obj/%.o)

LIB     := build/libneongemm.a
DYLIB   := build/libneongemm.dylib
TEST    := build/test_gemm
TEST_SAN := build/test_gemm_san
BENCH   := build/bench_gemm

.PHONY: all build test bench clean

all: build

build: $(LIB) $(DYLIB) $(TEST) $(TEST_SAN) $(BENCH)

build/obj/%.o: src/%.c $(HDRS) | build/obj
	$(CC) $(CFLAGS) -c $< -o $@

build/obj:
	mkdir -p $@

$(LIB): $(OBJS)
	ar rcs $@ $^

# Shared library for the Python ctypes demo (python/neon_gemm.py).
$(DYLIB): $(OBJS)
	$(CC) -dynamiclib -o $@ $^ $(LDLIBS)

$(TEST): tests/test_gemm.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDLIBS) -o $@

# Same tests, unoptimised kernels rebuilt with Address + UndefinedBehavior
# sanitizers: catches out-of-bounds packing/edge-tile accesses and UB.
$(TEST_SAN): tests/test_gemm.c $(SRCS) $(HDRS)
	$(CC) $(SANFLAGS) tests/test_gemm.c $(SRCS) $(LDLIBS) -o $@

$(BENCH): bench/bench_gemm.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) $(LDLIBS) -framework Accelerate -o $@

test: $(TEST) $(TEST_SAN) $(DYLIB)
	@echo "== optimised build (-O3) =="
	./$(TEST)
	@echo "== sanitizer build (-fsanitize=address,undefined) =="
	./$(TEST_SAN)
	@echo "== Python ctypes binding =="
	$(PYTHON) python/neon_gemm.py

bench: $(BENCH)
	@mkdir -p results
	./$(BENCH) results/bench.csv results/bench.md

clean:
	rm -rf build
