# neon-gemm

Single-precision matrix multiply (SGEMM, `C = A * B`, row-major) for Apple
silicon, built up in five steps from the textbook triple loop to a packed,
register-blocked ARM NEON micro-kernel running on all cores. Each step is
benchmarked against Apple Accelerate's `cblas_sgemm`.

GEMM accounts for most of the FLOPs in deep learning (linear layers,
attention, convolutions via im2col). The tiling, packing and register-blocking
ideas used here are the same ones behind BLIS/OpenBLAS on CPUs and
CUTLASS/Triton on GPUs. For a full walkthrough, including roofline, caches,
NEON, threading, the GPU mapping and interview questions, see
**[EXPLAINED.md](EXPLAINED.md)**.

## The kernels

| # | function | idea |
|---|---|---|
| 1 | `gemm_naive` | textbook `i,j,k` loop; the correctness oracle |
| 2 | `gemm_reorder` | `i,k,j` order: unit-stride inner loop that the compiler auto-vectorises |
| 3 | `gemm_tiled` | cache blocking of the `i,k,j` nest |
| 4 | `gemm_neon` | Goto/BLIS five-loop algorithm: packed A/B panels + 8x12 NEON micro-kernel (`vfmaq_laneq_f32`) |
| 5 | `gemm_threaded` | kernel 4 over pthreads, with an atomic work queue of row strips (copes with mixed P/E cores) |

All kernels share one signature, declared in [`include/gemm.h`](include/gemm.h):

```c
void gemm_xxx(int M, int N, int K, const float *A, const float *B, float *C);
```

## Quickstart

Requirements: macOS on Apple silicon (arm64), Xcode command line tools
(`clang`, `make`). Python 3 is optional and only needed for the binding demo.

```sh
make build   # library, tests, benchmark; -Wall -Wextra -Wpedantic -Werror
make test    # -O3 tests, then ASan+UBSan tests, then the Python ctypes check
make bench   # writes results/bench.csv and results/bench.md
make clean
```

`gemm_threaded` uses all online CPUs by default. Override with
`NEON_GEMM_THREADS=4 make bench`.

Calling the kernels from Python (stdlib only, via ctypes):

```sh
make build && python3 python/neon_gemm.py
```

## Benchmark results

Machine: **Apple M4** (`sysctl -n machdep.cpu.brand_string`), **10 cores**
(4 performance + 6 efficiency, `hw.perflevel0/1.physicalcpu`), macOS 26.7.3,
Apple clang 21.0.0. Square `M = N = K`, GFLOP/s = `2n^3 / time`, median of 7
runs after 1 warm-up. Higher is better. `threaded` used 10 threads;
`accelerate` chooses its own threading and hardware. Every kernel's output was
checked against Accelerate during the run. Raw data:
[`results/bench.csv`](results/bench.csv).

| size | naive | reorder | tiled | neon | threaded | accelerate |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2.0 | 20.2 | 20.2 | 54.5 | 36.5 | 838.9 |
| 256 | 1.7 | 14.2 | 15.8 | 43.9 | 111.5 | 684.8 |
| 512 | 1.2 | 8.6 | 7.4 | 30.4 | 85.8 | 217.9 |
| 768 | 1.1 | 7.2 | 6.0 | 20.6 | 35.0 | 86.3 |
| 1024 | 0.3 | 6.3 | 5.3 | 25.3 | 39.9 | 87.8 |
| 1536 | – | 5.6 | 5.7 | 27.0 | 49.6 | 87.0 |
| 2048 | – | 6.3 | 5.2 | 26.7 | 46.8 | 99.9 |

`–` means skipped: the naive kernel takes too long above n = 1024.

**Read this table with its caveat.** The run was made with macOS **Low Power
Mode enabled** (`pmset -g` reports `lowpowermode 1`), on a laptop running other
applications. Low Power Mode caps sustained clock speeds. Every column,
including Accelerate, falls as the run goes on and the matrices get larger.
Run-to-run variance was large: in an earlier run of the same kernels on the
same machine, `neon` reached 60.5 GFLOP/s at n = 1536, `threaded` 259.0
GFLOP/s and `accelerate` 951.9 GFLOP/s at n = 512. Treat the absolute numbers
as a lower bound and the *ordering* of the columns as the result. For
publication-quality numbers, rerun `make bench` on AC power with Low Power Mode
off and nothing else running.

What the table shows in spite of that:

- **Loop order alone** (naive to reorder) is a 6x-21x win: same arithmetic,
  cache-friendly access.
- **Naive tiling** (kernel 3) does not consistently beat the reordered loop here. Its tiles
  are strided views into the big matrices, so it suffers TLB and conflict
  misses. Kernel 4's packing step fixes that.
- **Packing + the NEON micro-kernel** gives 2.7x-4.8x over the auto-vectorised
  loops on one core.
- **Threading** gives another 1.6x-2.8x for n >= 256, which is well short of
  10x. Part of the gap is the throttled clocks and the six slower E-cores, and
  part is the simple threading design (see limitations). It loses to single-threaded at
  n = 128, where creating threads costs more than the work saves.
- **Accelerate** is 1.8x-15x faster than the best kernel here (see limitations).

## Correctness

`tests/test_gemm.c` checks kernels 2-5, plus `gemm_threaded` forced to 1, 3
and 16 threads, against the naive kernel on:

- square sizes 1, 7, 33, 127, 257, 513 (smaller than a micro-tile, one past a
  tile boundary, crossing the K-block twice),
- 8 rectangular shapes, e.g. 9 x 1537 x 17 and 127 x 257 x 1, to catch M/N/K
  and leading-dimension mix-ups.

The tolerance is the standard floating-point dot-product error bound, applied
element-wise: `|C - C_ref| <= 2 * K * FLT_EPSILON * (|A| * |B|)`. It is not a
magic epsilon. The output buffer is filled with NaN first, so any element a
kernel forgets to write fails the check. The suite runs twice: once at `-O3`
and once built with `-fsanitize=address,undefined`. To confirm the harness
catches real bugs, an off-by-one was deliberately injected into the edge-tile
write-back, and 55 of 98 checks failed.

```
$ make test
...
98/98 kernel-shape checks passed      (optimised build)
98/98 kernel-shape checks passed      (ASan + UBSan build)
ok   python binding ...
```

## Layout

```
include/gemm.h          public API
src/gemm_naive.c        kernel 1
src/gemm_reorder.c      kernel 2
src/gemm_tiled.c        kernel 3
src/gemm_internal.h     block sizes (MR, NR, KC, MC, NC) and workspace
src/gemm_neon.c         kernel 4: packing + NEON micro-kernel + five loops
src/gemm_threaded.c     kernel 5: pthreads work queue
tests/test_gemm.c       correctness harness
bench/bench_gemm.c      benchmark harness (CSV + Markdown output)
python/neon_gemm.py     ctypes binding demo
results/                benchmark output from the run above
EXPLAINED.md            teaching walkthrough + interview Q&A
```

## Limitations

- **Accelerate uses dedicated matrix hardware.** On Apple silicon,
  `cblas_sgemm` runs on Apple's matrix coprocessor (AMX; on M4 exposed as
  ARMv9 SME/SME2, which this machine reports via `hw.optional.arm.FEAT_SME2`).
  It computes whole outer products per instruction. A NEON kernel works 4
  lanes at a time and cannot reach that ceiling. This project does not
  target SME.
- **Block sizes are hand-picked, not auto-tuned.** `KC=256, MC=128, NC=1536,
  MR=8, NR=12` come from cache-size reasoning (see `src/gemm_internal.h`).
  An autotuner sweeping them per chip would likely find more.
- **Threading is simple.** Threads are created per call, with no persistent
  pool, so small matrices are slower threaded than single-threaded. Each row
  strip re-packs the B blocks it needs instead of sharing one packed copy.
  Parallelism is over rows of C only.
- **Scope**: row-major, no transposes, no `alpha`/`beta`, contiguous matrices
  only (the internal `gemm_packed` does accept leading dimensions), `int`
  dimensions, FP32 only. No FP16/BF16 path.
- **Benchmark conditions**: see the Low Power Mode caveat above. The harness
  raises its QoS class to `USER_INTERACTIVE` so macOS prefers P-cores, but it
  does not pin threads (macOS offers no hard core affinity).
- macOS/arm64 only: the micro-kernel uses `<arm_neon.h>` and the benchmark
  links Accelerate.

## References

- K. Goto, R. van de Geijn, *Anatomy of High-Performance Matrix
  Multiplication*, ACM TOMS 2008.
- F. Van Zee, R. van de Geijn, *BLIS: A Framework for Rapidly Instantiating
  BLAS Functionality*, ACM TOMS 2015.
- S. Williams, A. Waterman, D. Patterson, *Roofline*, CACM 2009.
