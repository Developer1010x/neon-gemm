# neon-gemm, explained

A walkthrough of what this repository does and why each step makes matrix
multiplication faster. It is written to be read top to bottom, then used as
interview prep. Measured numbers live in [README.md](README.md); this document
covers the reasoning behind them.

---

## 1. Why GEMM is the core of deep learning

GEMM (GEneral Matrix Multiply, `C = alpha*A*B + beta*C`) is where nearly all
of the arithmetic in a neural network happens:

- **Linear / fully connected layers** are literally `Y = X * W` with a batch
  of activations `X` (batch x in_features) and weights `W` (in x out).
- **Attention** in transformers is three projections (Q, K, V: GEMMs), then
  `Q * K^T` (a batched GEMM), softmax, then `P * V` (another batched GEMM),
  then the output projection (one more GEMM). The MLP block is two more GEMMs.
- **Convolutions** are usually lowered to GEMM (im2col, or implicit GEMM on
  GPUs), or done with algorithms that reuse the same tiling ideas.
- **Backward passes** are GEMMs too: `dX = dY * W^T`, `dW = X^T * dY`.

A rough rule: for a transformer, more than 90% of training and inference FLOPs
are matmuls. That is why NVIDIA put Tensor Cores on GPUs, Google built the TPU
around a systolic matrix unit, and Apple added the AMX/SME matrix unit to its
CPUs. If you understand how a fast GEMM is built, you understand the core loop
of every ML accelerator and every inference server you will ever run.

For an infrastructure engineer this matters concretely: "GPU utilisation" and
"MFU" (model FLOPs utilisation) are ultimately questions about how close the
GEMMs run to the hardware's peak, and whether they are compute-bound or
memory-bound.

---

## 2. Arithmetic intensity and the roofline model

**Arithmetic intensity** = FLOPs performed / bytes moved from memory.

For an `n x n` by `n x n` single-precision GEMM:

- FLOPs: `2 n^3` (n^3 multiplies and n^3 adds)
- Minimum bytes: read A and B, write C = `3 n^2 * 4` bytes
- Intensity: `2n^3 / 12n^2 = n/6` FLOP/byte. At n = 1024 that is ~170 FLOP/byte.

So GEMM *can* be extremely compute-bound: each loaded number can be reused
`O(n)` times. Compare vector addition (`c = a + b`): 1 FLOP per 12 bytes, an
intensity of 0.08. No amount of cleverness makes vector add compute-bound.

The **roofline model** says achievable performance is

```
attainable GFLOP/s = min( peak compute,  intensity * memory bandwidth )
```

Plot it on log-log axes and you get a sloped "memory roof" that meets a flat
"compute roof" at the *ridge point* (`peak / bandwidth`). Kernels left of the
ridge are memory-bound; right of it, compute-bound.

The catch: GEMM's intensity is only `n/6` if every element is loaded from DRAM
once. The naive loop does not achieve that, because it re-loads elements of B
over and over. Its *effective* intensity is about 2 FLOPs per 8 bytes loaded
(one A element and one B element per multiply-add), around 0.25 FLOP/byte, and
most of those loads miss the cache. The entire optimisation story below is
about raising effective intensity at every level of the memory hierarchy until
the kernel is limited by the FMA units and not by data movement.

The same reasoning applies one level down. The roofline exists between
registers and L1, L1 and L2, L2 and DRAM. A fast GEMM is a set of nested tiles,
each sized so that the data it reuses fits in one level of the hierarchy.

---

## 3. Cache hierarchy, and why loop order and tiling matter

Approximate numbers for the M4 this was benchmarked on (from `sysctl`):

| level | size | notes |
|---|---|---|
| registers | 32 x 128-bit NEON registers per core | 0 cycles |
| L1 data | 128 KiB per P-core, 64 KiB per E-core | ~3-4 cycles |
| L2 | 16 MiB shared by the P cluster, 4 MiB by the E cluster | ~15-20 cycles |
| DRAM | unified memory | ~100+ ns |
| cache line | 128 bytes | unit of transfer |

Memory moves in **cache lines** (128 bytes = 32 floats on Apple silicon). Two
properties matter:

1. **Spatial locality.** If you touch one float, the other 31 in that line
   arrive for free. Walking memory with stride 1 uses all 32; walking with
   stride `N` uses one and wastes 31.
2. **Temporal locality.** Data that is reused soon, while still in cache, is
   cheap. Data reused after the cache has cycled through megabytes of other
   data must be fetched again.

**Loop order (kernel 1 to kernel 2).** The naive `i, j, k` loop computes one
`C[i][j]` at a time as a dot product of row `i` of A with column `j` of B.
Column access in a row-major matrix is stride-`N`: for N = 1024 each step jumps
4 KiB, touching a new cache line *and* frequently a new 16 KiB page (TLB miss).
Swapping to `i, k, j` makes the innermost loop
`C[i][:] += A[i][k] * B[k][:]`, so both B and C are walked with stride 1. It is
the same arithmetic in a different order. The compiler can now auto-vectorise
the inner loop, and the hardware prefetcher can predict the access pattern.

**Tiling (kernel 3).** `ikj` still streams all of B (4 MiB at n = 1024) once
per row of C. Tiling restructures the loops so a small block of B (here
128 x 128 floats = 64 KiB) is reused by 64 rows of C before moving on. Each B
element now comes from DRAM once per tile instead of once per row.

Tiling has a cost: tiles of a large matrix are *strided* views. A 128-wide tile
of a 2048-wide matrix spans 128 rows that are 8 KiB apart. That means many
pages (TLB pressure) and, when the leading dimension is a power of two, rows
that map to the same cache sets and evict each other (**conflict misses**).
This is why tiled performance can dip at sizes like 512, 1024 or 2048, and why the
next step copies tiles into contiguous buffers.

---

## 4. Packing

Kernel 4 copies ("packs") blocks of A and B into small contiguous buffers
before computing on them (`pack_A`, `pack_B` in `src/gemm_neon.c`).

- **A block**: `MC x KC` (128 x 256 floats, 128 KiB), laid out as micro-panels
  of `MR = 8` rows. Inside a panel, for each `k` the 8 values
  `A[i..i+7][k]` are adjacent: exactly what the micro-kernel loads per step.
- **B block**: `KC x NC` (256 x 1536 floats, 1.5 MiB), laid out as micro-panels
  of `NR = 12` columns. Inside a panel, for each `k` the 12 values
  `B[k][j..j+11]` are adjacent.

Why copying data *speeds things up*:

1. **Copy once, read many times.** Each packed A element is read `NC/NR = 128`
   times by the micro-kernel; each packed B element `MC/MR = 16` times. The
   O(n^2) copy is amortised over O(n^3) work.
2. **Perfectly sequential reads.** The micro-kernel just increments two
   pointers. No strides, no TLB misses, no cache-set conflicts, and ideal
   prefetching.
3. **Edge handling disappears from the hot loop.** Packing zero-pads partial
   panels to full `MR`/`NR` width, so the kernel always computes a full 8 x 12
   tile. Only the final write-back of a partial tile needs bounds logic
   (`micro_tile`).

The five-loop structure (from Goto and van de Geijn's work, used by OpenBLAS
and BLIS) assigns each block to a cache level: a B micro-panel (`KC x NR`,
12 KiB) lives in L1, the packed A block in L2, the packed B block in L2/L3.

---

## 5. Register blocking and the micro-kernel

The innermost computation is the **micro-kernel**: an `8 x 12` block of C held
entirely in registers while it accumulates over `KC` steps.

Per step `k`, the kernel:

- loads 8 floats of A (2 NEON registers) and 12 floats of B (3 registers),
- performs the outer product `C_tile += a (8x1) * b (1x12)`:
  24 vector FMAs x 4 lanes = **96 multiply-adds from 5 loads**.

That is the key ratio. A naive loop does 1 FMA per 2 loads. The micro-kernel
does about 19 FMAs per load (96 / 5). Loads are no longer the bottleneck; the
FMA units are.

Why 8 x 12? Register budget. AArch64 has 32 vector registers:

```
accumulators  8 rows x 3 vectors = 24
A             2
B             3
total         29   (of 32)
```

A larger tile would spill accumulators to the stack and lose everything.
A smaller one (e.g. 4 x 4) would do fewer FMAs per load. There is also a
latency argument: an FMA takes several cycles to produce its result and a core
can issue several per cycle, so you need many *independent* accumulator chains
in flight to keep the pipes full. 24 independent chains is comfortably enough.

You can verify the compiler did what we intended. The hot loop in
`build/obj/gemm_neon.o` (`otool -tvV`) is 5 `ldr q` loads, 24 `fmla.4s`
instructions, a pointer increment and a branch. No loads or stores of
accumulators inside the loop.

---

## 6. SIMD and NEON FMA

NEON is ARM's 128-bit SIMD instruction set: one register holds 4 floats
(`float32x4_t`), and one instruction operates on all 4 lanes.

**FMA** (fused multiply-add) computes `acc + a*b` as one instruction with a
single rounding. That gives 2 FLOPs per lane per instruction, and slightly
better accuracy than a separate multiply and add.

The intrinsic used is `vfmaq_laneq_f32(acc, b, a, L)`:

```
acc[0..3] += b[0..3] * a[L]
```

It multiplies a full vector by **one lane of another register**. This is a
free broadcast: we load 8 A values into two registers once, then use each lane
in turn without a separate "duplicate to all lanes" instruction. In assembly it
appears as `fmla.4s v29, v10, v8[0]`. The lane index `L` must be a compile-time
constant, which is why the kernel uses a macro (`FMA_ROW`) rather than a loop
over rows.

Peak arithmetic: Apple's performance cores are widely reported to have four
128-bit FP/SIMD pipelines that can each issue an FMA every cycle:
`4 pipes x 4 lanes x 2 FLOPs = 32 FLOP/cycle` per core. At roughly 4 GHz that
is a theoretical ceiling in the low 100s of GFLOP/s per P-core. Compare that
ceiling to the measured single-threaded `neon` column in the README to see how
much is left on the table.

---

## 7. Threading and false sharing

Kernel 5 (`src/gemm_threaded.c`) parallelises over rows of C:

- C is split into horizontal **strips** (a multiple of `MR` rows each).
- Threads take strips from a shared `atomic_int` counter
  (`atomic_fetch_add`). There are no locks; each strip is an independent GEMM.
- Each thread has its own packing buffers.

**Why a work queue and not a static split?** The M4 has 4 performance and 6
efficiency cores. With a static `M / 10` split, P-core threads would finish
first and wait for the slower E-cores. With a queue, faster cores take more
strips. The strip size targets about 4 strips per thread, trading
load-balance granularity against per-strip overhead.

**False sharing** happens when two threads write *different* variables that
share a cache line. The coherence protocol moves the line back and forth
between cores on every write, even though no data is shared logically. Here:

- packing buffers are separate allocations aligned to 128 bytes, so threads
  never share a line in their hot write paths,
- the shared counter is touched once per strip, which is rare,
- strips of C are whole rows, so the only shared lines are at strip
  boundaries, and those lines are written once per micro-tile.

A classic false-sharing bug is a `float partial_sum[NTHREADS]` array that each
thread updates in a loop. All the sums sit in one cache line and the threads
fight over it. The fix is padding each slot to a full cache line.

**Simplifications compared to a production BLAS**, all deliberate:

- Threads are created per call (`pthread_create` / `join`). Production
  libraries keep a persistent pool, because creating threads costs tens of
  microseconds. That overhead is visible at small sizes, where `threaded` can
  be slower than single-threaded `neon`.
- Every strip re-packs the B blocks it needs. A production library packs B
  once into a shared buffer and synchronises with a barrier. macOS does not
  ship `pthread_barrier_t`, which is one reason this code avoids the pattern.
- Parallelism is 1-D (rows only). BLIS parallelises several loops at once
  so the work maps onto the shared L2 better.

---

## 8. Why Accelerate is still faster: AMX / SME

Apple's `cblas_sgemm` in Accelerate does not run on NEON. On Apple silicon it
uses the **matrix coprocessor**, historically an undocumented unit called AMX.
On M4, Apple exposes it through the standard ARMv9 **SME/SME2** (Scalable Matrix
Extension). This machine reports `hw.optional.arm.FEAT_SME: 1` and
`hw.optional.arm.FEAT_SME2: 1`.

The matrix unit computes **outer products into a large 2-D accumulator tile**
in one instruction. That is the same idea as our micro-kernel, but in hardware,
with far more multiply-adds per instruction than a 4-lane NEON FMA. A NEON
kernel cannot catch it on large GEMMs, regardless of tuning.

Other differences that are not hardware:

- years of per-chip tuning of block sizes and prefetching,
- a persistent thread pool and smarter work partitioning,
- packed-B sharing across threads.

The honest framing for this project is that the NEON kernels show the
algorithm. Accelerate shows what dedicated matrix hardware adds on top. GPUs
(Tensor Cores) and TPUs (systolic arrays) add the same kind of unit.

The Accelerate numbers also vary with conditions. It decides internally how
many threads and which units to use, and on this machine its results were
sensitive to system load and power mode (see the README).

---

## 9. How this maps to GPU kernels (CUDA, Triton)

Every concept here has a direct GPU counterpart. The hierarchy has the same
structure, with different names and sizes:

| this repo (CPU) | GPU (CUDA) |
|---|---|
| thread works on a strip of C | **thread block (CTA)** computes one tile of C, e.g. 128 x 128 |
| packed A/B blocks in L2/L1 | A/B tiles staged into **shared memory** (SMEM) |
| `KC` loop: rank-KC updates | the K-loop over tiles, often **double/multi-buffered** with async copies (`cp.async`, TMA on Hopper) |
| 8 x 12 register micro-tile | each **thread/warp** owns a register tile of C ("register blocking") |
| NEON `fmla` on 4 lanes | warp-level **Tensor Core MMA** (`mma.sync`, `wgmma`) on fragments like 16 x 8 x 16 |
| packing to avoid strided access | **coalesced** global loads and **swizzled** SMEM layouts to avoid bank conflicts |
| power-of-two conflict misses | shared-memory **bank conflicts** |
| work queue over P/E cores | **persistent kernels** / stream-K to balance work across SMs |
| AMX/SME outer-product unit | Tensor Cores |

**Triton** lets you write the CTA-level tile program in Python
(`tl.load` a `BLOCK_M x BLOCK_K` tile, `tl.dot`, accumulate, `tl.store`). The
compiler handles the shared-memory staging, register tiling and Tensor Core
instruction selection. Choosing `BLOCK_M/N/K` and `num_warps` in a Triton
autotune config is the same decision as choosing `MC/NC/KC/MR/NR` here.

**CUTLASS** is essentially the GPU version of BLIS. It has the same nested
tile hierarchy (threadblock tile, warp tile, instruction tile), expressed with
C++ templates.

The roofline carries over too. An LLM's decode step (batch 1) is a
matrix-*vector* product with intensity around 1 FLOP/byte. It is memory-bound
on every GPU ever made, which is why inference servers batch requests: batching
turns GEMV back into GEMM.

---

## 10. Guided tour of the files

| file | what to look at |
|---|---|
| `include/gemm.h` | The public API. One signature for all kernels, `C = A*B`, row-major. |
| `src/gemm_naive.c` | Kernel 1. The definition of matmul. Used as the test oracle. |
| `src/gemm_reorder.c` | Kernel 2. The same loops in `i,k,j` order: unit-stride inner loop that the compiler vectorises. |
| `src/gemm_tiled.c` | Kernel 3. Cache blocking with `TI/TK/TJ` tiles. Read the header comment for what it still gets wrong. |
| `src/gemm_internal.h` | Block-size constants `MR, NR, KC, MC, NC`, with the cache-level reasoning for each. |
| `src/gemm_neon.c` | Kernel 4, the main one. `pack_A`, `pack_B`, `micro_kernel_8x12` (NEON intrinsics), `micro_tile` (edge handling), `gemm_packed` (the five loops). |
| `src/gemm_threaded.c` | Kernel 5. The atomic strip queue, per-thread workspaces, thread-count selection (`NEON_GEMM_THREADS`). |
| `tests/test_gemm.c` | The correctness harness. Read the header for the error bound `|err| <= 2*K*eps*(|A|*|B|)`. It uses NaN-poisoned outputs, odd and rectangular shapes, and 1/3/16-thread variants. |
| `bench/bench_gemm.c` | Warm-up, median of 7, GFLOP/s, a correctness check against Accelerate, and CSV + Markdown output. |
| `python/neon_gemm.py` | A ctypes binding: zero-copy pointers into `array('f')` buffers, checked against pure Python. |
| `Makefile` | `-Werror` keeps the build warning-free; `test` runs the suite twice (`-O3` and ASan+UBSan) plus the Python check. |

A suggested reading order is naive, then reorder, tiled, `gemm_internal.h`,
`gemm_neon.c` (bottom-up: `gemm_packed`, then `pack_*`, then the kernel), and
finally threaded.

---

## 11. Ten likely interview questions (with answers)

**1. Why is matrix multiplication compute-bound while vector addition is
memory-bound?**
Arithmetic intensity. GEMM does `2n^3` FLOPs on `3n^2` data, so each element
can be reused `O(n)` times, giving intensity `n/6` FLOP/byte. Vector add does 1
FLOP per 3 elements with no reuse. Once intensity is above the machine's ridge
point (peak FLOP/s divided by bandwidth), you are compute-bound, but only if the
kernel actually realises that reuse through tiling.

**2. Swapping loop order from ijk to ikj gave a big speed-up with the same
arithmetic. Why?**
In row-major storage, ijk walks B down a column (stride N), so every access
touches a new cache line and often a new page. ikj makes the inner loop a
stride-1 sweep over rows of B and C. That uses whole cache lines, lets the
prefetcher work, and lets the compiler vectorise.

**3. What is tiling/blocking, and how do you choose a tile size?**
Restructuring loops so a sub-block of the data is reused many times while it
stays in a given cache level. The working set of the tile, roughly the A, B
and C blocks touched in the inner loops, must fit in the target cache with
headroom. Here a `KC x NR` B micro-panel targets L1 (12 KiB) and the
`MC x KC` A block targets L2 (128 KiB). In practice you start from cache sizes
and then tune empirically.

**4. Why copy (pack) the matrices? Isn't copying wasted work?**
Packing is O(n^2) and the compute is O(n^3), so the cost is amortised. The
payoff is contiguous, sequential, aligned reads in the hot loop: no strides, no
TLB misses, no conflict misses from power-of-two leading dimensions. Zero
padding also removes edge cases from the micro-kernel.

**5. What is a micro-kernel, and what limits its size?**
The innermost routine that keeps an `MR x NR` tile of C in registers and
performs rank-1 updates over K. A bigger tile means more FMAs per load, but it
is bounded by the register file. On AArch64, 8 x 12 floats uses 24 accumulator
registers plus 5 for operands, out of 32. It also needs enough independent
accumulators to hide FMA latency across the parallel FMA pipes.

**6. What does `vfmaq_laneq_f32` do, and why use it over `vfmaq_f32`?**
It computes `acc + b * a[lane]`: a vector FMA where one operand is a single
lane of another register, broadcast for free. It lets us load 8 A values into
two registers once and use each lane, with no separate `dup` instruction per
row. Fewer instructions means more issue slots for FMAs.

**7. How do you parallelise GEMM, and what is false sharing?**
Partition C, here into row strips taken from an atomic work queue, so threads
write disjoint outputs and need no locks. False sharing is when threads write
distinct variables that share a cache line, causing coherence traffic. Avoid
it with per-thread buffers, cache-line alignment or padding, and partitions
along cache-line boundaries. On big.LITTLE-style chips, use dynamic scheduling
so fast cores are not left waiting on slow ones.

**8. Your NEON kernel is well below Accelerate. Why, and is that a problem?**
Accelerate uses Apple's matrix coprocessor (AMX, exposed as SME/SME2 on M4),
which does whole outer products per instruction. NEON is a 4-lane vector unit.
Accelerate also has per-chip tuning and a persistent thread pool. It is not a
problem. The point is to understand the algorithm. In production, call the
vendor BLAS (Accelerate, MKL, cuBLAS) and know how to tell when it is being
used badly, for example with tiny matrices, bad layouts or thread
oversubscription.

**9. How would you test a GEMM kernel's correctness?**
Compare against a trusted reference with an error bound that accounts for
floating-point reordering. Use `|C - C_ref| <= c * K * eps * (|A|*|B|)`
element-wise, not exact equality or a fixed epsilon. Use odd and rectangular
sizes that hit every edge path (smaller than a tile, tile+1, crossing the K
block). Poison the output with NaN to catch unwritten elements, run under
ASan/UBSan, and vary thread counts. Then prove the harness catches bugs: break
the kernel on purpose and confirm the test fails. (For this harness, an
off-by-one in the edge-tile copy fails 55 of 98 checks.)

A curiosity you may see in `results/bench.csv`: the `rel_err_vs_accelerate`
column is exactly 0. That is not a broken check. Every kernel here, and
Accelerate on these inputs, accumulates each `C[i][j]` in the same order
(`k = 0, 1, 2, ...`) using fused multiply-adds. Clang contracts `acc += a*b`
into an FMA by default. Identical operations in an identical order give
bitwise-identical results. Change the order, for example by splitting K
across threads, and the results will differ in the last bits. The test's
error bound exists for that case.

**10. How does this map to writing a CUDA or Triton matmul?**
Same hierarchy. A thread block computes a C tile. A and B tiles are staged
from global memory into shared memory (the packing step), double-buffered
across the K loop. Each warp or thread holds a register tile (the
micro-kernel), and the innermost op is a Tensor Core MMA instead of NEON FMA.
Concerns map too: coalescing and swizzling replace packing, and bank conflicts
replace cache-set conflicts. In Triton you pick `BLOCK_M/N/K` and
`num_warps`, the analogue of `MC/NC/KC/MR/NR`.

---

## Further reading

- Kazushige Goto and Robert van de Geijn, *Anatomy of High-Performance Matrix
  Multiplication* (ACM TOMS, 2008): the five-loop algorithm used here.
- Field Van Zee and Robert van de Geijn, *BLIS: A Framework for Rapidly
  Instantiating BLAS Functionality* (ACM TOMS, 2015).
- Samuel Williams, Andrew Waterman, David Patterson, *Roofline: An Insightful
  Visual Performance Model for Multicore Architectures* (CACM, 2009).
- The NVIDIA CUTLASS documentation (GEMM hierarchy) and the Triton matmul
  tutorial: the GPU versions of the same ideas.
