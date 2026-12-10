# neon-gemm: design

The theory is in [EXPLAINED.md](../EXPLAINED.md). This document describes how the code is organised.

## Kernel 5 and kernel 4

```mermaid
flowchart TD
    A[gemm_threaded: cut C into row strips] --> Q[Threads take strips from an atomic counter]
    Q --> B[Pack a block of B]
    B --> P[Pack a block of A]
    P --> M[8x12 NEON micro-kernel writes a tile of C]
```

## Files

| File | Responsibility |
|---|---|
| `include/gemm.h` | public API |
| `src/gemm_naive.c` | triple loop, the reference |
| `src/gemm_reorder.c` | `i,k,j` loop order |
| `src/gemm_tiled.c` | 64 x 128 x 128 tiles |
| `src/gemm_internal.h` | block sizes and packing workspace |
| `src/gemm_neon.c` | packing, micro-kernel and the five loops |
| `src/gemm_threaded.c` | strips, work counter and threads |
| `bench/bench_gemm.c` | timing and output files |

## Packed kernel

- The micro-tile is 8 x 12, held in 24 NEON registers.
- `KC = 256`, `MC = 128` and `NC = 1536` set the packed block sizes.
- Edge panels are padded with zeros, so the micro-kernel has no bounds checks.
- Buffers are aligned to 128 bytes.

## Threading

Strips are a multiple of 8 rows, aiming at about four per thread and never larger than `MC`.
Each thread has its own packing buffers, so the only shared mutable word is the counter. If a
thread cannot be created, the others finish the work. The kernels return nothing: if the packing
buffers cannot be allocated, the threaded kernel aborts the process.

## Decisions and trade-offs

- Threads are created on each call: simple, but small matrices run slower than on one thread.
- Each strip packs B again: no synchronisation, at the cost of repeated copying.
- Block sizes are fixed by hand, not tuned automatically.
