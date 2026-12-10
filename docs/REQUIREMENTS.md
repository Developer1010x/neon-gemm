# neon-gemm: requirements

This document describes what the project does.

## Purpose

To show, step by step, how a fast single-precision matrix multiply is built on Apple silicon,
and to measure each step against Apple Accelerate.

## Users

- Someone learning about caches, packing, SIMD and threading.
- Someone who wants to reproduce the measurements on an Apple silicon Mac.

## Functional requirements

| ID | The project must | Where |
|---|---|---|
| F1 | compute `C = A * B` for dense row-major fp32 matrices with five kernels sharing one signature | `include/gemm.h`, `src/` |
| F2 | allow the thread count to be chosen | `NEON_GEMM_THREADS`, `gemm_threaded_nt` |
| F3 | test kernels 2 to 5 against the naive kernel | `tests/test_gemm.c` |
| F4 | benchmark every kernel and Accelerate, writing CSV and Markdown | `bench/bench_gemm.c` |
| F5 | show how to call the library from Python | `python/neon_gemm.py` |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Results lie within the dot-product rounding bound | `tests/test_gemm.c` |
| N2 | Every output element is written | the output is filled with NaN before each call |
| N3 | No memory errors or undefined behaviour in the tests | `make test` also runs an ASan and UBSan build |
| N4 | The code compiles without warnings | `-Wall -Wextra -Wpedantic -Werror` |

## Environment

macOS on Apple silicon (arm64) with `clang` and `make`. Python 3 is needed only for the binding
check that `make test` runs.

## Out of scope

- Other processors and operating systems.
- Data types other than fp32.
- Transposes, `alpha` and `beta`.
- SME or AMX matrix instructions.
