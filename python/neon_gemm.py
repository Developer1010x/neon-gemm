"""Call the native SGEMM kernels from Python using only the standard library.

This is the same mechanism (in miniature) that ML frameworks use to reach
native kernels: load a shared library, describe the C function signature,
and hand it raw pointers to contiguous float buffers. PyTorch and NumPy do
this through compiled extension modules rather than ctypes, but the contract
is identical -- the Python side owns the memory, the C side reads A and B
and writes C in place, with no copies.

Run after `make build`:  python3 python/neon_gemm.py
"""

import ctypes
import os
import random
import sys
import time
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.join(HERE, "..", "build", "libneongemm.dylib")

FloatPtr = ctypes.POINTER(ctypes.c_float)


def load_library(path=LIB_PATH):
    lib = ctypes.CDLL(path)
    # void gemm_xxx(int M, int N, int K, const float *A, const float *B, float *C)
    for name in ("gemm_naive", "gemm_reorder", "gemm_tiled", "gemm_neon", "gemm_threaded"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, FloatPtr, FloatPtr, FloatPtr]
        fn.restype = None
    return lib


def as_ptr(buf):
    """Zero-copy pointer into an array('f') buffer."""
    addr, _ = buf.buffer_info()
    return ctypes.cast(addr, FloatPtr)


def matmul(lib, A, B, M, N, K, kernel="gemm_threaded"):
    """C = A @ B for row-major flat array('f') buffers."""
    if len(A) != M * K or len(B) != K * N:
        raise ValueError("buffer sizes do not match M, N, K")
    C = array("f", bytes(4 * M * N))
    getattr(lib, kernel)(M, N, K, as_ptr(A), as_ptr(B), as_ptr(C))
    return C


def matmul_python(A, B, M, N, K):
    """Pure-Python reference (slow, double precision accumulation)."""
    C = [0.0] * (M * N)
    for i in range(M):
        for p in range(K):
            a = A[i * K + p]
            row = p * N
            for j in range(N):
                C[i * N + j] += a * B[row + j]
    return C


def main():
    if not os.path.exists(LIB_PATH):
        sys.exit("build/libneongemm.dylib not found -- run `make build` first")
    lib = load_library()
    rng = random.Random(42)

    for (M, N, K) in [(1, 1, 1), (7, 13, 5), (33, 17, 65)]:
        A = array("f", (rng.uniform(-1, 1) for _ in range(M * K)))
        B = array("f", (rng.uniform(-1, 1) for _ in range(K * N)))
        want = matmul_python(A, B, M, N, K)
        for kernel in ("gemm_reorder", "gemm_tiled", "gemm_neon", "gemm_threaded"):
            got = matmul(lib, A, B, M, N, K, kernel)
            err = max(abs(g - w) for g, w in zip(got, want))
            if err > 1e-4 * K:
                sys.exit("FAIL %s %dx%dx%d max abs err %g" % (kernel, M, N, K, err))
        print("ok   python binding M=%d N=%d K=%d (4 kernels match pure Python)" % (M, N, K))

    n = 512
    A = array("f", (rng.uniform(-1, 1) for _ in range(n * n)))
    B = array("f", (rng.uniform(-1, 1) for _ in range(n * n)))
    matmul(lib, A, B, n, n, n)  # warm-up
    t0 = time.perf_counter()
    matmul(lib, A, B, n, n, n)
    dt = time.perf_counter() - t0
    print("gemm_threaded via ctypes, n=%d: %.2f ms, %.1f GFLOP/s" % (n, dt * 1e3, 2 * n ** 3 / dt * 1e-9))


if __name__ == "__main__":
    main()
