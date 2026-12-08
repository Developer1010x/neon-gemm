/*
 * Kernel 2: identical arithmetic to the naive kernel, loops swapped to i-k-j.
 *
 * Now the innermost loop is  C[i][:] += A[i][p] * B[p][:]  -- a scalar times
 * a contiguous row of B added into a contiguous row of C. Both streams are
 * unit-stride, so every byte of every fetched cache line is used, and the
 * compiler can auto-vectorise the j loop into NEON FMAs on its own.
 *
 * What it does NOT fix: for large N, the row C[i][:] and the whole of B do
 * not fit in cache, so B is streamed from memory once per row of C.
 */
#include "gemm.h"

void gemm_reorder(int M, int N, int K, const float *restrict A,
                  const float *restrict B, float *restrict C)
{
    for (int i = 0; i < M; i++) {
        float *restrict c = C + (long)i * N;
        for (int j = 0; j < N; j++)
            c[j] = 0.0f;
        for (int p = 0; p < K; p++) {
            const float a = A[(long)i * K + p];
            const float *restrict b = B + (long)p * N;
            for (int j = 0; j < N; j++)
                c[j] += a * b[j];
        }
    }
}
