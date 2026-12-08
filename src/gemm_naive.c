/*
 * Kernel 1: the textbook definition, C[i][j] = sum_p A[i][p] * B[p][j].
 *
 * The inner loop walks A along a row (stride 1, good) but walks B down a
 * column (stride N floats). For N = 1024 that is a 4 KiB jump per step, so
 * every B access touches a new cache line and only 4 of its 128 bytes are
 * used. This kernel exists as the correctness oracle and the baseline.
 */
#include "gemm.h"

void gemm_naive(int M, int N, int K, const float *A, const float *B, float *C)
{
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float acc = 0.0f;
            for (int p = 0; p < K; p++)
                acc += A[(long)i * K + p] * B[(long)p * N + j];
            C[(long)i * N + j] = acc;
        }
    }
}
