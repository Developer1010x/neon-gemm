/*
 * Kernel 3: cache blocking (tiling) of the i-k-j loop nest.
 *
 * Instead of sweeping whole rows, we work on a TI x TJ tile of C using a
 * TK x TJ tile of B. The B tile (TK*TJ*4 bytes = 64 KiB here) stays resident
 * in L1/L2 while it is reused by all TI rows of the C tile, so each B element
 * loaded from memory is used TI times instead of once.
 *
 * Remaining weaknesses that kernel 4 fixes:
 *   - the C tile is re-loaded and re-stored for every p (memory-bound inner loop:
 *     2 loads + 1 store per FMA),
 *   - the tiles are strided views into the big matrices (TLB + prefetch unfriendly),
 *   - vectorisation is left to the auto-vectoriser.
 */
#include "gemm.h"

enum { TI = 64, TK = 128, TJ = 128 };

static inline int imin(int a, int b) { return a < b ? a : b; }

void gemm_tiled(int M, int N, int K, const float *restrict A,
                const float *restrict B, float *restrict C)
{
    for (long i = 0; i < (long)M * N; i++)
        C[i] = 0.0f;

    for (int i0 = 0; i0 < M; i0 += TI) {
        const int i1 = imin(i0 + TI, M);
        for (int p0 = 0; p0 < K; p0 += TK) {
            const int p1 = imin(p0 + TK, K);
            for (int j0 = 0; j0 < N; j0 += TJ) {
                const int j1 = imin(j0 + TJ, N);
                /* One tile: C[i0:i1, j0:j1] += A[i0:i1, p0:p1] * B[p0:p1, j0:j1] */
                for (int i = i0; i < i1; i++) {
                    float *restrict c = C + (long)i * N;
                    for (int p = p0; p < p1; p++) {
                        const float a = A[(long)i * K + p];
                        const float *restrict b = B + (long)p * N;
                        for (int j = j0; j < j1; j++)
                            c[j] += a * b[j];
                    }
                }
            }
        }
    }
}
