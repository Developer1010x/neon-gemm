/*
 * neon-gemm: single-precision matrix multiply, from textbook to tuned.
 *
 * Every kernel computes  C = A * B  for dense row-major matrices:
 *
 *     A is M x K  (element (i,p) at A[i*K + p])
 *     B is K x N  (element (p,j) at B[p*N + j])
 *     C is M x N  (element (i,j) at C[i*N + j])
 *
 * C is fully overwritten; its previous contents are ignored.
 * All kernels share one signature so the test and benchmark harnesses can
 * drive them through a single table of function pointers.
 */
#ifndef NEON_GEMM_H
#define NEON_GEMM_H

typedef void (*gemm_fn)(int M, int N, int K,
                        const float *A, const float *B, float *C);

/* 1. Textbook triple loop (i, j, k). Strided walk down B's columns. */
void gemm_naive(int M, int N, int K, const float *A, const float *B, float *C);

/* 2. Same arithmetic, loops reordered to (i, k, j): unit-stride inner loop. */
void gemm_reorder(int M, int N, int K, const float *A, const float *B, float *C);

/* 3. Cache-blocked (tiled) version of the (i, k, j) loop nest. */
void gemm_tiled(int M, int N, int K, const float *A, const float *B, float *C);

/* 4. Packed panels + 8x12 NEON register-blocked micro-kernel, one thread. */
void gemm_neon(int M, int N, int K, const float *A, const float *B, float *C);

/* 5. Kernel 4 spread across threads (count from gemm_default_threads()). */
void gemm_threaded(int M, int N, int K, const float *A, const float *B, float *C);

/* Kernel 5 with an explicit thread count (nthreads <= 0 means default). */
void gemm_threaded_nt(int M, int N, int K, const float *A, const float *B,
                      float *C, int nthreads);

/* Thread count used by gemm_threaded: $NEON_GEMM_THREADS if set and valid,
 * otherwise the number of online CPUs. */
int gemm_default_threads(void);

#endif /* NEON_GEMM_H */
