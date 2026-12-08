/*
 * Shared between the single-threaded packed kernel and the threaded driver.
 * Not part of the public API.
 */
#ifndef NEON_GEMM_INTERNAL_H
#define NEON_GEMM_INTERNAL_H

/*
 * Register block (micro-tile) size: the micro-kernel keeps an MR x NR block of
 * C in registers. 8 x 12 floats = 24 NEON registers of accumulators, plus 2
 * for A and 3 for B = 29 of the 32 available 128-bit registers.
 */
#define MR 8
#define NR 12

/*
 * Cache block sizes (Goto/BLIS naming):
 *   KC: depth of one rank-KC update. One packed B micro-panel is KC*NR*4 bytes
 *       (12 KiB) and should sit in L1 while the kernel sweeps down A.
 *   MC: rows of A packed at once. The packed A block is MC*KC*4 bytes
 *       (128 KiB) and should sit in L2.
 *   NC: columns of B packed at once. The packed B block is KC*NC*4 bytes
 *       (1.5 MiB), sized for the shared L2 of an Apple P-core cluster.
 * MC must be a multiple of MR and NC a multiple of NR.
 */
#define KC 256
#define MC 128
#define NC 1536

/* Packing buffers for one thread. Allocate once, reuse across calls. */
typedef struct {
    float *Ap; /* MC * KC floats */
    float *Bp; /* KC * NC floats */
} gemm_workspace;

int  gemm_workspace_init(gemm_workspace *ws);
void gemm_workspace_free(gemm_workspace *ws);

/*
 * General-stride packed GEMM: C = A * B where A, B, C may be sub-blocks of
 * larger row-major matrices (leading dimensions lda, ldb, ldc).
 */
void gemm_packed(int M, int N, int K,
                 const float *A, int lda,
                 const float *B, int ldb,
                 float *C, int ldc,
                 gemm_workspace *ws);

#endif /* NEON_GEMM_INTERNAL_H */
