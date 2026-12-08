/*
 * Kernel 4: packed panels + register-blocked NEON micro-kernel.
 *
 * This is the Goto / BLIS algorithm. Five loops around a tiny kernel:
 *
 *   for jc in N step NC           (5th loop)  B block -> L2/L3
 *     for pc in K step KC         (4th loop)  pack B[pc:+KC, jc:+NC] -> Bp
 *       for ic in M step MC       (3rd loop)  pack A[ic:+MC, pc:+KC] -> Ap (L2)
 *         for jr in NC step NR    (2nd loop)  one Bp micro-panel     -> L1
 *           for ir in MC step MR  (1st loop)  one Ap micro-panel
 *             micro-kernel: C[MR x NR] += Ap_panel(MR x KC) * Bp_panel(KC x NR)
 *
 * Packing copies each block into the exact order the micro-kernel reads it,
 * so the kernel's loads are perfectly sequential (prefetcher-friendly, no TLB
 * misses, no cache-set conflicts from power-of-two leading dimensions), and
 * edge blocks are zero-padded so the kernel itself never needs bounds checks.
 */
#include "gemm.h"
#include "gemm_internal.h"

#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline int imin(int a, int b) { return a < b ? a : b; }

int gemm_workspace_init(gemm_workspace *ws)
{
    /* 128-byte alignment = one Apple-silicon cache line. Both sizes are
     * multiples of 128, as aligned_alloc requires. */
    ws->Ap = aligned_alloc(128, sizeof(float) * MC * KC);
    ws->Bp = aligned_alloc(128, sizeof(float) * KC * NC);
    if (!ws->Ap || !ws->Bp) {
        gemm_workspace_free(ws);
        return -1;
    }
    return 0;
}

void gemm_workspace_free(gemm_workspace *ws)
{
    free(ws->Ap);
    free(ws->Bp);
    ws->Ap = ws->Bp = NULL;
}

/*
 * Pack an mc x kc block of A into MR-row micro-panels.
 * Within a panel the layout is column-major: for each p, the MR values
 * A[ir+0..ir+MR-1][p] are contiguous -- exactly the 8 floats (two NEON
 * registers) the micro-kernel loads per step. Rows past mc are zero.
 */
static void pack_A(int mc, int kc, const float *A, int lda, float *restrict Ap)
{
    for (int ir = 0; ir < mc; ir += MR) {
        const int mr = imin(MR, mc - ir);
        float *restrict dst = Ap + (long)ir * kc;
        for (int i = 0; i < mr; i++) {
            const float *restrict src = A + (long)(ir + i) * lda;
            for (int p = 0; p < kc; p++)
                dst[(long)p * MR + i] = src[p];
        }
        for (int i = mr; i < MR; i++)
            for (int p = 0; p < kc; p++)
                dst[(long)p * MR + i] = 0.0f;
    }
}

/*
 * Pack a kc x nc block of B into NR-column micro-panels.
 * Within a panel the layout is row-major: for each p, the NR values
 * B[p][jr+0..jr+NR-1] are contiguous (three NEON registers). Columns past
 * nc are zero.
 */
static void pack_B(int kc, int nc, const float *B, int ldb, float *restrict Bp)
{
    for (int jr = 0; jr < nc; jr += NR) {
        const int nr = imin(NR, nc - jr);
        float *restrict dst = Bp + (long)jr * kc;
        for (int p = 0; p < kc; p++) {
            const float *restrict src = B + (long)p * ldb + jr;
            if (nr == NR) {
                vst1q_f32(dst + 0, vld1q_f32(src + 0));
                vst1q_f32(dst + 4, vld1q_f32(src + 4));
                vst1q_f32(dst + 8, vld1q_f32(src + 8));
            } else {
                int j = 0;
                for (; j < nr; j++) dst[j] = src[j];
                for (; j < NR; j++) dst[j] = 0.0f;
            }
            dst += NR;
        }
    }
}

/*
 * The micro-kernel: C[0:8, 0:12] (+)= Ap(8 x kc) * Bp(kc x 12).
 *
 * Each step p is an outer product of an 8-vector of A and a 12-vector of B:
 * 24 FMA instructions x 4 lanes = 96 multiply-adds from just 5 vector loads.
 * vfmaq_laneq_f32(acc, b, a, L) computes acc + b * a[L] -- it broadcasts lane
 * L of the A register for free inside the FMA, so no separate dup is needed.
 *
 * The 24 accumulators never leave registers during the kc loop; C is read
 * at most once and written once per micro-tile.
 */
static inline void micro_kernel_8x12(int kc, const float *restrict a,
                                     const float *restrict b,
                                     float *restrict c, long ldc, int accumulate)
{
    float32x4_t acc[MR][3];

    if (accumulate) {
        for (int i = 0; i < MR; i++)
            for (int v = 0; v < 3; v++)
                acc[i][v] = vld1q_f32(c + i * ldc + 4 * v);
    } else {
        for (int i = 0; i < MR; i++)
            for (int v = 0; v < 3; v++)
                acc[i][v] = vdupq_n_f32(0.0f);
    }

    for (int p = 0; p < kc; p++) {
        const float32x4_t a_lo = vld1q_f32(a);     /* A rows 0..3 */
        const float32x4_t a_hi = vld1q_f32(a + 4); /* A rows 4..7 */
        const float32x4_t b0 = vld1q_f32(b);
        const float32x4_t b1 = vld1q_f32(b + 4);
        const float32x4_t b2 = vld1q_f32(b + 8);

        /* The lane index must be a compile-time constant, hence a macro
         * rather than a loop over i. */
#define FMA_ROW(i, areg, lane)                                     \
        acc[i][0] = vfmaq_laneq_f32(acc[i][0], b0, areg, lane);    \
        acc[i][1] = vfmaq_laneq_f32(acc[i][1], b1, areg, lane);    \
        acc[i][2] = vfmaq_laneq_f32(acc[i][2], b2, areg, lane);

        FMA_ROW(0, a_lo, 0)
        FMA_ROW(1, a_lo, 1)
        FMA_ROW(2, a_lo, 2)
        FMA_ROW(3, a_lo, 3)
        FMA_ROW(4, a_hi, 0)
        FMA_ROW(5, a_hi, 1)
        FMA_ROW(6, a_hi, 2)
        FMA_ROW(7, a_hi, 3)
#undef FMA_ROW

        a += MR;
        b += NR;
    }

    for (int i = 0; i < MR; i++)
        for (int v = 0; v < 3; v++)
            vst1q_f32(c + i * ldc + 4 * v, acc[i][v]);
}

/*
 * Run the micro-kernel on a possibly partial (mr x nr) tile at the matrix
 * edge. Full tiles go straight to C; partial tiles go through a small
 * scratch tile so the kernel never reads or writes outside C.
 */
static void micro_tile(int kc, const float *a, const float *b,
                       float *c, long ldc, int mr, int nr, int accumulate)
{
    if (mr == MR && nr == NR) {
        micro_kernel_8x12(kc, a, b, c, ldc, accumulate);
        return;
    }
    float tmp[MR * NR];
    memset(tmp, 0, sizeof tmp);
    if (accumulate)
        for (int i = 0; i < mr; i++)
            memcpy(tmp + i * NR, c + i * ldc, sizeof(float) * nr);
    micro_kernel_8x12(kc, a, b, tmp, NR, accumulate);
    for (int i = 0; i < mr; i++)
        memcpy(c + i * ldc, tmp + i * NR, sizeof(float) * nr);
}

void gemm_packed(int M, int N, int K,
                 const float *A, int lda,
                 const float *B, int ldb,
                 float *C, int ldc,
                 gemm_workspace *ws)
{
    if (M <= 0 || N <= 0)
        return;
    if (K <= 0) { /* empty sum: C = 0 */
        for (int i = 0; i < M; i++)
            memset(C + (long)i * ldc, 0, sizeof(float) * N);
        return;
    }

    for (int jc = 0; jc < N; jc += NC) {
        const int nc = imin(NC, N - jc);
        for (int pc = 0; pc < K; pc += KC) {
            const int kc = imin(KC, K - pc);
            /* First K-block overwrites C, later ones accumulate into it. */
            const int accumulate = pc > 0;
            pack_B(kc, nc, B + (long)pc * ldb + jc, ldb, ws->Bp);

            for (int ic = 0; ic < M; ic += MC) {
                const int mc = imin(MC, M - ic);
                pack_A(mc, kc, A + (long)ic * lda + pc, lda, ws->Ap);

                for (int jr = 0; jr < nc; jr += NR) {
                    const int nr = imin(NR, nc - jr);
                    for (int ir = 0; ir < mc; ir += MR) {
                        const int mr = imin(MR, mc - ir);
                        micro_tile(kc,
                                   ws->Ap + (long)ir * kc,
                                   ws->Bp + (long)jr * kc,
                                   C + (long)(ic + ir) * ldc + jc + jr, ldc,
                                   mr, nr, accumulate);
                    }
                }
            }
        }
    }
}

void gemm_neon(int M, int N, int K, const float *A, const float *B, float *C)
{
    gemm_workspace ws;
    if (gemm_workspace_init(&ws) != 0) {
        fprintf(stderr, "gemm_neon: out of memory for packing buffers\n");
        abort();
    }
    gemm_packed(M, N, K, A, K, B, N, C, N, &ws);
    gemm_workspace_free(&ws);
}
