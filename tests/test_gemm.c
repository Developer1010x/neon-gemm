/*
 * Correctness harness: every kernel vs. the naive reference.
 *
 * Error metric (rigorous, not a magic epsilon):
 * For a length-K dot product in float, the standard rounding-error bound is
 *     |computed - exact| <= gamma_K * sum_p |a_ip| * |b_pj|,  gamma_K ~ K * u
 * with u = FLT_EPSILON / 2. Both the kernel under test and the naive reference
 * satisfy this bound (just with different summation orders), so they can
 * differ by at most twice that. We compute the scale  S = |A| * |B|  with the
 * naive kernel and require, element-wise,
 *     |C_kernel - C_ref| <= 2 * K * FLT_EPSILON * S_ij.
 * A real indexing bug produces errors of order S itself, ~1e6x larger.
 */
#include "gemm.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    const char *name;
    gemm_fn fn;
} kernel;

/* Thread-count variants of kernel 5, so the threaded path is tested with
 * 1 thread, an odd count, and more threads than there are row strips. */
static void threaded_1(int M, int N, int K, const float *A, const float *B, float *C)
{ gemm_threaded_nt(M, N, K, A, B, C, 1); }
static void threaded_3(int M, int N, int K, const float *A, const float *B, float *C)
{ gemm_threaded_nt(M, N, K, A, B, C, 3); }
static void threaded_16(int M, int N, int K, const float *A, const float *B, float *C)
{ gemm_threaded_nt(M, N, K, A, B, C, 16); }

static const kernel kernels[] = {
    { "reorder",     gemm_reorder },
    { "tiled",       gemm_tiled },
    { "neon",        gemm_neon },
    { "threaded",    gemm_threaded },
    { "threaded/1",  threaded_1 },
    { "threaded/3",  threaded_3 },
    { "threaded/16", threaded_16 },
};
#define NKERNELS (int)(sizeof kernels / sizeof kernels[0])

/* Small deterministic PRNG (xorshift32) so failures are reproducible. */
static uint32_t rng_state = 0x12345678u;
static float rand_unit(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return (float)x / (float)UINT32_MAX * 2.0f - 1.0f; /* [-1, 1] */
}

static float *alloc_floats(long n)
{
    float *p = malloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

/* Returns the number of failing (kernel, shape) pairs. */
static int check_shape(int M, int N, int K)
{
    const long sa = (long)M * K, sb = (long)K * N, sc = (long)M * N;
    float *A = alloc_floats(sa), *B = alloc_floats(sb);
    float *absA = alloc_floats(sa), *absB = alloc_floats(sb);
    float *ref = alloc_floats(sc), *scale = alloc_floats(sc), *C = alloc_floats(sc);

    for (long i = 0; i < sa; i++) { A[i] = rand_unit(); absA[i] = fabsf(A[i]); }
    for (long i = 0; i < sb; i++) { B[i] = rand_unit(); absB[i] = fabsf(B[i]); }

    gemm_naive(M, N, K, A, B, ref);
    gemm_naive(M, N, K, absA, absB, scale);

    const float tol = 2.0f * (float)K * FLT_EPSILON;
    int failures = 0;

    for (int k = 0; k < NKERNELS; k++) {
        /* Poison C with NaN: kernels must overwrite, never read, old C. */
        for (long i = 0; i < sc; i++) C[i] = NAN;
        kernels[k].fn(M, N, K, A, B, C);

        double worst = 0.0;
        long bad = -1;
        for (long i = 0; i < sc; i++) {
            const double err = fabs((double)C[i] - (double)ref[i]);
            const double lim = (double)tol * scale[i] + 1e-30;
            const double ratio = err / lim;
            if (!(ratio <= 1.0)) { bad = i; worst = ratio; break; } /* NaN-safe */
            if (ratio > worst) worst = ratio;
        }
        if (bad >= 0) {
            printf("FAIL %-12s M=%4d N=%4d K=%4d  at (%ld,%ld): got %g want %g\n",
                   kernels[k].name, M, N, K, bad / (N ? N : 1), bad % (N ? N : 1),
                   (double)C[bad], (double)ref[bad]);
            failures++;
        } else {
            printf("ok   %-12s M=%4d N=%4d K=%4d  worst err/bound = %.3f\n",
                   kernels[k].name, M, N, K, worst);
        }
    }

    free(A); free(B); free(absA); free(absB);
    free(ref); free(scale); free(C);
    return failures;
}

int main(void)
{
    /* Odd sizes hit every edge case: smaller than one micro-tile (1, 7),
     * one past a tile boundary (33, 257, 513), and one short (127). 513 also
     * crosses the KC = 256 depth block twice. */
    static const int square[] = { 1, 7, 33, 127, 257, 513 };
    /* Non-square shapes catch M/N/K mix-ups and lda/ldb/ldc bugs. */
    static const int rect[][3] = {
        { 1, 513, 7 }, { 513, 1, 33 }, { 7, 33, 513 }, { 127, 257, 1 },
        { 100, 13, 300 }, { 9, 1537, 17 }, { 257, 12, 8 }, { 8, 12, 256 },
    };

    int failures = 0, cases = 0;
    for (size_t i = 0; i < sizeof square / sizeof square[0]; i++) {
        const int n = square[i];
        failures += check_shape(n, n, n);
        cases += NKERNELS;
    }
    for (size_t i = 0; i < sizeof rect / sizeof rect[0]; i++) {
        failures += check_shape(rect[i][0], rect[i][1], rect[i][2]);
        cases += NKERNELS;
    }

    printf("\n%d/%d kernel-shape checks passed\n", cases - failures, cases);
    if (failures) {
        printf("FAILED\n");
        return 1;
    }
    printf("ALL TESTS PASSED\n");
    return 0;
}
