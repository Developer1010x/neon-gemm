/*
 * Benchmark harness: GFLOP/s of every kernel vs. Apple Accelerate.
 *
 * Method, per (kernel, size):
 *   - one untimed warm-up call (faults in pages, warms caches and branch
 *     predictors, lets the CPU clock ramp up),
 *   - REPS timed calls, report the MEDIAN (robust to one-off OS noise, unlike
 *     the mean; less optimistic than the minimum),
 *   - GFLOP/s = 2*M*N*K / seconds  (one multiply + one add per term).
 * Each kernel's output is also checked against Accelerate, so a fast-but-wrong
 * kernel cannot slip into the table.
 *
 * Output: a human-readable table on stdout, plus CSV and Markdown files.
 * Usage: bench_gemm [out.csv] [out.md]
 */
#include "gemm.h"

#define ACCELERATE_NEW_LAPACK /* modern CBLAS header (macOS 13.3+) */
#include <Accelerate/Accelerate.h>

#include <math.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <time.h>

#define REPS 7
/* The naive kernel needs tens of seconds per call at 2048; cap it. */
#define NAIVE_MAX 1024

static void gemm_accelerate(int M, int N, int K, const float *A, const float *B, float *C)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                1.0f, A, K, B, N, 0.0f, C, N);
}

typedef struct {
    const char *name;
    gemm_fn fn;
    int max_n;    /* skip sizes above this (0 = no limit) */
    int threaded; /* 1 if the kernel uses multiple threads */
} kernel;

static const kernel kernels[] = {
    { "naive",      gemm_naive,      NAIVE_MAX, 0 },
    { "reorder",    gemm_reorder,    0, 0 },
    { "tiled",      gemm_tiled,      0, 0 },
    { "neon",       gemm_neon,       0, 0 },
    { "threaded",   gemm_threaded,   0, 1 },
    { "accelerate", gemm_accelerate, 0, 1 },
};
#define NKERNELS (int)(sizeof kernels / sizeof kernels[0])

static const int sizes[] = { 128, 256, 512, 768, 1024, 1536, 2048 };
#define NSIZES (int)(sizeof sizes / sizeof sizes[0])

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static float *alloc_floats(long n)
{
    float *p = aligned_alloc(128, ((size_t)n * sizeof(float) + 127) / 128 * 128);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

/* Max |x - y| / max |y|: a normwise relative error, fine for a sanity gate. */
static double rel_err(const float *x, const float *y, long n)
{
    double num = 0.0, den = 0.0;
    for (long i = 0; i < n; i++) {
        const double d = fabs((double)x[i] - (double)y[i]);
        if (!(d <= num)) num = d; /* also propagates NaN */
        if (fabs((double)y[i]) > den) den = fabs((double)y[i]);
    }
    return den > 0 ? num / den : num;
}

static void cpu_name(char *buf, size_t len)
{
    if (sysctlbyname("machdep.cpu.brand_string", buf, &len, NULL, 0) != 0)
        snprintf(buf, len, "unknown");
}

int main(int argc, char **argv)
{
    const char *csv_path = argc > 1 ? argv[1] : "results/bench.csv";
    const char *md_path  = argc > 2 ? argv[2] : "results/bench.md";

    /* Ask macOS to schedule us as foreground, latency-sensitive work. Without
     * this a process launched from a background context can be steered onto
     * the efficiency cores. Threads created later inherit this QoS class. */
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) != 0)
        fprintf(stderr, "warning: could not raise QoS class\n");

    char cpu[128];
    cpu_name(cpu, sizeof cpu);
    const int threads = gemm_default_threads();

    FILE *csv = fopen(csv_path, "w");
    FILE *md = fopen(md_path, "w");
    if (!csv || !md) {
        fprintf(stderr, "cannot open %s / %s for writing\n", csv_path, md_path);
        return 1;
    }

    printf("CPU: %s, gemm_threaded threads: %d, median of %d runs after 1 warm-up\n\n",
           cpu, threads, REPS);
    fprintf(csv, "kernel,M,N,K,threads,median_ms,gflops,rel_err_vs_accelerate\n");

    fprintf(md, "GFLOP/s, single precision, square M=N=K. CPU: %s. "
                "`threaded` uses %d threads. Median of %d runs.\n\n",
            cpu, threads, REPS);
    fprintf(md, "| size |");
    for (int k = 0; k < NKERNELS; k++) fprintf(md, " %s |", kernels[k].name);
    fprintf(md, "\n|---:|");
    for (int k = 0; k < NKERNELS; k++) fprintf(md, "---:|");
    fprintf(md, "\n");

    printf("%6s", "size");
    for (int k = 0; k < NKERNELS; k++) printf(" %11s", kernels[k].name);
    printf("   (GFLOP/s)\n");

    int bad = 0;
    uint32_t seed = 1;
    for (int s = 0; s < NSIZES; s++) {
        const int n = sizes[s];
        const long elems = (long)n * n;
        float *A = alloc_floats(elems), *B = alloc_floats(elems);
        float *C = alloc_floats(elems), *ref = alloc_floats(elems);
        for (long i = 0; i < elems; i++) {
            seed = seed * 1664525u + 1013904223u; /* LCG, deterministic */
            A[i] = (float)(seed >> 8) / (float)(1u << 24) - 0.5f;
            seed = seed * 1664525u + 1013904223u;
            B[i] = (float)(seed >> 8) / (float)(1u << 24) - 0.5f;
        }
        gemm_accelerate(n, n, n, A, B, ref);

        printf("%6d", n);
        fflush(stdout);
        fprintf(md, "| %d |", n);

        for (int k = 0; k < NKERNELS; k++) {
            const kernel *kr = &kernels[k];
            if (kr->max_n && n > kr->max_n) {
                printf(" %11s", "skip");
                fprintf(md, " – |");
                continue;
            }
            double t[REPS];
            kr->fn(n, n, n, A, B, C); /* warm-up */
            for (int r = 0; r < REPS; r++) {
                const double t0 = now_sec();
                kr->fn(n, n, n, A, B, C);
                t[r] = now_sec() - t0;
            }
            qsort(t, REPS, sizeof t[0], cmp_double);
            const double med = t[REPS / 2];
            const double gflops = 2.0 * n * (double)n * n / med * 1e-9;
            const double err = rel_err(C, ref, elems);
            if (!(err < 1e-4)) {
                fprintf(stderr, "\nWRONG RESULT: %s n=%d rel err %g\n", kr->name, n, err);
                bad = 1;
            }
            printf(" %11.1f", gflops);
            fflush(stdout);
            fprintf(csv, "%s,%d,%d,%d,%d,%.4f,%.2f,%.2e\n", kr->name, n, n, n,
                    kr->threaded ? (kr->fn == gemm_threaded ? threads : 0) : 1,
                    med * 1e3, gflops, err);
            fprintf(md, " %.1f |", gflops);
        }
        printf("\n");
        fprintf(md, "\n");
        free(A); free(B); free(C); free(ref);
    }

    fclose(csv);
    fclose(md);
    printf("\nwrote %s and %s\n", csv_path, md_path);
    return bad;
}
