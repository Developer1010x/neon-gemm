/*
 * Kernel 5: the packed NEON kernel, parallelised over rows of C with pthreads.
 *
 * Work split: C is cut into horizontal strips of `chunk` rows (a multiple of
 * MR). Threads pull strips from a shared atomic counter until none are left.
 * Each strip is an independent GEMM  C[strip] = A[strip] * B,  so threads
 * never write the same element of C and need no locks.
 *
 * Why a dynamic queue instead of a static M/T split: Apple silicon mixes fast
 * performance cores and slower efficiency cores. With a static split the
 * P-core threads finish early and sit idle waiting for the E-core threads;
 * with a queue, faster cores simply take more strips.
 *
 * False sharing: each thread has its own packing buffers (separately
 * allocated, cache-line aligned), and the only shared mutable word is the
 * strip counter, touched once per strip. Strip boundaries in C fall on row
 * boundaries; two threads can only share a cache line of C where one strip's
 * last row ends and the next strip's first row begins, which happens at most
 * once per strip and is negligible.
 *
 * Trade-off (deliberately simple): every strip re-packs the B blocks it
 * needs, so B is packed once per strip rather than once overall. A production
 * library would pack B once into a shared buffer and synchronise with a
 * barrier; for the sizes benchmarked here the redundant packing is a small
 * fraction of the run time.
 */
#include "gemm.h"
#include "gemm_internal.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define MAX_THREADS 64

typedef struct {
    int M, N, K;
    const float *A, *B;
    float *C;
    int chunk;              /* rows per work item, multiple of MR */
    atomic_int next_row;    /* first row of the next unclaimed strip */
} gemm_job;

static void run_strips(gemm_job *job)
{
    gemm_workspace ws;
    if (gemm_workspace_init(&ws) != 0) {
        fprintf(stderr, "gemm_threaded: out of memory for packing buffers\n");
        abort();
    }
    for (;;) {
        const int i0 = atomic_fetch_add(&job->next_row, job->chunk);
        if (i0 >= job->M)
            break;
        const int rows = job->M - i0 < job->chunk ? job->M - i0 : job->chunk;
        gemm_packed(rows, job->N, job->K,
                    job->A + (long)i0 * job->K, job->K,
                    job->B, job->N,
                    job->C + (long)i0 * job->N, job->N, &ws);
    }
    gemm_workspace_free(&ws);
}

static void *worker(void *arg)
{
    run_strips(arg);
    return NULL;
}

int gemm_default_threads(void)
{
    const char *env = getenv("NEON_GEMM_THREADS");
    if (env) {
        char *end;
        long n = strtol(env, &end, 10);
        if (*env != '\0' && *end == '\0' && n >= 1 && n <= MAX_THREADS)
            return (int)n;
    }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > MAX_THREADS) n = MAX_THREADS;
    return (int)n;
}

void gemm_threaded_nt(int M, int N, int K, const float *A, const float *B,
                      float *C, int nthreads)
{
    if (nthreads <= 0)
        nthreads = gemm_default_threads();
    if (nthreads > MAX_THREADS)
        nthreads = MAX_THREADS;

    /* Aim for ~4 strips per thread for load balancing, but never smaller than
     * one micro-tile row (MR) and never larger than one A block (MC). */
    int chunk = (M + 4 * nthreads - 1) / (4 * nthreads);
    chunk = (chunk + MR - 1) / MR * MR;
    if (chunk < MR) chunk = MR;
    if (chunk > MC) chunk = MC;

    /* No point starting more threads than there are strips. */
    const int strips = (M + chunk - 1) / chunk;
    if (nthreads > strips)
        nthreads = strips > 0 ? strips : 1;

    gemm_job job = { .M = M, .N = N, .K = K, .A = A, .B = B, .C = C,
                     .chunk = chunk };
    atomic_init(&job.next_row, 0);

    if (nthreads == 1) {
        run_strips(&job);
        return;
    }

    pthread_t tid[MAX_THREADS];
    int started = 0;
    for (int t = 0; t < nthreads - 1; t++) {
        if (pthread_create(&tid[t], NULL, worker, &job) != 0)
            break; /* fall back to fewer threads; the queue still drains */
        started++;
    }
    run_strips(&job); /* the calling thread works too */
    for (int t = 0; t < started; t++)
        pthread_join(tid[t], NULL);
}

void gemm_threaded(int M, int N, int K, const float *A, const float *B, float *C)
{
    gemm_threaded_nt(M, N, K, A, B, C, 0);
}
