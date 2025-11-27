#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <mkl_cblas.h>

float bdp(long N, float *pA, float *pB) {
    float R = cblas_sdot(N, pA, 1, pB, 1);
    return R;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        printf("Correct usage: %s <N> <reps>\n", argv[0]);
        return 1;
    }

    long N = atol(argv[1]);
    int repetitions = atoi(argv[2]);

    // Declare and initialize both the input vectors with 1.0s
    float *pA = (float *) malloc(N * sizeof(float));
    float *pB = (float *) malloc(N * sizeof(float));
    for (long i = 0; i < N; i++) { 
        pA[i] = 1.0f; 
        pB[i] = 1.0f; 
    }

    // Declare an array (times) to store the time taken for the function to implement at each repetition
    double *times = (double *) malloc(repetitions * sizeof(double));
    struct timespec t0, t1;
    float result = 0.0;
    for (int r = 0; r < repetitions; r++) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        result = bdp(N, pA, pB);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        times[r] = (t1.tv_sec - t0.tv_sec) + ((t1.tv_nsec - t0.tv_nsec) * 1e-9);
    }

    printf("Result: %f\n", result);

    // compute mean of second half
    double sum = 0.0;
    for (int r = repetitions / 2; r < repetitions; r++) {
        sum += times[r];
    }
    double meanExecutionTime = sum / (repetitions / 2);

    // bandwidth: read two arrays of float (4 bytes each) per element
    double gb = (double) N  * 2.0 * sizeof(float) / 1e9;
    double bandwidth = gb / meanExecutionTime; // GB/s

    // flops: 4 multiplications and 4 additions per element = 8 FLOP
    double throughput = (double) N * 2.0 / meanExecutionTime; // FLOP/s
    throughput /= 1e9; // GFLOP/s

    printf("N: %ld <T>: %.12f sec B: %.6f GB/sec F: %.6f GFLOP/sec\n", N, meanExecutionTime, bandwidth, throughput);

    free(pA);
    free(pB);
    free(times);

    return 0;
}
