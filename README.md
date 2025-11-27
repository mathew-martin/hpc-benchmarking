# HPC-Benchmarking
This repository contains benchmarking scripts for evaluating a kernel's performance on the NYU HPC cluster. It measures execution time, memory bandwidth, and compute FLOPS for dot-product kernels across C (scalar, unrolled, MKL) and Python (loop, NumPy BLAS).

## C Baseline (Scalar Loop)
A micro-benchmark that investigates the performance of computing the dot-product in C that takes two arrays of `float` (32 bit) as input. The dimension of the vector space and the number of repetitions for the measurement are command line arguments, i.e. a call `dp1 1000 10` performs 10 measurements on a dot product with vectors of size 1000. (Initialized all fields in the input vectors to 1.0.)

```C
float dp(long N, float *pA, float *pB) {
    float R = 0.0;
    int j;
    for (j=0; j<N; j++)
        R += pA[j]*pB[j];
    return R;
}
```

Compiled with `gcc -O3 -Wall -o dp1 dp1.c`.

The code is executed on a node with Intel(R) Xeon(R) CPU E5-2690 v2 @ 3.00GHz or similar and enough RAM, to prevent the 300000000 size runs from being killed by the system!

The execution time of the function is measured with `clock_gettime(CLOCK_MONOTONIC)`.

We measured N = 1,000,000 (1000 repetitions) and N = 300,000,000 (20 repetitions). Computed the appropriate mean for the execution time for the second half of the repetitions. For the average times, the bandwidth was computed in GB/sec and throughput in FLOP/sec

### Timings & Metrics
| N | Avg. Time (s) | Bandwidth (GB/s) | Throughput (GFLOP/s) | Result |
| --- | --- | --- | --- | --- |
| 1,000,000 | 0.011923 | 6.710 | 1.677 | 1,000,000.0 |
| 300,000,000 | 0.376977 | 6.366 | 1.592 | 16,777,216.0 |

![dp1 result](images/dp1.png)


## C (Loop Unrolling)
The same microbenchmark is performed with

```C
float dpunroll(long N, float *pA, float *pB) {
    float R = 0.0;
    int j;
    for (j=0;j<N;j+=4)
        R += pA[j]*pB[j] + pA[j+1]*pB[j+1]
              + pA[j+2]*pB[j+2] + pA[j+3]*pB[j+3];
    return R;
}
```

### Timings & Metrics
| N | Avg Time (s) | Bandwidth (GB/s) | Throughput (GFLOP/s) | Result |
| --- | --- | --- | --- | --- |
| 1,000,000 | 0.0003118 | 25.660 | 6.415 | 1,000,000.0 |
| 300,000,000 | 0.188006 | 12.766 | 3.191 | 67,108,864.0 |

![dp2 result](images/dp2.png)


## C (MKL CBLAS)
The same microbenchmark is performed with MKL (intel library)

```C
#include <mkl_cblas.h>
float bdp(long N, float *pA, float *pB) {
    float R = cblas_sdot(N, pA, 1, pB, 1);
    return R;
}
```

### Timings & Metrics
| N | Avg Time (s) | Bandwidth (GB/s) | Throughput (GFLOP/s) | Result |
| --- | --- | --- | --- | --- |
| 1,000,000 | 0.0000300 | 267.009 | 66.752 | 1,000,000.0 |
| 300,000,000 | 0.0267652 | 89.669 | 22.417 | 300,000,000.0 |

![dp3 result](images/dp3.png)


## Python (NumPy Arrays)
The same microbenchmark is performed in Python using NumPy arrays as input.

```Python
A = np.ones(N, dtype=np.float32)
B = np.ones(N, dtype=np.float32)

# for a simple loop
def dp(N, A, B):
    R = 0.0
    for j in range(0, N):
        R += A[j]*B[j]
    return R
```

### Timings & Metrics
| N | Avg Time (s) | Bandwidth (GB/s) | Throughput (GFLOP/s) | Result |
| --- | --- | --- | --- | --- |
| 1,000,000 | 0.195102 | 0.041004 | 0.010251 | 1,000,000.0 |
| 300,000,000 | 55.6688 | 0.043112 | 0.010778 | 16,777,216.0 |

![dp4 result](images/dp4.png)


## Python (NumPy dot)
The same measurements are performed using `numpy.dot()`.

```Python
A = np.ones(N, dtype=np.float32)
B = np.ones(N, dtype=np.float32)

result = np.dot(A, B)
```

### Timings & Metrics
| N | Avg Time (s) | Bandwidth (GB/s) | Throughput (GFLOP/s) | Result |
| --- | --- | --- | --- | --- |
| 1,000,000 | 0.000247 | 32.388 | 8.097 | 1,000,000.0 |
| 300,000,000 | 0.173406 | 13.840 | 3.460 | 300,000,000.0 |

![dp5 result](images/dp5.png)


## Consequence of only using the second half of the measurements for computation of the mean:
We need to consider the impact of different types of starts on the performance measurements. A start is the initial phase of the program execution, where the HPC allocates memory for the program variables and configures the system. These steps introduce extra overhead that affects the processing time and speed of mean value because of this overhead. This is called a cold start because the system is not yet optimized for the program. However, if we measure the performance after running the program for some time, we are likely to get a lower mean value because of less overhead. This is called a warm start, because the system has already adjusted to the program and does not need to repeat the setup steps. Therefore, depending on whether we use a cold or warm start, we may get different results for our performance measurements.

Using only the second half removes these cold-start effects, providing steadier steady-state timing. The tradeoff is fewer samples (especially for the 20-rep large case), so results can have more variability.

## Roofline Model:
![roofline model](images/roofline_model.png)
The roofline model above uses a 200 GFLOP/s peak and 30 GB/s bandwidth. The arithmetic intensity for dot product is ~0.82 FLOP/byte (vertical dashed line). All runs are bandwidth-bound; MKL approaches the bandwidth roof, NumPy and unrolled C sit in the middle, and the Python loop is far below due to interpreter overhead.

## Difference in performance:
- **C1**: Simple algorithm with a for loop multiplying each element and adding to the result. This algorithm has minimal compiler optimization, so memory accesses and additions are not fully pipelined. Dot product has very low arithmetic intensity (2 FLOPs per 8 bytes → 0.25 FLOP/byte), so it’s memory-bound. With steady-state timing (second half of reps), this reflects sustained bandwidth of the node. One scalar/SIMD stream on one core can’t fully saturate the socket’s memory bandwidth.
- **C2**: This is an unrolled loop that improves upon the C1 algorithm. Unrolling mainly reduces loop overhead and may help the compiler vectorize. We parallelly multiply 4 vector values and then add them to the result. In this case this resulted in 4x less number of iterations. Unrolling also helps in improving ILP (instruction-level parallelism) and SIMD utilization. This code has a higher throughput than C1 and C4, but it is still lower than C3 and C5.
- **C3**: This used the `cblas_sdot` function from the MKL library. Typically outperforms C1/C2 by leveraging highly tuned vectorization, prefetching, and often multithreading.
- **C4**: This is a pure Python loop and is much slower than the C programs. Each iteration executes in the interpreter, incurring heavy per-element overhead and preventing effective SIMD and cache-friendly streaming. The result is very low effective bandwidth and throughput despite identical arithmetic operations.
- **C5**: This uses the NumPy library to calculate the dot product. Much faster than C4 (regular python) because it dispatches to optimized C/Fortran BLAS (often MKL or OpenBLAS). It also benefits from vectorization and possible multithreading. This code is compiler-optimized as it allows for compiler optimizations like loop unrolling and vectorization. 

For a low-intensity kernel like dot product, optimizations that reduce arithmetic cost (unrolling) have limited impact; implementations that improve memory throughput and use tuned libraries (C3/C5) provide the main gains. Interpreter-level loops (C4) underutilize hardware and trail far behind.

## Difference in dot product results explained:
Since both the vectors are initialized with ones we expect to get their respective N value as the result after the dot prodcut. For N = 1,000,000 this was the case in all the tests. For N = 300,000,000 this was not the case for all the tests.

A 32-bit IEEE-754 float (`float32`) has 24 bits of precision. It can represent all integers exactly only up to $2^{24} = 16,777,216$. Beyond that, the spacing between representable numbers is greater than 1, so doing `R+= 1.0f` no longer changes the running total.

- C1 uses a single float accumulator. The sum climbs until $2^{24}$ and then stops changing.
- C2 keeps four float partial sums because of loop unrolling. Each partial saturates near $2^{24}$. Hence we get get roughly $4 × 2^{24} = 67,108,864$.
- C4 returned $16,777,216.0$ because the accumulator is effectively `float32` in the script. If the accumulator were a `float64` we would get a better value.
- C3 (MKL) and C5 (NumPy) implement using a higher precision. This avoids the `float32` saturation and returns the exact analytic value.
