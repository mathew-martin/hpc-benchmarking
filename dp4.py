import sys
import time
import numpy as np

def dp(N, A, B):
    R = 0.0
    for j in range(0, N):
        R += (A[j] * B[j])
    return R

def main():
    if len(sys.argv) != 3:
        print(f"Correct usage: {sys.argv[0]} <N> <reps>")
        return 1

    N = int(sys.argv[1])
    repetitions = int(sys.argv[2])

    A = np.ones(N, dtype=np.float32)
    B = np.ones(N, dtype=np.float32)

    times = []
    for _ in range(repetitions):
        t0 = time.monotonic_ns()
        result = dp(N, A, B)
        t1 = time.monotonic_ns()
        times.append(((t1 - t0) * 1e-9))
    times = np.array(times)

    print(f"Result: {result}")

    meanExecutionTime = times[repetitions // 2: ].mean()

    # bandwidth: N * 2 * 4 bytes
    gb = (N * 2.0 * np.dtype(np.float32).itemsize) / 1e9
    bw = gb / meanExecutionTime  # GB/s

    # flops: 2 * N / time -> FLOP/s
    gFlops = float(N) * 2.0 / (meanExecutionTime * 1e9)

    print(f"N: {N}, <T>: {meanExecutionTime:.12f} sec, B: {bw:.6f} GB/sec, F: {gFlops:.6f} GFLOP/sec")
    return 0

if __name__ == '__main__':
    main()
