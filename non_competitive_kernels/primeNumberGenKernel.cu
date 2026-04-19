#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void primeNumberGenKernel(int64_t range, int64_t *a) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool isPrime = true;
    for (int64_t k = 2; k < (int64_t)sqrtf(tid); ++k) {
        if (tid % k == 0) {
            isPrime = false;
            break;
        }
    }
    if (isPrime) { a[tid] = tid; }
}
