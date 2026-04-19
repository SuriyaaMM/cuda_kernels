#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void vectorIncrementKernel(int64_t *a, int64_t n) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // printf("tid = %lu", tid);
    if (tid < n) { a[tid]++; }
}