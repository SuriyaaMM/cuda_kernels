#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void vectorAdditionKernel(int64_t *a, int64_t *b, int64_t *c,
                                     int64_t n) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // printf("tid = %lu", tid);
    if (tid < n) { c[tid] = a[tid] + b[tid]; }
}