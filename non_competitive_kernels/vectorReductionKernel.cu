#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void vectorReductionMaxKernel(int64_t *a, int64_t n,
                                         int64_t activeIndex, int64_t stride) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % activeIndex == 0) {
        int64_t childIndex = (tid + stride);
        if (childIndex < n) { a[tid] = max(a[tid], a[childIndex]); }
    }
}

__global__ void vectorReductionSumKernel(int64_t *a, int64_t n,
                                         int64_t activeIndex, int64_t stride) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid % activeIndex == 0) {
        int64_t childIndex = (tid + stride);
        if (childIndex < n) { a[tid] = a[tid] + a[childIndex]; }
    }
}

__global__ void bellochScanUpSweep(int64_t *a, int64_t n, int64_t stride) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    int64_t parent_id = (tid * stride * 2) + (stride * 2) - 1;
    int64_t child_id = parent_id - stride;


    if (parent_id < n) { a[parent_id] += a[child_id]; }
}
__global__ void bellochScanDownSweep(int64_t *a, int64_t n, int64_t stride) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    int64_t parent_id = (tid * stride * 2) + (stride * 2) - 1;
    int64_t child_id = parent_id - stride;

    if (parent_id < n) {
        int64_t temp_parent = a[parent_id];
        a[parent_id] += a[child_id];
        a[child_id] = temp_parent;
    }
}