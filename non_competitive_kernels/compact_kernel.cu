#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void _flag(int32_t *a, int32_t *flag, int32_t n) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        if (a[tid] == 0) {
            flag[tid] = 0;
        } else {
            flag[tid] = 1;
        }
    }
}

__global__ void _write(int32_t *prefix_summed_flag, int32_t *a, int32_t *out,
                       int32_t n) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n && a[tid] != 0) { out[prefix_summed_flag[tid]] = a[tid]; }
}

__global__ void belloch_scan_up_sweep(int32_t *a, int32_t n, int32_t stride) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    int32_t parent_id = (tid * stride * 2) + (stride * 2) - 1;
    int32_t child_id = parent_id - stride;


    if (parent_id < n) { a[parent_id] += a[child_id]; }
}
__global__ void belloch_scan_down_sweep(int32_t *a, int32_t n, int32_t stride) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    int32_t parent_id = (tid * stride * 2) + (stride * 2) - 1;
    int32_t child_id = parent_id - stride;

    if (parent_id < n) {
        int32_t temp_parent = a[parent_id];
        a[parent_id] += a[child_id];
        a[child_id] = temp_parent;
    }
}