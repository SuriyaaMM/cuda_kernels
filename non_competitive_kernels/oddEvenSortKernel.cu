#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

template <typename T> __device__ void swapValues(T &a, T &b) {
    T temp = a;
    a = b;
    b = temp;
}

__global__ void oddEvenSortKernelEvenPhase(int64_t *a, int64_t n,
                                           bool *sorted) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n - 1 && tid % 2 == 0) {
        if (a[tid] < a[tid + 1]) {
            swapValues(a[tid], a[tid + 1]);
            *sorted = false;
        }
    }
}

__global__ void oddEvenSortKernelOddPhase(int64_t *a, int64_t n, bool *sorted) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n - 1 && tid % 2 == 1) {
        if (a[tid] < a[tid + 1]) {
            swapValues(a[tid], a[tid + 1]);
            *sorted = false;
        }
    }
}