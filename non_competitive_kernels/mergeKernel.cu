#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void mergeKernelA(const int *A, const int *B, int *C, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < M) {
        int target = A[i];
        int low = 0;
        int high = N - 1;

        while (low <= high) {
            int mid = low + (high - low) / 2;
            if (B[mid] < target) {
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
        C[i + low] = target;
    }
}

__global__ void mergeKernelB(const int *A, const int *B, int *C, int M, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (j < N) {
        int target = B[j];

        int low = 0;
        int high = M - 1;

        while (low <= high) {
            int mid = low + (high - low) / 2;
            if (A[mid] < target) {
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }

        C[j + low] = target;
    }
}