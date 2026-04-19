#include <cuda.h>
#include <iostream>
#include <cuda_runtime.h>
#include <vector>

__global__ void vectorIncrementKernel(int64_t *a, int64_t n);

void vectorIncrement(std::vector<int64_t> &a) {

    uint64_t n = (uint64_t)a.size();

    int64_t *devA;

    cudaMalloc(&devA, sizeof(int64_t) * n);

    cudaMemcpy(devA, a.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);

    dim3 gridDim((n + 1023) / 1024);
    dim3 blockDim(1024);

    void *args[] = {&devA, &n};

    cudaLaunchKernel(vectorIncrementKernel, gridDim, blockDim, args, 0, 0);
    cudaDeviceSynchronize();

    cudaMemcpy(a.data(), devA, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
}


int main(int, char **) {

    int64_t n = 5000;

    std::vector<int64_t> a(n, 1), acopy(n, 1);

    vectorIncrement(a);

    for (int64_t i = 0; i < n; ++i) {
        if (a[i] != ++acopy[i]) {
            std::cout << "element not matching at index i = " << i << std::endl;
            return -1;
        }
    }

    std::cout << "everything matched" << std::endl;

    return 0;
}