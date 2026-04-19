#include <cstdint>
#include <cuda.h>
#include <iostream>
#include <cuda_runtime.h>
#include <vector>
#include <cmath>

__global__ void primeNumberGenKernel(int64_t range, int64_t *a);

void primeNumberGen(int64_t range, std::vector<int64_t> *a) {
    int64_t *devA;
    cudaMalloc(&devA, sizeof(int64_t) * range);
    cudaMemset(devA, 0, sizeof(int64_t) * range);

    dim3 gridDim((range + 1023) / 1024);
    dim3 blockDim(1024);

    void *args[] = {&range, &devA};

    cudaLaunchKernel(primeNumberGenKernel, gridDim, blockDim, args, 0, 0);
    cudaMemcpy(a->data(), devA, sizeof(int64_t) * range,
               cudaMemcpyDeviceToHost);
}


int main(int, char **) {

    int64_t n = 256;

    std::vector<int64_t> a(n, 0);

    primeNumberGen(n, &a);

    for (int64_t i = 0; i < n; ++i) { std::cout << a[i] << " "; }
    std::cout << std::endl;

    return 0;
}