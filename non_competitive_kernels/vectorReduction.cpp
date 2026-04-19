#include <cuda.h>
#include <iostream>
#include <numeric>
#include <cmath>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <numeric>


__global__ void vectorReductionMaxKernel(int64_t *a, int64_t n,
                                         int64_t activeIndex, int64_t stride);
__global__ void vectorReductionSumKernel(int64_t *a, int64_t n,
                                         int64_t activeIndex, int64_t stride);
__global__ void bellochScanUpSweep(int64_t *a, int64_t n, int64_t stride);
__global__ void bellochScanDownSweep(int64_t *a, int64_t n, int64_t stride);

void vectorReductionMax(std::vector<int64_t> &a) {

    int64_t n = (int64_t)a.size();

    int64_t *devA;

    cudaMalloc(&devA, sizeof(int64_t) * n);
    cudaMemcpy(devA, a.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);

    int64_t nIterations = (int64_t)std::ceil(std::log2(n));
    std::cout << "niterations = " << nIterations << std::endl;

    int64_t activeIndex = 2, stride = 1;
    for (int64_t i = 0; i < nIterations; ++i) {

        dim3 gridDim((n + 1023) / 1024);
        dim3 blockDim(1024);

        void *args[] = {&devA, &n, &activeIndex, &stride};

        cudaLaunchKernel(vectorReductionMaxKernel, gridDim, blockDim, args, 0,
                         0);
        cudaDeviceSynchronize();

        activeIndex *= 2;
        stride *= 2;
    }
    cudaMemcpy(a.data(), devA, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
}

void vectorReductionSum(std::vector<int64_t> &a) {

    int64_t n = (int64_t)a.size();

    int64_t *devA;

    cudaMalloc(&devA, sizeof(int64_t) * n);
    cudaMemcpy(devA, a.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);

    int64_t nIterations = (int64_t)std::ceil(std::log2(n));
    std::cout << "niterations = " << nIterations << std::endl;

    int64_t activeIndex = 2, stride = 1;
    for (int64_t i = 0; i < nIterations; ++i) {

        dim3 gridDim((n + 1023) / 1024);
        dim3 blockDim(1024);

        void *args[] = {&devA, &n, &activeIndex, &stride};

        cudaLaunchKernel(vectorReductionSumKernel, gridDim, blockDim, args, 0,
                         0);
        cudaDeviceSynchronize();

        activeIndex *= 2;
        stride *= 2;
    }
    cudaMemcpy(a.data(), devA, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
}

void prefixSum(std::vector<int64_t> &a) {

    int64_t n = (int64_t)a.size();

    int64_t *devA;

    cudaMalloc(&devA, sizeof(int64_t) * n);
    cudaMemcpy(devA, a.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);

    int64_t nIterations = (int64_t)std::ceil(std::log2(n));
    std::cout << "niterations = " << nIterations << std::endl;

    int64_t stride = 1;
    for (int64_t i = 0; i < nIterations; ++i) {

        dim3 gridDim((n / (stride * 2) + 1023) / 1024);
        dim3 blockDim(1024);

        void *args[] = {&devA, &n, &stride};

        cudaLaunchKernel(bellochScanUpSweep, gridDim, blockDim, args, 0, 0);
        cudaDeviceSynchronize();
        stride *= 2;
    }
    int64_t zero = 0;
    cudaMemcpy(&devA[n - 1], &zero, sizeof(int64_t), cudaMemcpyHostToDevice);
    for (int64_t i = 0; i < nIterations; ++i) {

        stride /= 2;

        dim3 gridDim((n / (stride * 2) + 1023) / 1024);
        dim3 blockDim(1024);

        void *args[] = {&devA, &n, &stride};

        cudaLaunchKernel(bellochScanDownSweep, gridDim, blockDim, args, 0, 0);
        cudaDeviceSynchronize();
    }

    cudaMemcpy(a.data(), devA, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
}


int main(int, char **) {

    int64_t n = 8;

    std::vector<int64_t> a(n, 1), acopy(n, 1);
    std::iota(a.begin(), a.end(), 1);
    std::iota(acopy.begin(), acopy.end(), 1);

    prefixSum(a);

    std::cout << "prefix sum \t\t: ";
    for (const auto &ai : a) { std::cout << ai << " "; }
    std::cout << std::endl;

    for (int64_t i = 1; i < n; ++i) acopy[i] = acopy[i] + acopy[i - 1];
    std::cout << "prefix sum (cpu) \t: ";
    for (const auto &ai : acopy) { std::cout << ai << " "; }
    std::cout << std::endl;

    return 0;
}