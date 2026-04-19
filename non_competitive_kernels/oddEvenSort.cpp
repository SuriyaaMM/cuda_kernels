#include <cstdint>
#include <cuda.h>
#include <iostream>
#include <cuda_runtime.h>
#include <vector>

__global__ void oddEvenSortKernelEvenPhase(int64_t *a, int64_t n, bool *sorted);
__global__ void oddEvenSortKernelOddPhase(int64_t *a, int64_t n, bool *sorted);

void oddEvenSort(std::vector<int64_t> &a) {

    uint64_t n = (uint64_t)a.size();

    int64_t *devA;
    bool sorted = false;
    bool *devSorted;

    cudaMalloc(&devA, sizeof(int64_t) * n);
    cudaMalloc(&devSorted, sizeof(bool));

    cudaMemcpy(devA, a.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);

    dim3 gridDim((n + 1023) / 1024);
    dim3 blockDim(1024);

    void *args[] = {&devA, &n, &devSorted};

    int64_t i = 0;
    while (!sorted) {
        sorted = true;
        cudaMemcpy(devSorted, &sorted, sizeof(bool), cudaMemcpyHostToDevice);

        if (i % 2 == 0)
            cudaLaunchKernel(oddEvenSortKernelEvenPhase, gridDim, blockDim,
                             args, 0, 0);
        else
            cudaLaunchKernel(oddEvenSortKernelOddPhase, gridDim, blockDim, args,
                             0, 0);

        cudaMemcpy(&sorted, devSorted, sizeof(bool), cudaMemcpyDeviceToHost);
        i++;
    }

    cudaMemcpy(a.data(), devA, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
}


int main(int, char **) {

    int64_t n = 25;

    std::vector<int64_t> a(n, 1);
    for (int64_t i = 0; i < n; ++i) { a[i] = random() % 512; }

    oddEvenSort(a);

    for (int64_t i = 0; i < n; ++i) { std::cout << a[i] << " "; }
    std::cout << std::endl;

    return 0;
}