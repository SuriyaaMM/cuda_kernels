#include <cuda.h>
#include <iostream>
#include <cuda_runtime.h>
#include <vector>

__global__ void vectorAdditionKernel(int64_t *a, int64_t *b, int64_t *c,
                                     int64_t n);

void vectorAddition(std::vector<int64_t> &a, std::vector<int64_t> &b,
                    std::vector<int64_t> *c) {

    uint64_t n = (uint64_t)a.size();

    int64_t *devA, *devB, *devC;

    cudaMalloc(&devA, sizeof(int64_t) * n);
    cudaMalloc(&devB, sizeof(int64_t) * n);
    cudaMalloc(&devC, sizeof(int64_t) * n);

    cudaMemcpy(devA, a.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(devB, b.data(), sizeof(int64_t) * n, cudaMemcpyHostToDevice);

    cudaMemset(devC, (int64_t)0, sizeof(int64_t) * n);

    dim3 gridDim((n + 1023) / 1024);
    dim3 blockDim(1024);

    void *args[] = {&devA, &devB, &devC, &n};

    cudaLaunchKernel(vectorAdditionKernel, gridDim, blockDim, args, 0, 0);
    cudaDeviceSynchronize();

    cudaMemcpy(c->data(), devC, sizeof(int64_t) * n, cudaMemcpyDeviceToHost);
}


int main(int, char **) {

    int64_t n = 5000;

    std::vector<int64_t> a(n, 1), b(n, 1), c(n, 0);

    vectorAddition(a, b, &c);

    for (int64_t i = 0; i < n; ++i) {
        if (c[i] != a[i] + b[i]) {
            std::cout << "element not matching at index i = " << i << std::endl;
            return -1;
        }
    }

    std::cout << "everything matched" << std::endl;

    return 0;
}