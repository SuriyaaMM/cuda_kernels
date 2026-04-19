#include <iostream>
#include <vector>
#include <cuda_runtime.h>

__global__ void mergeKernelA(const int *A, const int *B, int *C, int M, int N);
__global__ void mergeKernelB(const int *A, const int *B, int *C, int M, int N);

int main() {
    std::vector<int> h_A = {1, 3, 5, 7, 9, 15};
    std::vector<int> h_B = {2, 4, 6, 8, 10, 11, 12};

    int M = h_A.size();
    int N = h_B.size();
    std::vector<int> h_C(M + N);

    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * sizeof(int));
    cudaMalloc(&d_B, N * sizeof(int));
    cudaMalloc(&d_C, (M + N) * sizeof(int));

    cudaMemcpy(d_A, h_A.data(), M * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    dim3 blockDim(256);
    dim3 gridDimA((M + blockDim.x - 1) / blockDim.x);
    dim3 gridDimB((N + blockDim.x - 1) / blockDim.x);

    void *argsA[] = {(void *)&d_A, (void *)&d_B, (void *)&d_C, (void *)&M,
                     (void *)&N};
    void *argsB[] = {(void *)&d_A, (void *)&d_B, (void *)&d_C, (void *)&M,
                     (void *)&N};

    cudaLaunchKernel((const void *)mergeKernelA, gridDimA, blockDim, argsA, 0,
                     nullptr);
    cudaLaunchKernel((const void *)mergeKernelB, gridDimB, blockDim, argsB, 0,
                     nullptr);


    cudaDeviceSynchronize();

    cudaMemcpy(h_C.data(), d_C, (M + N) * sizeof(int), cudaMemcpyDeviceToHost);
    std::cout << "Merged Array: ";
    for (int val : h_C) { std::cout << val << " "; }
    std::cout << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}