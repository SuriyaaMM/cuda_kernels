#include <cuda.h>
#include <iostream>
#include <numeric>
#include <cmath>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <numeric>

__global__ void belloch_scan_down_sweep(int32_t *a, int32_t n, int32_t stride);
__global__ void belloch_scan_up_sweep(int32_t *a, int32_t n, int32_t stride);
__global__ void _flag(int32_t *a, int32_t *flag, int32_t n);
__global__ void _write(int32_t *prefix_summed_flag, int32_t *a, int32_t *out,
                       int32_t n);


std::vector<int32_t> compact(std::vector<int32_t> &a) {
    int32_t n = (int32_t)a.size();

    int32_t *device_a, *device_flag, *device_out;

    cudaMalloc(&device_a, sizeof(int32_t) * n);
    cudaMalloc(&device_flag, sizeof(int32_t) * n);
    cudaMemcpy(device_a, a.data(), sizeof(int32_t) * n, cudaMemcpyHostToDevice);

    dim3 grid_dim((n + 1023) / 1024);
    dim3 block_dim(1024);

    void *args[] = {&device_a, &device_flag, &n};

    cudaLaunchKernel(_flag, grid_dim, block_dim, args, 0, 0);
    cudaDeviceSynchronize();

    int32_t n_iterations = (int32_t)std::ceil(std::log2(n));

    int32_t stride = 1;
    for (int32_t i = 0; i < n_iterations; ++i) {

        dim3 grid_dim((n / (stride * 2) + 1023) / 1024);
        dim3 block_dim(1024);

        void *args[] = {&device_flag, &n, &stride};

        cudaLaunchKernel(belloch_scan_up_sweep, grid_dim, block_dim, args, 0,
                         0);
        cudaDeviceSynchronize();
        stride *= 2;
    }

    int32_t n_out = 0;
    cudaMemcpy(&n_out, &device_flag[n - 1], sizeof(int32_t),
               cudaMemcpyDeviceToHost);

    int32_t zero = 0;
    cudaMemcpy(&device_flag[n - 1], &zero, sizeof(int32_t),
               cudaMemcpyHostToDevice);

    for (int32_t i = 0; i < n_iterations; ++i) {

        stride /= 2;

        dim3 grid_dim((n / (stride * 2) + 1023) / 1024);
        dim3 block_dim(1024);

        void *args[] = {&device_flag, &n, &stride};

        cudaLaunchKernel(belloch_scan_down_sweep, grid_dim, block_dim, args, 0,
                         0);
        cudaDeviceSynchronize();
    }

    cudaMalloc(&device_out, sizeof(int32_t) * n_out);

    grid_dim = dim3((n + 1023) / 1024);
    block_dim = dim3(1024);

    void *args2[] = {&device_flag, &device_a, &device_out, &n};

    cudaLaunchKernel(_write, grid_dim, block_dim, args2, 0, 0);
    cudaDeviceSynchronize();

    std::vector<int32_t> out(n_out, 0);
    cudaMemcpy(out.data(), device_out, sizeof(int32_t) * n_out,
               cudaMemcpyDeviceToHost);

    return out;
}


int main(int, char **) {

    int32_t n = 16;

    std::vector<int32_t> a(n, 0);
    a[7] = 1;
    a[3] = 2;

    std::vector<int32_t> acopy = a;
    std::vector<int32_t> out = compact(a);

    std::cout << "original  : ";
    for (const auto &ai : acopy) { std::cout << ai << " "; }
    std::cout << std::endl;

    std::cout << "compacted : ";
    for (const auto &ai : out) { std::cout << ai << " "; }
    std::cout << std::endl;

    return 0;
}