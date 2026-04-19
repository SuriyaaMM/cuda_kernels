#include <cuda.h>
#include <cuda_runtime.h>
#include <bits/stdc++.h>

using _tensor_fundamental_type = float;
using tensor_t = std::vector<_tensor_fundamental_type>;

// NOTE: requires "cudaError_t err" defined in the scope
#define __CUDA_CHECK(__cuda_error)                                             \
    err = (__cuda_error);                                                      \
    if (err != cudaSuccess) {                                                  \
        std::cout << "[CUDA RUNTIME]:\nLine: " << __LINE__                     \
                  << "\nFunction: " << #__cuda_error << "\nError: ";           \
        std::cout << cudaGetErrorString(err) << std::endl;                     \
        std::abort();                                                          \
    }

__global__ void dot_product_kernel(_tensor_fundamental_type *a,
                                   _tensor_fundamental_type *b, int32_t n);
__global__ void reduce_add_kernel(_tensor_fundamental_type *a, int32_t n);


_tensor_fundamental_type dot_product(tensor_t a, tensor_t b, int32_t n) {

    cudaError_t err;

    int64_t n_bytes = n * sizeof(_tensor_fundamental_type);

    _tensor_fundamental_type *d_a, *d_b;
    float dp = 0.0f;

    __CUDA_CHECK(cudaMalloc(&d_a, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_b, n_bytes));
    __CUDA_CHECK(cudaMemcpy(d_a, a.data(), n_bytes, cudaMemcpyHostToDevice));
    __CUDA_CHECK(cudaMemcpy(d_b, b.data(), n_bytes, cudaMemcpyHostToDevice));

    int32_t current_n = n;
    int32_t tile_size = 512;
    int32_t ceil = (current_n + tile_size - 1) / tile_size;
    int32_t smem_size = (tile_size / 32 + 1) * sizeof(_tensor_fundamental_type);
    dim3 block_dim(tile_size);
    dim3 grid_dim(ceil);


    void *args[] = {&d_a, &d_b, &current_n};
    __CUDA_CHECK(cudaLaunchKernel(dot_product_kernel, grid_dim, block_dim, args,
                                  smem_size));
    current_n = ceil;

    for (; current_n != 1;) {

        tile_size = std::min(current_n, 1024);
        ceil = (current_n + tile_size - 1) / tile_size;
        smem_size = (tile_size / 32 + 1) * sizeof(_tensor_fundamental_type);
        block_dim = dim3(tile_size);
        grid_dim = dim3(ceil);
        void *args2[] = {&d_a, &current_n};

        cudaDeviceSynchronize();
        __CUDA_CHECK(cudaLaunchKernel(reduce_add_kernel, grid_dim, block_dim,
                                      args2, smem_size));

        current_n = ceil;
    }

    __CUDA_CHECK(cudaMemcpy(&dp, d_a, sizeof(_tensor_fundamental_type),
                            cudaMemcpyDeviceToHost));
    cudaFree(d_a);
    cudaFree(d_b);
    return dp;
}

_tensor_fundamental_type dot_product_cpu(tensor_t &a, tensor_t &b, int32_t n) {
    double dp = 0;
    for (int32_t i = 0; i < n; ++i) { dp += (a[i] * b[i]); }
    return dp;
}

int main(int, char **) {
    int32_t n = 287563;
    tensor_t a(n, 0), b(n, 0);

    for (int32_t i = 0; i < n; ++i) {
        a[i] = i * std::sin(i);
        b[i] = i * std::cos(i);
    }

    float dp_gpu = dot_product(a, b, n);
    float dp_cpu = dot_product_cpu(a, b, n);

    std::cout << "dot product (cpu) : " << dp_cpu << std::endl;
    std::cout << "dot product (gpu) : " << dp_gpu << std::endl;


    return 0;
}
