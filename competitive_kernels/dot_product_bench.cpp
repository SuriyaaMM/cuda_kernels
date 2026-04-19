#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <bits/stdc++.h>

using _tensor_fundamental_type = float;
using tensor_t = std::vector<_tensor_fundamental_type>;

#define __CUDA_CHECK(__cuda_error)                                             \
    err = (__cuda_error);                                                      \
    if (err != cudaSuccess) {                                                  \
        std::cout << "[CUDA RUNTIME]:\nLine: " << __LINE__                     \
                  << "\nFunction: " << #__cuda_error << "\nError: ";           \
        std::cout << cudaGetErrorString(err) << std::endl;                     \
        std::abort();                                                          \
    }

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t _st = (call);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            std::cerr << "[cuBLAS ERROR] " << #call << " failed with status "  \
                      << _st << " at line " << __LINE__ << "\n";               \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

__global__ void dot_product_kernel(_tensor_fundamental_type *a,
                                   _tensor_fundamental_type *b, int32_t n);
__global__ void reduce_add_kernel(_tensor_fundamental_type *a, int32_t n);
__global__ void dot_product_kernel2(const _tensor_fundamental_type *a,
                                    const _tensor_fundamental_type *b,
                                    _tensor_fundamental_type *d_out, int32_t n);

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
    int32_t tile_size = 1024;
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

float gpu_time_ms(std::function<void()> fn, int warmup = 3, int iters = 10) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / iters;
}

float bench_custom_kernel(int32_t n, int warmup = 3, int iters = 10) {
    cudaError_t err = cudaSuccess;
    int64_t n_bytes = (int64_t)n * sizeof(_tensor_fundamental_type);

    _tensor_fundamental_type *d_a, *d_b;
    __CUDA_CHECK(cudaMalloc(&d_a, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_b, n_bytes));
    __CUDA_CHECK(cudaMemset(d_a, 1, n_bytes));
    __CUDA_CHECK(cudaMemset(d_b, 1, n_bytes));

    auto fn = [&]() {
        int32_t current_n = n;
        int32_t tile_size = 1024;
        int32_t blks = (current_n + tile_size - 1) / tile_size;
        int32_t smem_size =
            (tile_size / 32 + 1) * sizeof(_tensor_fundamental_type);
        dim3 block_dim(tile_size);
        dim3 grid_dim(blks);

        void *args[] = {&d_a, &d_b, &current_n};
        cudaLaunchKernel(dot_product_kernel, grid_dim, block_dim, args,
                         smem_size);
        current_n = blks;

        while (current_n != 1) {
            tile_size = std::min(current_n, 1024);
            blks = (current_n + tile_size - 1) / tile_size;
            smem_size = (tile_size / 32 + 1) * sizeof(_tensor_fundamental_type);
            block_dim = dim3(tile_size);
            grid_dim = dim3(blks);
            void *args2[] = {&d_a, &current_n};
            cudaDeviceSynchronize();
            cudaLaunchKernel(reduce_add_kernel, grid_dim, block_dim, args2,
                             smem_size);
            current_n = blks;
        }
    };

    float t = gpu_time_ms(fn, warmup, iters);
    cudaFree(d_a);
    cudaFree(d_b);
    return t;
}

float bench_custom_kernel2(int32_t n, int warmup = 3, int iters = 10) {
    cudaError_t err = cudaSuccess;
    int64_t n_bytes = (int64_t)n * sizeof(_tensor_fundamental_type);

    _tensor_fundamental_type *d_a, *d_b, *d_out;
    __CUDA_CHECK(cudaMalloc(&d_a, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_b, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_out, sizeof(_tensor_fundamental_type)));

    // Note: This sets bytes, resulting in tiny floats. Fine for timing, bad for math verification!
    __CUDA_CHECK(cudaMemset(d_a, 1, n_bytes));
    __CUDA_CHECK(cudaMemset(d_b, 1, n_bytes));

    auto fn = [&]() {
        cudaMemset(d_out, 0, sizeof(_tensor_fundamental_type));

        int32_t threads_per_block = 256;
        int32_t num_blocks = 256;

        int32_t smem_size =
            (threads_per_block / 32) * sizeof(_tensor_fundamental_type);
        dim3 block_dim(threads_per_block);
        dim3 grid_dim(num_blocks);
        void *args[] = {&d_a, &d_b, &d_out, &n};
        cudaLaunchKernel(dot_product_kernel2, grid_dim, block_dim, args,
                         smem_size);
    };

    float t = gpu_time_ms(fn, warmup, iters);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    return t;
}

float bench_cublas(cublasHandle_t handle, int32_t n, int warmup = 3,
                   int iters = 10) {
    cudaError_t err = cudaSuccess;
    int64_t n_bytes = (int64_t)n * sizeof(_tensor_fundamental_type);

    _tensor_fundamental_type *d_a, *d_b;
    _tensor_fundamental_type *d_result;
    __CUDA_CHECK(cudaMalloc(&d_a, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_b, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_result, sizeof(_tensor_fundamental_type)));
    __CUDA_CHECK(cudaMemset(d_a, 1, n_bytes));
    __CUDA_CHECK(cudaMemset(d_b, 1, n_bytes));

    auto fn = [&]() {
        // cublasSdot: result = dot(a, b) for n-element vectors
        CUBLAS_CHECK(cublasSdot(handle, n, d_a, 1, d_b, 1, d_result));
    };

    float t = gpu_time_ms(fn, warmup, iters);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
    return t;
}

void run_benchmarks() {
    std::vector<int32_t> sizes;
    for (int32_t n = 1024; n <= 1 << 24; n *= 2) sizes.push_back(n);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n"
              << std::setw(10) << "n" << std::setw(22) << "custom_kernel (ms)"
              << std::setw(22) << "custom_kernel2 (ms)" << std::setw(22)
              << "cublasSdot   (ms)" << std::setw(24)
              << "bandwidth_custom (GB/s)" << std::setw(24)
              << "bandwidth_custom2 (GB/s)" << std::setw(24)
              << "bandwidth_cublas (GB/s)"
              << "\n";
    std::cout << std::string(150, '-') << "\n";

    for (int32_t n : sizes) {
        float t_custom = bench_custom_kernel(n);
        float t_custom2 = bench_custom_kernel2(n);
        float t_cublas = bench_cublas(handle, n);

        // 2 reads (a and b), no writes — bandwidth = 2 * n * sizeof(float)
        double bytes = 2.0 * n * sizeof(_tensor_fundamental_type);
        double bw_custom = (bytes / (t_custom * 1e-3)) / 1e9;
        double bw_custom2 = (bytes / (t_custom2 * 1e-3)) / 1e9;
        double bw_cublas = (bytes / (t_cublas * 1e-3)) / 1e9;

        std::cout << std::setw(10) << n << std::setw(22) << t_custom
                  << std::setw(22) << t_custom2 << std::setw(22) << t_cublas
                  << std::setw(24) << bw_custom << std::setw(24) << bw_custom2
                  << std::setw(24) << bw_cublas << "\n";
    }

    CUBLAS_CHECK(cublasDestroy(handle));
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

    run_benchmarks();

    return 0;
}