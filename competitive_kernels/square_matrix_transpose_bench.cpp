#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <bits/stdc++.h>

using _matrix_fundamental_type = float;
using matrix_t = std::vector<_matrix_fundamental_type>;

// NOTE: requires "cudaError_t err" defined in the scope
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


__global__ void square_matrix_transpose_kernel(_matrix_fundamental_type *input,
                                               _matrix_fundamental_type *output,
                                               int32_t n);


void square_matrix_transpose(matrix_t &input, int32_t n) {
    cudaError_t err = cudaSuccess;

    int64_t n_bytes = n * n * sizeof(_matrix_fundamental_type);
    _matrix_fundamental_type *d_input, *d_output;

    __CUDA_CHECK(cudaMalloc(&d_input, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_output, n_bytes));
    __CUDA_CHECK(
        cudaMemcpy(d_input, input.data(), n_bytes, cudaMemcpyHostToDevice));
    __CUDA_CHECK(
        cudaMemcpy(d_output, input.data(), n_bytes, cudaMemcpyHostToDevice));

    // single warp
    int32_t tile_size_y = 32;
    int32_t tile_size_x = 32;

    // ceil(n, tile_size)
    int32_t n_blocks = (n + tile_size_y - 1) / tile_size_x;

    dim3 block_dim(tile_size_y, tile_size_x);
    dim3 grid_dim(n_blocks, n_blocks);
    int32_t shared_memory = (tile_size_x + 1) * (tile_size_y + 1) *
                            sizeof(_matrix_fundamental_type);

    void *args[] = {&d_input, &d_output, &n};
    __CUDA_CHECK(cudaLaunchKernel(square_matrix_transpose_kernel, grid_dim,
                                  block_dim, args, shared_memory));

    cudaDeviceSynchronize();
    __CUDA_CHECK(
        cudaMemcpy(input.data(), d_output, n_bytes, cudaMemcpyDeviceToHost));
}

void print_matrix(matrix_t &input, int32_t n) {
    std::cout << "=----- matrix -----=\n\n";
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            std::cout << input[i * n + j] << "\t";
        }
        std::cout << "\n";
    }
    std::cout << "\n" << std::endl;
}

void transpose_matrix(matrix_t &input, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = i + 1; j < n; ++j) {
            std::swap(input[i * n + j], input[j * n + i]);
        }
    }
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
    int64_t n_bytes = (int64_t)n * n * sizeof(_matrix_fundamental_type);

    _matrix_fundamental_type *d_input, *d_output;
    __CUDA_CHECK(cudaMalloc(&d_input, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_output, n_bytes));
    __CUDA_CHECK(cudaMemset(d_input, 2, n_bytes));
    __CUDA_CHECK(cudaMemset(d_output, 0, n_bytes));

    int32_t tile_size_y = 16, tile_size_x = 16;
    int32_t n_blocks = (n + tile_size_y - 1) / tile_size_x;

    dim3 block_dim(tile_size_y, tile_size_x);
    dim3 grid_dim(n_blocks, n_blocks);

    int32_t smem = (tile_size_x + 1) * (tile_size_y + 1) *
                   sizeof(_matrix_fundamental_type);

    auto fn = [&]() {
        void *args[] = {&d_input, &d_output, &n};
        cudaLaunchKernel(square_matrix_transpose_kernel, grid_dim, block_dim,
                         args, smem);
    };

    float t = gpu_time_ms(fn, warmup, iters);
    cudaFree(d_input);
    cudaFree(d_output);
    return t;
}

float bench_cublas(cublasHandle_t handle, int32_t n, int warmup = 3,
                   int iters = 10) {
    cudaError_t err = cudaSuccess;
    int64_t n_bytes = (int64_t)n * n * sizeof(_matrix_fundamental_type);

    _matrix_fundamental_type *d_input, *d_output;
    __CUDA_CHECK(cudaMalloc(&d_input, n_bytes));
    __CUDA_CHECK(cudaMalloc(&d_output, n_bytes));

    const float alpha = 1.f, beta = 0.f;
    auto fn = [&]() {
        CUBLAS_CHECK(cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, &alpha,
                                 d_input, n, &beta, d_output, n, d_output, n));
    };

    float t = gpu_time_ms(fn, warmup, iters);
    cudaFree(d_input);
    cudaFree(d_output);
    return t;
}

void run_benchmarks() {
    std::vector<int32_t> sizes;
    for (int32_t n = 32; n <= 4096; n += (n < 512 ? 32 : (n < 1024 ? 64 : 128)))
        sizes.push_back(n);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n"
              << std::setw(8) << "n" << std::setw(20) << "custom_kernel (ms)"
              << std::setw(20) << "cublasSgeam  (ms)" << std::setw(20)
              << "bandwidth_custom (GB/s)" << std::setw(22)
              << "bandwidth_cublas (GB/s)"
              << "\n";
    std::cout << std::string(90, '-') << "\n";

    for (int32_t n : sizes) {
        float t_custom = bench_custom_kernel(n);
        float t_cublas = bench_cublas(handle, n);

        double bytes = 2.0 * n * n * sizeof(float);
        double bw_custom = (bytes / (t_custom * 1e-3)) / 1e9;
        double bw_cublas = (bytes / (t_cublas * 1e-3)) / 1e9;

        std::cout << std::setw(8) << n << std::setw(20) << t_custom
                  << std::setw(20) << t_cublas << std::setw(20) << bw_custom
                  << std::setw(22) << bw_cublas << "\n";
    }

    CUBLAS_CHECK(cublasDestroy(handle));
}

int main(int, char **) {
    int32_t n = 256;
    matrix_t matrix_a(n * n, 0);

    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) { matrix_a[i * n + j] = i * n + j; }
    }

    matrix_t matrix_a_copy = matrix_a;

    square_matrix_transpose(matrix_a, n);

    transpose_matrix(matrix_a_copy, n);

    for (int32_t i = 0; i < n; ++i) {
        for (int32_t j = 0; j < n; ++j) {
            if (matrix_a[i * n + j] != matrix_a_copy[i * n + j]) {
                std::cout << "not matching at (" << i << "," << j << ")\n";
                return -1;
            }
        }
    }


    run_benchmarks();

    return 0;
}
