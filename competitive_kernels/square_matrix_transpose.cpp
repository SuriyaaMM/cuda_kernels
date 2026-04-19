#include <cuda.h>
#include <cuda_runtime.h>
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


__global__ void square_matrix_transpose_kernel(_matrix_fundamental_type *input,
                                               _matrix_fundamental_type *output,
                                               int32_t n);
/*
Assumptions
-----------
- PARAM(n) is at least >= warp_size (32)
*/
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
    int32_t tile_size_y = 16;
    int32_t tile_size_x = 16;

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


int main(int, char **) {
    int32_t n = 2048;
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

    return 0;
}
