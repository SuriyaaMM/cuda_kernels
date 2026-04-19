#include <stdlib.h>
#include <cuda.h>

using _matrix_fundamental_type = float;

__global__ void square_matrix_transpose_kernel(_matrix_fundamental_type *input,
                                               _matrix_fundamental_type *output,
                                               int32_t n) {
    int32_t grid_jump_x = blockDim.x * blockIdx.x;
    int32_t grid_jump_y = blockDim.y * blockIdx.y * n;

    int32_t grid_t_jump_x = blockDim.x * blockIdx.y;
    int32_t grid_t_jump_y = blockDim.y * blockIdx.x * n;

    int32_t block_jump_x = threadIdx.x;
    int32_t block_jump_y = threadIdx.y * n;

    int32_t block_smem_jump_x = threadIdx.x;
    int32_t block_smem_jump_y = threadIdx.y * blockDim.x;

    int32_t block_t_smem_jump_x = threadIdx.x * blockDim.x;
    int32_t block_t_smem_jump_y = threadIdx.y;

    int32_t array_index =
        grid_jump_x + grid_jump_y + block_jump_x + block_jump_y;
    int32_t array_index_t =
        grid_t_jump_x + grid_t_jump_y + block_jump_x + block_jump_y;

    extern __shared__ _matrix_fundamental_type shared_memory[];

    shared_memory[block_t_smem_jump_x + block_t_smem_jump_y] =
        input[array_index];

    __syncthreads();

    output[array_index_t] =
        shared_memory[block_smem_jump_x + block_smem_jump_y];
}