#include <stdlib.h>
#include <cuda.h>

using _tensor_fundamental_type = float;

__global__ void dot_product_kernel(_tensor_fundamental_type *a,
                                   _tensor_fundamental_type *b, int32_t n) {

    int32_t array_index = blockDim.x * blockIdx.x + threadIdx.x;
    int32_t lane_index = threadIdx.x % 32;
    int32_t smem_consecutive_index = threadIdx.x / 32;
    int32_t warps = (blockDim.x + 31) / 32;

    float c = 0.0;
    if (array_index < n) { c = a[array_index] * b[array_index]; }

    extern __shared__ _tensor_fundamental_type smem[];

    for (int32_t offset = 16; offset > 0; offset >>= 1)
        c += __shfl_down_sync(0xFFFFFFFF, c, offset);

    if (lane_index == 0) { smem[smem_consecutive_index] = c; }

    __syncthreads();

    if (threadIdx.x < 32) {
        c = (threadIdx.x < warps) * smem[threadIdx.x];

        for (int32_t offset = 16; offset > 0; offset >>= 1)
            c += __shfl_down_sync(0xFFFFFFFF, c, offset);
        if (threadIdx.x == 0) { a[blockIdx.x] = c; }
    }
}

__global__ void reduce_add_kernel(_tensor_fundamental_type *a, int32_t n) {

    int32_t array_index = blockDim.x * blockIdx.x + threadIdx.x;
    int32_t lane_index = threadIdx.x % 32;
    int32_t smem_consecutive_index = threadIdx.x / 32;
    int32_t warps = (blockDim.x + 31) / 32;

    float c = 0.0;

    if (array_index < n) { c = a[array_index]; }

    extern __shared__ _tensor_fundamental_type smem[];

    for (int32_t offset = 16; offset > 0; offset >>= 1)
        c += __shfl_down_sync(0xFFFFFFFF, c, offset);

    if (lane_index == 0) { smem[smem_consecutive_index] = c; }

    __syncthreads();


    if (threadIdx.x < 32) {
        c = (threadIdx.x < warps) * smem[threadIdx.x];
        for (int32_t offset = 16; offset > 0; offset >>= 1)
            c += __shfl_down_sync(0xFFFFFFFF, c, offset);
        if (threadIdx.x == 0) { a[blockIdx.x] = c; }
    }
}

__global__ void dot_product_kernel2(const _tensor_fundamental_type *a,
                                    const _tensor_fundamental_type *b,
                                    _tensor_fundamental_type *d_out,
                                    int32_t n) {

    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t stride = blockDim.x * gridDim.x;
    int32_t lane_index = threadIdx.x % 32;
    int32_t warp_id = threadIdx.x / 32;
    int32_t warps = (blockDim.x + 31) / 32;


    float sum = 0.0f;

    int32_t n4 = n / 4;

    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);

    for (int32_t i = tid; i < n4; i += stride) {
        float4 val_a = a4[i];
        float4 val_b = b4[i];

        sum += val_a.x * val_b.x;
        sum += val_a.y * val_b.y;
        sum += val_a.z * val_b.z;
        sum += val_a.w * val_b.w;
    }


    for (int32_t i = (n4 * 4) + tid; i < n; i += stride) { sum += a[i] * b[i]; }

    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }

    extern __shared__ _tensor_fundamental_type smem[];

    if (lane_index == 0) { smem[warp_id] = sum; }
    __syncthreads();

    if (threadIdx.x < 32) {
        sum = (threadIdx.x < warps) * smem[threadIdx.x];
        for (int32_t offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        }

        if (threadIdx.x == 0) { atomicAdd(d_out, sum); }
    }
}