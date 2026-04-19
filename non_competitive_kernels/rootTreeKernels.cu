#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

struct edge_t {
    int32_t u;
    int32_t v;

    __host__ __device__ edge_t() : u(0), v(0) {}
    __host__ __device__ edge_t(int32_t u, int32_t v) : u(u), v(v) {}
};

__global__ void constructTourArray(edge_t *edge_stream, edge_t *tour,
                                   int32_t n_edges) {

    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n_edges) {
        edge_t e = edge_stream[tid];

        tour[2 * tid] = edge_t(e.u, e.v);
        tour[2 * tid + 1] = edge_t(e.v, e.u);
    }
}

__global__ void constructTwinArray(int32_t *twin, int32_t n_edges) {

    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n_edges) {
        twin[2 * tid] = 2 * tid + 1;
        twin[2 * tid + 1] = 2 * tid;
    }
}

__global__ void constructFirstArray(edge_t *tour, int32_t *first,
                                    int32_t n_tour) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid > 0 && tid < n_tour) {
        edge_t edge_before = tour[tid - 1];
        edge_t edge = tour[tid];
        if (edge.u != edge_before.u) { first[edge.u] = tid; }
    }
}

__global__ void constructNextArray(edge_t *tour, int32_t *first, int32_t *next,
                                   int32_t n_tour) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid == n_tour - 1) { next[tid] = first[tour[tid].u]; }

    if (tid + 1 < n_tour) {
        if (tour[tid].u == tour[tid + 1].u) {
            next[tid] = tid + 1;
        } else {
            next[tid] = first[tour[tid].u];
        }
    }
}

__global__ void constructSuccessorArray(int32_t *twin, int32_t *next,
                                        int32_t *successor, int32_t n_tour) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n_tour) { successor[tid] = next[twin[tid]]; }
}

__global__ void breakSuccessorLink(int32_t *first, int32_t *successor,
                                   int32_t *dev_distance_1,
                                   int32_t *dev_distance_2, int32_t root,
                                   int32_t n_tour) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n_tour) {
        if (successor[tid] == first[root]) {
            successor[tid] = tid;
            dev_distance_1[tid] = 0;
            dev_distance_2[tid] = 0;
        }
    }
}

__global__ void listRankingKernel(int32_t *next, int32_t *next2,
                                  int32_t *distance, int32_t *distance2,
                                  int32_t n) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        distance2[tid] = distance[tid] + distance[next[tid]];
        next2[tid] = next[next[tid]];
    }
}

__global__ void rankKernel(int32_t *distance, int32_t *twin, edge_t *tour,
                           int32_t *parent, int32_t n_tour) {
    int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n_tour) {
        if (distance[tid] > distance[twin[tid]]) {
            parent[tour[tid].v] = tour[tid].u;
        }
    }
}