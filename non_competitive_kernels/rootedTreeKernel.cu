#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void rootedTreeKernel(int32_t *mapping1, int32_t *mapping2,
                                 int32_t *successor, int32_t *firstOcc,
                                 int32_t *parent, int32_t nEdges) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nEdges) return;

    int32_t u = mapping1[tid], v = mapping2[tid];
    int32_t pos = firstOcc[tid];

    int32_t prevEdge = successor[(pos - 1 + 2 * nEdges) % (2 * nEdges)];
    int32_t prevU = mapping1[prevEdge], prevV = mapping2[prevEdge];

    int32_t fromNode = (prevU == u || prevU == v) ? prevU : prevV;
    int32_t toNode = (fromNode == u) ? v : u;

    parent[toNode] = fromNode;
}

__global__ void computeFirstOcc(int32_t *successor, int32_t *firstOcc,
                                int32_t tourLen) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= tourLen) return;
    atomicMin(&firstOcc[successor[k]], k);
}