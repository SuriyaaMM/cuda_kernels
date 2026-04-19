#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

__global__ void bfsKernel(int64_t *edges, int64_t *edgeOffset,
                          int64_t *nextWave, int64_t *currentWave,
                          int64_t *distance, bool *isNextWaveIterable,
                          int64_t depth, int64_t nEdges, int64_t nVertices) {

    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid + 1 < nVertices) {
        if (currentWave[tid] == 1) {

            int64_t edgesIndexBegin = edgeOffset[tid];
            int64_t edgesIndexEnd = edgeOffset[tid + 1];

            for (int64_t i = edgesIndexBegin; i < edgesIndexEnd; ++i) {
                int64_t neighbour = edges[i];
                if (distance[neighbour] == -1) {
                    nextWave[neighbour] = 1;
                    *isNextWaveIterable = true;
                    distance[neighbour] = depth;
                }
            }
        }
    }
}