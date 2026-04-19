#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <bits/stdc++.h>

__global__ void bfsKernel(int64_t *edges, int64_t *edgeOffset,
                          int64_t *nextWave, int64_t *currentWave,
                          int64_t *distance, bool *isNextWaveIterable,
                          int64_t depth, int64_t nEdges, int64_t nVertices);

void bfs(std::vector<int64_t> &edges, std::vector<int64_t> &edgeOffset,
         std::vector<int64_t> &distance, const int64_t &startNode) {

    uint64_t nEdges = (uint64_t)edges.size();
    uint64_t nVertices = (uint64_t)edgeOffset.size();

    int64_t *devCurrentWave, *devNextWave, *devEdges, *devEdgeOffset,
        *devDistance;

    cudaMalloc(&devCurrentWave, sizeof(int64_t) * nVertices);
    cudaMalloc(&devNextWave, sizeof(int64_t) * nVertices);
    cudaMalloc(&devEdges, sizeof(int64_t) * nEdges);
    cudaMalloc(&devEdgeOffset, sizeof(int64_t) * nVertices);
    cudaMalloc(&devDistance, sizeof(int64_t) * nVertices);

    cudaMemset(devCurrentWave, 0, sizeof(int64_t) * nVertices);
    cudaMemset(devNextWave, 0, sizeof(int64_t) * nVertices);
    cudaMemset(devDistance, -1, sizeof(int64_t) * nVertices);

    cudaMemcpy(devEdges, edges.data(), sizeof(int64_t) * nEdges,
               cudaMemcpyHostToDevice);
    cudaMemcpy(devEdgeOffset, edgeOffset.data(), sizeof(int64_t) * nVertices,
               cudaMemcpyHostToDevice);

    int64_t depth = 1, one = 1;

    cudaMemcpy(devDistance + startNode, &depth, sizeof(int64_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(devCurrentWave + startNode, &one, sizeof(int64_t),
               cudaMemcpyHostToDevice);

    bool *isNextWaveIterable = (bool *)malloc(sizeof(bool));
    *isNextWaveIterable = false;

    bool *devIsNextWaveIterable;
    cudaMalloc(&devIsNextWaveIterable, sizeof(bool));

    std::cout << "nvertices = " << nVertices << std::endl;

    for (;;) {
        cudaMemcpy(devIsNextWaveIterable, isNextWaveIterable, sizeof(bool),
                   cudaMemcpyHostToDevice);
        dim3 gridDim((nVertices + 1023) / 1024);
        dim3 blockDim(1024);

        std::cout << "grid dim: " << std::endl;
        std::cout << gridDim.x << " " << gridDim.y << " " << gridDim.z
                  << std::endl;

        void *args[] = {&devEdges,       &devEdgeOffset, &devNextWave,
                        &devCurrentWave, &devDistance,   &devIsNextWaveIterable,
                        &depth,          &nEdges,        &nVertices};

        cudaLaunchKernel(bfsKernel, gridDim, blockDim, args, 0, 0);
        cudaDeviceSynchronize();

        std::swap(devNextWave, devCurrentWave);
        cudaMemcpy(isNextWaveIterable, devIsNextWaveIterable, sizeof(bool),
                   cudaMemcpyDeviceToHost);

        depth++;
        if ((*isNextWaveIterable) == false) { break; }
        *isNextWaveIterable = false;
    }
    cudaMemcpy(distance.data(), devDistance, sizeof(int64_t) * nVertices,
               cudaMemcpyDeviceToHost);
}

void bfsCPU(std::vector<int64_t> &edges, std::vector<int64_t> &edgeOffset,
            std::vector<int64_t> &distance, const int64_t &startNode) {

    uint64_t nEdges = (uint64_t)edges.size();
    uint64_t nVertices = (uint64_t)edgeOffset.size();

    std::fill(distance.begin(), distance.end(), -1);

    std::deque<int64_t> q;

    int64_t depth = 1;
    distance[startNode] = depth;

    q.emplace_back(startNode);

    for (;;) {
        if (q.empty()) { break; }

        int64_t nNodesThisLevel = q.size();

        for (int64_t j = 0; j < nNodesThisLevel; ++j) {
            const int64_t u = q.front();
            q.pop_front();

            for (int64_t i = edgeOffset[u]; i < edgeOffset[u + 1]; ++i) {
                if (distance[edges[i]] == -1) {
                    distance[edges[i]] = depth;
                    q.emplace_back(edges[i]);
                }
            }
        }
        depth++;
    }
}

int main(int, char **) {

    std::vector<int64_t> edgeOffsets = {0, 3, 5, 8, 10, 11, 12};
    std::vector<int64_t> edges = {1, 2, 3, 2, 4, 0, 3, 5, 1, 4, 5, 0};
    std::vector<int64_t> distance(edgeOffsets.size(), 0),
        distance2(edgeOffsets.size(), 0);


    bfs(edges, edgeOffsets, distance, 0);
    // bfsCPU(edges, edgeOffsets, distance2, 0);

    std::cout << "distance array " << std::endl;
    for (int64_t i = 0; i < distance.size(); ++i) {
        std::cout << distance[i] << " ";
    }
    std::cout << std::endl;

    std::cout << "distance 2 array " << std::endl;
    for (int64_t i = 0; i < distance2.size(); ++i) {
        std::cout << distance2[i] << " ";
    }
    std::cout << std::endl;

    return 0;
}