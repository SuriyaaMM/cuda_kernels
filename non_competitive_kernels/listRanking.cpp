#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <bits/stdc++.h>

struct ListIterationNode {
    int64_t next, distance;

    ListIterationNode() : next((int64_t)0), distance((int64_t)(0)) {}
};

__global__ void listRankingKernel(int64_t *next, int64_t *next2,
                                  int64_t *distance1, int64_t *distance2,
                                  int64_t n);
__global__ void listRankingKernelV2(ListIterationNode *iterationNode,
                                    ListIterationNode *iterationNode2,
                                    int64_t n);

std::vector<int64_t> listRanking(std::vector<int64_t> next,
                                 std::vector<int64_t> distance) {
    std::cout << "List Ranking (Original)" << std::endl;

    uint64_t n = (uint64_t)next.size();

    int64_t *devDistance, *devDistance2, *devNext, *devNext2;

    cudaMalloc(&devDistance, sizeof(int64_t) * n);
    cudaMalloc(&devDistance2, sizeof(int64_t) * n);
    cudaMalloc(&devNext, sizeof(int64_t) * n);
    cudaMalloc(&devNext2, sizeof(int64_t) * n);

    cudaMemcpy(devDistance, distance.data(), sizeof(int64_t) * n,
               cudaMemcpyHostToDevice);
    cudaMemcpy(devDistance2, distance.data(), sizeof(int64_t) * n,
               cudaMemcpyHostToDevice);
    cudaMemcpy(devNext, next.data(), sizeof(int64_t) * n,
               cudaMemcpyHostToDevice);
    cudaMemcpy(devNext2, next.data(), sizeof(int64_t) * n,
               cudaMemcpyHostToDevice);

    cudaEvent_t timerBegin, timerEnd;
    cudaEventCreate(&timerBegin);
    cudaEventCreate(&timerEnd);

    int64_t nIterations = (int64_t)std::ceil(std::log2(n));

    cudaEventRecord(timerBegin);
    for (int64_t i = 0; i < nIterations; ++i) {

        dim3 gridDim((n + 1023) / 1024);
        dim3 blockDim(1024);

        void *args[] = {&devNext, &devNext2, &devDistance, &devDistance2, &n};

        cudaLaunchKernel(listRankingKernel, gridDim, blockDim, args, 0, 0);
        cudaStreamSynchronize(0);

        std::swap(devDistance, devDistance2);
        std::swap(devNext, devNext2);
    }
    cudaEventRecord(timerEnd);
    cudaEventSynchronize(timerEnd);

    float elapsedTimeMS = 0.0;
    cudaEventElapsedTime(&elapsedTimeMS, timerBegin, timerEnd);

    std::cout << "elapsed time = " << elapsedTimeMS << "ms" << std::endl;

    cudaMemcpy(distance.data(), devDistance, sizeof(int64_t) * n,
               cudaMemcpyDeviceToHost);

    return distance;
}

std::vector<int64_t> listRankingV2(std::vector<int64_t> next,
                                   std::vector<int64_t> distance) {

    std::cout << "List Rank V2 (Array of Structure)" << std::endl;

    uint64_t n = (uint64_t)next.size();

    std::vector<ListIterationNode> listIterationNodes(n, ListIterationNode());

    for (int64_t i = 0; i < n; ++i) {
        listIterationNodes[i].next = next[i];
        listIterationNodes[i].distance = distance[i];
    }

    int64_t *devIterationNodes, *devIterationNodes2;

    cudaMalloc(&devIterationNodes, sizeof(ListIterationNode) * n);
    cudaMalloc(&devIterationNodes2, sizeof(ListIterationNode) * n);

    cudaMemcpy(devIterationNodes, listIterationNodes.data(),
               sizeof(ListIterationNode) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(devIterationNodes2, listIterationNodes.data(),
               sizeof(ListIterationNode) * n, cudaMemcpyHostToDevice);

    cudaEvent_t timerBegin, timerEnd;
    cudaEventCreate(&timerBegin);
    cudaEventCreate(&timerEnd);

    int64_t nIterations = (int64_t)std::ceil(std::log2(n));

    cudaEventRecord(timerBegin);
    for (int64_t i = 0; i < nIterations; ++i) {

        dim3 gridDim((n + 1023) / 1024);
        dim3 blockDim(1024);

        void *args[] = {&devIterationNodes, &devIterationNodes2, &n};

        cudaLaunchKernel(listRankingKernelV2, gridDim, blockDim, args, 0, 0);
        cudaStreamSynchronize(0);

        std::swap(devIterationNodes, devIterationNodes2);
    }
    cudaEventRecord(timerEnd);
    cudaEventSynchronize(timerEnd);

    float elapsedTimeMS = 0.0;
    cudaEventElapsedTime(&elapsedTimeMS, timerBegin, timerEnd);

    std::cout << "elapsed time = " << elapsedTimeMS << "ms" << std::endl;

    cudaMemcpy(listIterationNodes.data(), devIterationNodes,
               sizeof(ListIterationNode) * n, cudaMemcpyDeviceToHost);

    for (int64_t i = 0; i < n; ++i) {
        distance[i] = listIterationNodes[i].distance;
    }

    return distance;
}

int main(int, char **) {

    int64_t n = 70500000;

    std::vector<int64_t> next(n, 0);

    for (int64_t i = 0; i < n; ++i) { next[i] = i + 1; }
    next[n - 1] = n - 1;

    std::vector<int64_t> distance(n, 1);
    distance[n - 1] = 0;

    // std::cout << "next array" << std::endl;
    // for (int64_t i = 0; i < n; ++i) { std::cout << next[i] << " "; }
    // std::cout << std::endl;

    // std::cout << "distance array" << std::endl;
    // for (int64_t i = 0; i < n; ++i) { std::cout << distance[i] << " "; }
    // std::cout << std::endl;

    std::vector<int64_t> rankedDistance = listRanking(next, distance);

    // std::cout << "ranked distance array" << std::endl;
    // for (int64_t i = 0; i < n; ++i) { std::cout << rankedDistance[i] << " "; }
    // std::cout << std::endl;

    std::vector<int64_t> rankedDistanceV2 = listRankingV2(next, distance);

    // std::cout << "ranked distance array v2" << std::endl;
    // for (int64_t i = 0; i < n; ++i) { std::cout << rankedDistance[i] << " "; }
    // std::cout << std::endl;
    return 0;
}