#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <bits/stdc++.h>

__global__ void rootedTreeKernel(int32_t *mapping1, int32_t *mapping2,
                                 int32_t *successor, int32_t *firstOcc,
                                 int32_t *parent, int32_t nEdges);
__global__ void computeFirstOcc(int32_t *successor, int32_t *firstOcc,
                                int32_t tourLen);


std::vector<int32_t> rootedTree(std::vector<int32_t> &mapping1,
                                std::vector<int32_t> &mapping2,
                                std::vector<int32_t> &successor,
                                int32_t designatedRoot) {
    int32_t tourLen = successor.size();
    int32_t nEdges = mapping1.size();

    int32_t maxNode =
        std::max(*std::max_element(mapping1.begin(), mapping1.end()),
                 *std::max_element(mapping2.begin(), mapping2.end()));

    std::vector<int32_t> parent(maxNode + 1, 0);

    int32_t *devMapping1, *devMapping2, *devSuccessor, *devParent, *devFirstOcc;

    cudaMalloc(&devMapping1, sizeof(int32_t) * nEdges);
    cudaMalloc(&devMapping2, sizeof(int32_t) * nEdges);
    cudaMalloc(&devSuccessor, sizeof(int32_t) * tourLen);
    cudaMalloc(&devFirstOcc, sizeof(int32_t) * nEdges);
    cudaMalloc(&devParent, sizeof(int32_t) * (maxNode + 1));

    cudaMemcpy(devMapping1, mapping1.data(), sizeof(int32_t) * nEdges,
               cudaMemcpyHostToDevice);
    cudaMemcpy(devMapping2, mapping2.data(), sizeof(int32_t) * nEdges,
               cudaMemcpyHostToDevice);
    cudaMemcpy(devSuccessor, successor.data(), sizeof(int32_t) * tourLen,
               cudaMemcpyHostToDevice);

    cudaMemset(devFirstOcc, 0x7f, sizeof(int32_t) * nEdges);
    cudaMemset(devParent, -1, sizeof(int32_t) * (maxNode + 1));

    dim3 tourGrid((tourLen + 1023) / 1024);
    dim3 edgeGrid((nEdges + 1023) / 1024);
    dim3 blockDim(1024);

    void *args[] = {&devSuccessor, &devFirstOcc, &tourLen};
    cudaLaunchKernel(computeFirstOcc, tourGrid, blockDim, args);
    cudaDeviceSynchronize();

    void *args2[] = {&devMapping1, &devMapping2, &devSuccessor,
                     &devFirstOcc, &devParent,   &nEdges};
    cudaLaunchKernel(rootedTreeKernel, edgeGrid, blockDim, args2);
    cudaDeviceSynchronize();

    cudaMemcpy(parent.data(), devParent, sizeof(int32_t) * (maxNode + 1),
               cudaMemcpyDeviceToHost);

    cudaFree(devMapping1);
    cudaFree(devMapping2);
    cudaFree(devSuccessor);
    cudaFree(devFirstOcc);
    cudaFree(devParent);


    return parent;
}

int main(int, char **) {
    std::vector<int32_t> mapping1 = {0, 0, 1, 1};
    std::vector<int32_t> mapping2 = {1, 2, 3, 4};
    std::vector<int32_t> successor = {0, 2, 2, 3, 3, 0, 1, 1};

    int32_t designatedRoot = 0;

    std::vector<int32_t> parent =
        rootedTree(mapping1, mapping2, successor, designatedRoot);


    for (int32_t i = 0; i < parent.size(); i++) {
        std::cout << parent[i] << " ";
    }
    std::cout << std::endl;

    return 0;
}
