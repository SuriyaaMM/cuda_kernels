#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>

struct ListIterationNode {
    int64_t next, distance;

    ListIterationNode() : next((int64_t)0), distance((int64_t)(0)) {}
};

__global__ void listRankingKernel(int64_t *next, int64_t *next2,
                                  int64_t *distance, int64_t *distance2,
                                  int64_t n) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        distance2[tid] = distance[tid] + distance[next[tid]];
        next2[tid] = next[next[tid]];
    }
}

__global__ void listRankingKernelV2(ListIterationNode *iterationNode,
                                    ListIterationNode *iterationNode2,
                                    int64_t n) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        ListIterationNode &node = iterationNode[tid];
        ListIterationNode &nextNode = iterationNode[node.next];

        ListIterationNode &writeNode = iterationNode2[tid];

        writeNode.distance = node.distance + nextNode.distance;
        writeNode.next = nextNode.next;
    }
}