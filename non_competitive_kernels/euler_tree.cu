#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <vector>
#include <iostream>


__global__ void assignParentFromVertexTourKernel(const int64_t *vertexTour,
                                                 int64_t *parent, int *visited,
                                                 int64_t tourLength,
                                                 int64_t root) {
    int64_t pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= tourLength) return;

    int64_t v = vertexTour[pos];
    if (atomicCAS(&visited[v], 0, 1) == 0) {
        if (v == root) {
            parent[v] = -1;
        } else if (pos > 0) {
            parent[v] = vertexTour[pos - 1];
        }
    }
}


int main() {
    int64_t numVertices = 5;
    int64_t numEdges = 4;
    int64_t root = 0;

    std::vector<int64_t> mapping1 = {0, 0, 1, 1};
    std::vector<int64_t> mapping2 = {1, 2, 3, 4};
    std::vector<int64_t> tourEdgeSequence = {0, 2, 2, 3, 3, 0, 1, 1};
    int64_t tourLength = tourEdgeSequence.size();

    std::vector<int64_t> vertexTour;
    vertexTour.reserve(tourLength + 1);

    int64_t current = root;
    vertexTour.push_back(current);

    for (int64_t pos = 0; pos < tourLength; ++pos) {
        int64_t edge = tourEdgeSequence[pos];
        int64_t v1 = mapping1[edge], v2 = mapping2[edge];
        int64_t next = (v1 == current) ? v2 : v1;
        vertexTour.push_back(next);
        current = next;
    }

    printf("Vertex tour: ");
    for (auto v : vertexTour) printf("%ld ", v);
    printf("\n\n");


    std::vector<int64_t> parent(numVertices, -2);
    int64_t *d_vertexTour, *d_parent;
    int *d_visited;

    cudaMalloc(&d_vertexTour, sizeof(int64_t) * vertexTour.size());
    cudaMalloc(&d_parent, sizeof(int64_t) * numVertices);
    cudaMalloc(&d_visited, sizeof(int) * numVertices);


    cudaMemcpy(d_vertexTour, vertexTour.data(),
               sizeof(int64_t) * vertexTour.size(), cudaMemcpyHostToDevice);


    std::vector<int> h_visited(numVertices, 0);
    cudaMemcpy(d_parent, parent.data(), sizeof(int64_t) * numVertices,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_visited, h_visited.data(), sizeof(int) * numVertices,
               cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (vertexTour.size() + threads - 1) / threads;
    assignParentFromVertexTourKernel<<<blocks, threads>>>(d_vertexTour,
                                                          d_parent, d_visited,
                                                          vertexTour.size(),
                                                          root);

    cudaDeviceSynchronize();
    cudaMemcpy(parent.data(), d_parent, sizeof(int64_t) * numVertices,
               cudaMemcpyDeviceToHost);

    printf("Results:\n");
    printf("Vertex\tParent\n");
    printf("------\t------\n");
    for (int64_t v = 0; v < numVertices; ++v) {
        printf("%ld\t%ld%s\n", v, parent[v],
               (parent[v] == -1 ? " (root)" : ""));
    }

    printf("\nVerification:\n");
    bool correct = true;
    std::vector<int64_t> expected = {-1, 0, 0, 1, 1};
    for (int64_t v = 0; v < numVertices; ++v) {
        if (parent[v] != expected[v]) {
            printf("ERROR: Parent[%ld] = %ld, expected %ld\n", v, parent[v],
                   expected[v]);
            correct = false;
        }
    }

    cudaFree(d_vertexTour);
    cudaFree(d_parent);
    cudaFree(d_visited);
    return 0;
}