#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <bits/stdc++.h>

__global__ void listRankingKernel(int64_t *next, int64_t *next2,
                                  int64_t *distance, int64_t *distance2,
                                  int64_t n) {
    int64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        distance2[tid] = distance[tid] + distance[next[tid]];
        next2[tid] = next[next[tid]];
    }
}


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

__global__ void computeDirectionsKernel(const int64_t *edge_of_occ,
                                        const int64_t *next_occ,
                                        const int64_t *u, const int64_t *v,
                                        int64_t *from_occ, int64_t *to_occ,
                                        int64_t M) {
    int64_t occ = blockIdx.x * blockDim.x + threadIdx.x;
    if (occ >= M) return;
    int64_t e = edge_of_occ[occ];
    int64_t nxt = next_occ[occ];
    int64_t f = edge_of_occ[nxt];
    int64_t ue = u[e], ve = v[e];
    int64_t uf = u[f], vf = v[f];

    int64_t common;
    if (ue == uf || ue == vf)
        common = ue;
    else
        common = ve;

    to_occ[occ] = common;
    from_occ[occ] = (ue == common) ? ve : ue;
}

__global__ void findStartKernel(const int64_t *from_occ, int64_t root,
                                int64_t M, int64_t *start_occ) {
    int64_t occ = blockIdx.x * blockDim.x + threadIdx.x;
    if (occ >= M) return;
    if (from_occ[occ] == root) { atomicMin(start_occ, occ); }
}

__global__ void findPredecessorKernel(const int64_t *next_occ,
                                      int64_t start_occ, int64_t M,
                                      int64_t *pred_occ) {
    int64_t occ = blockIdx.x * blockDim.x + threadIdx.x;
    if (occ >= M) return;
    if (next_occ[occ] == start_occ) { atomicExch(pred_occ, occ); }
}

__global__ void prepareListRankingKernel(const int64_t *next_occ,
                                         int64_t pred_occ, int64_t M,
                                         int64_t *next_rank,
                                         int64_t *dist_rank) {
    int64_t occ = blockIdx.x * blockDim.x + threadIdx.x;
    if (occ >= M) return;
    next_rank[occ] = next_occ[occ];
    dist_rank[occ] = 1;
    if (occ == pred_occ) {
        next_rank[occ] = occ;
        dist_rank[occ] = 0;
    }
}

__global__ void buildEdgeMappingKernel(const int64_t *edge_of_occ, int64_t M,
                                       int64_t *edge_occ0, int64_t *edge_occ1,
                                       int64_t *edge_occ_count) {
    int64_t occ = blockIdx.x * blockDim.x + threadIdx.x;
    if (occ >= M) return;
    int64_t e = edge_of_occ[occ];
    int64_t slot = atomicAdd(&edge_occ_count[e], 1);
    if (slot == 0) {
        edge_occ0[e] = occ;
    } else if (slot == 1) {
        edge_occ1[e] = occ;
    }
}

__global__ void computeParentKernel(const int64_t *ranked_dist,
                                    const int64_t *from_occ,
                                    const int64_t *to_occ,
                                    const int64_t *edge_occ0,
                                    const int64_t *edge_occ1, int64_t E,
                                    int64_t V, int64_t root, int64_t *parent) {
    int64_t e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;

    int64_t i = edge_occ0[e];
    int64_t j = edge_occ1[e];
    int64_t early = (ranked_dist[i] > ranked_dist[j]) ? i : j;
    int64_t child = to_occ[early];
    int64_t par = from_occ[early];
    if (child != root) { parent[child] = par; }
}

std::vector<int64_t> rootedTreeFromEulerTour(
    const std::vector<int64_t> &edge_of_occ,
    const std::vector<int64_t> &next_occ, const std::vector<int64_t> &u,
    const std::vector<int64_t> &v, int64_t root, int64_t V) {
    int64_t M = edge_of_occ.size();
    int64_t E = u.size();
    if (M == 0) {
        std::vector<int64_t> parent(V, -1);
        parent[root] = root;
        return parent;
    }

    int64_t *d_edge_of_occ, *d_next_occ, *d_u, *d_v;
    int64_t *d_from_occ, *d_to_occ;
    int64_t *d_start_occ, *d_pred_occ;
    int64_t *d_next_rank, *d_dist_rank, *d_next_rank2, *d_dist_rank2;
    int64_t *d_edge_occ0, *d_edge_occ1, *d_edge_occ_count;
    int64_t *d_parent;

    cudaMalloc(&d_edge_of_occ, sizeof(int64_t) * M);
    cudaMalloc(&d_next_occ, sizeof(int64_t) * M);
    cudaMalloc(&d_u, sizeof(int64_t) * E);
    cudaMalloc(&d_v, sizeof(int64_t) * E);
    cudaMalloc(&d_from_occ, sizeof(int64_t) * M);
    cudaMalloc(&d_to_occ, sizeof(int64_t) * M);
    cudaMalloc(&d_start_occ, sizeof(int64_t));
    cudaMalloc(&d_pred_occ, sizeof(int64_t));
    cudaMalloc(&d_next_rank, sizeof(int64_t) * M);
    cudaMalloc(&d_dist_rank, sizeof(int64_t) * M);
    cudaMalloc(&d_next_rank2, sizeof(int64_t) * M);
    cudaMalloc(&d_dist_rank2, sizeof(int64_t) * M);
    cudaMalloc(&d_edge_occ0, sizeof(int64_t) * E);
    cudaMalloc(&d_edge_occ1, sizeof(int64_t) * E);
    cudaMalloc(&d_edge_occ_count, sizeof(int64_t) * E);
    cudaMalloc(&d_parent, sizeof(int64_t) * V);

    cudaMemcpy(d_edge_of_occ, edge_of_occ.data(), sizeof(int64_t) * M,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_next_occ, next_occ.data(), sizeof(int64_t) * M,
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, u.data(), sizeof(int64_t) * E, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v.data(), sizeof(int64_t) * E, cudaMemcpyHostToDevice);

    dim3 grid((M + 255) / 256, 1);
    dim3 block(256, 1);
    computeDirectionsKernel<<<grid, block>>>(d_edge_of_occ, d_next_occ, d_u,
                                             d_v, d_from_occ, d_to_occ, M);
    cudaDeviceSynchronize();

    int64_t start_init = M;
    cudaMemcpy(d_start_occ, &start_init, sizeof(int64_t),
               cudaMemcpyHostToDevice);
    findStartKernel<<<grid, block>>>(d_from_occ, root, M, d_start_occ);
    cudaDeviceSynchronize();
    int64_t start_occ;
    cudaMemcpy(&start_occ, d_start_occ, sizeof(int64_t),
               cudaMemcpyDeviceToHost);

    int64_t pred_init = -1;
    cudaMemcpy(d_pred_occ, &pred_init, sizeof(int64_t), cudaMemcpyHostToDevice);
    findPredecessorKernel<<<grid, block>>>(d_next_occ, start_occ, M,
                                           d_pred_occ);
    cudaDeviceSynchronize();
    int64_t pred_occ;
    cudaMemcpy(&pred_occ, d_pred_occ, sizeof(int64_t), cudaMemcpyDeviceToHost);

    prepareListRankingKernel<<<grid, block>>>(d_next_occ, pred_occ, M,
                                              d_next_rank, d_dist_rank);
    cudaDeviceSynchronize();

    cudaMemcpy(d_next_rank2, d_next_rank, sizeof(int64_t) * M,
               cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_dist_rank2, d_dist_rank, sizeof(int64_t) * M,
               cudaMemcpyDeviceToDevice);

    int64_t nIter = (int64_t)std::ceil(std::log2(M));
    for (int64_t i = 0; i < nIter; ++i) {
        listRankingKernel<<<grid, block>>>(d_next_rank, d_next_rank2,
                                           d_dist_rank, d_dist_rank2, M);
        cudaDeviceSynchronize();
        std::swap(d_next_rank, d_next_rank2);
        std::swap(d_dist_rank, d_dist_rank2);
    }

    cudaMemset(d_edge_occ_count, 0, sizeof(int64_t) * E);
    buildEdgeMappingKernel<<<grid, block>>>(d_edge_of_occ, M, d_edge_occ0,
                                            d_edge_occ1, d_edge_occ_count);
    cudaDeviceSynchronize();

    std::vector<int64_t> parent(V, -1);
    cudaMemcpy(d_parent, parent.data(), sizeof(int64_t) * V,
               cudaMemcpyHostToDevice);
    computeParentKernel<<<(E + 255) / 256, 256>>>(d_dist_rank, d_from_occ,
                                                  d_to_occ, d_edge_occ0,
                                                  d_edge_occ1, E, V, root,
                                                  d_parent);
    cudaDeviceSynchronize();

    parent[root] = root;
    cudaMemcpy(parent.data(), d_parent, sizeof(int64_t) * V,
               cudaMemcpyDeviceToHost);

    cudaFree(d_edge_of_occ);
    cudaFree(d_next_occ);
    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_from_occ);
    cudaFree(d_to_occ);
    cudaFree(d_start_occ);
    cudaFree(d_pred_occ);
    cudaFree(d_next_rank);
    cudaFree(d_dist_rank);
    cudaFree(d_next_rank2);
    cudaFree(d_dist_rank2);
    cudaFree(d_edge_occ0);
    cudaFree(d_edge_occ1);
    cudaFree(d_edge_occ_count);
    cudaFree(d_parent);

    return parent;
}

int main(int, char **) {

    int64_t n = 75;
    std::vector<int64_t> next(n, 0);
    for (int64_t i = 0; i < n; ++i) { next[i] = i + 1; }
    next[n - 1] = n - 1;
    std::vector<int64_t> distance(n, 1);
    distance[n - 1] = 0;

    std::vector<int64_t> rankedDistance = listRanking(next, distance);


    std::cout << "First 10 ranked distances (original): ";
    for (int i = 0; i < 10 && i < n; ++i) std::cout << rankedDistance[i] << " ";
    std::cout << std::endl;

    std::cout << "\n--- Euler tour parent computation ---\n";

    int64_t V = 4;
    int64_t E = 3;
    int64_t M = 6;
    std::vector<int64_t> u = {0, 1, 1};
    std::vector<int64_t> v = {1, 2, 3};
    std::vector<int64_t> edge_of_occ = {0, 1, 1, 2, 2, 0};
    std::vector<int64_t> next_occ = {1, 2, 3, 4, 5, 0};

    int64_t root = 0;

    std::vector<int64_t> parent =
        rootedTreeFromEulerTour(edge_of_occ, next_occ, u, v, root, V);

    std::cout << "Computed parent array:\n";
    for (int64_t i = 0; i < V; ++i) {
        std::cout << "parent[" << i << "] = " << parent[i] << "\n";
    }

    return 0;
}