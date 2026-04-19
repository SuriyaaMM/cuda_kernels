#include <bits/stdc++.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>

struct edge_t {
    int32_t u;
    int32_t v;

    __host__ __device__ edge_t() : u(0), v(0) {}
    __host__ __device__ edge_t(int32_t u, int32_t v) : u(u), v(v) {}
};

struct edge_t_comparator {
    __host__ __device__ bool operator()(const edge_t &a,
                                        const edge_t &b) const {
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    }
};


__global__ void constructTourArray(edge_t *edge_stream, edge_t *tour,
                                   int32_t n_edges);
__global__ void constructTwinArray(int32_t *twin, int32_t n_edges);
__global__ void constructFirstArray(edge_t *tour, int32_t *first,
                                    int32_t n_tour);
__global__ void constructNextArray(edge_t *tour, int32_t *first, int32_t *next,
                                   int32_t n_tour);
__global__ void constructSuccessorArray(int32_t *twin, int32_t *next,
                                        int32_t *successor, int32_t n_tour);
__global__ void breakSuccessorLink(int32_t *first, int32_t *successor,
                                   int32_t *dev_distance_1,
                                   int32_t *dev_distance_2, int32_t root,
                                   int32_t n_tour);
__global__ void listRankingKernel(int32_t *next, int32_t *next2,
                                  int32_t *distance, int32_t *distance2,
                                  int32_t n);
__global__ void rankKernel(int32_t *distance, int32_t *twin, edge_t *tour,
                           int32_t *parent, int32_t n_tour);

void root_tree_backend_euler_tour(
    std::vector<edge_t> &edges, std::vector<edge_t> &tour,
    std::vector<int32_t> &twin, std::vector<int32_t> &first,
    std::vector<int32_t> &next, std::vector<int32_t> &successor,
    std::vector<int32_t> &parent, int32_t root, int32_t n_vertices) {

    int32_t n_edges = (int32_t)edges.size();
    int32_t n_tour = 2 * n_edges;

    edge_t *dev_edge_stream;
    edge_t *dev_tour;
    int32_t *dev_twin, *dev_first, *dev_next, *dev_successor, *dev_successor_2,
        *dev_distance_1, *dev_distance_2, *dev_parent;

    cudaMalloc(&dev_edge_stream, n_edges * sizeof(edge_t));
    cudaMalloc(&dev_tour, n_tour * sizeof(edge_t));
    cudaMalloc(&dev_twin, n_tour * sizeof(int32_t));
    cudaMalloc(&dev_first, n_vertices * sizeof(int32_t));
    cudaMalloc(&dev_next, n_tour * sizeof(int32_t));
    cudaMalloc(&dev_successor, n_tour * sizeof(int32_t));
    cudaMalloc(&dev_successor_2, n_tour * sizeof(int32_t));
    cudaMalloc(&dev_distance_1, n_tour * sizeof(int32_t));
    cudaMalloc(&dev_distance_2, n_tour * sizeof(int32_t));
    cudaMalloc(&dev_parent, n_vertices * sizeof(int32_t));

    thrust::fill(thrust::device, dev_distance_1, dev_distance_1 + n_tour, 1);
    thrust::fill(thrust::device, dev_distance_2, dev_distance_2 + n_tour, 1);
    thrust::fill(thrust::device, dev_first, dev_first + n_vertices, 0);
    thrust::fill(thrust::device, dev_parent, dev_parent + n_vertices, -1);

    cudaMemcpy(dev_edge_stream, edges.data(), n_edges * sizeof(edge_t),
               cudaMemcpyHostToDevice);

    dim3 blockDim(1024);
    dim3 gridDim((n_edges + blockDim.x - 1) / blockDim.x);

    dim3 blockDimTour(1024);
    dim3 gridDimTour((n_tour + blockDim.x - 1) / blockDim.x);

    void *args[] = {&dev_edge_stream, &dev_tour, &n_edges};
    void *args2[] = {&dev_twin, &n_edges};
    void *args3[] = {&dev_tour, &dev_first, &n_tour};
    void *args4[] = {&dev_tour, &dev_first, &dev_next, &n_tour};
    void *args5[] = {&dev_twin, &dev_next, &dev_successor, &n_tour};
    void *args6[] = {&dev_successor, &dev_successor_2, &dev_distance_1,
                     &dev_distance_2, &n_tour};
    void *args7[] = {&dev_distance_1, &dev_twin, &dev_tour, &dev_parent,
                     &n_tour};
    void *args8[] = {&dev_first,      &dev_successor, &dev_distance_1,
                     &dev_distance_2, &root,          &n_tour};

    cudaEvent_t timer_begin, timer_end;

    cudaEventCreate(&timer_begin);
    cudaEventCreate(&timer_end);

    cudaEventRecord(timer_begin);

    // =----- construct the tour array -----=
    cudaLaunchKernel(constructTourArray, gridDim, blockDim, args, 0, 0);
    cudaDeviceSynchronize();

    // =----- construct the twin array -----=
    cudaLaunchKernel(constructTwinArray, gridDim, blockDim, args2, 0, 0);
    cudaDeviceSynchronize();

    // =----- sort the tour array by u and then v -----=
    thrust::stable_sort(thrust::device, dev_tour, dev_tour + n_tour,
                        edge_t_comparator());

    // =----- sort the twin array by the values in tour array -----=
    thrust::stable_sort_by_key(thrust::device, dev_tour, dev_tour + n_tour,
                               dev_twin, edge_t_comparator());

    // =----- construct the first array by checking the boundary -----=
    cudaLaunchKernel(constructFirstArray, gridDimTour, blockDimTour, args3, 0,
                     0);
    cudaDeviceSynchronize();


    // =----- construct the next array by circularly choosing the next edge -----=
    cudaLaunchKernel(constructNextArray, gridDimTour, blockDimTour, args4, 0,
                     0);
    cudaDeviceSynchronize();

    // =----- construct the sucessor array by successor[i] = next[twin[i]] -----=
    cudaLaunchKernel(constructSuccessorArray, gridDimTour, blockDimTour, args5,
                     0, 0);
    cudaDeviceSynchronize();

    // =----- break at the place where first[root] == 0 -----=
    cudaLaunchKernel(breakSuccessorLink, gridDimTour, blockDimTour, args8, 0,
                     0);
    cudaDeviceSynchronize();

    // =----- copy the successor array into successor 2 for list ranking -----=
    cudaMemcpy(dev_successor_2, dev_successor, n_tour * sizeof(int32_t),
               cudaMemcpyDeviceToDevice);

    // =----- list ranking -----=
    int64_t n_iterations = (int64_t)std::ceil(std::log2(n_tour));
    for (int64_t i = 0; i < n_iterations; ++i) {
        cudaLaunchKernel(listRankingKernel, gridDimTour, blockDimTour, args6, 0,
                         0);
        cudaStreamSynchronize(0);

        std::swap(dev_distance_1, dev_distance_2);
        std::swap(dev_successor, dev_successor_2);
    }

    // =----- rooting -----=
    cudaLaunchKernel(rankKernel, gridDimTour, blockDimTour, args7, 0, 0);
    cudaDeviceSynchronize();


    cudaEventRecord(timer_end);
    cudaEventSynchronize(timer_end);

    float elapsed_time = 0;
    cudaEventElapsedTime(&elapsed_time, timer_begin, timer_end);
    std::cout << "elapsed time: " << elapsed_time << "ms" << std::endl;


    cudaMemcpy(twin.data(), dev_twin, n_tour * sizeof(int32_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(tour.data(), dev_tour, n_tour * sizeof(edge_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(first.data(), dev_first, n_vertices * sizeof(int32_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(next.data(), dev_next, n_tour * sizeof(int32_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(successor.data(), dev_successor, n_tour * sizeof(int32_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(parent.data(), dev_parent, n_vertices * sizeof(int32_t),
               cudaMemcpyDeviceToHost);

    cudaFree(dev_edge_stream);
    cudaFree(dev_tour);
    cudaFree(dev_twin);
    cudaFree(dev_first);
    cudaFree(dev_next);
    cudaFree(dev_successor);
    cudaFree(dev_successor_2);
    cudaFree(dev_distance_1);
    cudaFree(dev_distance_2);
    cudaFree(dev_parent);
}

int main(int, char **) {

    int32_t n_edges = 3;
    int32_t n_vertices = 4;
    int32_t n_tour = 2 * n_edges;
    int32_t root = 2;

    std::vector<edge_t> edges = {{1, 2}, {0, 1}, {2, 3}};
    std::vector<edge_t> tour(n_tour, {0, 0});
    std::vector<int32_t> twin(n_tour, 0), first(n_vertices, 0), next(n_tour, 0),
        successor(n_tour, 0), parent(n_vertices, 0);

    root_tree_backend_euler_tour(edges, tour, twin, first, next, successor,
                                 parent, root, n_vertices);

    std::cout << "tour array \n{ ";
    for (const auto &[u, v] : tour) {
        std::cout << "(" << u << ", " << v << ") ";
    }
    std::cout << "}\n";

    std::cout << "twin array \n{ ";
    for (const auto i : twin) { std::cout << i << " "; }
    std::cout << "}\n";

    std::cout << "first array \n{ ";
    for (const auto i : first) { std::cout << i << " "; }
    std::cout << "}\n";

    std::cout << "next array \n{ ";
    for (const auto i : next) { std::cout << i << " "; }
    std::cout << "}\n";

    std::cout << "parent array \n{ ";
    for (const auto i : parent) { std::cout << i << " "; }
    std::cout << "}\n";

    return 0;
}