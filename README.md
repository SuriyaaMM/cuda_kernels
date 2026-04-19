# CUDA Kernels


## Available Kernels

- Non-Competitive Kernels (no proper benchmarking) `non_competitive_kernels/`

| Kernel | Filename |
| :--- | :--- |
| **BFS** | `bfs.cu` |
| **Compaction** | `compact_kernel.cu` |
| **List Rank** | `listRankingKernel.cu` |
| **Merge Sorted Lists** | `mergeKernel.cu` |
| **Odd Even Sort** | `oddEvenSortKernel.cu` |
| **Prime Number Generator** | `primeNumberGenKernel.cu` |
| **Rooted Tree (Given Euler Tour)** | `rootedTreeKernel.cu` |
| **Root Tree (From CSR)** | `rootTreeKernels.cu` |
| **Vector Add** | `vectorAddition.cu` |
| **Vector Increment** | `vectorIncrement.cu` |
| **Vector Reduction** | `vectorReductionKernel.cu` |

- Competitive Kernels (proper benchmarking) `competitive_kernels/`

| Kernel | Filename |
| :--- | :--- |
| **Square Matrix Transpose** | `square_matrix_transpose_kernel.cu` |
| **Dot Product** | `dot_product_kernel.cu` |


| Kernel | Remarks |
| :--- | :--- |
| **Square Matrix Transpose** | within  `89.323014934%` bandwidth CUBLAS |
| **Dot Product** | `6.498194946%` faster than CUBLAS |