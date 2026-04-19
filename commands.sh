g++ -c Lab2/dot_product_bench.cpp -o host.o -I/usr/local/cuda/include &&
nvcc -O3 -c Lab2/dot_product_kernel.cu -o kernel.o -arch=sm_86 &&
nvcc -O3 -o dp host.o kernel.o -arch=sm_86 -lcublas 