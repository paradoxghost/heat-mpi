#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

__global__ void benchmark(double* out, int iterations) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    double a[8];

    #pragma unroll
    for (int j = 0; j < 8; ++j)
        a[j] = 1.0 + id * 1e-8 + j * 0.01;

    #pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            a[j] = __fma_rn(
                a[j], 0.9999999, 0.000001 * (j + 1)
            );
    }

    double sum = 0;

    #pragma unroll
    for (int j = 0; j < 8; ++j)
        sum += a[j];

    out[id] = sum;
}

int main() {
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    const int blocks = prop.multiProcessorCount * 32;
    const int threads = 256;
    const int iterations = 1024;

    double* out;
    CHECK(cudaMalloc(&out,
        size_t(blocks) * threads * sizeof(double)));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    benchmark<<<blocks, threads>>>(out, iterations);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    printf("rep,seconds,GFLOPS\n");

    for (int rep = 1; rep <= 3; ++rep) {
        CHECK(cudaEventRecord(start));

        benchmark<<<blocks, threads>>>(out, iterations);
        CHECK(cudaGetLastError());

        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        double flops =
            double(blocks) * threads * iterations * 8 * 2;

        printf("%d,%.9f,%.6f\n",
               rep, ms / 1000.0, flops / (ms / 1000.0) / 1e9);
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(out));
}
