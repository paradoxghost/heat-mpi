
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

int main() {
    const size_t bytes = 256ULL * 1024 * 1024;
    const int iterations = 30;

    void *a, *b;
    CHECK(cudaMalloc(&a, bytes));
    CHECK(cudaMalloc(&b, bytes));
    CHECK(cudaMemset(a, 7, bytes));
    CHECK(cudaMemset(b, 0, bytes));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < 5; ++i)
        CHECK(cudaMemcpy(b, a, bytes,
                         cudaMemcpyDeviceToDevice));

    CHECK(cudaDeviceSynchronize());

    for (int rep = 0; rep < 3; ++rep) {

        CHECK(cudaEventRecord(start));

        for (int i = 0; i < iterations; ++i)
            CHECK(cudaMemcpyAsync(
                b, a, bytes, cudaMemcpyDeviceToDevice
            ));

        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        double seconds = ms / 1000.0;
        double gbps = 2.0 * bytes * iterations
                      / seconds / 1e9;

        printf("rep=%d seconds=%.9f GBps=%.6f\n",
               rep + 1, seconds, gbps);
    }

    unsigned char value = 0;
    CHECK(cudaMemcpy(&value, b, 1, cudaMemcpyDeviceToHost));

    if (value != 7)
        return 2;

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(a));
    CHECK(cudaFree(b));
}
