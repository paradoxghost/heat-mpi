#include "heat_cuda.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(status)
        );
    }
}

#define CUDA_CHECK(call) check_cuda((call), #call)

struct DeviceBuffer {
    double* ptr = nullptr;

    explicit DeviceBuffer(std::size_t bytes) {
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&ptr), bytes
        ));
    }

    ~DeviceBuffer() {
        if (ptr) {
            auto status = cudaFree(ptr);
            if (status != cudaSuccess)
                std::fprintf(stderr, "cudaFree: %s\n",
                             cudaGetErrorString(status));
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct Event {
    cudaEvent_t event{};

    Event() {
        CUDA_CHECK(cudaEventCreate(&event));
    }

    ~Event() {
        auto status = cudaEventDestroy(event);
        if (status != cudaSuccess)
            std::fprintf(stderr, "cudaEventDestroy: %s\n",
                         cudaGetErrorString(status));
    }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(
        Clock::now() - start
    ).count();
}


__global__ void heat_step_shared(
    const double* current,
    double* next,
    int N,
    std::size_t width,
    double r
) {
    extern __shared__ double tile[];

    const int bx = blockDim.x;
    const int by = blockDim.y;
    const int pitch = bx + 2;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int base_x = blockIdx.x * bx;
    const int base_y = blockIdx.y * by;

    const int tid = ty * bx + tx;
    const int count = bx * by;
    const int tile_size = (bx + 2) * (by + 2);

    // Cooperatively load the tile and its halo.
    for (int p = tid; p < tile_size; p += count) {
        const int gx = base_x + p % pitch;
        const int gy = base_y + p / pitch;

        tile[p] = (gx <= N && gy <= N)
            ? current[static_cast<std::size_t>(gy) * width + gx]
            : 0.0;
    }

    __syncthreads();

    const int i = base_x + tx + 1;
    const int j = base_y + ty + 1;

    // Return only after synchronization.
    if (i >= N || j >= N)
        return;

    const int s = (ty + 1) * pitch + tx + 1;
    const std::size_t k =
        static_cast<std::size_t>(j) * width + i;

    const double neighbors =
        tile[s - 1] +
        tile[s + 1] +
        tile[s - pitch] +
        tile[s + pitch];

    next[k] =
        (1.0 - 4.0 * r) * tile[s] +
        r * neighbors;
}

__global__ void heat_step(
    const double* current,
    double* next,
    int N,
    std::size_t width,
    double r
) {
    const int i =
        blockIdx.x * blockDim.x + threadIdx.x + 1;

    const int j =
        blockIdx.y * blockDim.y + threadIdx.y + 1;

    if (i >= N || j >= N)
        return;

    const std::size_t k =
        static_cast<std::size_t>(j) * width + i;

    const double neighbors =
        current[k - 1] +
        current[k + 1] +
        current[k - width] +
        current[k + width];

    next[k] =
        (1.0 - 4.0 * r) * current[k] +
        r * neighbors;
}

} // namespace

CudaTimings run_cuda(
    std::vector<double>& current,
    int N,
    double r,
    long long steps
) {
    CUDA_CHECK(cudaSetDevice(0));

    const std::size_t width =
        static_cast<std::size_t>(N) + 1;

    if (current.size() >
        std::numeric_limits<std::size_t>::max()
        / sizeof(double))
        throw std::runtime_error("CUDA grid size overflow");

    const std::size_t bytes =
        current.size() * sizeof(double);

    DeviceBuffer first(bytes);
    DeviceBuffer second(bytes);

    Event kernel_start;
    Event kernel_stop;

    CudaTimings timing;

    double* d_current = first.ptr;
    double* d_next = second.ptr;

    dim3 block(16, 16);

    if (const char* value =
            std::getenv("HEAT_CUDA_BLOCK")) {

        const std::string shape(value);

        if (shape == "8x8")
            block = dim3(8, 8);
        else if (shape == "16x8")
            block = dim3(16, 8);
        else if (shape == "16x16")
            block = dim3(16, 16);
        else if (shape == "32x8")
            block = dim3(32, 8);
        else if (shape == "32x16")
            block = dim3(32, 16);
        else if (shape == "32x32")
            block = dim3(32, 32);
        else
            throw std::runtime_error(
                "Invalid HEAT_CUDA_BLOCK: " + shape
            );
    }

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(
        &properties, 0
    ));

    if (block.x * block.y >
            static_cast<unsigned>(
                properties.maxThreadsPerBlock)
        || block.x >
            static_cast<unsigned>(
                properties.maxThreadsDim[0])
        || block.y >
            static_cast<unsigned>(
                properties.maxThreadsDim[1])) {

        throw std::runtime_error(
            "Unsupported CUDA block dimensions"
        );
    }

    timing.block_x = block.x;
    timing.block_y = block.y;

    const dim3 grid(
        (N - 1 + block.x - 1) / block.x,
        (N - 1 + block.y - 1) / block.y
    );

    auto total_start = Clock::now();

    // Transfer initial field once to GPU.
    auto start = Clock::now();

    CUDA_CHECK(cudaMemcpy(
        d_current,
        current.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    timing.h2d = elapsed(start);

    // Initialize second buffer, including fixed boundaries.
    start = Clock::now();

    CUDA_CHECK(cudaMemcpy(
        d_next,
        d_current,
        bytes,
        cudaMemcpyDeviceToDevice
    ));

    CUDA_CHECK(cudaDeviceSynchronize());

    timing.d2d = elapsed(start);

    CUDA_CHECK(cudaEventRecord(kernel_start.event));

    for (long long step = 0; step < steps; ++step) {
        heat_step_shared<<<grid, block, (block.x + 2) * (block.y + 2) * sizeof(double)>>>(
            d_current, d_next, N, width, r
        );

        CUDA_CHECK(cudaGetLastError());

        std::swap(d_current, d_next);
    }

    CUDA_CHECK(cudaEventRecord(kernel_stop.event));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop.event));

    float milliseconds = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &milliseconds,
        kernel_start.event,
        kernel_stop.event
    ));

    timing.kernel =
        static_cast<double>(milliseconds) / 1000.0;

    // Retrieve the final field only.
    start = Clock::now();

    CUDA_CHECK(cudaMemcpy(
        current.data(),
        d_current,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    timing.d2h = elapsed(start);
    timing.total = elapsed(total_start);

    return timing;
}
