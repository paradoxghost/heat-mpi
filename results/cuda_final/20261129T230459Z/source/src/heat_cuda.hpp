#pragma once

#include <vector>

struct CudaTimings {
    int block_x = 16;
    int block_y = 16;
    double h2d = 0.0;
    double d2d = 0.0;
    double kernel = 0.0;
    double d2h = 0.0;
    double total = 0.0;
};

CudaTimings run_cuda(
    std::vector<double>& current,
    int N,
    double r,
    long long steps
);
