#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HEAT_ENABLE_CUDA
#include "heat_cuda.hpp"
#endif

struct Options {
    std::string problem, decomp = "serial", out;
    std::string halo = "blocking";
    std::string device = "cpu";
    int N = -1;
    double r = -1.0, T = -1.0;
    long long steps = 0;
    bool has_T = false, has_steps = false;
};

long long parse_int(const std::string& s) {
    std::size_t used = 0;
    long long v = std::stoll(s, &used);
    if (used != s.size()) throw std::runtime_error("Invalid integer: " + s);
    return v;
}

double parse_double(const std::string& s) {
    std::size_t used = 0;
    double v = std::stod(s, &used);
    if (used != s.size() || !std::isfinite(v))
        throw std::runtime_error("Invalid number: " + s);
    return v;
}

Options parse_args(int argc, char** argv) {
    Options o;

    for (int k = 1; k < argc; k += 2) {
        if (k + 1 >= argc)
            throw std::runtime_error("Missing value for " + std::string(argv[k]));

        std::string key = argv[k], value = argv[k + 1];

        if (key == "--case") o.problem = value;
        else if (key == "--N") {
            long long n = parse_int(value);
            if (n < 2 || n > std::numeric_limits<int>::max() - 1)
                throw std::runtime_error("N must be at least 2 and fit in int");
            o.N = static_cast<int>(n);
        }
        else if (key == "--r") o.r = parse_double(value);
        else if (key == "--T") {
            o.T = parse_double(value);
            o.has_T = true;
        }
        else if (key == "--steps") {
            o.steps = parse_int(value);
            o.has_steps = true;
        }
        else if (key == "--out") o.out = value;
        else if (key == "--decomp") o.decomp = value;
        else if (key == "--halo") o.halo = value;
        else if (key == "--device") o.device = value;
        else throw std::runtime_error("Unknown option: " + key);
    }

    if (o.problem != "1" && o.problem != "2" && o.problem != "V")
        throw std::runtime_error("--case must be 1, 2 or V");

    if (o.N < 2)
        throw std::runtime_error("--N must be at least 2");

    if (!(o.r > 0.0 && o.r <= 0.25))
        throw std::runtime_error("Unstable r: require 0 < r <= 0.25");

    if (o.has_T == o.has_steps)
        throw std::runtime_error("Specify exactly one of --T or --steps");

    if (o.has_T && o.T <= 0.0)
        throw std::runtime_error("--T must be positive");

    if (o.has_steps && o.steps <= 0)
        throw std::runtime_error("--steps must be positive");

    if (o.decomp != "serial" &&
        o.decomp != "strips" &&
        o.decomp != "blocks")
        throw std::runtime_error(
            "--decomp must be serial, strips or blocks"
        );

    if (o.halo != "blocking" && o.halo != "nonblocking" &&
        o.halo != "overlap")
        throw std::runtime_error("--halo must be blocking, nonblocking or overlap");

    if (o.decomp == "serial" && o.halo != "blocking")
        throw std::runtime_error("Nonblocking halo modes require strips or blocks");

    if (o.device != "cpu" && o.device != "gpu")
        throw std::runtime_error("--device must be cpu or gpu");

    if (o.device == "gpu" && o.decomp != "serial")
        throw std::runtime_error(
            "GPU currently supports serial decomposition only"
        );

#ifndef HEAT_ENABLE_CUDA
    if (o.device == "gpu")
        throw std::runtime_error("CUDA support not compiled");
#endif

    return o;
}

std::size_t idx(int i, int j, std::size_t width) {
    return static_cast<std::size_t>(j) * width + i;
}

void initialize(std::vector<double>& u, int N,
                const std::string& problem) {
    const std::size_t width = static_cast<std::size_t>(N) + 1;
    const double pi = std::acos(-1.0);
    const double h = 1.0 / N;

    for (int j = 0; j <= N; ++j) {
        for (int i = 0; i <= N; ++i) {
            double value = 0.0;

            if (problem == "1") {
                if (i == 0 || i == N || j == 0 || j == N)
                    value = 1.0;
            } else if (problem == "2") {
                // Top/bottom, including corners, are hot.
                if (j == 0 || j == N)
                    value = 1.0;
            } else {
                if (i > 0 && i < N && j > 0 && j < N)
                    value = std::sin(pi * i * h) *
                            std::sin(pi * j * h);
            }

            u[idx(i, j, width)] = value;
        }
    }
}

void write_field(const std::string& path,
                 const std::vector<double>& u) {
    static_assert(sizeof(double) == 8, "Requires 64-bit doubles");
    static_assert(std::numeric_limits<double>::is_iec559,
                  "Requires IEEE-754 doubles");

    const std::uint16_t check = 1;
    if (*reinterpret_cast<const unsigned char*>(&check) != 1)
        throw std::runtime_error("Little-endian machine required");

    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open output file");

    file.write(reinterpret_cast<const char*>(u.data()),
               static_cast<std::streamsize>(u.size() * sizeof(double)));

    if (!file) throw std::runtime_error("Failed to write output file");
}

#include "strips.hpp"
#include "blocks.hpp"

int main(int argc, char** argv) {
    try {
        Options o = parse_args(argc, argv);
        if (o.decomp == "strips") return run_strips(o);
        if (o.decomp == "blocks") return run_blocks(o);
        const std::size_t width = static_cast<std::size_t>(o.N) + 1;

        if (width > std::numeric_limits<std::size_t>::max() / width)
            throw std::runtime_error("Grid size overflow");

        const double h = 1.0 / o.N;
        const double max_dt = o.r * h * h;
        long long steps = o.steps;
        double dt = max_dt;

        if (o.has_T) {
            long double needed =
                std::ceil(static_cast<long double>(o.T) / max_dt);

            if (needed > std::numeric_limits<long long>::max())
                throw std::runtime_error("Too many time steps");

            steps = std::max(1LL, static_cast<long long>(needed));
            dt = o.T / static_cast<double>(steps);

            while (dt > max_dt) {
                if (steps == std::numeric_limits<long long>::max())
                    throw std::runtime_error("Too many time steps");
                ++steps;
                dt = o.T / static_cast<double>(steps);
            }
        }

        const double r = dt / (h * h);
        const double final_time =
            o.has_T ? o.T : static_cast<double>(steps) * dt;

        std::vector<double> current(width * width, 0.0);
        initialize(current, o.N, o.problem);

        double seconds = 0.0;

#ifdef HEAT_ENABLE_CUDA
        CudaTimings gpu_timing;

        if (o.device == "gpu") {
            gpu_timing = run_cuda(
                current, o.N, r, steps
            );
            seconds = gpu_timing.total;
        } else
#endif
        {
            // Copy only once, so both buffers preserve the fixed boundaries.
            std::vector<double> next = current;

            auto begin = std::chrono::steady_clock::now();

            for (long long step = 0; step < steps; ++step) {
                for (int j = 1; j < o.N; ++j) {
                    for (int i = 1; i < o.N; ++i) {
                        std::size_t k = idx(i, j, width);

                        const double neighbors =
                            current[k - 1] + current[k + 1] +
                            current[k - width] + current[k + width];

                        next[k] = (1.0 - 4.0 * r) * current[k]
                                  + r * neighbors;
                    }
                }

                current.swap(next);
            }

            auto end = std::chrono::steady_clock::now();
            seconds =
                std::chrono::duration<double>(end - begin).count();

        }

        double err_inf = 0.0;
        double err_sum = 0.0;

        if (o.problem == "V") {
            const double pi = std::acos(-1.0);
            const double decay = std::exp(-2.0 * pi * pi * final_time);

            for (int j = 0; j <= o.N; ++j) {
                for (int i = 0; i <= o.N; ++i) {
                    double exact =
                        std::sin(pi * i * h) *
                        std::sin(pi * j * h) * decay;

                    double error =
                        current[idx(i, j, width)] - exact;

                    err_inf = std::max(err_inf, std::abs(error));
                    err_sum += error * error;
                }
            }
        }

        if (!o.out.empty())
            write_field(o.out, current);

        std::cout << std::setprecision(12)
                  << "decomp=serial"
                  << " P=1"
                  << " case=" << o.problem
                  << " N=" << o.N
                  << " steps=" << steps
                  << " r=" << r
                  << " t_final=" << final_time
                  << " t_total=" << seconds
                  << " t_comp=" <<
#ifdef HEAT_ENABLE_CUDA
                     (o.device == "gpu" ?
                      gpu_timing.kernel : seconds)
#else
                     seconds
#endif
                  << " t_comm=0";

#ifdef HEAT_ENABLE_CUDA
        if (o.device == "gpu") {
            std::cout
                << " device=gpu"
                << " t_kernel=" << gpu_timing.kernel
                << " t_h2d=" << gpu_timing.h2d
                << " t_d2d=" << gpu_timing.d2d
                << " t_d2h=" << gpu_timing.d2h
                << " block_x=" << gpu_timing.block_x
                << " block_y=" << gpu_timing.block_y;
        }
#endif

        if (o.problem == "V")
            std::cout << " err_inf=" << err_inf
                      << " err_l2_h=" << h * std::sqrt(err_sum);

        std::cout << '\n';
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
