#pragma once

#include <mpi.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

// Options, initialize(), and write_field() are defined
// in heat.cpp before this header is included.

inline int run_strips(const Options& o) {
    MPI_Init(nullptr, nullptr);

    int rank = 0, P = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    const int N = o.N;

    if (P > N - 1) {
        if (rank == 0)
            std::cerr << "Error: More ranks than interior rows\n";
        MPI_Finalize();
        return 1;
    }

    const int width = N + 1;
    const double h = 1.0 / N;
    const double max_dt = o.r * h * h;

    // Match the serial solver's time-step selection.
    long long steps = o.steps;
    double dt = max_dt;

    if (o.has_T) {
        long double needed =
            std::ceil(static_cast<long double>(o.T) / max_dt);

        if (needed > std::numeric_limits<long long>::max()) {
            if (rank == 0)
                std::cerr << "Error: Too many steps\n";
            MPI_Finalize();
            return 1;
        }

        steps = std::max(1LL, static_cast<long long>(needed));
        dt = o.T / static_cast<double>(steps);

        while (dt > max_dt) {
            if (steps == std::numeric_limits<long long>::max()) {
                MPI_Finalize();
                return 1;
            }
            ++steps;
            dt = o.T / static_cast<double>(steps);
        }
    }

    const double r = dt / (h * h);
    const double final_time =
        o.has_T ? o.T : static_cast<double>(steps) * dt;

    // Decompose N-1 interior rows.
    // Lower ranks receive any extra rows.
    const int base = (N - 1) / P;
    const int remainder = (N - 1) % P;

    const int local_rows =
        base + (rank < remainder ? 1 : 0);

    const int first_global_row =
        1 + rank * base + std::min(rank, remainder);

    auto index = [width](int i, int j) -> std::size_t {
        return static_cast<std::size_t>(j) * width + i;
    };

    // Two additional rows are reserved for ghost cells.
    const std::size_t local_size =
        static_cast<std::size_t>(local_rows + 2) * width;

    std::vector<double> current(local_size, 0.0);
    std::vector<double> next(local_size, 0.0);

    const double pi = std::acos(-1.0);

    // Initialize each rank's owned rows.
    for (int j = 1; j <= local_rows; ++j) {
        int global_j = first_global_row + j - 1;

        for (int i = 0; i <= N; ++i) {
            double value = 0.0;

            if (o.problem == "1") {
                if (i == 0 || i == N)
                    value = 1.0;
            } else if (o.problem == "V") {
                if (i > 0 && i < N) {
                    value = std::sin(pi * i * h) *
                            std::sin(pi * global_j * h);
                }
            }

            current[index(i, j)] = value;
        }
    }

    // Set external physical boundary rows.
    // For Cases 1 and 2, top and bottom are hot.
    if (o.problem == "1" || o.problem == "2") {
        if (rank == 0) {
            std::fill(current.begin(),
                      current.begin() + width, 1.0);
        }

        if (rank == P - 1) {
            std::fill(
                current.begin() + index(0, local_rows + 1),
                current.end(), 1.0
            );
        }
    }

    // Both time levels retain fixed boundaries.
    next = current;

    const int below =
        rank == 0 ? MPI_PROC_NULL : rank - 1;
    const int above =
        rank == P - 1 ? MPI_PROC_NULL : rank + 1;

    double local_comm = 0.0;
    double local_comp = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    if (o.halo == "blocking") {
        for (long long step = 0; step < steps; ++step) {

            double t0 = MPI_Wtime();

            // Exchange 1:
            // Send top owned row upward;
            // receive the bottom ghost row.
            MPI_Sendrecv(
                current.data() + index(0, local_rows),
                width, MPI_DOUBLE, above, 10,
                current.data() + index(0, 0),
                width, MPI_DOUBLE, below, 10,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );

            // Exchange 2:
            // Send bottom owned row downward;
            // receive the top ghost row.
            MPI_Sendrecv(
                current.data() + index(0, 1),
                width, MPI_DOUBLE, below, 11,
                current.data() + index(0, local_rows + 1),
                width, MPI_DOUBLE, above, 11,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );

            local_comm += MPI_Wtime() - t0;

            // Calculate only locally owned interior nodes.
            t0 = MPI_Wtime();

            for (int j = 1; j <= local_rows; ++j) {
                for (int i = 1; i < N; ++i) {
                    std::size_t k = index(i, j);

                    // Same arithmetic order as serial solver.
                    const double neighbors =
                        current[k - 1] + current[k + 1] +
                        current[k - width] + current[k + width];

                    next[k] =
                        (1.0 - 4.0 * r) * current[k]
                        + r * neighbors;
                }
            }

            local_comp += MPI_Wtime() - t0;
            current.swap(next);
        }
    } else {
        const bool overlap = o.halo == "overlap";
        auto update_rows = [&](int first, int last) {
            for (int j = first; j <= last; ++j) {
                for (int i = 1; i < N; ++i) {
                    const std::size_t k = index(i, j);
                    const double neighbors =
                        current[k - 1] + current[k + 1] +
                        current[k - width] + current[k + width];
                    next[k] = (1.0 - 4.0 * r) * current[k]
                              + r * neighbors;
                }
            }
        };

        for (long long step = 0; step < steps; ++step) {
            MPI_Request requests[4];
            double t0 = MPI_Wtime();

            // Post receives first, then sends, with the original tags.
            MPI_Irecv(current.data() + index(0, 0), width, MPI_DOUBLE,
                      below, 10, MPI_COMM_WORLD, &requests[0]);
            MPI_Irecv(current.data() + index(0, local_rows + 1), width,
                      MPI_DOUBLE, above, 11, MPI_COMM_WORLD, &requests[1]);
            MPI_Isend(current.data() + index(0, local_rows), width,
                      MPI_DOUBLE, above, 10, MPI_COMM_WORLD, &requests[2]);
            MPI_Isend(current.data() + index(0, 1), width, MPI_DOUBLE,
                      below, 11, MPI_COMM_WORLD, &requests[3]);
            local_comm += MPI_Wtime() - t0;

            if (overlap) {
                t0 = MPI_Wtime();
                // No reads from receive buffers; write only into next.
                update_rows(2, local_rows - 1);
                local_comp += MPI_Wtime() - t0;
            }

            t0 = MPI_Wtime();
            MPI_Waitall(4, requests, MPI_STATUSES_IGNORE);
            local_comm += MPI_Wtime() - t0;

            t0 = MPI_Wtime();
            if (overlap) {
                update_rows(1, 1);
                if (local_rows > 1)
                    update_rows(local_rows, local_rows);
            } else {
                update_rows(1, local_rows);
            }
            local_comp += MPI_Wtime() - t0;
            current.swap(next);
        }
    }

    double local_total = MPI_Wtime() - start;

    // Report the maximum time across ranks.
    double max_total = 0.0;
    double max_comp = 0.0;
    double max_comm = 0.0;

    MPI_Reduce(&local_total, &max_total, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_comp, &max_comp, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_comm, &max_comm, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    // Identify the rank with the maximum total runtime.
    struct {
        double time;
        int rank;
    } local_pair{local_total, rank}, slowest_pair{};

    MPI_Allreduce(
        &local_pair, &slowest_pair, 1,
        MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD
    );

    double slowest_times[2] = {
        local_comp, local_comm
    };

    MPI_Bcast(
        slowest_times, 2, MPI_DOUBLE,
        slowest_pair.rank, MPI_COMM_WORLD
    );

    // Assemble the full field only when needed.
    std::vector<double> full;
    const bool need_global_field =
        !o.out.empty() || o.problem == "V";

    if (need_global_field) {
        std::vector<int> counts, displacements;

        if (rank == 0) {
            full.resize(static_cast<std::size_t>(width) * width);
            initialize(full, N, o.problem);

            counts.resize(P);
            displacements.resize(P);

            for (int p = 0; p < P; ++p) {
                int rows = base + (p < remainder ? 1 : 0);
                int first = 1 + p * base + std::min(p, remainder);

                counts[p] = rows * width;
                displacements[p] = (first - 1) * width;
            }
        }

        MPI_Gatherv(
            current.data() + index(0, 1),
            local_rows * width, MPI_DOUBLE,
            rank == 0 ? full.data() + width : nullptr,
            rank == 0 ? counts.data() : nullptr,
            rank == 0 ? displacements.data() : nullptr,
            MPI_DOUBLE, 0, MPI_COMM_WORLD
        );
    }

    if (rank == 0) {
        if (!o.out.empty())
            write_field(o.out, full);

        double err_inf = 0.0;
        double err_sum = 0.0;

        if (o.problem == "V") {
            double decay =
                std::exp(-2.0 * pi * pi * final_time);

            for (int j = 0; j <= N; ++j) {
                for (int i = 0; i <= N; ++i) {
                    double exact =
                        std::sin(pi * i * h) *
                        std::sin(pi * j * h) * decay;

                    double error =
                        full[index(i, j)] - exact;

                    err_inf = std::max(
                        err_inf, std::abs(error));
                    err_sum += error * error;
                }
            }
        }

        std::cout << std::setprecision(12)
                  << "decomp=strips"
                  << " halo=" << o.halo
                  << " P=" << P
                  << " case=" << o.problem
                  << " N=" << N
                  << " steps=" << steps
                  << " r=" << r
                  << " t_final=" << final_time
                  << " t_total=" << max_total
                  << " t_comp=" << max_comp
                  << " t_comm=" << max_comm
                  << " slowest_rank=" << slowest_pair.rank
                  << " t_comp_slowest=" << slowest_times[0]
                  << " t_comm_slowest=" << slowest_times[1]
                  << " gathered=" << need_global_field;

        if (o.problem == "V") {
            std::cout << " err_inf=" << err_inf
                      << " err_l2_h="
                      << h * std::sqrt(err_sum);
        }

        std::cout << '\n';
    }

    MPI_Finalize();
    return 0;
}
