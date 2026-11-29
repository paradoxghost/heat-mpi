#pragma once

#include <mpi.h>
#include <algorithm>

struct BlockLayout {
    MPI_Comm cart = MPI_COMM_NULL;

    int rank = 0;
    int P = 0;

    // Process grid dimensions.
    int px = 0;
    int py = 0;

    // Cartesian process coordinates.
    int cx = 0;
    int cy = 0;

    // Number of locally owned interior nodes.
    int nx = 0;
    int ny = 0;

    // First owned global column and row.
    int first_i = 0;
    int first_j = 0;

    // Neighboring MPI ranks.
    int west  = MPI_PROC_NULL;
    int east  = MPI_PROC_NULL;
    int south = MPI_PROC_NULL;
    int north = MPI_PROC_NULL;
};

inline bool create_block_layout(int N, BlockLayout& b) {
    MPI_Comm_size(MPI_COMM_WORLD, &b.P);

    // Dimensions are ordered as [y, x].
    int dims[2] = {0, 0};

    MPI_Dims_create(b.P, 2, dims);

    b.py = dims[0];
    b.px = dims[1];

    const int interior = N - 1;

    // Reject configurations containing empty blocks.
    if (b.px > interior || b.py > interior)
        return false;

    // The physical domain is not periodic.
    int periods[2] = {0, 0};

    MPI_Cart_create(
        MPI_COMM_WORLD,
        2,
        dims,
        periods,
        0,
        &b.cart
    );

    MPI_Comm_rank(b.cart, &b.rank);

    int coords[2] = {0, 0};

    MPI_Cart_coords(
        b.cart,
        b.rank,
        2,
        coords
    );

    b.cy = coords[0];
    b.cx = coords[1];

    // Find south and north neighbors.
    MPI_Cart_shift(
        b.cart,
        0,
        1,
        &b.south,
        &b.north
    );

    // Find west and east neighbors.
    MPI_Cart_shift(
        b.cart,
        1,
        1,
        &b.west,
        &b.east
    );

    // Balanced decomposition along x.
    const int base_x = interior / b.px;
    const int remainder_x = interior % b.px;

    b.nx = base_x + (b.cx < remainder_x ? 1 : 0);

    b.first_i =
        1 + b.cx * base_x
          + std::min(b.cx, remainder_x);

    // Balanced decomposition along y.
    const int base_y = interior / b.py;
    const int remainder_y = interior % b.py;

    b.ny = base_y + (b.cy < remainder_y ? 1 : 0);

    b.first_j =
        1 + b.cy * base_y
          + std::min(b.cy, remainder_y);

    return true;
}

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

// Convert local 2D coordinates to a linear array index.
inline std::size_t block_index(
    int i, int j, const BlockLayout& b
) {
    return static_cast<std::size_t>(j) *
           (b.nx + 2) + i;
}

// Initialize owned nodes and physical boundary ghosts.
inline std::vector<double> initialize_block(
    const BlockLayout& b,
    int N,
    const std::string& problem
) {
    const std::size_t size =
        static_cast<std::size_t>(b.nx + 2) *
        (b.ny + 2);

    std::vector<double> u(size, 0.0);

    const double h = 1.0 / N;
    const double pi = std::acos(-1.0);

    // Initialize locally owned interior nodes.
    if (problem == "V") {
        for (int j = 1; j <= b.ny; ++j) {
            const int global_j = b.first_j + j - 1;

            for (int i = 1; i <= b.nx; ++i) {
                const int global_i = b.first_i + i - 1;

                u[block_index(i, j, b)] =
                    std::sin(pi * global_i * h) *
                    std::sin(pi * global_j * h);
            }
        }
    }

    // Cases 1 and 2 have hot top and bottom edges.
    if (problem == "1" || problem == "2") {
        if (b.south == MPI_PROC_NULL) {
            for (int i = 1; i <= b.nx; ++i)
                u[block_index(i, 0, b)] = 1.0;
        }

        if (b.north == MPI_PROC_NULL) {
            for (int i = 1; i <= b.nx; ++i)
                u[block_index(i, b.ny + 1, b)] = 1.0;
        }
    }

    // Only Case 1 has hot left and right edges.
    if (problem == "1") {
        if (b.west == MPI_PROC_NULL) {
            for (int j = 1; j <= b.ny; ++j)
                u[block_index(0, j, b)] = 1.0;
        }

        if (b.east == MPI_PROC_NULL) {
            for (int j = 1; j <= b.ny; ++j)
                u[block_index(b.nx + 1, j, b)] = 1.0;
        }
    }

    return u;
}

// Describe a noncontiguous column in row-major memory.
inline MPI_Datatype create_block_column_type(
    const BlockLayout& b
) {
    MPI_Datatype column_type;

    MPI_Type_vector(
        b.ny,
        1,
        b.nx + 2,
        MPI_DOUBLE,
        &column_type
    );

    MPI_Type_commit(&column_type);

    return column_type;
}

// Exchange all four faces, excluding ghost corners.
inline void exchange_block_halos(
    std::vector<double>& u,
    const BlockLayout& b,
    MPI_Datatype column_type
) {
    // Send north, receive from south.
    MPI_Sendrecv(
        u.data() + block_index(1, b.ny, b),
        b.nx, MPI_DOUBLE, b.north, 20,
        u.data() + block_index(1, 0, b),
        b.nx, MPI_DOUBLE, b.south, 20,
        b.cart, MPI_STATUS_IGNORE
    );

    // Send south, receive from north.
    MPI_Sendrecv(
        u.data() + block_index(1, 1, b),
        b.nx, MPI_DOUBLE, b.south, 21,
        u.data() + block_index(1, b.ny + 1, b),
        b.nx, MPI_DOUBLE, b.north, 21,
        b.cart, MPI_STATUS_IGNORE
    );

    // Send east, receive from west.
    MPI_Sendrecv(
        u.data() + block_index(b.nx, 1, b),
        1, column_type, b.east, 22,
        u.data() + block_index(0, 1, b),
        1, column_type, b.west, 22,
        b.cart, MPI_STATUS_IGNORE
    );

    // Send west, receive from east.
    MPI_Sendrecv(
        u.data() + block_index(1, 1, b),
        1, column_type, b.west, 23,
        u.data() + block_index(b.nx + 1, 1, b),
        1, column_type, b.east, 23,
        b.cart, MPI_STATUS_IGNORE
    );
}

#include <limits>
#include <stdexcept>
#include <iostream>
#include <iomanip>

// Gather locally owned interior nodes and reconstruct
// the complete global field on Cartesian rank 0.
inline std::vector<double> gather_block_field(
    const std::vector<double>& u,
    const BlockLayout& b,
    int N,
    const std::string& problem
) {
    const int local_count = b.nx * b.ny;

    std::vector<double> packed(local_count);

    // Remove ghost layers from the gathered data.
    for (int j = 1; j <= b.ny; ++j) {
        std::copy_n(
            u.data() + block_index(1, j, b),
            b.nx,
            packed.data() +
                static_cast<std::size_t>(j - 1) * b.nx
        );
    }

    std::vector<int> counts;
    std::vector<int> displacements;
    std::vector<double> received;

    if (b.rank == 0) {
        counts.resize(b.P);
        displacements.resize(b.P);
    }

    MPI_Gather(
        &local_count, 1, MPI_INT,
        counts.data(), 1, MPI_INT,
        0, b.cart
    );

    if (b.rank == 0) {
        int offset = 0;

        for (int p = 0; p < b.P; ++p) {
            displacements[p] = offset;
            offset += counts[p];
        }

        received.resize(offset);
    }

    MPI_Gatherv(
        packed.data(), local_count, MPI_DOUBLE,
        received.data(),
        counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        0, b.cart
    );

    if (b.rank != 0)
        return {};

    const std::size_t width =
        static_cast<std::size_t>(N) + 1;

    std::vector<double> full(width * width, 0.0);

    // Restore the exact physical boundaries,
    // including the four global corners.
    initialize(full, N, problem);

    const int interior = N - 1;

    const int base_x = interior / b.px;
    const int remainder_x = interior % b.px;

    const int base_y = interior / b.py;
    const int remainder_y = interior % b.py;

    for (int p = 0; p < b.P; ++p) {
        int coords[2];

        MPI_Cart_coords(b.cart, p, 2, coords);

        const int cy = coords[0];
        const int cx = coords[1];

        const int nx =
            base_x + (cx < remainder_x ? 1 : 0);

        const int ny =
            base_y + (cy < remainder_y ? 1 : 0);

        const int first_i =
            1 + cx * base_x +
            std::min(cx, remainder_x);

        const int first_j =
            1 + cy * base_y +
            std::min(cy, remainder_y);

        for (int j = 0; j < ny; ++j) {
            std::copy_n(
                received.data() + displacements[p] +
                    static_cast<std::size_t>(j) * nx,
                nx,
                full.data() +
                    idx(first_i, first_j + j, width)
            );
        }
    }

    return full;
}

// Execute the MPI 2D Cartesian block solver.
inline int run_blocks(const Options& o) {
    MPI_Init(nullptr, nullptr);

    int world_rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);

    try {
        BlockLayout b;

        if (!create_block_layout(o.N, b)) {
            if (world_rank == 0)
                std::cerr
                    << "Error: Process grid produces empty blocks\n";

            MPI_Finalize();
            return 1;
        }

        // MPI_Gatherv uses int counts and displacements.
        const long long interior =
            static_cast<long long>(o.N) - 1;

        if (interior * interior >
            std::numeric_limits<int>::max()) {
            throw std::runtime_error(
                "Grid exceeds MPI_Gatherv count limits"
            );
        }

        // Match the serial timestep calculation.
        const double h = 1.0 / o.N;
        const double max_dt = o.r * h * h;

        long long steps = o.steps;
        double dt = max_dt;

        if (o.has_T) {
            long double needed =
                std::ceil(
                    static_cast<long double>(o.T) / max_dt
                );

            if (needed >
                std::numeric_limits<long long>::max())
                throw std::runtime_error(
                    "Too many time steps"
                );

            steps = std::max(
                1LL, static_cast<long long>(needed)
            );

            dt = o.T / static_cast<double>(steps);

            while (dt > max_dt) {
                if (steps ==
                    std::numeric_limits<long long>::max())
                    throw std::runtime_error(
                        "Too many time steps"
                    );

                ++steps;
                dt = o.T / static_cast<double>(steps);
            }
        }

        const double r = dt / (h * h);

        const double final_time =
            o.has_T
                ? o.T
                : static_cast<double>(steps) * dt;

        const std::size_t width =
            static_cast<std::size_t>(b.nx) + 2;

        // Both buffers preserve fixed physical boundaries.
        std::vector<double> current =
            initialize_block(b, o.N, o.problem);

        std::vector<double> next = current;

        MPI_Datatype column_type =
            create_block_column_type(b);

        double t_comp = 0.0;
        double t_comm = 0.0;

        MPI_Barrier(b.cart);

        const double begin = MPI_Wtime();

        if (o.halo == "blocking") {
            for (long long step = 0; step < steps; ++step) {
                // Exchange ghost rows and columns.
                double start = MPI_Wtime();

                exchange_block_halos(
                    current, b, column_type
                );

                t_comm += MPI_Wtime() - start;

                // Update locally owned interior nodes.
                start = MPI_Wtime();

                for (int j = 1; j <= b.ny; ++j) {
                    for (int i = 1; i <= b.nx; ++i) {
                        const std::size_t k =
                            block_index(i, j, b);

                        // Preserve the serial operation order.
                        const double neighbors =
                            current[k - 1] +
                            current[k + 1] +
                            current[k - width] +
                            current[k + width];

                        next[k] =
                            (1.0 - 4.0 * r) * current[k]
                            + r * neighbors;
                    }
                }

                current.swap(next);

                t_comp += MPI_Wtime() - start;
            }
        } else {
            const bool overlap = o.halo == "overlap";
            auto update_rectangle = [&](int x0, int x1, int y0, int y1) {
                for (int j = y0; j <= y1; ++j) {
                    for (int i = x0; i <= x1; ++i) {
                        const std::size_t k = block_index(i, j, b);
                        const double neighbors =
                            current[k - 1] + current[k + 1] +
                            current[k - width] + current[k + width];
                        next[k] = (1.0 - 4.0 * r) * current[k]
                                  + r * neighbors;
                    }
                }
            };

            for (long long step = 0; step < steps; ++step) {
                MPI_Request requests[8];
                double start = MPI_Wtime();

                // Receive into disjoint ghost faces, excluding corners.
                MPI_Irecv(current.data() + block_index(1, 0, b),
                          b.nx, MPI_DOUBLE, b.south, 20, b.cart, &requests[0]);
                MPI_Irecv(current.data() + block_index(1, b.ny + 1, b),
                          b.nx, MPI_DOUBLE, b.north, 21, b.cart, &requests[1]);
                MPI_Irecv(current.data() + block_index(0, 1, b),
                          1, column_type, b.west, 22, b.cart, &requests[2]);
                MPI_Irecv(current.data() + block_index(b.nx + 1, 1, b),
                          1, column_type, b.east, 23, b.cart, &requests[3]);

                MPI_Isend(current.data() + block_index(1, b.ny, b),
                          b.nx, MPI_DOUBLE, b.north, 20, b.cart, &requests[4]);
                MPI_Isend(current.data() + block_index(1, 1, b),
                          b.nx, MPI_DOUBLE, b.south, 21, b.cart, &requests[5]);
                MPI_Isend(current.data() + block_index(b.nx, 1, b),
                          1, column_type, b.east, 22, b.cart, &requests[6]);
                MPI_Isend(current.data() + block_index(1, 1, b),
                          1, column_type, b.west, 23, b.cart, &requests[7]);
                t_comm += MPI_Wtime() - start;

                if (overlap) {
                    start = MPI_Wtime();
                    update_rectangle(2, b.nx - 1, 2, b.ny - 1);
                    t_comp += MPI_Wtime() - start;
                }

                start = MPI_Wtime();
                MPI_Waitall(8, requests, MPI_STATUSES_IGNORE);
                t_comm += MPI_Wtime() - start;

                start = MPI_Wtime();
                if (overlap && b.nx > 2 && b.ny > 2) {
                    // Disjoint boundary pieces; corners are updated once.
                    update_rectangle(1, b.nx, 1, 1);
                    update_rectangle(1, b.nx, b.ny, b.ny);
                    update_rectangle(1, 1, 2, b.ny - 1);
                    update_rectangle(b.nx, b.nx, 2, b.ny - 1);
                } else {
                    // Thin blocks have no independent interior rectangle.
                    update_rectangle(1, b.nx, 1, b.ny);
                }
                current.swap(next);
                t_comp += MPI_Wtime() - start;
            }
        }

        const double t_total = MPI_Wtime() - begin;

        // Report maximum times across all ranks.
        double local_times[3] = {
            t_total, t_comp, t_comm
        };

        double max_times[3] = {
            0.0, 0.0, 0.0
        };

        MPI_Reduce(
            local_times,
            max_times,
            3,
            MPI_DOUBLE,
            MPI_MAX,
            0,
            b.cart
        );

        // Identify the rank with the maximum total runtime.
        struct {
            double time;
            int rank;
        } local_pair{t_total, b.rank}, slowest_pair{};

        MPI_Allreduce(
            &local_pair, &slowest_pair, 1,
            MPI_DOUBLE_INT, MPI_MAXLOC, b.cart
        );

        double slowest_times[2] = {
            t_comp, t_comm
        };

        MPI_Bcast(
            slowest_times, 2, MPI_DOUBLE,
            slowest_pair.rank, b.cart
        );

        // Reconstruct the global field only when needed.
        const bool need_global_field =
            !o.out.empty() || o.problem == "V";

        std::vector<double> full;

        if (need_global_field) {
            full = gather_block_field(
                current, b, o.N, o.problem
            );
        }

        if (b.rank == 0) {
            double err_inf = 0.0;
            double err_sum = 0.0;

            const std::size_t global_width =
                static_cast<std::size_t>(o.N) + 1;

            if (o.problem == "V") {
                const double pi = std::acos(-1.0);

                const double decay =
                    std::exp(
                        -2.0 * pi * pi * final_time
                    );

                for (int j = 0; j <= o.N; ++j) {
                    for (int i = 0; i <= o.N; ++i) {
                        const double exact =
                            std::sin(pi * i * h) *
                            std::sin(pi * j * h) *
                            decay;

                        const double error =
                            full[idx(i, j, global_width)]
                            - exact;

                        err_inf = std::max(
                            err_inf, std::abs(error)
                        );

                        err_sum += error * error;
                    }
                }
            }

            if (!o.out.empty())
                write_field(o.out, full);

            std::cout << std::setprecision(12)
                      << "decomp=blocks"
                      << " halo=" << o.halo
                      << " P=" << b.P
                      << " px=" << b.px
                      << " py=" << b.py
                      << " case=" << o.problem
                      << " N=" << o.N
                      << " steps=" << steps
                      << " r=" << r
                      << " t_final=" << final_time
                      << " t_total=" << max_times[0]
                      << " t_comp=" << max_times[1]
                      << " t_comm=" << max_times[2]
                      << " slowest_rank=" << slowest_pair.rank
                      << " t_comp_slowest=" << slowest_times[0]
                      << " t_comm_slowest=" << slowest_times[1]
                      << " gathered=" << need_global_field;

            if (o.problem == "V")
                std::cout
                    << " err_inf=" << err_inf
                    << " err_l2_h="
                    << h * std::sqrt(err_sum);

            std::cout << '\n';
        }

        MPI_Type_free(&column_type);
        MPI_Comm_free(&b.cart);

        MPI_Finalize();
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error on rank "
                  << world_rank << ": "
                  << e.what() << '\n';

        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
