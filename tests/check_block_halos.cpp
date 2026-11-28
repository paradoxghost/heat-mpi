#include <mpi.h>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// Import solver declarations without its entry point.
#define main heat_solver_main
#include "heat.cpp"
#undef main

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    const int N = argc > 1 ? std::stoi(argv[1]) : 8;

    BlockLayout b;

    if (!create_block_layout(N, b)) {
        MPI_Finalize();
        return 1;
    }

    int local_errors = 0;

    auto check = [&](double actual, double expected,
                     int i, int j,
                     const std::string& stage) {
        if (actual != expected) {
            ++local_errors;

            std::cerr << "FAIL rank=" << b.rank
                      << " stage=" << stage
                      << " local=(" << i << "," << j << ")"
                      << " expected=" << expected
                      << " actual=" << actual << '\n';
        }
    };

    // Test physical boundaries and initialization.
    const double pi = std::acos(-1.0);
    const double h = 1.0 / N;

    for (const std::string problem : {"1", "2", "V"}) {
        auto u = initialize_block(b, N, problem);

        for (int j = 0; j <= b.ny + 1; ++j) {
            for (int i = 0; i <= b.nx + 1; ++i) {
                const int gi = b.first_i + i - 1;
                const int gj = b.first_j + j - 1;

                const bool owned =
                    i >= 1 && i <= b.nx &&
                    j >= 1 && j <= b.ny;

                const bool corner =
                    (i == 0 || i == b.nx + 1) &&
                    (j == 0 || j == b.ny + 1);

                double expected = 0.0;

                if (owned && problem == "V") {
                    expected =
                        std::sin(pi * gi * h) *
                        std::sin(pi * gj * h);
                }

                if (!corner && !owned) {
                    if ((problem == "1" || problem == "2") &&
                        (gj == 0 || gj == N))
                        expected = 1.0;

                    if (problem == "1" &&
                        (gi == 0 || gi == N))
                        expected = 1.0;
                }

                check(u[block_index(i, j, b)],
                      expected, i, j,
                      "initialization-" + problem);
            }
        }
    }

    // Give every owned node a unique nonzero value.
    const double sentinel = -999.0;

    std::vector<double> u(
        static_cast<std::size_t>(b.nx + 2) *
        (b.ny + 2), sentinel
    );

    for (int j = 1; j <= b.ny; ++j) {
        for (int i = 1; i <= b.nx; ++i) {
            int gi = b.first_i + i - 1;
            int gj = b.first_j + j - 1;

            u[block_index(i, j, b)] = 100.0 * gj + gi;
        }
    }

    MPI_Datatype column_type =
        create_block_column_type(b);

    exchange_block_halos(u, b, column_type);

    // Check owned nodes, exchanged halos,
    // physical boundaries and untouched corners.
    for (int j = 0; j <= b.ny + 1; ++j) {
        for (int i = 0; i <= b.nx + 1; ++i) {
            const int gi = b.first_i + i - 1;
            const int gj = b.first_j + j - 1;

            const bool corner =
                (i == 0 || i == b.nx + 1) &&
                (j == 0 || j == b.ny + 1);

            const bool physical =
                gi == 0 || gi == N ||
                gj == 0 || gj == N;

            double expected = sentinel;

            if (!corner && !physical)
                expected = 100.0 * gj + gi;

            check(u[block_index(i, j, b)],
                  expected, i, j, "halo");
        }
    }

    int total_errors = 0;

    MPI_Reduce(
        &local_errors,
        &total_errors,
        1,
        MPI_INT,
        MPI_SUM,
        0,
        b.cart
    );

    MPI_Bcast(
        &total_errors,
        1,
        MPI_INT,
        0,
        b.cart
    );

    if (b.rank == 0) {
        std::cout
            << (total_errors == 0 ? "PASS" : "FAIL")
            << ": N=" << N
            << " P=" << b.P
            << " grid=" << b.px << "x" << b.py
            << " initialization and halo exchange"
            << " errors=" << total_errors
            << '\n';
    }

    MPI_Type_free(&column_type);
    MPI_Comm_free(&b.cart);

    MPI_Finalize();

    return total_errors == 0 ? 0 : 1;
}
