#include <mpi.h>
#include <iostream>
#include <sstream>
#include <string>

// Import solver declarations without its entry point.
#define main heat_solver_main
#include "heat.cpp"
#undef main

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int N = argc > 1 ? std::stoi(argv[1]) : 8;

    BlockLayout b;

    if (!create_block_layout(N, b)) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        if (rank == 0)
            std::cerr << "Invalid process grid\n";

        MPI_Finalize();
        return 1;
    }

    auto neighbor = [](int rank) {
        return rank == MPI_PROC_NULL
            ? std::string("NULL")
            : std::to_string(rank);
    };

    std::ostringstream msg;

    msg << "rank=" << b.rank
        << " grid=" << b.px << "x" << b.py
        << " coords=(" << b.cx << "," << b.cy << ")"
        << " local=" << b.nx << "x" << b.ny
        << " x=[" << b.first_i
        << "," << b.first_i + b.nx - 1 << "]"
        << " y=[" << b.first_j
        << "," << b.first_j + b.ny - 1 << "]"
        << " W=" << neighbor(b.west)
        << " E=" << neighbor(b.east)
        << " S=" << neighbor(b.south)
        << " N=" << neighbor(b.north);

    std::cout << msg.str() << std::endl;

    MPI_Comm_free(&b.cart);

    MPI_Finalize();
    return 0;
}
