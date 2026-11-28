#include <mpi.h>
#include <iostream>
#include <vector>
#include <iomanip>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2) {
        if (rank == 0)
            std::cerr << "Error: exactly 2 MPI ranks required\n";
        MPI_Finalize();
        return 1;
    }

    if (rank == 0)
        std::cout << "bytes,oneway_seconds" << std::endl;

    for (int power = 3; power <= 24; ++power) {

        int bytes = 1 << power;

        int repeats = bytes <= 16384 ? 50 :
                      bytes <= 1048576 ? 15 : 5;

        std::vector<char> buffer(bytes, 42);

        auto exchange = [&]() {
            if (rank == 0) {
                MPI_Send(buffer.data(), bytes, MPI_BYTE,
                         1, 0, MPI_COMM_WORLD);

                MPI_Recv(buffer.data(), bytes, MPI_BYTE,
                         1, 0, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buffer.data(), bytes, MPI_BYTE,
                         0, 0, MPI_COMM_WORLD,
                         MPI_STATUS_IGNORE);

                MPI_Send(buffer.data(), bytes, MPI_BYTE,
                         0, 0, MPI_COMM_WORLD);
            }
        };

        // Warm up the communication
        for (int i = 0; i < 3; ++i)
            exchange();

        MPI_Barrier(MPI_COMM_WORLD);

        double start = MPI_Wtime();

        for (int i = 0; i < repeats; ++i)
            exchange();

        double elapsed = MPI_Wtime() - start;

        if (rank == 0) {
            double oneway = elapsed / (2.0 * repeats);

            std::cout << bytes << ","
                      << std::setprecision(10)
                      << oneway << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}
