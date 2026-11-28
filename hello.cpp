#include <mpi.h>
#include <iostream>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size, length;
    char hostname[MPI_MAX_PROCESSOR_NAME];

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(hostname, &length);

    int next = (rank + 1) % size;
    int previous = (rank + size - 1) % size;
    int received = -1;

    MPI_Sendrecv(
        &rank, 1, MPI_INT, next, 0,
        &received, 1, MPI_INT, previous, 0,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE
    );

    for (int r = 0; r < size; ++r) {
        if (rank == r) {
            std::cout << "rank=" << rank
                      << " size=" << size
                      << " host=" << hostname
                      << " received=" << received
                      << std::endl;
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
