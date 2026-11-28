cmake_minimum_required(VERSION 3.16)

project(heat_mpi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(heat src/heat.cpp)

target_link_libraries(heat PRIVATE MPI::MPI_CXX)

target_compile_options(heat PRIVATE
    -O3
    -ffp-contract=off
    -Wall
    -Wextra
    -Wpedantic
)
