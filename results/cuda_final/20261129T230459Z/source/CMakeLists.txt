cmake_minimum_required(VERSION 3.16)

project(heat_mpi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HEAT_ENABLE_CUDA "Enable CUDA solver" OFF)
option(HEAT_CUDA_FMAD "Enable CUDA fused multiply-add" OFF)

find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(heat src/heat.cpp)

target_link_libraries(heat PRIVATE MPI::MPI_CXX)

target_compile_options(heat PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
)

if(HEAT_ENABLE_CUDA)
    enable_language(CUDA)

    target_sources(heat PRIVATE src/heat_cuda.cu)

    target_compile_definitions(heat PRIVATE
        HEAT_ENABLE_CUDA
    )

    set_target_properties(heat PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )

    target_compile_options(heat PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    )

    if(HEAT_CUDA_FMAD)
        target_compile_options(heat PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=true>
        )
    else()
        target_compile_options(heat PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
        )
    endif()
endif()
