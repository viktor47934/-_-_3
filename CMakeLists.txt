
cmake_minimum_required(VERSION 3.24)

project(work3_project LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(benchmark CONFIG REQUIRED)

add_compile_options(
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Core library
add_library(matrix_core INTERFACE)

target_include_directories(
    matrix_core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/core
)

target_link_libraries(
    matrix_core INTERFACE
    CUDA::cudart
)

# Unit tests
add_executable(tests tests/tests.cu)

target_link_libraries(
    tests PRIVATE
    matrix_core
    Eigen3::Eigen
    GTest::gtest
)

# Benchmarks
add_executable(bench benchmarks/bench.cu)

target_link_libraries(
    bench PRIVATE
    matrix_core
    Eigen3::Eigen
    benchmark::benchmark
)

# CTest
enable_testing()

add_test(
    NAME matrix_tests
    COMMAND tests
)
