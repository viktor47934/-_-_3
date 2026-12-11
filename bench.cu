
#include <benchmark/benchmark.h>
#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>

#include "matrix.cuh"

// CPU benchmark using Eigen
static void BM_CPU(benchmark::State& state)
{
    const int n = static_cast<int>(
        state.range(0)
    );

    const Eigen::MatrixXf a =
        Eigen::MatrixXf::Random(n, n);

    const Eigen::MatrixXf b =
        Eigen::MatrixXf::Random(n, n);

    Eigen::MatrixXf c(n, n);

    // Warm-up
    c.noalias() = a * b;

    for (auto _ : state)
    {
        c.noalias() = a * b;

        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }

    state.SetComplexityN(n);
}

// RAII wrapper for CUDA events
class CudaEvent
{
private:
    cudaEvent_t event_{};

public:
    CudaEvent()
    {
        check(cudaEventCreate(&event_));
    }

    ~CudaEvent()
    {
        cudaEventDestroy(event_);
    }

    CudaEvent(const CudaEvent&) = delete;

    CudaEvent& operator=(
        const CudaEvent&
    ) = delete;

    cudaEvent_t get() const
    {
        return event_;
    }
};

// Common GPU benchmark
static void BM_GPU(
    benchmark::State& state,
    MatmulStrategy strategy
)
{
    const int n = static_cast<int>(
        state.range(0)
    );

    using RowMajorMatrix = Eigen::Matrix<
        float,
        Eigen::Dynamic,
        Eigen::Dynamic,
        Eigen::RowMajor
    >;

    const RowMajorMatrix a_host =
        RowMajorMatrix::Random(n, n);

    const RowMajorMatrix b_host =
        RowMajorMatrix::Random(n, n);

    Matrix<float> a(n, n);
    Matrix<float> b(n, n);
    Matrix<float> c(n, n);

    a.data().copy_from_host(
        a_host.data()
    );

    b.data().copy_from_host(
        b_host.data()
    );

    // CUDA warm-up
    matmul_into(a, b, c, strategy);

    check(cudaDeviceSynchronize());

    CudaEvent start;
    CudaEvent stop;

    for (auto _ : state)
    {
        check(cudaEventRecord(start.get()));

        matmul_into(a, b, c, strategy);

        check(cudaEventRecord(stop.get()));

        check(cudaEventSynchronize(stop.get()));

        float milliseconds = 0.0f;

        check(cudaEventElapsedTime(
            &milliseconds,
            start.get(),
            stop.get()
        ));

        state.SetIterationTime(
            milliseconds / 1000.0
        );
    }

    state.SetComplexityN(n);
}

// Naive GPU benchmark
static void BM_GPU_Naive(
    benchmark::State& state
)
{
    BM_GPU(
        state,
        MatmulStrategy::Naive
    );
}

// Shared memory GPU benchmark
static void BM_GPU_Shared(
    benchmark::State& state
)
{
    BM_GPU(
        state,
        MatmulStrategy::Shared
    );
}

// CPU benchmark registration
BENCHMARK(BM_CPU)
    ->Arg(16)
    ->Arg(32)
    ->Arg(64)
    ->Arg(128)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oNCubed);

// Naive GPU benchmark registration
BENCHMARK(BM_GPU_Naive)
    ->Arg(16)
    ->Arg(32)
    ->Arg(64)
    ->Arg(128)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oNCubed);

// Shared memory GPU benchmark registration
BENCHMARK(BM_GPU_Shared)
    ->Arg(16)
    ->Arg(32)
    ->Arg(64)
    ->Arg(128)
    ->Arg(256)
    ->Arg(512)
    ->Arg(1024)
    ->UseManualTime()
    ->Unit(benchmark::kMillisecond)
    ->Complexity(benchmark::oNCubed);

// Entry point
BENCHMARK_MAIN();
