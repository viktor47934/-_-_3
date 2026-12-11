
#include <gtest/gtest.h>
#include <Eigen/Dense>

#include <tuple>
#include <vector>
#include <cstddef>

#include "matrix.cuh"

// Parameterized matrix multiplication tests
class MatrixMultiplicationTest
    : public ::testing::TestWithParam<
          std::tuple<int, int, int>>
{
};

// Comparison of both strategies with Eigen
TEST_P(MatrixMultiplicationTest, MatchesEigen)
{
    const auto [m, n, k] = GetParam();

    const Eigen::MatrixXf a_cpu =
        Eigen::MatrixXf::Random(m, k);

    const Eigen::MatrixXf b_cpu =
        Eigen::MatrixXf::Random(k, n);

    const Eigen::MatrixXf expected =
        a_cpu * b_cpu;

    using RowMajorMatrix = Eigen::Matrix<
        float,
        Eigen::Dynamic,
        Eigen::Dynamic,
        Eigen::RowMajor
    >;

    const RowMajorMatrix a_host = a_cpu;
    const RowMajorMatrix b_host = b_cpu;

    Matrix<float> a_gpu(m, k);
    Matrix<float> b_gpu(k, n);

    a_gpu.data().copy_from_host(
        a_host.data()
    );

    b_gpu.data().copy_from_host(
        b_host.data()
    );

    // Shared memory strategy
    Matrix<float> c_shared = a_gpu * b_gpu;

    // Naive strategy
    Matrix<float> c_naive(m, n);

    matmul_into(
        a_gpu,
        b_gpu,
        c_naive,
        MatmulStrategy::Naive
    );

    ASSERT_EQ(c_shared.nrows(), m);
    ASSERT_EQ(c_shared.ncols(), n);

    ASSERT_EQ(c_naive.nrows(), m);
    ASSERT_EQ(c_naive.ncols(), n);

    RowMajorMatrix shared_host(m, n);
    RowMajorMatrix naive_host(m, n);

    c_shared.data().copy_to_host(
        shared_host.data()
    );

    c_naive.data().copy_to_host(
        naive_host.data()
    );

    const Eigen::MatrixXf actual_shared =
        shared_host;

    const Eigen::MatrixXf actual_naive =
        naive_host;

    // Shared memory vs Eigen
    EXPECT_TRUE(
        actual_shared.isApprox(expected, 1e-5f)
    ) << "Shared: m = " << m
      << ", n = " << n
      << ", k = " << k;

    // Naive vs Eigen
    EXPECT_TRUE(
        actual_naive.isApprox(expected, 1e-5f)
    ) << "Naive: m = " << m
      << ", n = " << n
      << ", k = " << k;

    // Shared memory vs Naive
    EXPECT_TRUE(
        actual_shared.isApprox(actual_naive, 1e-5f)
    ) << "Strategies mismatch: m = " << m
      << ", n = " << n
      << ", k = " << k;
}

// All 343 required combinations
INSTANTIATE_TEST_SUITE_P(
    Sizes,
    MatrixMultiplicationTest,
    ::testing::Combine(
        ::testing::Values(
            1, 2, 3, 127, 128, 129, 512
        ),
        ::testing::Values(
            1, 2, 3, 127, 128, 129, 512
        ),
        ::testing::Values(
            1, 2, 3, 127, 128, 129, 512
        )
    )
);

// Additional block boundary tests
INSTANTIATE_TEST_SUITE_P(
    BlockBoundaries,
    MatrixMultiplicationTest,
    ::testing::Combine(
        ::testing::Values(15, 16, 17),
        ::testing::Values(15, 16, 17),
        ::testing::Values(15, 16, 17)
    )
);

// Incompatible matrix dimensions
TEST(Matrix, SizeMismatch)
{
    Matrix<float> a(2, 3);
    Matrix<float> b(4, 2);

    EXPECT_THROW(
        a * b,
        std::invalid_argument
    );
}

// Empty result matrix
TEST(Matrix, EmptyMatrix)
{
    Matrix<float> a(0, 3);
    Matrix<float> b(3, 2);

    Matrix<float> c = a * b;

    EXPECT_EQ(c.nrows(), 0);
    EXPECT_EQ(c.ncols(), 2);
    EXPECT_EQ(c.size(), 0);
}

// Zero inner dimension
TEST(Matrix, ZeroInnerDimension)
{
    Matrix<float> a(2, 0);
    Matrix<float> b(0, 3);

    Matrix<float> c = a * b;

    std::vector<float> result(c.size());

    c.data().copy_to_host(
        result.data()
    );

    for (float value : result)
    {
        EXPECT_FLOAT_EQ(value, 0.0f);
    }
}

// Shared memory ownership
TEST(Matrix, SharedOwnership)
{
    Matrix<float> a(2, 3);
    Matrix<float> b = a;

    EXPECT_EQ(
        a.data().data(),
        b.data().data()
    );

    EXPECT_EQ(b.nrows(), 2);
    EXPECT_EQ(b.ncols(), 3);
}

// Entry point
int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(
        &argc,
        argv
    );

    return RUN_ALL_TESTS();
}
