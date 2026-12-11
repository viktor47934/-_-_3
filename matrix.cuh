 #pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <type_traits>
#include <limits>

// CUDA error handling
inline void check(cudaError_t error)
{
    if (error != cudaSuccess)
    {
        throw std::runtime_error(
            cudaGetErrorString(error)
        );
    }
}

// GPU memory management
template <class T>
class Data
{
private:
    std::size_t size_{};
    T* data_{};

public:
    explicit Data(std::size_t n) : size_(n)
    {
        if (n > SIZE_MAX / sizeof(T))
        {
            throw std::length_error("Size overflow");
        }

        if (n != 0)
        {
            check(cudaMalloc(
                reinterpret_cast<void**>(&data_),
                n * sizeof(T)
            ));
        }
    }

    ~Data()
    {
        if (data_)
        {
            cudaFree(data_);
        }
    }

    // Copy constructor
    Data(const Data& other) : Data(other.size_)
    {
        if (size_ != 0)
        {
            check(cudaMemcpy(
                data_,
                other.data_,
                size_ * sizeof(T),
                cudaMemcpyDeviceToDevice
            ));
        }
    }

    // Move constructor
    Data(Data&& other) noexcept
        : size_(std::exchange(other.size_, 0)),
          data_(std::exchange(other.data_, nullptr))
    {
    }

    // Copy assignment
    Data& operator=(const Data& other)
    {
        if (this != &other)
        {
            Data temp(other);
            swap(temp);
        }

        return *this;
    }

    // Move assignment
    Data& operator=(Data&& other) noexcept
    {
        if (this != &other)
        {
            Data temp(std::move(other));
            swap(temp);
        }

        return *this;
    }

    void swap(Data& other) noexcept
    {
        std::swap(size_, other.size_);
        std::swap(data_, other.data_);
    }

    T* data()
    {
        return data_;
    }

    const T* data() const
    {
        return data_;
    }

    std::size_t size() const
    {
        return size_;
    }

    void copy_to_host(T* host_ptr) const
    {
        if (size_ != 0)
        {
            check(cudaMemcpy(
                host_ptr,
                data_,
                size_ * sizeof(T),
                cudaMemcpyDeviceToHost
            ));
        }
    }

    void copy_from_host(const T* host_ptr)
    {
        if (size_ != 0)
        {
            check(cudaMemcpy(
                data_,
                host_ptr,
                size_ * sizeof(T),
                cudaMemcpyHostToDevice
            ));
        }
    }
};


// Matrix representation on GPU
template <class T>
class MatrixView
{
private:
    T* data_{};
    std::size_t nrows_{};
    std::size_t ncols_{};

public:
    __host__ __device__
    MatrixView(
        T* data,
        std::size_t nrows,
        std::size_t ncols
    )
        : data_(data),
          nrows_(nrows),
          ncols_(ncols)
    {
    }

    __host__ __device__
    std::size_t size() const
    {
        return nrows_ * ncols_;
    }

    __host__ __device__
    std::size_t nrows() const
    {
        return nrows_;
    }

    __host__ __device__
    std::size_t ncols() const
    {
        return ncols_;
    }

    __host__ __device__
    T& operator[](std::size_t n)
    {
        return data_[n];
    }

    __host__ __device__
    const T& operator[](std::size_t n) const
    {
        return data_[n];
    }

    __host__ __device__
    T& operator()(
        std::size_t i,
        std::size_t j
    )
    {
        return data_[i * ncols_ + j];
    }

    __host__ __device__
    const T& operator()(
        std::size_t i,
        std::size_t j
    ) const
    {
        return data_[i * ncols_ + j];
    }
};

static_assert(
    std::is_trivially_copyable_v<MatrixView<float>>,
    "MatrixView must be trivially copyable"
);


// Matrix facade
template <class T>
class Matrix
{
private:
    std::shared_ptr<Data<T>> data_;
    MatrixView<T> view_;

    static std::size_t checked_size(
        std::size_t nrows,
        std::size_t ncols
    )
    {
        if (ncols != 0 && nrows > SIZE_MAX / ncols)
        {
            throw std::length_error("Matrix size overflow");
        }

        return nrows * ncols;
    }

public:
    Matrix(
        std::size_t nrows,
        std::size_t ncols
    )
        : data_(std::make_shared<Data<T>>(
              checked_size(nrows, ncols)
          )),
          view_(data_->data(), nrows, ncols)
    {
    }

    std::size_t size() const
    {
        return view_.size();
    }

    std::size_t nrows() const
    {
        return view_.nrows();
    }

    std::size_t ncols() const
    {
        return view_.ncols();
    }

    Data<T>& data()
    {
        return *data_;
    }

    const Data<T>& data() const
    {
        return *data_;
    }

    MatrixView<T>& view()
    {
        return view_;
    }

    const MatrixView<T>& view() const
    {
        return view_;
    }
};


// Naive matrix multiplication kernel
template <class T>
__global__ void kernel_matmul_naive(
    const MatrixView<T> a,
    const MatrixView<T> b,
    MatrixView<T> c
)
{
    const std::size_t row =
        std::size_t(blockIdx.y) * blockDim.y
        + threadIdx.y;

    const std::size_t col =
        std::size_t(blockIdx.x) * blockDim.x
        + threadIdx.x;

    if (row < c.nrows() && col < c.ncols())
    {
        T sum{};

        for (std::size_t k = 0; k < a.ncols(); ++k)
        {
            sum += a(row, k) * b(k, col);
        }

        c(row, col) = sum;
    }
}


constexpr unsigned BLOCK_SIZE = 16;

// Shared memory matrix multiplication kernel
template <class T>
__global__ void kernel_matmul_shmem(
    const MatrixView<T> a,
    const MatrixView<T> b,
    MatrixView<T> c
)
{
    __shared__ T tile_a[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ T tile_b[BLOCK_SIZE][BLOCK_SIZE];

    const unsigned tx = threadIdx.x;
    const unsigned ty = threadIdx.y;

    const std::size_t row =
        std::size_t(blockIdx.y) * BLOCK_SIZE + ty;

    const std::size_t col =
        std::size_t(blockIdx.x) * BLOCK_SIZE + tx;

    T sum{};

    const std::size_t tiles =
        a.ncols() / BLOCK_SIZE +
        (a.ncols() % BLOCK_SIZE != 0);

    for (std::size_t t = 0; t < tiles; ++t)
    {
        const std::size_t a_col =
            t * BLOCK_SIZE + tx;

        const std::size_t b_row =
            t * BLOCK_SIZE + ty;

        tile_a[ty][tx] =
            (row < a.nrows() && a_col < a.ncols())
                ? a(row, a_col)
                : T{};

        tile_b[ty][tx] =
            (b_row < b.nrows() && col < b.ncols())
                ? b(b_row, col)
                : T{};

        __syncthreads();

        for (unsigned k = 0; k < BLOCK_SIZE; ++k)
        {
            sum += tile_a[ty][k] * tile_b[k][tx];
        }

        __syncthreads();
    }

    if (row < c.nrows() && col < c.ncols())
    {
        c(row, col) = sum;
    }
}

enum class MatmulStrategy
{
    Naive,
    Shared
};

// Matrix multiplication without memory allocation

template <class T>
void matmul_into(
    const Matrix<T>& a,
    const Matrix<T>& b,
    Matrix<T>& c,
    MatmulStrategy strategy = MatmulStrategy::Shared
)
{
    if (a.ncols() != b.nrows())
    {
        throw std::invalid_argument(
            "Matrix size mismatch"
        );
    }

    if (c.nrows() != a.nrows() ||
        c.ncols() != b.ncols())
    {
        throw std::invalid_argument(
            "Result matrix size mismatch"
        );
    }

    if (c.size() == 0)
    {
        return;
    }

    if (c.data().data() == a.data().data() ||
        c.data().data() == b.data().data())
    {
        throw std::invalid_argument(
            "Result matrix aliases input"
        );
    }

    const dim3 threads(
        BLOCK_SIZE,
        BLOCK_SIZE
    );

    const auto grid_x =
        (c.ncols() - 1) / BLOCK_SIZE + 1;

    const auto grid_y =
        (c.nrows() - 1) / BLOCK_SIZE + 1;

    if (grid_x > 2147483647ULL || grid_y > 65535)
    {
        throw std::length_error(
            "CUDA grid size overflow"
        );
    }

    const dim3 blocks(
        static_cast<unsigned>(grid_x),
        static_cast<unsigned>(grid_y)
    );

    switch (strategy)
    {
        case MatmulStrategy::Naive:
            kernel_matmul_naive<<<blocks, threads>>>(
                a.view(),
                b.view(),
                c.view()
            );
            break;

        case MatmulStrategy::Shared:
            kernel_matmul_shmem<<<blocks, threads>>>(
                a.view(),
                b.view(),
                c.view()
            );
            break;
    }

    check(cudaGetLastError());
}

// Matrix multiplication operator

template <class T>
Matrix<T> operator*(
    const Matrix<T>& a,
    const Matrix<T>& b
)
{
    if (a.ncols() != b.nrows())
    {
        throw std::invalid_argument(
            "Matrix size mismatch"
        );
    }

    Matrix<T> c(
        a.nrows(),
        b.ncols()
    );

    matmul_into(
        a,
        b,
        c,
        MatmulStrategy::Shared
    );

    return c;
}



