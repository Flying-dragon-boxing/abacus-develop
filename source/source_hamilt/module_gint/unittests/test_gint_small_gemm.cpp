#include "../gint_small_gemm.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

namespace
{

template <typename T>
struct GemmTolerance;

template <>
struct GemmTolerance<double>
{
    static constexpr double value = 1e-11;
};

template <>
struct GemmTolerance<float>
{
    static constexpr float value = 5e-4f;
};

template <typename T>
void small_gemm_tn(
    int m, int n, int k, T alpha, const T *a, int lda,
    const T *b, int ldb, T beta, T *c, int ldc);

template <>
void small_gemm_tn<double>(
    int m, int n, int k, double alpha, const double *a, int lda,
    const double *b, int ldb, double beta, double *c, int ldc)
{
    gint_gemm::dgemm_tn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <>
void small_gemm_tn<float>(
    int m, int n, int k, float alpha, const float *a, int lda,
    const float *b, int ldb, float beta, float *c, int ldc)
{
    gint_gemm::sgemm_tn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <typename T>
void small_gemm_nn(
    int m, int n, int k, T alpha, const T *a, int lda,
    const T *b, int ldb, T beta, T *c, int ldc);

template <>
void small_gemm_nn<double>(
    int m, int n, int k, double alpha, const double *a, int lda,
    const double *b, int ldb, double beta, double *c, int ldc)
{
    gint_gemm::dgemm_nn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <>
void small_gemm_nn<float>(
    int m, int n, int k, float alpha, const float *a, int lda,
    const float *b, int ldb, float beta, float *c, int ldc)
{
    gint_gemm::sgemm_nn(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <typename T>
void fill_panel(std::vector<T> &values, int shift)
{
    for (size_t i = 0; i < values.size(); ++i)
    {
        const int value = static_cast<int>((i + shift) % 29) - 14;
        values[i] = static_cast<T>(value) / static_cast<T>(64);
    }
}

template <typename T>
void check_tn(int m, int n, int k, int lda, int ldc, T alpha, T beta)
{
    const int ldb = lda + 3;
    std::vector<T> a(static_cast<size_t>(k) * lda + m);
    std::vector<T> b(static_cast<size_t>(k) * ldb + n);
    std::vector<T> c(static_cast<size_t>(m) * ldc + n);
    fill_panel(a, 3);
    fill_panel(b, 11);
    fill_panel(c, 19);
    std::vector<T> expected = c;

    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            T sum = 0;
            for (int p = 0; p < k; ++p)
            {
                sum += a[static_cast<size_t>(p) * lda + i]
                     * b[static_cast<size_t>(p) * ldb + j];
            }
            const size_t index = static_cast<size_t>(i) * ldc + j;
            expected[index] = alpha * sum + beta * expected[index];
        }
    }

    small_gemm_tn(m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const size_t index = static_cast<size_t>(i) * ldc + j;
            EXPECT_NEAR(c[index], expected[index], GemmTolerance<T>::value)
                << "TN i=" << i << " j=" << j << " k=" << k;
        }
    }
}

template <typename T>
void check_nn(int m, int n, int k, int lda, int ldb, int ldc, T alpha, T beta)
{
    std::vector<T> a(static_cast<size_t>(m) * lda + k);
    std::vector<T> b(static_cast<size_t>(k) * ldb + n);
    std::vector<T> c(static_cast<size_t>(m) * ldc + n);
    fill_panel(a, 5);
    fill_panel(b, 13);
    fill_panel(c, 23);
    std::vector<T> expected = c;

    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            T sum = 0;
            for (int p = 0; p < k; ++p)
            {
                sum += a[static_cast<size_t>(i) * lda + p]
                     * b[static_cast<size_t>(p) * ldb + j];
            }
            const size_t index = static_cast<size_t>(i) * ldc + j;
            expected[index] = alpha * sum + beta * expected[index];
        }
    }

    small_gemm_nn(m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
    for (int i = 0; i < m; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const size_t index = static_cast<size_t>(i) * ldc + j;
            EXPECT_NEAR(c[index], expected[index], GemmTolerance<T>::value)
                << "NN i=" << i << " j=" << j << " m=" << m;
        }
    }
}

} // namespace

TEST(GintSmallGemm, DoubleTnGridShapes)
{
    const int lengths[] = {1, 2, 7, 8, 16, 22, 31, 64};
    for (int length : lengths)
    {
        check_tn<double>(22, 22, length, 5412, 22, 1.0, 0.0);
    }
}

TEST(GintSmallGemm, DoubleNnGridShapes)
{
    const int lengths[] = {1, 2, 7, 8, 16, 22, 31, 64};
    for (int length : lengths)
    {
        check_nn<double>(length, 22, 22, 5412, 22, 5412, 1.0, 1.0);
    }
    check_nn<double>(64, 22, 22, 5412, 22, 5412, 2.0, 1.0);
}

TEST(GintSmallGemm, DoubleRectangularAndGeneralScalars)
{
    check_tn<double>(13, 17, 9, 83, 23, 0.75, 0.25);
    check_tn<double>(31, 33, 64, 79, 37, -0.5, 1.0);
    check_nn<double>(19, 33, 13, 47, 35, 39, 0.75, 0.25);
}

TEST(GintSmallGemm, FloatBlasFallback)
{
    check_tn<float>(13, 13, 7, 29, 13, 1.0f, 0.0f);
    check_nn<float>(17, 13, 13, 31, 13, 37, 2.0f, 1.0f);
}
