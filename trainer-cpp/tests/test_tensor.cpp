// Tests for the tensor primitives: construction/access, matmul against a
// naive reference, matmul_accum, dimension checks, dot/axpy and row softmax.

#include "ps/check.hpp"
#include "ps/tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

ps::Tensor random_tensor(std::vector<int> shape, std::mt19937& rng,
                         float lo = -1.f, float hi = 1.f)
{
    ps::Tensor t(std::move(shape));
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& v : t.data) {
        v = dist(rng);
    }
    return t;
}

// Reference [M,K] x [K,N] product with the textbook triple loop.
std::vector<float> naive_matmul(const ps::Tensor& a, const ps::Tensor& b, int M,
                               int K, int N)
{
    std::vector<float> out(static_cast<std::size_t>(M) * static_cast<std::size_t>(N), 0.f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.f;
            for (int k = 0; k < K; ++k) {
                sum += a.data[static_cast<std::size_t>(i) * K + k] *
                       b.data[static_cast<std::size_t>(k) * N + j];
            }
            out[static_cast<std::size_t>(i) * N + j] = sum;
        }
    }
    return out;
}

void check_matmul_case(int M, int K, int N, std::mt19937& rng, double eps = 1e-4)
{
    const ps::Tensor a = random_tensor({M, K}, rng);
    const ps::Tensor b = random_tensor({K, N}, rng);
    ps::Tensor out;  // default-constructed: matmul must size it
    ps::matmul(a, b, out);
    CHECK_EQ(out.rows(), M);
    CHECK_EQ(out.cols(), N);
    CHECK_EQ(out.size(), M * N);
    const std::vector<float> ref = naive_matmul(a, b, M, K, N);
    for (int i = 0; i < M * N; ++i) {
        CHECK_NEAR(out.data[static_cast<std::size_t>(i)],
                   ref[static_cast<std::size_t>(i)], eps);
    }
}

void construction_and_access()
{
    ps::Tensor t({2, 3}, 1.5f);
    CHECK_EQ(t.size(), 6);
    CHECK_EQ(t.rows(), 2);
    CHECK_EQ(t.cols(), 3);
    CHECK_EQ(t.data.size(), std::size_t{6});
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            CHECK_NEAR(t(r, c), 1.5f, 0.f);
        }
    }

    t(1, 2) = -4.f;  // row-major: element (1, 2) is data[1 * 3 + 2]
    CHECK_NEAR(t.data[5], -4.f, 0.f);
    CHECK_NEAR(t(1, 2), -4.f, 0.f);

    t.zero();
    for (const float v : t.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }

    t.fill(2.5f);
    for (const float v : t.data) {
        CHECK_NEAR(v, 2.5f, 0.f);
    }

    CHECK(t.ptr() == t.data.data());
    const ps::Tensor& ct = t;
    CHECK(ct.ptr() == t.data.data());

    // 1-D tensors: rows are elements, one column.
    ps::Tensor v({5});
    CHECK_EQ(v.rows(), 5);
    CHECK_EQ(v.cols(), 1);
    CHECK_EQ(v.size(), 5);

    // Default tensor: empty shape.
    const ps::Tensor empty;
    CHECK_EQ(empty.size(), 0);
    CHECK_EQ(empty.rows(), 0);

    CHECK_THROW(ps::Tensor(std::vector<int>{2, -1}), std::invalid_argument);
}

void matmul_matches_naive()
{
    std::mt19937 rng(12345);
    check_matmul_case(3, 5, 4, rng);   // non-square everywhere
    check_matmul_case(1, 7, 1, rng);   // single row / column
    check_matmul_case(9, 1, 6, rng);   // K == 1
    check_matmul_case(17, 13, 9, rng); // odd sizes
    check_matmul_case(8, 8, 8, rng);   // square
}

// Sizes that exercise the register-blocked kernel and its row/column tails,
// including one product above the threshold where matmul goes multithreaded.
void matmul_matches_naive_large()
{
    std::mt19937 rng(999);
    check_matmul_case(13, 21, 37, rng, 1e-5);   // every tail: 1 row block + 5 cols
    check_matmul_case(64, 128, 96, rng, 1e-5);  // full 4x16 tiles
    check_matmul_case(256, 32, 128, rng, 1e-5); // multithreaded path
}

// out may alias an input: matmul copies the operand first.
void matmul_supports_aliased_output()
{
    std::mt19937 rng(31);
    ps::Tensor a = random_tensor({6, 5}, rng);
    const ps::Tensor b = random_tensor({5, 4}, rng);
    const std::vector<float> expected = naive_matmul(a, b, 6, 5, 4);

    ps::matmul(a, b, a);  // a = a * b, overwriting a

    CHECK_EQ(a.rows(), 6);
    CHECK_EQ(a.cols(), 4);
    for (int i = 0; i < 24; ++i) {
        CHECK_NEAR(a.data[static_cast<std::size_t>(i)],
                   expected[static_cast<std::size_t>(i)], 1e-5);
    }
}

void matmul_accum_adds() {
    std::mt19937 rng(777);
    const ps::Tensor a = random_tensor({4, 3}, rng);
    const ps::Tensor b = random_tensor({3, 5}, rng);
    const ps::Tensor initial = random_tensor({4, 5}, rng);
    ps::Tensor out = initial;

    ps::matmul_accum(a, b, out);

    const std::vector<float> prod = naive_matmul(a, b, 4, 3, 5);
    CHECK_EQ(out.rows(), 4);
    CHECK_EQ(out.cols(), 5);
    for (int i = 0; i < 20; ++i) {
        CHECK_NEAR(out.data[static_cast<std::size_t>(i)],
                   initial.data[static_cast<std::size_t>(i)] +
                       prod[static_cast<std::size_t>(i)],
                   1e-4);
    }
}

// Accumulate into pre-filled C through the register-blocked kernel (rows and
// columns not multiples of its tile, so the tails run too).
void matmul_accum_large()
{
    std::mt19937 rng(4242);
    const int M = 13, K = 20, N = 40;
    const ps::Tensor a = random_tensor({M, K}, rng);
    const ps::Tensor b = random_tensor({K, N}, rng);
    ps::Tensor out = random_tensor({M, N}, rng);
    const ps::Tensor initial = out;

    ps::matmul_accum(a, b, out);

    const std::vector<float> prod = naive_matmul(a, b, M, K, N);
    for (int i = 0; i < M * N; ++i) {
        CHECK_NEAR(out.data[static_cast<std::size_t>(i)],
                   initial.data[static_cast<std::size_t>(i)] +
                       prod[static_cast<std::size_t>(i)],
                   1e-4);
    }
}

void matmul_rejects_bad_dimensions()
{
    const ps::Tensor a({2, 3});
    const ps::Tensor b({4, 2});  // inner dims 3 != 4
    ps::Tensor out;
    CHECK_THROW(ps::matmul(a, b, out), std::invalid_argument);
    CHECK_THROW(ps::matmul_accum(a, b, out), std::invalid_argument);

    const ps::Tensor c({3, 4});
    ps::matmul(a, c, out);  // out is resized
    CHECK_EQ(out.rows(), 2);
    CHECK_EQ(out.cols(), 4);

    ps::Tensor bad_out({2, 3});  // must be [2, 4] for a * c
    CHECK_THROW(ps::matmul_accum(a, c, bad_out), std::invalid_argument);

    const ps::Tensor rank3({2, 2, 2});
    CHECK_THROW(ps::matmul(rank3, rank3, out), std::invalid_argument);
}

void dot_and_add_scaled()
{
    const std::vector<float> a = {1.f, -2.f, 3.f, 0.5f};
    const std::vector<float> b = {4.f, 5.f, -6.f, 2.f};
    float expected = 0.f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        expected += a[i] * b[i];
    }
    CHECK_NEAR(ps::dot_f32(a.data(), b.data(), 4), expected, 1e-6);
    CHECK_NEAR(ps::dot_f32(a.data(), b.data(), 0), 0.f, 0.f);
    CHECK_NEAR(ps::dot_f32(a.data(), b.data(), -3), 0.f, 0.f);

    const std::vector<float> initial = {1.f, 2.f, 3.f, 4.f};
    std::vector<float> dst = initial;
    ps::add_scaled(dst.data(), b.data(), 0.5f, 4);
    for (std::size_t i = 0; i < dst.size(); ++i) {
        CHECK_NEAR(dst[i], initial[i] + 0.5f * b[i], 1e-6);
    }

    // Element-wise, so dst == src is safe: v becomes (1 + s) * v.
    std::vector<float> v = {1.f, -2.f, 0.5f};
    ps::add_scaled(v.data(), v.data(), 2.f, 3);
    CHECK_NEAR(v[0], 3.f, 1e-6);
    CHECK_NEAR(v[1], -6.f, 1e-6);
    CHECK_NEAR(v[2], 1.5f, 1e-6);
}

std::vector<float> naive_softmax_row(const float* row, int n)
{
    const float max_val = *std::max_element(row, row + n);
    std::vector<float> out(static_cast<std::size_t>(n));
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] = std::exp(row[i] - max_val);
        sum += out[static_cast<std::size_t>(i)];
    }
    for (float& v : out) {
        v /= sum;
    }
    return out;
}

void softmax_rows_matches_reference()
{
    const int cols = 4;
    ps::Tensor x({2, cols});
    x.data = {1.f, 2.f, 3.f, 4.f,
              -1.f, 0.f, 5.f, 2.f};
    const ps::Tensor original = x;

    ps::softmax_rows(x);

    for (int r = 0; r < 2; ++r) {
        const std::vector<float> ref =
            naive_softmax_row(original.data.data() + r * cols, cols);
        float sum = 0.f;
        for (int c = 0; c < cols; ++c) {
            const float v = x(r, c);
            CHECK_NEAR(v, ref[static_cast<std::size_t>(c)], 1e-6);
            sum += v;
        }
        CHECK_NEAR(sum, 1.f, 1e-6);
    }
}

void softmax_rows_is_stable()
{
    // Large logits would overflow exp() without the max subtraction.
    ps::Tensor x({1, 3});
    x.data = {1000.f, 1001.f, 1002.f};
    ps::softmax_rows(x);
    CHECK(std::isfinite(x(0, 0)));
    CHECK(std::isfinite(x(0, 1)));
    CHECK(std::isfinite(x(0, 2)));
    CHECK_NEAR(x(0, 0) + x(0, 1) + x(0, 2), 1.f, 1e-6);
    CHECK(x(0, 2) > x(0, 1));
    CHECK(x(0, 1) > x(0, 0));

    // Equal logits give a uniform row.
    ps::Tensor equal({2, 3}, 5.f);
    ps::softmax_rows(equal);
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 3; ++c) {
            CHECK_NEAR(equal(r, c), 1.f / 3.f, 1e-6);
        }
    }

    // A single column is trivially 1.
    ps::Tensor column({3, 1});
    column.data = {2.f, -1.f, 8.f};
    ps::softmax_rows(column);
    for (int r = 0; r < 3; ++r) {
        CHECK_NEAR(column(r, 0), 1.f, 0.f);
    }
}

void zero_sized_edge_cases()
{
    const ps::Tensor zero_cols({3, 0});
    CHECK_EQ(zero_cols.size(), 0);
    CHECK_EQ(zero_cols.rows(), 3);
    CHECK_EQ(zero_cols.cols(), 0);

    // [2,0] x [0,3] -> [2,3] zeros (empty inner dimension).
    const ps::Tensor a({2, 0});
    const ps::Tensor b({0, 3});
    ps::Tensor out;
    ps::matmul(a, b, out);
    CHECK_EQ(out.rows(), 2);
    CHECK_EQ(out.cols(), 3);
    for (int i = 0; i < 6; ++i) {
        CHECK_NEAR(out.data[static_cast<std::size_t>(i)], 0.f, 0.f);
    }

    ps::Tensor acc({2, 3}, 1.f);
    ps::matmul_accum(a, b, acc);  // adds nothing
    for (int i = 0; i < 6; ++i) {
        CHECK_NEAR(acc.data[static_cast<std::size_t>(i)], 1.f, 0.f);
    }

    // [0,5] x [5,4] -> [0,4].
    const ps::Tensor c({0, 5});
    const ps::Tensor d({5, 4});
    ps::matmul(c, d, out);
    CHECK_EQ(out.rows(), 0);
    CHECK_EQ(out.cols(), 4);
    CHECK_EQ(out.size(), 0);

    // [5,4] x [4,0] -> [5,0].
    ps::matmul(d, ps::Tensor({4, 0}), out);
    CHECK_EQ(out.rows(), 5);
    CHECK_EQ(out.cols(), 0);
    CHECK_EQ(out.size(), 0);

    ps::Tensor s({0, 3});
    ps::softmax_rows(s);  // must not crash
    CHECK_EQ(s.size(), 0);
}

// Opt-in micro-benchmark: PS_BENCH=1 prints ns/row and Gop/s for the shapes a
// training step hits. Skipped by default so the suite stays fast.
void matmul_timing()
{
    const char* env = std::getenv("PS_BENCH");
    if (env == nullptr || std::atoi(env) == 0) {
        return;
    }
    std::mt19937 rng(2024);
    const int shapes[][3] = {{512, 256, 32}, {64, 512, 64}, {64, 64, 4096}};
    for (const auto& s : shapes) {
        const int M = s[0], K = s[1], N = s[2];
        const ps::Tensor a = random_tensor({M, K}, rng);
        const ps::Tensor b = random_tensor({K, N}, rng);
        ps::Tensor out;
        ps::matmul(a, b, out);  // warm up
        double best_ms = 1e300;
        for (int rep = 0; rep < 9; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            ps::matmul(a, b, out);
            const auto t1 = std::chrono::steady_clock::now();
            best_ms = std::min(
                best_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double ops = static_cast<double>(M) * K * N;
        std::printf("[bench] matmul [%d,%d]x[%d,%d]: %8.3f ms  %6.2f Gop/s  %8.1f ns/row\n",
                    M, K, K, N, best_ms, ops / best_ms / 1e6, best_ms * 1e6 / M);
    }
}

}  // namespace

RUN_TEST(construction_and_access)
RUN_TEST(matmul_matches_naive)
RUN_TEST(matmul_matches_naive_large)
RUN_TEST(matmul_supports_aliased_output)
RUN_TEST(matmul_accum_adds)
RUN_TEST(matmul_accum_large)
RUN_TEST(matmul_rejects_bad_dimensions)
RUN_TEST(dot_and_add_scaled)
RUN_TEST(softmax_rows_matches_reference)
RUN_TEST(softmax_rows_is_stable)
RUN_TEST(zero_sized_edge_cases)
RUN_TEST(matmul_timing)
