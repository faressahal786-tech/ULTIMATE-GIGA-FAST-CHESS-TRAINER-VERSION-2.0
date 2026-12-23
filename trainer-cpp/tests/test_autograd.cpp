// Tests for the autograd building blocks: Dense, EmbeddingSum and ReLU.
//
// Backward passes are checked two ways: hand-computed small examples and
// central finite differences of a scalar loss (eps = 1e-3, relative
// tolerance 1e-2). Shape errors must throw.

#include "ps/autograd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ps/check.hpp"
#include "ps/spec.hpp"
#include "ps/tensor.hpp"

namespace {

using ps::Dense;
using ps::EmbeddingSum;
using ps::Tensor;
using ps::relu_backward;
using ps::relu_forward;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

Tensor make_tensor(std::vector<int> shape, std::initializer_list<float> values)
{
    Tensor t(std::move(shape));
    CHECK_EQ(static_cast<int>(values.size()), t.size());
    int i = 0;
    for (const float v : values) {
        t.data[i++] = v;
    }
    return t;
}

float sum_mul(const Tensor& a, const Tensor& b)
{
    CHECK_EQ(a.size(), b.size());
    float s = 0.f;
    for (int i = 0; i < a.size(); ++i) {
        s += a.data[i] * b.data[i];
    }
    return s;
}

// Compares an analytic gradient with a finite-difference estimate.
void check_fd(float analytic, float numeric)
{
    const float tol = 1e-2f * std::max(1.f, std::fabs(numeric));
    CHECK_NEAR(analytic, numeric, tol);
}

// ---------------------------------------------------------------------------
// Dense
// ---------------------------------------------------------------------------

void dense_forward_matches_hand_computation()
{
    Dense layer(2, 2);
    layer.weight = make_tensor({2, 2}, {1.f, 2.f, 3.f, 4.f});
    layer.bias = make_tensor({2}, {0.5f, -1.f});
    const Tensor in = make_tensor({2, 2}, {1.f, 2.f, 3.f, 4.f});

    Tensor out;
    layer.forward(in, out);

    CHECK_EQ(out.rows(), 2);
    CHECK_EQ(out.cols(), 2);
    // row 0: [1*1 + 2*3 + 0.5, 1*2 + 2*4 - 1] = [7.5, 9]
    CHECK_NEAR(out(0, 0), 7.5f, 1e-6f);
    CHECK_NEAR(out(0, 1), 9.f, 1e-6f);
    // row 1: [3*1 + 4*3 + 0.5, 3*2 + 4*4 - 1] = [15.5, 21]
    CHECK_NEAR(out(1, 0), 15.5f, 1e-6f);
    CHECK_NEAR(out(1, 1), 21.f, 1e-6f);
}

void dense_backward_matches_hand_computation()
{
    Dense layer(2, 2);
    layer.weight = make_tensor({2, 2}, {1.f, 2.f, 3.f, 4.f});
    layer.bias = make_tensor({2}, {0.5f, -1.f});
    const Tensor in = make_tensor({2, 2}, {1.f, 2.f, 3.f, 4.f});
    const Tensor grad_out = make_tensor({2, 2}, {1.f, 0.f, 0.f, 1.f});  // identity

    Tensor grad_in;
    layer.zero_grad();
    layer.backward(in, grad_out, grad_in);

    // grad_weight = in^T * I = in^T
    CHECK_NEAR(layer.grad_weight(0, 0), 1.f, 1e-6f);
    CHECK_NEAR(layer.grad_weight(0, 1), 3.f, 1e-6f);
    CHECK_NEAR(layer.grad_weight(1, 0), 2.f, 1e-6f);
    CHECK_NEAR(layer.grad_weight(1, 1), 4.f, 1e-6f);
    // grad_bias = colsum(I) = [1, 1]
    CHECK_NEAR(layer.grad_bias.data[0], 1.f, 1e-6f);
    CHECK_NEAR(layer.grad_bias.data[1], 1.f, 1e-6f);
    // grad_in = I * W^T = W^T
    CHECK_NEAR(grad_in(0, 0), 1.f, 1e-6f);
    CHECK_NEAR(grad_in(0, 1), 3.f, 1e-6f);
    CHECK_NEAR(grad_in(1, 0), 2.f, 1e-6f);
    CHECK_NEAR(grad_in(1, 1), 4.f, 1e-6f);
}

void dense_gradients_finite_difference()
{
    Dense layer(3, 2);
    layer.weight = make_tensor({3, 2}, {0.5f, -0.3f, 0.2f, 0.7f, -0.6f, 0.4f});
    layer.bias = make_tensor({2}, {0.1f, -0.2f});
    const Tensor in = make_tensor({2, 3}, {0.3f, -0.5f, 0.8f, 0.9f, 0.2f, -0.4f});
    const Tensor grad_out = make_tensor({2, 2}, {0.7f, -0.2f, 0.5f, 0.3f});

    Tensor out;
    Tensor grad_in;
    layer.zero_grad();
    layer.forward(in, out);
    layer.backward(in, grad_out, grad_in);

    const auto loss = [&](const Tensor& x) {
        Tensor o;
        layer.forward(x, o);
        return sum_mul(o, grad_out);
    };
    const float eps = 1e-3f;

    for (int i = 0; i < layer.weight.rows(); ++i) {
        for (int j = 0; j < layer.weight.cols(); ++j) {
            const float orig = layer.weight(i, j);
            layer.weight(i, j) = orig + eps;
            const float plus = loss(in);
            layer.weight(i, j) = orig - eps;
            const float minus = loss(in);
            layer.weight(i, j) = orig;
            check_fd(layer.grad_weight(i, j), (plus - minus) / (2 * eps));
        }
    }
    for (int j = 0; j < layer.bias.size(); ++j) {
        const float orig = layer.bias.data[j];
        layer.bias.data[j] = orig + eps;
        const float plus = loss(in);
        layer.bias.data[j] = orig - eps;
        const float minus = loss(in);
        layer.bias.data[j] = orig;
        check_fd(layer.grad_bias.data[j], (plus - minus) / (2 * eps));
    }
    Tensor perturbed = in;
    for (int r = 0; r < in.rows(); ++r) {
        for (int c = 0; c < in.cols(); ++c) {
            const float orig = in(r, c);
            perturbed(r, c) = orig + eps;
            const float plus = loss(perturbed);
            perturbed(r, c) = orig - eps;
            const float minus = loss(perturbed);
            perturbed(r, c) = orig;
            check_fd(grad_in(r, c), (plus - minus) / (2 * eps));
        }
    }
}

void dense_backward_accumulates_until_zero_grad()
{
    Dense layer(2, 2);
    layer.weight = make_tensor({2, 2}, {1.f, 2.f, 3.f, 4.f});
    layer.bias = make_tensor({2}, {0.5f, -1.f});
    const Tensor in = make_tensor({2, 2}, {1.f, 2.f, 3.f, 4.f});
    const Tensor grad_out = make_tensor({2, 2}, {1.f, 0.f, 0.f, 1.f});

    Tensor grad_in;
    layer.zero_grad();
    layer.backward(in, grad_out, grad_in);
    const float gw00 = layer.grad_weight(0, 0);
    const float gb0 = layer.grad_bias.data[0];

    layer.backward(in, grad_out, grad_in);  // no zero_grad: must accumulate
    CHECK_NEAR(layer.grad_weight(0, 0), 2 * gw00, 1e-6f);
    CHECK_NEAR(layer.grad_bias.data[0], 2 * gb0, 1e-6f);

    layer.zero_grad();
    for (const float v : layer.grad_weight.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }
    for (const float v : layer.grad_bias.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }
}

void dense_init_is_sane()
{
    Dense a(8, 4);
    Dense b(8, 4);
    const float bound = 1.f / std::sqrt(8.f);
    bool nonzero = false;
    bool differs = false;
    for (int i = 0; i < a.weight.size(); ++i) {
        CHECK(std::isfinite(a.weight.data[i]));
        CHECK(std::fabs(a.weight.data[i]) <= bound);
        nonzero = nonzero || a.weight.data[i] != 0.f;
        differs = differs || a.weight.data[i] != b.weight.data[i];
    }
    CHECK(nonzero);
    CHECK(differs);  // identically shaped layers must not share weights
    for (const float v : a.bias.data) {
        CHECK(std::fabs(v) <= bound);
    }
    for (const float v : a.grad_weight.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }
    for (const float v : a.grad_bias.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }
}

void dense_shape_errors()
{
    Dense layer(3, 2);
    Tensor out;
    Tensor grad_in;
    Tensor bad_cols = Tensor({2, 4});
    Tensor vector_input = Tensor({3});
    Tensor good_in = Tensor({2, 3});
    Tensor bad_grad_cols = Tensor({2, 3});
    Tensor bad_grad_rows = Tensor({3, 2});

    CHECK_THROW(layer.forward(bad_cols, out), std::invalid_argument);
    CHECK_THROW(layer.forward(vector_input, out), std::invalid_argument);
    CHECK_THROW(layer.backward(good_in, bad_grad_cols, grad_in), std::invalid_argument);
    CHECK_THROW(layer.backward(good_in, bad_grad_rows, grad_in), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// EmbeddingSum
// ---------------------------------------------------------------------------

constexpr int kEmbedHalf = ps::HALF_WIDTH;

std::vector<int32_t> zero_idx(int batch)
{
    return std::vector<int32_t>(static_cast<size_t>(batch) * 2 * kEmbedHalf, 0);
}

void embedding_forward_matches_hand_computation()
{
    constexpr int kFeatures = 6;
    constexpr int kOut = 4;
    EmbeddingSum emb(kFeatures, kOut);
    for (int f = 0; f < kFeatures; ++f) {
        for (int o = 0; o < kOut; ++o) {
            emb.weight(f, o) = 10.f * f + o;
        }
    }

    std::vector<int32_t> idx = zero_idx(2);
    std::vector<int16_t> counts(4, 0);
    // row 0: stm = {3, 1}, opp = {5}; padding slots hold junk.
    counts[0] = 2;
    counts[1] = 1;
    idx[0] = 3;
    idx[1] = 1;
    idx[2] = 4;  // padding: beyond counts[0], must be ignored
    idx[kEmbedHalf] = 5;
    // row 1: stm = {3}, opp = {5, 1}.
    counts[2] = 1;
    counts[3] = 2;
    idx[2 * kEmbedHalf] = 3;
    idx[2 * kEmbedHalf + kEmbedHalf] = 5;
    idx[2 * kEmbedHalf + kEmbedHalf + 1] = 1;

    Tensor out;
    emb.forward(idx.data(), counts.data(), 2, out);

    CHECK_EQ(out.rows(), 2);
    CHECK_EQ(out.cols(), 2 * kOut);
    for (int o = 0; o < kOut; ++o) {
        CHECK_NEAR(out(0, o), 40.f + 2.f * o, 1e-5f);        // w3 + w1
        CHECK_NEAR(out(0, kOut + o), 50.f + o, 1e-5f);       // w5
        CHECK_NEAR(out(1, o), 30.f + o, 1e-5f);              // w3
        CHECK_NEAR(out(1, kOut + o), 60.f + 2.f * o, 1e-5f); // w5 + w1
    }
}

void embedding_backward_matches_hand_computation()
{
    constexpr int kFeatures = 6;
    constexpr int kOut = 4;
    EmbeddingSum emb(kFeatures, kOut);
    for (int f = 0; f < kFeatures; ++f) {
        for (int o = 0; o < kOut; ++o) {
            emb.weight(f, o) = 10.f * f + o;
        }
    }

    std::vector<int32_t> idx = zero_idx(2);
    std::vector<int16_t> counts(4, 0);
    counts[0] = 2;
    counts[1] = 1;
    idx[0] = 3;
    idx[1] = 1;
    idx[2] = 4;  // padding: must not receive gradient
    idx[kEmbedHalf] = 5;
    counts[2] = 1;
    counts[3] = 2;
    idx[2 * kEmbedHalf] = 3;
    idx[2 * kEmbedHalf + kEmbedHalf] = 5;
    idx[2 * kEmbedHalf + kEmbedHalf + 1] = 1;

    const Tensor grad_out({2, 2 * kOut}, 1.f);  // all ones
    emb.zero_grad();
    emb.backward(idx.data(), counts.data(), 2, grad_out);

    // Feature 3, 1 and 5 are each used twice; everything else (incl. the
    // padding index 4) gets no gradient.
    for (int f = 0; f < kFeatures; ++f) {
        const float expected = (f == 3 || f == 1 || f == 5) ? 2.f : 0.f;
        for (int o = 0; o < kOut; ++o) {
            CHECK_NEAR(emb.grad(f, o), expected, 1e-6f);
        }
    }

    emb.zero_grad();
    for (const float v : emb.grad.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }
}

void embedding_gradients_finite_difference()
{
    constexpr int kFeatures = 5;
    constexpr int kOut = 3;
    EmbeddingSum emb(kFeatures, kOut);
    for (int f = 0; f < kFeatures; ++f) {
        for (int o = 0; o < kOut; ++o) {
            emb.weight(f, o) = 0.1f * (f + 1) - 0.03f * o + 0.01f * f * o;
        }
    }

    std::vector<int32_t> idx = zero_idx(1);
    std::vector<int16_t> counts(2, 0);
    counts[0] = 3;
    counts[1] = 2;
    idx[0] = 2;
    idx[1] = 4;
    idx[2] = 2;  // feature 2 twice in one perspective
    idx[3] = 1;  // padding: must be ignored
    idx[kEmbedHalf] = 0;
    idx[kEmbedHalf + 1] = 4;

    const Tensor grad_out = make_tensor({1, 2 * kOut},
                                       {0.5f, -1.f, 0.25f, 0.75f, -0.5f, 1.5f});
    Tensor out;
    emb.zero_grad();
    emb.forward(idx.data(), counts.data(), 1, out);
    emb.backward(idx.data(), counts.data(), 1, grad_out);

    const auto loss = [&]() {
        Tensor o;
        emb.forward(idx.data(), counts.data(), 1, o);
        return sum_mul(o, grad_out);
    };
    const float eps = 1e-3f;
    for (int f = 0; f < kFeatures; ++f) {
        for (int o = 0; o < kOut; ++o) {
            const float orig = emb.weight(f, o);
            emb.weight(f, o) = orig + eps;
            const float plus = loss();
            emb.weight(f, o) = orig - eps;
            const float minus = loss();
            emb.weight(f, o) = orig;
            check_fd(emb.grad(f, o), (plus - minus) / (2 * eps));
        }
    }
}

void embedding_init_is_sane()
{
    EmbeddingSum emb(100, 16);
    bool nonzero = false;
    for (const float v : emb.weight.data) {
        CHECK(std::isfinite(v));
        CHECK(std::fabs(v) < 0.1f);  // 5 sigma of N(0, 0.02)
        nonzero = nonzero || v != 0.f;
    }
    CHECK(nonzero);
    for (const float v : emb.grad.data) {
        CHECK_NEAR(v, 0.f, 0.f);
    }
}

void embedding_shape_errors()
{
    EmbeddingSum emb(6, 4);
    std::vector<int32_t> idx = zero_idx(1);
    std::vector<int16_t> counts(2, 0);
    Tensor out;

    counts[0] = kEmbedHalf + 1;
    CHECK_THROW(emb.forward(idx.data(), counts.data(), 1, out), std::invalid_argument);
    counts[0] = -1;
    CHECK_THROW(emb.forward(idx.data(), counts.data(), 1, out), std::invalid_argument);

    counts[0] = 1;
    idx[0] = 6;  // >= features
    CHECK_THROW(emb.forward(idx.data(), counts.data(), 1, out), std::out_of_range);
    idx[0] = -1;
    CHECK_THROW(emb.forward(idx.data(), counts.data(), 1, out), std::out_of_range);
    idx[0] = 0;

    Tensor bad_cols = Tensor({1, 7});
    CHECK_THROW(emb.backward(idx.data(), counts.data(), 1, bad_cols),
                std::invalid_argument);
    Tensor bad_batch = Tensor({2, 8});
    CHECK_THROW(emb.backward(idx.data(), counts.data(), 1, bad_batch),
                std::invalid_argument);
}

// ---------------------------------------------------------------------------
// ReLU
// ---------------------------------------------------------------------------

void relu_forward_backward_matches_hand_computation()
{
    const Tensor in = make_tensor({5}, {-1.f, 0.f, 2.f, 0.5f, -0.25f});
    Tensor out;
    relu_forward(in, out);
    CHECK_EQ(out.size(), 5);
    CHECK_NEAR(out.data[0], 0.f, 0.f);
    CHECK_NEAR(out.data[1], 0.f, 0.f);
    CHECK_NEAR(out.data[2], 2.f, 0.f);
    CHECK_NEAR(out.data[3], 0.5f, 0.f);
    CHECK_NEAR(out.data[4], 0.f, 0.f);

    const Tensor grad_out = make_tensor({5}, {1.f, 2.f, 3.f, 4.f, 5.f});
    Tensor grad_in;
    relu_backward(in, grad_out, grad_in);
    CHECK_NEAR(grad_in.data[0], 0.f, 0.f);
    CHECK_NEAR(grad_in.data[1], 0.f, 0.f);
    CHECK_NEAR(grad_in.data[2], 3.f, 0.f);
    CHECK_NEAR(grad_in.data[3], 4.f, 0.f);
    CHECK_NEAR(grad_in.data[4], 0.f, 0.f);
}

void relu_gradients_finite_difference()
{
    const Tensor in = make_tensor({2, 3}, {-0.7f, 0.2f, 1.3f, -0.1f, 0.9f, 0.4f});
    const Tensor grad_out = make_tensor({2, 3}, {0.3f, -0.5f, 0.7f, 1.1f, -0.2f, 0.9f});

    Tensor out;
    Tensor grad_in;
    relu_forward(in, out);
    relu_backward(in, grad_out, grad_in);

    const auto loss = [&](const Tensor& x) {
        Tensor o;
        relu_forward(x, o);
        return sum_mul(o, grad_out);
    };
    const float eps = 1e-3f;
    Tensor perturbed = in;
    for (int i = 0; i < in.size(); ++i) {
        const float orig = in.data[i];
        perturbed.data[i] = orig + eps;
        const float plus = loss(perturbed);
        perturbed.data[i] = orig - eps;
        const float minus = loss(perturbed);
        perturbed.data[i] = orig;
        check_fd(grad_in.data[i], (plus - minus) / (2 * eps));
    }
}

void relu_shape_errors()
{
    Tensor a = Tensor({3});
    Tensor b = Tensor({2});
    Tensor grad_in;
    CHECK_THROW(relu_backward(a, b, grad_in), std::invalid_argument);
}

}  // namespace

RUN_TEST(dense_forward_matches_hand_computation)
RUN_TEST(dense_backward_matches_hand_computation)
RUN_TEST(dense_gradients_finite_difference)
RUN_TEST(dense_backward_accumulates_until_zero_grad)
RUN_TEST(dense_init_is_sane)
RUN_TEST(dense_shape_errors)
RUN_TEST(embedding_forward_matches_hand_computation)
RUN_TEST(embedding_backward_matches_hand_computation)
RUN_TEST(embedding_gradients_finite_difference)
RUN_TEST(embedding_init_is_sane)
RUN_TEST(embedding_shape_errors)
RUN_TEST(relu_forward_backward_matches_hand_computation)
RUN_TEST(relu_gradients_finite_difference)
RUN_TEST(relu_shape_errors)
