// Autograd building blocks: Dense (linear layer), EmbeddingSum (the NNUE
// feature transformer) and ReLU, with hand-written forward and backward
// passes. Mirrors the PyTorch modules in trainer/pawnstorm_trainer/model.py.
//
// Initialization: the constructors take no seed, so every layer is seeded
// deterministically from a process-wide counter mixed with its shape - the
// same program builds the same weights every run, while identically shaped
// layers still differ. The distributions follow the Python
// reset_parameters() intent:
//   * Dense weight/bias: PyTorch nn.Linear default = Kaiming uniform with
//     a = sqrt(5), i.e. U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for both W and b.
//   * EmbeddingSum weight: N(0, 0.02) - the FT init of the reference model.
//
// backward() accumulates the parameter gradients (grad_weight / grad_bias /
// grad are never reset implicitly - call zero_grad()) and overwrites grad_in.

#include "ps/autograd.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>

#include "ps/spec.hpp"

namespace ps {
namespace {

// ---------------------------------------------------------------------------
// Deterministic seeding
// ---------------------------------------------------------------------------

// Next seed of the process-wide sequence, mixed with the layer shape.
uint64_t layer_seed(uint64_t a, uint64_t b)
{
    static std::atomic<uint64_t> counter{0};
    uint64_t h = counter.fetch_add(1, std::memory_order_relaxed) + 0x9E3779B97F4A7C15ull;
    const auto mix = [&h](uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 31;
    };
    mix(a);
    mix(b);
    return h;
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

void require_2d(const Tensor& t, const char* what)
{
    if (t.shape.size() != 2) {
        throw std::invalid_argument(std::string(what) + ": expected a 2-D tensor");
    }
}

Tensor transpose2d(const Tensor& t)
{
    require_2d(t, "transpose2d");
    Tensor out({t.cols(), t.rows()});
    for (int r = 0; r < t.rows(); ++r) {
        for (int c = 0; c < t.cols(); ++c) {
            out(c, r) = t(r, c);
        }
    }
    return out;
}

// Validates idx [batch, 2*HALF_WIDTH] and counts [batch, 2]. Only the entries
// below each count are checked - the zero-padded slots are never read.
void check_embedding_inputs(const int32_t* idx, const int16_t* counts, int batch,
                            int features)
{
    if (batch < 0) {
        throw std::invalid_argument("EmbeddingSum: batch must be non-negative");
    }
    if (idx == nullptr || counts == nullptr) {
        throw std::invalid_argument("EmbeddingSum: idx and counts must not be null");
    }
    for (int r = 0; r < batch; ++r) {
        for (int h = 0; h < 2; ++h) {
            const int count = counts[2 * r + h];
            if (count < 0 || count > HALF_WIDTH) {
                throw std::invalid_argument(
                    "EmbeddingSum: counts must be within [0, " +
                    std::to_string(HALF_WIDTH) + "] per half");
            }
            for (int k = 0; k < count; ++k) {
                const int32_t f = idx[(2 * r + h) * HALF_WIDTH + k];
                if (f < 0 || f >= features) {
                    throw std::out_of_range("EmbeddingSum: feature index out of range");
                }
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Dense: y = x * W + b
// ---------------------------------------------------------------------------

Dense::Dense(int in, int out)
    : weight({in, out}), bias({out}), grad_weight({in, out}), grad_bias({out})
{
    if (in <= 0 || out <= 0) {
        throw std::invalid_argument("Dense: in/out must be positive");
    }
    std::mt19937_64 rng(layer_seed(static_cast<uint64_t>(in), static_cast<uint64_t>(out)));
    const float bound = 1.f / std::sqrt(static_cast<float>(in));
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (float& w : weight.data) {
        w = dist(rng);
    }
    for (float& b : bias.data) {
        b = dist(rng);
    }
}

void Dense::forward(const Tensor& in, Tensor& out) const
{
    require_2d(in, "Dense::forward input");
    if (in.cols() != weight.rows()) {
        throw std::invalid_argument(
            "Dense::forward: input columns must equal weight rows");
    }
    matmul(in, weight, out);
    const int batch = out.rows();
    const int cols = out.cols();
    for (int r = 0; r < batch; ++r) {
        float* row = out.ptr() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            row[c] += bias.data[c];
        }
    }
}

void Dense::backward(const Tensor& in, const Tensor& grad_out, Tensor& grad_in)
{
    require_2d(in, "Dense::backward input");
    require_2d(grad_out, "Dense::backward grad_out");
    if (in.cols() != weight.rows() || grad_out.rows() != in.rows() ||
        grad_out.cols() != weight.cols()) {
        throw std::invalid_argument(
            "Dense::backward: expected in [B, in] and grad_out [B, out]");
    }
    // grad_weight += in^T * grad_out
    matmul_accum(transpose2d(in), grad_out, grad_weight);
    // grad_bias += colsum(grad_out)
    for (int r = 0; r < grad_out.rows(); ++r) {
        for (int c = 0; c < grad_out.cols(); ++c) {
            grad_bias.data[c] += grad_out(r, c);
        }
    }
    // grad_in = grad_out * W^T (overwritten, not accumulated)
    matmul(grad_out, transpose2d(weight), grad_in);
}

void Dense::zero_grad()
{
    grad_weight.zero();
    grad_bias.zero();
}

// ---------------------------------------------------------------------------
// EmbeddingSum: sum of the used embedding rows of both perspectives
// ---------------------------------------------------------------------------

EmbeddingSum::EmbeddingSum(int features, int out)
    : weight({features, out}), grad({features, out})
{
    if (features <= 0 || out <= 0) {
        throw std::invalid_argument("EmbeddingSum: features/out must be positive");
    }
    std::mt19937_64 rng(
        layer_seed(static_cast<uint64_t>(features), static_cast<uint64_t>(out)));
    std::normal_distribution<float> dist(0.f, 0.02f);
    for (float& w : weight.data) {
        w = dist(rng);
    }
}

void EmbeddingSum::forward(const int32_t* idx, const int16_t* counts, int batch,
                           Tensor& out) const
{
    check_embedding_inputs(idx, counts, batch, weight.rows());
    const int width = weight.cols();
    out = Tensor({batch, 2 * width});
    for (int r = 0; r < batch; ++r) {
        for (int h = 0; h < 2; ++h) {
            const int count = counts[2 * r + h];
            // out row r = [sum(stm half) | sum(opp half)].
            float* dst = out.ptr() + (static_cast<size_t>(r) * 2 + h) * width;
            for (int k = 0; k < count; ++k) {
                const int32_t f = idx[(2 * r + h) * HALF_WIDTH + k];
                const float* src = weight.ptr() + static_cast<size_t>(f) * width;
                for (int o = 0; o < width; ++o) {
                    dst[o] += src[o];
                }
            }
        }
    }
}

void EmbeddingSum::backward(const int32_t* idx, const int16_t* counts, int batch,
                            const Tensor& grad_out)
{
    check_embedding_inputs(idx, counts, batch, weight.rows());
    const int width = weight.cols();
    if (grad_out.shape.size() != 2 || grad_out.rows() != batch ||
        grad_out.cols() != 2 * width) {
        throw std::invalid_argument(
            "EmbeddingSum::backward: expected grad_out [B, 2*out]");
    }
    for (int r = 0; r < batch; ++r) {
        for (int h = 0; h < 2; ++h) {
            const int count = counts[2 * r + h];
            const float* src = grad_out.ptr() + (static_cast<size_t>(r) * 2 + h) * width;
            for (int k = 0; k < count; ++k) {
                const int32_t f = idx[(2 * r + h) * HALF_WIDTH + k];
                float* dst = grad.ptr() + static_cast<size_t>(f) * width;
                for (int o = 0; o < width; ++o) {
                    dst[o] += src[o];
                }
            }
        }
    }
}

void EmbeddingSum::zero_grad()
{
    grad.zero();
}

// ---------------------------------------------------------------------------
// ReLU
// ---------------------------------------------------------------------------

void relu_forward(const Tensor& in, Tensor& out)
{
    out = Tensor(in.shape);
    for (int i = 0; i < in.size(); ++i) {
        out.data[i] = std::max(in.data[i], 0.f);
    }
}

void relu_backward(const Tensor& in, const Tensor& grad_out, Tensor& grad_in)
{
    if (in.shape != grad_out.shape) {
        throw std::invalid_argument(
            "relu_backward: in and grad_out must have the same shape");
    }
    grad_in = Tensor(in.shape);
    for (int i = 0; i < in.size(); ++i) {
        grad_in.data[i] = in.data[i] > 0.f ? grad_out.data[i] : 0.f;
    }
}

}  // namespace ps
