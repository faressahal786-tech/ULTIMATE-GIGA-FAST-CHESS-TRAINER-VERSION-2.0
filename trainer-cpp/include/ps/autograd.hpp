#pragma once

// Float autograd building blocks for the exact Pawnstorm architecture:
// a shared embedding-sum feature transformer and dense (linear) layers.
// This is a hand-written mirror of the PyTorch modules in
// trainer/pawnstorm_trainer/model.py - no external library.

#include <cstdint>

#include "ps/tensor.hpp"

namespace ps {

// y = x * W + b with W [in, out] and b [out].
struct Dense {
    Tensor weight;       // [in, out]
    Tensor bias;         // [out]
    Tensor grad_weight;  // [in, out], accumulated by backward()
    Tensor grad_bias;    // [out], accumulated by backward()

    Dense(int in, int out);

    void forward(const Tensor& in, Tensor& out) const;
    void backward(const Tensor& in, const Tensor& grad_out, Tensor& grad_in);
    void zero_grad();
};

// Sum of embedding rows - the NNUE feature transformer, shared by both
// perspectives. Rows are indexed by HalfKA2 feature index.
struct EmbeddingSum {
    Tensor weight;  // [features, out]
    Tensor grad;    // [features, out], accumulated by backward()

    EmbeddingSum(int features, int out);

    // idx: [B, 2*half] (stm half first), counts: [B, 2] valid entries per
    // half; out: [B, 2*out] = [sum(stm) | sum(opp)].
    void forward(const int32_t* idx, const int16_t* counts, int batch, Tensor& out) const;
    void backward(const int32_t* idx, const int16_t* counts, int batch, const Tensor& grad_out);
    void zero_grad();
};

void relu_forward(const Tensor& in, Tensor& out);
void relu_backward(const Tensor& in, const Tensor& grad_out, Tensor& grad_in);

}  // namespace ps
