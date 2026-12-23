#pragma once

// Float NNUE used for training - the hand-written C++ mirror of the
// PyTorch PawnstormNet (docs/NNUE_SPEC.md section 6,
// trainer/pawnstorm_trainer/model.py). Exported to the integer .psw format
// by psw.hpp.
//
// Checkpoint format ("PSCK", written by save(), read by load()); integers are
// u32/i32 and floats IEEE-754 binary32, both in native little-endian order:
//
//   char magic[4]        "PSCK"
//   u32  version         1
//   u32  tensor_count    10
//   repeat tensor_count times:
//     u32 rank
//     i32 dims[rank]
//     f32 data[dims[0] * ... * dims[rank - 1]]
//
// Tensors are stored in this order:
//   ft.weight       [FEATURES, FT_OUT]        ft_bias        [FT_OUT]
//   value_h1.weight [2*FT_OUT, VALUE_HIDDEN]   value_h1.bias  [VALUE_HIDDEN]
//   value_h2.weight [VALUE_HIDDEN, 1]          value_h2.bias  [1]
//   policy_h1.weight[2*FT_OUT, POLICY_HIDDEN]  policy_h1.bias [POLICY_HIDDEN]
//   policy_h2.weight[POLICY_HIDDEN, POLICY_OUT] policy_h2.bias[POLICY_OUT]
//
// The roundtrip is bit-exact; load() throws std::runtime_error when the
// magic, version, tensor count, shape or payload length does not match.

#include <cstdint>
#include <string>
#include <vector>

#include "ps/autograd.hpp"
#include "ps/spec.hpp"
#include "ps/tensor.hpp"

namespace ps {

struct PawnstormNet {
    EmbeddingSum ft{FEATURES, FT_OUT};  // shared HalfKA2 transformer
    Tensor ft_bias;                     // [FT_OUT]
    Tensor ft_bias_grad;                // [FT_OUT]

    Dense value_h1{2 * FT_OUT, VALUE_HIDDEN};
    Dense value_h2{VALUE_HIDDEN, 1};
    Dense policy_h1{2 * FT_OUT, POLICY_HIDDEN};
    Dense policy_h2{POLICY_HIDDEN, POLICY_OUT};

    explicit PawnstormNet(uint64_t seed);

    // idx: [batch, 64] HalfKA2 indices, counts: [batch, 2].
    // value: [batch] centipawns, logits: [batch, POLICY_OUT].
    void forward(const int32_t* idx, const int16_t* counts, int batch,
                 Tensor& value, Tensor& logits);

    // Backpropagates through the last forward(); accumulates parameter grads.
    // grad_value: [batch] (or [batch, 1]), grad_logits: [batch, POLICY_OUT].
    void backward(const Tensor& grad_value, const Tensor& grad_logits);

    void zero_grad();

    // Saved inputs and activations of the last forward(), consumed by
    // backward(). last_batch == -1 means forward() has not run yet.
    std::vector<int32_t> last_idx;     // [batch, 2*HALF_WIDTH] copy
    std::vector<int16_t> last_counts;  // [batch, 2] copy
    int last_batch = -1;
    Tensor ft_pre;         // [batch, 2*FT_OUT] FT sums + ft_bias, pre-clamp
    Tensor ft_act;         // [batch, 2*FT_OUT] clamped activations [0, ACT_MAX]
    Tensor value_h1_pre;   // [batch, VALUE_HIDDEN] pre-ReLU
    Tensor value_h1_act;   // [batch, VALUE_HIDDEN] post-ReLU
    Tensor policy_h1_pre;  // [batch, POLICY_HIDDEN] pre-ReLU
    Tensor policy_h1_act;  // [batch, POLICY_HIDDEN] post-ReLU

    // Checkpoint of the float weights (PSCK format documented at the top).
    void save(const std::string& path) const;
    static PawnstormNet load(const std::string& path);
};

}  // namespace ps
