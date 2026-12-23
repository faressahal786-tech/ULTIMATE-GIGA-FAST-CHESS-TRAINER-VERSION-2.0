#pragma once

// Training losses for the Pawnstorm NNUE (docs/NNUE_SPEC.md section 5).

#include <vector>

#include "ps/tensor.hpp"

namespace ps {

// Smooth-L1 value loss in centipawns, divided by 400.
// pred: [B] predictions, target: [B] targets; d(loss)/d(pred) goes to grad.
// Matches PyTorch F.smooth_l1_loss(pred, target, beta=1) / 400: the element
// loss is 0.5*x^2 for |x| < 1 and |x| - 0.5 otherwise (x = pred - target), and
// the mean over the batch is divided by 400.
float value_loss(const Tensor& pred, const std::vector<float>& target, Tensor& grad);

// Masked cross-entropy over [B, POLICY_OUT] logits with one target policy
// index (from * 64 + to) per row.  `legal_mask`, when non-null, is [B,
// POLICY_OUT] or [POLICY_OUT] (shared by the batch); a non-zero entry marks a
// legal move and illegal moves are excluded from the softmax (-inf).  A
// target that is itself illegal is clamped to the highest-logit legal move;
// a row with no legal move at all falls back to all moves legal.  The softmax
// gradient goes to grad (zero on masked-out entries).
float policy_loss_masked(const Tensor& logits, const std::vector<int>& target,
                         Tensor& grad, const Tensor* legal_mask = nullptr);

}  // namespace ps
