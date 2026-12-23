// Training losses: smooth-L1 value loss (centipawns / 400) and masked
// softmax cross-entropy for the policy head.
//
// Both functions mirror PyTorch's autograd of
//     F.smooth_l1_loss(pred, target, beta=1.0) / 400.0
//     F.cross_entropy(logits, target)
// i.e. the reductions are means over the batch, so every per-sample gradient
// is divided by B.  The policy softmax subtracts the row maximum (stable
// log-sum-exp), exactly like torch, so the results agree to float rounding.

#include "ps/loss.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ps {

namespace {

constexpr float VALUE_DIVISOR = 400.f;  // centipawn target scale (spec.hpp)
constexpr float SMOOTH_L1_BETA = 1.f;

// Prepares `grad` to hold d(loss)/d(input) for an input of the given shape.
void prepare_grad(const Tensor& input, Tensor& grad)
{
    if (grad.shape != input.shape || grad.data.size() != input.data.size()) {
        grad.shape = input.shape;
        grad.data.resize(input.data.size());
    }
}

}  // namespace

float value_loss(const Tensor& pred, const std::vector<float>& target, Tensor& grad)
{
    const int batch = pred.size();
    if (static_cast<int>(target.size()) != batch) {
        throw std::invalid_argument(
            "value_loss: pred and target must have the same number of elements");
    }
    prepare_grad(pred, grad);
    if (batch == 0) {
        return 0.f;
    }

    const float grad_scale = 1.f / (VALUE_DIVISOR * static_cast<float>(batch));
    double total = 0.0;
    for (int i = 0; i < batch; ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        const float diff = pred.data[k] - target[k];
        const float abs_diff = std::fabs(diff);
        if (abs_diff < SMOOTH_L1_BETA) {
            total += 0.5 * static_cast<double>(diff) * static_cast<double>(diff);
            grad.data[k] = diff * grad_scale;
        } else {
            total += static_cast<double>(abs_diff) - 0.5 * SMOOTH_L1_BETA;
            grad.data[k] = std::copysign(1.f, diff) * grad_scale;
        }
    }
    return static_cast<float>(total / static_cast<double>(batch) /
                              static_cast<double>(VALUE_DIVISOR));
}

float policy_loss_masked(const Tensor& logits, const std::vector<int>& target,
                         Tensor& grad, const Tensor* legal_mask)
{
    if (logits.shape.size() != 2) {
        throw std::invalid_argument(
            "policy_loss_masked: logits must be a 2-D [B, C] tensor");
    }
    const int batch = logits.rows();
    const int classes = logits.cols();
    if (classes <= 0) {
        throw std::invalid_argument(
            "policy_loss_masked: logits must have at least one class");
    }
    if (static_cast<int>(target.size()) != batch) {
        throw std::invalid_argument(
            "policy_loss_masked: target must have one index per row");
    }

    // The mask is shared when it holds one row of entries, per-row when it
    // holds B rows.  (For B == 1 both readings are identical.)
    bool per_row_mask = false;
    bool has_mask = legal_mask != nullptr && legal_mask->size() != 0;
    if (has_mask) {
        const long long mask_size = legal_mask->size();
        const long long full = static_cast<long long>(batch) * classes;
        if (mask_size == classes) {
            per_row_mask = false;
        } else if (mask_size == full) {
            per_row_mask = true;
        } else {
            throw std::invalid_argument(
                "policy_loss_masked: legal_mask must be [C] or [B, C]");
        }
    }

    prepare_grad(logits, grad);
    if (batch == 0) {
        return 0.f;
    }

    const float inv_batch = 1.f / static_cast<float>(batch);
    double total = 0.0;
    for (int r = 0; r < batch; ++r) {
        const std::size_t row_off =
            static_cast<std::size_t>(r) * static_cast<std::size_t>(classes);
        const float* row = logits.data.data() + row_off;
        float* grow = grad.data.data() + row_off;

        const float* mask_row = nullptr;
        if (has_mask) {
            mask_row = legal_mask->data.data() +
                       (per_row_mask ? row_off : std::size_t{0});
            // A row with nothing legal falls back to all moves legal rather
            // than producing an all -inf softmax.
            bool any_legal = false;
            for (int c = 0; c < classes; ++c) {
                if (mask_row[c] != 0.f) {
                    any_legal = true;
                    break;
                }
            }
            if (!any_legal) {
                mask_row = nullptr;
            }
        }

        // Row maximum over the legal entries and its argmax (the clamp
        // target when the given target move is illegal).
        float max_logit = -std::numeric_limits<float>::infinity();
        int best = 0;
        for (int c = 0; c < classes; ++c) {
            if (mask_row != nullptr && mask_row[c] == 0.f) {
                continue;
            }
            if (row[c] > max_logit) {
                max_logit = row[c];
                best = c;
            }
        }

        int t = target[static_cast<std::size_t>(r)];
        if (t < 0 || t >= classes) {
            throw std::invalid_argument(
                "policy_loss_masked: target index out of range");
        }
        if (mask_row != nullptr && mask_row[t] == 0.f) {
            t = best;  // illegal target: clamp to the best legal move
        }
        // Saved before the exp pass below overwrites the row when grad
        // aliases logits.
        const float target_logit = row[t];

        // exp(x - max) over the legal entries, stored in the gradient row.
        float sum = 0.f;
        for (int c = 0; c < classes; ++c) {
            if (mask_row != nullptr && mask_row[c] == 0.f) {
                grow[c] = 0.f;
                continue;
            }
            grow[c] = std::exp(row[c] - max_logit);
            sum += grow[c];
        }

        if (!std::isfinite(max_logit) || sum <= 0.f) {
            // Degenerate row (every legal logit is -inf, or the max is NaN):
            // use a uniform distribution over the legal entries, i.e.
            // loss = log(n_legal).
            int n_legal = 0;
            for (int c = 0; c < classes; ++c) {
                if (mask_row == nullptr || mask_row[c] != 0.f) {
                    ++n_legal;
                }
            }
            const float p = 1.f / static_cast<float>(n_legal);
            total += std::log(static_cast<double>(n_legal));
            for (int c = 0; c < classes; ++c) {
                if (mask_row != nullptr && mask_row[c] == 0.f) {
                    grow[c] = 0.f;
                    continue;
                }
                grow[c] = (p - (c == t ? 1.f : 0.f)) * inv_batch;
            }
            continue;
        }

        const float inv_sum = 1.f / sum;
        total += static_cast<double>(max_logit) +
                 std::log(static_cast<double>(sum)) -
                 static_cast<double>(target_logit);
        for (int c = 0; c < classes; ++c) {
            if (mask_row != nullptr && mask_row[c] == 0.f) {
                grow[c] = 0.f;
                continue;
            }
            grow[c] = (grow[c] * inv_sum - (c == t ? 1.f : 0.f)) * inv_batch;
        }
    }
    return static_cast<float>(total / static_cast<double>(batch));
}

}  // namespace ps
