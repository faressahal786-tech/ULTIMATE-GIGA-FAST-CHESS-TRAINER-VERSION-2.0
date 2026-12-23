#pragma once

// AdamW and gradient-norm clipping for the Pawnstorm trainer.

#include <vector>

#include "ps/tensor.hpp"

namespace ps {

struct AdamW {
    float lr = 1e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 0.f;
    int step_count = 0;

    std::vector<Tensor> m;  // first moments, one per parameter (lazily created)
    std::vector<Tensor> v;  // second moments
    std::vector<const Tensor*> keys;  // parameter owning each m/v slot

    AdamW() = default;
    explicit AdamW(float lr, float weight_decay = 0.f, float beta1 = 0.9f,
                   float beta2 = 0.999f, float eps = 1e-8f);

    // params[k] and grads[k] must have identical shapes. `lr` overrides the
    // member when positive (pass 0 to use the configured lr).
    void step(std::vector<Tensor*> params, std::vector<Tensor*> grads, float lr);
};

// Rescales all grads in place so the global L2 norm is at most max_norm and
// returns the total norm before clipping (torch.nn.utils.clip_grad_norm_).
float clip_grad_norm(std::vector<Tensor*>& grads, float max_norm);

}  // namespace ps
