// AdamW (torch.optim.AdamW update) and global gradient-norm clipping.
//
// AdamW keeps one (m, v) pair per parameter tensor. The pairs are keyed by the
// parameter's address (keys), so passing the same tensor again on a later call
// continues its own moments, and every other tensor keeps its state untouched.
// The bias-correction step counter is shared by the whole optimizer, matching
// one optimizer.step() per training step in torch.
//
// Both kernels are element-wise, so they split into fixed-size chunks that run
// on the worker pool from tensor.cpp (the FT weight alone is 11.5M elements).
// Every element keeps the exact scalar math of the single-threaded version -
// chunking only decides who processes it - so results are bit-identical
// regardless of the thread count.

#include "ps/optim.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

namespace ps {

// Pool helpers provided by tensor.cpp (same executable, single definition).
namespace detail {
int pool_threads();
void parallel_for(int task_count, const std::function<void(int)>& fn);
}  // namespace detail

AdamW::AdamW(float lr, float weight_decay, float beta1, float beta2, float eps)
    : lr(lr), beta1(beta1), beta2(beta2), eps(eps), weight_decay(weight_decay)
{
}

namespace {

// Returns the m/v slot for `param`, creating (or resetting) it as needed.
std::size_t slot_for(std::vector<Tensor>& m, std::vector<Tensor>& v,
                     std::vector<const Tensor*>& keys, const Tensor& param)
{
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] != &param) {
            continue;
        }
        if (m[i].shape != param.shape) {
            // The address was reused by a differently shaped tensor: stale
            // moments would not fit, so start that slot over.
            m[i] = Tensor(param.shape);
            v[i] = Tensor(param.shape);
        }
        return i;
    }
    keys.push_back(&param);
    m.emplace_back(param.shape);
    v.emplace_back(param.shape);
    return keys.size() - 1;
}

// Elements per task: big enough that the pool wake-up is amortized, small
// enough for the atomic task counter to balance the load.
constexpr int kChunk = 16384;
// Below this many elements a step is faster on the calling thread.
constexpr long long kParallelThreshold = 1 << 15;

struct UpdateChunk {
    float* p;
    const float* g;
    float* m;
    float* v;
    int begin;
    int count;
};

struct AdamWScales {
    float decay_mul;
    float beta1;
    float one_minus_b1;
    float beta2;
    float one_minus_b2;
    double bc1;
    double bc2;
    float step_lr;
    float eps;
    bool decay;
};

void update_chunk(const UpdateChunk& chunk, const AdamWScales& s)
{
    float* __restrict p = chunk.p;
    const float* __restrict g = chunk.g;
    float* __restrict mp = chunk.m;
    float* __restrict vp = chunk.v;
    const int end = chunk.begin + chunk.count;
    for (int i = chunk.begin; i < end; ++i) {
        if (s.decay) {
            p[i] *= s.decay_mul;
        }
        mp[i] = s.beta1 * mp[i] + s.one_minus_b1 * g[i];
        vp[i] = s.beta2 * vp[i] + s.one_minus_b2 * g[i] * g[i];
        // p -= lr * mhat / (sqrt(vhat) + eps), mhat/vhat bias-corrected.
        const double m_hat = static_cast<double>(mp[i]) / s.bc1;
        const double v_hat = static_cast<double>(vp[i]) / s.bc2;
        p[i] -= static_cast<float>(static_cast<double>(s.step_lr) * m_hat /
                                   (std::sqrt(v_hat) + s.eps));
    }
}

}  // namespace

void AdamW::step(std::vector<Tensor*> params, std::vector<Tensor*> grads, float lr)
{
    if (params.size() != grads.size()) {
        throw std::invalid_argument(
            "AdamW::step: params and grads must have the same length");
    }
    if (params.empty()) {
        return;
    }
    // Validate everything up front so a rejected call leaves the state intact.
    for (std::size_t k = 0; k < params.size(); ++k) {
        if (params[k] == nullptr || grads[k] == nullptr) {
            throw std::invalid_argument("AdamW::step: null parameter or gradient");
        }
        if (params[k]->shape != grads[k]->shape) {
            throw std::invalid_argument(
                "AdamW::step: parameter and gradient shapes differ");
        }
    }

    const float step_lr = lr > 0.f ? lr : this->lr;
    ++step_count;
    // Bias corrections in double, like torch's Python-side 1 - beta**step.
    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), step_count);
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), step_count);
    // Decoupled weight decay: p *= 1 - lr * wd, computed like torch's
    // `param.mul_(1 - lr * weight_decay)` (Python floats, then cast to f32).
    const AdamWScales scales{
        static_cast<float>(1.0 - static_cast<double>(step_lr) *
                                     static_cast<double>(weight_decay)),
        beta1,
        1.f - beta1,
        beta2,
        1.f - beta2,
        bc1,
        bc2,
        step_lr,
        eps,
        weight_decay != 0.f,
    };

    // Resolve every slot first: slot_for may grow the m/v vectors, which would
    // invalidate pointers taken earlier.
    std::vector<std::size_t> slots(params.size());
    for (std::size_t k = 0; k < params.size(); ++k) {
        slots[k] = slot_for(m, v, keys, *params[k]);
    }

    std::vector<UpdateChunk> chunks;
    long long total = 0;
    for (std::size_t k = 0; k < params.size(); ++k) {
        Tensor& param = *params[k];
        const Tensor& grad = *grads[k];
        float* mp = m[slots[k]].ptr();
        float* vp = v[slots[k]].ptr();
        float* p = param.ptr();
        const float* g = grad.ptr();
        const int n = param.size();
        total += n;
        for (int begin = 0; begin < n; begin += kChunk) {
            chunks.push_back(UpdateChunk{p, g, mp, vp, begin,
                                         std::min(kChunk, n - begin)});
        }
    }

    if (total >= kParallelThreshold && detail::pool_threads() > 1 &&
        chunks.size() > 1) {
        detail::parallel_for(static_cast<int>(chunks.size()), [&](int i) {
            update_chunk(chunks[static_cast<std::size_t>(i)], scales);
        });
    } else {
        for (const UpdateChunk& chunk : chunks) {
            update_chunk(chunk, scales);
        }
    }
}

float clip_grad_norm(std::vector<Tensor*>& grads, float max_norm)
{
    // Global L2 norm over every gradient element (skipping null entries),
    // accumulated in double so the norm of the big FT gradient stays exact.
    struct GradChunk {
        float* data;
        int count;
    };
    std::vector<GradChunk> chunks;
    long long total = 0;
    for (Tensor* grad : grads) {
        if (grad == nullptr) {
            continue;
        }
        const int n = grad->size();
        total += n;
        for (int begin = 0; begin < n; begin += kChunk) {
            chunks.push_back(GradChunk{grad->ptr() + begin,
                                       std::min(kChunk, n - begin)});
        }
    }

    std::vector<double> partial(chunks.size(), 0.0);
    auto sum_squares = [&](std::size_t i) {
        const GradChunk& chunk = chunks[i];
        double sum = 0.0;
        for (int k = 0; k < chunk.count; ++k) {
            sum += static_cast<double>(chunk.data[k]) *
                   static_cast<double>(chunk.data[k]);
        }
        partial[i] = sum;
    };

    if (total >= kParallelThreshold && detail::pool_threads() > 1 &&
        chunks.size() > 1) {
        detail::parallel_for(static_cast<int>(chunks.size()),
                             [&](int i) { sum_squares(static_cast<std::size_t>(i)); });
    } else {
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            sum_squares(i);
        }
    }
    double sum_sq = 0.0;
    for (const double value : partial) {
        sum_sq += value;
    }
    const float total_norm = static_cast<float>(std::sqrt(sum_sq));

    // torch semantics: the +1e-6 guard keeps the coefficient finite for an
    // all-zero gradient, and gradients are only touched when clipping.
    const float clip_coef = max_norm / (total_norm + 1e-6f);
    if (clip_coef < 1.f) {
        auto scale = [&](std::size_t i) {
            const GradChunk& chunk = chunks[i];
            for (int k = 0; k < chunk.count; ++k) {
                chunk.data[k] *= clip_coef;
            }
        };
        if (total >= kParallelThreshold && detail::pool_threads() > 1 &&
            chunks.size() > 1) {
            detail::parallel_for(static_cast<int>(chunks.size()),
                                 [&](int i) { scale(static_cast<std::size_t>(i)); });
        } else {
            for (std::size_t i = 0; i < chunks.size(); ++i) {
                scale(i);
            }
        }
    }
    return total_norm;
}

}  // namespace ps
