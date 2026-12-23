// Training step and loop: sample a batch from the replay buffer, run the
// NNUE forward/backward pass, clip the gradients and apply one AdamW update.
// Mirrors trainer/pawnstorm_trainer/train.py (the reference loop).

#include "ps/train.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ps/data.hpp"
#include "ps/json.hpp"
#include "ps/loss.hpp"
#include "ps/metrics.hpp"
#include "ps/spec.hpp"

namespace ps {
namespace {

constexpr const char* CHECKPOINT_FILE = "checkpoint.psm";

// One batch in the flat layout the model consumes ([B, 64] features,
// [B, 2] counts) plus the [B] value and policy targets.
struct TrainBatch {
    std::vector<int32_t> idx;     // [B * 2 * HALF_WIDTH]
    std::vector<int16_t> counts;  // [B * 2]
    std::vector<float> value;     // [B]
    std::vector<int> policy;      // [B]
    int size = 0;
};

// Same targets as the Python data.build_batch(): the blended value target and
// the policy index of the best move (falling back to the played move).
TrainBatch make_batch(const std::vector<Sample>& samples)
{
    TrainBatch batch;
    batch.size = static_cast<int>(samples.size());
    batch.idx.resize(samples.size() * 64);
    batch.counts.resize(samples.size() * 2);
    batch.value.resize(samples.size());
    batch.policy.resize(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const Sample& sample = samples[i];
        for (int f = 0; f < 64; ++f) {
            batch.idx[i * 64 + f] = sample.features[f];
        }
        batch.counts[2 * i] = sample.counts[0];
        batch.counts[2 * i + 1] = sample.counts[1];
        batch.value[i] = value_target(sample.result, sample.score);
        const uint16_t move = sample.best != 0 ? sample.best : sample.played;
        batch.policy[i] = policy_index(move);
    }
    return batch;
}

// Every trainable parameter of PawnstormNet, in the order of net_grads().
std::vector<Tensor*> net_params(PawnstormNet& net)
{
    return {&net.ft.weight, &net.ft_bias,
            &net.value_h1.weight, &net.value_h1.bias,
            &net.value_h2.weight, &net.value_h2.bias,
            &net.policy_h1.weight, &net.policy_h1.bias,
            &net.policy_h2.weight, &net.policy_h2.bias};
}

// The accumulated gradient of each parameter, same order as net_params().
std::vector<Tensor*> net_grads(PawnstormNet& net)
{
    return {&net.ft.grad, &net.ft_bias_grad,
            &net.value_h1.grad_weight, &net.value_h1.grad_bias,
            &net.value_h2.grad_weight, &net.value_h2.grad_bias,
            &net.policy_h1.grad_weight, &net.policy_h1.grad_bias,
            &net.policy_h2.grad_weight, &net.policy_h2.grad_bias};
}

}  // namespace

std::string checkpoint_path(const TrainConfig& cfg)
{
    return (std::filesystem::path(cfg.out_dir) / CHECKPOINT_FILE).string();
}

StepMetrics train_step(PawnstormNet& net, ReplayBuffer& buffer, AdamW& optim,
                       const TrainConfig& cfg, std::mt19937_64& rng)
{
    if (cfg.batch_size <= 0) {
        throw std::invalid_argument("train_step: batch_size must be positive");
    }
    const auto started = std::chrono::steady_clock::now();

    std::vector<Sample> samples;
    buffer.sample_batch(cfg.batch_size, rng, samples);
    if (samples.empty()) {
        throw std::invalid_argument("train_step: replay buffer is empty");
    }
    const TrainBatch batch = make_batch(samples);

    // Forward pass: value [B] in centipawns, logits [B, POLICY_OUT].
    Tensor value;
    Tensor logits;
    net.forward(batch.idx.data(), batch.counts.data(), batch.size, value, logits);

    // Losses and their gradients w.r.t. the model outputs.
    StepMetrics metrics;
    Tensor grad_value;
    Tensor grad_logits;
    metrics.value_loss = value_loss(value, batch.value, grad_value);
    metrics.policy_loss = policy_loss_masked(logits, batch.policy, grad_logits);
    metrics.loss = metrics.value_loss + cfg.policy_weight * metrics.policy_loss;

    // d(total)/d(logits) = policy_weight * d(policy_loss)/d(logits).
    if (cfg.policy_weight != 1.f) {
        for (float& g : grad_logits.data) {
            g *= cfg.policy_weight;
        }
    }

    net.backward(grad_value, grad_logits);

    std::vector<Tensor*> params = net_params(net);
    std::vector<Tensor*> grads = net_grads(net);
    if (cfg.grad_clip > 0.f) {
        clip_grad_norm(grads, cfg.grad_clip);
    }
    // A non-positive cfg.lr keeps the optimizer's own configured rate.
    optim.step(params, grads, cfg.lr > 0.f ? cfg.lr : 0.f);
    net.zero_grad();

    const auto finished = std::chrono::steady_clock::now();
    const double seconds =
        std::chrono::duration<double>(finished - started).count();
    metrics.samples_per_sec = seconds > 0.0 ? batch.size / seconds : 0.0;
    return metrics;
}

StepMetrics train_loop(PawnstormNet& net, ReplayBuffer& buffer, const TrainConfig& cfg,
                       const MetricsCallback& on_metrics)
{
    AdamW optim(cfg.lr, cfg.weight_decay);
    std::mt19937_64 rng(cfg.seed);

    StepMetrics last;
    for (int step = 1; step <= cfg.steps; ++step) {
        last = train_step(net, buffer, optim, cfg, rng);
        if (on_metrics) {
            on_metrics(step, last);
        }
        if (!cfg.out_dir.empty()) {
            JsonObject record;
            record["step"] = JsonValue(step);
            record["loss"] = JsonValue(static_cast<double>(last.loss));
            record["value_loss"] = JsonValue(static_cast<double>(last.value_loss));
            record["policy_loss"] = JsonValue(static_cast<double>(last.policy_loss));
            record["samples_per_sec"] = JsonValue(last.samples_per_sec);
            record["lr"] = JsonValue(static_cast<double>(cfg.lr));
            append_metric(cfg.out_dir, std::move(record));
        }
    }

    if (!cfg.out_dir.empty() && cfg.steps > 0) {
        net.save(checkpoint_path(cfg));
    }
    return last;
}

}  // namespace ps
