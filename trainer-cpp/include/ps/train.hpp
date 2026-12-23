#pragma once

// One training step (sample, forward, loss, backward, clip, AdamW) and the
// step loop. Mirrors trainer/pawnstorm_trainer/train.py.

#include <cstdint>
#include <functional>
#include <random>
#include <string>

#include "ps/data.hpp"
#include "ps/model.hpp"
#include "ps/optim.hpp"

namespace ps {

// CPU-only subset of the Python TrainConfig, with the same defaults.
struct TrainConfig {
    int steps = 100;
    int batch_size = 256;
    float lr = 1e-3f;
    float weight_decay = 1e-5f;
    float policy_weight = 1.f;
    float grad_clip = 5.f;
    std::string out_dir = "runs/train";
    uint64_t seed = 0;
    int threads = 1;
};

struct StepMetrics {
    float loss = 0.f;
    float value_loss = 0.f;
    float policy_loss = 0.f;
    double samples_per_sec = 0.0;
};

// Samples one batch from `buffer`, runs forward/loss/backward/clip/AdamW on
// `net` and returns the metrics of the step. The batch is a uniform random
// sample of `cfg.batch_size` records; the value target is the blended
// result/score target and the policy target the best move (played when no
// best move is stored), exactly like the Python build_batch(). Gradients are
// zeroed again at the end of the step. Throws std::invalid_argument when
// `cfg.batch_size` is not positive or the buffer is empty.
StepMetrics train_step(PawnstormNet& net, ReplayBuffer& buffer, AdamW& optim,
                       const TrainConfig& cfg, std::mt19937_64& rng);

// Receives the 1-based step index and its metrics after every step.
using MetricsCallback = std::function<void(int step, const StepMetrics&)>;

// Checkpoint file written under cfg.out_dir by train_loop ("checkpoint.psm",
// a float-weight file in the format owned by model.cpp).
std::string checkpoint_path(const TrainConfig& cfg);

// Runs cfg.steps training steps with AdamW(cfg.lr, cfg.weight_decay) and a
// generator seeded from cfg.seed. Every step is passed to `on_metrics` (when
// set) and appended as one JSONL record to cfg.out_dir/metrics.jsonl (when
// out_dir is non-empty); after the last step the weights are saved to
// checkpoint_path(cfg). Returns the last step's metrics (defaults when
// steps <= 0).
StepMetrics train_loop(PawnstormNet& net, ReplayBuffer& buffer, const TrainConfig& cfg,
                       const MetricsCallback& on_metrics = {});

}  // namespace ps
