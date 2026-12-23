// Tests for the training step and loop in src/train.cpp.
//
// The replay buffer is built from a tiny PSR1 shard written to a temp
// directory (the same writer helpers as test_data.cpp, reduced to a
// king-only position), so batches are small, deterministic and fully
// memorizable.

#include "ps/check.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "ps/data.hpp"
#include "ps/json.hpp"
#include "ps/metrics.hpp"
#include "ps/model.hpp"
#include "ps/optim.hpp"
#include "ps/spec.hpp"
#include "ps/tensor.hpp"
#include "ps/train.hpp"

namespace {

namespace fs = std::filesystem;

using ps::Tensor;

// -- PSR1 shard writer (docs/DATA_FORMAT.md section 1) ----------------------

#pragma pack(push, 1)
struct RawRecord {
    uint8_t board[32];
    uint8_t side;
    uint8_t castling;
    uint8_t ep;
    uint8_t depth;
    uint8_t ply;
    int8_t result;
    uint16_t played;
    uint16_t best;
    int16_t score;
    uint32_t game_id;
    uint8_t reserved[16];
};
#pragma pack(pop)

static_assert(sizeof(RawRecord) == ps::RECORD_SIZE, "PSR1 record must be 64 bytes");

constexpr uint16_t E2E4 = static_cast<uint16_t>(12 | (28 << 6));
constexpr uint16_t D2D4 = static_cast<uint16_t>(11 | (27 << 6));

// One record of a king-only position (white Kg1, black Kg8): exactly one king
// per side, so read_shard accepts it. Targets are the parameters.
RawRecord kings_record(int8_t result, uint16_t played, uint16_t best, int16_t score)
{
    RawRecord record{};
    std::memset(record.board, 0xFF, sizeof record.board);  // 15 = empty square
    const auto put = [&record](int square, uint8_t nibble) {
        record.board[square / 2] = static_cast<uint8_t>(
            (record.board[square / 2] & ~(0x0F << (4 * (square % 2)))) |
            (nibble << (4 * (square % 2))));
    };
    put(6, 5);    // white king g1: color 0, king (type 6) -> 0 * 6 + 5
    put(62, 11);  // black king g8: color 1 -> 1 * 6 + 5
    record.side = 0;
    record.castling = 0xF;
    record.ep = 64;
    record.depth = 8;
    record.result = result;
    record.played = played;
    record.best = best;
    record.score = score;
    return record;
}

void write_shard(const fs::path& path, const std::vector<RawRecord>& records)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write("PSR1", 4);
    const char version[4] = {1, 0, 0, 0};
    out.write(version, 4);
    for (const RawRecord& record : records) {
        out.write(reinterpret_cast<const char*>(&record), sizeof record);
    }
}

// Unique temp directory, removed when the test ends.
struct TempDir {
    fs::path path;

    TempDir()
    {
        static unsigned counter = 0;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() /
               ("ps-train-test-" + std::to_string(stamp) + "-" +
                std::to_string(counter++));
        fs::create_directories(path);
    }

    ~TempDir()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

// A replay buffer holding `count` identical records with fixed targets.
ps::ReplayBuffer make_buffer(const TempDir& tmp, int count)
{
    write_shard(tmp.path / "gen000-w0.bin",
                std::vector<RawRecord>(static_cast<size_t>(count),
                                       kings_record(/*result=*/1, E2E4, D2D4,
                                                    /*score=*/120)));
    ps::ReplayBuffer buffer;
    buffer.add_dir(tmp.path.string());
    return buffer;
}

// Every trainable parameter tensor of the net, in a fixed order.
std::vector<Tensor*> net_params(ps::PawnstormNet& net)
{
    return {&net.ft.weight, &net.ft_bias,
            &net.value_h1.weight, &net.value_h1.bias,
            &net.value_h2.weight, &net.value_h2.bias,
            &net.policy_h1.weight, &net.policy_h1.bias,
            &net.policy_h2.weight, &net.policy_h2.bias};
}

// The gradient tensor of each parameter, same order as net_params().
std::vector<Tensor*> net_grads(ps::PawnstormNet& net)
{
    return {&net.ft.grad, &net.ft_bias_grad,
            &net.value_h1.grad_weight, &net.value_h1.grad_bias,
            &net.value_h2.grad_weight, &net.value_h2.grad_bias,
            &net.policy_h1.grad_weight, &net.policy_h1.grad_bias,
            &net.policy_h2.grad_weight, &net.policy_h2.grad_bias};
}

double sum_abs(const Tensor& tensor)
{
    double sum = 0.0;
    for (const float v : tensor.data) {
        sum += std::fabs(static_cast<double>(v));
    }
    return sum;
}

// A small CPU training config: batch 2, fast learning rate, no decay.
ps::TrainConfig small_config()
{
    ps::TrainConfig cfg;
    cfg.steps = 0;
    cfg.batch_size = 2;
    cfg.lr = 1e-2f;
    cfg.weight_decay = 0.f;
    cfg.policy_weight = 1.f;
    cfg.grad_clip = 5.f;
    return cfg;
}

// -- tests ------------------------------------------------------------------

void train_step_updates_parameters()
{
    TempDir tmp;
    ps::ReplayBuffer buffer = make_buffer(tmp, 8);

    ps::PawnstormNet net(1234);
    ps::AdamW optim(1e-2f);
    const ps::TrainConfig cfg = small_config();
    std::mt19937_64 rng(7);

    std::vector<Tensor*> params = net_params(net);
    std::vector<std::vector<float>> before;
    before.reserve(params.size());
    for (const Tensor* param : params) {
        before.push_back(param->data);
    }

    const ps::StepMetrics metrics = ps::train_step(net, buffer, optim, cfg, rng);
    CHECK(std::isfinite(metrics.loss));
    CHECK(std::isfinite(metrics.value_loss));
    CHECK(std::isfinite(metrics.policy_loss));
    CHECK(metrics.value_loss >= 0.f);
    CHECK(metrics.policy_loss >= 0.f);
    CHECK(metrics.samples_per_sec > 0.0);
    // policy_weight is 1 in small_config().
    CHECK_NEAR(metrics.loss, metrics.value_loss + metrics.policy_loss, 1e-5f);

    // A second step: the first one cannot move value_h1 because the final
    // value layer starts at zero (its gradient w.r.t. the hidden activations
    // is zero), so check every tensor over two steps.
    (void)ps::train_step(net, buffer, optim, cfg, rng);

    // Every parameter tensor moved.
    for (size_t k = 0; k < params.size(); ++k) {
        const std::vector<float>& now = params[k]->data;
        CHECK_EQ(now.size(), before[k].size());
        double change = 0.0;
        for (size_t i = 0; i < now.size() && i < before[k].size(); ++i) {
            change += std::fabs(static_cast<double>(now[i]) -
                                static_cast<double>(before[k][i]));
        }
        CHECK(change > 0.0);
    }

    // The step ends with zeroed gradients.
    double grad_sum = 0.0;
    for (const Tensor* grad : net_grads(net)) {
        grad_sum += sum_abs(*grad);
    }
    CHECK_EQ(grad_sum, 0.0);
}

void memorized_batch_loss_decreases()
{
    TempDir tmp;
    ps::ReplayBuffer buffer = make_buffer(tmp, 4);

    ps::PawnstormNet net(42);
    ps::AdamW optim(1e-2f);
    const ps::TrainConfig cfg = small_config();
    std::mt19937_64 rng(0);

    std::vector<float> losses;
    for (int step = 0; step < 20; ++step) {
        const ps::StepMetrics metrics = ps::train_step(net, buffer, optim, cfg, rng);
        CHECK(std::isfinite(metrics.loss));
        losses.push_back(metrics.loss);
    }
    CHECK_EQ(losses.size(), size_t{20});
    // The batch is fixed, so the optimizer must fit it: the loss goes down
    // overall and no single step may blow it up.
    CHECK(losses.back() < losses.front());
    CHECK(losses.back() < 0.5f * losses.front());
    for (size_t i = 1; i < losses.size(); ++i) {
        CHECK(losses[i] <= losses[i - 1] * 1.05f);
    }
}

void train_loop_reports_steps_and_writes_metrics()
{
    TempDir data_dir;
    ps::ReplayBuffer buffer = make_buffer(data_dir, 4);
    TempDir run_dir;

    ps::PawnstormNet net(3);
    ps::TrainConfig cfg = small_config();
    cfg.steps = 3;
    cfg.seed = 11;
    cfg.out_dir = run_dir.path.string();

    std::vector<int> reported_steps;
    std::vector<float> reported_losses;
    const ps::StepMetrics last = ps::train_loop(
        net, buffer, cfg,
        [&](int step, const ps::StepMetrics& metrics) {
            reported_steps.push_back(step);
            reported_losses.push_back(metrics.loss);
        });

    CHECK_EQ(reported_steps.size(), size_t{3});
    CHECK_EQ(reported_steps.front(), 1);
    CHECK_EQ(reported_steps.back(), 3);
    CHECK_EQ(reported_losses.back(), last.loss);

    // One JSONL record per step, in the run directory.
    const std::vector<ps::JsonObject> tail = ps::read_tail(cfg.out_dir);
    CHECK_EQ(tail.size(), size_t{3});
    CHECK_EQ(ps::get_number(tail.back(), "step"), 3.0);
    CHECK_NEAR(ps::get_number(tail.back(), "loss"), last.loss, 1e-6);
    CHECK_NEAR(ps::get_number(tail.back(), "lr"), cfg.lr, 1e-9);

    // The final checkpoint exists and loads back into the same weights.
    const std::string path = ps::checkpoint_path(cfg);
    CHECK(fs::exists(path));
    ps::PawnstormNet restored = ps::PawnstormNet::load(path);
    std::vector<Tensor*> original = net_params(net);
    std::vector<Tensor*> loaded = net_params(restored);
    for (size_t k = 0; k < original.size(); ++k) {
        CHECK(original[k]->shape == loaded[k]->shape);
        CHECK(original[k]->data == loaded[k]->data);
    }
}

void zero_grad_clears_gradients()
{
    ps::PawnstormNet net(5);
    std::vector<Tensor*> grads = net_grads(net);
    for (Tensor* grad : grads) {
        grad->fill(1.f);
    }
    net.zero_grad();
    for (const Tensor* grad : grads) {
        CHECK_EQ(sum_abs(*grad), 0.0);
    }
}

void empty_buffer_or_empty_batch_throws()
{
    ps::ReplayBuffer empty;
    ps::PawnstormNet net(1);
    ps::AdamW optim;
    ps::TrainConfig cfg = small_config();
    std::mt19937_64 rng(0);

    CHECK_THROW(ps::train_step(net, empty, optim, cfg, rng), std::invalid_argument);

    TempDir tmp;
    ps::ReplayBuffer buffer = make_buffer(tmp, 2);
    cfg.batch_size = 0;
    CHECK_THROW(ps::train_step(net, buffer, optim, cfg, rng), std::invalid_argument);
}

}  // namespace

RUN_TEST(train_step_updates_parameters)
RUN_TEST(memorized_batch_loss_decreases)
RUN_TEST(train_loop_reports_steps_and_writes_metrics)
RUN_TEST(zero_grad_clears_gradients)
RUN_TEST(empty_buffer_or_empty_batch_throws)
