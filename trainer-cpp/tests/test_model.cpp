// Tests for PawnstormNet: forward shapes, the FT clamp, finite-difference
// checks of backward() on a few parameters of every layer, gradient
// accumulation / zero_grad, seeded determinism and the PSCK checkpoint
// roundtrip.

#include "ps/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ps/check.hpp"
#include "ps/spec.hpp"
#include "ps/tensor.hpp"

namespace {

using ps::PawnstormNet;
using ps::Tensor;

// The architecture is fixed by the header, so every net is full size:
// share one instance to keep the test runtime down.
PawnstormNet& shared_net()
{
    static PawnstormNet net(20240601);
    return net;
}

struct Batch {
    std::vector<int32_t> idx;     // [B, 2*HALF_WIDTH]
    std::vector<int16_t> counts;  // [B, 2]
    int size = 0;
};

Batch make_batch(int batch, int per_half, uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int32_t> dist(0, ps::FEATURES - 1);
    Batch b;
    b.size = batch;
    b.idx.assign(static_cast<size_t>(batch) * 2 * ps::HALF_WIDTH, 0);
    b.counts.assign(static_cast<size_t>(batch) * 2, 0);
    for (int r = 0; r < batch; ++r) {
        for (int h = 0; h < 2; ++h) {
            b.counts[2 * r + h] = static_cast<int16_t>(per_half);
            for (int k = 0; k < per_half; ++k) {
                b.idx[(2 * r + h) * ps::HALF_WIDTH + k] = dist(rng);
            }
        }
    }
    return b;
}

void run_forward(PawnstormNet& net, const Batch& b, Tensor& value, Tensor& logits)
{
    net.forward(b.idx.data(), b.counts.data(), b.size, value, logits);
}

std::vector<int> used_features(const Batch& b)
{
    std::vector<int> used;
    for (int r = 0; r < b.size; ++r) {
        for (int h = 0; h < 2; ++h) {
            for (int k = 0; k < b.counts[2 * r + h]; ++k) {
                used.push_back(b.idx[(2 * r + h) * ps::HALF_WIDTH + k]);
            }
        }
    }
    return used;
}

bool same_tensor(const Tensor& a, const Tensor& b)
{
    return a.shape == b.shape && a.data == b.data;
}

bool all_zero(const Tensor& t)
{
    return std::all_of(t.data.begin(), t.data.end(), [](float v) { return v == 0.f; });
}

bool has_nonzero(const Tensor& t)
{
    return std::any_of(t.data.begin(), t.data.end(), [](float v) { return v != 0.f; });
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

void forward_shapes_and_finiteness()
{
    PawnstormNet& net = shared_net();
    const Batch b = make_batch(3, 8, 1);
    Tensor value;
    Tensor logits;
    run_forward(net, b, value, logits);

    CHECK_EQ(value.rows(), b.size);
    CHECK_EQ(value.size(), b.size);  // documented [B] shape
    CHECK_EQ(logits.rows(), b.size);
    CHECK_EQ(logits.cols(), ps::POLICY_OUT);

    for (const float v : value.data) {
        CHECK(std::isfinite(v));
    }
    for (const float v : logits.data) {
        CHECK(std::isfinite(v));
    }
    // The cached FT activations respect the integer-contract clamp.
    for (const float a : net.ft_act.data) {
        CHECK(a >= 0.f && a <= static_cast<float>(ps::ACT_MAX));
    }
}

void ft_activations_are_clamped()
{
    PawnstormNet& net = shared_net();
    const Batch b = make_batch(2, 6, 2);
    const Tensor saved_bias = net.ft_bias;
    Tensor value;
    Tensor logits;

    net.ft_bias.fill(1e6f);
    run_forward(net, b, value, logits);
    for (const float a : net.ft_act.data) {
        CHECK_NEAR(a, static_cast<float>(ps::ACT_MAX), 0.f);
    }

    // Fully saturated: the clamp blocks every FT gradient.
    net.zero_grad();
    Tensor gv({b.size});
    gv.fill(1.f);
    Tensor gl({b.size, ps::POLICY_OUT});
    gl.fill(1.f);
    net.backward(gv, gl);
    CHECK(all_zero(net.ft_bias_grad));
    CHECK(all_zero(net.ft.grad));

    net.ft_bias.fill(-1e6f);
    run_forward(net, b, value, logits);
    for (const float a : net.ft_act.data) {
        CHECK_NEAR(a, 0.f, 0.f);
    }
    net.ft_bias = saved_bias;
}

// ---------------------------------------------------------------------------
// Backward: finite differences
// ---------------------------------------------------------------------------

float fd_loss(PawnstormNet& net, const Batch& b, const Tensor& grad_value,
              const Tensor& grad_logits)
{
    Tensor value;
    Tensor logits;
    run_forward(net, b, value, logits);
    float loss = 0.f;
    for (int r = 0; r < b.size; ++r) {
        loss += grad_value.data[r] * value.data[r];
    }
    for (int i = 0; i < logits.size(); ++i) {
        loss += grad_logits.data[i] * logits.data[i];
    }
    return loss;
}

// Central finite difference of one parameter entry vs. its analytic grad.
void check_param_fd(PawnstormNet& net, const Batch& b, const Tensor& grad_value,
                    const Tensor& grad_logits, Tensor& param, const Tensor& grad,
                    int index)
{
    const float eps = 1e-3f;
    const float orig = param.data[index];
    param.data[index] = orig + eps;
    const float plus = fd_loss(net, b, grad_value, grad_logits);
    param.data[index] = orig - eps;
    const float minus = fd_loss(net, b, grad_value, grad_logits);
    param.data[index] = orig;

    const float numeric = (plus - minus) / (2.f * eps);
    const float analytic = grad.data[index];
    const float tol = std::max(1e-3f, 1e-2f * std::fabs(numeric));
    CHECK_NEAR(analytic, numeric, tol);
}

void backward_matches_finite_difference()
{
    PawnstormNet& net = shared_net();
    const Batch b = make_batch(2, 6, 3);

    Tensor grad_value({b.size});
    grad_value.data = {0.7f, -0.4f};
    Tensor grad_logits({b.size, ps::POLICY_OUT});
    for (int i = 0; i < grad_logits.size(); ++i) {
        grad_logits.data[i] = 0.02f * std::sin(0.37f * static_cast<float>(i));
    }

    Tensor value;
    Tensor logits;
    net.zero_grad();
    run_forward(net, b, value, logits);
    net.backward(grad_value, grad_logits);

    // FT rows are sparse: only rows used by the batch receive gradients.
    const std::vector<int> used = used_features(b);
    for (int p = 0; p < 3; ++p) {
        const int row = used[static_cast<size_t>(p) % used.size()];
        const int col = (p * 53 + 7) % ps::FT_OUT;
        check_param_fd(net, b, grad_value, grad_logits, net.ft.weight, net.ft.grad,
                       row * ps::FT_OUT + col);
    }
    check_param_fd(net, b, grad_value, grad_logits, net.ft_bias, net.ft_bias_grad, 5);
    check_param_fd(net, b, grad_value, grad_logits, net.ft_bias, net.ft_bias_grad, 200);

    struct ParamRef {
        Tensor* param;
        Tensor* grad;
    };
    const ParamRef refs[] = {
        {&net.value_h1.weight, &net.value_h1.grad_weight},
        {&net.value_h1.bias, &net.value_h1.grad_bias},
        {&net.value_h2.weight, &net.value_h2.grad_weight},
        {&net.value_h2.bias, &net.value_h2.grad_bias},
        {&net.policy_h1.weight, &net.policy_h1.grad_weight},
        {&net.policy_h1.bias, &net.policy_h1.grad_bias},
        {&net.policy_h2.weight, &net.policy_h2.grad_weight},
        {&net.policy_h2.bias, &net.policy_h2.grad_bias},
    };
    for (const ParamRef& ref : refs) {
        for (int p = 0; p < 3; ++p) {
            const size_t index =
                (static_cast<size_t>(p) * 104729u + 12345u) % ref.param->data.size();
            check_param_fd(net, b, grad_value, grad_logits, *ref.param, *ref.grad,
                           static_cast<int>(index));
        }
    }
}

// ---------------------------------------------------------------------------
// zero_grad
// ---------------------------------------------------------------------------

void zero_grad_clears_all_gradients()
{
    PawnstormNet& net = shared_net();
    const Batch b = make_batch(2, 5, 4);
    Tensor grad_value({b.size});
    grad_value.fill(1.f);
    Tensor grad_logits({b.size, ps::POLICY_OUT});
    grad_logits.fill(1.f);
    Tensor value;
    Tensor logits;

    // The final value layer starts at zero, which blocks the value gradient
    // path; make it nonzero so every layer receives a gradient.
    const Tensor saved_v2_weight = net.value_h2.weight;
    net.value_h2.weight.fill(0.05f);

    net.zero_grad();
    run_forward(net, b, value, logits);
    net.backward(grad_value, grad_logits);

    CHECK(has_nonzero(net.ft.grad));
    CHECK(has_nonzero(net.ft_bias_grad));
    CHECK(has_nonzero(net.value_h1.grad_weight));
    CHECK(has_nonzero(net.value_h1.grad_bias));
    CHECK(has_nonzero(net.value_h2.grad_weight));
    CHECK(has_nonzero(net.value_h2.grad_bias));
    CHECK(has_nonzero(net.policy_h1.grad_weight));
    CHECK(has_nonzero(net.policy_h1.grad_bias));
    CHECK(has_nonzero(net.policy_h2.grad_weight));
    CHECK(has_nonzero(net.policy_h2.grad_bias));

    // A second backward without zero_grad accumulates (doubles) the grads.
    const Tensor& gw = net.value_h1.grad_weight;
    const int best = static_cast<int>(
        std::max_element(gw.data.begin(), gw.data.end(),
                         [](float a, float b) { return std::fabs(a) < std::fabs(b); }) -
        gw.data.begin());
    const float before = gw.data[best];
    CHECK(before != 0.f);
    run_forward(net, b, value, logits);
    net.backward(grad_value, grad_logits);
    CHECK_NEAR(net.value_h1.grad_weight.data[best], 2.f * before,
               1e-5f * std::fabs(before));

    net.zero_grad();
    CHECK(all_zero(net.ft.grad));
    CHECK(all_zero(net.ft_bias_grad));
    CHECK(all_zero(net.value_h1.grad_weight));
    CHECK(all_zero(net.value_h1.grad_bias));
    CHECK(all_zero(net.value_h2.grad_weight));
    CHECK(all_zero(net.value_h2.grad_bias));
    CHECK(all_zero(net.policy_h1.grad_weight));
    CHECK(all_zero(net.policy_h1.grad_bias));
    CHECK(all_zero(net.policy_h2.grad_weight));
    CHECK(all_zero(net.policy_h2.grad_bias));

    net.value_h2.weight = saved_v2_weight;
}

// ---------------------------------------------------------------------------
// Seeding
// ---------------------------------------------------------------------------

void seeding_is_deterministic()
{
    PawnstormNet a(1234);
    PawnstormNet b(1234);
    CHECK(a.ft.weight.data == b.ft.weight.data);
    CHECK(a.ft_bias.data == b.ft_bias.data);
    CHECK(a.value_h1.weight.data == b.value_h1.weight.data);
    CHECK(a.value_h1.bias.data == b.value_h1.bias.data);
    CHECK(a.value_h2.weight.data == b.value_h2.weight.data);
    CHECK(a.value_h2.bias.data == b.value_h2.bias.data);
    CHECK(a.policy_h1.weight.data == b.policy_h1.weight.data);
    CHECK(a.policy_h1.bias.data == b.policy_h1.bias.data);
    CHECK(a.policy_h2.weight.data == b.policy_h2.weight.data);
    CHECK(a.policy_h2.bias.data == b.policy_h2.bias.data);

    // A different seed gives a different network.
    PawnstormNet c(1235);
    CHECK(a.ft.weight.data != c.ft.weight.data);
    CHECK(a.value_h1.weight.data != c.value_h1.weight.data);
    CHECK(a.policy_h2.bias.data != c.policy_h2.bias.data);

    // Init follows the Python reset_parameters(): zero FT bias, zero final
    // value layer, FT ~ N(0, 0.02).
    CHECK(all_zero(a.ft_bias));
    CHECK(all_zero(a.value_h2.weight));
    CHECK(all_zero(a.value_h2.bias));
    double sum = 0.0;
    double sum_sq = 0.0;
    for (const float w : a.ft.weight.data) {
        sum += w;
        sum_sq += static_cast<double>(w) * w;
    }
    const double n = static_cast<double>(a.ft.weight.size());
    const double mean = sum / n;
    const double stddev = std::sqrt(sum_sq / n - mean * mean);
    CHECK_NEAR(mean, 0.0, 1e-3);
    CHECK_NEAR(stddev, 0.02, 1e-3);

    // backward() before any forward() is a usage error.
    Tensor gv({1});
    Tensor gl({1, ps::POLICY_OUT});
    CHECK_THROW(c.backward(gv, gl), std::logic_error);

    // Gradients come out zero from the constructor.
    CHECK(all_zero(a.ft.grad));
    CHECK(all_zero(a.policy_h1.grad_weight));
}

// ---------------------------------------------------------------------------
// Checkpoint
// ---------------------------------------------------------------------------

void checkpoint_roundtrip_is_exact()
{
    PawnstormNet& net = shared_net();
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "ps_test_model_checkpoint.psck";
    net.save(path.string());
    PawnstormNet loaded = PawnstormNet::load(path.string());
    std::filesystem::remove(path);

    CHECK(same_tensor(net.ft.weight, loaded.ft.weight));
    CHECK(same_tensor(net.ft_bias, loaded.ft_bias));
    CHECK(same_tensor(net.value_h1.weight, loaded.value_h1.weight));
    CHECK(same_tensor(net.value_h1.bias, loaded.value_h1.bias));
    CHECK(same_tensor(net.value_h2.weight, loaded.value_h2.weight));
    CHECK(same_tensor(net.value_h2.bias, loaded.value_h2.bias));
    CHECK(same_tensor(net.policy_h1.weight, loaded.policy_h1.weight));
    CHECK(same_tensor(net.policy_h1.bias, loaded.policy_h1.bias));
    CHECK(same_tensor(net.policy_h2.weight, loaded.policy_h2.weight));
    CHECK(same_tensor(net.policy_h2.bias, loaded.policy_h2.bias));

    // Identical weights must give bit-identical predictions.
    const Batch b = make_batch(2, 5, 5);
    Tensor v0;
    Tensor l0;
    Tensor v1;
    Tensor l1;
    run_forward(net, b, v0, l0);
    run_forward(loaded, b, v1, l1);
    CHECK(v0.data == v1.data);
    CHECK(l0.data == l1.data);

    // A freshly loaded net starts with zero gradients.
    CHECK(all_zero(loaded.ft.grad));
    CHECK(all_zero(loaded.ft_bias_grad));
    CHECK(all_zero(loaded.policy_h2.grad_weight));
}

void checkpoint_rejects_bad_files()
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path bad = dir / "ps_test_model_corrupt.psck";
    {
        std::ofstream out(bad, std::ios::binary | std::ios::trunc);
        out << "definitely not a PSCK checkpoint";
    }
    CHECK_THROW(PawnstormNet::load(bad.string()), std::runtime_error);
    std::filesystem::remove(bad);

    CHECK_THROW(PawnstormNet::load((dir / "ps_test_model_missing.psck").string()),
                std::runtime_error);
}

}  // namespace

RUN_TEST(forward_shapes_and_finiteness)
RUN_TEST(ft_activations_are_clamped)
RUN_TEST(backward_matches_finite_difference)
RUN_TEST(zero_grad_clears_all_gradients)
RUN_TEST(seeding_is_deterministic)
RUN_TEST(checkpoint_roundtrip_is_exact)
RUN_TEST(checkpoint_rejects_bad_files)
