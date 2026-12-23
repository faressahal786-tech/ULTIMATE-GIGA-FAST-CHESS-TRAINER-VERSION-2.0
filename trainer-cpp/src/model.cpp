// Pawnstorm NNUE model: the float mirror of trainer/pawnstorm_trainer/model.py.
//
//   FT:     HalfKA2 EmbeddingSum 45056 -> 256 shared by both perspectives,
//           plus a [256] FT bias; act = clamp(sum + bias, 0, ACT_MAX),
//           concatenated in side-to-move order -> [B, 512].
//   Value:  act -> Dense(512, 32) -> ReLU -> Dense(32, 1)     (centipawns)
//   Policy: act -> Dense(512, 64) -> ReLU -> Dense(64, 4096)   (from*64 + to)
//
// Seeding: the layer constructors alone initialize from a process-wide
// counter and cannot take a seed, so the PawnstormNet constructor re-fills
// every parameter from one std::mt19937_64(seed) - the same seed always
// builds the same network. The distributions mirror the Python
// reset_parameters(): FT N(0, 0.02), zero FT bias, Kaiming-uniform dense
// weights and biases (U(-1/sqrt(fan_in), 1/sqrt(fan_in))) and a zero final
// value layer.
//
// backward() walks the graph in reverse: the two head input gradients are
// added and masked by the clamp derivative (1 strictly inside (0, ACT_MAX)),
// accumulated into ft_bias_grad (the bias is shared by both halves) and
// scattered into ft.grad by EmbeddingSum::backward.
//
// Checkpoint: the PSCK layout is documented in model.hpp.

#include "ps/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ps/autograd.hpp"
#include "ps/spec.hpp"
#include "ps/tensor.hpp"

namespace ps {
namespace {

// ---------------------------------------------------------------------------
// Seeded parameter initialization
// ---------------------------------------------------------------------------

void fill_uniform(Tensor& t, float bound, std::mt19937_64& rng)
{
    std::uniform_real_distribution<float> dist(-bound, bound);
    for (float& v : t.data) {
        v = dist(rng);
    }
}

void fill_normal(Tensor& t, float stddev, std::mt19937_64& rng)
{
    std::normal_distribution<float> dist(0.f, stddev);
    for (float& v : t.data) {
        v = dist(rng);
    }
}

// PyTorch nn.Linear default: Kaiming-uniform weight with a = sqrt(5) and a
// bias uniform in +-1/sqrt(fan_in) - both are U(-1/sqrt(fan_in), 1/sqrt).
void init_dense(Dense& layer, std::mt19937_64& rng)
{
    const float bound = 1.f / std::sqrt(static_cast<float>(layer.weight.rows()));
    fill_uniform(layer.weight, bound, rng);
    fill_uniform(layer.bias, bound, rng);
}

// ---------------------------------------------------------------------------
// Checkpoint helpers (PSCK, see model.hpp for the layout)
// ---------------------------------------------------------------------------

constexpr char kCkptMagic[4] = {'P', 'S', 'C', 'K'};
constexpr uint32_t kCkptVersion = 1;
constexpr uint32_t kCkptTensorCount = 10;

template <typename T>
void write_pod(std::ostream& out, T value)
{
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::istream& in)
{
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) {
        throw std::runtime_error("PawnstormNet::load: truncated checkpoint");
    }
    return value;
}

void write_tensor(std::ostream& out, const Tensor& t)
{
    write_pod<uint32_t>(out, static_cast<uint32_t>(t.shape.size()));
    for (const int dim : t.shape) {
        write_pod<int32_t>(out, dim);
    }
    if (!t.data.empty()) {
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
}

Tensor read_tensor(std::istream& in)
{
    const uint32_t rank = read_pod<uint32_t>(in);
    if (rank < 1 || rank > 2) {
        throw std::runtime_error("PawnstormNet::load: tensor rank must be 1 or 2");
    }
    std::vector<int> shape(rank);
    long long count = 1;
    for (uint32_t d = 0; d < rank; ++d) {
        const int32_t dim = read_pod<int32_t>(in);
        if (dim <= 0) {
            throw std::runtime_error("PawnstormNet::load: tensor dimension must be positive");
        }
        shape[d] = dim;
        count *= dim;
    }
    Tensor t(std::move(shape));
    if (static_cast<long long>(t.data.size()) != count) {
        throw std::runtime_error("PawnstormNet::load: tensor dimensions overflow");
    }
    in.read(reinterpret_cast<char*>(t.data.data()),
            static_cast<std::streamsize>(count * sizeof(float)));
    if (!in) {
        throw std::runtime_error("PawnstormNet::load: truncated tensor data");
    }
    return t;
}

Tensor read_tensor_expect(std::istream& in, std::vector<int> shape, const char* name)
{
    Tensor t = read_tensor(in);
    if (t.shape != shape) {
        throw std::runtime_error(std::string("PawnstormNet::load: unexpected shape for ") +
                                 name);
    }
    return t;
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

PawnstormNet::PawnstormNet(uint64_t seed)
{
    ft_bias = Tensor({FT_OUT});
    ft_bias_grad = Tensor({FT_OUT});

    // The layers were already initialized by their own constructors; redo
    // every parameter from `seed` so the network depends only on it. The
    // order follows the Python reset_parameters().
    std::mt19937_64 rng(seed);
    fill_normal(ft.weight, 0.02f, rng);
    init_dense(value_h1, rng);
    init_dense(policy_h1, rng);
    init_dense(policy_h2, rng);
    // The final value layer starts at zero (spec section 6).
    value_h2.weight.fill(0.f);
    value_h2.bias.fill(0.f);
}

// ---------------------------------------------------------------------------
// Forward / backward
// ---------------------------------------------------------------------------

void PawnstormNet::forward(const int32_t* idx, const int16_t* counts, int batch,
                           Tensor& value, Tensor& logits)
{
    if (batch < 0) {
        throw std::invalid_argument("PawnstormNet::forward: batch must be non-negative");
    }

    Tensor sums;  // [B, 2*FT_OUT] = [sum(stm) | sum(opp)]
    ft.forward(idx, counts, batch, sums);  // validates idx/counts

    // Cache the inputs for backward() only after the forward succeeded.
    last_batch = batch;
    last_idx.clear();
    last_counts.clear();
    if (batch > 0) {
        last_idx.assign(idx, idx + static_cast<size_t>(batch) * 2 * HALF_WIDTH);
        last_counts.assign(counts, counts + static_cast<size_t>(batch) * 2);
    }

    // FT bias (shared by both halves) then the integer-contract clamp.
    const int width = 2 * FT_OUT;
    const float act_max = static_cast<float>(ACT_MAX);
    ft_pre = Tensor({batch, width});
    ft_act = Tensor({batch, width});
    for (int r = 0; r < batch; ++r) {
        for (int c = 0; c < width; ++c) {
            const float z = sums(r, c) + ft_bias.data[c % FT_OUT];
            ft_pre(r, c) = z;
            ft_act(r, c) = std::clamp(z, 0.f, act_max);
        }
    }

    // Value head: act -> Dense -> ReLU -> Dense -> [B, 1].
    Tensor hidden;
    value_h1.forward(ft_act, hidden);
    value_h1_pre = std::move(hidden);
    relu_forward(value_h1_pre, value_h1_act);
    Tensor value_out;
    value_h2.forward(value_h1_act, value_out);

    // Policy head: act -> Dense -> ReLU -> Dense -> [B, POLICY_OUT].
    Tensor policy_hidden;
    policy_h1.forward(ft_act, policy_hidden);
    policy_h1_pre = std::move(policy_hidden);
    relu_forward(policy_h1_pre, policy_h1_act);
    policy_h2.forward(policy_h1_act, logits);

    // Flatten the value column to the documented [B] shape.
    value = Tensor({batch});
    for (int r = 0; r < batch; ++r) {
        value.data[r] = value_out(r, 0);
    }
}

void PawnstormNet::backward(const Tensor& grad_value, const Tensor& grad_logits)
{
    if (last_batch < 0) {
        throw std::logic_error("PawnstormNet::backward: call forward() first");
    }
    const int batch = last_batch;

    const bool value_flat =
        grad_value.shape.size() == 1 && grad_value.shape[0] == batch;
    const bool value_column = grad_value.shape.size() == 2 &&
                              grad_value.shape[0] == batch && grad_value.shape[1] == 1;
    if (!value_flat && !value_column) {
        throw std::invalid_argument(
            "PawnstormNet::backward: grad_value must be [batch] or [batch, 1]");
    }
    if (grad_logits.shape.size() != 2 || grad_logits.shape[0] != batch ||
        grad_logits.shape[1] != POLICY_OUT) {
        throw std::invalid_argument(
            "PawnstormNet::backward: grad_logits must be [batch, POLICY_OUT]");
    }

    Tensor g_value({batch, 1});
    for (int r = 0; r < batch; ++r) {
        g_value(r, 0) = grad_value.data[r];
    }

    // Value head.
    Tensor g_hidden_act;
    value_h2.backward(value_h1_act, g_value, g_hidden_act);
    Tensor g_hidden;
    relu_backward(value_h1_pre, g_hidden_act, g_hidden);
    Tensor g_act_value;
    value_h1.backward(ft_act, g_hidden, g_act_value);

    // Policy head.
    Tensor g_policy_act;
    policy_h2.backward(policy_h1_act, grad_logits, g_policy_act);
    Tensor g_policy_hidden;
    relu_backward(policy_h1_pre, g_policy_act, g_policy_hidden);
    Tensor g_act_policy;
    policy_h1.backward(ft_act, g_policy_hidden, g_act_policy);

    // Clamp derivative: 1 only strictly inside (0, ACT_MAX); add both heads.
    const int width = 2 * FT_OUT;
    const float act_max = static_cast<float>(ACT_MAX);
    Tensor g_pre({batch, width});
    for (int r = 0; r < batch; ++r) {
        for (int c = 0; c < width; ++c) {
            const float z = ft_pre(r, c);
            const float mask = (z > 0.f && z < act_max) ? 1.f : 0.f;
            g_pre(r, c) = (g_act_value(r, c) + g_act_policy(r, c)) * mask;
        }
    }

    // ft_bias is added to both halves, so its gradient is the column sum.
    for (int r = 0; r < batch; ++r) {
        for (int c = 0; c < width; ++c) {
            ft_bias_grad.data[c % FT_OUT] += g_pre(r, c);
        }
    }

    if (batch > 0) {
        ft.backward(last_idx.data(), last_counts.data(), batch, g_pre);
    }
}

void PawnstormNet::zero_grad()
{
    ft.zero_grad();
    ft_bias_grad.zero();
    value_h1.zero_grad();
    value_h2.zero_grad();
    policy_h1.zero_grad();
    policy_h2.zero_grad();
}

// ---------------------------------------------------------------------------
// Checkpoint
// ---------------------------------------------------------------------------

void PawnstormNet::save(const std::string& path) const
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("PawnstormNet::save: cannot open '" + path + "'");
    }
    out.write(kCkptMagic, sizeof(kCkptMagic));
    write_pod<uint32_t>(out, kCkptVersion);
    write_pod<uint32_t>(out, kCkptTensorCount);

    // Fixed order - keep in sync with load() and the comment in model.hpp.
    for (const Tensor* t :
         {&ft.weight, &ft_bias, &value_h1.weight, &value_h1.bias, &value_h2.weight,
          &value_h2.bias, &policy_h1.weight, &policy_h1.bias, &policy_h2.weight,
          &policy_h2.bias}) {
        write_tensor(out, *t);
    }

    out.flush();
    if (!out) {
        throw std::runtime_error("PawnstormNet::save: write failed for '" + path + "'");
    }
}

PawnstormNet PawnstormNet::load(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("PawnstormNet::load: cannot open '" + path + "'");
    }
    char magic[4] = {};
    in.read(magic, sizeof(magic));
    if (!in || std::memcmp(magic, kCkptMagic, sizeof(magic)) != 0) {
        throw std::runtime_error("PawnstormNet::load: bad magic in '" + path + "'");
    }
    const uint32_t version = read_pod<uint32_t>(in);
    if (version != kCkptVersion) {
        throw std::runtime_error("PawnstormNet::load: unsupported version " +
                                 std::to_string(version));
    }
    const uint32_t tensor_count = read_pod<uint32_t>(in);
    if (tensor_count != kCkptTensorCount) {
        throw std::runtime_error("PawnstormNet::load: expected " +
                                 std::to_string(kCkptTensorCount) + " tensors, got " +
                                 std::to_string(tensor_count));
    }

    PawnstormNet net(0);  // weights are overwritten by the checkpoint
    net.ft.weight = read_tensor_expect(in, {FEATURES, FT_OUT}, "ft.weight");
    net.ft_bias = read_tensor_expect(in, {FT_OUT}, "ft_bias");
    net.value_h1.weight =
        read_tensor_expect(in, {2 * FT_OUT, VALUE_HIDDEN}, "value_h1.weight");
    net.value_h1.bias = read_tensor_expect(in, {VALUE_HIDDEN}, "value_h1.bias");
    net.value_h2.weight = read_tensor_expect(in, {VALUE_HIDDEN, 1}, "value_h2.weight");
    net.value_h2.bias = read_tensor_expect(in, {1}, "value_h2.bias");
    net.policy_h1.weight =
        read_tensor_expect(in, {2 * FT_OUT, POLICY_HIDDEN}, "policy_h1.weight");
    net.policy_h1.bias = read_tensor_expect(in, {POLICY_HIDDEN}, "policy_h1.bias");
    net.policy_h2.weight =
        read_tensor_expect(in, {POLICY_HIDDEN, POLICY_OUT}, "policy_h2.weight");
    net.policy_h2.bias = read_tensor_expect(in, {POLICY_OUT}, "policy_h2.bias");
    return net;
}

}  // namespace ps
