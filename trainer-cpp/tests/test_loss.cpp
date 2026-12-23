// Tests for the training losses: hand-computed values, parity against
// PyTorch-generated references (hardcoded below, generated from trainer/ with
// torch), masking behavior, finite-difference gradient checks and edge cases.
//
// The reference numbers were produced with
//     F.smooth_l1_loss(pred, target) / 400
//     F.cross_entropy(logits, target)             # legal mask via masked_fill
// and are compared with 1e-5 tolerance.  PyTorch masks with -1e9 instead of
// -inf, so its masked softmax entries are ~1e-13 rather than exactly zero;
// our gradients are exact zeros there, which is within tolerance.

#include "ps/check.hpp"
#include "ps/loss.hpp"

#include <cmath>
#include <utility>
#include <vector>

namespace {

constexpr float kTol = 1e-5f;

template <typename Fn>
ps::Tensor make_tensor(std::vector<int> shape, Fn fn)
{
    ps::Tensor t(std::move(shape));
    for (int r = 0; r < t.rows(); ++r) {
        for (int c = 0; c < t.cols(); ++c) {
            t(r, c) = fn(r, c);
        }
    }
    return t;
}

// ---------------------------------------------------------------------------
// PyTorch references
// ---------------------------------------------------------------------------

// value: pred={0.3,-1.7,2.5,-0.5,100} target={0,0.5,2,-3,-1000}
const float kValueLoss = 0.551684976f;
const float kValueGrad[] = {0.000150000007f, -0.000500000024f, 0.000250000012f,
                            0.000500000024f, 0.000500000024f};

// policy small: logits[r][c] = (((r*6+c)*17 % 23) - 11) / 4, target={2,0,5}
const float kPolicySmallLoss = 2.94300294f;
const float kPolicySmallGrad[] = {
    0.00085573527f,  0.0599916875f,  -0.319947392f,  0.0029868097f,
    0.209391564f,    0.0467215739f,  -0.317690253f,  0.00349044241f,
    0.244698927f,    0.0545997098f,  0.012182842f,   0.00271835923f,
    0.149035677f,    0.0332543515f,  0.00742004905f, 0.0016556367f,
    0.116069093f,    -0.307434827f};

// policy large: logits[r][c] = ((c*37 + r*101) % 199 - 99) / 8, target={123,4000}
// mask[r][c] = (c % 7 == 0) || c == target[r]
// grad entries at (0,0) (0,1) (0,7) (0,123) (0,124) (1,0) (1,3997) (1,4000) (1,4001)
const float kPolicyLargeMaskedLoss = 14.3464642f;
const float kPolicyLargeMaskedGrad[] = {3.60746155e-13f, 0.f, 6.5224437e-10f,
                                        -0.499111176f, 0.f, 1.06659876e-07f,
                                        5.82343182e-06f, -0.5f, 0.f};
const float kPolicyLargeLoss = 16.2934284f;
const float kPolicyLargeGrad[] = {5.08286243e-14f, 5.18466043e-12f,
                                  9.19003068e-11f, -0.499874771f,
                                  2.010311e-13f, 1.54163917e-08f,
                                  8.41706481e-07f, -0.5f, 1.43394785e-09f};

// masked small shared: logits {0.5,-1,2,0.25,-3},{1,0.5,0,-0.5,2}
// mask={1,0,1,1,0}, target={2,0}
const float kPolicySharedMaskLoss = 0.399313658f;
const float kPolicySharedMaskGrad[] = {0.0798659474f, 0.f, -0.142065644f,
                                       0.0621996596f, 0.f, -0.185734153f,
                                       0.f, 0.115611941f, 0.0701221898f, 0.f};

// masked small per-row: mask rows {1,0,1,0,0},{0,1,0,1,1}, target={2,4}
const float kPolicyRowMaskLoss = 0.233890608f;
const float kPolicyRowMaskGrad[] = {0.0912127495f, 0.f, -0.0912127793f, 0.f,
                                    0.f, 0.f, 0.085476391f, 0.f,
                                    0.0314450078f, -0.116921395f};

// equal logits [1, 4096] = 5, target 1000: loss = ln(4096)
const float kEqualLoss = 8.31776619f;
const float kEqualTargetGrad = -0.999755859f;
const float kEqualOtherGrad = 0.000244140625f;

// clamp: logits={1,3,100,50}, mask={1,1,0,0}, target=1 (the best legal move)
const float kClampLoss = 0.126928046f;
const float kClampGrad[] = {0.119202912f, -0.119202971f, 0.f, 0.f};

// ---------------------------------------------------------------------------
// value_loss
// ---------------------------------------------------------------------------

void value_loss_hand_computed()
{
    ps::Tensor grad;
    // |x| = 0.5 < 1: 0.5 * x^2 = 0.125, /400; grad = x / 400.
    float loss = ps::value_loss(ps::Tensor({1}, 0.5f), {0.f}, grad);
    CHECK_NEAR(loss, 0.125f / 400.f, 1e-9);
    CHECK_EQ(grad.shape, std::vector<int>{1});
    CHECK_NEAR(grad.data[0], 0.5f / 400.f, 1e-9);

    // |x| = 2 >= 1: |x| - 0.5 = 1.5, /400; grad = sign(x) / 400.
    loss = ps::value_loss(ps::Tensor({1}, 2.f), {0.f}, grad);
    CHECK_NEAR(loss, 1.5f / 400.f, 1e-9);
    CHECK_NEAR(grad.data[0], 1.f / 400.f, 1e-9);

    loss = ps::value_loss(ps::Tensor({1}, -2.f), {0.f}, grad);
    CHECK_NEAR(loss, 1.5f / 400.f, 1e-9);
    CHECK_NEAR(grad.data[0], -1.f / 400.f, 1e-9);

    // Exactly at the beta boundary: |x| - 0.5 == 0.5 * x^2 there, grad = 1.
    loss = ps::value_loss(ps::Tensor({1}, 1.f), {0.f}, grad);
    CHECK_NEAR(loss, 0.5f / 400.f, 1e-9);
    CHECK_NEAR(grad.data[0], 1.f / 400.f, 1e-9);

    // Batch of 2: (0.5 + 9.5) / 2 / 400, grads [-1, 1] / (2 * 400).
    ps::Tensor pred({2});
    pred.data = {-1.f, 10.f};
    loss = ps::value_loss(pred, {0.f, 0.f}, grad);
    CHECK_NEAR(loss, 10.f / 2.f / 400.f, 1e-9);
    CHECK_NEAR(grad.data[0], -1.f / 800.f, 1e-9);
    CHECK_NEAR(grad.data[1], 1.f / 800.f, 1e-9);

    // A 2-D [B, 1] prediction keeps its shape in the gradient.
    ps::Tensor column({2, 1});
    column.data = {0.25f, -3.f};
    loss = ps::value_loss(column, {0.f, 0.f}, grad);
    CHECK_EQ(grad.shape, std::vector<int>({2, 1}));
    CHECK_NEAR(loss, (0.03125f + 2.5f) / 2.f / 400.f, 1e-9);
    CHECK_NEAR(grad(0, 0), 0.25f / 800.f, 1e-9);
    CHECK_NEAR(grad(1, 0), -1.f / 800.f, 1e-9);

    // Mismatched target size is rejected.
    CHECK_THROW(ps::value_loss(ps::Tensor({2}), {0.f}, grad),
                std::invalid_argument);

    // Zero-sized input: zero loss, empty gradient.
    loss = ps::value_loss(ps::Tensor({0}), {}, grad);
    CHECK_NEAR(loss, 0.f, 0.f);
    CHECK_EQ(grad.size(), 0);
}

void value_loss_matches_python()
{
    ps::Tensor pred({5});
    pred.data = {0.3f, -1.7f, 2.5f, -0.5f, 100.f};
    const std::vector<float> target = {0.f, 0.5f, 2.f, -3.f, -1000.f};
    ps::Tensor grad;
    const float loss = ps::value_loss(pred, target, grad);
    CHECK_NEAR(loss, kValueLoss, kTol);
    for (int i = 0; i < 5; ++i) {
        CHECK_NEAR(grad.data[static_cast<std::size_t>(i)], kValueGrad[i], kTol);
    }
}

void value_loss_gradient_check()
{
    ps::Tensor pred({4});
    pred.data = {0.2f, -2.5f, 3.1f, -0.4f};
    const std::vector<float> target = {0.1f, 0.5f, 1.2f, 0.f};

    ps::Tensor grad;
    ps::value_loss(pred, target, grad);

    const float h = 1e-2f;
    for (int i = 0; i < 4; ++i) {
        ps::Tensor scratch;
        ps::Tensor plus = pred;
        ps::Tensor minus = pred;
        plus.data[static_cast<std::size_t>(i)] += h;
        minus.data[static_cast<std::size_t>(i)] -= h;
        const float lp = ps::value_loss(plus, target, scratch);
        const float lm = ps::value_loss(minus, target, scratch);
        const float numeric = (lp - lm) / (2.f * h);
        CHECK_NEAR(grad.data[static_cast<std::size_t>(i)], numeric, 1e-6f);
    }
}

// ---------------------------------------------------------------------------
// policy_loss_masked
// ---------------------------------------------------------------------------

void policy_loss_hand_computed()
{
    ps::Tensor grad;
    // Two equal logits, target 0: loss ln 2, grad (softmax - onehot) / 1.
    ps::Tensor logits({1, 2}, 0.f);
    float loss = ps::policy_loss_masked(logits, {0}, grad);
    CHECK_NEAR(loss, std::log(2.f), 1e-6);
    CHECK_EQ(grad.shape, std::vector<int>({1, 2}));
    CHECK_NEAR(grad(0, 0), -0.5f, 1e-6);
    CHECK_NEAR(grad(0, 1), 0.5f, 1e-6);

    // Four equal logits, target 1: loss ln 4, grad (1/4 - onehot).
    logits = ps::Tensor({1, 4}, 0.f);
    loss = ps::policy_loss_masked(logits, {1}, grad);
    CHECK_NEAR(loss, std::log(4.f), 1e-6);
    for (int c = 0; c < 4; ++c) {
        CHECK_NEAR(grad(0, c), 0.25f - (c == 1 ? 1.f : 0.f), 1e-6);
    }

    // Two rows, logits {{0,1},{2,0}}, targets {1,0}: mean of the two
    // cross-entropies, gradient (softmax - onehot) / 2.
    logits = ps::Tensor({2, 2});
    logits.data = {0.f, 1.f, 2.f, 0.f};
    loss = ps::policy_loss_masked(logits, {1, 0}, grad);
    const float e1 = std::exp(1.f);
    const float e2 = std::exp(2.f);
    const float row0 = std::log(1.f + e1) - 1.f;
    const float row1 = std::log(1.f + std::exp(-2.f));
    CHECK_NEAR(loss, (row0 + row1) / 2.f, 1e-6);
    CHECK_NEAR(grad(0, 0), (1.f / (1.f + e1)) / 2.f, 1e-6);
    CHECK_NEAR(grad(0, 1), (e1 / (1.f + e1) - 1.f) / 2.f, 1e-6);
    CHECK_NEAR(grad(1, 0), (e2 / (1.f + e2) - 1.f) / 2.f, 1e-6);
    CHECK_NEAR(grad(1, 1), (1.f / (1.f + e2)) / 2.f, 1e-6);
}

void policy_loss_matches_python_small()
{
    const ps::Tensor logits = make_tensor({3, 6}, [](int r, int c) {
        return static_cast<float>(((r * 6 + c) * 17) % 23 - 11) / 4.f;
    });
    const std::vector<int> target = {2, 0, 5};
    ps::Tensor grad;
    const float loss = ps::policy_loss_masked(logits, target, grad);
    CHECK_NEAR(loss, kPolicySmallLoss, kTol);
    for (int i = 0; i < 18; ++i) {
        CHECK_NEAR(grad.data[static_cast<std::size_t>(i)], kPolicySmallGrad[i],
                   kTol);
    }
}

void policy_loss_matches_python_large()
{
    constexpr int kClasses = 4096;
    const std::vector<int> target = {123, 4000};
    const ps::Tensor logits = make_tensor({2, kClasses}, [](int r, int c) {
        return static_cast<float>((c * 37 + r * 101) % 199 - 99) / 8.f;
    });
    ps::Tensor mask({2, kClasses});
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < kClasses; ++c) {
            mask(r, c) = (c % 7 == 0 || c == target[static_cast<std::size_t>(r)])
                             ? 1.f
                             : 0.f;
        }
    }
    const int probe[] = {0, 1, 7, 123, 124};
    const int probe_row1[] = {0, 3997, 4000, 4001};

    ps::Tensor grad;
    float loss = ps::policy_loss_masked(logits, target, grad, &mask);
    CHECK_NEAR(loss, kPolicyLargeMaskedLoss, kTol);
    for (int i = 0; i < 5; ++i) {
        CHECK_NEAR(grad(0, probe[i]), kPolicyLargeMaskedGrad[i], kTol);
    }
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(grad(1, probe_row1[i]), kPolicyLargeMaskedGrad[5 + i], kTol);
    }
    // Masked-out entries get exactly zero gradient; every row sums to zero.
    for (int r = 0; r < 2; ++r) {
        double row_sum = 0.0;
        for (int c = 0; c < kClasses; ++c) {
            if (mask(r, c) == 0.f) {
                CHECK_EQ(grad(r, c), 0.f);
            }
            row_sum += grad(r, c);
        }
        CHECK_NEAR(row_sum, 0.0, 1e-5);
    }

    // Same logits without a mask.
    loss = ps::policy_loss_masked(logits, target, grad);
    CHECK_NEAR(loss, kPolicyLargeLoss, kTol);
    for (int i = 0; i < 5; ++i) {
        CHECK_NEAR(grad(0, probe[i]), kPolicyLargeGrad[i], kTol);
    }
    for (int i = 0; i < 4; ++i) {
        CHECK_NEAR(grad(1, probe_row1[i]), kPolicyLargeGrad[5 + i], kTol);
    }
}

void policy_loss_masking()
{
    ps::Tensor logits({2, 5});
    logits.data = {0.5f, -1.f, 2.f,  0.25f, -3.f,
                   1.f,  0.5f, 0.f, -0.5f, 2.f};
    ps::Tensor grad;

    // Shared [C] mask, given both as a 1-D and as a [1, C] tensor.
    ps::Tensor shared({5});
    shared.data = {1.f, 0.f, 1.f, 1.f, 0.f};
    float loss = ps::policy_loss_masked(logits, {2, 0}, grad, &shared);
    CHECK_NEAR(loss, kPolicySharedMaskLoss, kTol);
    for (int i = 0; i < 10; ++i) {
        CHECK_NEAR(grad.data[static_cast<std::size_t>(i)],
                   kPolicySharedMaskGrad[i], kTol);
    }
    CHECK_EQ(grad(0, 1), 0.f);
    CHECK_EQ(grad(1, 4), 0.f);

    ps::Tensor shared_2d({1, 5});
    shared_2d.data = shared.data;
    CHECK_NEAR(ps::policy_loss_masked(logits, {2, 0}, grad, &shared_2d), loss,
               1e-7);

    // Per-row [B, C] mask.
    ps::Tensor per_row({2, 5});
    per_row.data = {1.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 1.f, 1.f};
    loss = ps::policy_loss_masked(logits, {2, 4}, grad, &per_row);
    CHECK_NEAR(loss, kPolicyRowMaskLoss, kTol);
    for (int i = 0; i < 10; ++i) {
        CHECK_NEAR(grad.data[static_cast<std::size_t>(i)],
                   kPolicyRowMaskGrad[i], kTol);
    }

    // An illegal target is clamped to the highest-logit legal move: with
    // logits {1,3,100,50} and legal {0,1} it behaves exactly like target 1.
    ps::Tensor clamp_logits({1, 4});
    clamp_logits.data = {1.f, 3.f, 100.f, 50.f};
    ps::Tensor clamp_mask({4});
    clamp_mask.data = {1.f, 1.f, 0.f, 0.f};
    ps::Tensor clamped_grad;
    const float clamped =
        ps::policy_loss_masked(clamp_logits, {2}, clamped_grad, &clamp_mask);
    ps::Tensor reference_grad;
    const float reference =
        ps::policy_loss_masked(clamp_logits, {1}, reference_grad, &clamp_mask);
    CHECK_NEAR(clamped, kClampLoss, kTol);
    CHECK_NEAR(clamped, reference, 1e-7);
    for (int c = 0; c < 4; ++c) {
        CHECK_NEAR(clamped_grad(0, c), kClampGrad[c], kTol);
        CHECK_NEAR(clamped_grad(0, c), reference_grad(0, c), 1e-7);
    }

    // A row with no legal move at all falls back to all moves legal.
    ps::Tensor none({5}, 0.f);
    ps::Tensor fallback_grad;
    ps::Tensor plain_grad;
    const float fallback =
        ps::policy_loss_masked(logits, {2, 0}, fallback_grad, &none);
    const float plain = ps::policy_loss_masked(logits, {2, 0}, plain_grad);
    CHECK_NEAR(fallback, plain, 1e-7);
    for (int i = 0; i < 10; ++i) {
        CHECK_NEAR(fallback_grad.data[static_cast<std::size_t>(i)],
                   plain_grad.data[static_cast<std::size_t>(i)], 1e-7);
    }

    // Bad shapes are rejected.
    ps::Tensor bad_mask({3});
    CHECK_THROW(ps::policy_loss_masked(logits, {2, 0}, grad, &bad_mask),
                std::invalid_argument);
    CHECK_THROW(ps::policy_loss_masked(logits, {2}, grad), std::invalid_argument);
    CHECK_THROW(ps::policy_loss_masked(logits, {2, 7}, grad),
                std::invalid_argument);
    CHECK_THROW(ps::policy_loss_masked(ps::Tensor({8}), {0}, grad),
                std::invalid_argument);
}

void policy_loss_edge_cases()
{
    // All-equal logits over 4096 moves give exactly ln(4096).
    ps::Tensor grad;
    const ps::Tensor equal({1, 4096}, 5.f);
    const float loss = ps::policy_loss_masked(equal, {1000}, grad);
    CHECK_NEAR(loss, kEqualLoss, 1e-6);
    CHECK_NEAR(loss, std::log(4096.f), 1e-6);
    CHECK_NEAR(grad(0, 1000), kEqualTargetGrad, 1e-6);
    CHECK_NEAR(grad(0, 0), kEqualOtherGrad, 1e-6);
    CHECK_EQ(grad.rows(), 1);
    CHECK_EQ(grad.cols(), 4096);

    // B = 1 with a single class: probability 1, loss 0, gradient 0.
    ps::Tensor one({1, 1}, 1.5f);
    CHECK_NEAR(ps::policy_loss_masked(one, {0}, grad), 0.f, 0.f);
    CHECK_NEAR(grad(0, 0), 0.f, 0.f);

    // An empty batch is a no-op.
    ps::Tensor empty_logits({0, 4096});
    CHECK_NEAR(ps::policy_loss_masked(empty_logits, {}, grad), 0.f, 0.f);
    CHECK_EQ(grad.size(), 0);

    // Very large logits stay finite (max-subtracted softmax).
    ps::Tensor big({1, 3});
    big.data = {1000.f, 1001.f, 1002.f};
    const float big_loss = ps::policy_loss_masked(big, {2}, grad);
    CHECK(std::isfinite(big_loss));
    CHECK_NEAR(grad(0, 0) + grad(0, 1) + grad(0, 2), 0.f, 1e-6);
}

void policy_loss_gradient_check()
{
    constexpr int kRows = 2;
    constexpr int kCols = 7;
    ps::Tensor logits = make_tensor({kRows, kCols}, [](int r, int c) {
        return static_cast<float>((r * 7 + c) % 5 - 2) * 0.35f;
    });
    const std::vector<int> target = {3, 1};
    ps::Tensor mask({kRows, kCols}, 1.f);
    mask(0, 0) = 0.f;  // masked-out entries must have zero gradient too
    mask(0, 4) = 0.f;
    mask(1, 6) = 0.f;

    ps::Tensor grad;
    ps::policy_loss_masked(logits, target, grad, &mask);

    const float h = 1e-2f;
    for (int r = 0; r < kRows; ++r) {
        for (int c = 0; c < kCols; ++c) {
            ps::Tensor scratch;
            ps::Tensor plus = logits;
            ps::Tensor minus = logits;
            plus(r, c) += h;
            minus(r, c) -= h;
            const float lp = ps::policy_loss_masked(plus, target, scratch, &mask);
            const float lm = ps::policy_loss_masked(minus, target, scratch, &mask);
            const float numeric = (lp - lm) / (2.f * h);
            CHECK_NEAR(grad(r, c), numeric, 2e-4f);
            if (mask(r, c) == 0.f) {
                CHECK_EQ(grad(r, c), 0.f);
            }
        }
    }
}

}  // namespace

RUN_TEST(value_loss_hand_computed)
RUN_TEST(value_loss_matches_python)
RUN_TEST(value_loss_gradient_check)
RUN_TEST(policy_loss_hand_computed)
RUN_TEST(policy_loss_matches_python_small)
RUN_TEST(policy_loss_matches_python_large)
RUN_TEST(policy_loss_masking)
RUN_TEST(policy_loss_edge_cases)
RUN_TEST(policy_loss_gradient_check)
