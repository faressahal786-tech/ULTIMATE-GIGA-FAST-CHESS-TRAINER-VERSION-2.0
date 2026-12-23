"""Tests for the Pawnstorm training model and the training loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from pawnstorm_trainer.model import (
    PawnstormNet,
    count_params,
    masked_policy_logits,
    split_counts,
)
from pawnstorm_trainer.spec import FEATURES, FT_OUT, POLICY_HIDDEN, POLICY_OUT, VALUE_HIDDEN
from pawnstorm_trainer.train import (
    TrainConfig,
    _buffer_batches,
    amp_enabled,
    clip_gradients,
    configure_cpu_threads,
    load_checkpoint,
    save_checkpoint,
    train,
)

BATCH = 4


def make_batch(batch=BATCH, c0=5, c1=7, seed=0, generator=None):
    generator = generator or torch.Generator().manual_seed(seed)
    features = torch.zeros(batch, 64, dtype=torch.long)
    for row in range(batch):
        features[row, :c0] = torch.randint(0, FEATURES, (c0,), generator=generator)
        features[row, 32 : 32 + c1] = torch.randint(
            0, FEATURES, (c1,), generator=generator
        )
    counts = torch.tensor([[c0, c1]] * batch, dtype=torch.long)
    return features, counts


class TestPawnstormNet(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = PawnstormNet()

    def test_forward_shapes(self):
        features, counts = make_batch()
        value, policy = self.model(features, counts)
        self.assertEqual(value.shape, (BATCH,))
        self.assertEqual(policy.shape, (BATCH, POLICY_OUT))

    def test_forward_accepts_total_counts(self):
        features, counts = make_batch(c0=5, c1=5)
        totals = counts.sum(dim=1)
        value_pair, policy_pair = self.model(features, counts)
        value_total, policy_total = self.model(features, totals)
        torch.testing.assert_close(value_pair, value_total)
        torch.testing.assert_close(policy_pair, policy_total)

    def test_forward_accepts_single_position_pair(self):
        features, counts = make_batch(batch=1)
        value, policy = self.model(features, counts[0])
        self.assertEqual(value.shape, (1,))
        self.assertEqual(policy.shape, (1, POLICY_OUT))

    def test_padding_is_ignored(self):
        features, counts = make_batch(c0=3, c1=4)
        padded = features.clone()
        padded[0, 3:32] = 12345  # garbage inside the padding of half 0
        padded[0, 32 + 4 :] = 999  # garbage inside the padding of half 1
        padded[1, 3:32] = torch.randint(0, FEATURES, (29,))
        expected = self.model(features, counts)
        actual = self.model(padded, counts)
        torch.testing.assert_close(expected[0], actual[0])
        torch.testing.assert_close(expected[1], actual[1])

    def test_value_head_is_finite_and_zero_at_init(self):
        features, counts = make_batch()
        value, _ = self.model(features, counts)
        self.assertTrue(torch.isfinite(value).all())
        # Spec: the final value layer is zero-initialized.
        self.assertTrue(torch.equal(value, torch.zeros_like(value)))

        with torch.no_grad():
            self.model.value_h2.weight.normal_(0, 0.1)
            self.model.value_h2.bias.normal_(0, 0.1)
        value, _ = self.model(features, counts)
        self.assertTrue(torch.isfinite(value).all())

    def test_policy_masking(self):
        logits = torch.randn(2, POLICY_OUT)
        mask = torch.zeros(2, POLICY_OUT, dtype=torch.bool)
        mask[:, :7] = True
        masked = masked_policy_logits(logits, mask)
        self.assertTrue((masked[~mask] <= -1e8).all())
        self.assertTrue(torch.equal(masked[mask], logits[mask]))
        # A shared [4096] mask broadcasts over the batch.
        shared = masked_policy_logits(logits, mask[0])
        self.assertTrue(torch.equal(shared[:, :7], logits[:, :7]))

    def test_ft_sparse_gradient(self):
        def row(first, second):
            return (
                first + [0] * (32 - len(first)) + second + [0] * (32 - len(second))
            )

        features = torch.tensor(
            [row([1, 2, 3], [4, 5]), row([2], [6])], dtype=torch.long
        )
        counts = torch.tensor([[3, 2], [1, 1]], dtype=torch.long)
        self.model.zero_grad(set_to_none=True)
        value, policy = self.model(features, counts)
        (value.pow(2).sum() + policy.pow(2).sum()).backward()

        grad = self.model.ft.weight.grad
        self.assertIsNotNone(grad)
        self.assertEqual(grad.shape, (FEATURES, FT_OUT))
        row_norms = grad.abs().sum(dim=1)
        used = {1, 2, 3, 4, 5, 6}
        for index in used:
            self.assertGreater(float(row_norms[index]), 0.0, f"row {index}")
        for index in range(FEATURES):
            if index not in used:
                self.assertEqual(float(row_norms[index]), 0.0, f"row {index}")
        self.assertGreater(float(self.model.ft_bias.grad.abs().sum()), 0.0)

    def test_count_params(self):
        expected = (
            FEATURES * FT_OUT
            + FT_OUT
            + 2 * FT_OUT * VALUE_HIDDEN
            + VALUE_HIDDEN
            + VALUE_HIDDEN
            + 1
            + 2 * FT_OUT * POLICY_HIDDEN
            + POLICY_HIDDEN
            + POLICY_HIDDEN * POLICY_OUT
            + POLICY_OUT
        )
        self.assertEqual(count_params(self.model), expected)
        self.assertEqual(count_params(self.model), 11_850_113)

    def test_split_counts(self):
        c0, c1 = split_counts(torch.tensor([[3, 4], [5, 6]]))
        self.assertEqual(c0.tolist(), [3, 5])
        self.assertEqual(c1.tolist(), [4, 6])
        # [B] totals, split evenly.
        c0, c1 = split_counts(torch.tensor([10, 9]), batch_size=2)
        self.assertEqual((c0.tolist(), c1.tolist()), ([5, 5], [5, 4]))
        # [2] alone is an explicit pair for a single position.
        c0, c1 = split_counts(torch.tensor([3, 4]))
        self.assertEqual((int(c0), int(c1)), (3, 4))

    def test_ft_activations_match_dense_reference(self):
        features, counts = make_batch(batch=6, c0=5, c1=7, seed=3)
        counts[0] = torch.tensor([0, 0])
        counts[1] = torch.tensor([32, 1])
        actual = self.model.ft_activations(features, counts)

        weight = self.model.ft.weight.detach()
        bias = self.model.ft_bias.detach()
        expected = []
        for row in range(features.shape[0]):
            stm = torch.zeros(FT_OUT)
            opp = torch.zeros(FT_OUT)
            for col in range(32):
                if col < int(counts[row, 0]):
                    stm += weight[features[row, col]]
                if col < int(counts[row, 1]):
                    opp += weight[features[row, 32 + col]]
            expected.append(
                torch.cat([(stm + bias).clamp(0, 1), (opp + bias).clamp(0, 1)])
            )
        torch.testing.assert_close(actual, torch.stack(expected))


# ---------------------------------------------------------------------------
# Training loop (uses a tiny stand-in model so checkpoints stay small)
# ---------------------------------------------------------------------------

class StubNet(nn.Module):
    def __init__(self, policy_out=POLICY_OUT):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.offset = nn.Parameter(torch.tensor(0.0))
        self.policy = nn.Linear(1, policy_out, bias=False)

    def forward(self, features, counts):
        base = (features.float() % 8).mean(dim=1, keepdim=True)
        base = base * self.scale + self.offset
        return base.squeeze(-1), self.policy(base)


def stub_batch(size=2, seed=0, policy_out=POLICY_OUT):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randint(0, 8, (size, 64), generator=generator)
    counts = torch.randint(1, 9, (size, 2), generator=generator)
    value = torch.randn(size, generator=generator)
    policy = torch.randint(0, policy_out, (size,), generator=generator)
    legal = torch.ones(size, policy_out, dtype=torch.bool)
    return {
        "features": features,
        "counts": counts,
        "value": value,
        "policy": policy,
        "legal_mask": legal,
    }


class TestTrainLoop(unittest.TestCase):
    def test_train_short_run_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                steps=4,
                batch_size=2,
                save_every=2,
                log_every=1,
                out_dir=tmp,
                seed=0,
            )
            model = StubNet()
            batches = (stub_batch(seed=i) for i in range(10))
            last = train(model, batches, cfg)

            self.assertEqual(last["step"], 4)
            checkpoint = Path(tmp) / "checkpoint.pt"
            self.assertTrue(checkpoint.exists())
            payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(payload["step"], 4)
            self.assertIn("optimizer", payload)
            self.assertIn("config", payload)

            lines = (Path(tmp) / "metrics.jsonl").read_text().strip().splitlines()
            self.assertGreaterEqual(len(lines), 5)
            self.assertTrue(all("loss" in json.loads(line) for line in lines))

            fresh = StubNet()
            load_checkpoint(checkpoint, fresh)
            for trained, loaded in zip(model.parameters(), fresh.parameters()):
                torch.testing.assert_close(trained, loaded)

    def test_train_stops_when_batches_run_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(steps=100, batch_size=2, save_every=0, log_every=0, out_dir=tmp)
            model = StubNet()
            last = train(model, (stub_batch(),), cfg)
            self.assertEqual(last["step"], 1)
            self.assertTrue((Path(tmp) / "checkpoint.pt").exists())

    def test_train_handles_keyboard_interrupt(self):
        def interrupted():
            yield stub_batch()
            yield stub_batch(seed=1)
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(steps=10, batch_size=2, save_every=0, log_every=1, out_dir=tmp)
            model = StubNet()
            result = train(model, interrupted(), cfg)
            self.assertTrue(result.get("interrupted"))
            self.assertTrue((Path(tmp) / "checkpoint.pt").exists())

    def test_train_accepts_tuple_and_soft_policy_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            batch = stub_batch()
            onehot = torch.zeros(2, POLICY_OUT)
            onehot[torch.arange(2), batch["policy"]] = 1.0
            tuple_batch = (
                batch["features"],
                batch["counts"],
                batch["value"],
                onehot,
                batch["legal_mask"],
            )
            cfg = TrainConfig(steps=1, batch_size=2, save_every=0, log_every=0, out_dir=tmp)
            last = train(StubNet(), [tuple_batch], cfg)
            self.assertEqual(last["step"], 1)
            self.assertTrue(torch.isfinite(torch.tensor(last["loss"])))

    def test_checkpoint_optimizer_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = StubNet()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
            loss = model(*[stub_batch()[k] for k in ("features", "counts")])[0].sum()
            loss.backward()
            optimizer.step()
            path = Path(tmp) / "nested" / "checkpoint.pt"
            save_checkpoint(path, model, optimizer, step=3, metrics={"loss": 1.5})
            fresh = StubNet()
            fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=1e-2)
            payload = load_checkpoint(path, fresh, fresh_optimizer)
            self.assertEqual(payload["step"], 3)
            self.assertEqual(payload["metrics"], {"loss": 1.5})
            self.assertEqual(
                fresh_optimizer.param_groups[0]["lr"],
                optimizer.param_groups[0]["lr"],
            )

    def test_last_metrics_are_filled_without_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(steps=2, batch_size=2, save_every=0, log_every=0, out_dir=tmp)
            last = train(StubNet(), (stub_batch(seed=i) for i in range(3)), cfg)
            self.assertEqual(last["step"], 2)
            for key in ("loss", "value_loss", "policy_loss", "lr"):
                self.assertIn(key, last)

    def test_clip_gradients_matches_torch(self):
        torch.manual_seed(0)
        params = [
            nn.Parameter(torch.randn(8, 4)),
            nn.Parameter(torch.randn(5000)),  # big enough for the dot-product path
        ]
        for param in params:
            param.grad = torch.randn_like(param) * 10.0
        reference = [param.grad.clone() for param in params]
        expected_norm = torch.nn.utils.clip_grad_norm_(params, 0.5)
        expected = [param.grad.clone() for param in params]
        for param, original in zip(params, reference):
            param.grad = original.clone()
        total = clip_gradients(params, 0.5)
        self.assertAlmostEqual(float(total), float(expected_norm), places=3)
        for param, want in zip(params, expected):
            torch.testing.assert_close(param.grad, want, rtol=1e-4, atol=1e-6)

    def test_clip_gradients_keeps_small_gradients(self):
        params = [nn.Parameter(torch.zeros(4))]
        params[0].grad = torch.tensor([0.1, 0.2, 0.3, 0.4])
        before = params[0].grad.clone()
        clip_gradients(params, 5.0)
        self.assertTrue(torch.equal(params[0].grad, before))
        self.assertIsNone(clip_gradients([nn.Parameter(torch.zeros(1))], 5.0))

    def test_configure_cpu_threads(self):
        original = torch.get_num_threads()
        try:
            self.assertEqual(configure_cpu_threads(2), 2)
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertGreaterEqual(configure_cpu_threads(0), 1)
        finally:
            torch.set_num_threads(original)

    def test_buffer_batches_prefers_prefetch(self):
        class FakeBuffer:
            def __init__(self):
                self.calls = []

            def prefetch(self, batch_size, rng=None, depth=1):
                self.calls.append(batch_size)
                return iter([stub_batch()])

            def sample_batch(self, *args, **kwargs):  # pragma: no cover - must not run
                raise AssertionError("sample_batch should not be used when prefetch exists")

        buffer = FakeBuffer()
        batches = _buffer_batches(buffer, TrainConfig(batch_size=2))
        self.assertEqual(tuple(next(batches)["features"].shape), (2, 64))
        self.assertEqual(buffer.calls, [2])


class TestDeviceAndAmp(unittest.TestCase):
    def test_amp_enabled_only_on_cuda(self):
        self.assertFalse(amp_enabled(TrainConfig(amp=True), torch.device("cpu")))
        self.assertFalse(amp_enabled(TrainConfig(amp=False), torch.device("cuda")))
        self.assertTrue(amp_enabled(TrainConfig(amp=True), torch.device("cuda")))
        self.assertTrue(amp_enabled(TrainConfig(amp=True), "cuda:0"))

    def test_amp_on_cpu_warns_and_trains_in_fp32(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                steps=1, batch_size=2, save_every=0, log_every=0, out_dir=tmp, amp=True
            )
            with self.assertWarns(UserWarning):
                last = train(StubNet(), [stub_batch()], cfg)
            self.assertEqual(last["step"], 1)
            self.assertFalse(last["amp"])
            self.assertEqual(last["device"], "cpu")

    def test_auto_device_falls_back_to_cpu_without_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                steps=2, batch_size=2, save_every=0, log_every=0,
                out_dir=tmp, device="auto",
            )
            with mock.patch("torch.cuda.is_available", return_value=False):
                last = train(StubNet(), (stub_batch(seed=i) for i in range(3)), cfg)
            self.assertEqual(last["step"], 2)
            self.assertEqual(last["device"], "cpu")

    def test_gpu_alias_resolves_without_cuda(self):
        # "gpu" is an alias for cuda: same warning + CPU fallback on a CPU box.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainConfig(
                steps=1, batch_size=2, save_every=0, log_every=0,
                out_dir=tmp, device="gpu",
            )
            with mock.patch("torch.cuda.is_available", return_value=False):
                with self.assertWarns(UserWarning):
                    last = train(StubNet(), [stub_batch()], cfg)
            self.assertEqual(last["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
