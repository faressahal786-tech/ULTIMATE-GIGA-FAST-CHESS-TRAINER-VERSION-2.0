"""Tests for quantization, .psw serialization and integer emulation."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pawnstorm_trainer.export import (
    NetworkWeights,
    emulate_activations,
    emulate_int_forward,
    emulate_int_policy,
    parity_check,
    quantize,
    random_positions,
    read_psw,
    write_psw,
)
from pawnstorm_trainer.model import PawnstormNet
from pawnstorm_trainer.spec import (
    FEATURES,
    FT_OUT,
    POLICY_HIDDEN,
    POLICY_OUT,
    PSW_HEADER_SIZE,
    VALUE_HIDDEN,
)

HEADER = "<4sIIIIIIBBBBff24s"


def tiny_weights(
    features=8,
    ft_out=4,
    value_hidden=3,
    policy_hidden=2,
    policy_out=5,
    seed=0,
    **overrides,
) -> NetworkWeights:
    """Small random weights for fast serialization/emulation tests."""
    rng = np.random.default_rng(seed)
    weights = NetworkWeights(
        ft_weights=rng.integers(-100, 101, (features, ft_out)).astype(np.int16),
        ft_bias=rng.integers(-100, 101, ft_out).astype(np.int16),
        value_w1=rng.integers(-20, 21, (2 * ft_out, value_hidden)).astype(np.int8),
        value_b1=rng.integers(-100, 101, value_hidden).astype(np.int32),
        value_w2=rng.integers(-20, 21, value_hidden).astype(np.int8),
        value_b2=np.int32(7),
        policy_w1=rng.integers(-20, 21, (2 * ft_out, policy_hidden)).astype(np.int8),
        policy_b1=rng.integers(-100, 101, policy_hidden).astype(np.int32),
        policy_w2=rng.integers(-20, 21, (policy_hidden, policy_out)).astype(
            np.int8
        ),
        policy_b2=rng.integers(-100, 101, policy_out).astype(np.int32),
        shift1=1,
        shift2=2,
        shift3=1,
        shift4=2,
        value_scale=0.5,
        policy_scale=0.25,
    )
    for name, value in overrides.items():
        setattr(weights, name, value)
    return weights


def spec_weights(dtype=np.int16) -> NetworkWeights:
    """Zero weights with the full spec dimensions (23.4 MB .psw file)."""
    return NetworkWeights(
        ft_weights=np.zeros((FEATURES, FT_OUT), dtype),
        ft_bias=np.zeros(FT_OUT, dtype),
        value_w1=np.zeros((2 * FT_OUT, VALUE_HIDDEN), np.int8),
        value_b1=np.zeros(VALUE_HIDDEN, np.int32),
        value_w2=np.zeros(VALUE_HIDDEN, np.int8),
        value_b2=0,
        policy_w1=np.zeros((2 * FT_OUT, POLICY_HIDDEN), np.int8),
        policy_b1=np.zeros(POLICY_HIDDEN, np.int32),
        policy_w2=np.zeros((POLICY_HIDDEN, POLICY_OUT), np.int8),
        policy_b2=np.zeros(POLICY_OUT, np.int32),
    )


class TestPswFormat(unittest.TestCase):
    def test_header_fields_and_section_sizes(self):
        weights = tiny_weights()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.psw"
            write_psw(weights, path)
            raw = path.read_bytes()

            self.assertEqual(len(raw), weights.file_size)
            header = struct.unpack(HEADER, raw[:PSW_HEADER_SIZE])
            self.assertEqual(header[0], b"PSW1")
            self.assertEqual(header[1], 2)  # version (dense weights are i8)
            self.assertEqual(header[2], 8)  # features
            self.assertEqual(header[3], 4)  # ft_out
            self.assertEqual(header[4], 3)  # value_hidden
            self.assertEqual(header[5], 2)  # policy_hidden
            self.assertEqual(header[6], 5)  # policy_out
            self.assertEqual(header[7:11], (1, 2, 1, 2))  # shifts
            self.assertAlmostEqual(header[11], 0.5)  # value_scale
            self.assertAlmostEqual(header[12], 0.25)  # policy_scale
            self.assertEqual(header[13], b"\x00" * 24)  # reserved

            sections = sum(
                array.size * np.dtype(dtype).itemsize
                for _, array, dtype in [
                    ("ft_weights", weights.ft_weights, "<i2"),
                    ("ft_bias", weights.ft_bias, "<i2"),
                    ("value_w1", weights.value_w1, "<i1"),
                    ("value_b1", weights.value_b1, "<i4"),
                    ("value_w2", weights.value_w2, "<i1"),
                    ("value_b2", np.asarray([weights.value_b2]), "<i4"),
                    ("policy_w1", weights.policy_w1, "<i1"),
                    ("policy_b1", weights.policy_b1, "<i4"),
                    ("policy_w2", weights.policy_w2, "<i1"),
                    ("policy_b2", weights.policy_b2, "<i4"),
                ]
            )
            self.assertEqual(len(raw), PSW_HEADER_SIZE + sections)

    def test_spec_section_sizes(self):
        expected = (
            PSW_HEADER_SIZE
            + FEATURES * FT_OUT * 2
            + FT_OUT * 2
            + 2 * FT_OUT * VALUE_HIDDEN
            + VALUE_HIDDEN * 4
            + VALUE_HIDDEN
            + 4
            + 2 * FT_OUT * POLICY_HIDDEN
            + POLICY_HIDDEN * 4
            + POLICY_HIDDEN * POLICY_OUT
            + POLICY_OUT * 4
        )
        self.assertEqual(expected, 23_397_348)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.psw"
            write_psw(spec_weights(), path)
            self.assertEqual(path.stat().st_size, expected)
            loaded = read_psw(path)
            self.assertEqual(loaded.file_size, expected)
            self.assertEqual(loaded.ft_weights.shape, (FEATURES, FT_OUT))
            self.assertEqual(loaded.policy_w2.shape, (POLICY_HIDDEN, POLICY_OUT))

    def test_roundtrip(self):
        weights = tiny_weights(seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "tiny.psw"
            write_psw(weights, path)
            loaded = read_psw(path)
        for name in (
            "ft_weights",
            "ft_bias",
            "value_w1",
            "value_b1",
            "value_w2",
            "policy_w1",
            "policy_b1",
            "policy_w2",
            "policy_b2",
        ):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(weights, name))
        self.assertEqual(loaded.value_b2, weights.value_b2)
        self.assertEqual(loaded.shifts, weights.shifts)
        self.assertEqual(loaded.value_scale, weights.value_scale)
        self.assertEqual(loaded.policy_scale, weights.policy_scale)
        self.assertEqual(loaded.header_dict(), weights.header_dict())

    def test_bad_magic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.psw"
            path.write_bytes(b"XXXX" + b"\x00" * 60)
            with self.assertRaises(ValueError):
                read_psw(path)

    def test_truncated_file(self):
        weights = tiny_weights()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truncated.psw"
            write_psw(weights, path)
            path.write_bytes(path.read_bytes()[:-3])
            with self.assertRaises(ValueError):
                read_psw(path)


class TestQuantize(unittest.TestCase):
    def test_ranges_and_shapes(self):
        torch.manual_seed(0)
        model = PawnstormNet()
        weights = quantize(model)
        self.assertEqual(weights.ft_weights.shape, (FEATURES, FT_OUT))
        self.assertEqual(weights.ft_weights.dtype, np.int16)
        for name in ("value_w1", "value_w2", "policy_w1", "policy_w2"):
            dense = getattr(weights, name)
            self.assertEqual(dense.dtype, np.int8, name)
            self.assertLessEqual(int(np.abs(dense.astype(np.int32)).max()), 127, name)
        self.assertEqual(weights.value_w1.shape, (2 * FT_OUT, VALUE_HIDDEN))
        self.assertEqual(weights.policy_w2.shape, (POLICY_HIDDEN, POLICY_OUT))


class TestIntegerEmulation(unittest.TestCase):
    def test_manual_reference(self):
        """Hand-computed 2-feature, 1-hidden-unit example."""
        weights = NetworkWeights(
            ft_weights=np.array([[3, -1], [-5, 4]], dtype=np.int16),
            ft_bias=np.array([1, -2], dtype=np.int16),
            value_w1=np.array([[10], [-3], [0], [0]], dtype=np.int8),
            value_b1=np.array([7], dtype=np.int32),
            value_w2=np.array([5], dtype=np.int8),
            value_b2=-12,
            policy_w1=np.array([[4], [6], [0], [0]], dtype=np.int8),
            policy_b1=np.array([-2], dtype=np.int32),
            policy_w2=np.array([[3]], dtype=np.int8),
            policy_b2=np.array([5], dtype=np.int32),
            shift1=1,
            shift2=1,
            shift3=1,
            shift4=1,
            value_scale=1.0,
            policy_scale=1.0,
        )
        features = np.zeros(64, dtype=np.int64)
        features[0], features[1] = 0, 1
        counts = np.array([2, 0])

        # stm: acc = [1 + 3 - 5, -2 - 1 + 4] = [-1, 1] -> clamp -> [0, 1]
        # opp: acc = bias = [1, -2] -> clamp -> [1, 0]
        np.testing.assert_array_equal(
            emulate_activations(weights, features, counts),
            np.array([0, 1, 1, 0], dtype=np.int32),
        )
        # v1 = 7 + (-3) = 4; h1 = 4 >> 1 = 2; v2 = -12 + 10 = -2;
        # arithmetic shift: -2 >> 1 = -1; value = -1 * 1.0.
        self.assertEqual(emulate_int_forward(weights, features, counts), -1)
        # p1 = -2 + 6 = 4; hp = 2; logits = (5 + 6) >> 1 = 5.
        np.testing.assert_array_equal(
            emulate_int_policy(weights, features, counts), np.array([5], dtype=np.int32)
        )

    def test_activations_clamp_at_127(self):
        """The u8 x i8 kernel needs activations <= 127 so maddubs cannot saturate."""
        weights = tiny_weights(
            ft_out=1,
            value_hidden=1,
            policy_hidden=1,
            policy_out=1,
            ft_weights=np.array([[200]], dtype=np.int16),
            ft_bias=np.array([0], dtype=np.int16),
        )
        features = np.zeros(64, dtype=np.int64)
        activations = emulate_activations(weights, features, np.array([1, 0]))
        np.testing.assert_array_equal(
            activations, np.array([127, 0], dtype=np.int32)
        )

    def test_accumulator_wraps_as_i16(self):
        weights = tiny_weights(
            ft_out=1,
            value_hidden=1,
            policy_hidden=1,
            policy_out=1,
            ft_weights=np.array([[2]], dtype=np.int16),
            ft_bias=np.array([32767], dtype=np.int16),
        )
        # stm: 32767 + 2 wraps to -32767, which clamps to 0.
        # opp: no features, so the raw bias 32767 clamps to 127.
        features = np.zeros(64, dtype=np.int64)
        activations = emulate_activations(weights, features, np.array([1, 0]))
        np.testing.assert_array_equal(
            activations, np.array([0, 127], dtype=np.int32)
        )

    def test_padding_is_ignored(self):
        weights = tiny_weights(seed=5)
        features = np.zeros(64, dtype=np.int64)
        features[:3] = [0, 1, 2]
        features[32:35] = [3, 4, 5]
        counts = np.array([3, 3])
        padded = features.copy()
        padded[3:32] = 7  # garbage in the first half's padding
        padded[35:] = 7  # garbage in the second half's padding
        self.assertEqual(
            emulate_int_forward(weights, features, counts),
            emulate_int_forward(weights, padded, counts),
        )

    def test_batch_matches_single(self):
        weights = tiny_weights(seed=6)
        rng = np.random.default_rng(0)
        features = rng.integers(0, 8, (3, 64)).astype(np.int64)
        counts = np.array([[2, 3], [4, 1], [0, 5]])
        batched = emulate_int_forward(weights, features, counts)
        self.assertEqual(batched.shape, (3,))
        for row in range(3):
            self.assertEqual(
                int(batched[row]),
                emulate_int_forward(weights, features[row], counts[row]),
            )


class TestParity(unittest.TestCase):
    def test_integer_emulation_matches_float_model(self):
        torch.manual_seed(0)
        model = PawnstormNet()
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name == "ft.weight":
                    param.normal_(0.0, 0.02)
                elif name == "ft_bias":
                    param.zero_()
                else:
                    param.normal_(0.0, 0.05)
        features, counts = random_positions(24, seed=3)
        result = parity_check(model, features, counts, tolerance_cp=8.0)
        self.assertTrue(result["ok"], f"max error {result['max_value_error']:.3f} cp")
        self.assertLessEqual(result["max_value_error"], 8.0)
        shifts = (
            result["weights"].shift1,
            result["weights"].shift2,
            result["weights"].shift3,
            result["weights"].shift4,
        )
        self.assertTrue(all(0 <= shift <= 31 for shift in shifts))


if __name__ == "__main__":
    unittest.main()
