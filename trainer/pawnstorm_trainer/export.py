"""Quantization, ``.psw`` serialization and integer emulation for Pawnstorm.

The contract is ``docs/NNUE_SPEC.md``:

* :func:`quantize` turns the float :class:`~pawnstorm_trainer.model.PawnstormNet`
  into :class:`NetworkWeights` (i16 feature transformer, i8 dense weights
  clipped to +/-127, i32 biases),
* :func:`fit_scales` picks ``shift1..4`` and ``value_scale``/``policy_scale``
  so the integer forward pass approximates the float model in centipawns
  (least squares over sampled positions),
* :func:`write_psw` / :func:`read_psw` implement the 64-byte-header ``PSW1``
  file format,
* :func:`emulate_int_forward` mirrors the Rust integer math exactly
  (wrapping i16 accumulator, clipped ReLU, arithmetic shifts).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .model import HALF, PawnstormNet
from .spec import FEATURES, PSW_HEADER_SIZE, PSW_MAGIC, PSW_VERSION

__all__ = [
    "NetworkWeights",
    "emulate_activations",
    "emulate_int_forward",
    "emulate_int_policy",
    "fit_scales",
    "parity_check",
    "quantize",
    "random_positions",
    "read_psw",
    "write_psw",
]

#: Dense weights are clipped to this magnitude (i8). With activations in
#: 0..127 each u8 x i8 pair sum fits in i16, so ``maddubs`` cannot saturate,
#: and the i32 sums (512 * 127 * 127) cannot overflow either.
DENSE_LIMIT = 127
#: Maximum dense-layer activation, matching ``weights.rs::ACT_MAX``.
ACT_MAX = 127
#: Default scale applied to the feature-transformer weights.
FT_SCALE = float(ACT_MAX)

_PSW_STRUCT = "<4sIIIIIIBBBBff24s"


# ---------------------------------------------------------------------------
# Integer helpers (mirror Rust i16 / i32 wrapping semantics)
# ---------------------------------------------------------------------------

def _wrap_i16(values) -> np.ndarray:
    """Two's-complement wrap to ``i16`` (numpy int16 semantics, explicit)."""
    values = np.asarray(values, dtype=np.int64)
    return (((values + 32768) % 65536) - 32768).astype(np.int16)


def _wrap_i32(values) -> np.ndarray:
    """Two's-complement wrap to ``i32``."""
    return np.asarray(values, dtype=np.int64).astype(np.int32)


def _split_counts_np(counts, batch_size: int | None = None):
    """Numpy twin of :func:`pawnstorm_trainer.model.split_counts`."""
    tensor = np.asarray(counts, dtype=np.int64)
    single_pair = (
        tensor.ndim == 1
        and tensor.size == 2
        and (batch_size is None or batch_size == 1)
    )
    if (tensor.ndim >= 2 and tensor.shape[-1] == 2) or single_pair:
        if single_pair:
            tensor = tensor[None, :]
        return tensor[..., 0], tensor[..., 1]
    total = tensor.reshape(-1)
    return (total + 1) // 2, total // 2


# ---------------------------------------------------------------------------
# Quantized weights container
# ---------------------------------------------------------------------------

@dataclass
class NetworkWeights:
    """All parameters of the integer network, in ``.psw`` layout order.

    Array shapes (for the spec dimensions):

    ==============  ========================  =========
    field           shape                     dtype
    ==============  ========================  =========
    ft_weights      (45056, 256)              i16
    ft_bias         (256,)                    i16
    value_w1        (512, 32)                  i8
    value_b1        (32,)                      i32
    value_w2        (32,)                      i8
    value_b2        scalar                    i32
    policy_w1       (512, 64)                  i8
    policy_b1       (64,)                      i32
    policy_w2       (64, 4096)                 i8
    policy_b2       (4096,)                    i32
    ==============  ========================  =========
    """

    ft_weights: np.ndarray
    ft_bias: np.ndarray
    value_w1: np.ndarray
    value_b1: np.ndarray
    value_w2: np.ndarray
    value_b2: int
    policy_w1: np.ndarray
    policy_b1: np.ndarray
    policy_w2: np.ndarray
    policy_b2: np.ndarray
    shift1: int = 0
    shift2: int = 0
    shift3: int = 0
    shift4: int = 0
    value_scale: float = 1.0
    policy_scale: float = 1.0

    # -- Dimensions are derived from the arrays, never stored separately ---
    @property
    def features(self) -> int:
        return int(self.ft_weights.shape[0])

    @property
    def ft_out(self) -> int:
        return int(self.ft_weights.shape[1])

    @property
    def value_hidden(self) -> int:
        return int(self.value_w1.shape[1])

    @property
    def policy_hidden(self) -> int:
        return int(self.policy_w1.shape[1])

    @property
    def policy_out(self) -> int:
        return int(self.policy_w2.shape[1])

    @property
    def shifts(self) -> tuple[int, int, int, int]:
        return (self.shift1, self.shift2, self.shift3, self.shift4)

    @property
    def file_size(self) -> int:
        """Size of the serialized ``.psw`` file in bytes."""
        return PSW_HEADER_SIZE + sum(
            array.size * np.dtype(dtype).itemsize
            for _, array, dtype in _sections(self)
        )

    def header_dict(self) -> dict:
        """Header fields as a JSON-friendly dict (for sidecars/logging)."""
        return {
            "magic": PSW_MAGIC.decode("ascii"),
            "version": PSW_VERSION,
            "features": self.features,
            "ft_out": self.ft_out,
            "value_hidden": self.value_hidden,
            "policy_hidden": self.policy_hidden,
            "policy_out": self.policy_out,
            "shifts": {
                "shift1": self.shift1,
                "shift2": self.shift2,
                "shift3": self.shift3,
                "shift4": self.shift4,
            },
            "value_scale": float(self.value_scale),
            "policy_scale": float(self.policy_scale),
        }


def _sections(weights: NetworkWeights):
    """``(name, array, little-endian dtype)`` in the exact ``.psw`` order."""
    return [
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


# ---------------------------------------------------------------------------
# .psw serialization
# ---------------------------------------------------------------------------

def _validate(weights: NetworkWeights) -> None:
    """Check array shapes agree with the dimensions derived from them."""
    expected = {
        "ft_bias": (weights.ft_out,),
        "value_w1": (2 * weights.ft_out, weights.value_hidden),
        "value_b1": (weights.value_hidden,),
        "value_w2": (weights.value_hidden,),
        "policy_w1": (2 * weights.ft_out, weights.policy_hidden),
        "policy_b1": (weights.policy_hidden,),
        "policy_w2": (weights.policy_hidden, weights.policy_out),
        "policy_b2": (weights.policy_out,),
    }
    for name, shape in expected.items():
        actual = tuple(np.shape(getattr(weights, name)))
        if actual != shape:
            raise ValueError(f"{name} has shape {actual}, expected {shape}")
    if weights.ft_weights.ndim != 2:
        raise ValueError("ft_weights must be 2-D [features, ft_out]")
    for name in ("shift1", "shift2", "shift3", "shift4"):
        if not 0 <= int(getattr(weights, name)) <= 255:
            raise ValueError(f"{name} must fit in a u8, got {getattr(weights, name)!r}")
    for name in ("value_w1", "value_w2", "policy_w1", "policy_w2"):
        array = np.asarray(getattr(weights, name))
        if array.size and int(np.abs(array.astype(np.int64)).max()) > DENSE_LIMIT:
            raise ValueError(
                f"{name} exceeds the maximum dense weight magnitude {DENSE_LIMIT}"
            )


def write_psw(weights: NetworkWeights, path) -> None:
    """Serialize ``weights`` to ``path`` in the ``PSW1`` format."""
    _validate(weights)
    header = struct.pack(
        _PSW_STRUCT,
        PSW_MAGIC,
        PSW_VERSION,
        weights.features,
        weights.ft_out,
        weights.value_hidden,
        weights.policy_hidden,
        weights.policy_out,
        int(weights.shift1),
        int(weights.shift2),
        int(weights.shift3),
        int(weights.shift4),
        float(weights.value_scale),
        float(weights.policy_scale),
        b"\x00" * 24,
    )
    assert len(header) == PSW_HEADER_SIZE
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(header)
        for _, array, dtype in _sections(weights):
            handle.write(np.ascontiguousarray(array, dtype=dtype).tobytes())


def read_psw(path) -> NetworkWeights:
    """Read a ``.psw`` file written by :func:`write_psw`."""
    source = Path(path)
    with source.open("rb") as handle:
        header = handle.read(PSW_HEADER_SIZE)
        if len(header) != PSW_HEADER_SIZE:
            raise ValueError(f"{source}: truncated header")
        (
            magic,
            version,
            features,
            ft_out,
            value_hidden,
            policy_hidden,
            policy_out,
            shift1,
            shift2,
            shift3,
            shift4,
            value_scale,
            policy_scale,
            _reserved,
        ) = struct.unpack(_PSW_STRUCT, header)
        if magic != PSW_MAGIC:
            raise ValueError(f"{source}: bad magic {magic!r}, expected {PSW_MAGIC!r}")
        if version != PSW_VERSION:
            raise ValueError(f"{source}: unsupported version {version}")
        for name, value in (
            ("features", features),
            ("ft_out", ft_out),
            ("value_hidden", value_hidden),
            ("policy_hidden", policy_hidden),
            ("policy_out", policy_out),
        ):
            if value <= 0:
                raise ValueError(f"{source}: invalid header field {name}={value}")

        layout = [
            ("ft_weights", features * ft_out, (features, ft_out), "<i2"),
            ("ft_bias", ft_out, (ft_out,), "<i2"),
            ("value_w1", 2 * ft_out * value_hidden, (2 * ft_out, value_hidden), "<i1"),
            ("value_b1", value_hidden, (value_hidden,), "<i4"),
            ("value_w2", value_hidden, (value_hidden,), "<i1"),
            ("value_b2", 1, (), "<i4"),
            ("policy_w1", 2 * ft_out * policy_hidden, (2 * ft_out, policy_hidden), "<i1"),
            ("policy_b1", policy_hidden, (policy_hidden,), "<i4"),
            ("policy_w2", policy_hidden * policy_out, (policy_hidden, policy_out), "<i1"),
            ("policy_b2", policy_out, (policy_out,), "<i4"),
        ]
        arrays = {}
        for name, count, shape, dtype in layout:
            itemsize = np.dtype(dtype).itemsize
            buffer = handle.read(count * itemsize)
            if len(buffer) != count * itemsize:
                raise ValueError(f"{source}: truncated section {name!r}")
            values = np.frombuffer(buffer, dtype=dtype).copy()
            arrays[name] = values if not shape else values.reshape(shape)

    return NetworkWeights(
        ft_weights=arrays["ft_weights"],
        ft_bias=arrays["ft_bias"],
        value_w1=arrays["value_w1"],
        value_b1=arrays["value_b1"],
        value_w2=arrays["value_w2"],
        value_b2=int(arrays["value_b2"][0]),
        policy_w1=arrays["policy_w1"],
        policy_b1=arrays["policy_b1"],
        policy_w2=arrays["policy_w2"],
        policy_b2=arrays["policy_b2"],
        shift1=int(shift1),
        shift2=int(shift2),
        shift3=int(shift3),
        shift4=int(shift4),
        value_scale=float(value_scale),
        policy_scale=float(policy_scale),
    )


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------

def _quantize_matrix(
    weight: torch.Tensor, limit: int, dtype=np.int16
) -> tuple[np.ndarray, float]:
    """Scale ``weight`` to ``[-limit, limit]`` in ``dtype``, returning ``(q, scale)``."""
    values = np.asarray(weight.detach().cpu().numpy(), dtype=np.float64)
    peak = float(np.abs(values).max()) if values.size else 0.0
    scale = limit / peak if peak > 0.0 else 1.0
    quantized = np.clip(np.rint(values * scale), -limit, limit).astype(dtype)
    return quantized, scale


def _quantize_bias(bias: torch.Tensor, scale: float) -> np.ndarray:
    values = np.asarray(bias.detach().cpu().numpy(), dtype=np.float64) * scale
    return np.clip(np.rint(values), -(2**31), 2**31 - 1).astype(np.int32)


def _shift_for(scale: float, cap: int = 31) -> int:
    """Power-of-two shift that maps ``scale`` close to 1."""
    if not math.isfinite(scale) or scale <= 0.0:
        return 0
    return max(0, min(cap, int(round(math.log2(scale)))))


def quantize(model: PawnstormNet, ft_scale: float = FT_SCALE) -> NetworkWeights:
    """Quantize a float model to :class:`NetworkWeights`.

    * FT weights/bias: ``* ft_scale`` (default 32), clipped to i16.
    * Dense weights: scaled so the largest magnitude is :data:`DENSE_LIMIT`.
    * Dense biases: scaled by the product of the input and weight scales.
    * Shifts/scales: chosen so each stage keeps the float scale (a later
      :func:`fit_scales` pass can refine them).
    """
    ft_scale = float(ft_scale)

    ft_values = np.asarray(model.ft.weight.detach().cpu().numpy(), dtype=np.float32)
    ft_weights = np.clip(
        np.rint(ft_values * np.float32(ft_scale)), -32768, 32767
    ).astype(np.int16)
    ft_bias_values = np.asarray(
        model.ft_bias.detach().cpu().numpy(), dtype=np.float64
    )
    ft_bias = np.clip(
        np.rint(ft_bias_values * ft_scale), -32768, 32767
    ).astype(np.int16)

    # nn.Linear stores [out, in]; the .psw layout is row-major [in, out].
    # The dense weights are i8: one byte per weight, u8 x i8 MACs in the engine.
    value_w1, value_s1 = _quantize_matrix(model.value_h1.weight.T, DENSE_LIMIT, np.int8)
    value_b1 = _quantize_bias(model.value_h1.bias, ft_scale * value_s1)
    value_w2, value_s2 = _quantize_matrix(
        model.value_h2.weight.reshape(-1), DENSE_LIMIT, np.int8
    )

    policy_w1, policy_s1 = _quantize_matrix(model.policy_h1.weight.T, DENSE_LIMIT, np.int8)
    policy_b1 = _quantize_bias(model.policy_h1.bias, ft_scale * policy_s1)
    policy_w2, policy_s2 = _quantize_matrix(model.policy_h2.weight.T, DENSE_LIMIT, np.int8)

    shift1 = _shift_for(ft_scale * value_s1)
    value_alpha = ft_scale * value_s1 / (2**shift1)
    value_b2 = int(
        np.clip(
            np.rint(float(model.value_h2.bias.detach().cpu()) * value_s2 * value_alpha),
            -(2**31),
            2**31 - 1,
        )
    )
    shift2 = _shift_for(value_s2 * value_alpha)
    value_scale = (2**shift2) / (value_s2 * value_alpha)

    shift3 = _shift_for(ft_scale * policy_s1)
    policy_alpha = ft_scale * policy_s1 / (2**shift3)
    policy_b2_values = (
        np.asarray(model.policy_h2.bias.detach().cpu().numpy(), dtype=np.float64)
        * policy_s2
        * policy_alpha
    )
    policy_b2 = np.clip(
        np.rint(policy_b2_values), -(2**31), 2**31 - 1
    ).astype(np.int32)
    shift4 = _shift_for(policy_s2 * policy_alpha)
    policy_scale = (2**shift4) / (policy_s2 * policy_alpha)

    return NetworkWeights(
        ft_weights=ft_weights,
        ft_bias=ft_bias,
        value_w1=value_w1,
        value_b1=value_b1,
        value_w2=value_w2,
        value_b2=value_b2,
        policy_w1=policy_w1,
        policy_b1=policy_b1,
        policy_w2=policy_w2,
        policy_b2=policy_b2,
        shift1=shift1,
        shift2=shift2,
        shift3=shift3,
        shift4=shift4,
        value_scale=value_scale,
        policy_scale=policy_scale,
    )


# ---------------------------------------------------------------------------
# Integer emulation (must match the Rust inference exactly)
# ---------------------------------------------------------------------------

def _accumulate(weights: NetworkWeights, feature_indices) -> np.ndarray:
    """i16 wrapping sum of ``ft_bias`` and the given feature rows."""
    indices = np.asarray(feature_indices, dtype=np.int64)
    if indices.size:
        if indices.min() < 0 or indices.max() >= weights.features:
            raise ValueError(
                f"feature index out of range [0, {weights.features}): "
                f"{int(indices.min())}..{int(indices.max())}"
            )
        total = weights.ft_bias.astype(np.int64) + weights.ft_weights[
            indices
        ].astype(np.int64).sum(axis=0)
    else:
        total = weights.ft_bias.astype(np.int64)
    return _wrap_i16(total)


def emulate_activations(weights: NetworkWeights, features, counts) -> np.ndarray:
    """Integer FT activations, ``[512]`` for one position or ``[B, 512]``.

    Accumulates in wrapping i16, then applies the clipped ReLU ``0..127``
    to each perspective.
    """
    feats = np.asarray(features, dtype=np.int64)
    single = feats.ndim == 1
    if single:
        feats = feats.reshape(1, -1)
    if feats.ndim != 2 or feats.shape[1] != 2 * HALF:
        raise ValueError(f"features must be [B, {2 * HALF}], got {feats.shape}")

    batch = feats.shape[0]
    c0, c1 = _split_counts_np(counts, batch)
    c0 = np.reshape(c0, -1)
    c1 = np.reshape(c1, -1)
    if c0.size == 1:
        c0 = np.broadcast_to(c0, (batch,))
    if c1.size == 1:
        c1 = np.broadcast_to(c1, (batch,))
    if c0.size != batch or c1.size != batch:
        raise ValueError(f"counts must have one entry per row ({batch})")
    if c0.min() < 0 or c1.min() < 0 or c0.max() > HALF or c1.max() > HALF:
        raise ValueError(f"counts must be within [0, {HALF}] per half")

    ft_out = weights.ft_out
    activations = np.zeros((batch, 2 * ft_out), dtype=np.int32)
    for row in range(batch):
        stm = _accumulate(weights, feats[row, : c0[row]])
        opp = _accumulate(weights, feats[row, HALF : HALF + c1[row]])
        activations[row, :ft_out] = np.clip(stm.astype(np.int32), 0, ACT_MAX)
        activations[row, ft_out:] = np.clip(opp.astype(np.int32), 0, ACT_MAX)
    return activations[0] if single else activations


def _dense_forward(weights: NetworkWeights, activations: np.ndarray):
    """Integer value head + policy head for ``[B, 512]`` activations.

    Returns ``(value_cp float64 [B], policy_logits int32 [B, 4096])``.
    All dense sums are i32 (wrapped), shifts are arithmetic.
    """
    acts = activations.astype(np.int64)

    v1 = _wrap_i32(
        weights.value_b1.astype(np.int64)[None, :]
        + acts @ weights.value_w1.astype(np.int64)
    )
    h1 = np.clip(v1 >> np.int32(weights.shift1), 0, ACT_MAX).astype(np.int64)
    v2 = _wrap_i32(
        np.int64(weights.value_b2) + h1 @ weights.value_w2.astype(np.int64)
    )
    values = (v2 >> np.int32(weights.shift2)).astype(np.float64) * float(
        weights.value_scale
    )

    p1 = _wrap_i32(
        weights.policy_b1.astype(np.int64)[None, :]
        + acts @ weights.policy_w1.astype(np.int64)
    )
    hidden = np.clip(p1 >> np.int32(weights.shift3), 0, ACT_MAX).astype(np.int64)
    logits = _wrap_i32(
        weights.policy_b2.astype(np.int64)[None, :]
        + hidden @ weights.policy_w2.astype(np.int64)
    )
    logits = logits >> np.int32(weights.shift4)
    return values, logits


def emulate_int_forward(weights: NetworkWeights, features, counts):
    """Integer evaluation in centipawns.

    Returns an ``int`` for a single ``[64]`` position (truncating the scaled
    value like a Rust ``as i32`` cast) and an ``int64`` array for ``[B, 64]``.
    """
    activations = emulate_activations(weights, features, counts)
    single = np.ndim(features) == 1
    values, _ = _dense_forward(weights, np.atleast_2d(activations))
    result = np.trunc(values).astype(np.int64)
    return int(result[0]) if single else result


def emulate_int_policy(weights: NetworkWeights, features, counts):
    """Integer policy logits: ``[4096]`` for one position, ``[B, 4096]`` for a batch."""
    activations = emulate_activations(weights, features, counts)
    single = np.ndim(features) == 1
    _, logits = _dense_forward(weights, np.atleast_2d(activations))
    return logits[0] if single else logits


# ---------------------------------------------------------------------------
# Scale fitting
# ---------------------------------------------------------------------------

def _smallest_shift_for_clip(values: np.ndarray, limit: int, candidates) -> int:
    """Smallest shift so ``clip(values >> shift, 0, limit)`` does not saturate."""
    ordered = sorted(int(c) for c in candidates)
    if not ordered:
        return 0
    peak = max(int(values.max()), 0)
    for shift in ordered:
        if peak >> shift <= limit:
            return shift
    return ordered[-1]


def _smallest_shift_for_range(values: np.ndarray, limit: int, candidates) -> int:
    """Smallest shift so ``|values >> shift| <= limit`` (exact f32 range)."""
    ordered = sorted(int(c) for c in candidates)
    if not ordered:
        return 0
    peak = int(np.abs(values).max())
    for shift in ordered:
        if peak >> shift <= limit:
            return shift
    return ordered[-1]


def _float_outputs(model: PawnstormNet, features, counts):
    """Float ``(value, policy)`` for ``features``/``counts`` on the model's device."""
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(
            torch.as_tensor(features, device=device),
            torch.as_tensor(counts, device=device),
        )


def fit_scales(
    model: PawnstormNet,
    weights: NetworkWeights,
    features,
    counts,
    value_targets=None,
    policy_targets=None,
    shift_candidates: Sequence[int] | None = None,
) -> dict:
    """Choose ``shift1..4`` and the output scales by least squares.

    The dense weights are already quantized; this picks the shifts that
    keep the hidden activations inside their ``0..127`` range, then fits
    ``value_scale`` (centipawns) and ``policy_scale`` so the integer
    outputs approximate the float model on the sampled positions.

    ``value_targets`` / ``policy_targets`` default to the float model's
    own outputs for ``features``/``counts``. Updates ``weights`` in place
    and returns fit statistics.
    """
    candidates = (
        list(range(0, 16)) if shift_candidates is None else list(shift_candidates)
    )
    activations = np.atleast_2d(emulate_activations(weights, features, counts))
    float_value, float_policy = _float_outputs(model, features, counts)
    value_y = np.asarray(
        float_value.detach().cpu().numpy() if value_targets is None else value_targets,
        dtype=np.float64,
    ).reshape(-1)
    if value_y.shape[0] != activations.shape[0]:
        raise ValueError("value_targets must have one entry per position")

    acts = activations.astype(np.int64)
    stats: dict = {}

    # -- value head ------------------------------------------------------
    v1 = _wrap_i32(
        weights.value_b1.astype(np.int64)[None, :]
        + acts @ weights.value_w1.astype(np.int64)
    )
    w2 = weights.value_w2.astype(np.int64)
    best = None
    for shift1 in candidates:
        h1 = np.clip(v1 >> np.int32(shift1), 0, ACT_MAX).astype(np.int64)
        raw = h1 @ w2
        for shift2 in candidates:
            x = (raw >> np.int32(shift2)).astype(np.float64)
            x_mean = x.mean()
            y_mean = value_y.mean()
            variance = float(((x - x_mean) ** 2).sum())
            if variance <= 0.0:
                continue
            scale = float(((x - x_mean) * (value_y - y_mean)).sum() / variance)
            if scale == 0.0 or not math.isfinite(scale):
                continue
            offset = y_mean - scale * x_mean
            rmse = float(np.sqrt(np.mean((scale * x + offset - value_y) ** 2)))
            if best is None or rmse < best[0]:
                best = (rmse, int(shift1), int(shift2), scale, offset)

    if best is not None:
        _, shift1, shift2, scale, offset = best
        weights.shift1 = shift1
        weights.shift2 = shift2
        weights.value_scale = float(scale)
        weights.value_b2 = int(
            np.clip(
                np.rint(offset * (2**shift2) / scale),
                -(2**31),
                2**31 - 1,
            )
        )
        values, _ = _dense_forward(weights, activations)
        residual = values - value_y
        stats["value_rmse_cp"] = float(np.sqrt(np.mean(residual**2)))
        stats["value_max_error_cp"] = float(np.abs(residual).max())
    stats["shift1"] = int(weights.shift1)
    stats["shift2"] = int(weights.shift2)
    stats["value_scale"] = float(weights.value_scale)

    # -- policy head -----------------------------------------------------
    p1 = _wrap_i32(
        weights.policy_b1.astype(np.int64)[None, :]
        + acts @ weights.policy_w1.astype(np.int64)
    )
    shift3 = _smallest_shift_for_clip(p1, ACT_MAX, candidates)
    hidden = np.clip(p1 >> np.int32(shift3), 0, ACT_MAX).astype(np.int64)
    raw_logits = _wrap_i32(
        weights.policy_b2.astype(np.int64)[None, :]
        + hidden @ weights.policy_w2.astype(np.int64)
    )
    shift4 = _smallest_shift_for_range(raw_logits, 32767, candidates)
    weights.shift3 = int(shift3)
    weights.shift4 = int(shift4)

    policy_y = None
    if policy_targets is not None:
        policy_y = np.asarray(policy_targets, dtype=np.float64)
    elif float_policy is not None:
        policy_y = float_policy.detach().cpu().numpy().astype(np.float64)
    if policy_y is not None and policy_y.size == raw_logits.size:
        x = (raw_logits >> np.int32(shift4)).astype(np.float64).reshape(-1)
        y = policy_y.reshape(-1)
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        variance = float((x_centered**2).sum())
        if variance > 0.0:
            scale = float((x_centered * y_centered).sum() / variance)
            weights.policy_scale = scale if math.isfinite(scale) else 1.0
            residual = x_centered * weights.policy_scale - y_centered
            stats["policy_rmse"] = float(np.sqrt(np.mean(residual**2)))
            stats["policy_corr"] = float(
                np.corrcoef(x, y)[0, 1]
            ) if x.std() > 0 and y.std() > 0 else 0.0
    stats["shift3"] = int(weights.shift3)
    stats["shift4"] = int(weights.shift4)
    stats["policy_scale"] = float(weights.policy_scale)
    return stats


# ---------------------------------------------------------------------------
# Parity helper
# ---------------------------------------------------------------------------

def parity_check(
    model: PawnstormNet,
    features,
    counts,
    tolerance_cp: float = 8.0,
    ft_scale: float = FT_SCALE,
) -> dict:
    """Compare the integer emulation against the float model.

    Quantizes ``model``, fits the scales on the given positions and returns
    ``{"ok", "max_value_error", "mean_value_error", "weights", "fit"}``.
    """
    weights = quantize(model, ft_scale=ft_scale)
    fit = fit_scales(model, weights, features, counts)
    float_value, _ = _float_outputs(model, features, counts)
    float_value = float_value.detach().cpu().numpy().astype(np.float64)
    integer_value = emulate_int_forward(weights, features, counts).astype(np.float64)
    error = np.abs(integer_value - float_value)
    return {
        "ok": bool(error.max() <= tolerance_cp),
        "max_value_error": float(error.max()),
        "mean_value_error": float(error.mean()),
        "weights": weights,
        "fit": fit,
    }


def random_positions(
    count: int, seed: int = 0, num_features: int = FEATURES
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random sparse ``(features [N, 64], counts [N, 2])`` positions for fitting."""
    generator = torch.Generator().manual_seed(int(seed))
    c0 = torch.randint(1, HALF + 1, (count,), generator=generator)
    c1 = torch.randint(1, HALF + 1, (count,), generator=generator)
    features = torch.zeros(count, 2 * HALF, dtype=torch.long)
    for row in range(count):
        features[row, : c0[row]] = torch.randint(
            0, num_features, (int(c0[row]),), generator=generator
        )
        features[row, HALF : HALF + c1[row]] = torch.randint(
            0, num_features, (int(c1[row]),), generator=generator
        )
    return features, torch.stack([c0, c1], dim=1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.export",
        description="Quantize a Pawnstorm checkpoint and write a .psw weight file.",
    )
    parser.add_argument("--checkpoint", required=True, help="PyTorch checkpoint (.pt)")
    parser.add_argument("--out", required=True, help="output .psw path")
    parser.add_argument("--sidecar", required=True, help="output JSON stats path")
    parser.add_argument("--ft-scale", type=float, default=FT_SCALE)
    parser.add_argument(
        "--positions", type=int, default=256, help="sample positions for scale fitting"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from .train import load_checkpoint  # local import keeps module deps light

    torch.manual_seed(args.seed)
    model = PawnstormNet()
    payload = load_checkpoint(args.checkpoint, model, map_location="cpu")
    model.eval()

    features, counts = random_positions(max(1, args.positions), seed=args.seed)
    weights = quantize(model, ft_scale=args.ft_scale)
    fit = fit_scales(model, weights, features, counts)
    write_psw(weights, args.out)

    sidecar = {
        "created_at": time.time(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": payload.get("step") if isinstance(payload, dict) else None,
        "ft_scale": float(args.ft_scale),
        "positions": int(args.positions),
        "file": str(args.out),
        "file_size": int(weights.file_size),
        "header": weights.header_dict(),
        "fit": fit,
    }
    destination = Path(args.sidecar)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {args.out} ({weights.file_size} bytes) and {args.sidecar}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
