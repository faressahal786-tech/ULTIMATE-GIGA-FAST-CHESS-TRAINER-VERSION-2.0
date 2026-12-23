"""Training loop for the Pawnstorm NNUE.

``train`` runs AdamW on batches of ``(features, counts, value target,
policy target)``, clips gradients, saves checkpoints (model + optimizer +
step + metrics) and appends metrics to ``metrics.jsonl``. Interrupting with
Ctrl+C saves a checkpoint and returns cleanly.

The CLI runs a short CPU smoke train::

    python -m pawnstorm_trainer.train --out-dir runs/smoke --steps 20 --device cpu

``--device`` accepts ``auto`` (CUDA when available), ``cpu``, ``cuda`` and
``gpu`` (an alias for ``cuda``); on CUDA, ``--amp`` enables autocast +
GradScaler.  It uses ``pawnstorm_trainer.data.ReplayBuffer`` when that
module exists (another module owns it); otherwise it warns and falls back
to synthetic random batches.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .config import resolve_device
from .model import PawnstormNet, masked_policy_logits
from .spec import FEATURES, POLICY_OUT

__all__ = [
    "TrainConfig",
    "amp_enabled",
    "load_checkpoint",
    "save_checkpoint",
    "synthetic_batches",
    "train",
]


@dataclass
class TrainConfig:
    """Knobs for one training run."""

    steps: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    policy_weight: float = 1.0
    grad_clip: float = 5.0
    device: str = "cpu"
    amp: bool = False
    save_every: int = 50
    log_every: int = 10
    out_dir: str = "runs/train"
    seed: int = 0
    #: Intra-op CPU threads; 0 picks the measured default of 4 (see
    #: :func:`configure_cpu_threads`).
    num_threads: int = 0


def configure_cpu_threads(num_threads: int = 0) -> int:
    """Set the intra-op thread count for CPU training and return it.

    ``0`` picks the measured default of 4 threads (capped at the logical core
    count).  On the i5-14400F target, batch-64 training runs ~7% faster with
    4 intra-op threads than with 10 or 16 - the fused optimizer and the small
    dense layers are synchronization-bound, not compute-bound - and at
    batch 256 the counts are within noise, so the smaller value leaves cores
    for the self-play workers.  An explicit positive ``num_threads`` overrides
    it.
    """
    logical = os.cpu_count() or 1
    if num_threads and num_threads > 0:
        threads = int(num_threads)
    else:
        threads = min(4, logical)
    torch.set_num_threads(max(1, threads))
    return torch.get_num_threads()


def _configure_cpu_threads(cfg: TrainConfig) -> int:
    return configure_cpu_threads(cfg.num_threads)


def amp_enabled(cfg: TrainConfig, device: torch.device | str) -> bool:
    """True when mixed precision applies: requested and running on CUDA.

    ``torch.autocast`` + ``GradScaler`` are CUDA-only here, so an ``--amp``
    request on the CPU is ignored (with a warning from :func:`train`).
    """
    return bool(cfg.amp) and torch.device(device).type == "cuda"


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(
    path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    metrics: dict | None = None,
    cfg: TrainConfig | None = None,
) -> Path:
    """Save model (and optionally optimizer/step/metrics) to ``path``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "format": 1,
        "step": int(step),
        "model": model.state_dict(),
        "metrics": dict(metrics or {}),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if cfg is not None:
        payload["config"] = asdict(cfg)
    torch.save(payload, destination)
    return destination


def load_checkpoint(
    path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location="cpu",
    weights_only: bool = True,
) -> dict:
    """Load a checkpoint into ``model`` (and ``optimizer`` when given).

    Returns the checkpoint payload (or the raw state dict for old files).
    """
    payload = torch.load(path, map_location=map_location, weights_only=weights_only)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state)
    if optimizer is not None and isinstance(payload, dict) and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


# ---------------------------------------------------------------------------
# Batch normalization
# ---------------------------------------------------------------------------

_VALUE_KEYS = ("value", "values", "value_target", "target_value", "score")
_POLICY_KEYS = ("policy", "policy_target", "best", "move", "best_move")
_LEGAL_KEYS = ("legal_mask", "legal", "mask")


def _first(batch: dict, keys) -> object | None:
    for key in keys:
        if key in batch and batch[key] is not None:
            return batch[key]
    return None


def _as_batch(batch, device: torch.device):
    """Normalize a batch to ``(features, counts, value, policy, legal_mask)``.

    Accepts a dict (keys from ``_VALUE_KEYS`` / ``_POLICY_KEYS`` /
    ``_LEGAL_KEYS``) or a tuple ``(features, counts, value, policy[, mask])``.
    """
    if isinstance(batch, dict):
        features = batch.get("features")
        counts = batch.get("counts")
        value = _first(batch, _VALUE_KEYS)
        policy = _first(batch, _POLICY_KEYS)
        legal = _first(batch, _LEGAL_KEYS)
    elif isinstance(batch, (tuple, list)) and len(batch) >= 4:
        features, counts, value, policy = batch[:4]
        legal = batch[4] if len(batch) > 4 else None
    else:
        raise TypeError(
            "batch must be a dict or a tuple (features, counts, value, policy[, mask])"
        )
    if features is None or counts is None or value is None or policy is None:
        raise KeyError(
            "batch is missing one of features/counts/value/policy"
        )

    # Build on the host first, then move: ``non_blocking=True`` lets the
    # copy overlap with compute when the source is pinned memory.
    features = torch.as_tensor(features, dtype=torch.long).to(device, non_blocking=True)
    counts = torch.as_tensor(counts, dtype=torch.long).to(device, non_blocking=True)
    value = (
        torch.as_tensor(value, dtype=torch.float32)
        .to(device, non_blocking=True)
        .reshape(-1)
    )
    policy = torch.as_tensor(policy).to(device, non_blocking=True)
    legal = (
        None
        if legal is None
        else torch.as_tensor(legal, dtype=torch.bool).to(device, non_blocking=True)
    )

    if policy.dim() == 1:
        policy = policy.long()
    else:
        policy = policy.float()
    if features.shape[0] != value.shape[0]:
        raise ValueError("features and value targets must have the same batch size")
    return features, counts, value, policy, legal


def _policy_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for move indices or soft targets ``[B, 4096]``."""
    if target.dim() == 1:
        return F.cross_entropy(logits, target)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return -(target * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _append_metrics(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _make_optimizer(
    model: torch.nn.Module, cfg: TrainConfig
) -> torch.optim.Optimizer:
    """AdamW, preferring torch's fused CPU/CUDA kernel when available.

    The fused kernel is mathematically the same update (verified to ~1e-8
    relative difference over 65 steps) but several times faster than the
    foreach path, which matters because the 11.5M-parameter feature
    transformer dominates the optimizer's elementwise work.
    """
    kwargs = {"lr": cfg.lr, "weight_decay": cfg.weight_decay}
    try:
        return torch.optim.AdamW(model.parameters(), fused=True, **kwargs)
    except (TypeError, RuntimeError, ValueError):
        return torch.optim.AdamW(model.parameters(), **kwargs)


def clip_gradients(parameters, max_norm: float) -> torch.Tensor | None:
    """Clip gradients to ``max_norm`` in place, returning the total norm.

    Equivalent to :func:`torch.nn.utils.clip_grad_norm_` (including its
    ``+1e-6`` guard and the clamp to a coefficient of at most 1), but the
    rescale is skipped when the norm is already small enough - it is a
    multiply over every gradient element, and the norm has to be computed
    either way.
    """
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return None
    # Squared norms: a dot product for the big feature-transformer gradient is
    # ~3x faster than the generic norm kernel on CPU, per-tensor norms for the
    # small ones (BLAS call overhead is not worth it there).
    squares = []
    for grad in grads:
        flat = grad.reshape(-1)
        if flat.numel() >= 4096:
            squares.append(torch.dot(flat, flat))
        else:
            squares.append(torch.linalg.vector_norm(grad, 2.0).pow(2))
    total = torch.stack(squares).sum().sqrt()
    scale = max_norm / (total + 1e-6)
    if float(scale) < 1.0:
        torch._foreach_mul_(grads, scale)
    return total


def train(
    model: torch.nn.Module,
    batches: Iterable,
    cfg: TrainConfig,
    on_metrics: Callable[[dict], None] | None = None,
) -> dict:
    """Train ``model`` on ``batches`` for at most ``cfg.steps`` steps.

    Returns the last metrics dict. A checkpoint is written every
    ``cfg.save_every`` steps, at the end, and on ``KeyboardInterrupt``.
    """
    torch.manual_seed(cfg.seed)
    # auto/cuda/gpu resolve against availability; a cuda request that cannot
    # be honoured warns and falls back to the CPU.
    device = torch.device(resolve_device(cfg.device))
    if device.type != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"device {cfg.device!r} is not available")
    if device.type == "cpu":
        _configure_cpu_threads(cfg)

    model.to(device, non_blocking=True)
    model.train()
    optimizer = _make_optimizer(model, cfg)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    use_amp = amp_enabled(cfg, device)
    if cfg.amp and not use_amp:
        warnings.warn("amp requested but only supported on CUDA; running in fp32")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    amp_context = (
        torch.autocast(device_type="cuda") if use_amp else nullcontext()
    )

    step = 0
    last: dict = {}
    pending: tuple | None = None  # (step, loss, value_loss, policy_loss)

    def metrics() -> dict:
        assert pending is not None
        step_, loss_, value_loss_, policy_loss_ = pending
        return {
            "step": step_,
            "loss": float(loss_),
            "value_loss": float(value_loss_),
            "policy_loss": float(policy_loss_),
            "lr": float(cfg.lr),
            "device": device.type,
            "amp": use_amp,
        }

    def emit(record: dict) -> None:
        _append_metrics(metrics_path, record)
        if on_metrics is not None:
            on_metrics(dict(record))

    try:
        for batch in batches:
            if cfg.steps > 0 and step >= cfg.steps:
                break
            features, counts, value_target, policy_target, legal = _as_batch(
                batch, device
            )
            optimizer.zero_grad(set_to_none=True)
            with amp_context:
                value_pred, logits = model(features, counts)
                if legal is not None:
                    logits = masked_policy_logits(logits, legal)
                value_loss = F.smooth_l1_loss(value_pred, value_target) / 400.0
                policy_loss = _policy_loss(logits, policy_target)
                loss = value_loss + cfg.policy_weight * policy_loss

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                clip_gradients(model.parameters(), cfg.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            step += 1
            # Keep the step tensors; formatting them to Python floats is only
            # done when metrics are actually emitted, outside the hot path.
            pending = (
                step,
                loss.detach(),
                value_loss.detach(),
                policy_loss.detach(),
            )
            wants_log = bool(cfg.log_every) and step % cfg.log_every == 0
            wants_save = bool(cfg.save_every) and step % cfg.save_every == 0
            if wants_log or wants_save:
                last = metrics()
                if wants_log:
                    emit(last)
                if wants_save:
                    save_checkpoint(
                        out_dir / "checkpoint.pt",
                        model,
                        optimizer,
                        step,
                        last,
                        cfg,
                    )
    except KeyboardInterrupt:
        if pending is not None:
            last = metrics()
        save_checkpoint(
            out_dir / "checkpoint.pt", model, optimizer, step, last, cfg
        )
        last = dict(last, interrupted=True)
        emit(last)
        print("\nInterrupted: checkpoint saved.", file=sys.stderr)
        return last

    if pending is not None:
        last = metrics()
    save_checkpoint(out_dir / "checkpoint.pt", model, optimizer, step, last, cfg)
    if last:
        emit(dict(last, final=True))
    return last


# ---------------------------------------------------------------------------
# Batch sources
# ---------------------------------------------------------------------------

def synthetic_batches(cfg: TrainConfig, generator: torch.Generator | None = None):
    """Endless random batches shaped like real training data."""
    generator = generator or torch.Generator().manual_seed(cfg.seed)
    size = max(1, int(cfg.batch_size))
    while True:
        c0 = torch.randint(1, 32, (size,), generator=generator)
        c1 = torch.randint(1, 32, (size,), generator=generator)
        features = torch.zeros(size, 64, dtype=torch.long)
        for row in range(size):
            features[row, : c0[row]] = torch.randint(
                0, FEATURES, (int(c0[row]),), generator=generator
            )
            features[row, 32 : 32 + c1[row]] = torch.randint(
                0, FEATURES, (int(c1[row]),), generator=generator
            )
        value = torch.empty(size).uniform_(-1000.0, 1000.0, generator=generator)
        policy = torch.randint(0, POLICY_OUT, (size,), generator=generator)
        legal = torch.zeros(size, POLICY_OUT, dtype=torch.bool)
        for row in range(size):
            legal[row, torch.randperm(POLICY_OUT, generator=generator)[:20]] = True
            legal[row, policy[row]] = True
        yield {
            "features": features,
            "counts": torch.stack([c0, c1], dim=1),
            "value": value,
            "policy": policy,
            "legal_mask": legal,
        }


def _buffer_batches(buffer, cfg: TrainConfig):
    """Iterate a ReplayBuffer, preferring its prefetching sampler."""
    if hasattr(buffer, "prefetch"):
        # The worker thread samples while the main thread trains; the seeded
        # generator keeps a run reproducible.
        return buffer.prefetch(cfg.batch_size, rng=np.random.default_rng(cfg.seed))
    if hasattr(buffer, "sample_batch"):
        def endless():
            while True:
                yield buffer.sample_batch(cfg.batch_size)

        return endless()
    for name in ("shard_batches", "batches"):
        if hasattr(buffer, name):
            return getattr(buffer, name)()
    return iter(buffer)


def _make_batches(cfg: TrainConfig, data_path: str | None = None):
    """Replay-buffer batches when available, synthetic batches otherwise."""
    try:
        from . import data as data_module  # noqa: PLC0415 - optional dependency
    except Exception as exc:  # missing module or import error
        print(
            f"warning: pawnstorm_trainer.data unavailable ({exc}); "
            "using synthetic random batches",
            file=sys.stderr,
        )
        return synthetic_batches(cfg)

    buffer_cls = getattr(data_module, "ReplayBuffer", None)
    if buffer_cls is None:
        print(
            "warning: data.ReplayBuffer not found; using synthetic random batches",
            file=sys.stderr,
        )
        return synthetic_batches(cfg)
    if not data_path:
        print(
            "warning: no --data shard directory given; using synthetic random batches",
            file=sys.stderr,
        )
        return synthetic_batches(cfg)
    try:
        buffer = buffer_cls(data_path)
    except Exception as exc:
        print(
            f"warning: could not open ReplayBuffer({data_path!r}) ({exc}); "
            "using synthetic random batches",
            file=sys.stderr,
        )
        return synthetic_batches(cfg)
    return _buffer_batches(buffer, cfg)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.train",
        description="Short Pawnstorm NNUE training run (CPU smoke test by default).",
    )
    parser.add_argument("--out-dir", default="runs/train")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--policy-weight", type=float, default=1.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["auto", "cpu", "cuda", "gpu"],
        help="compute device: auto picks CUDA when available (default: cpu)",
    )
    parser.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="intra-op CPU threads (0 = auto: 4, capped at the CPU count)",
    )
    parser.add_argument("--data", help="optional self-play data path for a ReplayBuffer")
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        policy_weight=args.policy_weight,
        grad_clip=args.grad_clip,
        device=args.device,
        amp=args.amp,
        save_every=args.save_every,
        log_every=args.log_every,
        out_dir=args.out_dir,
        seed=args.seed,
        num_threads=args.num_threads,
    )
    torch.manual_seed(cfg.seed)
    model = PawnstormNet()
    batches = _make_batches(cfg, args.data)
    metrics = train(model, batches, cfg, on_metrics=lambda m: print(json.dumps(m)))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
