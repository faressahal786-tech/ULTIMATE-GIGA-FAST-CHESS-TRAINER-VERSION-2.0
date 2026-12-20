"""Training loop for the Pawnstorm NNUE.

``train`` runs AdamW on batches of ``(features, counts, value target,
policy target)``, clips gradients, saves checkpoints (model + optimizer +
step + metrics) and appends metrics to ``metrics.jsonl``. Interrupting with
Ctrl+C saves a checkpoint and returns cleanly.

The CLI runs a short CPU smoke train::

    python -m pawnstorm_trainer.train --out-dir runs/smoke --steps 20 --device cpu

It uses ``pawnstorm_trainer.data.ReplayBuffer`` when that module exists
(another module owns it); otherwise it warns and falls back to synthetic
random batches.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch
import torch.nn.functional as F

from .model import PawnstormNet, masked_policy_logits
from .spec import FEATURES, POLICY_OUT

__all__ = [
    "TrainConfig",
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

    features = torch.as_tensor(features, dtype=torch.long, device=device)
    counts = torch.as_tensor(counts, dtype=torch.long, device=device)
    value = torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)
    policy = torch.as_tensor(policy, device=device)
    legal = (
        None
        if legal is None
        else torch.as_tensor(legal, dtype=torch.bool, device=device)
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
    device = torch.device(cfg.device)
    if device.type != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"device {cfg.device!r} is not available")

    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    use_amp = bool(cfg.amp) and device.type == "cuda"
    if cfg.amp and not use_amp:
        warnings.warn("amp requested but only supported on CUDA; running in fp32")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    amp_context = (
        torch.autocast(device_type="cuda") if use_amp else nullcontext()
    )

    step = 0
    last: dict = {}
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            step += 1
            last = {
                "step": step,
                "loss": float(loss.detach()),
                "value_loss": float(value_loss.detach()),
                "policy_loss": float(policy_loss.detach()),
                "lr": float(cfg.lr),
            }
            if cfg.log_every and step % cfg.log_every == 0:
                _append_metrics(metrics_path, last)
                if on_metrics is not None:
                    on_metrics(dict(last))
            if cfg.save_every and step % cfg.save_every == 0:
                save_checkpoint(
                    out_dir / "checkpoint.pt",
                    model,
                    optimizer,
                    step,
                    last,
                    cfg,
                )
    except KeyboardInterrupt:
        save_checkpoint(
            out_dir / "checkpoint.pt", model, optimizer, step, last, cfg
        )
        last = dict(last, interrupted=True)
        _append_metrics(metrics_path, last)
        print("\nInterrupted: checkpoint saved.", file=sys.stderr)
        return last

    save_checkpoint(out_dir / "checkpoint.pt", model, optimizer, step, last, cfg)
    if last:
        _append_metrics(metrics_path, dict(last, final=True))
        if on_metrics is not None:
            on_metrics(dict(last, final=True))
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
    """Iterate a ReplayBuffer, preferring its ``sample_batch`` API."""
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
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", help="optional self-play data path for a ReplayBuffer")
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available on this machine; use --device cpu")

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
    )
    torch.manual_seed(cfg.seed)
    model = PawnstormNet()
    batches = _make_batches(cfg, args.data)
    metrics = train(model, batches, cfg, on_metrics=lambda m: print(json.dumps(m)))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
