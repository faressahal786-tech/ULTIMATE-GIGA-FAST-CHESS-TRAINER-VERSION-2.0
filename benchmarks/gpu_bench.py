#!/usr/bin/env python3
"""Measures Pawnstorm trainer step throughput on CPU and CUDA.

Usage:
    python benchmarks/gpu_bench.py [--devices cpu,cuda]
                                   [--batch-sizes 64,256,1024]
                                   [--steps 30] [--warmup 5] [--repeat 3]
                                   [--data DIR | --synthetic]
                                   [--cpu-threads N] [--no-history]

For every device x batch size (x AMP on/off on CUDA) it builds the real
training stack - :class:`TrainConfig`, :class:`PawnstormNet`, the fused AdamW
optimizer and the exact loss/backward/clip/step sequence of
``pawnstorm_trainer.train.train`` - and times ``--steps`` steps after
``--warmup`` untimed ones, repeated ``--repeat`` times.  Batches come from a
real PSR1 shard directory when one is available (``data/`` or
``runs/demo/replay``), otherwise from the trainer's synthetic generator.

The metric is samples/s (positions per second, i.e. batch size / step time).
The median of the repeats is reported together with the full spread, since
this machine is shared and short runs are noisy.  Every measured row is
appended as one JSON line to ``benchmarks/gpu_history.jsonl``.

CUDA is optional: without it the script says why and only measures the CPU.
Nothing here changes trainer code or defaults.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pawnstorm_trainer.data import ReplayBuffer  # noqa: E402
from pawnstorm_trainer.model import PawnstormNet, masked_policy_logits  # noqa: E402
from pawnstorm_trainer.train import (  # noqa: E402
    TrainConfig,
    _as_batch,
    _make_optimizer,
    _policy_loss,
    clip_gradients,
    configure_cpu_threads,
    synthetic_batches,
)
from run_bench import git_info, hardware  # noqa: E402

HISTORY = ROOT / "benchmarks" / "gpu_history.jsonl"
MIB = 1024 ** 2
DEFAULT_BATCH_SIZES = (64, 256, 1024)
DEFAULT_DEVICES = ("cpu", "cuda")
DEFAULT_SHARD_DIRS = (ROOT / "data", ROOT / "runs" / "demo" / "replay")


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------

def find_shard_dir(explicit: str | None) -> Path | None:
    """Explicit directory, else the first known shard directory with *.bin."""
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_dir():
            raise SystemExit(f"shard directory not found: {path}")
        return path
    for candidate in DEFAULT_SHARD_DIRS:
        if candidate.is_dir() and any(candidate.glob("*.bin")):
            return candidate
    return None


def make_batches(buffer: ReplayBuffer | None, batch_size: int, count: int, seed: int):
    """``count`` batches of ``batch_size``: real replay samples or synthetic."""
    if buffer is not None:
        rng = np.random.default_rng(seed)
        return [buffer.sample_batch(batch_size, rng) for _ in range(count)]
    cfg = TrainConfig(batch_size=batch_size, seed=seed)
    generator = synthetic_batches(cfg)
    return [next(generator) for _ in range(count)]


# ---------------------------------------------------------------------------
# Trainer step (mirrors pawnstorm_trainer.train.train exactly)
# ---------------------------------------------------------------------------

def run_step(model, optimizer, scaler, amp_context, cfg, batch, device) -> None:
    """One forward/loss/backward/clip/optimizer step, as in ``train()``."""
    features, counts, value_target, policy_target, legal = _as_batch(batch, device)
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


def measure(
    device: str,
    batch_size: int,
    amp: bool,
    batches: list,
    warmup: int,
    steps: int,
    repeat: int,
    cpu_threads: int,
) -> dict:
    """Time ``repeat`` x (``warmup`` + ``steps``) steps; return the summary."""
    cfg = TrainConfig(batch_size=batch_size, device=device, amp=amp, num_threads=cpu_threads)
    threads = configure_cpu_threads(cfg.num_threads) if device == "cpu" else None
    use_amp = bool(amp) and device == "cuda"
    amp_context = torch.autocast(device_type="cuda") if use_amp else nullcontext()

    runs: list[float] = []
    vram_alloc = vram_reserved = 0
    for _ in range(repeat):
        gc.collect()
        torch.manual_seed(cfg.seed)
        model = PawnstormNet().to(device)
        model.train()
        optimizer = _make_optimizer(model, cfg)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        iterator = iter(batches)
        for _ in range(warmup):
            run_step(model, optimizer, scaler, amp_context, cfg, next(iterator), device)
        if device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(steps):
            run_step(model, optimizer, scaler, amp_context, cfg, next(iterator), device)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if device == "cuda":
            vram_alloc = max(vram_alloc, torch.cuda.max_memory_allocated())
            vram_reserved = max(vram_reserved, torch.cuda.max_memory_reserved())
        runs.append(steps * batch_size / elapsed)
        del model, optimizer, scaler
        if device == "cuda":
            torch.cuda.empty_cache()

    median = statistics.median(runs)
    return {
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if device == "cuda" else hardware().get("cpu"),
        "batch_size": batch_size,
        "amp": use_amp,
        "cpu_threads": threads,
        "samples_per_s": round(median, 1),
        "samples_per_s_runs": [round(v, 1) for v in runs],
        "best_samples_per_s": round(max(runs), 1),
        "spread": [round(min(runs), 1), round(max(runs), 1)],
        "ms_per_step": round(1000.0 * batch_size / median, 2),
        "vram_allocated_mib": round(vram_alloc / MIB, 1) if device == "cuda" else None,
        "vram_reserved_mib": round(vram_reserved / MIB, 1) if device == "cuda" else None,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_table(rows: list[dict]) -> None:
    cpu_ref = {
        row["batch_size"]: row["samples_per_s"]
        for row in rows
        if row["device"] == "cpu"
    }
    header = (
        f"{'device':<6} {'batch':>6} {'amp':>4} {'samples/s':>12} "
        f"{'spread':>21} {'ms/step':>9} {'VRAM MiB':>9} {'vs CPU':>8}"
    )
    print()
    print(header)
    print("-" * len(header))
    for row in rows:
        spread = f"{row['spread'][0]:,.0f} - {row['spread'][1]:,.0f}"
        ref = cpu_ref.get(row["batch_size"])
        speedup = f"{row['samples_per_s'] / ref:.2f}x" if ref and row["device"] != "cpu" else "-"
        vram = "-" if row["vram_allocated_mib"] is None else f"{row['vram_allocated_mib']:,.0f}"
        print(
            f"{row['device']:<6} {row['batch_size']:>6} {'on' if row['amp'] else 'off':>4} "
            f"{row['samples_per_s']:>12,.1f} {spread:>21} {row['ms_per_step']:>9.2f} "
            f"{vram:>9} {speedup:>8}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--devices", default=",".join(DEFAULT_DEVICES),
                    help="comma separated devices to measure (default cpu,cuda)")
    ap.add_argument("--batch-sizes", default=",".join(map(str, DEFAULT_BATCH_SIZES)),
                    help="comma separated batch sizes (default 64,256,1024)")
    ap.add_argument("--steps", type=int, default=30, help="measured steps per repeat")
    ap.add_argument("--warmup", type=int, default=5, help="untimed warmup steps per repeat")
    ap.add_argument("--repeat", type=int, default=3, help="repeats per configuration")
    ap.add_argument("--data", default=None, help="PSR1 shard directory (default: data/ or runs/demo/replay)")
    ap.add_argument("--synthetic", action="store_true", help="force the synthetic batch generator")
    ap.add_argument("--cpu-threads", type=int, default=0,
                    help="intra-op CPU threads (0 = trainer default: 4, capped at the CPU count)")
    ap.add_argument("--seed", type=int, default=0, help="seed for batches and model init")
    ap.add_argument("--no-history", action="store_true", help="do not append to gpu_history.jsonl")
    args = ap.parse_args()

    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    batch_sizes = [int(b) for b in args.batch_sizes.split(",") if b.strip()]
    for name in devices:
        if name not in ("cpu", "cuda"):
            ap.error(f"unknown device {name!r} (expected cpu or cuda)")
    if args.steps < 1 or args.warmup < 0 or args.repeat < 1:
        ap.error("--steps and --repeat must be >= 1, --warmup >= 0")
    if not batch_sizes or any(b < 1 for b in batch_sizes):
        ap.error("--batch-sizes must be positive integers")

    print(f"torch {torch.__version__}  (CUDA {torch.version.cuda or 'not built'})", flush=True)
    cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if "cuda" in devices and not cuda_available:
        if torch.version.cuda is None:
            reason = "this torch build has no CUDA support (CPU-only wheel)"
        elif not torch.cuda.is_available():
            reason = "torch.cuda.is_available() is False (no NVIDIA driver or GPU visible)"
        else:
            reason = "no CUDA device is visible (torch.cuda.device_count() == 0)"
        print(f"cuda: skipped - {reason}", flush=True)
        devices = [d for d in devices if d != "cuda"]
    if "cuda" in devices:
        props = torch.cuda.get_device_properties(0)
        print(
            f"cuda: {torch.cuda.get_device_name(0)} "
            f"({props.total_memory / 1024 ** 3:.1f} GiB, sm_{props.major}{props.minor})",
            flush=True,
        )

    shard_dir = None if args.synthetic else find_shard_dir(args.data)
    buffer = ReplayBuffer(shard_dir) if shard_dir is not None else None
    if buffer is not None:
        source = f"replay shards {shard_dir} ({len(buffer)} records, {len(buffer.shard_files)} files)"
    else:
        source = "synthetic batches (no shard directory found)"
    print(f"data: {source}", flush=True)
    print(
        f"{args.warmup} warmup + {args.steps} measured steps, {args.repeat} repeats, "
        f"median reported",
        flush=True,
    )

    needed = args.warmup + args.steps
    batch_cache = {
        size: make_batches(buffer, size, needed, args.seed) for size in batch_sizes
    }

    info = hardware()
    record_base = {
        "ts": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **git_info(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "hardware": info,
        "data_source": "replay" if buffer is not None else "synthetic",
        "data_dir": str(shard_dir) if shard_dir is not None else None,
        "data_records": len(buffer) if buffer is not None else None,
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "repeat": args.repeat,
        "seed": args.seed,
    }

    rows: list[dict] = []
    for device in devices:
        amp_variants = (False, True) if device == "cuda" else (False,)
        for amp in amp_variants:
            for size in batch_sizes:
                label = f"{device} batch={size} amp={'on' if amp else 'off'}"
                print(f"[{label}] measuring ...", flush=True)
                try:
                    row = measure(
                        device, size, amp, batch_cache[size],
                        args.warmup, args.steps, args.repeat, args.cpu_threads,
                    )
                except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                    print(f"[{label}] failed: {exc}", file=sys.stderr, flush=True)
                    continue
                rows.append(row)
                record = {**record_base, **row}
                if not args.no_history:
                    HISTORY.parent.mkdir(parents=True, exist_ok=True)
                    with HISTORY.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")

    print_table(rows)
    if not args.no_history and rows:
        print(f"\nappended {len(rows)} record(s) to {HISTORY}")
    elif rows:
        print("\n--no-history: records not appended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
