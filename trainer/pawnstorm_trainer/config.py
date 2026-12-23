"""Trainer configuration for Pawnstorm.

Defaults are tuned for a mid-range desktop (e.g. Intel i5-14400F,
16 GB RAM, RTX 3060) but are deliberately CPU-safe, so the same config
runs on any machine:

* ``device="cpu"`` -- CPU-safe by default.  ``device`` is a first-class
  choice: ``auto`` picks CUDA when ``torch.cuda.is_available()``, ``cuda``
  (alias ``gpu``) requests the GPU, ``cpu`` forces the CPU.  The legacy
  ``use_gpu`` flag is still honoured for old JSON.
* Self-play is the hot path and scales with physical cores.
* Each self-play worker owns its own transposition table; the total is
  kept well below 25% of physical RAM.

Use :func:`recommended_for` to adapt the defaults to the detected
hardware, and ``python -m pawnstorm_trainer.config --detect`` to print
the hardware summary plus the recommended config as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Sequence

from .hardware import GIB, HardwareInfo, detect, summary as hardware_summary

#: Maximum share of physical RAM spent on transposition tables in total.
TT_MEMORY_FRACTION = 0.25
#: Smallest transposition table we are willing to give a worker (MiB).
MIN_HASH_MB = 8
#: Default transposition table per worker (MiB).
DEFAULT_HASH_MB = 32
#: Hard cap on self-play workers, even on very large machines.
MAX_SELFPLAY_WORKERS = 32


# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------

def normalize_device(device: str | None) -> str:
    """Return the canonical device choice: ``auto``, ``cpu`` or ``cuda``.

    ``gpu`` is an alias for ``cuda`` and an indexed ``cuda:N`` is kept as-is.
    ``None`` means ``auto``.  Unknown values raise :class:`ValueError`.
    """
    value = "auto" if device is None else str(device).strip().lower()
    if value == "gpu":
        value = "cuda"
    if value in ("auto", "cpu", "cuda"):
        return value
    if value.startswith("cuda:") and value.split(":", 1)[1].isdigit():
        return value
    raise ValueError(
        f"unknown device {device!r}: choose auto, cpu or cuda (gpu is an alias for cuda)"
    )


def cuda_available() -> bool:
    """True when torch sees CUDA; never runs any work on the GPU.

    Importing torch is deferred so a CPU-only config stays cheap, and the
    call is looked up at runtime so tests can monkeypatch
    ``torch.cuda.is_available``.
    """
    try:
        import torch
    except Exception:  # torch missing or broken: no CUDA either way
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(device: str | None = "auto", *, warn: bool = True) -> str:
    """Resolve a device choice against CUDA availability: ``cuda`` or ``cpu``.

    ``auto`` silently takes CUDA when it is available and the CPU otherwise;
    an explicit ``cuda``/``gpu``/``cuda:N`` request that cannot be honoured
    falls back to the CPU with a one-line warning (unless ``warn=False``).
    """
    requested = normalize_device(device)
    if requested == "cpu":
        return "cpu"
    if cuda_available():
        return "cuda" if requested == "auto" else requested
    if warn and requested != "auto":
        warnings.warn(
            "CUDA requested but not available on this machine "
            "(torch.cuda.is_available() is False); falling back to CPU",
            UserWarning,
            stacklevel=2,
        )
    return "cpu"


@dataclass
class TrainerConfig:
    """All knobs for one Pawnstorm training run.

    The dataclass is plain (no torch objects, no paths as ``Path``) so it
    serializes to JSON cleanly.  Relative directories are resolved
    against the trainer's working directory.
    """

    # -- Device ----------------------------------------------------------
    # CPU-safe default: "auto" opts into the GPU when one is usable.
    # ``use_gpu`` is the legacy flag (old JSON sets it explicitly); when it
    # is left as None the ``device`` choice is authoritative.
    device: str = "cpu"
    use_gpu: bool | None = None
    #: Mixed precision during training (CUDA only; ignored on the CPU).
    amp: bool = False

    # -- Self-play -------------------------------------------------------
    selfplay_workers: int = 10        # parallel games (clamped to physical cores)
    search_threads: int = 1           # search threads per worker
    hash_mb: int = DEFAULT_HASH_MB    # transposition table per worker, MiB
    search_depth: int = 8            # max depth per move (0 = unlimited)
    nodes_per_move: int = 0          # node cap per move (0 = depth only)
    max_plies: int = 300             # adjudicate longer games as draws
    games_per_gen: int = 200         # self-play games per generation

    # -- Training --------------------------------------------------------
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    epochs_per_gen: int = 1

    # -- Evaluation ------------------------------------------------------
    eval_games: int = 100
    eval_depth: int = 8

    # -- Dashboard -------------------------------------------------------
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8000

    # -- Directories (relative to the trainer's working directory) -------
    data_dir: str = "data"
    model_dir: str = "models"
    log_dir: str = "logs"

    # -- Reproducibility -------------------------------------------------
    seed: int = 0

    def __post_init__(self) -> None:
        self.selfplay_workers = max(1, int(self.selfplay_workers))
        self.search_threads = max(1, int(self.search_threads))
        self.hash_mb = max(1, int(self.hash_mb))
        self.batch_size = max(1, int(self.batch_size))
        self.games_per_gen = max(1, int(self.games_per_gen))
        self.max_plies = max(2, int(self.max_plies))
        self.search_depth = max(0, int(self.search_depth))
        self.nodes_per_move = max(0, int(self.nodes_per_move))
        self.eval_games = max(0, int(self.eval_games))
        self.eval_depth = max(1, int(self.eval_depth))
        if not 0 < int(self.dashboard_port) < 65536:
            raise ValueError(f"invalid dashboard port: {self.dashboard_port!r}")
        # Device selection: ``device`` is authoritative unless the legacy
        # ``use_gpu`` flag is set explicitly (as old JSON does) - then True
        # upgrades the CPU to CUDA and False pins the run to the CPU, which
        # is exactly the pre-``auto`` behavior.
        self.device = normalize_device(self.device)
        if self.use_gpu is None:
            self.use_gpu = self.device != "cpu"
        elif self.use_gpu:
            if self.device == "cpu":
                self.device = "cuda"
        else:
            self.device = "cpu"
        self.amp = bool(self.amp)

    def set_device(self, device: str | None) -> str:
        """Change the device choice, keeping the legacy ``use_gpu`` flag in sync."""
        self.device = normalize_device(device)
        self.use_gpu = self.device != "cpu"
        return self.device

    # -- Derived values ---------------------------------------------------
    @property
    def total_hash_mb(self) -> int:
        """Total transposition table memory across all workers (MiB)."""
        return self.selfplay_workers * self.hash_mb

    @property
    def resolved_device(self) -> str:
        """Device the trainer will actually use: ``cuda`` or ``cpu``.

        ``auto`` picks CUDA when torch reports it available; an explicit
        CUDA request that cannot be honoured warns once and falls back.
        """
        return resolve_device(self.device)

    # -- Serialization ----------------------------------------------------
    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(asdict(self), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, data: str | bytes | dict[str, Any]) -> "TrainerConfig":
        """Build a config from JSON text or an already-decoded dict.

        Unknown keys are ignored so configs written by newer versions
        still load.
        """
        parsed = data if isinstance(data, dict) else json.loads(data)
        if not isinstance(parsed, dict):
            raise ValueError("trainer config JSON must be an object")
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in parsed.items() if key in known})

    def save(self, path: str | Path) -> Path:
        """Write the config as JSON, creating parent directories."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json() + "\n", encoding="utf-8")
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "TrainerConfig":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


def default_config() -> TrainerConfig:
    """Return the CPU-safe default configuration."""
    return TrainerConfig()


def recommended_for(hardware: HardwareInfo | None = None) -> TrainerConfig:
    """Return a config adapted to ``hardware`` (detected when omitted).

    Adjustments:
      * self-play workers are clamped to physical cores (logical cores
        are only used when the physical count is unknown);
      * search threads per worker fill the remaining logical cores,
        capped so a single game does not oversubscribe the machine;
      * total transposition table memory stays within
        :data:`TT_MEMORY_FRACTION` of physical RAM;
      * smaller batches on low-memory machines.

    The device stays CPU: GPU training is supported but must be opted
    into explicitly (``device="auto"`` or ``"cuda"``).
    """
    hardware = hardware or detect()
    config = TrainerConfig()

    workers = max(1, min(int(hardware.core_count), MAX_SELFPLAY_WORKERS))
    logical = hardware.logical_cores or workers
    config.search_threads = max(1, min(4, logical // workers))

    if hardware.ram_total_bytes:
        budget_mb = int(hardware.ram_total_bytes * TT_MEMORY_FRACTION // (1024 ** 2))
        # Never let the tables alone exceed the budget: each worker needs
        # at least MIN_HASH_MB.
        workers = max(1, min(workers, budget_mb // MIN_HASH_MB))
        config.hash_mb = max(MIN_HASH_MB, min(DEFAULT_HASH_MB, budget_mb // workers))
        if hardware.ram_total_bytes < 4 * GIB:
            config.batch_size = 64

    config.selfplay_workers = workers
    config.set_device("cpu")
    return config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.config",
        description="Print Pawnstorm trainer config; --detect adapts it to this machine.",
    )
    parser.add_argument(
        "--detect",
        action="store_true",
        help="print the detected hardware summary and the recommended config",
    )
    parser.add_argument(
        "--save",
        metavar="PATH",
        help="also write the printed config to PATH as JSON",
    )
    args = parser.parse_args(argv)

    if args.detect:
        hardware = detect()
        print(hardware_summary(hardware))
        print()
        config = recommended_for(hardware)
    else:
        config = default_config()

    print(config.to_json())
    if args.save:
        saved = config.save(args.save)
        print(f"Saved config to {saved}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
