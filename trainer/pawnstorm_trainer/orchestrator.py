"""Pawnstorm training orchestrator: self-play -> train -> export -> gate.

The loop for one generation is:

a. self-play with the *best* weights so far, writing PSR1 shards under
   ``runs/<run>/selfplay/genNNN/``;
b. aggregate every shard into ``runs/<run>/replay/`` (hardlink, copy as a
   fallback) so the replay buffer sees the whole history;
c. warm-start training from the best checkpoint on batches sampled from
   that replay directory;
d. write ``models/genNNN.pt`` and export ``models/genNNN.psw`` (quantize +
   ``fit_scales`` on sampled positions) plus the ``models/genNNN.json``
   sidecar;
e. evaluate the candidate against the best generation with the arena;
f. gate the result (:mod:`pawnstorm_trainer.gating`) and, on acceptance,
   make the candidate the new best.

``control.json`` is honoured between stages (pause/resume/save/stop) and
``state.json`` / ``metrics.jsonl`` are kept up to date for the dashboard.

Run layout (see ``docs/DATA_FORMAT.md``)::

    runs/<run>/state.json  control.json  metrics.jsonl  matches.jsonl
    runs/<run>/models/genNNN.{pt,psw,json}
    runs/<run>/selfplay/genNNN/*.bin
    runs/<run>/replay/*.bin          aggregated training data
    runs/<run>/train/genNNN/         per-generation training output
    runs/<run>/cache/               replay feature cache
    runs/<run>/logs/                engine / dashboard logs

CLI::

    python -m pawnstorm_trainer.orchestrator --run-dir runs/default \\
        --generations 3 --config configs/default.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import evaluate, gating, metrics, selfplay
from .config import TrainerConfig
from .data import ReplayBuffer
from .export import fit_scales, quantize, random_positions, write_psw
from .model import PawnstormNet
from .train import TrainConfig, load_checkpoint, save_checkpoint, train

__all__ = ["Orchestrator", "RunPaths", "gen_name", "main"]

TRAINER_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = TRAINER_DIR.parent

#: How often a paused run re-reads control.json (seconds).
POLL_INTERVAL_S = 2.0
#: Positions sampled from the replay buffer to fit export scales.
EXPORT_POSITIONS = 256
#: Positions used to fit scales for the bootstrap (generation 0) export.
BOOTSTRAP_POSITIONS = 64
#: Gate minimum games requested by the gating rules.
GATE_MIN_GAMES = 50


def gen_name(gen: int) -> str:
    """Canonical generation name, e.g. ``gen007``."""
    return f"gen{int(gen):03d}"


def _configure_device(cfg: TrainerConfig, device: str | None) -> str:
    """Apply a CLI device choice (if given) and return the resolved device.

    ``auto``/``cuda``/``gpu`` are accepted; ``None`` keeps the config's
    choice.  The resolved value (``cuda`` or ``cpu``) is what state.json and
    the training metrics record.
    """
    if device is not None:
        cfg.set_device(device)
    return cfg.resolved_device


class _StopRun(Exception):
    """Internal: control.json asked the run to stop."""


@dataclass(frozen=True)
class RunPaths:
    """All directories and file names of one run."""

    run_dir: Path
    models: Path
    selfplay: Path
    replay: Path
    logs: Path
    cache: Path
    train: Path

    @classmethod
    def from_run_dir(cls, run_dir: str | os.PathLike[str]) -> "RunPaths":
        base = Path(run_dir)
        return cls(
            run_dir=base,
            models=base / "models",
            selfplay=base / "selfplay",
            replay=base / "replay",
            logs=base / "logs",
            cache=base / "cache",
            train=base / "train",
        )

    def checkpoint(self, gen: int) -> Path:
        return self.models / f"{gen_name(gen)}.pt"

    def psw(self, gen: int) -> Path:
        return self.models / f"{gen_name(gen)}.psw"

    def model_json(self, gen: int) -> Path:
        return self.models / f"{gen_name(gen)}.json"

    def shard_dir(self, gen: int) -> Path:
        return self.selfplay / gen_name(gen)


class Orchestrator:
    """One training run: owns the loop, the run files and the dashboard."""

    def __init__(
        self,
        cfg: TrainerConfig,
        run_dir: str | os.PathLike[str],
        *,
        generations: int = 1,
        steps: int = 100,
        eval_games: int | None = None,
        dashboard: bool = False,
        resume: bool = False,
        openings: str | os.PathLike[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = RunPaths.from_run_dir(run_dir)
        self.generations = max(0, int(generations))
        self.steps = max(1, int(steps))
        self.eval_games = cfg.eval_games if eval_games is None else max(0, int(eval_games))
        self.dashboard = bool(dashboard)
        self.resume = bool(resume)
        self.openings = Path(openings) if openings is not None else None
        self.rng = np.random.default_rng(cfg.seed)
        self.state: dict = {}
        self._dashboard_proc: subprocess.Popen | None = None
        self._dashboard_log = None

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def now() -> float:
        return time.time()

    def ensure_dirs(self) -> None:
        for directory in (
            self.paths.run_dir,
            self.paths.models,
            self.paths.selfplay,
            self.paths.replay,
            self.paths.logs,
            self.paths.cache,
            self.paths.train,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def write_state(self, **updates) -> dict:
        self.state.update(updates)
        self.state["updated_at"] = self.now()
        return metrics.write_state(self.paths.run_dir, self.state)

    def append_metric(self, record: dict) -> dict:
        return metrics.append_metric(self.paths.run_dir, record)

    def clear_control(self) -> None:
        control = {name: False for name in metrics.CONTROL_ACTIONS}
        control["requested_at"] = self.now()
        metrics.write_control(self.paths.run_dir, control)

    def load_model(self, gen: int) -> PawnstormNet:
        model = PawnstormNet()
        load_checkpoint(self.paths.checkpoint(gen), model, map_location="cpu")
        return model

    def update_model_json(self, gen: int, updates: dict) -> dict:
        """Merge ``updates`` into ``models/genNNN.json`` (atomic replace)."""
        path = self.paths.model_json(gen)
        current: dict = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                loaded = None
            if isinstance(loaded, dict):
                current = loaded
        current.update(updates)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return current

    # ------------------------------------------------------------------
    # control.json
    # ------------------------------------------------------------------
    def handle_control(self, model: PawnstormNet | None = None) -> str | None:
        """Consume one control request.

        Returns ``"stop"`` when the run must end.  Pausing polls the file
        every :data:`POLL_INTERVAL_S` seconds until resume (or stop).  The
        consumed file is reset to all-false afterwards.
        """
        control = metrics.read_control(self.paths.run_dir)
        if not any(bool(control.get(name)) for name in metrics.CONTROL_ACTIONS):
            return None

        if control.get("stop"):
            self.clear_control()
            self.write_state(status="stopped", reason="control: stop")
            return "stop"

        if control.get("save"):
            if model is not None:
                target = self.paths.models / "checkpoint.pt"
                save_checkpoint(
                    target,
                    model,
                    step=int(self.state.get("iteration", 0)),
                    metrics={"control": "save"},
                )
            else:
                # Nothing in memory: keep the best checkpoint as the saved one.
                target = self.paths.models / "checkpoint.pt"
                shutil.copy2(self.paths.checkpoint(int(self.state.get("best_gen", 0))), target)
            self.append_metric(
                {"phase": "control", "action": "save", "checkpoint": str(target),
                 "gen": int(self.state.get("gen", 0))}
            )

        if control.get("pause") and not control.get("resume"):
            self.clear_control()
            self.write_state(status="paused")
            while True:
                time.sleep(POLL_INTERVAL_S)
                control = metrics.read_control(self.paths.run_dir)
                if control.get("stop"):
                    self.clear_control()
                    self.write_state(status="stopped", reason="control: stop")
                    return "stop"
                if control.get("resume") or not control.get("pause"):
                    break
            self.clear_control()
            self.write_state(status="running")
            return None

        self.clear_control()
        return None

    # ------------------------------------------------------------------
    # Dashboard (optional auto-launch)
    # ------------------------------------------------------------------
    def start_dashboard(self) -> None:
        if self._dashboard_proc is not None:
            return
        cmd = [
            sys.executable,
            "-m",
            "pawnstorm_trainer.dashboard_server",
            "--run-dir",
            str(self.paths.run_dir.resolve()),
            "--host",
            self.cfg.dashboard_host,
            "--port",
            str(self.cfg.dashboard_port),
        ]
        self.paths.logs.mkdir(parents=True, exist_ok=True)
        self._dashboard_log = (self.paths.logs / "dashboard.log").open("ab")
        self._dashboard_proc = subprocess.Popen(
            cmd,
            cwd=str(TRAINER_DIR),
            stdout=self._dashboard_log,
            stderr=subprocess.STDOUT,
        )
        print(
            f"dashboard: http://{self.cfg.dashboard_host}:{self.cfg.dashboard_port}/ "
            f"(pid {self._dashboard_proc.pid})",
            file=sys.stderr,
        )

    def stop_dashboard(self) -> None:
        proc, log = self._dashboard_proc, self._dashboard_log
        self._dashboard_proc = None
        self._dashboard_log = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()

    # ------------------------------------------------------------------
    # Setup / resume
    # ------------------------------------------------------------------
    def bootstrap(self) -> int:
        """Initialize generation 0 or resume; returns the first generation to run."""
        self.ensure_dirs()
        existing = metrics.read_state(self.paths.run_dir)

        if self.resume:
            if not existing:
                raise SystemExit(
                    f"cannot resume: {self.paths.run_dir} has no state.json"
                )
            self.state = dict(existing)
            best_gen = int(self.state.get("best_gen", 0))
            if not self.paths.checkpoint(best_gen).is_file():
                raise SystemExit(
                    f"cannot resume: missing checkpoint for best generation {best_gen}"
                )
            self.state["status"] = "running"
            self.state["device"] = self.cfg.resolved_device
            self.state.setdefault("started_at", self.now())
            self.state.setdefault("best_elo", 0.0)
            self.state.setdefault("games_total", 0)
            self.state.setdefault("positions_total", 0)
            self.write_state()
            return int(self.state.get("gen", 0)) + 1

        if existing:
            raise SystemExit(
                f"{self.paths.run_dir} already holds a run (state.json); "
                "pass --resume to continue it or choose another --run-dir"
            )

        torch.manual_seed(self.cfg.seed)
        model = PawnstormNet()
        save_checkpoint(self.paths.checkpoint(0), model, step=0, metrics={"gen": 0})
        features, counts = random_positions(BOOTSTRAP_POSITIONS, seed=self.cfg.seed)
        self.state = {
            "status": "running",
            "iteration": 0,
            "gen": 0,
            "best_gen": 0,
            "best_elo": 0.0,
            "started_at": self.now(),
            "device": self.cfg.resolved_device,
            "selfplay_workers": self.cfg.selfplay_workers,
            "hash_mb": self.cfg.hash_mb,
            "games_total": 0,
            "positions_total": 0,
        }
        self.clear_control()
        self.write_state()
        stats = self.export_model(
            model, 0, features, counts, extra={"training": None, "records": 0}
        )
        print(
            f"initialized {self.paths.run_dir} (gen000 .psw: {stats['file_size']} bytes)",
            file=sys.stderr,
        )
        return 1

    # ------------------------------------------------------------------
    # Generation steps
    # ------------------------------------------------------------------
    def aggregate_replay(self, gen: int) -> tuple[int, int]:
        """Link (or copy) this generation's shards into the replay dir."""
        linked = copied = 0
        for shard in sorted(self.paths.shard_dir(gen).glob("*.bin")):
            target = self.paths.replay / shard.name
            if target.exists():
                try:
                    if target.stat().st_size == shard.stat().st_size:
                        continue
                except OSError:
                    pass
                target.unlink(missing_ok=True)
            try:
                os.link(shard, target)
                linked += 1
            except OSError:
                shutil.copy2(shard, target)
                copied += 1
        return linked, copied

    def train_generation(
        self, gen: int, best_gen: int
    ) -> tuple[PawnstormNet, dict, TrainConfig, ReplayBuffer]:
        """Warm-start from the best checkpoint and train for this generation."""
        cfg = self.cfg
        buffer = ReplayBuffer(self.paths.replay, cache_dir=self.paths.cache, capacity=4)
        if len(buffer) == 0:
            raise RuntimeError("replay buffer is empty: no training records")
        model = self.load_model(best_gen)
        total_steps = max(1, int(cfg.epochs_per_gen) * self.steps)
        train_cfg = TrainConfig(
            steps=total_steps,
            batch_size=cfg.batch_size,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            device=cfg.resolved_device,
            amp=bool(cfg.amp),
            save_every=0,
            log_every=1,
            out_dir=str(self.paths.train / gen_name(gen)),
            seed=cfg.seed + gen,
        )

        last_time = time.perf_counter()
        last_step = 0

        def on_metrics(record: dict) -> None:
            nonlocal last_time, last_step
            now = time.perf_counter()
            step = int(record.get("step", 0))
            elapsed = max(1e-9, now - last_time)
            metric = {"phase": "train", "gen": gen, "model": gen_name(gen), **record}
            # The final callback repeats the last step: no new samples were
            # processed, so there is no throughput to report for it.
            if step > last_step:
                metric["samples_per_sec"] = round(
                    (step - last_step) * train_cfg.batch_size / elapsed, 1
                )
            last_time, last_step = now, step
            self.append_metric(metric)

        batches = (
            buffer.sample_batch(train_cfg.batch_size, self.rng)
            for _ in range(total_steps)
        )
        last = train(model, batches, train_cfg, on_metrics=on_metrics)
        if train_cfg.device != "cpu":
            # Export, quantization and the .psw sidecar run on the CPU:
            # bring the weights back (a no-op when training was on the CPU).
            model.to("cpu")
        if last.get("interrupted"):
            raise KeyboardInterrupt
        return model, last, train_cfg, buffer

    def export_model(
        self,
        model: PawnstormNet,
        gen: int,
        features,
        counts,
        extra: dict | None = None,
    ) -> dict:
        """Quantize ``model``, fit scales, write the .psw and its sidecar JSON."""
        model.eval()
        weights = quantize(model)
        fit = fit_scales(model, weights, features, counts)
        psw_path = self.paths.psw(gen)
        write_psw(weights, psw_path)
        stats = {
            "gen": int(gen),
            "created_at": self.now(),
            "checkpoint": str(self.paths.checkpoint(gen)),
            "psw": str(psw_path),
            "file_size": int(weights.file_size),
            "header": weights.header_dict(),
            "fit": fit,
        }
        if extra:
            stats.update(extra)
        return self.update_model_json(gen, stats)

    def run_generation(self, gen: int) -> None:
        cfg = self.cfg
        best_gen = int(self.state.get("best_gen", 0))
        self.write_state(status="running", iteration=gen)

        # a. Self-play with the best weights.
        result = selfplay.run_selfplay(
            cfg,
            gen,
            self.paths.run_dir,
            weights=self.paths.psw(best_gen),
            openings=self.openings,
            games=cfg.games_per_gen,
        )
        self.state["games_total"] = int(self.state.get("games_total", 0)) + int(result.games)
        self.state["positions_total"] = (
            int(self.state.get("positions_total", 0)) + int(result.positions)
        )
        self.append_metric(
            {
                "phase": "selfplay",
                "gen": gen,
                "model": gen_name(best_gen),
                "games": int(result.games),
                "games_total": self.state["games_total"],
                "games_per_sec": result.games_per_sec,
                "positions_total": self.state["positions_total"],
                "positions_per_sec": result.positions_per_sec,
                "white_wins": result.white_wins,
                "black_wins": result.black_wins,
                "draws": result.draws,
                "elapsed_s": round(result.elapsed_s, 2),
            }
        )
        self.write_state()
        if self.handle_control() == "stop":
            raise _StopRun

        # b. Aggregate the new shards into the replay directory.
        linked, copied = self.aggregate_replay(gen)
        self.append_metric(
            {
                "phase": "replay",
                "gen": gen,
                "shards": len(result.shards),
                "linked": linked,
                "copied": copied,
            }
        )

        # c. Train warm-started from the best checkpoint.
        model, train_metrics, train_cfg, buffer = self.train_generation(gen, best_gen)

        # d. Checkpoint and export.
        save_checkpoint(
            self.paths.checkpoint(gen),
            model,
            step=int(train_metrics.get("step", 0)),
            metrics=train_metrics,
            cfg=train_cfg,
        )
        positions = min(EXPORT_POSITIONS, len(buffer))
        sample = buffer.sample_batch(positions, self.rng)
        export_stats = self.export_model(
            model,
            gen,
            sample["features"],
            sample["counts"],
            extra={"training": train_metrics, "records": len(buffer)},
        )

        # e. Evaluate the candidate against the best generation.
        match = evaluate.evaluate_generation(
            cfg,
            gen,
            best_gen,
            self.paths.psw(gen),
            self.paths.psw(best_gen),
            self.paths.run_dir,
            games=self.eval_games,
            depth=cfg.eval_depth,
            openings=self.openings,
        )
        # The gate's 50-game minimum is capped by the configured eval size so
        # a deliberately small evaluation still takes the normal branch.
        min_games = min(GATE_MIN_GAMES, self.eval_games) if self.eval_games > 0 else GATE_MIN_GAMES
        decision = gating.decide(
            match.elo, match.elo_err, match.games, min_games=min_games
        )
        summary = evaluate.summarize_match(
            gen,
            best_gen,
            match,
            gate=decision,
            previous_best_elo=float(self.state.get("best_elo", 0.0)),
        )

        # f. Gate and record.
        if decision.accept:
            self.state["best_gen"] = gen
            self.state["best_elo"] = summary["best_elo"]
        self.append_metric(
            {
                "phase": "eval",
                "gen": gen,
                "model": gen_name(gen),
                "opponent": best_gen,
                "elo": match.elo,
                "elo_err": match.elo_err,
                "eval_games": match.games,
                "eval_score": match.score,
                "best_gen": int(self.state.get("best_gen", 0)),
                "best_elo": float(self.state.get("best_elo", 0.0)),
                "gate_accept": decision.accept,
                "gate_reason": decision.reason,
            }
        )
        self.update_model_json(
            gen,
            {
                "elo": match.elo,
                "elo_err": match.elo_err,
                "eval": summary,
                "gate": {"accept": decision.accept, "reason": decision.reason},
                "best_gen": int(self.state.get("best_gen", 0)),
                "best_elo": float(self.state.get("best_elo", 0.0)),
            },
        )
        self.write_state(status="running", iteration=gen, gen=gen)
        print(
            f"gen {gen}: {result.games} self-play games, "
            f"train loss {train_metrics.get('loss', float('nan')):.4f}, "
            f"eval {match.games} games score {match.score:.3f} "
            f"Elo {match.elo:+.1f} +/- {match.elo_err:.1f} -> "
            f"{'ACCEPT' if decision.accept else 'reject'} ({decision.reason})",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> int:
        """Run the configured generations; returns the process exit code."""
        try:
            start_gen = self.bootstrap()
            if self.dashboard:
                self.start_dashboard()
            for gen in range(start_gen, start_gen + self.generations):
                if self.handle_control() == "stop":
                    return 0
                self.run_generation(gen)
        except _StopRun:
            return 0
        except KeyboardInterrupt:
            self.write_state(status="paused", reason="interrupted")
            print("interrupted: state saved, exiting", file=sys.stderr)
            return 0
        except SystemExit:
            raise
        except BaseException as exc:
            self.write_state(status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.stop_dashboard()
        self.write_state(status="stopped", reason="completed")
        return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.orchestrator",
        description="Pawnstorm training orchestrator: self-play, train, export, gate.",
    )
    parser.add_argument("--run-dir", default="runs/default", help="run directory")
    parser.add_argument(
        "--generations", type=int, default=1, help="generations to run (default 1)"
    )
    parser.add_argument("--config", default=None, help="TrainerConfig JSON")
    parser.add_argument("--games", type=int, default=None, help="self-play games per generation")
    parser.add_argument(
        "--steps", type=int, default=100, help="training steps per generation (default 100)"
    )
    parser.add_argument("--eval-games", type=int, default=None, help="evaluation games")
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "cuda", "gpu"],
        help="training device: auto picks CUDA when available (default: from config)",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="mixed precision training on CUDA (default: from config)",
    )
    parser.add_argument(
        "--dashboard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="auto-launch the dashboard server (default: off)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue an existing run directory"
    )
    parser.add_argument("--openings", default=None, help="opening book (default: project openings.txt)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = TrainerConfig.load(args.config) if args.config else TrainerConfig()
    # The device choice only affects training; self-play and evaluation keep
    # running the Rust engine on the CPU.  Defaults stay CPU-safe.
    _configure_device(cfg, args.device)
    if args.amp is not None:
        cfg.amp = bool(args.amp)
    if args.games is not None:
        cfg.games_per_gen = max(1, int(args.games))
    if args.eval_games is not None:
        cfg.eval_games = max(0, int(args.eval_games))

    openings = Path(args.openings) if args.openings else PROJECT_ROOT / "openings.txt"
    if not openings.is_file():
        openings = None

    orchestrator = Orchestrator(
        cfg,
        args.run_dir,
        generations=args.generations,
        steps=args.steps,
        eval_games=cfg.eval_games,
        dashboard=args.dashboard,
        resume=args.resume,
        openings=openings,
    )
    return orchestrator.run()


if __name__ == "__main__":
    raise SystemExit(main())
