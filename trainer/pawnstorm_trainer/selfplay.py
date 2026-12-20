"""Self-play and match orchestration: drives the Rust engine binary.

The Rust engine does the heavy lifting (parallel games, search, record
writing); this module launches it, parses its summary output, and records
results for the dashboard / gating logic.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import TrainerConfig
from . import metrics

ROOT = Path(__file__).resolve().parents[2]

_SELFPLAY_RE = re.compile(
    r"selfplay:\s*(\d+)\s*games\s*\((\d+)W\s*(\d+)B\s*(\d+)D\),\s*(\d+)\s*positions\s*in\s*([\d.]+)s\s*=\s*([\d.]+)\s*games/s,\s*(\d+)\s*pos/s"
)
_ARENA_RE = re.compile(r"arena_json\s*(\{.*\})")


def engine_exe(prefer_release: bool = True) -> Path:
    """Locate the built engine binary (release first, then debug)."""
    name = "pawnstorm.exe" if platform.system() == "Windows" else "pawnstorm"
    profiles = ["release", "debug"] if prefer_release else ["debug", "release"]
    for profile in profiles:
        candidate = ROOT / "target" / profile / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Pawnstorm engine not built under {ROOT / 'target'}; run `cargo build --release` first"
    )


@dataclass
class SelfPlayResult:
    games: int = 0
    positions: int = 0
    white_wins: int = 0
    black_wins: int = 0
    draws: int = 0
    elapsed_s: float = 0.0
    games_per_sec: float = 0.0
    positions_per_sec: float = 0.0
    shard_dir: str = ""
    shards: list[str] = field(default_factory=list)


@dataclass
class MatchResult:
    games: int = 0
    a_wins: int = 0
    b_wins: int = 0
    draws: int = 0
    score: float = 0.5
    elo: float = 0.0
    elo_err: float = 0.0

    @property
    def score_pct(self) -> float:
        return 100.0 * self.score


def parse_selfplay_output(text: str) -> SelfPlayResult:
    m = _SELFPLAY_RE.search(text)
    if not m:
        raise ValueError(f"could not parse self-play output:\n{text[-2000:]}")
    games, w, b, d, positions, elapsed, gps, pps = m.groups()
    return SelfPlayResult(
        games=int(games),
        positions=int(positions),
        white_wins=int(w),
        black_wins=int(b),
        draws=int(d),
        elapsed_s=float(elapsed),
        games_per_sec=float(gps),
        positions_per_sec=float(pps),
    )


def parse_arena_output(text: str) -> MatchResult:
    m = _ARENA_RE.search(text)
    if not m:
        raise ValueError(f"could not parse arena output:\n{text[-2000:]}")
    obj = json.loads(m.group(1))
    return MatchResult(
        games=obj["games"],
        a_wins=obj["a_wins"],
        b_wins=obj["b_wins"],
        draws=obj["draws"],
        score=obj["score"],
        elo=obj["elo"],
        elo_err=obj["elo_err"],
    )


def _log_run(run_dir: Path | None, name: str, text: str) -> None:
    if run_dir is None:
        return
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / name).write_text(text, encoding="utf-8")


def _search_args(cfg: TrainerConfig, depth: int | None = None) -> list[str]:
    d = cfg.search_depth if depth is None else depth
    if d > 0:
        return ["--depth", str(d)]
    return ["--nodes", str(max(1, cfg.nodes_per_move))]


def run_selfplay(
    cfg: TrainerConfig,
    generation: int,
    run_dir: str | Path,
    weights: str | Path | None = None,
    openings: str | Path | None = None,
    games: int | None = None,
    engine: Path | None = None,
) -> SelfPlayResult:
    """Generates self-play games for one generation, writing PSR1 shards."""
    exe = engine or engine_exe()
    run_dir = Path(run_dir)
    shard_dir = run_dir / "selfplay" / f"gen{generation:03d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    prefix = shard_dir / "games"

    cmd = [
        str(exe),
        "selfplay",
        "--games", str(cfg.games_per_gen if games is None else games),
        "--workers", str(cfg.selfplay_workers),
        "--hash", str(cfg.hash_mb),
        "--max-ply", str(cfg.max_plies),
        "--seed", str(cfg.seed + generation * 7919),
        "--out", str(prefix) + ".bin",
        *_search_args(cfg),
    ]
    if weights is not None:
        cmd += ["--weights", str(weights)]
    if openings is not None:
        cmd += ["--openings", str(openings)]

    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    output = (proc.stdout or "") + (proc.stderr or "")
    _log_run(run_dir, f"selfplay-gen{generation:03d}.log", " ".join(cmd) + "\n\n" + output)
    if proc.returncode != 0:
        raise RuntimeError(f"self-play failed ({proc.returncode}):\n{output[-3000:]}")

    result = parse_selfplay_output(output)
    result.shard_dir = str(shard_dir)
    result.shards = sorted(str(p) for p in shard_dir.glob("*.bin"))
    result.elapsed_s = result.elapsed_s or elapsed
    return result


def run_match(
    cfg: TrainerConfig,
    gen_a: int,
    gen_b: int,
    weights_a: str | Path | None,
    weights_b: str | Path | None,
    run_dir: str | Path,
    games: int | None = None,
    depth: int | None = None,
    openings: str | Path | None = None,
    engine: Path | None = None,
) -> MatchResult:
    """Plays a match of generation A vs generation B and records the Elo."""
    exe = engine or engine_exe()
    run_dir = Path(run_dir)
    games = cfg.eval_games if games is None else games
    depth = cfg.eval_depth if depth is None else depth

    cmd = [
        str(exe),
        "arena",
        "--games", str(games),
        "--depth", str(depth),
        "--workers", str(max(1, min(cfg.selfplay_workers, games))),
        "--hash", str(cfg.hash_mb),
        "--seed", str(cfg.seed + gen_a * 104729 + gen_b),
    ]
    if weights_a is not None:
        cmd += ["--a", str(weights_a)]
    if weights_b is not None:
        cmd += ["--b", str(weights_b)]
    if openings is not None:
        cmd += ["--openings", str(openings)]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    _log_run(run_dir, f"match-g{gen_a:03d}-vs-g{gen_b:03d}.log", " ".join(cmd) + "\n\n" + output)
    if proc.returncode != 0:
        raise RuntimeError(f"match failed ({proc.returncode}):\n{output[-3000:]}")

    result = parse_arena_output(output)
    record = {
        "gen_a": gen_a,
        "gen_b": gen_b,
        "games": result.games,
        "wins": result.a_wins,
        "losses": result.b_wins,
        "draws": result.draws,
        "score": round(result.score, 4),
        "elo_diff": round(result.elo, 1),
        "elo_err": round(result.elo_err, 1),
        "time_control": f"depth{depth}",
    }
    with (run_dir / "matches.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return result


def elo_from_score(score: float) -> float:
    """Elo difference implied by a match score in (0, 1)."""
    if score <= 0.0:
        return -1000.0
    if score >= 1.0:
        return 1000.0
    return -400.0 * math.log10(1.0 / score - 1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Pawnstorm self-play or a match")
    ap.add_argument("mode", choices=["selfplay", "match"])
    ap.add_argument("--run-dir", default="runs/default")
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--gen-b", type=int, default=None, help="opponent generation for match")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--weights-b", default=None)
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--openings", default=str(ROOT / "openings.txt"))
    ap.add_argument("--config", default=None, help="TrainerConfig JSON")
    args = ap.parse_args(argv)

    cfg = TrainerConfig.load(args.config) if args.config else TrainerConfig()
    openings = args.openings if Path(args.openings).exists() else None
    if args.mode == "selfplay":
        res = run_selfplay(
            cfg, args.gen, args.run_dir, weights=args.weights,
            openings=openings, games=args.games,
        )
        print(json.dumps(asdict(res), indent=2))
    else:
        if args.gen_b is None:
            ap.error("--gen-b is required for match")
        res = run_match(
            cfg, args.gen, args.gen_b, args.weights, args.weights_b,
            args.run_dir, games=args.games, depth=args.depth, openings=openings,
        )
        print(json.dumps(asdict(res), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
