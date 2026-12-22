#!/usr/bin/env python3
"""Subsystem budget profile for Pawnstorm.

Attributes time to engine subsystems by running targeted engine commands and
measuring their throughput:

    movegen   pawnstorm bench            (perft suite)
              pawnstorm perft N          (deep perft, startpos)
    search    pawnstorm bench search     (fixed depth 8, classical eval)
              pawnstorm uci go movetime  (classical eval)
              pawnstorm uci go movetime  (NNUE eval, same weights)
    eval      pawnstorm evalnnue         (FEN parse + NNUE forward pass only)
    game loop pawnstorm selfplay         (search + eval + data writing)

This is deliberately *not* a stack-sampling profiler: without dbghelp/WPR
tooling we cannot walk the engine's thread stacks, and the engine source may
not be instrumented. What we can do honestly is attribute time at command
granularity and derive a few ratios from it. The tool prints a table for
humans and the full record as JSON for machines; use ``--json-out`` to save
the record to a file.

Every phase is repeated (default 3 times) and the best run is reported with
its min/max spread, because this machine is shared and noisy.

Usage:
    python benchmarks/profile_hotspots.py [--quick] [--repeat N]
                                          [--weights FILE.psw]
                                          [--selfplay-games N] [--depth D]
                                          [--movetime-ms MS] [--perft-depth D]
                                          [--eval-positions N] [--json-out FILE]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

from run_bench import (  # noqa: E402  (import after sys.path setup)
    best_of,
    engine_exe,
    git_info,
    hardware,
    must_match,
    perft_once,
    run,
    run_repeated,
    search_once,
    selfplay_once,
    spread_of,
)

# Fixed corpus for the eval-only phase: the perft suite positions plus a
# middlegame and an endgame position, cycled to reach --eval-positions.
EVAL_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/4P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 4 10",
    "8/8/8/5k2/8/8/4K3/4R3 w - - 0 1",
]


def perft_deep_once(exe: Path, depth: int) -> dict:
    out, elapsed = run([str(exe), "perft", str(depth)], timeout=600)
    m = must_match(
        r"perft\(\d+\) = (\d+) nodes in [\d.]+s = ([\d.]+) knps", out, "perft"
    )
    return {
        "nodes": int(m.group(1)),
        "knps": float(m.group(2)),
        "elapsed_s": round(elapsed, 3),
    }


def uci_search_once(exe: Path, weights: Path | None, movetime_ms: int, hash_mb: int = 64) -> dict:
    lines = [f"setoption name Hash value {hash_mb}"]
    if weights is not None:
        lines.append(f"setoption name EvalFile value {weights}")
    lines += ["position startpos", f"go movetime {movetime_ms}", "quit"]
    timeout = int(movetime_ms / 1000 * 4) + 60
    text, elapsed = run(
        [str(exe), "uci"], timeout=timeout, stdin_text="\n".join(lines) + "\n"
    )
    matches = re.findall(r"nodes (\d+) nps (\d+)", text)
    if not matches:
        raise SystemExit(f"could not parse UCI search output:\n{text[-2000:]}")
    nodes, nps = (int(v) for v in matches[-1])
    return {
        "nodes": nodes,
        "nps": nps,
        "knps": round(nps / 1000.0, 1),
        "elapsed_s": round(elapsed, 3),
    }


def run_evalnnue(exe: Path, weights: Path, stdin_text: str, timeout: int) -> float:
    """Runs evalnnue with stdout discarded; returns elapsed seconds.

    evalnnue prints one integer per FEN. Capturing (or piping) hundreds of
    thousands of lines would measure I/O as much as evaluation, so the
    output goes to the null device - the formatting cost stays, the pipe
    does not.
    """
    start = time.perf_counter()
    proc = subprocess.run(
        [str(exe), "evalnnue", str(weights)],
        cwd=ROOT,
        input=stdin_text,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise SystemExit(f"evalnnue failed ({proc.returncode}): {proc.stderr}")
    return elapsed


def eval_startup_once(exe: Path, weights: Path) -> dict:
    # Process spawn + weight loading, measured with no FENs on stdin.
    return {"startup_s": round(run_evalnnue(exe, weights, "", timeout=120), 4)}


def eval_once(exe: Path, weights: Path, positions: int) -> dict:
    text = "".join(EVAL_FENS[i % len(EVAL_FENS)] + "\n" for i in range(positions))
    elapsed = run_evalnnue(exe, weights, text, timeout=300)
    return {"evals": positions, "elapsed_s": round(elapsed, 4)}


def summarize(runs: list[dict], keys: list[tuple[str, str]]) -> dict:
    """Best value per key (``mode`` is max or min) plus the min/max spread."""
    entry: dict = {"repeat": len(runs), "spread": {}}
    for key, mode in keys:
        entry[key] = best_of(runs, key, mode=mode)
        entry["spread"][key] = spread_of(runs, key)
    return entry


def fmt_num(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return f"{value:,}"
    f = float(value)
    text = f"{f:,.2f}" if abs(f) < 1000 else f"{f:,.0f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="Pawnstorm subsystem budget profile")
    ap.add_argument("--repeat", type=int, default=None,
                    help="runs per phase (default 3, or 1 with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="one run per phase (smoke check, not a trustworthy number)")
    ap.add_argument("--weights", default=None,
                    help="NNUE .psw file (default: data/random.psw when it exists)")
    ap.add_argument("--selfplay-games", type=int, default=2,
                    help="games per self-play repeat (default 2)")
    ap.add_argument("--depth", type=int, default=5, help="self-play depth (default 5)")
    ap.add_argument("--movetime-ms", type=int, default=1500,
                    help="UCI search time per repeat (default 1500)")
    ap.add_argument("--perft-depth", type=int, default=6,
                    help="depth for the deep startpos perft (default 6)")
    ap.add_argument("--eval-positions", type=int, default=300_000,
                    help="FENs fed to evalnnue per repeat (default 300000)")
    ap.add_argument("--json-out", default=None, metavar="FILE",
                    help="write the profile record as JSON to FILE")
    args = ap.parse_args()

    repeat = args.repeat if args.repeat is not None else (1 if args.quick else 3)
    if repeat < 1:
        ap.error("--repeat must be >= 1")

    exe = engine_exe(release=True)
    if not exe.exists():
        raise SystemExit(f"engine not built: {exe} - run `cargo build --release` first")

    weights = Path(args.weights).resolve() if args.weights else ROOT / "data" / "random.psw"
    if not weights.exists():
        print(f"warning: NNUE weights not found ({weights}); skipping eval/NNUE phases",
              file=sys.stderr)
        weights = None

    record: dict = {
        "ts": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "kind": "profile",
        "profile": "release",
        "repeat": repeat,
        **git_info(),
        "hardware": hardware(),
        "config": {
            "weights": weights.name if weights else None,
            "movetime_ms": args.movetime_ms,
            "perft_depth": args.perft_depth,
            "selfplay_games": args.selfplay_games,
            "selfplay_depth": args.depth,
            "eval_positions": args.eval_positions,
        },
        "phases": {},
        "derived": {},
    }
    phases = record["phases"]

    # Move generation -----------------------------------------------------
    runs = run_repeated("movegen/perft-suite", lambda: perft_once(exe), repeat)
    phases["movegen_perft_suite"] = {
        "nodes": runs[0]["perft_nodes"],
        "knps": best_of(runs, "perft_knps"),
        "elapsed_s": best_of(runs, "perft_elapsed_s", mode="min"),
        "spread": {"knps": spread_of(runs, "perft_knps")},
    }

    runs = run_repeated(
        "movegen/perft-deep", lambda: perft_deep_once(exe, args.perft_depth), repeat
    )
    phases["movegen_perft_deep"] = {
        "depth": args.perft_depth,
        "nodes": runs[0]["nodes"],
        **summarize(runs, [("knps", "max"), ("elapsed_s", "min")]),
    }

    # Search ---------------------------------------------------------------
    runs = run_repeated("search/bench", lambda: search_once(exe), repeat)
    phases["search_bench"] = {
        "nodes": runs[0]["search_nodes"],
        "knps": best_of(runs, "search_knps"),
        "elapsed_s": best_of(runs, "search_elapsed_s", mode="min"),
        "spread": {"knps": spread_of(runs, "search_knps")},
    }

    runs = run_repeated(
        "search/uci-classical", lambda: uci_search_once(exe, None, args.movetime_ms), repeat
    )
    phases["search_uci_classical"] = summarize(
        runs, [("nps", "max"), ("knps", "max"), ("elapsed_s", "min")]
    )
    phases["search_uci_classical"]["nodes"] = max(runs, key=lambda r: r["nps"])["nodes"]

    if weights is not None:
        runs = run_repeated(
            "search/uci-nnue",
            lambda: uci_search_once(exe, weights, args.movetime_ms),
            repeat,
        )
        phases["search_uci_nnue"] = summarize(
            runs, [("nps", "max"), ("knps", "max"), ("elapsed_s", "min")]
        )
        phases["search_uci_nnue"]["nodes"] = max(runs, key=lambda r: r["nps"])["nodes"]

    # NNUE evaluation only -------------------------------------------------
    if weights is not None:
        startup_runs = run_repeated(
            "eval/startup", lambda: eval_startup_once(exe, weights), repeat
        )
        eval_runs = run_repeated(
            "eval/nnue", lambda: eval_once(exe, weights, args.eval_positions), repeat
        )
        startup_s = best_of(startup_runs, "startup_s", mode="min")
        eval_elapsed = best_of(eval_runs, "elapsed_s", mode="min")
        adjusted = max(eval_elapsed - startup_s, 1e-6)
        phases["eval_nnue"] = {
            "repeat": repeat,
            "evals": args.eval_positions,
            "elapsed_s": eval_elapsed,
            "startup_s": startup_s,
            "evals_per_sec": round(args.eval_positions / adjusted),
            "spread": {"elapsed_s": spread_of(eval_runs, "elapsed_s")},
        }

    # Self-play game loop --------------------------------------------------
    runs = run_repeated(
        "selfplay",
        lambda: selfplay_once(exe, args.selfplay_games, args.depth),
        repeat,
    )
    best_run = max(runs, key=lambda r: r["selfplay_games_per_sec"])
    phases["selfplay"] = {
        "repeat": repeat,
        "games": args.selfplay_games,
        "depth": args.depth,
        "games_per_sec": best_run["selfplay_games_per_sec"],
        "positions_per_sec": best_run["selfplay_positions_per_sec"],
        "elapsed_s": best_run["selfplay_elapsed_s"],
        "spread": {
            "games_per_sec": spread_of(runs, "selfplay_games_per_sec"),
            "positions_per_sec": spread_of(runs, "selfplay_positions_per_sec"),
        },
    }

    # Derived attribution ----------------------------------------------
    derived = record["derived"]
    classical_nps = phases["search_uci_classical"].get("nps")
    nnue_nps = phases.get("search_uci_nnue", {}).get("nps")
    eval_rate = phases.get("eval_nnue", {}).get("evals_per_sec")
    if classical_nps and nnue_nps:
        derived["nnue_search_nps_pct_of_classical"] = round(nnue_nps / classical_nps * 100, 1)
    if nnue_nps and eval_rate:
        # How many search nodes one NNUE evaluation is worth at current
        # rates. >1 means a search that evaluated every node would be
        # eval-bound; the real search evaluates far fewer nodes.
        derived["search_nodes_per_nnue_eval"] = round(nnue_nps / eval_rate, 2)

    # Human-readable table ----------------------------------------------
    rows: list[tuple[str, str, object, list | None]] = []

    def add(phase: str, metric: str, entry: dict, key: str) -> None:
        rows.append((phase, metric, entry.get(key), entry.get("spread", {}).get(key)))

    add("movegen/perft-suite", "knps", phases["movegen_perft_suite"], "knps")
    add("movegen/perft-deep", "knps", phases["movegen_perft_deep"], "knps")
    add("search/bench-d8", "knps", phases["search_bench"], "knps")
    add("search/uci-classical", "nps", phases["search_uci_classical"], "nps")
    if "search_uci_nnue" in phases:
        add("search/uci-nnue", "nps", phases["search_uci_nnue"], "nps")
    if "eval_nnue" in phases:
        add("eval/nnue", "evals/s", phases["eval_nnue"], "evals_per_sec")
    add("selfplay", "games/s", phases["selfplay"], "games_per_sec")
    add("selfplay", "pos/s", phases["selfplay"], "positions_per_sec")

    print()
    print(f"Pawnstorm subsystem budget profile  ({record['iso']}, repeat={repeat})")
    print(f"engine: {exe}")
    print()
    header = f"{'phase':<24} {'metric':<10} {'best':>14} {'spread':>26}"
    print(header)
    print("-" * len(header))
    for phase, metric, value, spread in rows:
        spread_text = "-" if not spread else f"[{fmt_num(spread[0])}, {fmt_num(spread[1])}]"
        print(f"{phase:<24} {metric:<10} {fmt_num(value):>14} {spread_text:>26}")

    print()
    print("derived (rough, command-level attribution):")
    if "nnue_search_nps_pct_of_classical" in derived:
        print(
            f"  NNUE search nps vs classical search nps: "
            f"{derived['nnue_search_nps_pct_of_classical']}%  (lower = eval costs more)"
        )
    if "search_nodes_per_nnue_eval" in derived:
        print(
            f"  one NNUE eval is worth about             "
            f"{derived['search_nodes_per_nnue_eval']} search nodes  (nps / evals/s)"
        )
    print()
    print("note: this attributes time by subsystem via engine commands, not by")
    print("      stack sampling; it cannot point at a function inside a subsystem.")

    print()
    if args.json_out and args.json_out != "-":
        out_path = Path(args.json_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
