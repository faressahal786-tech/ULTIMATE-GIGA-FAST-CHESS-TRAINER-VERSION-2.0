#!/usr/bin/env python3
"""Runs Pawnstorm benchmarks and appends the measurements to
benchmarks/history.jsonl.

Usage:
    python benchmarks/run_bench.py [--debug] [--repeat N] [--quick]
                                   [--weights FILE.psw] [--selfplay-games N]
                                   [--depth D] [--compare] [--json-out FILE]
                                   [--no-history]

Every measurement is repeated (default 3 times) in fresh engine processes.
The best run is stored under the historical key name and the min/max spread
under ``spread``, so one noisy run cannot hide or fake a regression. Records
also carry the git commit, hardware info and the repeat count.

``--quick`` runs each measurement once (unless ``--repeat`` is given) for a
fast smoke check rather than a trustworthy number. ``--json-out FILE`` writes
the record to FILE as well (``-`` keeps it on stdout only); ``--no-history``
skips appending to history.jsonl, which is what you want for throwaway runs.

Old history lines lack the newer fields; ``--compare`` (alias
``--compare-last``) handles that by printing ``-`` for missing values and
deriving nps from the stored knps where possible.

Only real measurements are recorded - no estimated or fabricated numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "benchmarks" / "history.jsonl"
SELFPLAY_TMP = ROOT / "benchmarks" / "_selfplay_bench.bin"


def engine_exe(release: bool) -> Path:
    profile = "release" if release else "debug"
    exe = "pawnstorm.exe" if platform.system() == "Windows" else "pawnstorm"
    return ROOT / "target" / profile / exe


def run(cmd: list[str], timeout: int = 600, stdin_text: str | None = None) -> tuple[str, float]:
    start = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=ROOT, input=stdin_text, capture_output=True, text=True, timeout=timeout
    )
    elapsed = time.perf_counter() - start
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{out}")
    return out, elapsed


def must_match(pattern: str, text: str, what: str) -> re.Match:
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"could not parse {what}:\n{text[-2000:]}")
    return m


def parse_knps(text: str, label: str) -> float | None:
    m = re.search(rf"{label}.*?=\s*([\d.]+)\s*knps", text)
    return float(m.group(1)) if m else None


def git_info() -> dict:
    """Short commit hash and dirty flag; both are None when git fails."""
    info: dict = {"commit": None, "dirty": None}
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            info["commit"] = proc.stdout.strip()
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
        )
        if proc.returncode == 0:
            info["dirty"] = bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def hardware() -> dict:
    try:
        sys.path.insert(0, str(ROOT / "trainer"))
        from pawnstorm_trainer.hardware import detect  # type: ignore

        hw = detect()
        return {
            "cpu": hw.cpu_name,
            "physical_cores": hw.physical_cores,
            "logical_cores": hw.logical_cores,
            "ram_gb": round(hw.ram_total_bytes / 2**30, 1) if hw.ram_total_bytes else None,
            "gpu": hw.gpu_name,
            "os": platform.platform(),
        }
    except Exception:
        return {
            "cpu": platform.processor() or platform.machine(),
            "logical_cores": os.cpu_count(),
            "os": platform.platform(),
        }


def run_repeated(name: str, once, repeat: int) -> list[dict]:
    """Runs ``once`` ``repeat`` times, logging each result to stderr."""
    runs = []
    for i in range(repeat):
        result = once()
        runs.append(result)
        summary = ", ".join(f"{k}={v}" for k, v in result.items())
        print(f"[{name}] run {i + 1}/{repeat}: {summary}", file=sys.stderr, flush=True)
    return runs


def best_of(runs: list[dict], key: str, mode: str = "max"):
    values = [r[key] for r in runs if r.get(key) is not None]
    if not values:
        return None
    return max(values) if mode == "max" else min(values)


def spread_of(runs: list[dict], key: str):
    values = [r[key] for r in runs if r.get(key) is not None]
    return [min(values), max(values)] if values else None


def check_stable(runs: list[dict], key: str) -> None:
    values = sorted({r[key] for r in runs if r.get(key) is not None})
    if len(values) > 1:
        print(
            f"warning: {key} differs between repeats ({values}) - "
            "the engine is not deterministic or the build changed mid-run",
            file=sys.stderr,
        )


def perft_once(exe: Path) -> dict:
    out, elapsed = run([str(exe), "bench"])
    return {
        "perft_nodes": int(must_match(r"perft suite: (\d+) nodes", out, "perft suite nodes").group(1)),
        "perft_knps": parse_knps(out, "perft suite"),
        "perft_elapsed_s": round(elapsed, 3),
    }


def search_once(exe: Path) -> dict:
    out, elapsed = run([str(exe), "bench", "search"])
    return {
        "search_nodes": int(must_match(r"search bench: (\d+) nodes", out, "search bench nodes").group(1)),
        "search_knps": parse_knps(out, "search bench"),
        "search_elapsed_s": round(elapsed, 3),
    }


def nnue_once(exe: Path, weights: Path) -> dict:
    script = (
        f"setoption name EvalFile value {weights}\n"
        "position startpos\n"
        "go movetime 2000\n"
        "quit\n"
    )
    text, _ = run([str(exe), "uci"], timeout=120, stdin_text=script)
    nps = [int(m.group(1)) for m in re.finditer(r"nps (\d+)", text)]
    if not nps:
        raise SystemExit(f"could not parse NNUE search nps:\n{text[-2000:]}")
    return {"nnue_search_knps": round(max(nps) / 1000.0, 1)}


def cleanup_selfplay_files(tmp: Path) -> None:
    for suffix in ("", ) + tuple(f"-w{i}" for i in range(16)):
        p = Path(str(tmp).removesuffix(".bin") + suffix + ".bin")
        if p.exists():
            p.unlink()


def selfplay_once(exe: Path, games: int, depth: int) -> dict:
    try:
        out, elapsed = run(
            [
                str(exe), "selfplay",
                "--games", str(games),
                "--depth", str(depth),
                "--workers", "1",
                "--hash", "32",
                "--out", str(SELFPLAY_TMP),
            ],
            timeout=3600,
        )
    finally:
        cleanup_selfplay_files(SELFPLAY_TMP)
    m = re.search(r"([\d.]+) games/s, (\d+) pos/s", out)
    if not m:
        raise SystemExit(f"could not parse selfplay stats:\n{out[-2000:]}")
    return {
        "selfplay_games_per_sec": float(m.group(1)),
        "selfplay_positions_per_sec": int(m.group(2)),
        "selfplay_elapsed_s": round(elapsed, 3),
    }


def history_entries() -> list[dict]:
    """All parseable history lines, oldest first. Malformed lines are skipped."""
    if not HISTORY.exists():
        return []
    entries = []
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


COMPARE_METRICS = [
    ("perft_nodes", "int"),
    ("perft_knps", "float"),
    ("perft_nps", "int"),
    ("search_nodes", "int"),
    ("search_knps", "float"),
    ("search_nps", "int"),
    ("nnue_search_knps", "float"),
    ("nnue_search_nps", "int"),
    ("selfplay_games_per_sec", "float"),
    ("selfplay_positions_per_sec", "int"),
]

# Metrics that older records may not have stored directly; derive them from
# the stored value so old history lines still line up in the comparison table.
DERIVED_METRICS = {
    "perft_nps": ("perft_knps", 1000.0),
    "search_nps": ("search_knps", 1000.0),
    "nnue_search_nps": ("nnue_search_knps", 1000.0),
}


def metric_value(entry: dict, key: str):
    value = entry.get(key)
    if value is not None:
        return value
    source = DERIVED_METRICS.get(key)
    if source is not None and entry.get(source[0]) is not None:
        return entry[source[0]] * source[1]
    return None


def fmt_value(value, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "int":
        return f"{int(value):,}"
    f = float(value)
    s = f"{f:,.2f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def print_compare(previous: dict, current: dict) -> None:
    print()
    print("comparison with previous history entry:")
    for label, entry in (("previous", previous), ("current ", current)):
        print(
            f"  {label}: {entry.get('iso', '?')}  profile={entry.get('profile', '?')}"
            f"  commit={entry.get('commit') or '?'}  repeat={entry.get('repeat', 1)}"
        )
    header = f"{'metric':<28} {'previous':>15} {'new':>15} {'change':>10}"
    print(header)
    print("-" * len(header))
    for key, kind in COMPARE_METRICS:
        old = metric_value(previous, key)
        new = metric_value(current, key)
        if old is None and new is None:
            continue
        if old is not None and new is not None and old != 0:
            change = f"{(new - old) / old * 100:+.1f}%"
        else:
            change = "-"
        print(
            f"{key:<28} {fmt_value(old, kind):>15} {fmt_value(new, kind):>15} {change:>10}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true", help="use debug build")
    ap.add_argument("--repeat", type=int, default=None,
                    help="runs per measurement; best value and min/max spread are recorded "
                         "(default 3, or 1 with --quick)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke-check mode: one run per measurement unless --repeat is given")
    ap.add_argument("--selfplay-games", type=int, default=0,
                    help="also measure self-play throughput with N games per repeat")
    ap.add_argument("--depth", type=int, default=7, help="self-play depth")
    ap.add_argument("--weights", default=None,
                    help="NNUE .psw file: also measure UCI search nps with NNUE eval")
    ap.add_argument("--compare", "--compare-last", action="store_true", dest="compare",
                    help="after measuring, print a delta table against the previous history entry")
    ap.add_argument("--json-out", default=None, metavar="FILE",
                    help="also write the record as JSON to FILE ('-' keeps it on stdout)")
    ap.add_argument("--no-history", action="store_true",
                    help="do not append the record to benchmarks/history.jsonl")
    args = ap.parse_args()
    repeat = args.repeat if args.repeat is not None else (1 if args.quick else 3)
    if repeat < 1:
        ap.error("--repeat must be >= 1")

    exe = engine_exe(release=not args.debug)
    if not exe.exists():
        raise SystemExit(f"engine not built: {exe} - run `cargo build --release` first")

    previous = None
    if args.compare:
        entries = history_entries()
        previous = entries[-1] if entries else None

    weights = None
    if args.weights:
        weights = Path(args.weights).resolve()
        if not weights.exists():
            raise SystemExit(f"weights file not found: {weights}")

    record: dict = {
        "ts": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "profile": "release" if not args.debug else "debug",
        "repeat": repeat,
        **git_info(),
        "hardware": hardware(),
        "spread": {},
    }
    if args.quick:
        record["quick"] = True

    perft_runs = run_repeated("perft", lambda: perft_once(exe), repeat)
    record["perft_nodes"] = perft_runs[0]["perft_nodes"]
    record["perft_knps"] = best_of(perft_runs, "perft_knps")
    record["perft_elapsed_s"] = best_of(perft_runs, "perft_elapsed_s", mode="min")
    record["spread"]["perft_nodes"] = spread_of(perft_runs, "perft_nodes")
    record["spread"]["perft_knps"] = spread_of(perft_runs, "perft_knps")
    check_stable(perft_runs, "perft_nodes")

    search_runs = run_repeated("search", lambda: search_once(exe), repeat)
    record["search_nodes"] = search_runs[0]["search_nodes"]
    record["search_knps"] = best_of(search_runs, "search_knps")
    record["search_elapsed_s"] = best_of(search_runs, "search_elapsed_s", mode="min")
    record["spread"]["search_nodes"] = spread_of(search_runs, "search_nodes")
    record["spread"]["search_knps"] = spread_of(search_runs, "search_knps")
    check_stable(search_runs, "search_nodes")

    if weights is not None:
        nnue_runs = run_repeated("nnue", lambda: nnue_once(exe, weights), repeat)
        record["nnue_search_knps"] = best_of(nnue_runs, "nnue_search_knps")
        record["spread"]["nnue_search_knps"] = spread_of(nnue_runs, "nnue_search_knps")
        record["nnue_weights"] = weights.name

    if args.selfplay_games > 0:
        selfplay_runs = run_repeated(
            "selfplay",
            lambda: selfplay_once(exe, args.selfplay_games, args.depth),
            repeat,
        )
        best_run = max(selfplay_runs, key=lambda r: r["selfplay_games_per_sec"])
        record["selfplay_games_per_sec"] = best_run["selfplay_games_per_sec"]
        record["selfplay_positions_per_sec"] = best_run["selfplay_positions_per_sec"]
        record["selfplay_elapsed_s"] = best_run["selfplay_elapsed_s"]
        record["spread"]["selfplay_games_per_sec"] = spread_of(selfplay_runs, "selfplay_games_per_sec")
        record["spread"]["selfplay_positions_per_sec"] = spread_of(selfplay_runs, "selfplay_positions_per_sec")

    record_text = json.dumps(record, indent=2)
    if args.json_out is None or args.json_out == "-":
        print(record_text)
    else:
        out_path = Path(args.json_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(record_text + "\n", encoding="utf-8")
        print(f"wrote {out_path}")

    if args.no_history:
        print("--no-history: record not appended to history")
    else:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"appended to {HISTORY}")

    if args.compare:
        if previous is None:
            print("no previous history entry to compare against")
        else:
            print_compare(previous, record)
    return 0


if __name__ == "__main__":
    sys.exit(main())
