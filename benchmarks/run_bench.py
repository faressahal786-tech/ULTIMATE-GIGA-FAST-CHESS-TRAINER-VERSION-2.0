#!/usr/bin/env python3
"""Runs Pawnstorm benchmarks and appends the measurements to
benchmarks/history.jsonl.

Usage:
    python benchmarks/run_bench.py [--release/--debug] [--selfplay-games N]

Only real measurements are recorded - no estimated or fabricated numbers.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "benchmarks" / "history.jsonl"


def engine_exe(release: bool) -> Path:
    profile = "release" if release else "debug"
    exe = "pawnstorm.exe" if platform.system() == "Windows" else "pawnstorm"
    return ROOT / "target" / profile / exe


def run(cmd: list[str], timeout: int = 600) -> tuple[str, float]:
    start = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout
    )
    elapsed = time.perf_counter() - start
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{out}")
    return out, elapsed


def parse_knps(text: str, label: str) -> float | None:
    m = re.search(rf"{label}.*?=\s*([\d.]+)\s*knps", text)
    return float(m.group(1)) if m else None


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
        }
    except Exception:
        return {"cpu": platform.processor(), "os": platform.platform()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true", help="use debug build")
    ap.add_argument("--selfplay-games", type=int, default=0,
                    help="also measure self-play throughput with N games")
    ap.add_argument("--depth", type=int, default=7, help="self-play depth")
    ap.add_argument("--weights", default=None,
                    help="NNUE .psw file: also measure UCI search nps with NNUE eval")
    args = ap.parse_args()

    exe = engine_exe(release=not args.debug)
    if not exe.exists():
        raise SystemExit(f"engine not built: {exe} - run `cargo build --release` first")

    record: dict = {
        "ts": time.time(),
        "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "profile": "release" if not args.debug else "debug",
        "hardware": hardware(),
    }

    out, elapsed = run([str(exe), "bench"])
    record["perft_nodes"] = int(re.search(r"perft suite: (\d+) nodes", out).group(1))
    record["perft_knps"] = parse_knps(out, "perft suite")
    record["perft_elapsed_s"] = round(elapsed, 3)

    out, elapsed = run([str(exe), "bench", "search"])
    record["search_nodes"] = int(re.search(r"search bench: (\d+) nodes", out).group(1))
    record["search_knps"] = parse_knps(out, "search bench")
    record["search_elapsed_s"] = round(elapsed, 3)

    if args.weights:
        weights = Path(args.weights).resolve()
        if not weights.exists():
            raise SystemExit(f"weights file not found: {weights}")
        script = (
            f"setoption name EvalFile value {weights}\n"
            "position startpos\n"
            "go movetime 2000\n"
            "quit\n"
        )
        proc = subprocess.run(
            [str(exe), "uci"], input=script, cwd=ROOT,
            capture_output=True, text=True, timeout=120,
        )
        text = proc.stdout + proc.stderr
        nps = [int(m.group(1)) for m in re.finditer(r"nps (\d+)", text)]
        if not nps:
            raise SystemExit(f"could not parse NNUE search nps:\n{text[-2000:]}")
        record["nnue_search_knps"] = round(max(nps) / 1000.0, 1)
        record["nnue_weights"] = weights.name

    if args.selfplay_games > 0:
        tmp = ROOT / "benchmarks" / "_selfplay_bench.bin"
        out, elapsed = run(
            [
                str(exe), "selfplay",
                "--games", str(args.selfplay_games),
                "--depth", str(args.depth),
                "--workers", "1",
                "--hash", "32",
                "--out", str(tmp),
            ],
            timeout=3600,
        )
        for suffix in ("", ) + tuple(f"-w{i}" for i in range(16)):
            p = Path(str(tmp).removesuffix(".bin") + suffix + ".bin")
            if p.exists():
                p.unlink()
        m = re.search(r"([\d.]+) games/s, (\d+) pos/s", out)
        if m:
            record["selfplay_games_per_sec"] = float(m.group(1))
            record["selfplay_positions_per_sec"] = int(m.group(2))
        record["selfplay_elapsed_s"] = round(elapsed, 3)

    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2))
    print(f"appended to {HISTORY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
