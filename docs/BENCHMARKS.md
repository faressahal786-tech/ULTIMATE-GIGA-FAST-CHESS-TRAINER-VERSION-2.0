# Pawnstorm benchmarking

Every number in this project is measured, never assumed. The harness is
`benchmarks/run_bench.py`; it appends one JSON line per run to
`benchmarks/history.jsonl` so results are comparable over time.

## What is measured

| benchmark | source | metric |
|---|---|---|
| Move generation | `pawnstorm bench` (perft suite) | nodes, knps |
| Search | `pawnstorm bench search` (fixed depth 8) | nodes, knps |
| NNUE search | `run_bench.py --weights net.psw` (UCI, 2 s) | nps |
| Self-play | `pawnstorm selfplay` (`--selfplay-games`) | games/s, positions/s |
| Training | trainer metrics.jsonl | samples/s, losses |
| Strength | match runner | Elo ± error |

## Rules for repeatable measurements

- Same machine, same build profile (`--release`), same engine binary per
  comparison. Record the git commit in the record when available.
- Warm up once, then measure; keep background load low while measuring.
- Self-play benchmarks use fixed depth, 1 worker, fixed hash, fixed seed.
- Elo comparisons use paired games from the same opening set, alternating
  colors, fixed nodes per move, and report the error bar
  (`elo_diff ± elo_err`). A change is only accepted when the lower bound of
  the error bar is above the gating threshold.
- Never edit history.jsonl by hand.

## Hardware target

Windows PC: Intel i5-14400F (10 cores / 16 threads), 16 GB RAM,
NVIDIA RTX 3060 12 GB. Training defaults to CPU in this workspace; the GPU
code path exists but is only enabled explicitly (`use_gpu=true`).
