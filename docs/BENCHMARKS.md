# Pawnstorm benchmarking

Every number in this project is measured, never assumed. The harness is
`benchmarks/run_bench.ps1`; it appends one JSON line per run to
`benchmarks/history.jsonl` so results are comparable over time.
`scripts/bench.ps1` builds the release binary, runs the harness and prints the
comparison table.

## What is measured

| benchmark | source | metric |
|---|---|---|
| Move generation | `pawnstorm bench` (perft suite) | nodes, knps |
| Search | `pawnstorm bench search` (fixed depth 8) | nodes, knps |
| NNUE search | `run_bench.ps1 -Weights net.psw` (UCI, 2 s) | nps |
| Self-play | `pawnstorm selfplay` (`-SelfplayGames`) | games/s, positions/s |
| Training | C++ trainer `metrics.jsonl` | samples/s, losses |
| Strength | match runner (`pawnstorm arena`) | Elo ± error |

Each record also stores the timestamp, build profile, repeat count, short git
commit (and whether the tree was dirty), and hardware information (CPU,
physical cores, RAM, GPU) when they can be detected.

## Tooling

### `benchmarks/run_bench.ps1`

| parameter | meaning |
|---|---|
| `-Repeat N` | runs per measurement (default 3, or 1 with `-Quick`) |
| `-Quick` | smoke-check mode: one run per measurement |
| `-Weights FILE.psw` | also measure UCI search nps with NNUE eval |
| `-SelfplayGames N`, `-Depth D` | also measure self-play throughput (default depth 7) |
| `-Compare` | print a delta table against the previous history entry |
| `-JsonOut FILE` | also write the record to FILE |
| `-NoHistory` | do not append the record to history.jsonl (throwaway runs) |
| `-Debug` | measure the debug build instead of the release build |

```powershell
# fast smoke check, nothing recorded:
.\benchmarks\run_bench.ps1 -Quick -NoHistory

# full measurement with NNUE and self-play, JSON saved as well:
.\benchmarks\run_bench.ps1 -Repeat 5 -Weights data\random.psw `
    -SelfplayGames 4 -Depth 5 -Compare -JsonOut runs\bench.json
```

The comparison table prints `metric | previous | new | % change` for perft and
search knps, search nodes, NNUE search knps, self-play games/s and pos/s.

### `scripts/bench.ps1`

Builds the release binary and runs the harness (NNUE weights when
`data/random.psw` exists, 4 self-play games, comparison table). `-Quick` does
one repeat per measurement and `-NoBuild` reuses the existing binary:

```powershell
scripts/bench.ps1              # full run
scripts/bench.ps1 -Quick       # smoke check
scripts/bench.ps1 -NoBuild     # reuse the current binary
```

## Methodology

### Best of N, never a single run

Every measurement runs `-Repeat` times (default 3) in fresh engine
processes. The best run is recorded under the usual key (`knps`, `nps`,
`games/s`, ...); older history entries also carry the min/max spread under
`spread`:

```json
"search_knps": 1512.0,
"search_nodes": 18995655,
"spread": {"search_knps": [1388.0, 1512.0], "search_nodes": [18995655, 18995655]}
```

Why the best and not the mean: a short benchmark is dominated by
interference - other processes, CPU frequency/turbo changes, scheduler
noise. The best run is the one least disturbed, i.e. closest to the
machine's real capability. When a spread is available it shows how far the
other runs were from that ideal: a wide spread (say more than ~20%) means
the number is not trustworthy for a fine-grained comparison, no matter which
value is picked.

### Deterministic node counts vs noisy nps

At a fixed depth, `perft_nodes` and `search_nodes` are deterministic - they
should be identical across repeats. They are the primary signal:

- `perft_nodes` is validated against published perft counts. A mismatch is
  a move-generation bug, not a speed change.
- `search_nodes` at fixed depth changes only when search behavior changes
  (pruning, extensions, move ordering, transposition table, ...).

`knps`/`nps` are timing measurements and therefore noisy. Only compare them
when the node counts match: if the tree changed, a speed delta says nothing
about the engine being faster or slower. Even with equal node counts,
compare nps only within the same machine and session, and prefer relative
deltas over absolute values.

### Contention caveat

Several agents, builds and benchmarks may run on this machine at the same
time. Under that load nps can swing by 2-3x between runs. Best-of-N helps
but cannot remove the bias. When the spread is wide, re-run
later; when comparing two commits, compare runs taken under similar load
(same session, same hardware, same profile) and treat node counts as the
hard evidence.

### How to compare

```powershell
# full run with NNUE + self-play and a delta table:
scripts/bench.ps1

# or directly:
.\benchmarks\run_bench.ps1 -Repeat 5 -Weights data\random.psw -SelfplayGames 4 -Compare
```

`-Compare` appends the new record and prints a table of
`metric | previous | new | % change` against the previous history line,
including the previous entry's timestamp, profile and commit. Metrics that
either entry lacks are skipped.

## Baseline (2026-12-22)

Recorded with the benchmark harness (the record in `history.jsonl` predates
the PowerShell port; the equivalent command today is):

```powershell
.\benchmarks\run_bench.ps1 -Weights data\random.psw -SelfplayGames 4 -Depth 5 -Repeat 3
```

Release build, commit `aa747b8` (dirty tree - the 0.20 speed round was in
progress), i5-14400F, shared machine:

| metric | value | spread |
|---|---|---|
| perft suite | 16,046,250 nodes | deterministic |
| perft | 475,639 knps | 411,358 - 475,639 |
| search bench (depth 8) | 122,307 nodes | deterministic |
| search | 2,241 knps | 1,356 - 2,241 |
| NNUE search (`random.psw`) | 1,143.1 knps | 911.5 - 1,143.1 |
| self-play (4 games, depth 5) | 8.93 games/s | 6.41 - 8.93 |
| self-play | 1,478 pos/s | 1,061 - 1,478 |

This is the "before" entry for the 0.20 speed work: compare new runs against
it with `-Compare` on the same machine. Because the machine is shared with
other agents, the spreads are wide by design - use node counts as the hard
signal and nps only as a relative hint.

## Rules for repeatable measurements

- Same machine, same build profile (release), same engine binary per
  comparison. Record the git commit in the record when available.
- Warm up once, then measure; keep background load low while measuring.
- Self-play benchmarks use fixed depth, 1 worker, fixed hash, fixed seed.
- Elo comparisons use paired games from the same opening set, alternating
  colors, fixed nodes per move, and report the error bar
  (`elo_diff ± elo_err`). A change is only accepted when the lower bound of
  the error bar is above the gating threshold.
- Use `-Quick -NoHistory` for smoke checks; quick runs are one repeat and
  must not be mistaken for measurements or pollute the comparison chain.
- Never edit `history.jsonl` by hand.

## Hardware target

Windows PC: Intel i5-14400F (10 cores / 16 threads), 16 GB RAM,
NVIDIA RTX 3060 12 GB. The C++ trainer is CPU-only (built without CUDA - the
CUDA toolkit is not installed) and the Rust engine is CPU-only; a GPU build of
the trainer would require the CUDA toolkit.
