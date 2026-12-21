# Pawnstorm benchmarking

Every number in this project is measured, never assumed. The harness is
`benchmarks/run_bench.py`; it appends one JSON line per run to
`benchmarks/history.jsonl` so results are comparable over time.
`scripts/bench.ps1` builds the release binary, runs the harness and prints the
comparison table.

## What is measured

| benchmark | source | metric |
|---|---|---|
| Move generation | `pawnstorm bench` (perft suite) | nodes, knps |
| Search | `pawnstorm bench search` (fixed depth 8) | nodes, knps |
| NNUE search | `run_bench.py --weights net.psw` (UCI, 2 s) | nps |
| Self-play | `pawnstorm selfplay` (`--selfplay-games`) | games/s, positions/s |
| Training | trainer metrics.jsonl | samples/s, losses |
| Strength | match runner | Elo ± error |

Each record also stores the timestamp, build profile, repeat count, short git
commit (and whether the tree was dirty), and hardware information (CPU,
cores, RAM, GPU, OS) when they can be detected.

## Methodology

### Best of N, never a single run

Every measurement runs `--repeat` times (default 3) in fresh engine
processes. The best run is recorded under the usual key (`knps`, `nps`,
`games/s`, ...; for elapsed time the minimum) and the min/max spread under
`spread`:

```json
"search_knps": 1512.0,
"search_nodes": 18995655,
"spread": {"search_knps": [1388.0, 1512.0], "search_nodes": [18995655, 18995655]}
```

Why the best and not the mean: a short benchmark is dominated by
interference - other processes, CPU frequency/turbo changes, scheduler
noise. The best run is the one least disturbed, i.e. closest to the
machine's real capability. The spread shows how far the other runs were
from that ideal: a wide spread (say more than ~20%) means the number is not
trustworthy for a fine-grained comparison, no matter which value is picked.

### Deterministic node counts vs noisy nps

At a fixed depth, `perft_nodes` and `search_nodes` are deterministic - they
must be identical across repeats (the harness warns if they are not). They
are the primary signal:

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
time. Under that load nps can swing by 2-3x between runs. Best-of-N with the
spread helps but cannot remove the bias. When the spread is wide, re-run
later; when comparing two commits, compare runs taken under similar load
(same session, same hardware, same profile) and treat node counts as the
hard evidence.

### How to compare

```powershell
# full run with NNUE + self-play and a delta table:
scripts/bench.ps1

# or directly:
python benchmarks/run_bench.py --repeat 5 --weights data/random.psw --selfplay-games 4 --compare
```

`--compare` appends the new record and prints a table of
`metric | previous | new | % change` against the previous history line,
including the previous entry's timestamp, profile, commit and repeat count.
Old history lines may lack newer fields (`spread`, `commit`, `nnue_*`,
`selfplay_*`): the table prints `-` for missing values instead of failing.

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
