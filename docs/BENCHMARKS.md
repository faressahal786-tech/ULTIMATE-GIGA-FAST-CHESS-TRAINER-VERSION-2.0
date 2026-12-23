# Pawnstorm benchmarking

Every number in this project is measured, never assumed. The harness is
`benchmarks/run_bench.py`; it appends one JSON line per run to
`benchmarks/history.jsonl` so results are comparable over time.
`benchmarks/profile_hotspots.py` attributes time to subsystems,
`benchmarks/gpu_bench.py` measures trainer step throughput on CPU and CUDA
(see [GPU training](#gpu-training-2026-12-23)), and `scripts/bench.ps1`
builds the release binary, runs the harness and prints the comparison table.

## What is measured

| benchmark | source | metric |
|---|---|---|
| Move generation | `pawnstorm bench` (perft suite) | nodes, knps |
| Search | `pawnstorm bench search` (fixed depth 8) | nodes, knps |
| NNUE search | `run_bench.py --weights net.psw` (UCI, 2 s) | nps |
| Self-play | `pawnstorm selfplay` (`--selfplay-games`) | games/s, positions/s |
| Subsystem budget | `profile_hotspots.py` | knps, nps, evals/s, games/s |
| Training | trainer metrics.jsonl, `gpu_bench.py` | samples/s, losses |
| Strength | match runner | Elo ± error |

Each record also stores the timestamp, build profile, repeat count, short git
commit (and whether the tree was dirty), and hardware information (CPU,
cores, RAM, GPU, OS) when they can be detected.

## Tooling

### `benchmarks/run_bench.py`

| flag | meaning |
|---|---|
| `--repeat N` | runs per measurement (default 3, or 1 with `--quick`) |
| `--quick` | smoke-check mode: one run per measurement unless `--repeat` is given |
| `--weights FILE.psw` | also measure UCI search nps with NNUE eval |
| `--selfplay-games N`, `--depth D` | also measure self-play throughput |
| `--compare`, `--compare-last` | print a delta table against the previous history entry |
| `--json-out FILE` | also write the record to FILE (`-` keeps it on stdout) |
| `--no-history` | do not append the record to history.jsonl (throwaway runs) |
| `--debug` | measure the debug build instead of the release build |

```powershell
# fast smoke check, nothing recorded:
python benchmarks/run_bench.py --quick --no-history

# full measurement with NNUE and self-play, JSON saved as well:
python benchmarks/run_bench.py --repeat 5 --weights data/random.psw `
    --selfplay-games 4 --depth 5 --compare --json-out runs\bench.json
```

The comparison table prints `metric | previous | new | % change` for node
counts, knps, nps, games/s and pos/s. Records that only stored knps get
their nps row derived (knps x 1000) instead of showing `-`.

### `benchmarks/profile_hotspots.py`

Subsystem budget profile built from targeted engine commands:

| phase | command | metric |
|---|---|---|
| movegen (suite) | `pawnstorm bench` | knps |
| movegen (deep) | `pawnstorm perft 6` | knps |
| search (fixed depth) | `pawnstorm bench search` | knps |
| search (UCI, classical) | `uci` + `go movetime` | nps |
| search (UCI, NNUE) | `uci` + `EvalFile` + `go movetime` | nps |
| NNUE eval only | `pawnstorm evalnnue` over a fixed FEN corpus | evals/s |
| game loop | `pawnstorm selfplay` | games/s, pos/s |

```powershell
python benchmarks/profile_hotspots.py --quick          # ~10 s
python benchmarks/profile_hotspots.py --json-out runs\profile.json
```

It prints a table for humans and the full record as JSON, with best-of-N
values and spreads. Two derived ratios make the budget readable:
`NNUE search nps vs classical search nps` (how much eval costs the search)
and `one NNUE eval is worth about N search nodes` (nps / evals/s).

**Limitations.** This is a *budget* profile, not a sampling profiler: it
attributes time to subsystems by running engine commands, not by walking
thread stacks (that needs dbghelp/WPR tooling that is not available here,
and the engine is not instrumented). It can say "eval costs this much per
position" or "NNUE search reaches 30% of classical nps"; it cannot say which
function inside NNUE or movegen is hot. Additional caveats:

- eval-only numbers include FEN parsing and a full NNUE refresh per position,
  and exclude process startup/weight loading (measured separately and
  subtracted);
- UCI nps comes from the engine's own cumulative counters on the last info
  line, so it is an average over the whole search, not a peak;
- the two derived ratios compare different workloads (fixed time vs fixed
  corpus) and are rough by construction - treat them as order-of-magnitude
  hints, not precise shares.

### `scripts/bench.ps1`

Builds the release binary, runs the harness with NNUE and 4 self-play games
when `data/random.psw` exists, and prints the comparison. `-Quick` does one
repeat per measurement, `-Profile` runs the budget profile instead,
`-NoBuild` reuses the existing binary, and extra arguments are forwarded to
the python tool:

```powershell
scripts/bench.ps1                       # full run
scripts/bench.ps1 -Profile              # subsystem budget profile
scripts/bench.ps1 -Quick --no-history   # smoke check, not recorded
```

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

`--compare` (alias `--compare-last`) appends the new record and prints a
table of `metric | previous | new | % change` against the previous history
line, including the previous entry's timestamp, profile, commit and repeat
count. Old history lines may lack newer fields (`spread`, `commit`,
`nnue_*`, `selfplay_*`): the table prints `-` for missing values instead of
failing, and nps rows are derived from stored knps when necessary.

## Baseline (2026-12-22)

Recorded with:

```powershell
python benchmarks/run_bench.py --weights data/random.psw --selfplay-games 4 --depth 5 --repeat 3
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
it with `--compare` on the same machine. Because the machine is shared with
other agents, the spreads are wide by design - use node counts as the hard
signal and nps only as a relative hint.

## GPU training (2026-12-23)

Trainer step throughput on CPU vs CUDA, measured with
`benchmarks/gpu_bench.py` and recorded in `benchmarks/gpu_history.jsonl`
(one JSON line per device/batch/AMP configuration, with every repeat):

```powershell
python benchmarks/gpu_bench.py                     # cpu + cuda, batch 64/256/1024, AMP off/on
python benchmarks/gpu_bench.py --devices cuda --batch-sizes 256 --no-history
```

The harness builds the real training stack - `TrainConfig`, `PawnstormNet`,
the fused AdamW optimizer and the same loss/backward/clip/step sequence as
`pawnstorm_trainer.train.train` - and feeds it batches from the real PSR1
shards in `data/` (5,960 records, 21 files; the trainer's synthetic generator
is used when no shard directory exists). For every configuration it runs 5
warmup steps, then times 30 steps, three times, and reports the **median**;
the full spread stays in the history file. `samples/s` is positions per
second (batch size / step time); the per-step host-to-device copy is
included, data loading is not (batches are prepared before timing).

Hardware: Intel i5-14400F, 16 GB RAM, NVIDIA RTX 3060 12 GB, Windows,
torch 2.11.0+cu128 (CUDA 12.8). CPU rows use the trainer default of 4
intra-op threads. The machine is shared, so this table is the second run of
the day - the first was much noisier and is only used for the caveat below:

| device | batch | AMP | samples/s (median) | spread | ms/step | VRAM (MiB) | speedup |
|---|---|---:|---:|---|---:|---:|---:|
| CPU | 64 | off | 2,020 | 1,626 - 2,048 | 31.7 | - | - |
| CPU | 256 | off | 5,006 | 4,991 - 5,214 | 51.1 | - | - |
| CPU | 1024 | off | 10,674 | 9,842 - 10,803 | 95.9 | - | - |
| CUDA | 64 | off | 8,442 | 8,266 - 9,801 | 7.6 | 202 | 4.2x |
| CUDA | 256 | off | 33,513 | 29,766 - 34,610 | 7.6 | 225 | 6.7x |
| CUDA | 1024 | off | 119,605 | 117,112 - 152,356 | 8.6 | 301 | 11.2x |
| CUDA | 64 | on | 8,354 | 7,233 - 8,360 | 7.7 | 201 | 4.1x |
| CUDA | 256 | on | 31,690 | 30,588 - 34,117 | 8.1 | 223 | 6.3x |
| CUDA | 1024 | on | 127,468 | 120,358 - 127,582 | 8.0 | 293 | 11.9x |

Speedup is the CUDA median divided by the CPU median at the same batch size.
VRAM is `torch.cuda.max_memory_allocated` (peak) over the measured steps:
model weights, gradients, AdamW state and activations.

Reading it:

- CUDA is ~4x faster at batch 64 and ~11-12x at batch 1024. The AdamW update
  over the 11.5M-parameter feature transformer is a fixed per-step cost
  (~8 ms on the GPU regardless of batch), so small batches barely amortize
  it while large ones pay off.
- AMP (`--amp`: autocast + `GradScaler`) is within the spread of fp32 at
  these batch sizes and saves only a few MiB of VRAM: this model is
  dominated by the embedding update and the optimizer, not by dense
  matmuls. The CPU path ignores `--amp` and runs fp32.
- Peak VRAM stays around 200-300 MiB at batch 1024, far below the card's
  12 GB.

Caveats, in addition to the contention rules below: the machine is shared
(the first run of the day was much noisier - one CUDA row's repeats ranged
from 31.9k to 108.1k samples/s, median 86.1k, against 127.5k here - so only
the steadier second run is tabulated above); runs are short (30 measured
steps); and the first iterations (CUDA context, AdamW state allocation,
kernel autotuning, clock ramp-up) are excluded by the warmup. Treat the
speedup ratios as order-of-magnitude hints; the raw repeats are in
`gpu_history.jsonl`.

## Rules for repeatable measurements

- Same machine, same build profile (`--release`), same engine binary per
  comparison. Record the git commit in the record when available.
- Warm up once, then measure; keep background load low while measuring.
- Self-play benchmarks use fixed depth, 1 worker, fixed hash, fixed seed.
- Elo comparisons use paired games from the same opening set, alternating
  colors, fixed nodes per move, and report the error bar
  (`elo_diff ± elo_err`). A change is only accepted when the lower bound of
  the error bar is above the gating threshold.
- Use `--quick --no-history` for smoke checks; quick runs are one repeat and
  must not be mistaken for measurements or pollute the comparison chain.
- GPU runs: compare only on the same GPU with the same AMP setting and batch
  size, synchronize before timing (the harness does), and let the warmup
  absorb clock ramp-up and one-time allocations. The GPU is shared too - a
  wide repeat spread means re-run later, not a better number.
- Never edit history.jsonl (or gpu_history.jsonl) by hand.

## Hardware target

Windows PC: Intel i5-14400F (10 cores / 16 threads), 16 GB RAM,
NVIDIA RTX 3060 12 GB. The trainer's CLI and config default to the CPU;
`--device auto` opts into CUDA when available (the GUI defaults to Auto).
Measured CUDA speedups are in [GPU training](#gpu-training-2026-12-23).
