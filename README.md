# Pawnstorm

An **original chess engine and self-play training system** built from
scratch: bitboard move generation, alpha-beta search, an NNUE-style neural
evaluation, a self-play data generator, a native C++ trainer (with the original
PyTorch trainer kept as its reference), and a live training dashboard.

No existing chess engine is used as the engine, teacher, or training
substitute - all the chess logic, evaluation and training data are our own.
The engine uses no pretrained chess weights.

## Highlights

- **Engine** (`engine/`, Rust, zero external dependencies):
  bitboard + mailbox board representation, legal move generation, zobrist
  hashing, transposition table, iterative deepening, PVS alpha-beta with
  aspiration windows, null-move pruning, LMR, futility/late-move pruning,
  quiescence search, killers/history/MVV-LVA ordering, time management,
  PV tracking, a UCI front end and an interactive terminal UI
  (`pawnstorm play`).
- **NNUE** (`engine/src/eval/`, spec in `docs/NNUE_SPEC.md`):
  HalfKA2 perspective features (45056 inputs, both perspectives, 256-wide
  feature transformer), clamped-ReLU, value head (32) and a from-to policy
  head (64 -> 4096). Incremental accumulator updates; quantized integer
  inference; weights exported from training as `.psw` files.
- **Self-play** (`engine/src/selfplay.rs`): multithreaded game generation,
  one searcher/evaluator per worker, opening lines, random opening plies,
  resign/50-move/threefold/insufficient-material adjudication, and 64-byte
  training records (`docs/DATA_FORMAT.md`).
- **Native desktop UI** (egui/eframe, in the same `pawnstorm.exe`): a real
  window with a clickable chessboard (select a piece, legal targets
  highlighted), engine info (depth/score/PV), move list, undo/hint/flip,
  depth slider and NNUE weight loading. Run the exe with no arguments (or
  `pawnstorm ui`) to open it; `run.cmd` does this on double-click.
- **Trainer** (`trainer-cpp/`, C++20, CPU only): native rewrite of the training
  system - hand-written tensors and autograd, replay buffer, AdamW, `.psw`
  quantization/export, match-based evaluation and Elo gating, orchestration
  loop and dashboard server, with no external dependencies beyond the C++
  standard library and Winsock2. The original PyTorch trainer (`trainer/`)
  stays as the reference implementation and parity oracle.
- **Dashboard** (`trainer/dashboard/`): live metrics, charts, and
  pause/resume/save/stop controls, served by the trainer's dashboard server.

## Repository layout

```
pawnstorm/
├── engine/                  Rust engine (lib + UCI/bench/selfplay binary)
│   ├── src/board/           board representation, magics, legal movegen, FEN
│   ├── src/search/          alpha-beta search, TT, ordering, time management
│   ├── src/eval/            evaluator trait, classical eval, NNUE inference
│   ├── src/gui/             native desktop UI (egui): board, engine session, game state
│   ├── src/data.rs          PSR1 training record format
│   ├── src/selfplay.rs      multithreaded self-play generation
│   └── src/uci.rs           UCI protocol
├── trainer/                 Python trainer (reference implementation)
│   ├── pawnstorm_trainer/   config, hardware, data, model, train, export,
│   │                        evaluate, gating, orchestrator, dashboard server
│   ├── dashboard/           HTML/CSS/JS dashboard
│   └── tests/               unit tests
├── trainer-cpp/             native C++20 trainer (CPU only, no dependencies)
│   ├── include/ps/          module headers (the contract)
│   ├── src/                 one .cpp per module + main.cpp (CLI)
│   └── tests/               unit/integration tests (one executable)
├── docs/                    NNUE spec, data formats, benchmarks
├── benchmarks/              benchmark harness + history
├── scripts/                 PowerShell build/bench/train/dashboard helpers
└── openings.txt             opening lines for self-play
```

## Quick start

Prerequisites: Rust (GNU toolchain on Windows, see `rust-toolchain.toml`),
Python 3 with numpy and torch (for the Python trainer and parity fixtures),
MSYS2 UCRT GCC for linking on Windows
(`.cargo/config.toml` points at the linker wrapper).

```powershell
# Build the engine
cargo build --release

# Play in the terminal (board UI: e2e4 / Nf3 / O-O, undo, hint, eval, ...)
cargo run --release -- play
cargo run --release -- play --depth 10 --weights weights.psw   # stronger / NNUE

# Native desktop UI (windowed chessboard) - same exe, no arguments:
cargo run --release
# or double-click run.cmd

# Correctness + speed
cargo test
cargo run --release -- perft 5
cargo run --release -- bench
cargo run --release -- bench search

# Generate self-play training data
cargo run --release -- selfplay --games 20 --depth 6 --workers 4 --out data/gen0.bin --openings openings.txt

# Head-to-head match between two weight files (Elo +/- error)
cargo run --release -- arena --games 100 --depth 8 --a gen0.psw --b gen1.psw --openings openings.txt

# NNUE integer evaluation of FENs on stdin (for parity/debugging)
"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" | cargo run --release -- evalnnue gen0.psw

# Full training loop (self-play -> train -> export -> evaluate -> gate), CPU by default
cd trainer
python -m pawnstorm_trainer.config --detect            # hardware + recommended settings
python -m pawnstorm_trainer.orchestrator --run-dir ..\runs\default --generations 3 --steps 200
python -m pawnstorm_trainer.dashboard_server --run-dir ..\runs\default --port 8000
```

The C++ trainer is built separately (CPU only, no PyTorch):

```powershell
# build + run its test suite
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Test

# optimized build
powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Release

# CLI
trainer-cpp\build\ps-trainer.exe --help
```

See [CPU or GPU training](#cpu-or-gpu-training) below for device selection
and the measured CPU-vs-CUDA speedups.

## CPU or GPU training

The Python trainer runs on the CPU or on an NVIDIA GPU through CUDA:

```powershell
# from trainer/ (the pawnstorm_trainer package lives there)
# one training run - auto uses CUDA when available, cpu/cuda force a device
python -m pawnstorm_trainer.train --device auto --steps 200 --out-dir runs\train
python -m pawnstorm_trainer.train --device cuda --amp --batch-size 1024

# full loop (self-play -> train -> export -> gate), optionally with AMP
python -m pawnstorm_trainer.orchestrator --run-dir ..\runs\default --generations 3 --device cuda --amp

# dashboard for a run
python -m pawnstorm_trainer.dashboard_server --run-dir ..\runs\default --port 8000
```

`--device` accepts `auto` (CUDA when `torch.cuda.is_available()`, else the
CPU), `cpu`, `cuda` (alias `gpu`); an explicit CUDA request that cannot be
honoured warns and falls back to the CPU. `--amp` enables mixed precision
(autocast + GradScaler) on CUDA only and is ignored on the CPU. The
orchestrator takes the same `--device`/`--amp` flags (the device choice
affects training only - self-play and evaluation keep running the Rust
engine on the CPU), and the GUI Train tab has an Auto / CPU / GPU (CUDA)
selector.

Where GPU training is supported:

| component | device | notes |
|---|---|---|
| Python trainer (`trainer/`, PyTorch) | CPU or CUDA | `--device`, `--amp`; CUDA 12.8 via torch 2.11 |
| C++ trainer (`trainer-cpp/`) | CPU only | no CUDA code path - the CUDA toolkit is not installed |
| Rust engine (`engine/`) | CPU only | search, self-play and NNUE inference |

Measured on this machine (RTX 3060): CUDA trains 4.2x faster than the CPU at
batch 64, 6.7x at batch 256 and 11.2x at batch 1024 (median samples/s, AMP
off; AMP is within the spread at these sizes). The full table and caveats
are in `docs/BENCHMARKS.md`.

## C++ trainer

`trainer-cpp/` is the native C++20 rewrite of the training system: CPU only,
no PyTorch, and no external dependencies beyond the C++ standard library and
Winsock2 for the dashboard. It contains the PSR1/HalfKA2 data pipeline, the
float NNUE and a hand-written tensor/autograd stack, AdamW, `.psw`
quantization/export, Elo gating, the orchestrator loop and an HTTP dashboard
server.

```powershell
# bootstrap a run directory (gen000 checkpoint + .psw + state/control)
trainer-cpp\build\ps-trainer.exe init --run-dir runs\cpp

# the loop on a fresh run directory (self-play -> train -> export -> evaluate
# -> gate), dashboard on :8000; needs the Rust engine: cargo build --release
trainer-cpp\build\ps-trainer.exe loop --run-dir runs\loop --generations 3 --dashboard

# serve the dashboard for an existing run
trainer-cpp\build\ps-trainer.exe dashboard --run-dir runs\cpp --port 8000
```

The loop is also the `ps::Orchestrator` library API, exercised end-to-end by
the C++ test suite against the Rust engine. See `trainer-cpp/README.md` and
`docs/CPP_TRAINER.md` for details. The Python trainer in `trainer/` stays as
the reference implementation.

## Design notes

- **NNUE over a full policy/value network** for the leaf evaluation: a tiny
  integer MLP with incremental accumulator updates is orders of magnitude
  cheaper per node than running a large net at every leaf, which is what
  maximizes training throughput and games/second on this hardware. The
  policy head is only evaluated at the root, where it costs nothing.
- **Search threads are games**: self-play parallelism comes from independent
  games per worker rather than Lazy SMP inside one search - the throughput
  metric that matters for training is positions/second, not single-game
  strength.
- **Quantized integer inference** (i16/i32) keeps evaluation branch-light and
  SIMD-friendly; the exact integer contract is in `docs/NNUE_SPEC.md` so the
  Rust, Python and C++ sides stay in lock-step.
- **Zero-dependency Rust** keeps builds reproducible and fast, and every
  data structure (magic tables, zobrist keys, TT) is generated or owned by
  our own code.
- **CPU-first training**: the target machine has an RTX 3060, so the trainer
  supports CUDA/AMP, but defaults to CPU and can be configured for the GPU.

## Testing

- `cargo test` - perft correctness, board invariants, NNUE accumulator
  consistency, record format round-trips, search mate tests.
- `python -m unittest discover -s trainer/tests` - data pipeline, model,
  export parity, hardware detection.
- `powershell -ExecutionPolicy Bypass -File trainer-cpp\build.ps1 -Test` -
  C++ trainer: every module (tensor/autograd, data, `.psw`, model, losses,
  optimizer, training, JSON, metrics, gating, HTTP, CLI, orchestrator), a tiny
  end-to-end generation against the engine, and the Python parity fixture when
  it has been generated.

## Benchmarking

See `docs/BENCHMARKS.md`. Results are appended to
`benchmarks/history.jsonl` by `python benchmarks/run_bench.py`.
