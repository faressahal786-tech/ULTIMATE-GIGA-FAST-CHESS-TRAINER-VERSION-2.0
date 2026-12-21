# Pawnstorm

An **original chess engine and self-play training system** built from
scratch: bitboard move generation, alpha-beta search, an NNUE-style neural
evaluation, a self-play data generator, a PyTorch trainer, and a live
training dashboard.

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
- **Trainer** (`trainer/`): PyTorch model mirroring the NNUE, replay buffer,
  CPU-first mixed-precision-capable training loop, quantization + export,
  match-based evaluation and Elo gating, orchestration loop.
- **Dashboard** (`trainer/dashboard/`): live metrics, charts, and
  pause/resume/save/stop controls.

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
├── trainer/                 Python trainer
│   ├── pawnstorm_trainer/   config, hardware, data, model, train, export,
│   │                        evaluate, gating, orchestrator, dashboard server
│   ├── dashboard/           HTML/CSS/JS dashboard
│   └── tests/               unit tests
├── docs/                    NNUE spec, data formats, benchmarks
├── benchmarks/              benchmark harness + history
├── scripts/                 PowerShell build/bench/train/dashboard helpers
└── openings.txt             opening lines for self-play
```

## Quick start

Prerequisites: Rust (GNU toolchain on Windows, see `rust-toolchain.toml`),
Python 3 with numpy and torch, MSYS2 UCRT GCC for linking on Windows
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

The GPU training path exists (`use_gpu=true` in the config, CUDA + optional AMP), but
the defaults and everything verified in this workspace run on CPU.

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
  Rust and Python sides stay in lock-step.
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

## Benchmarking

See `docs/BENCHMARKS.md`. Results are appended to
`benchmarks/history.jsonl` by `python benchmarks/run_bench.py`.
