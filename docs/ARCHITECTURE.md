# Pawnstorm architecture

Pawnstorm is an original chess engine and self-play training system. This
document records the design decisions and why they were made.

## 1. Engine (Rust, zero dependencies)

**Board representation.** Hybrid bitboard + mailbox:
- `pieces[6]` (by piece type), `colors[2]`, a 64-square mailbox for fast
  piece lookup, king squares, castling rights, en-passant square, halfmove
  clock, and an incremental Zobrist key (generated from a fixed seed at
  startup - no borrowed constant tables).
- `Position` is `Copy`; make/unmake uses a small `Undo` record
  (captured piece, rights, ep, halfmove, key).

**Move generation.** Fully legal generation:
- precomputed leaper tables and sliding attacks; BMI2 `pext` when the CPU
  supports it, classic runtime-searched magic bitboards otherwise;
- pinned pieces and check masks, double-check handling, en-passant
  legality by exact make/unmake, castling path checks;
- cross-checked against an independent brute-force generator and the
  published perft counts of the standard suite (start position depth 6/7
  included: 119,060,324 / 3,195,901,860).

**Search.** Negamax alpha-beta with:
- iterative deepening, aspiration windows,
- principal variation search, transposition table (Zobrist-indexed,
  mate-distance-corrected scores),
- null-move pruning (with non-pawn-material guard), reverse futility,
  late-move reductions, late-move and futility pruning, check extensions,
- quiescence search with delta pruning and full evasions in check,
- move ordering: TT move, MVV-LVA captures, killers, history,
- time management with optimum/maximum budgets, PV tracking,
- background search thread for UCI so `stop`/`isready` keep working.

**Parallelism.** Training throughput matters more than single-game
strength, so parallelism is *across games*: self-play and matches run one
independent searcher/evaluator per worker thread. Each worker owns its
transposition table, so there is no contention; the number of workers is
clamped to physical cores by the trainer config.

## 2. Evaluation: Pawnstorm NNUE

Architecture (full contract in `docs/NNUE_SPEC.md`):

- **HalfKA2 features**: 64 king anchors x 11 piece slots x 64 squares =
  45,056 inputs per perspective, with squares oriented to the perspective
  color so the shared weight table is color-symmetric.
- **Feature transformer** 45056 -> 256 per perspective; both perspectives
  concatenated to 512 clamped-ReLU activations. Incrementally maintained
  (i16 wrapping adds); a perspective is rebuilt when its king moves.
- **Value head** 512 -> 32 -> 1 centipawns.
- **Policy head** 512 -> 64 -> 4096 from-to logits, evaluated at the root
  only and used for move ordering / self-play move selection.
- Integer inference with i16/i32 arithmetic; AVX2 dot products with a
  scalar fallback (runtime dispatch).

**Why NNUE and not a full policy/value CNN?** At a leaf, NNUE costs a few
hundred arithmetic operations; a large policy/value network costs millions
and would be evaluated at every node. On a CPU with one RTX 3060 (training
only), maximizing games/second and positions/second favors the cheap
incremental evaluator, while the small policy head captures move
preferences at negligible cost. This is the best strength-per-training-hour
balance for the target hardware.

## 3. Self-play data generation

`pawnstorm selfplay` (Rust):
- one game per worker thread, each with its own searcher and evaluator;
- opening lines from `openings.txt` plus optional random opening plies for
  diversity;
- adjudication: checkmate/stalemate, 50-move rule, threefold repetition,
  insufficient material, max plies, and resign on sustained hopeless
  scores;
- records are 64 bytes each (`docs/DATA_FORMAT.md`): packed board, side,
  castling, ep, depth, ply, game result (side-to-move perspective), played
  and best moves, search score, game id; one shard file per worker.

The result is back-filled into every record from the side-to-move
perspective, so one game yields both positive and negative targets.

## 4. Training system (native C++ trainer, Python reference)

The training system has a native C++20 implementation (`trainer-cpp/`) next
to the Rust engine; the original Python + PyTorch trainer (`trainer/`) stays
in the tree as the reference implementation and parity oracle.

**Why C++ and no external dependencies.** Training runs on the CPU, and the
data pipeline plus the tensor math are the whole cost. The network is small
and has a fixed shape (shared embedding-sum feature transformer, two dense
heads, ReLU), so a hand-written tensor/autograd stack is a few hundred lines
instead of a LibTorch dependency. Keeping it dependency-free means the only
toolchain is MSYS2 UCRT GCC plus Winsock2 for the dashboard: reproducible
builds, no CUDA burden, and every kernel is auditable in-tree.

**Modules** (`include/ps/` headers are the contract, `src/` the
implementations):

- `tensor` / `autograd` / `model` - dense float tensor and kernels, `Dense`
  and `EmbeddingSum` layers with hand-written backprop, and the float NNUE
  (`PawnstormNet`) with its PSCK checkpoint format.
- `data` - PSR1 decoding, HalfKA2 feature extraction, the replay buffer, the
  blended value target and the from-to policy index.
- `loss` / `optim` / `train` - smooth-L1 value loss, masked cross-entropy
  policy loss, AdamW, gradient-norm clipping, and one training step / the
  step loop with JSONL metrics.
- `psw` - the `.psw` v2 integer network container and its validated
  serializer.
- `json` / `metrics` / `gating` - flat-object JSON, the dashboard files
  (`metrics.jsonl`, `state.json`, `control.json`), Elo helpers and the gate
  decision.
- `orchestrator` - the generation loop; `http` - the dashboard server;
  `cli` - subcommand parsing for the `ps-trainer` front end (`src/main.cpp`);
  `util` - paths, files, child processes and time; `spec` - shared constants.

**Data flow.** The `ps-trainer` CLI (`init`, `loop`, `train`, `selfplay`,
`eval`, `gate`, `dashboard`, `psw`) drives the modules. The Rust engine
generates self-play PSR1 shards; the orchestrator aggregates them into the
replay directory; the replay buffer decodes records into `Sample`s (HalfKA2
indices, counts, result/score, played and best move); `train_step` samples a
batch, runs forward, both losses, backward, clipping and AdamW; the trained
`PawnstormNet` is checkpointed and quantized into a `.psw` for the engine; the
candidate then plays the current best through the engine's arena, and the
gate promotes it in `state.json` when the lower Elo bound clears the
threshold. The dashboard reads the same run files over HTTP. The
run-directory layout and file schemas are shared with the Python trainer
(`docs/DATA_FORMAT.md` section 3).

**Parity.** The C++ tests pin numbers generated from the Python/PyTorch
trainer: losses (1e-5), AdamW against `torch.optim.AdamW`, gating (1e-9),
PSR1/HalfKA2 data and the `.psw` roundtrip. `tests/test_parity.cpp` goes
further: `dump_for_cpp.py` exports a deterministic Python fixture (records,
features, seeded model weights, forward outputs, losses and one AdamW step)
and the C++ trainer must reproduce it within fixed tolerances. The export
quantizer is currently a simplified port of Python `export.quantize()`
without the `fit_scales()` least-squares refinement. Details and the current
gaps: `docs/CPP_TRAINER.md`.

**Python reference.** `trainer/pawnstorm_trainer/` keeps the original
pipeline: memory-mapped replay with an LRU shard cache, the PyTorch model
mirror, AdamW training with AMP on CUDA (off by default), quantization with
`fit_scales`, arena evaluation and Elo gating, the orchestrator and the
stdlib dashboard server.

## 5. Performance methodology

Everything is measured by `benchmarks/run_bench.py` and appended to
`benchmarks/history.jsonl`; see `docs/BENCHMARKS.md`. No number in this
project is estimated by hand.
