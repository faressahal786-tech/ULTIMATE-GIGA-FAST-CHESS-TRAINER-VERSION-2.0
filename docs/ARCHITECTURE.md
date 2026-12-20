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

## 4. Training system (Python + PyTorch)

- **Replay buffer** (`data.py`): memory-maps shards, vectorized decoding
  and HalfKA2 extraction, LRU shard cache with optional `.npz` persistence,
  uniform batch sampling to CPU tensors.
- **Model** (`model.py`): float mirror of the NNUE (same feature set and
  head shapes), sparse feature-transformer gradients (only touched rows
  update).
- **Training** (`train.py`): AdamW, smooth-L1 value loss on blended
  targets (game result + search score), masked cross-entropy policy loss,
  gradient clipping, checkpoints, JSONL metrics, optional AMP only on
  CUDA (off by default).
- **Export** (`export.py`): quantizes to the integer format, fits shifts
  and output scales by least squares, writes `.psw` + sidecar stats.
  Parity is tested in both languages: Python float vs Python integer
  emulation, and Python emulation vs Rust inference (exact on shared
  positions).
- **Evaluation and gating** (`evaluate.py`, `gating.py`): the candidate
  generation plays the current best in the arena (alternating colors,
  shared openings, fixed depth); Elo and its standard error come from the
  score; a candidate is accepted only when the lower confidence bound
  clears the threshold.
- **Orchestrator** (`orchestrator.py`): the loop self-play -> train ->
  export -> evaluate -> gate, with state/metrics/control files.
- **Dashboard**: stdlib HTTP server + vanilla JS reading the same files,
  with pause/resume/save/stop controls.

## 5. Performance methodology

Everything is measured by `benchmarks/run_bench.py` and appended to
`benchmarks/history.jsonl`; see `docs/BENCHMARKS.md`. No number in this
project is estimated by hand.
