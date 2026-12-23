# Pawnstorm data formats

Contracts shared by the Rust engine, the C++ trainer and the dashboard.
The authoritative writer/reader for records is `engine/src/data.rs`.

## 1. Self-play record files (`PSR1`)

- Header: magic `PSR1` (4 bytes) + version `u32 = 1` (little-endian).
- Then fixed 64-byte records.

| offset | type   | field                                                    |
|-------:|--------|----------------------------------------------------------|
| 0..32  | u8[32] | board, two 4-bit piece codes per byte for squares a1..h8   |
| 32     | u8     | side to move (0 white, 1 black)                            |
| 33     | u8     | castling rights (bit 0 K, 1 Q, 2 k, 3 q)                   |
| 34     | u8     | en passant square, 64 = none                               |
| 35     | u8     | search depth                                              |
| 36     | u8     | ply within the game                                       |
| 37     | i8     | result from side-to-move perspective: 1 win, 0 draw, -1 loss |
| 38..40 | u16    | played move (`from | to<<6 | promo<<12`)                  |
| 40..42 | u16    | search best move, same encoding                           |
| 42..44 | i16    | search score in centipawns, side-to-move perspective       |
| 44..48 | u32    | game id                                                   |
| 48..64 | -      | reserved, zero                                           |

Piece code: `color * 6 + (piece_type - 1)`, `15` = empty
(piece types 1..6 = pawn..king, color 0 white / 1 black).
The halfmove/fullmove counters are not stored.

File naming: `<prefix>-gen<NNN>-w<worker>.bin`, one file per worker per
generation, written under `data/selfplay/`.

## 2. Opening lines

Plain text, one opening per line, UCI moves from the start position, e.g.

```
e2e4 e7e5 g1f3 b8c6
d2d4 d7d5 c2c4
```

`#` starts a comment, blank lines are ignored. Lines are validated by the
engine at startup; illegal lines are rejected with an error.

## 3. Dashboard files

All under `runs/<run-name>/`:

### `metrics.jsonl`
One JSON object per line, appended periodically:

```json
{"ts": 1766000000.0, "iteration": 3, "games_total": 12000, "games_per_sec": 5.2,
 "positions_total": 850000, "positions_per_sec": 3800.0, "samples_per_sec": 12000,
 "loss": 0.42, "value_loss": 0.30, "policy_loss": 1.10, "win_rate": 0.55,
 "elo": 132.0, "best_elo": 150.0, "gpu_util": 0, "cpu_util": 62.0,
 "ram_mb": 3200, "vram_mb": 0, "gen": 3, "model": "gen003",
 "eval_games": 200, "eval_score": 0.55}
```

All fields optional except `ts`; the dashboard shows the latest value of each
and the history of numeric fields.

### `state.json`
```json
{"status": "running", "iteration": 3, "gen": 3, "best_gen": 2, "best_elo": 150.0,
 "started_at": 1765990000.0, "updated_at": 1766000000.0, "device": "cpu",
 "selfplay_workers": 10, "hash_mb": 64}
```
`status` is one of `idle`, `running`, `paused`, `saving`, `stopped`, `error`.

### `control.json`
Written by the dashboard, consumed and reset by the orchestrator:
```json
{"pause": false, "resume": false, "save": false, "stop": false, "requested_at": 1766000000.0}
```

## 4. Checkpoints and generations

- `runs/<run>/models/gen<NNN>.ckpt` - float checkpoint (PSCK: weights +
  optimizer + metadata), internal to the C++ trainer.
- `runs/<run>/models/gen<NNN>.psw` - exported engine weights.
- `runs/<run>/models/gen<NNN>.json` - training stats, eval results, Elo.
- `runs/<run>/selfplay/gen<NNN>/*.bin` - games used to train generation NNN.
- `runs/<run>/replay/*.bin` - aggregated replay shards (`genNNN-` prefixed).
- `runs/<run>/train/gen<NNN>/` - per-generation training logs.
- The *current best* generation is tracked in `state.json` (`best_gen`).

## 5. Match results (`matches.jsonl`)

One line per match pair:
```json
{"gen_a": 3, "gen_b": 2, "games": 200, "wins": 60, "losses": 50, "draws": 90,
 "score": 0.525, "elo_diff": 17.4, "elo_err": 24.0, "time_control": "10+0.1",
 "ts": 1766000000.0}
```
Elo difference from score `s`: `elo = -400 * log10(1/s - 1)`.
