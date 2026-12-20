# Pawnstorm NNUE specification (v1)

This is the contract between the Python trainer (`trainer/pawnstorm_trainer/model.py`,
`export.py`) and the Rust inference (`engine/src/eval/nnue.rs`, `weights.rs`).
Everything here is original design for Pawnstorm.

## 1. Features: HalfKA2

- Feature count: `64 * 11 * 64 = 45056`.
- A *perspective* is a color `p` in {white, black}. Its anchor is the king of `p`.
- **Square orientation**: every square is expressed from the perspective's point of
  view - as-is for the white perspective, rank-flipped (`sq ^ 56`) for the black
  perspective. This applies to the anchor king square *and* the piece squares. It
  is what makes the shared feature-transformer table color-symmetric, so
  `evaluate(pos) == -evaluate(mirror(pos))` holds structurally for any weights.
  (The Rust inference in `engine/src/eval/nnue.rs` implements the oriented form.)
- For every piece on the board except the king of `p`, and for each perspective:
  - slot = `0..4` if the piece belongs to `p` (pawn, knight, bishop, rook, queen),
  - slot = `5..9` if the piece belongs to the opponent (pawn..queen),
  - slot = `10` if the piece is the opponent king.
- Feature index = `oriented(king_sq(p)) * 704 + slot * 64 + oriented(piece_sq)`.

Both perspectives are maintained. At evaluation time the inputs are concatenated
in **side-to-move order**: `[acc(stm), acc(opp)]`, 512 values.

The same feature-transformer weights are shared by both perspectives
(color-relative), so `evaluate(pos) == -evaluate(mirror(pos))` is structurally
possible and must be tested (`mirror` swaps colors, flips ranks, swaps side).

## 2. Accumulator

`acc[p][s] = ft_bias[s] + sum of ft_weights[f][s] over active features f of perspective p`

- Stored as `i16`, additions use **wrapping** arithmetic (numpy `int16` semantics).
- Maintained incrementally on make/unmake: for each changed piece (moved piece,
  captured piece, promoted piece, castling rook) remove its old feature and add
  its new one, for both perspectives.
- If the king of perspective `p` moves (including castling), recompute that
  perspective from scratch (all features change).
- `push(pos, mv)` is called before the move is made, `pop()` after it is unmade.
  Implement `pop` as restoring a saved copy of both accumulators (stack of
  512 i16 = 1 KiB per ply).

## 3. Integer forward pass

All weights below are stored as `i16`, activations as `i32`.

```
act[i]  = clamp(acc_view[i], 0, 255)            // i in 0..512, clipped ReLU
v1[j]   = value_b1[j] + sum_i act[i] * value_w1[i][j]        // i32
h1[j]   = clamp(v1[j] >> shift1, 0, 255)                      // arithmetic shift
v2      = value_b2 + sum_j h1[j] * value_w2[j]                // i32
value   = ((v2 >> shift2) as f32) * value_scale               // centipawns

p1[k]   = policy_b1[k] + sum_i act[i] * policy_w1[i][k]       // i32
hp[k]   = clamp(p1[k] >> shift3, 0, 255)
logit[m]= (policy_b2[m] + sum_k hp[k] * policy_w2[k][m]) >> shift4   // m = from*64+to
```

- Dense weights must satisfy `|w| <= 511` so the i32 sums cannot overflow
  (worst case `512 * 255 * 511 ≈ 66.7M`).
- Policy logits are masked to legal moves by the caller (illegal moves ignored).

## 4. `.psw` weight file format

Little-endian. Header is 64 bytes:

| offset | type        | field                                        |
|-------:|-------------|----------------------------------------------|
| 0      | u8[4]       | magic `PSW1`                                 |
| 4      | u32         | version = 1                                  |
| 8      | u32         | features (45056)                             |
| 12     | u32         | ft_out (256)                                 |
| 16     | u32         | value_hidden (32)                            |
| 20     | u32         | policy_hidden (64)                           |
| 24     | u32         | policy_out (4096)                            |
| 28     | u8          | shift1                                       |
| 29     | u8          | shift2                                       |
| 30     | u8          | shift3                                       |
| 31     | u8          | shift4                                       |
| 32     | f32         | value_scale                                  |
| 36     | f32         | policy_scale                                 |
| 40     | u8[24]      | reserved, zero                               |

Then, in this exact order:

1. `ft_weights`: i16[features * ft_out], row-major `feature * ft_out + out`
2. `ft_bias`: i16[ft_out]
3. `value_w1`: i16[2*ft_out * value_hidden], row-major `in * hidden + out`
4. `value_b1`: i32[value_hidden]
5. `value_w2`: i16[value_hidden]
6. `value_b2`: i32
7. `policy_w1`: i16[2*ft_out * policy_hidden]
8. `policy_b1`: i32[policy_hidden]
9. `policy_w2`: i16[policy_hidden * policy_out], row-major `k * policy_out + m`
10. `policy_b2`: i32[policy_out]

## 5. Training targets and loss

- value target `t = blend * (z * 400) + (1 - blend) * clamp(score, -1000, 1000)`
  with `z` in {-1, 0, +1} from the side-to-move perspective, `score` the stored
  search score; default `blend = 0.5`.
- value loss: `smooth_l1(pred_cp, t) / 400`.
- policy target: the stored search best move (`best`), fallback played move.
  Loss: masked cross-entropy over the 4096 from-to logits.
- total loss = `value_loss + policy_weight * policy_loss` (default 1.0).

## 6. Training model (PyTorch)

Float mirror used for training:

```
ft = Embedding(45056, 256)                     # shared by both perspectives
act = clip(ft_sum_stm + ft_bias, 0, 1) concat clip(ft_sum_opp + ft_bias, 0, 1)
value: Linear(512, 32) -> ReLU -> Linear(32, 1)       # centipawns
policy: Linear(512, 64) -> ReLU -> Linear(64, 4096)   # from*64+to
```

Activations are clamped to `[0, 1]` during training; at export the feature
transformer is scaled so `1.0` maps to the integer activation maximum `255`
(default `ft_scale = 255`), which makes the integer clamp equivalent to the
float clamp.

Sparse updates: only rows touched by the batch receive gradients (use
`torch.sparse` gradients or scatter-add the per-feature sums manually).

Weight init: FT rows `N(0, 0.02)`, FT bias zero, value/policy hidden layers
Kaiming-uniform, final value layer zeroed. No pretrained chess weights, ever.

## 7. Export

`export.py` quantizes the float model to the integer format above:
FT weights scaled so float `1.0` maps to integer `255` (default scale 255,
clipped to i16), dense layers scaled to i16 (clipped to ±511), then chooses
`shift1..4`, biases and `*_scale` so that
the integer output approximates the float output in centipawns (fit a single
scale by least squares on a sample of positions). It writes the `.psw` file and
a JSON sidecar with the quantization stats. A parity test (`tests/test_nnue_parity.py`)
must compare the Rust integer evaluation against Python's integer emulation
(exact) and against the float model (tolerance 8 cp) on random positions.
