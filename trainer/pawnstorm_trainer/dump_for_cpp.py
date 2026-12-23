"""Export deterministic parity fixtures for the C++ trainer tests.

This is a small exporter used only by ``trainer-cpp/tests/test_parity.cpp``
(driven by ``trainer-cpp/parity.ps1``): it builds a fixed set of positions,
runs the Python reference trainer on them and writes the inputs and expected
outputs into one directory so the C++ test can compare its own numbers.

Usage::

    python trainer/pawnstorm_trainer/dump_for_cpp.py --out trainer-cpp/parity

Files written (all little-endian):

``records.bin``
    A PSR1 shard (docs/DATA_FORMAT.md section 1) with 16 records built from
    fixed positions: startpos (both sides to move), after 1.e4, after
    1.e4 e5 (both), after 1.e4 e5 2.Nf3, mirrored positions (colors swapped,
    ranks flipped), a sparse 6-piece position and an 8-piece endgame - so
    feature extraction sees both perspectives and both king orientations.
``features.bin``
    HalfKA2 features of those records from ``data.extract_features()``, one
    block per record in ``records.bin`` order::

        int32 features[64]   stm half first, then opponent, zero padded
        int16 counts[2]      valid features per half

``model.psfl``
    Float weights of ``PawnstormNet(torch.manual_seed(0))`` - all 10
    tensors. Linear weights are stored ``[in, out]`` (transposed from
    PyTorch's ``[out, in]``) so they match the C++ parameter layout.
``value.f32`` / ``logits.f32``
    Raw f32 forward outputs for the whole shard: value ``[16]`` and policy
    logits ``[16, 4096]``.
``expected.txt``
    ASCII key/value lines: the two losses, the AdamW hyperparameters and the
    per-record targets::

        value_loss <float>
        policy_loss <float>
        lr <float>
        weight_decay <float>
        beta1 <float>
        beta2 <float>
        eps <float>
        value_target <16 floats>
        policy_target <16 ints>
``adamw_delta.psfl``
    Parameter delta ``after - before`` of one ``torch.optim.AdamW`` step
    applied to the gradients of ``value_loss + policy_loss``, same tensor
    names and layout as ``model.psfl``.

PSFL container (used by ``model.psfl`` and ``adamw_delta.psfl``)::

    char magic[4] = "PSFL"
    u32  version = 1
    u32  tensor_count
    repeat tensor_count times:
        u32  name_len
        char name[name_len]        ASCII, e.g. "ft.weight"
        u32  ndim                 1 or 2
        i32  dims[ndim]
        f32  data[prod(dims)]
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # run as a file: put trainer/ on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from pawnstorm_trainer import data
from pawnstorm_trainer.model import PawnstormNet

# ---------------------------------------------------------------------------
# Fixed positions (mailbox encoding: 1..6 white pawn..king, 9..14 black)
# ---------------------------------------------------------------------------

WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6


def sq(name: str) -> int:
    """Square index of an algebraic name: a1 = 0 ... h8 = 63."""
    return (ord(name[0]) - ord("a")) + (ord(name[1]) - ord("1")) * 8


def piece(color: int, kind: int) -> int:
    return (color << 3) | kind


def empty_board() -> np.ndarray:
    return np.zeros(64, dtype=np.uint8)


def startpos() -> np.ndarray:
    board = empty_board()
    back_rank = [ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK]
    for file in range(8):
        board[file] = piece(WHITE, back_rank[file])
        board[8 + file] = piece(WHITE, PAWN)
        board[48 + file] = piece(BLACK, PAWN)
        board[56 + file] = piece(BLACK, back_rank[file])
    return board


def after_e4() -> np.ndarray:
    board = startpos()
    board[sq("e2")] = 0
    board[sq("e4")] = piece(WHITE, PAWN)
    return board


def after_e4_e5() -> np.ndarray:
    board = after_e4()
    board[sq("e7")] = 0
    board[sq("e5")] = piece(BLACK, PAWN)
    return board


def after_e4_e5_nf3() -> np.ndarray:
    board = after_e4_e5()
    board[sq("g1")] = 0
    board[sq("f3")] = piece(WHITE, KNIGHT)
    return board


def sparse_pos() -> np.ndarray:
    """Six pieces - few enough that padding dominates the feature halves."""
    board = empty_board()
    board[sq("g2")] = piece(WHITE, KING)
    board[sq("c7")] = piece(BLACK, KING)
    board[sq("e4")] = piece(WHITE, PAWN)
    board[sq("d5")] = piece(BLACK, KNIGHT)
    board[sq("b1")] = piece(WHITE, BISHOP)
    board[sq("h8")] = piece(BLACK, ROOK)
    return board


def endgame_pos() -> np.ndarray:
    board = empty_board()
    board[sq("a1")] = piece(WHITE, KING)
    board[sq("h8")] = piece(BLACK, KING)
    board[sq("d4")] = piece(WHITE, QUEEN)
    board[sq("h7")] = piece(BLACK, PAWN)
    board[sq("f3")] = piece(WHITE, KNIGHT)
    board[sq("c5")] = piece(BLACK, BISHOP)
    board[sq("e2")] = piece(WHITE, ROOK)
    board[sq("b6")] = piece(BLACK, ROOK)
    return board


def mirror_pieces(board: np.ndarray) -> np.ndarray:
    """Swap colors and flip ranks: the same position from the other side."""
    mirrored = empty_board()
    for square in range(64):
        code = int(board[square])
        if code:
            mirrored[square ^ 56] = piece(1 - (code >> 3), code & 7)
    return mirrored


def parity_positions() -> list[tuple[np.ndarray, int]]:
    """The 16 (board, side to move) pairs of the fixture shard."""
    start = startpos()
    e4 = after_e4()
    e4e5 = after_e4_e5()
    nf3 = after_e4_e5_nf3()
    sparse = sparse_pos()
    endgame = endgame_pos()
    return [
        (start, WHITE),
        (start, BLACK),
        (e4, BLACK),
        (e4e5, WHITE),
        (e4e5, BLACK),
        (nf3, BLACK),
        (mirror_pieces(e4), WHITE),
        (mirror_pieces(e4), BLACK),
        (sparse, WHITE),
        (sparse, BLACK),
        (mirror_pieces(sparse), WHITE),
        (mirror_pieces(sparse), BLACK),
        (endgame, WHITE),
        (endgame, BLACK),
        (mirror_pieces(endgame), BLACK),
        (start, WHITE),
    ]


# ---------------------------------------------------------------------------
# PSR1 records (docs/DATA_FORMAT.md section 1)
# ---------------------------------------------------------------------------

#: Moves used for the played/best fields: from | to << 6.
MOVES = [
    sq("e2") | (sq("e4") << 6),
    sq("g1") | (sq("f3") << 6),
    sq("g8") | (sq("f6") << 6),
    sq("e7") | (sq("e5") << 6),
    sq("d2") | (sq("d4") << 6),
    sq("c7") | (sq("c5") << 6),
]

#: One PSR1 record: 32 packed board nibbles, then the scalar fields.
RECORD_STRUCT = "<32sBBBBBbHHhI16s"


def record_bytes(
    board: np.ndarray,
    side: int,
    *,
    result: int,
    played: int,
    best: int,
    score: int,
    depth: int,
    ply: int,
    castling: int,
    ep: int,
    game_id: int,
) -> bytes:
    packed = bytearray(32)
    for square in range(64):
        code = int(board[square])
        nibble = 15 if code == 0 else (code >> 3) * 6 + (code & 7) - 1
        packed[square // 2] |= nibble << (4 * (square % 2))
    raw = struct.pack(
        RECORD_STRUCT,
        bytes(packed),
        side,
        castling,
        ep,
        depth,
        ply,
        result,
        played,
        best,
        score,
        game_id,
        b"",
    )
    assert len(raw) == 64
    return raw


def write_shard(path: Path, records: list[bytes]) -> None:
    path.write_bytes(b"PSR1" + struct.pack("<I", 1) + b"".join(records))


# ---------------------------------------------------------------------------
# PSFL float tensor container
# ---------------------------------------------------------------------------

#: PyTorch state-dict order; also the C++ checkpoint order.
PARAM_ORDER = [
    "ft.weight",
    "ft_bias",
    "value_h1.weight",
    "value_h1.bias",
    "value_h2.weight",
    "value_h2.bias",
    "policy_h1.weight",
    "policy_h1.bias",
    "policy_h2.weight",
    "policy_h2.bias",
]


def to_cpp_layout(name: str, tensor: torch.Tensor) -> np.ndarray:
    """Float32 copy in the C++ parameter layout.

    Linear weights are ``[out, in]`` in PyTorch but ``[in, out]`` in the C++
    ``Dense`` struct; the FT embedding is ``[features, out]`` on both sides.
    """
    array = np.asarray(tensor.detach().cpu().numpy(), dtype=np.float32)
    if array.ndim == 2 and name != "ft.weight":
        array = np.ascontiguousarray(array.T)
    return array


def write_psfl(path: Path, tensors: list[tuple[str, np.ndarray]]) -> None:
    with path.open("wb") as handle:
        handle.write(b"PSFL")
        handle.write(struct.pack("<II", 1, len(tensors)))
        for name, array in tensors:
            array = np.ascontiguousarray(array, dtype="<f4")
            encoded = name.encode("ascii")
            handle.write(struct.pack("<I", len(encoded)))
            handle.write(encoded)
            handle.write(struct.pack("<I", array.ndim))
            handle.write(struct.pack(f"<{array.ndim}i", *array.shape))
            handle.write(array.tobytes())


# ---------------------------------------------------------------------------
# Fixture generation
# ---------------------------------------------------------------------------

LR = 1e-3
WEIGHT_DECAY = 1e-4
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8


def build_fixtures(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    positions = parity_positions()
    count = len(positions)

    # Deterministic targets with every field pattern represented.
    results = [(-1, 0, 1)[i % 3] for i in range(count)]
    scores = [i * 37 - 250 for i in range(count)]
    played = [MOVES[i % len(MOVES)] for i in range(count)]
    best = [0 if i % 4 == 0 else MOVES[(i + 2) % len(MOVES)] for i in range(count)]

    records = []
    for i, (board, side) in enumerate(positions):
        records.append(
            record_bytes(
                board,
                side,
                result=results[i],
                played=played[i],
                best=best[i],
                score=scores[i],
                depth=4 + i % 6,
                ply=i,
                castling=0xF if i % 2 == 0 else 0,
                ep=64 if i % 3 else sq("e3"),
                game_id=1000 + i,
            )
        )
    write_shard(out_dir / "records.bin", records)

    # HalfKA2 features straight from the Python reference.
    boards = np.stack([board for board, _ in positions])
    sides = np.array([side for _, side in positions], dtype=np.uint8)
    features, counts = data.extract_features(boards, sides)
    blob = bytearray()
    for row in range(count):
        blob += features[row].astype("<i4").tobytes()
        blob += counts[row].astype("<i2").tobytes()
    (out_dir / "features.bin").write_bytes(bytes(blob))

    # Targets exactly as the replay buffer derives them from the records.
    result_array = np.array(results, dtype=np.int8)
    score_array = np.array(scores, dtype=np.int16)
    value_target = data.value_targets(result_array, score_array)
    policy_target = data.policy_targets(
        np.array(played, dtype=np.int64), np.array(best, dtype=np.int64)
    )

    # One deterministic model, its forward outputs, the losses and one AdamW
    # step - all in the same process with fixed seeds.
    torch.manual_seed(0)
    model = PawnstormNet()
    features_t = torch.from_numpy(features.astype(np.int64))
    counts_t = torch.from_numpy(counts.astype(np.int64))
    value, logits = model(features_t, counts_t)

    value_target_t = torch.from_numpy(value_target)
    policy_target_t = torch.from_numpy(policy_target)
    value_loss = F.smooth_l1_loss(value, value_target_t) / 400.0
    policy_loss = F.cross_entropy(logits, policy_target_t)
    (value_loss + policy_loss).backward()

    (out_dir / "value.f32").write_bytes(
        value.detach().numpy().astype("<f4").tobytes()
    )
    (out_dir / "logits.f32").write_bytes(
        logits.detach().numpy().astype("<f4").tobytes()
    )

    weights = [
        (name, to_cpp_layout(name, dict(model.named_parameters())[name]))
        for name in PARAM_ORDER
    ]
    write_psfl(out_dir / "model.psfl", weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.step()
    deltas = [
        (name, to_cpp_layout(name, p.detach() - before[name]))
        for name, p in model.named_parameters()
    ]
    write_psfl(out_dir / "adamw_delta.psfl", deltas)

    lines = [
        f"value_loss {float(value_loss.detach()):.9g}",
        f"policy_loss {float(policy_loss.detach()):.9g}",
        f"lr {LR:.9g}",
        f"weight_decay {WEIGHT_DECAY:.9g}",
        f"beta1 {BETA1:.9g}",
        f"beta2 {BETA2:.9g}",
        f"eps {EPS:.9g}",
        "value_target " + " ".join(f"{float(v):.9g}" for v in value_target),
        "policy_target " + " ".join(str(int(t)) for t in policy_target),
    ]
    (out_dir / "expected.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.dump_for_cpp",
        description="Write the C++/Python parity fixtures used by test_parity.cpp.",
    )
    parser.add_argument("--out", required=True, help="output fixture directory")
    args = parser.parse_args(argv)
    build_fixtures(Path(args.out))
    print(f"wrote parity fixtures to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
