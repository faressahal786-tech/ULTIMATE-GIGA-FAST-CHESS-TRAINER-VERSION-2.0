"""Tests for PSR1 decoding, HalfKA2 features, targets and replay sampling."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

# Make the trainer package importable no matter where the tests are run from.
_TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(_TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINER_ROOT))

from pawnstorm_trainer import data as data_module  # noqa: E402
from pawnstorm_trainer.data import (  # noqa: E402
    KING_STRIDE,
    ReplayBuffer,
    build_batch,
    decode_records,
    extract_features,
    policy_targets,
    value_targets,
)
from pawnstorm_trainer.spec import (  # noqa: E402
    RECORD_HEADER_SIZE,
    RECORD_MAGIC,
    RECORD_SIZE,
    RECORD_VERSION,
)

# ---------------------------------------------------------------------------
# Record/board helpers (written directly from docs/DATA_FORMAT.md)
# ---------------------------------------------------------------------------

WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6

#: Square 0 = a1 ... 63 = h8.
FILES = "abcdefgh"


def sq(file: str, rank: int) -> int:
    return FILES.index(file) + (rank - 1) * 8


def piece(color: int, kind: int) -> int:
    """Mailbox code: (color << 3) | piece type."""
    return (color << 3) | kind


def record_nibble(mailbox: int) -> int:
    """Mailbox code -> record nibble: color * 6 + (type - 1), 15 = empty."""
    if mailbox == 0:
        return 15
    return (mailbox >> 3) * 6 + (mailbox & 7) - 1


def make_record(
    pieces: dict[int, int],
    *,
    side: int = 0,
    castling: int = 0xF,
    ep: int = 64,
    depth: int = 8,
    ply: int = 0,
    result: int = 0,
    played_move: int = 0,
    best_move: int = 0,
    score: int = 0,
    game_id: int = 0,
) -> bytes:
    board = bytearray(32)
    # Every square is written: empty squares are code 15, like the Rust writer.
    for square in range(64):
        mailbox = pieces.get(square, 0)
        board[square // 2] |= record_nibble(mailbox) << (4 * (square % 2))
    record = struct.pack(
        "<32sBBBBBbHHhI16s",
        bytes(board),
        side,
        castling,
        ep,
        depth,
        ply,
        result,
        played_move,
        best_move,
        score,
        game_id,
        b"\0" * 16,
    )
    assert len(record) == RECORD_SIZE
    return record


def make_shard(records: list[bytes]) -> bytes:
    return RECORD_MAGIC + struct.pack("<I", RECORD_VERSION) + b"".join(records)


def write_shard(path: Path, records: list[bytes]) -> None:
    path.write_bytes(make_shard(records))


BACK_RANK = [ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK]
STARTPOS: dict[int, int] = {}
for _file in range(8):
    STARTPOS[sq(FILES[_file], 1)] = piece(WHITE, BACK_RANK[_file])
    STARTPOS[sq(FILES[_file], 2)] = piece(WHITE, PAWN)
    STARTPOS[sq(FILES[_file], 7)] = piece(BLACK, PAWN)
    STARTPOS[sq(FILES[_file], 8)] = piece(BLACK, BACK_RANK[_file])

AFTER_E4: dict[int, int] = dict(STARTPOS)
AFTER_E4.pop(sq("e", 2))
AFTER_E4[sq("e", 4)] = piece(WHITE, PAWN)

E2E4 = sq("e", 2) | (sq("e", 4) << 6)          # 1804
G1F3 = sq("g", 1) | (sq("f", 3) << 6)          # 1286
G8F6 = sq("g", 8) | (sq("f", 6) << 6)          # 2942

#: A small, asymmetric position used for the mirror test.
MIRROR_POS = {
    sq("g", 2): piece(WHITE, KING),
    sq("c", 7): piece(BLACK, KING),
    sq("e", 4): piece(WHITE, PAWN),
    sq("d", 5): piece(BLACK, KNIGHT),
    sq("b", 1): piece(WHITE, BISHOP),
    sq("h", 8): piece(BLACK, ROOK),
}


def board_array(pieces: dict[int, int]) -> np.ndarray:
    board = np.zeros((1, 64), dtype=np.uint8)
    for square, mailbox in pieces.items():
        board[0, square] = mailbox
    return board


def mirror_pieces(pieces: dict[int, int]) -> dict[int, int]:
    """Swap colors, flip ranks (square ^ 56)."""
    return {square ^ 56: piece(1 - (code >> 3), code & 7) for square, code in pieces.items()}


def reference_half(pieces: dict[int, int], perspective: int) -> list[int]:
    """Naive per-piece HalfKA2 implementation straight from the spec."""
    king = next(s for s, c in pieces.items() if c == piece(perspective, KING))
    orient = (lambda s: s) if perspective == WHITE else (lambda s: s ^ 56)
    features = []
    for square, code in pieces.items():
        if square == king:
            continue
        color, kind = code >> 3, code & 7
        if color == perspective:
            slot = kind - 1
        elif kind == KING:
            slot = 10
        else:
            slot = 5 + kind - 1
        features.append((slot, orient(square)))
    features.sort()
    return [orient(king) * KING_STRIDE + slot * 64 + square for slot, square in features]


def reference_features(pieces: dict[int, int], side: int) -> tuple[list[int], int]:
    white = reference_half(pieces, WHITE)
    black = reference_half(pieces, BLACK)
    first, second = (white, black) if side == WHITE else (black, white)
    row = first + [0] * (32 - len(first)) + second + [0] * (32 - len(second))
    return row, len(white) + len(black)


# ---------------------------------------------------------------------------
# Record decoding
# ---------------------------------------------------------------------------


class DecodeRecordsTests(unittest.TestCase):
    def test_startpos_record(self) -> None:
        record = make_record(
            STARTPOS,
            side=WHITE,
            castling=0xF,
            ep=64,
            depth=8,
            ply=0,
            result=1,
            played_move=E2E4,
            best_move=E2E4,
            score=20,
            game_id=42,
        )
        decoded = decode_records(make_shard([record]))

        board = decoded["board"]
        self.assertEqual(board.shape, (1, 64))
        self.assertEqual(board.dtype, np.uint8)
        self.assertEqual(int(board[0, sq("a", 1)]), piece(WHITE, ROOK))
        self.assertEqual(int(board[0, sq("e", 1)]), piece(WHITE, KING))
        self.assertEqual(int(board[0, sq("e", 2)]), piece(WHITE, PAWN))
        self.assertEqual(int(board[0, sq("a", 8)]), piece(BLACK, ROOK))
        self.assertEqual(int(board[0, sq("e", 8)]), piece(BLACK, KING))
        self.assertEqual(int(board[0, sq("d", 1)]), piece(WHITE, QUEEN))
        # 32 pieces, 32 empty squares.
        self.assertEqual(int((board[0] != 0).sum()), 32)

        self.assertEqual(int(decoded["side"][0]), WHITE)
        self.assertEqual(int(decoded["castling"][0]), 0xF)
        self.assertEqual(int(decoded["ep"][0]), 64)
        self.assertEqual(int(decoded["depth"][0]), 8)
        self.assertEqual(int(decoded["ply"][0]), 0)
        self.assertEqual(int(decoded["result"][0]), 1)
        self.assertEqual(int(decoded["played_move"][0]), E2E4)
        self.assertEqual(int(decoded["best_move"][0]), E2E4)
        self.assertEqual(int(decoded["score"][0]), 20)
        self.assertEqual(int(decoded["game_id"][0]), 42)

        self.assertEqual(decoded["result"].dtype, np.int8)
        self.assertEqual(decoded["played_move"].dtype, np.uint16)
        self.assertEqual(decoded["score"].dtype, np.int16)
        self.assertEqual(decoded["game_id"].dtype, np.uint32)

    def test_after_e4_record(self) -> None:
        record = make_record(
            AFTER_E4,
            side=BLACK,
            ep=sq("e", 3),
            result=0,
            played_move=E2E4,
            best_move=G8F6,
            score=-15,
            game_id=7,
        )
        decoded = decode_records(make_shard([record]))
        board = decoded["board"]
        self.assertEqual(int(board[0, sq("e", 4)]), piece(WHITE, PAWN))
        self.assertEqual(int(board[0, sq("e", 2)]), 0)
        self.assertEqual(int(board[0, sq("e", 7)]), piece(BLACK, PAWN))
        self.assertEqual(int(decoded["side"][0]), BLACK)
        self.assertEqual(int(decoded["ep"][0]), sq("e", 3))
        self.assertEqual(int(decoded["best_move"][0]), G8F6)
        self.assertEqual(int(decoded["score"][0]), -15)

    def test_multiple_records_keep_order(self) -> None:
        records = [
            make_record(STARTPOS, game_id=1),
            make_record(AFTER_E4, side=BLACK, game_id=2),
            make_record(MIRROR_POS, side=BLACK, result=-1, score=-999, game_id=3),
        ]
        decoded = decode_records(make_shard(records))
        self.assertEqual(decoded["board"].shape, (3, 64))
        self.assertEqual(decoded["game_id"].tolist(), [1, 2, 3])
        self.assertEqual(decoded["side"].tolist(), [0, 1, 1])
        self.assertEqual(decoded["result"].tolist(), [0, 0, -1])
        self.assertEqual(decoded["score"].tolist(), [0, 0, -999])

    def test_empty_payload(self) -> None:
        decoded = decode_records(make_shard([]))
        self.assertEqual(decoded["board"].shape, (0, 64))
        self.assertEqual(decoded["side"].shape, (0,))
        self.assertEqual(decoded["result"].shape, (0,))

    def test_header_validation(self) -> None:
        record = make_record(STARTPOS)
        with self.assertRaises(ValueError):
            decode_records(b"XXXX" + struct.pack("<I", RECORD_VERSION))
        with self.assertRaises(ValueError):
            decode_records(RECORD_MAGIC + struct.pack("<I", 2) + record)
        with self.assertRaises(ValueError):
            decode_records(RECORD_MAGIC[:2])
        # Truncated trailing record.
        with self.assertRaises(ValueError):
            decode_records(make_shard([record])[:-1])


# ---------------------------------------------------------------------------
# HalfKA2 features
# ---------------------------------------------------------------------------


class FeatureTests(unittest.TestCase):
    def _features(self, pieces: dict[int, int], side: int) -> tuple[np.ndarray, np.ndarray]:
        return extract_features(board_array(pieces), np.array([side], dtype=np.uint8))

    def test_startpos_counts(self) -> None:
        indices, counts = self._features(STARTPOS, WHITE)
        self.assertEqual(indices.shape, (1, 64))
        self.assertEqual(indices.dtype, np.int32)
        self.assertEqual(counts.dtype, np.int16)
        # 32 pieces, minus the anchor king, per perspective.
        self.assertEqual(counts[0].tolist(), [31, 31])
        # No valid HalfKA2 index is 0 (that would need a piece on its own
        # king's square), so non-zero entries are exactly the valid ones.
        self.assertEqual(int(np.count_nonzero(indices[0, :32])), 31)
        self.assertEqual(int(np.count_nonzero(indices[0, 32:])), 31)

    def test_startpos_white_perspective_known_indices(self) -> None:
        indices, _ = self._features(STARTPOS, WHITE)
        white_half = indices[0, :32].tolist()
        # anchor e1 = 4: king * 704 + slot * 64 + piece square.
        expected = {
            4 * 704 + 0 * 64 + sq("a", 2),   # own pawn a2      = 2824
            4 * 704 + 1 * 64 + sq("b", 1),   # own knight b1    = 2881
            4 * 704 + 4 * 64 + sq("d", 1),   # own queen d1     = 3075
            4 * 704 + 8 * 64 + sq("a", 8),   # enemy rook a8    = 3384
            4 * 704 + 10 * 64 + sq("e", 8),  # enemy king e8    = 3516
        }
        self.assertTrue(expected <= set(white_half), sorted(expected - set(white_half)))
        # Slot-then-square order: the first eight are the pawns a2..h2.
        self.assertEqual(
            white_half[:8], [4 * 704 + square for square in range(sq("a", 2), sq("h", 2) + 1)]
        )

    def test_startpos_black_perspective_known_indices(self) -> None:
        indices, counts = self._features(STARTPOS, BLACK)
        black_half = indices[0, :32].tolist()
        # The black perspective orients squares by flipping ranks (sq ^ 56):
        # anchor e8 -> e1 (4), a7 pawn -> a2 (8), enemy king e1 -> e8 (60).
        expected = {
            4 * 704 + 0 * 64 + sq("a", 2),   # own pawn a7   = 2824
            4 * 704 + 1 * 64 + sq("b", 1),   # own knight b8 = 2881
            4 * 704 + 4 * 64 + sq("d", 1),   # own queen d8  = 3075
            4 * 704 + 8 * 64 + sq("a", 8),   # enemy rook a1 = 3384
            4 * 704 + 10 * 64 + sq("e", 8),  # enemy king e1 = 3516
        }
        self.assertTrue(expected <= set(black_half))
        # The start position mirrors onto itself, so both perspectives agree.
        self.assertEqual(black_half, indices[0, 32:].tolist())
        self.assertEqual(counts[0].tolist(), [31, 31])

    def test_matches_naive_reference(self) -> None:
        positions = [
            (STARTPOS, WHITE),
            (AFTER_E4, BLACK),
            (MIRROR_POS, WHITE),
            (mirror_pieces(MIRROR_POS), BLACK),
            (
                {
                    sq("a", 1): piece(WHITE, KING),
                    sq("h", 8): piece(BLACK, KING),
                    sq("a", 8): piece(BLACK, QUEEN),
                    sq("h", 1): piece(WHITE, QUEEN),
                    sq("d", 4): piece(WHITE, KNIGHT),
                    sq("d", 5): piece(BLACK, PAWN),
                },
                WHITE,
            ),
        ]
        for pieces, side in positions:
            with self.subTest(side=side, pieces=pieces):
                indices, counts = self._features(pieces, side)
                expected, expected_count = reference_features(pieces, side)
                self.assertEqual(indices[0].tolist(), expected)
                self.assertEqual(int(counts[0].sum()), expected_count)

    def test_mirror_consistency(self) -> None:
        # Mirroring (swap colors, flip ranks, swap side) must leave every
        # feature identical because squares are oriented per perspective.
        for pieces, side in ((MIRROR_POS, WHITE), (STARTPOS, WHITE), (AFTER_E4, BLACK)):
            with self.subTest(pieces=pieces):
                original, original_counts = self._features(pieces, side)
                mirrored, mirrored_counts = self._features(mirror_pieces(pieces), 1 - side)
                np.testing.assert_array_equal(mirrored, original)
                np.testing.assert_array_equal(mirrored_counts, original_counts)

    def test_batch_and_empty(self) -> None:
        board = np.stack([board_array(STARTPOS)[0], board_array(AFTER_E4)[0]])
        side = np.array([0, 1], dtype=np.uint8)
        indices, counts = extract_features(board, side)
        self.assertEqual(indices.shape, (2, 64))
        self.assertEqual(counts.tolist(), [[31, 31], [31, 31]])

        empty_indices, empty_counts = extract_features(
            np.zeros((0, 64), dtype=np.uint8), np.zeros(0, dtype=np.uint8)
        )
        self.assertEqual(empty_indices.shape, (0, 64))
        self.assertEqual(empty_counts.shape, (0, 2))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            extract_features(np.zeros((1, 63), dtype=np.uint8), np.zeros(1, dtype=np.uint8))
        with self.assertRaises(ValueError):
            extract_features(board_array(STARTPOS), np.array([2], dtype=np.uint8))
        with self.assertRaises(ValueError):  # no kings
            extract_features(np.zeros((1, 64), dtype=np.uint8), np.zeros(1, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


class TargetTests(unittest.TestCase):
    def test_value_target(self) -> None:
        self.assertAlmostEqual(float(value_targets(np.array([1]), np.array([100]))[0]), 250.0)
        # Score is clipped to +-1000.
        self.assertAlmostEqual(float(value_targets(np.array([1]), np.array([2000]))[0]), 700.0)
        self.assertAlmostEqual(float(value_targets(np.array([-1]), np.array([-2000]))[0]), -700.0)
        self.assertAlmostEqual(
            float(value_targets(np.array([0]), np.array([500]), blend=0.0)[0]), 500.0
        )
        self.assertAlmostEqual(
            float(value_targets(np.array([-1]), np.array([500]), blend=1.0)[0]), -400.0
        )
        self.assertEqual(value_targets(np.array([1]), np.array([0])).dtype, np.float32)
        with self.assertRaises(ValueError):
            value_targets(np.array([1]), np.array([0]), blend=1.5)

    def test_policy_target(self) -> None:
        played = np.array([E2E4], dtype=np.uint16)
        best = np.array([G1F3], dtype=np.uint16)
        self.assertEqual(policy_targets(played, best).tolist(), [sq("g", 1) * 64 + sq("f", 3)])
        # best == 0 falls back to the played move.
        self.assertEqual(
            policy_targets(played, np.array([0], dtype=np.uint16)).tolist(),
            [sq("e", 2) * 64 + sq("e", 4)],
        )

    def test_build_batch(self) -> None:
        decoded = decode_records(
            make_shard(
                [
                    make_record(
                        AFTER_E4,
                        side=BLACK,
                        result=-1,
                        score=-1200,
                        played_move=E2E4,
                        best_move=G8F6,
                    )
                ]
            )
        )
        batch = build_batch(decoded, blend=0.25)
        self.assertEqual(
            set(batch),
            {"features", "counts", "value_target", "policy_target", "result", "score"},
        )
        self.assertEqual(batch["features"].shape, (1, 64))
        self.assertEqual(int(batch["counts"][0].sum()), 62)
        # 0.25 * (-1 * 400) + 0.75 * (-1000)
        self.assertAlmostEqual(float(batch["value_target"][0]), -850.0)
        self.assertEqual(
            int(batch["policy_target"][0]), sq("g", 8) * 64 + sq("f", 6)
        )


# ---------------------------------------------------------------------------
# ReplayBuffer
# ---------------------------------------------------------------------------


def shard_records(base: dict[int, int], offset: int, count: int, side_offset: int = 0) -> list[bytes]:
    records = []
    for i in range(count):
        records.append(
            make_record(
                base,
                side=(i + side_offset) % 2,
                result=(-1, 0, 1)[i % 3],
                score=i * 37 - 100,
                played_move=E2E4,
                best_move=G1F3 if i % 2 else 0,
                game_id=offset + i,
            )
        )
    return records


class ReplayBufferTests(unittest.TestCase):
    def _make_dir(self, root: Path) -> tuple[Path, Path]:
        shards = root / "shards"
        shards.mkdir()
        write_shard(shards / "gen000-w0.bin", shard_records(STARTPOS, 0, 10))
        write_shard(shards / "gen000-w1.bin", shard_records(AFTER_E4, 10, 7, side_offset=1))
        return shards, root / "cache"

    def test_len_and_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards, _ = self._make_dir(Path(tmp))
            buffer = ReplayBuffer(shards)
            self.assertEqual(len(buffer), 17)
            self.assertEqual([p.name for p in buffer.shard_files], ["gen000-w0.bin", "gen000-w1.bin"])

    def test_sample_batch_shapes_and_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards, _ = self._make_dir(Path(tmp))
            buffer = ReplayBuffer(shards)
            rng = np.random.default_rng(1234)
            batch = buffer.sample_batch(16, rng)
            self.assertEqual(
                set(batch),
                {"features", "counts", "value_target", "policy_target", "result", "score"},
            )
            self.assertEqual(tuple(batch["features"].shape), (16, 64))
            self.assertEqual(tuple(batch["counts"].shape), (16, 2))
            self.assertEqual(tuple(batch["value_target"].shape), (16,))
            self.assertEqual(tuple(batch["policy_target"].shape), (16,))
            self.assertEqual(tuple(batch["result"].shape), (16,))
            self.assertEqual(tuple(batch["score"].shape), (16,))

            self.assertEqual(str(batch["features"].dtype), "torch.int64")
            self.assertEqual(str(batch["counts"].dtype), "torch.int64")
            self.assertEqual(str(batch["value_target"].dtype), "torch.float32")
            self.assertEqual(str(batch["policy_target"].dtype), "torch.int64")
            self.assertEqual(str(batch["result"].dtype), "torch.int8")
            self.assertEqual(str(batch["score"].dtype), "torch.int16")
            self.assertFalse(any(t.is_cuda for t in batch.values()))

            features = batch["features"].numpy()
            counts = batch["counts"].numpy()
            self.assertTrue(((features >= 0) & (features < 45056)).all())
            self.assertTrue(((counts >= 0) & (counts <= 31)).all())
            # Valid indices are never 0, so non-zero entries are the valid ones.
            self.assertTrue(
                (np.count_nonzero(features, axis=1) == counts.sum(axis=1)).all()
            )
            self.assertTrue(((batch["policy_target"].numpy() >= 0) & (batch["policy_target"].numpy() < 4096)).all())
            self.assertTrue(set(batch["result"].numpy().tolist()) <= {-1, 0, 1})

    def test_sample_matches_decoded_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards, _ = self._make_dir(Path(tmp))
            records = shard_records(STARTPOS, 0, 10) + shard_records(AFTER_E4, 10, 7, side_offset=1)
            expected = build_batch(decode_records(make_shard(records)))
            expected_rows = {tuple(row) for row in expected["features"].tolist()}
            expected_values = set(expected["value_target"].tolist())
            expected_policies = set(expected["policy_target"].tolist())

            buffer = ReplayBuffer(shards)
            batch = buffer.sample_batch(64, np.random.default_rng(7))
            rows = {tuple(row) for row in batch["features"].numpy().tolist()}
            self.assertTrue(rows <= expected_rows)
            self.assertTrue(set(batch["value_target"].numpy().tolist()) <= expected_values)
            self.assertTrue(set(batch["policy_target"].numpy().tolist()) <= expected_policies)

    def test_npz_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards, cache = self._make_dir(Path(tmp))
            first = ReplayBuffer(shards, cache_dir=cache, capacity=1)
            for _ in first.shard_batches():
                pass
            npz_files = sorted(cache.glob("*.npz"))
            self.assertEqual(len(npz_files), 2)

            real_extract = data_module.extract_features
            with mock.patch.object(
                data_module, "extract_features", wraps=real_extract
            ) as spy:
                second = ReplayBuffer(shards, cache_dir=cache, capacity=1)
                for _ in second.shard_batches():
                    pass
                second.sample_batch(8, np.random.default_rng(0))
                # Every shard came from the .npz cache, nothing was extracted.
                self.assertEqual(spy.call_count, 0)

    def test_without_cache_extracts_per_shard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards, _ = self._make_dir(Path(tmp))
            real_extract = data_module.extract_features
            with mock.patch.object(
                data_module, "extract_features", wraps=real_extract
            ) as spy:
                buffer = ReplayBuffer(shards, capacity=1)
                for _ in buffer.shard_batches():
                    pass
                self.assertEqual(spy.call_count, 2)

    def test_partial_trailing_record_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards = Path(tmp) / "shards"
            shards.mkdir()
            shard = shards / "gen000-w0.bin"
            shard.write_bytes(make_shard(shard_records(STARTPOS, 0, 2)) + b"\x01" * 10)
            buffer = ReplayBuffer(shards)
            self.assertEqual(len(buffer), 2)
            batch = buffer.sample_batch(4, np.random.default_rng(0))
            self.assertEqual(tuple(batch["features"].shape), (4, 64))

    def test_prefetch_matches_sample_batch(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            shards, _ = self._make_dir(Path(tmp))
            buffer = ReplayBuffer(shards)
            direct = ReplayBuffer(shards)
            rng = np.random.default_rng(5)
            expected = [direct.sample_batch(8, rng) for _ in range(4)]

            stream = buffer.prefetch(8, rng=5, depth=2)
            try:
                for want in expected:
                    got = next(stream)
                    for key, tensor in want.items():
                        torch.testing.assert_close(got[key], tensor)
            finally:
                stream.close()

    def test_prefetch_with_default_rng_and_early_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards, _ = self._make_dir(Path(tmp))
            buffer = ReplayBuffer(shards)
            stream = buffer.prefetch(4)
            batch = next(stream)
            self.assertEqual(tuple(batch["features"].shape), (4, 64))
            # Closing stops the worker; this must return promptly.
            stream.close()

    def test_prefetch_propagates_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buffer = ReplayBuffer(Path(tmp))
            stream = buffer.prefetch(4)
            with self.assertRaises(ValueError):
                next(stream)
            with self.assertRaises(ValueError):
                next(buffer.prefetch(0))

    def test_sample_batch_many_shards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards = Path(tmp) / "shards"
            shards.mkdir()
            for i in range(6):
                base = STARTPOS if i % 2 == 0 else AFTER_E4
                write_shard(shards / f"gen000-w{i}.bin", shard_records(base, i * 100, 5))
            buffer = ReplayBuffer(shards)
            self.assertEqual(len(buffer), 30)
            expected = set()
            for arrays in buffer.shard_batches():
                expected.update(tuple(row) for row in arrays["features"].tolist())
            batch = buffer.sample_batch(128, np.random.default_rng(3))
            rows = {tuple(row) for row in batch["features"].numpy().tolist()}
            self.assertTrue(rows <= expected)

    def test_invalid_header_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shards = Path(tmp) / "shards"
            shards.mkdir()
            (shards / "bad.bin").write_bytes(b"XXXX" + struct.pack("<I", 1) + b"\0" * 64)
            with self.assertRaises(ValueError):
                ReplayBuffer(shards)
            (shards / "bad.bin").write_bytes(RECORD_MAGIC + struct.pack("<I", 2))
            with self.assertRaises(ValueError):
                ReplayBuffer(shards)

    def test_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            buffer = ReplayBuffer(Path(tmp))
            self.assertEqual(len(buffer), 0)
            with self.assertRaises(ValueError):
                buffer.sample_batch(4, np.random.default_rng(0))
            with self.assertRaises(FileNotFoundError):
                ReplayBuffer(Path(tmp) / "missing")


if __name__ == "__main__":
    unittest.main()
