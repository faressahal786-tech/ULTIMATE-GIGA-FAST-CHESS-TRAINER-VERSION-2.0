"""PSR1 self-play records, HalfKA2 features and replay sampling for Pawnstorm.

The on-disk record format is defined in ``docs/DATA_FORMAT.md`` and written /
read by ``engine/src/data.rs``; :func:`decode_records` is the numpy
counterpart of the Rust decoder.

Board arrays use the engine's mailbox encoding (``engine/src/board/mod.rs``):
``0`` = empty, ``1..6`` = white pawn..king, ``9..14`` = black pawn..king,
i.e. ``(color << 3) | piece_type``.  A record stores a compact nibble instead
(``color * 6 + piece_type - 1``, ``15`` = empty) which decoding expands.

HalfKA2 features follow ``docs/NNUE_SPEC.md``: from each perspective (the
color of the anchor king) every piece except that king maps to
``oriented(king_sq) * 704 + slot * 64 + oriented(piece_sq)`` with slots
``0..4`` own pawn..queen, ``5..9`` enemy pawn..queen and ``10`` the enemy king.
Squares are oriented from the perspective's point of view: as-is for white,
rank-flipped (``sq ^ 56``) for black.

Command line::

    python -m pawnstorm_trainer.data --shards data/selfplay --stats
"""

from __future__ import annotations

import argparse
import hashlib
import os
import queue
import struct
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping

import numpy as np

from .spec import RECORD_HEADER_SIZE, RECORD_MAGIC, RECORD_SIZE, RECORD_VERSION

if TYPE_CHECKING:  # torch is only needed by sample_batch
    import torch

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Piece types as stored in the low bits of a mailbox code.
PIECE_KING = 6

#: King stride of a HalfKA2 feature: 11 slots * 64 squares.
KING_STRIDE = 11 * 64
#: Features per perspective (one per non-anchor piece, at most 31 valid).
HALF_WIDTH = 32
#: Slot of the enemy king.
ENEMY_KING_SLOT = 10

#: Value target mix between game result and search score.
DEFAULT_BLEND = 0.5
RESULT_SCALE = 400
SCORE_CLIP = 1000

#: Records per vectorized feature-extraction chunk (bounds temporaries).
FEATURE_CHUNK = 1 << 16

#: Record field layout, little-endian, exactly 64 bytes (see docs/DATA_FORMAT.md).
RECORD_DTYPE = np.dtype(
    [
        ("board", "V32"),
        ("side", "u1"),
        ("castling", "u1"),
        ("ep", "u1"),
        ("depth", "u1"),
        ("ply", "u1"),
        ("result", "i1"),
        ("played_move", "<u2"),
        ("best_move", "<u2"),
        ("score", "<i2"),
        ("game_id", "<u4"),
        ("reserved", "V16"),
    ]
)

#: Record nibble (0..11 pawn..king, 15 empty) -> mailbox code (0, 1..6, 9..14).
MAILBOX_LUT = np.array(
    [0 if code == 15 else (code // 6) * 8 + (code % 6) + 1 for code in range(16)],
    dtype=np.uint8,
)

_SQUARES = np.arange(64, dtype=np.int32)
#: Rank-flipped squares: the black perspective's point of view.
_SQUARES_FLIPPED = _SQUARES ^ 56
#: Sort key for padding entries: larger than every real HalfKA2 key (max 703).
_PAD_KEY = 11 * 64

#: Mailbox code -> HalfKA2 slot for each perspective (0 white, 1 black):
#: own pieces 0..4, enemy pieces 5..9 and the enemy king 10.  Empty squares
#: map to 0; they are masked out through ``occupied`` anyway.
_SLOT_LUT = np.zeros((2, 16), dtype=np.int32)
for _perspective in (0, 1):
    for _code in range(16):
        _color, _kind = _code >> 3, _code & 7
        if _kind == 0:
            continue  # empty
        if _color == _perspective:
            _SLOT_LUT[_perspective, _code] = _kind - 1
        elif _kind == PIECE_KING:
            _SLOT_LUT[_perspective, _code] = ENEMY_KING_SLOT
        else:
            _SLOT_LUT[_perspective, _code] = 5 + _kind - 1
del _perspective, _code, _color, _kind

_CACHE_ARRAYS = ("features", "counts", "value_target", "policy_target", "result", "score")


# ---------------------------------------------------------------------------
# Record decoding
# ---------------------------------------------------------------------------


def _unpack_board(board_raw: np.ndarray) -> np.ndarray:
    """Expand ``[N, 32]`` packed nibbles to ``[N, 64]`` mailbox codes."""
    board = np.empty((board_raw.shape[0], 64), dtype=np.uint8)
    board[:, 0::2] = board_raw & 0x0F
    board[:, 1::2] = board_raw >> 4
    return MAILBOX_LUT[board]


def decode_records(buffer: bytes) -> dict[str, np.ndarray]:
    """Decode a whole PSR1 file held in memory.

    ``buffer`` is the complete file: the 8-byte ``PSR1`` header (magic +
    little-endian version 1) followed by 64-byte records.  The header and the
    record framing are validated; a truncated trailing record raises
    :class:`ValueError` (live files should be read through
    :class:`ReplayBuffer`, which tolerates a partial record).

    Returns a dict of arrays, one row per record:

    ================  =====================  =================================
    key               dtype                  meaning
    ================  =====================  =================================
    ``board``         uint8 ``[N, 64]``      mailbox codes, a1..h8
    ``side``          uint8 ``[N]``          0 white to move, 1 black
    ``castling``      uint8 ``[N]``          bit 0 K, 1 Q, 2 k, 3 q
    ``ep``            uint8 ``[N]``          en passant square, 64 = none
    ``depth``         uint8 ``[N]``          search depth
    ``ply``           uint8 ``[N]``          ply within the game
    ``result``        int8 ``[N]``           side-to-move result: 1/0/-1
    ``played_move``   uint16 ``[N]``         from | to << 6 | promo << 12
    ``best_move``     uint16 ``[N]``         search best move, same encoding
    ``score``         int16 ``[N]``          search score, centipawns, stm
    ``game_id``       uint32 ``[N]``         self-play game id
    ================  =====================  =================================
    """
    view = memoryview(buffer)
    size = len(view)
    if size < RECORD_HEADER_SIZE:
        raise ValueError(
            f"buffer of {size} bytes is too short for a PSR1 header "
            f"({RECORD_HEADER_SIZE} bytes)"
        )
    if bytes(view[:4]) != RECORD_MAGIC:
        raise ValueError(f"not a Pawnstorm record file: bad magic {bytes(view[:4])!r}")
    version = struct.unpack("<I", view[4:8])[0]
    if version != RECORD_VERSION:
        raise ValueError(f"unsupported record version {version}")

    payload = size - RECORD_HEADER_SIZE
    if payload % RECORD_SIZE:
        raise ValueError(
            f"truncated record: {payload} payload bytes is not a multiple of "
            f"{RECORD_SIZE}"
        )
    n = payload // RECORD_SIZE
    if n:
        raw = np.frombuffer(
            view, dtype=np.uint8, count=n * RECORD_SIZE, offset=RECORD_HEADER_SIZE
        ).reshape(n, RECORD_SIZE)
        rec = np.frombuffer(view, dtype=RECORD_DTYPE, count=n, offset=RECORD_HEADER_SIZE)
        board = _unpack_board(raw[:, :32])
    else:
        rec = np.empty(0, dtype=RECORD_DTYPE)
        board = np.empty((0, 64), dtype=np.uint8)

    # Copy the scalar fields: they are strided views into the caller's buffer.
    return {
        "board": board,
        "side": rec["side"].copy(),
        "castling": rec["castling"].copy(),
        "ep": rec["ep"].copy(),
        "depth": rec["depth"].copy(),
        "ply": rec["ply"].copy(),
        "result": rec["result"].copy(),
        "played_move": rec["played_move"].copy(),
        "best_move": rec["best_move"].copy(),
        "score": rec["score"].copy(),
        "game_id": rec["game_id"].copy(),
    }


# ---------------------------------------------------------------------------
# HalfKA2 features
# ---------------------------------------------------------------------------


def _king_squares(board: np.ndarray, color: int) -> np.ndarray:
    """Square of the king of ``color`` in every row of ``board``."""
    king = (color << 3) | PIECE_KING
    mask = board == king
    found = mask.sum(axis=1)
    if not np.all(found == 1):
        raise ValueError("every position must contain exactly one king per color")
    return mask.argmax(axis=1).astype(np.int32)


def _perspective_features(
    board: np.ndarray,
    occupied: np.ndarray,
    anchor: np.ndarray,
    color: int,
) -> np.ndarray:
    """HalfKA2 features of perspective ``color``: ``[N, 32]`` zero padded."""
    own_king = board == ((color << 3) | PIECE_KING)
    valid = occupied & ~own_king
    slot = _SLOT_LUT[color][board]  # [N, 64] int32
    # Every square is expressed from the perspective's point of view: as-is
    # for white, rank-flipped for black (anchor king included).
    squares = _SQUARES if color == 0 else _SQUARES_FLIPPED
    if color != 0:
        anchor = anchor ^ 56
    # Sort pieces by (slot, oriented square); padding sorts after every feature.
    key = slot * 64 + squares  # int32, a fresh array we can overwrite
    key[~valid] = _PAD_KEY
    order = np.argsort(key, axis=1)  # keys are unique among valid entries
    key = np.take_along_axis(key, order, axis=1)
    half = anchor[:, None] * KING_STRIDE + key[:, :HALF_WIDTH]
    half[key[:, :HALF_WIDTH] >= _PAD_KEY] = 0
    return half


def extract_features(
    board: np.ndarray, side: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute HalfKA2 features for a batch of positions.

    ``board`` is ``[N, 64]`` mailbox codes, ``side`` is ``[N]`` (0 white,
    1 black to move).  Squares are oriented per perspective (black flips
    ranks with ``sq ^ 56``) as in ``docs/NNUE_SPEC.md``.

    Returns ``(indices, counts)``:

    * ``indices``: ``[N, 64]`` int32.  Columns ``0:32`` hold the side-to-move
      perspective's features in slot-then-square order, zero padded;
      columns ``32:64`` hold the opponent perspective the same way.  Indices
      are int32 because the largest HalfKA2 index (45055) does not fit in
      int16.
    * ``counts``: ``[N, 2]`` int16 - valid feature counts for the side-to-move
      half and the opponent half (each at most 31).
    """
    board = np.asarray(board, dtype=np.uint8)
    if board.ndim != 2 or board.shape[1] != 64:
        raise ValueError(f"board must have shape [N, 64], got {board.shape}")
    n = board.shape[0]
    side = np.asarray(side)
    if side.shape != (n,):
        raise ValueError(f"side must have shape [{n}], got {side.shape}")
    if n and not np.all((side == 0) | (side == 1)):
        raise ValueError("side must be 0 (white) or 1 (black)")
    if n == 0:
        return np.zeros((0, 64), dtype=np.int32), np.zeros((0, 2), dtype=np.int16)

    occupied = board != 0
    # Each perspective drops exactly its own king, so both halves hold
    # ``pieces - 1`` valid features (a position has one king per color).
    half_counts = occupied.sum(axis=1).astype(np.int16) - 1

    halves = []
    for color in (0, 1):
        anchor = _king_squares(board, color)
        halves.append(_perspective_features(board, occupied, anchor, color))
    white, black = halves

    white_to_move = (side == 0)[:, None]
    indices = np.empty((n, 64), dtype=np.int32)
    indices[:, :HALF_WIDTH] = black
    np.copyto(indices[:, :HALF_WIDTH], white, where=white_to_move)
    indices[:, HALF_WIDTH:] = white
    np.copyto(indices[:, HALF_WIDTH:], black, where=white_to_move)
    counts = np.empty((n, 2), dtype=np.int16)
    counts[:, 0] = half_counts
    counts[:, 1] = half_counts
    return indices, counts


# ---------------------------------------------------------------------------
# Training targets
# ---------------------------------------------------------------------------


def value_targets(
    result: np.ndarray, score: np.ndarray, blend: float = DEFAULT_BLEND
) -> np.ndarray:
    """``blend * result * 400 + (1 - blend) * clip(score, -1000, 1000)``.

    ``result`` is from the side-to-move perspective (1 win, 0 draw, -1 loss)
    and ``score`` is the stored search score in centipawns.  Returns float32.
    """
    if not 0.0 <= blend <= 1.0:
        raise ValueError(f"blend must be in [0, 1], got {blend!r}")
    z = np.asarray(result, dtype=np.float32)
    cp = np.clip(np.asarray(score, dtype=np.float32), -SCORE_CLIP, SCORE_CLIP)
    mixed = np.float32(blend) * (z * RESULT_SCALE) + np.float32(1.0 - blend) * cp
    return mixed.astype(np.float32, copy=False)


def move_to_policy_index(moves: np.ndarray) -> np.ndarray:
    """Map raw moves (``from | to << 6 | promo << 12``) to ``from * 64 + to``."""
    raw = np.asarray(moves, dtype=np.int64)
    return ((raw & 63) << 6) | ((raw >> 6) & 63)


def policy_targets(played_move: np.ndarray, best_move: np.ndarray) -> np.ndarray:
    """Policy index of the best move, falling back to the played move."""
    played = np.asarray(played_move, dtype=np.int64)
    best = np.asarray(best_move, dtype=np.int64)
    return move_to_policy_index(np.where(best != 0, best, played))


def build_batch(
    records: Mapping[str, np.ndarray], blend: float = DEFAULT_BLEND
) -> dict[str, np.ndarray]:
    """Turn a decoded record dict into model inputs and targets.

    ``records`` is what :func:`decode_records` returns.  The result has the
    keys ``features``, ``counts``, ``value_target``, ``policy_target``,
    ``result`` and ``score`` - the numpy side of
    :meth:`ReplayBuffer.sample_batch`.
    """
    features, counts = extract_features(records["board"], records["side"])
    return {
        "features": features,
        "counts": counts,
        "value_target": value_targets(records["result"], records["score"], blend),
        "policy_target": policy_targets(records["played_move"], records["best_move"]),
        "result": np.asarray(records["result"], dtype=np.int8),
        "score": np.asarray(records["score"], dtype=np.int16),
    }


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------


class _Shard:
    """One validated PSR1 file: path plus the stat data used as cache key."""

    __slots__ = ("path", "size", "mtime_ns", "records")

    def __init__(self, path: Path, size: int, mtime_ns: int, records: int) -> None:
        self.path = path
        self.size = size
        self.mtime_ns = mtime_ns
        self.records = records

    @property
    def cache_key(self) -> tuple[str, int, int]:
        return (str(self.path), self.size, self.mtime_ns)


def _as_rng(rng) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


class ReplayBuffer:
    """Random access to the PSR1 shards of a self-play directory.

    Files are validated once (header + size) and memory-mapped, never read
    fully; features are extracted lazily per shard and kept in an LRU cache
    keyed by ``(path, size, mtime_ns)`` so a rewritten shard is reloaded.  When
    ``cache_dir`` is given the extracted arrays are also persisted there as
    ``.npz`` files named after that key, so later processes skip extraction.

    :meth:`sample_batch` draws uniformly over all records and returns torch
    tensors on the CPU.
    """

    def __init__(
        self,
        shard_dir: str | os.PathLike[str],
        *,
        cache_dir: str | os.PathLike[str] | None = None,
        capacity: int = 4,
        blend: float = DEFAULT_BLEND,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        if not self.shard_dir.is_dir():
            raise FileNotFoundError(f"shard directory not found: {self.shard_dir}")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.capacity = max(1, int(capacity))
        self.blend = float(blend)
        self._lru: OrderedDict[tuple[str, int, int], dict[str, np.ndarray]] = (
            OrderedDict()
        )
        #: Generator used when ``sample_batch`` is called without one, so a
        #: sampling loop does not build a new generator for every batch.
        self._rng = np.random.default_rng()
        self._shards = [
            shard
            for shard in (self._scan(path) for path in sorted(self.shard_dir.glob("*.bin")))
            if shard.records
        ]
        sizes = np.array([shard.records for shard in self._shards], dtype=np.int64)
        self._ends = np.cumsum(sizes)
        self._starts = self._ends - sizes
        self._size = int(self._ends[-1]) if self._shards else 0

    # -- scanning ---------------------------------------------------------

    def _scan(self, path: Path) -> _Shard:
        stat = path.stat()
        with path.open("rb") as handle:
            header = handle.read(RECORD_HEADER_SIZE)
        if len(header) < RECORD_HEADER_SIZE:
            raise ValueError(f"{path}: too short to be a PSR1 shard")
        if header[:4] != RECORD_MAGIC:
            raise ValueError(f"{path}: bad magic {header[:4]!r}")
        version = struct.unpack("<I", header[4:8])[0]
        if version != RECORD_VERSION:
            raise ValueError(f"{path}: unsupported record version {version}")
        # A shard may be appended to while self-play runs: keep whole records.
        records = (stat.st_size - RECORD_HEADER_SIZE) // RECORD_SIZE
        return _Shard(path, stat.st_size, stat.st_mtime_ns, records)

    # -- public surface ---------------------------------------------------

    def __len__(self) -> int:
        return self._size

    @property
    def shard_files(self) -> list[Path]:
        """The validated shard files, in directory order."""
        return [shard.path for shard in self._shards]

    def shard_batches(self) -> Iterable[dict[str, np.ndarray]]:
        """Yield the cached arrays of every shard, in directory order."""
        for shard in self._shards:
            yield self._load_shard(shard)

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator | int | None = None
    ) -> dict[str, "torch.Tensor"]:
        """Sample ``batch_size`` records uniformly and return CPU torch tensors.

        Keys: ``features`` (long ``[B, 64]``), ``counts`` (long ``[B, 2]``,
        per-half valid counts),
        ``value_target`` (float32 ``[B]``), ``policy_target`` (long ``[B]``),
        ``result`` (int8 ``[B]``), ``score`` (int16 ``[B]``).
        """
        import torch  # local import: decoding and stats do not need torch

        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if not self._shards:
            raise ValueError(f"no records found in {self.shard_dir}")

        arrays = self._sample_arrays(batch_size, self._rng if rng is None else rng)
        return {
            "features": torch.from_numpy(arrays["features"]),
            "counts": torch.from_numpy(arrays["counts"]),
            "value_target": torch.from_numpy(arrays["value_target"]),
            "policy_target": torch.from_numpy(arrays["policy_target"]),
            "result": torch.from_numpy(arrays["result"]),
            "score": torch.from_numpy(arrays["score"]),
        }

    def prefetch(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator | int | None = None,
        depth: int = 1,
    ) -> Iterable[dict[str, "torch.Tensor"]]:
        """Yield ``sample_batch`` results while the next batch is prepared.

        A background thread keeps ``depth`` batches queued, so shard loading
        and feature gathering overlap with whatever the consumer does with
        the previous batch (typically the model forward/backward pass).  The
        generator owns its generator of random draws; stop consuming it (or
        close it) to stop the worker.
        """
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        worker_rng = _as_rng(rng)
        pending: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        stop = threading.Event()

        def worker() -> None:
            try:
                while not stop.is_set():
                    batch = self.sample_batch(batch_size, worker_rng)
                    while not stop.is_set():
                        try:
                            pending.put(batch, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # surface it on the consumer side
                while not stop.is_set():
                    try:
                        pending.put(exc, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        thread = threading.Thread(target=worker, daemon=True, name="pawnstorm-prefetch")
        thread.start()
        try:
            while True:
                try:
                    item = pending.get(timeout=0.5)
                except queue.Empty:
                    if not thread.is_alive():  # worker died without a result
                        raise RuntimeError(
                            "prefetch worker stopped unexpectedly"
                        ) from None
                    continue
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join(timeout=5.0)

    def _sample_arrays(
        self, batch_size: int, rng: np.random.Generator | int
    ) -> dict[str, np.ndarray]:
        """Gather ``batch_size`` random rows from the shard caches as numpy."""
        draws = _as_rng(rng).integers(0, self._size, size=batch_size)
        shard_ids = np.searchsorted(self._ends, draws, side="right")
        local = draws - self._starts[shard_ids]

        features = np.empty((batch_size, 64), dtype=np.int64)
        counts = np.empty((batch_size, 2), dtype=np.int64)
        value_target = np.empty(batch_size, dtype=np.float32)
        policy_target = np.empty(batch_size, dtype=np.int64)
        result = np.empty(batch_size, dtype=np.int8)
        score = np.empty(batch_size, dtype=np.int16)

        for shard_id in np.unique(shard_ids):
            where = np.flatnonzero(shard_ids == shard_id)
            rows = local[where]
            arrays = self._load_shard(self._shards[shard_id])
            features[where] = arrays["features"][rows]
            counts[where] = arrays["counts"][rows]
            value_target[where] = arrays["value_target"][rows]
            policy_target[where] = arrays["policy_target"][rows]
            result[where] = arrays["result"][rows]
            score[where] = arrays["score"][rows]

        return {
            "features": features,
            "counts": counts,
            "value_target": value_target,
            "policy_target": policy_target,
            "result": result,
            "score": score,
        }

    # -- shard loading / caching -----------------------------------------

    def _load_shard(self, shard: _Shard) -> dict[str, np.ndarray]:
        key = shard.cache_key
        cached = self._lru.get(key)
        if cached is not None:
            self._lru.move_to_end(key)
            return cached
        arrays = self._read_cache(shard) if self.cache_dir is not None else None
        if arrays is None:
            arrays = self._extract(shard)
            if self.cache_dir is not None:
                self._write_cache(shard, arrays)
        self._lru[key] = arrays
        while len(self._lru) > self.capacity:
            self._lru.popitem(last=False)
        return arrays

    def _extract(self, shard: _Shard) -> dict[str, np.ndarray]:
        """Decode one shard from its memmap and extract features chunk-wise."""
        mm = np.memmap(shard.path, dtype=np.uint8, mode="r")
        n = shard.records
        rec = np.frombuffer(
            mm, dtype=RECORD_DTYPE, count=n, offset=RECORD_HEADER_SIZE
        )
        raw = np.frombuffer(
            mm,
            dtype=np.uint8,
            count=n * RECORD_SIZE,
            offset=RECORD_HEADER_SIZE,
        ).reshape(n, RECORD_SIZE)

        features = np.empty((n, 64), dtype=np.uint16)
        counts = np.empty((n, 2), dtype=np.int16)
        for start in range(0, n, FEATURE_CHUNK):
            stop = min(start + FEATURE_CHUNK, n)
            board = _unpack_board(raw[start:stop, :32])
            # Copy: a view would keep the memmap (and its file handle) alive.
            side = rec["side"][start:stop].copy()
            chunk_features, chunk_counts = extract_features(board, side)
            features[start:stop] = chunk_features
            counts[start:stop] = chunk_counts

        # Copies: these views must not keep the memmap alive in the cache.
        result = rec["result"].copy()
        score = rec["score"].copy()
        played = rec["played_move"].copy()
        best = rec["best_move"].copy()
        del mm, rec, raw

        return {
            "features": features,
            "counts": counts,
            "value_target": value_targets(result, score, self.blend),
            "policy_target": policy_targets(played, best).astype(np.uint16),
            "result": result,
            "score": score,
        }

    def _cache_path(self, shard: _Shard) -> Path:
        digest = hashlib.sha1(
            f"{shard.path}|{shard.size}|{shard.mtime_ns}".encode("utf-8")
        ).hexdigest()[:16]
        assert self.cache_dir is not None
        return self.cache_dir / f"{shard.path.stem}-{digest}.npz"

    def _write_cache(self, shard: _Shard, arrays: dict[str, np.ndarray]) -> None:
        path = self._cache_path(shard)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez(
                handle,
                n_records=np.int64(shard.records),
                size=np.int64(shard.size),
                mtime_ns=np.int64(shard.mtime_ns),
                path=str(shard.path),
                **arrays,
            )
        os.replace(tmp, path)

    def _read_cache(self, shard: _Shard) -> dict[str, np.ndarray] | None:
        path = self._cache_path(shard)
        if not path.exists():
            return None
        try:
            with np.load(path) as npz:
                if (
                    int(npz["n_records"]) != shard.records
                    or int(npz["size"]) != shard.size
                    or int(npz["mtime_ns"]) != shard.mtime_ns
                    or str(npz["path"]) != str(shard.path)
                ):
                    return None
                arrays = {name: npz[name] for name in _CACHE_ARRAYS}
        except (OSError, ValueError, KeyError, EOFError):
            return None  # a corrupt cache is only a cache miss
        if arrays["features"].shape != (shard.records, 64):
            return None
        return arrays


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _print_stats(buffer: ReplayBuffer) -> None:
    total = len(buffer)
    print(f"Shard directory: {buffer.shard_dir}")
    print(f"Files: {len(buffer.shard_files)}  Records: {total}")
    if total == 0:
        return

    histogram = np.zeros(2 * HALF_WIDTH + 2, dtype=np.int64)
    value_sum = value_sq = 0.0
    value_min, value_max = np.inf, -np.inf
    score_sum = 0.0
    score_min, score_max = np.inf, -np.inf
    wins = draws = losses = 0

    for arrays in buffer.shard_batches():
        counts = arrays["counts"].astype(np.int64).sum(axis=1)
        bins = np.bincount(counts)
        histogram[: bins.size] += bins
        value = arrays["value_target"].astype(np.float64)
        value_sum += float(value.sum())
        value_sq += float(np.square(value).sum())
        value_min = min(value_min, float(value.min()))
        value_max = max(value_max, float(value.max()))
        score = arrays["score"].astype(np.float64)
        score_sum += float(score.sum())
        score_min = min(score_min, float(score.min()))
        score_max = max(score_max, float(score.max()))
        result = arrays["result"]
        wins += int((result > 0).sum())
        draws += int((result == 0).sum())
        losses += int((result < 0).sum())

    positions = np.nonzero(histogram)[0]
    mean_count = float((positions * histogram[positions]).sum() / total)
    print(
        f"Feature counts: mean={mean_count:.2f} "
        f"min={int(positions[0])} max={int(positions[-1])}"
    )
    print("  count : records")
    for count in positions:
        print(f"  {int(count):5d} : {int(histogram[count])}")

    value_mean = value_sum / total
    value_std = max(0.0, value_sq / total - value_mean * value_mean) ** 0.5
    print(
        f"Value target: mean={value_mean:.2f} std={value_std:.2f} "
        f"min={value_min:.1f} max={value_max:.1f}"
    )
    print(f"Result: wins={wins} draws={draws} losses={losses}")
    print(
        f"Score: mean={score_sum / total:.2f} "
        f"min={score_min:.0f} max={score_max:.0f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pawnstorm_trainer.data",
        description="Inspect PSR1 self-play shards used by the Pawnstorm trainer.",
    )
    parser.add_argument(
        "--shards", required=True, metavar="DIR", help="directory with PSR1 *.bin shards"
    )
    parser.add_argument(
        "--stats", action="store_true", help="print feature-count and target statistics"
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="persist extracted features there as .npz",
    )
    parser.add_argument(
        "--blend",
        type=float,
        default=DEFAULT_BLEND,
        help=f"value-target blend between result and score (default {DEFAULT_BLEND})",
    )
    args = parser.parse_args(argv)

    buffer = ReplayBuffer(args.shards, cache_dir=args.cache_dir, blend=args.blend)
    if args.stats:
        _print_stats(buffer)
    else:
        print(
            f"Files: {len(buffer.shard_files)}  Records: {len(buffer)}  "
            f"({buffer.shard_dir})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
