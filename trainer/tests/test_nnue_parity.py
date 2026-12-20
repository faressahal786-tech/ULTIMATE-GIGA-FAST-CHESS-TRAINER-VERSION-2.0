"""Cross-language NNUE parity: Rust integer inference vs Python emulation.

Exports a randomly initialized (but non-trivial) PawnstormNet to a .psw
file, evaluates a set of FEN positions with the Rust engine binary, and
compares against the Python integer emulation of the same weights.

Skipped when the engine binary has not been built.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pawnstorm_trainer.data import extract_features
from pawnstorm_trainer.export import (
    emulate_int_forward,
    fit_scales,
    quantize,
    write_psw,
)
from pawnstorm_trainer.model import PawnstormNet

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "target" / "release" / ("pawnstorm.exe" if os.name == "nt" else "pawnstorm")

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/8/8/8/8/8/8/4K2R b K - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
]

_PIECE_TYPES = {"p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6}


def fen_board(fen: str) -> tuple[np.ndarray, int]:
    """Minimal FEN parser: returns mailbox board [64] and side to move."""
    board = np.zeros(64, dtype=np.uint8)
    placement, side, *_ = fen.split()
    rank, file = 7, 0
    for ch in placement:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            color = 0 if ch.isupper() else 1
            board[rank * 8 + file] = (color << 3) | _PIECE_TYPES[ch.lower()]
            file += 1
    return board, 0 if side == "w" else 1


@unittest.skipUnless(ENGINE.exists(), f"engine binary not built: {ENGINE}")
class NnueParityTests(unittest.TestCase):
    def test_rust_inference_matches_python_emulation(self) -> None:
        torch.manual_seed(7)
        model = PawnstormNet()
        # Make the heads non-trivial so the comparison is meaningful.
        with torch.no_grad():
            model.value_h2.weight.normal_(0, 0.5)
            model.value_h2.bias.normal_(0, 10.0)
            model.policy_h2.weight.normal_(0, 0.5)

        boards, sides = zip(*(fen_board(fen) for fen in FENS))
        board = np.stack(boards)
        side = np.array(sides, dtype=np.uint8)
        features, counts = extract_features(board, side)
        features_t = torch.from_numpy(features.astype(np.int64))
        counts_t = torch.from_numpy(counts.astype(np.int64))

        weights = quantize(model)
        fit_scales(model, weights, features_t, counts_t)
        expected = np.asarray(emulate_int_forward(weights, features_t, counts_t)).reshape(-1)

        with tempfile.TemporaryDirectory() as tmp:
            psw = Path(tmp) / "parity.psw"
            write_psw(weights, psw)
            proc = subprocess.run(
                [str(ENGINE), "evalnnue", str(psw)],
                input="\n".join(FENS) + "\n",
                capture_output=True,
                text=True,
                timeout=120,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        got = np.array([int(x) for x in proc.stdout.split()], dtype=np.int64)

        self.assertEqual(got.shape, expected.shape)
        # The Rust side scales in f32 while the emulation uses f64, so allow
        # a one-centipawn difference from truncation at the boundary.
        diff = np.abs(got - expected)
        self.assertTrue(
            (diff <= 1).all(),
            f"parity mismatch: rust={got.tolist()} python={expected.tolist()}",
        )


if __name__ == "__main__":
    unittest.main()
