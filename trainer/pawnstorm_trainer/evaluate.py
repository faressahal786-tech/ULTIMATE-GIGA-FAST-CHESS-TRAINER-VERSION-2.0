"""Match evaluation helpers for the Pawnstorm orchestrator.

This module turns a :class:`~pawnstorm_trainer.selfplay.MatchResult` (a
candidate generation against the current best) into a dashboard-ready
record and keeps the cumulative best Elo up to date.  It is deliberately
thin: the games themselves are played by
:func:`pawnstorm_trainer.selfplay.run_match`, which also appends the raw
line to ``matches.jsonl`` - nothing here launches the engine.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

from .gating import GateDecision
from .selfplay import MatchResult, elo_from_score, run_match

__all__ = [
    "MatchSummary",
    "colors_balanced",
    "estimate_elo",
    "estimate_elo_err",
    "evaluate_generation",
    "summarize_match",
    "update_best_elo",
]


def estimate_elo(score: float) -> float:
    """Elo difference implied by a match ``score`` (see ``selfplay.elo_from_score``)."""
    return elo_from_score(float(score))


def estimate_elo_err(score: float, games: int) -> float:
    """Approximate 95%-level standard error of the Elo estimate.

    Same formula as the Rust arena: ``(400 / ln 10) * sqrt(1 / (s (1-s) n))``
    with ``s`` clamped away from 0 and 1 and ``n`` at least 1.
    """
    n = max(1, int(games))
    s = min(max(float(score), 1e-9), 1.0 - 1e-9)
    return (400.0 / math.log(10.0)) * math.sqrt(1.0 / (s * (1.0 - s) * n))


def colors_balanced(games: int) -> bool:
    """True when both colors were played.

    The arena alternates colors by game id (even ids: A is white), so two
    games already give each side one game as white and one as black.
    """
    return int(games) >= 2


def update_best_elo(previous_best: float, elo: float, accepted: bool) -> float:
    """Cumulative best Elo after a match.

    ``elo`` is relative to the current best, so an accepted candidate moves
    the best to ``previous_best + elo``; a rejected one leaves it unchanged.

    Note: this intentionally does not clamp at ``previous_best`` - an
    accepted candidate is the new best by definition, and keeping the plain
    sum makes the value reproducible from the match history.
    """
    best = float(previous_best)
    return best + float(elo) if accepted else best


@dataclass
class MatchSummary:
    """One evaluation match, flattened into JSON-friendly fields."""

    gen: int
    opponent: int
    games: int
    wins: int
    losses: int
    draws: int
    score: float
    elo: float
    elo_err: float
    elo_lower: float
    best_elo: float
    accepted: bool
    gate_reason: str
    colors_balanced: bool
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return asdict(self)


def summarize_match(
    gen: int,
    opponent: int,
    match: MatchResult,
    *,
    gate: GateDecision | None = None,
    previous_best_elo: float = 0.0,
) -> dict:
    """Build the record dict for one candidate-vs-best match.

    Args:
        gen: candidate generation.
        opponent: the best generation it played against.
        match: result returned by :func:`selfplay.run_match`.
        gate: optional gate decision; when accepted the cumulative best
            Elo moves to ``previous_best_elo + match.elo``.
        previous_best_elo: cumulative best Elo before this match.

    Returns:
        A plain dict (see :class:`MatchSummary`) with ``elo``, error bar,
        score, games, ``colors_balanced`` and the updated ``best_elo``.
    """
    accepted = bool(gate.accept) if gate is not None else False
    summary = MatchSummary(
        gen=int(gen),
        opponent=int(opponent),
        games=int(match.games),
        wins=int(match.a_wins),
        losses=int(match.b_wins),
        draws=int(match.draws),
        score=float(match.score),
        elo=float(match.elo),
        elo_err=float(match.elo_err),
        elo_lower=float(match.elo - match.elo_err),
        best_elo=update_best_elo(previous_best_elo, match.elo, accepted),
        accepted=accepted,
        gate_reason=gate.reason if gate is not None else "no gate decision",
        colors_balanced=colors_balanced(match.games),
    )
    return summary.as_dict()


def evaluate_generation(
    cfg,
    gen: int,
    opponent: int,
    weights,
    opponent_weights,
    run_dir,
    games: int | None = None,
    depth: int | None = None,
    openings=None,
) -> MatchResult:
    """Play one evaluation match (thin wrapper around ``selfplay.run_match``)."""
    return run_match(
        cfg,
        gen,
        opponent,
        weights,
        opponent_weights,
        run_dir,
        games=games,
        depth=depth,
        openings=openings,
    )
