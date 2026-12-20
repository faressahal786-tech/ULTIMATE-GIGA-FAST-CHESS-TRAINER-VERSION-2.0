"""Generation gating: decide whether a new generation replaces the best.

The orchestrator evaluates a candidate generation against the current best
with a match (see :mod:`pawnstorm_trainer.evaluate`) and then asks this
module whether the candidate should be promoted.  The rules are pure and
deterministic - no I/O, no engine, no clock - so they are easy to test:

* a match with no games carries no evidence and is always rejected;
* with at least ``min_games`` games the *lower* error bound
  ``elo - elo_err`` must strictly clear ``threshold``;
* with fewer than ``min_games`` games only strong evidence is accepted:
  the point estimate must be more than two standard errors above zero
  *and* strictly above ``threshold``.

A larger error bar therefore makes promotion harder, and the threshold is
always strict (``lower > threshold``, never ``>=``).
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["GateDecision", "decide"]


@dataclass(frozen=True)
class GateDecision:
    """Outcome of one gating decision.

    Attributes:
        accept: whether the candidate should become the new best.
        reason: short human-readable explanation (for logs and the model
            JSON sidecar).
        elo_lower: the pessimistic Elo estimate ``elo - elo_err`` the
            decision was based on (negative error bars are clamped to 0).
    """

    accept: bool
    reason: str
    elo_lower: float


def decide(
    elo: float,
    elo_err: float,
    games: int,
    min_games: int = 50,
    threshold: float = 0.0,
) -> GateDecision:
    """Decide whether a candidate generation should replace the best.

    Args:
        elo: measured Elo difference of the candidate against the best.
        elo_err: standard error of ``elo`` (95% level, as reported by the
            arena); negative values are treated as 0.
        games: number of games the estimate is based on.
        min_games: games needed to trust the lower bound alone.
        threshold: minimum lower bound (Elo) for acceptance.

    Returns:
        A :class:`GateDecision`; ``elo_lower`` is always
        ``elo - max(elo_err, 0)``.
    """
    elo = float(elo)
    error = max(0.0, float(elo_err))
    games = int(games)
    min_games = max(0, int(min_games))
    threshold = float(threshold)
    lower = elo - error

    if games <= 0:
        return GateDecision(False, "no games played: nothing to judge", lower)

    if games >= min_games:
        if lower > threshold:
            return GateDecision(
                True,
                f"{games} games: lower bound {lower:+.1f} Elo > {threshold:+.1f}",
                lower,
            )
        return GateDecision(
            False,
            f"{games} games: lower bound {lower:+.1f} Elo <= {threshold:+.1f}",
            lower,
        )

    # Fewer games than the minimum: demand strong evidence.
    if elo > 2.0 * error and elo > threshold:
        return GateDecision(
            True,
            f"only {games} games but strong evidence: {elo:+.1f} Elo > "
            f"2*err ({2.0 * error:.1f}) and > {threshold:+.1f}",
            lower,
        )
    return GateDecision(
        False,
        f"only {games} games (< {min_games}) and weak evidence: "
        f"{elo:+.1f} Elo vs error {error:.1f}",
        lower,
    )
