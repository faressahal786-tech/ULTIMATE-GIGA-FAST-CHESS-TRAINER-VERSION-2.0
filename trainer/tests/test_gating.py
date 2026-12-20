"""Boundary tests for the generation gate (pure decision logic)."""

from __future__ import annotations

import unittest

from pawnstorm_trainer.gating import GateDecision, decide


class TestDecide(unittest.TestCase):
    def test_zero_games_is_rejected(self):
        decision = decide(0.0, 0.0, 0)
        self.assertFalse(decision.accept)
        self.assertIn("no games", decision.reason)
        self.assertEqual(decision.elo_lower, 0.0)

    def test_negative_games_is_rejected(self):
        self.assertFalse(decide(500.0, 10.0, -3).accept)

    def test_zero_games_rejected_even_with_min_games_zero(self):
        self.assertFalse(decide(500.0, 10.0, 0, min_games=0).accept)

    def test_enough_games_accepts_above_threshold(self):
        decision = decide(60.0, 20.0, 100, min_games=50, threshold=0.0)
        self.assertTrue(decision.accept)
        self.assertAlmostEqual(decision.elo_lower, 40.0)

    def test_enough_games_rejects_when_lower_bound_equals_threshold(self):
        # lower = 20 - 20 = 0, and 0 > 0 is false: the threshold is strict.
        decision = decide(20.0, 20.0, 100)
        self.assertFalse(decision.accept)
        self.assertEqual(decision.elo_lower, 0.0)

    def test_enough_games_rejects_below_named_threshold(self):
        self.assertFalse(decide(30.0, 10.0, 100, threshold=25.0).accept)
        self.assertTrue(decide(30.0, 10.0, 100, threshold=15.0).accept)

    def test_min_games_boundary_changes_branch(self):
        # 50 games (== min_games): lower bound 5 > 0 -> accept.
        self.assertTrue(decide(15.0, 10.0, 50, min_games=50).accept)
        # 49 games: 15 Elo is not > 2 * 10, so the weak-evidence branch rejects.
        self.assertFalse(decide(15.0, 10.0, 49, min_games=50).accept)

    def test_few_games_strong_evidence_accepts(self):
        decision = decide(50.0, 10.0, 10)
        self.assertTrue(decision.accept)
        self.assertIn("strong evidence", decision.reason)

    def test_few_games_weak_evidence_rejects(self):
        decision = decide(25.0, 20.0, 10)
        self.assertFalse(decision.accept)
        self.assertIn("weak evidence", decision.reason)

    def test_few_games_needs_elo_above_threshold(self):
        # 5 > 2*2 but not > threshold 10.
        self.assertFalse(decide(5.0, 2.0, 10, threshold=10.0).accept)
        self.assertTrue(decide(5.0, 2.0, 10, threshold=4.0).accept)

    def test_few_games_two_error_boundary_is_strict(self):
        # elo == 2 * err is not "> 2 * err".
        self.assertFalse(decide(20.0, 10.0, 10).accept)
        self.assertTrue(decide(20.1, 10.0, 10).accept)

    def test_negative_error_is_clamped(self):
        decision = decide(10.0, -5.0, 100)
        self.assertEqual(decision.elo_lower, 10.0)
        self.assertTrue(decision.accept)

    def test_elo_lower_is_elo_minus_error(self):
        self.assertAlmostEqual(decide(33.3, 12.0, 100).elo_lower, 21.3)

    def test_deterministic(self):
        self.assertEqual(decide(12.5, 7.5, 80), decide(12.5, 7.5, 80))

    def test_decision_is_a_gate_decision(self):
        self.assertIsInstance(decide(1.0, 0.5, 10), GateDecision)


if __name__ == "__main__":
    unittest.main()
