"""Tests for the training orchestrator.

The end-to-end smoke test needs the built engine binary and is skipped
otherwise.  It runs one full generation with tiny settings:

* 2 self-play games, 2 workers, depth 2, 8 MiB hash,
* 2 training steps of batch 4,
* 2 evaluation games at depth 2, no dashboard.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from pawnstorm_trainer import metrics, orchestrator, selfplay
from pawnstorm_trainer.config import TrainerConfig


def engine_available() -> bool:
    try:
        selfplay.engine_exe()
    except FileNotFoundError:
        return False
    return True


class TestControlFile(unittest.TestCase):
    def test_stop_is_consumed_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            orch = orchestrator.Orchestrator(TrainerConfig(), run_dir)
            orch.ensure_dirs()
            orch.state = {
                "status": "running",
                "gen": 0,
                "best_gen": 0,
                "best_elo": 0.0,
            }
            metrics.write_control(run_dir, metrics.make_control("stop"))
            self.assertEqual(orch.handle_control(), "stop")
            control = metrics.read_control(run_dir)
            self.assertFalse(
                any(bool(control.get(name)) for name in metrics.CONTROL_ACTIONS)
            )
            self.assertEqual(metrics.read_state(run_dir)["status"], "stopped")


@unittest.skipUnless(engine_available(), "engine binary not built")
class TestOrchestratorSmoke(unittest.TestCase):
    def test_one_generation_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            cfg_path = root / "tiny.json"
            TrainerConfig(
                games_per_gen=2,
                selfplay_workers=2,
                hash_mb=8,
                search_depth=2,
                max_plies=80,
                eval_games=2,
                eval_depth=2,
                batch_size=4,
                epochs_per_gen=1,
                seed=3,
            ).save(cfg_path)

            started = time.perf_counter()
            rc = orchestrator.main(
                [
                    "--run-dir",
                    str(run_dir),
                    "--config",
                    str(cfg_path),
                    "--generations",
                    "1",
                    "--games",
                    "2",
                    "--steps",
                    "2",
                    "--eval-games",
                    "2",
                    "--no-dashboard",
                ]
            )
            elapsed = time.perf_counter() - started

            self.assertEqual(rc, 0)
            self.assertLess(elapsed, 180.0, f"smoke run took {elapsed:.1f}s")

            models = run_dir / "models"
            self.assertTrue((models / "gen000.pt").is_file())
            self.assertTrue((models / "gen000.psw").is_file())
            for suffix in (".pt", ".psw", ".json"):
                self.assertTrue(
                    (models / f"gen001{suffix}").is_file(),
                    f"missing gen001{suffix}",
                )

            shards = sorted((run_dir / "selfplay" / "gen001").glob("*.bin"))
            self.assertTrue(shards, "no self-play shards written")
            self.assertTrue(list((run_dir / "replay").glob("*.bin")))

            records = metrics.read_metrics_tail(run_dir)
            self.assertTrue(records, "metrics.jsonl is empty")
            phases = {record.get("phase") for record in records}
            for phase in ("selfplay", "replay", "train", "eval"):
                self.assertIn(phase, phases)
            selfplay_metric = next(r for r in records if r.get("phase") == "selfplay")
            self.assertEqual(selfplay_metric["games"], 2)
            self.assertGreater(selfplay_metric["positions_total"], 0)
            eval_metric = next(r for r in records if r.get("phase") == "eval")
            self.assertEqual(eval_metric["eval_games"], 2)
            self.assertIn("gate_accept", eval_metric)
            self.assertIn("elo", eval_metric)

            state = metrics.read_state(run_dir)
            self.assertEqual(state["gen"], 1)
            self.assertIn("best_gen", state)
            self.assertIn("best_elo", state)
            self.assertEqual(state["status"], "stopped")

            matches = [
                json.loads(line)
                for line in (run_dir / "matches.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["games"], 2)
            self.assertEqual(matches[0]["gen_a"], 1)
            self.assertEqual(matches[0]["gen_b"], 0)
            self.assertIn("elo_diff", matches[0])

            model_json = json.loads((models / "gen001.json").read_text())
            self.assertIsNotNone(model_json.get("eval"))
            self.assertIn("fit", model_json)


if __name__ == "__main__":
    unittest.main()
