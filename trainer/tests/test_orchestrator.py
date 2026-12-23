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
import warnings
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from pawnstorm_trainer import metrics, orchestrator, selfplay
from pawnstorm_trainer.config import TrainerConfig, normalize_device, resolve_device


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


class DeviceResolutionTests(unittest.TestCase):
    """``resolve_device`` with CUDA availability monkeypatched both ways."""

    def _resolve(self, device, available, **kwargs):
        with mock.patch("torch.cuda.is_available", return_value=available):
            return resolve_device(device, **kwargs)

    def test_auto_picks_cuda_when_available(self):
        self.assertEqual(self._resolve("auto", True), "cuda")
        self.assertEqual(self._resolve("auto", False), "cpu")

    def test_cpu_is_always_cpu(self):
        for available in (True, False):
            self.assertEqual(self._resolve("cpu", available), "cpu")

    def test_cuda_and_gpu_alias(self):
        for device in ("cuda", "gpu", "GPU"):
            self.assertEqual(self._resolve(device, True), "cuda")
        self.assertEqual(self._resolve("cuda:1", True), "cuda:1")

    def test_explicit_cuda_falls_back_with_warning(self):
        for device in ("cuda", "gpu"):
            with mock.patch("torch.cuda.is_available", return_value=False):
                with self.assertWarns(UserWarning):
                    self.assertEqual(resolve_device(device), "cpu")

    def test_auto_falls_back_silently(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(resolve_device("auto"), "cpu")
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])

    def test_unknown_device_rejected(self):
        for available in (True, False):
            with mock.patch("torch.cuda.is_available", return_value=available):
                with self.assertRaises(ValueError):
                    resolve_device("tpu")

    def test_normalize_device(self):
        self.assertEqual(normalize_device(None), "auto")
        self.assertEqual(normalize_device("GPU"), "cuda")
        self.assertEqual(normalize_device(" cpu "), "cpu")
        self.assertEqual(normalize_device("cuda:0"), "cuda:0")


class DeviceConfigTests(unittest.TestCase):
    """The device choice survives JSON and legacy ``use_gpu`` configs."""

    def test_json_roundtrip_of_device_choice(self):
        for choice in ("auto", "cpu", "cuda", "gpu"):
            cfg = TrainerConfig(device=choice, use_gpu=True)
            restored = TrainerConfig.from_json(cfg.to_json())
            self.assertEqual(restored, cfg)
            self.assertEqual(restored.device, cfg.device)
            self.assertEqual(restored.use_gpu, cfg.use_gpu)

    def test_default_config_roundtrip(self):
        cfg = TrainerConfig()
        self.assertEqual(TrainerConfig.from_json(cfg.to_json()), cfg)

    def test_legacy_use_gpu_json_still_works(self):
        self.assertEqual(
            TrainerConfig.from_json({"device": "cpu", "use_gpu": True}).device, "cuda"
        )
        self.assertEqual(
            TrainerConfig.from_json({"device": "cuda", "use_gpu": False}).device, "cpu"
        )

    def test_device_is_authoritative_without_legacy_flag(self):
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(TrainerConfig(device="auto").resolved_device, "cuda")
            self.assertEqual(TrainerConfig(device="gpu").resolved_device, "cuda")
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(TrainerConfig(device="auto").resolved_device, "cpu")
            with self.assertWarns(UserWarning):
                self.assertEqual(TrainerConfig(device="cuda").resolved_device, "cpu")

    def test_set_device_keeps_legacy_flag_in_sync(self):
        cfg = TrainerConfig()
        self.assertEqual(cfg.set_device("gpu"), "cuda")
        self.assertTrue(cfg.use_gpu)
        self.assertEqual(cfg.set_device("cpu"), "cpu")
        self.assertFalse(cfg.use_gpu)
        with self.assertRaises(ValueError):
            cfg.set_device("tpu")


class OrchestratorDeviceCliTests(unittest.TestCase):
    def test_parser_accepts_every_device_choice(self):
        parser = orchestrator.build_parser()
        for choice in ("auto", "cpu", "cuda", "gpu"):
            self.assertEqual(parser.parse_args(["--device", choice]).device, choice)

    def test_parser_rejects_garbage_device(self):
        parser = orchestrator.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["--device", "tpu"])

    def test_configure_device_applies_cli_choice(self):
        cfg = TrainerConfig()
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(orchestrator._configure_device(cfg, "auto"), "cpu")
        self.assertEqual(cfg.device, "auto")
        with mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(orchestrator._configure_device(cfg, "gpu"), "cuda")
        self.assertEqual(cfg.device, "cuda")
        # No CLI choice: the config's own (CPU-safe) default is kept.
        self.assertEqual(orchestrator._configure_device(TrainerConfig(), None), "cpu")


class OrchestratorStateDeviceTests(unittest.TestCase):
    """state.json records the resolved device, not the raw choice."""

    def _bootstrap(self, cfg: TrainerConfig, tmp: str) -> dict:
        run_dir = Path(tmp) / "run"
        orch = orchestrator.Orchestrator(cfg, run_dir)
        with mock.patch.object(orchestrator, "save_checkpoint"), \
                mock.patch.object(
                    orchestrator.Orchestrator,
                    "export_model",
                    return_value={"file_size": 0},
                ):
            orch.bootstrap()
        return metrics.read_state(run_dir)

    def test_bootstrap_records_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = self._bootstrap(TrainerConfig(), tmp)
        self.assertEqual(state["device"], "cpu")

    def test_bootstrap_records_auto_as_cuda_when_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("torch.cuda.is_available", return_value=True):
                state = self._bootstrap(TrainerConfig(device="auto"), tmp)
        self.assertEqual(state["device"], "cuda")

    def test_train_generation_passes_resolved_device_and_amp(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = TrainerConfig(device="auto", amp=True)
            orch = orchestrator.Orchestrator(cfg, Path(tmp) / "run")
            orch.ensure_dirs()
            captured = {}

            class FakeBuffer:
                def __init__(self, *args, **kwargs):
                    pass

                def __len__(self):
                    return 4

                def sample_batch(self, size, rng):
                    return {}

            def fake_train(model, batches, train_cfg, on_metrics=None):
                next(iter(batches))  # the batch generator must be consumable
                captured["cfg"] = train_cfg
                return {"step": 1, "loss": 0.0, "device": "cuda"}

            with mock.patch.object(orchestrator, "ReplayBuffer", FakeBuffer), \
                    mock.patch.object(orchestrator, "train", fake_train), \
                    mock.patch.object(
                        orchestrator.Orchestrator, "load_model", return_value=nn.Linear(1, 1)
                    ), \
                    mock.patch("torch.cuda.is_available", return_value=True):
                orch.train_generation(1, 0)

            self.assertEqual(captured["cfg"].device, "cuda")
            self.assertTrue(captured["cfg"].amp)


if __name__ == "__main__":
    unittest.main()
