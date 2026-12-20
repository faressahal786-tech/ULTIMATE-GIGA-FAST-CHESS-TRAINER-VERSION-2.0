"""Unit tests for hardware detection and trainer configuration."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Make the trainer package importable no matter where the tests are run from.
_TRAINER_ROOT = Path(__file__).resolve().parents[1]
if str(_TRAINER_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRAINER_ROOT))

from pawnstorm_trainer.config import (  # noqa: E402
    TT_MEMORY_FRACTION,
    TrainerConfig,
    default_config,
    recommended_for,
)
from pawnstorm_trainer.hardware import GIB, HardwareInfo, detect, summary  # noqa: E402


def make_hardware(**overrides) -> HardwareInfo:
    """A fully populated HardwareInfo for tests that do not touch real hardware."""
    values = dict(
        cpu_name="Test CPU",
        physical_cores=8,
        logical_cores=16,
        ram_total_bytes=16 * GIB,
        ram_available_bytes=8 * GIB,
        gpu_name=None,
        gpu_vram_bytes=None,
        os_name="TestOS",
        machine="x86_64",
    )
    values.update(overrides)
    return HardwareInfo(**values)


class HardwareDetectionTests(unittest.TestCase):
    def test_detect_returns_sane_values(self) -> None:
        hw = detect()
        self.assertIsInstance(hw, HardwareInfo)
        self.assertTrue(hw.cpu_name)
        self.assertTrue(hw.os_name)
        self.assertIsNotNone(hw.logical_cores)
        self.assertGreaterEqual(hw.logical_cores, 1)

        if hw.physical_cores is not None:
            self.assertGreaterEqual(hw.physical_cores, 1)
            self.assertLessEqual(hw.physical_cores, hw.logical_cores)
        self.assertGreaterEqual(hw.core_count, 1)

        if hw.ram_total_bytes is not None:
            self.assertGreater(hw.ram_total_bytes, 0)
            if hw.ram_available_bytes is not None:
                self.assertGreaterEqual(hw.ram_available_bytes, 0)
                self.assertLessEqual(hw.ram_available_bytes, hw.ram_total_bytes)

        if hw.gpu_name is not None:
            self.assertTrue(hw.gpu_name)

    @unittest.skipUnless(os.name == "nt", "RAM detection is implemented for Windows")
    def test_detect_finds_ram_on_windows(self) -> None:
        hw = detect()
        self.assertIsNotNone(hw.ram_total_bytes)
        self.assertGreater(hw.ram_total_bytes, 0)

    def test_detect_is_cached(self) -> None:
        self.assertIs(detect(), detect())

    def test_summary_mentions_cpu_and_gpu(self) -> None:
        hw = detect()
        text = summary()
        self.assertIn("CPU", text)
        self.assertIn(hw.cpu_name, text)
        self.assertIn("GPU", text)
        self.assertIn("RAM", text)

    def test_summary_handles_missing_information(self) -> None:
        text = summary(
            HardwareInfo(cpu_name="Ghost CPU", os_name="", machine="")
        )
        self.assertIn("Ghost CPU", text)
        self.assertIn("unknown", text)
        self.assertIn("CPU only", text)


class RecommendedConfigTests(unittest.TestCase):
    def test_workers_are_clamped_to_physical_cores(self) -> None:
        config = recommended_for(make_hardware(physical_cores=2, logical_cores=16))
        self.assertGreaterEqual(config.selfplay_workers, 1)
        self.assertLessEqual(config.selfplay_workers, 2)

    def test_workers_fall_back_to_logical_cores(self) -> None:
        config = recommended_for(make_hardware(physical_cores=None, logical_cores=6))
        self.assertEqual(config.selfplay_workers, 6)

    def test_workers_never_zero_without_any_core_info(self) -> None:
        config = recommended_for(
            make_hardware(physical_cores=None, logical_cores=None, ram_total_bytes=None)
        )
        self.assertGreaterEqual(config.selfplay_workers, 1)

    def test_target_machine_defaults(self) -> None:
        # i5-14400F: 10 cores / 16 threads, 16 GB RAM.
        config = recommended_for(
            make_hardware(physical_cores=10, logical_cores=16, ram_total_bytes=16 * GIB)
        )
        self.assertEqual(config.selfplay_workers, 10)
        self.assertEqual(config.hash_mb, 32)
        self.assertEqual(config.search_threads, 1)
        self.assertEqual(config.device, "cpu")
        self.assertFalse(config.use_gpu)

    def test_hash_memory_stays_within_ram_budget(self) -> None:
        for ram_gib in (2, 4, 8, 16, 64):
            hw = make_hardware(
                physical_cores=16, logical_cores=32, ram_total_bytes=ram_gib * GIB
            )
            config = recommended_for(hw)
            budget = int(ram_gib * GIB * TT_MEMORY_FRACTION)
            self.assertLessEqual(
                config.selfplay_workers * config.hash_mb * 1024 ** 2,
                budget,
                msg=f"TT memory exceeds budget for {ram_gib} GiB RAM",
            )

    def test_recommended_is_cpu_safe_even_with_gpu(self) -> None:
        config = recommended_for(
            make_hardware(gpu_name="Fake GPU", gpu_vram_bytes=12 * GIB)
        )
        self.assertFalse(config.use_gpu)
        self.assertEqual(config.device, "cpu")
        self.assertEqual(config.resolved_device, "cpu")

    def test_recommended_on_real_hardware(self) -> None:
        hw = detect()
        config = recommended_for(hw)
        self.assertGreaterEqual(config.selfplay_workers, 1)
        if hw.physical_cores:
            self.assertLessEqual(config.selfplay_workers, hw.physical_cores)


class ConfigSerializationTests(unittest.TestCase):
    def test_default_config_is_cpu_safe(self) -> None:
        config = default_config()
        self.assertEqual(config.device, "cpu")
        self.assertFalse(config.use_gpu)
        self.assertEqual(config.resolved_device, "cpu")
        self.assertGreaterEqual(config.selfplay_workers, 1)
        self.assertEqual(config.total_hash_mb, config.selfplay_workers * config.hash_mb)

    def test_json_roundtrip(self) -> None:
        config = default_config()
        self.assertEqual(TrainerConfig.from_json(config.to_json()), config)

    def test_json_roundtrip_recommended(self) -> None:
        config = recommended_for(make_hardware(physical_cores=4, ram_total_bytes=8 * GIB))
        restored = TrainerConfig.from_json(config.to_json())
        self.assertEqual(restored, config)

    def test_from_json_accepts_dict(self) -> None:
        config = TrainerConfig.from_json({"selfplay_workers": 3, "hash_mb": 16})
        self.assertEqual(config.selfplay_workers, 3)
        self.assertEqual(config.hash_mb, 16)

    def test_from_json_ignores_unknown_keys(self) -> None:
        config = TrainerConfig.from_json(
            json.dumps({"selfplay_workers": 2, "future_option": True})
        )
        self.assertEqual(config.selfplay_workers, 2)

    def test_from_json_rejects_non_object(self) -> None:
        with self.assertRaises(ValueError):
            TrainerConfig.from_json("[1, 2, 3]")

    def test_save_and_load(self) -> None:
        config = default_config()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "trainer.json"
            saved = config.save(path)
            self.assertTrue(saved.exists())
            self.assertEqual(TrainerConfig.load(saved), config)

    def test_device_is_normalized(self) -> None:
        self.assertEqual(TrainerConfig(device="cuda", use_gpu=False).device, "cpu")
        self.assertEqual(TrainerConfig(device="cpu", use_gpu=True).device, "cuda")
        self.assertEqual(
            TrainerConfig(device="cuda:1", use_gpu=True).resolved_device, "cuda:1"
        )

    def test_invalid_port_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TrainerConfig(dashboard_port=0)
        with self.assertRaises(ValueError):
            TrainerConfig(dashboard_port=70000)


if __name__ == "__main__":
    unittest.main()
