from pathlib import Path
import tempfile
import unittest

from freqmind.config import Config
from freqmind.trace import fit, transitions


def row(i):
    return (f"ts={1700000000+3*i} train_samples={i} app_changed=0 mode=ai train=1 screen=on "
            "interval_s=3 cpu_pct=60 gpu_pct=65 prev_cpu_pct=60 prev_gpu_pct=65 "
            "cpu_ratio_pct=45 gpu_ratio_pct=50 cpu_util_pct=40 gpu_util_pct=30 "
            "cpu_temp_decic=510 gpu_temp_decic=470 charging=0 "
            "battery_current_now=-450000 battery_voltage_now=4000000")


class TraceTest(unittest.TestCase):
    def test_boundaries(self):
        for change in ["train=0", "cpu_util_pct=-1", "gpu_util_pct=-1", "screen=off",
                       "mode=turbo", "gpu_temp_decic=880", "cpu_temp_decic=-1", "interval_s=a"]:
            with self.subTest(change=change):
                lines = [row(0), row(1) + " " + change, row(2)]
                self.assertEqual(list(transitions(lines, Config())), [])
        for change in ["app_changed=1", "prev_cpu_pct=55", "train_samples=5", "ts=1700000100", "ts=1700000001"]:
            self.assertEqual(list(transitions([row(0), row(1) + " " + change], Config())), [])
        (_, watts), = transitions([row(0), row(1)], Config())
        self.assertAlmostEqual(watts, 1.8)
        with self.assertRaises(ValueError):
            fit([row(0), row(1)])

    def test_declines_candidate_without_validation_gain(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "rejected.npz"
            with patch("freqmind.trace.DQNAgent.learn"):
                result = fit([row(i) for i in range(101)], out)
            self.assertEqual(result["td_mae_before"], result["td_mae_after"])
            self.assertFalse(result["passed"])
            self.assertFalse(out.exists())

    def test_candidate_is_private_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "local.npz"
            lines = [row(i) for i in range(101)]
            report = fit(lines, p)
            self.assertEqual(report["accepted_samples"], 100)
            self.assertEqual(report["validation"], 19)
            self.assertEqual(report["updates"], 20)
            self.assertTrue(report["saved"])
            self.assertEqual(Config.for_policy(p), Config())
            with self.assertRaises(FileExistsError):
                fit(lines, p)
            with self.assertRaises(ValueError):
                fit(lines, Path(__file__).parents[1] / "artifacts"/"test.npz")
