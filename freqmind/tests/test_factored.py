"""分路训练、端侧动作表和已交付模型的回归检查。"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from freqmind.artifacts import (ARTIFACTS, DEFAULT_MODEL_CARD, DEFAULT_POLICY_TXT,
                                build_model_card, resolve_policy_npz, sha256_file)
from freqmind.config import Config, LEGACY_CPU_LEVELS, LEGACY_GPU_LEVELS, num_actions
from freqmind.export import export_policy, net_from_policy
from freqmind.factored import AXIS_FEATURES, merge_axes, train_factored
from freqmind.features import FEATURE_DIM
from freqmind.model import DuelingMLP, load_net
from freqmind.safety import SafetyShield


class FactoredTest(unittest.TestCase):
    def test_joint_action_scores_equal_sum(self):
        cpu = DuelingMLP(8, 12, 6, seed=2)
        gpu = DuelingMLP(8, 12, 5, seed=3)
        # Nonzero biases catch lost or double-counted offsets during merging.
        for net in (cpu, gpu):
            net.bv[0] = 0.4
            net.ba[:] = np.arange(net.ba.size) * 0.1
        x = np.random.default_rng(17).standard_normal((37, FEATURE_DIM)).astype(np.float32)
        left = cpu.forward(x[:, AXIS_FEATURES[0]])[0]
        right = gpu.forward(x[:, AXIS_FEATURES[1]])[0]
        expected = left[:, :, None] + right[:, None, :]
        actual = merge_axes(cpu, gpu).forward(x)[0]
        np.testing.assert_allclose(actual, expected.reshape(len(x), -1), rtol=2e-6, atol=2e-6)

    def test_small_training_is_reproducible(self):
        cfg = Config(hidden=12, sim_episode_len=7, batch=4, target_sync=3)
        first = train_factored(cfg, samples=50, updates=12, seed=4)
        second = train_factored(cfg, samples=50, updates=12, seed=4)
        for p, other, target in zip(first.q.params, second.q.params, first.target.params):
            self.assertTrue(np.isfinite(p).all())
            np.testing.assert_array_equal(p, other)
            np.testing.assert_array_equal(p, target)
        np.testing.assert_array_equal(first.q.W1[12:15], 0)
        self.assertEqual(first.n_actions, num_actions())

    def test_reject_invalid_training(self):
        for cfg in (Config(hidden=7), Config(dueling=False), Config(double_dqn=False)):
            with self.assertRaises(ValueError):
                train_factored(cfg, samples=5, updates=2)
        with self.assertRaises(ValueError):
            train_factored(Config(), samples=0)

    def test_new_and_old_policy_grid(self):
        old = Config.for_policy(Path(ARTIFACTS) / "policy_v170.npz")
        new = Config.for_policy(resolve_policy_npz())
        self.assertEqual((old.cpu_levels, old.gpu_levels), (LEGACY_CPU_LEVELS, LEGACY_GPU_LEVELS))
        self.assertEqual(old.device_lr, 5e-5)
        self.assertEqual(new, Config())
        self.assertNotEqual(old.gpu_levels, new.gpu_levels)
        with tempfile.TemporaryDirectory() as root:
            txt = str(Path(root) / "policy.txt")
            export_policy(load_net(resolve_policy_npz()), old, txt)
            with self.assertRaisesRegex(ValueError, "动作网格"):
                build_model_card(resolve_policy_npz(), txt, None, str(Path(root) / "model.json"))

    def test_export_matches_checkpoint(self):
        path = resolve_policy_npz()
        net, meta = net_from_policy(DEFAULT_POLICY_TXT)
        card = json.loads(Path(DEFAULT_MODEL_CARD).read_text(encoding="utf-8"))
        self.assertEqual(card["source_npz"]["sha256"], sha256_file(path))
        self.assertEqual(card["policy_txt"]["sha256"], sha256_file(DEFAULT_POLICY_TXT))
        self.assertEqual(sum(p.size for p in net.params), 3343391)
        self.assertEqual(meta["lr"], Config().device_lr)
        self.assertEqual(meta["w_lat"], Config().w_lat)
        for a, b in zip(net.params, load_net(path).params):
            np.testing.assert_array_equal(a, b)

    def test_soft_and_hard_limits_on_new_grid(self):
        cfg = Config()
        shield = SafetyShield(cfg)
        top = num_actions() - 1
        self.assertEqual(shield.apply(top, {"cpu_temp": 80})[1:], (75, 65))
        for _ in range(3):
            self.assertEqual(shield.apply(top, {"gpu_temp": 92})[1:], (30, 30))
        for _ in range(9):
            self.assertEqual(shield.apply(top, {"gpu_temp": 45})[1:], (30, 30))
        self.assertEqual(shield.apply(top, {})[1:], (87, 82))


if __name__ == "__main__":
    unittest.main()
