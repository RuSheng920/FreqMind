"""FreqMind 单元测试：动作编解码、特征、模型、安全层、仿真、智能体持久化。

运行：
  python -m unittest discover -s freqmind/tests -v
"""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from freqmind.agent import DQNAgent
from freqmind.config import Config, CPU_LEVELS, GPU_LEVELS, decode_action, encode_action, num_actions
from freqmind.features import FEATURE_DIM, FEATURE_NAMES, build_features
from freqmind.model import DeepDuelingMLP, MLP, DuelingMLP, load_net, widen_net
from freqmind.export import export_policy, net_from_policy, read_policy
from freqmind.reward import observed_reward, observed_reward_components
from freqmind.runtime import RewardTracker
from freqmind.safety import SafetyShield
from freqmind.sim import SimEnv


class ActionGridTest(unittest.TestCase):
    def test_encode_decode_roundtrip(self):
        n = num_actions(CPU_LEVELS, GPU_LEVELS)
        self.assertEqual(n, len(CPU_LEVELS) * len(GPU_LEVELS))
        for c in CPU_LEVELS:
            for g in GPU_LEVELS:
                idx = encode_action(c, g)
                self.assertEqual(decode_action(idx), (c, g))
                self.assertTrue(0 <= idx < n)

    def test_decode_wraps_out_of_range(self):
        n = num_actions()
        self.assertEqual(decode_action(n), decode_action(0))
        self.assertEqual(decode_action(-1), decode_action(n - 1))


class FeatureTest(unittest.TestCase):
    def test_shape_and_finiteness(self):
        cfg = Config()
        env = SimEnv(cfg, seed=1)
        obs = env.reset()
        obs2, *_ = env.step(0)
        x = build_features(obs, None, cfg)
        x2 = build_features(obs2, obs, cfg)
        self.assertEqual(x.shape, (FEATURE_DIM,))
        self.assertEqual(len(FEATURE_NAMES), FEATURE_DIM)
        self.assertEqual(x2.shape, (FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertTrue(np.all(np.isfinite(x2)))
        self.assertEqual(x.dtype, np.float32)

    def test_demand_diff_zero_without_prev(self):
        cfg = Config()
        obs = {"cpu_util": 0.5, "gpu_util": 0.5, "prev_cpu_pct": 100, "prev_gpu_pct": 100}
        x = build_features(obs, None, cfg)
        i_c = FEATURE_NAMES.index("demand_cpu_d")
        i_g = FEATURE_NAMES.index("demand_gpu_d")
        self.assertEqual(float(x[i_c]), 0.0)
        self.assertEqual(float(x[i_g]), 0.0)


class MLPTest(unittest.TestCase):
    def test_forward_backward_shapes(self):
        mlp = MLP(4, 8, 3, seed=0)
        x = np.random.randn(5, 4).astype(np.float32)
        q, cache = mlp.forward(x)
        self.assertEqual(q.shape, (5, 3))
        grads = mlp.backward(cache, np.ones_like(q))
        self.assertEqual([g.shape for g in grads], [p.shape for p in mlp.params])
        before = mlp.W1.copy()
        mlp.adam_step(grads, lr=1e-2)
        self.assertFalse(np.allclose(before, mlp.W1))

    def test_single_sample_and_save_load(self):
        mlp = MLP(4, 8, 3, seed=0)
        q, _ = mlp.forward(np.zeros(4, dtype=np.float32))
        self.assertEqual(q.shape, (3,))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.npz")
            mlp.save(p)
            m2 = MLP.load(p)
            q1, _ = mlp.forward(np.ones(4, dtype=np.float32))
            q2, _ = m2.forward(np.ones(4, dtype=np.float32))
            np.testing.assert_allclose(q1, q2, atol=1e-6)


class SafetyShieldTest(unittest.TestCase):
    def test_hard_temp_forces_min_level(self):
        cfg = Config()
        sh = SafetyShield(cfg)
        cpu, gpu = sh.clamp(100, 100, {"cpu_temp": 95.0, "gpu_temp": 95.0})
        self.assertEqual(cpu, cfg.min_cpu_pct)
        self.assertEqual(gpu, cfg.min_gpu_pct)

    def test_soft_temp_caps_to_mid_level(self):
        cfg = Config()
        sh = SafetyShield(cfg)
        cpu, gpu = sh.clamp(100, 100, {"cpu_temp": 85.0, "gpu_temp": 85.0})
        self.assertLessEqual(cpu, cfg.soft_cpu_pct)
        self.assertLessEqual(gpu, cfg.soft_gpu_pct)

    def test_min_floor_and_step_limit(self):
        cfg = Config()
        sh = SafetyShield(cfg)
        cpu, gpu = sh.clamp(0, 0, {"cpu_temp": 50.0, "gpu_temp": 50.0})
        self.assertGreaterEqual(cpu, cfg.min_cpu_pct)
        self.assertGreaterEqual(gpu, cfg.min_gpu_pct)
        sh.reset(100, 100)
        cpu, gpu = sh.clamp(10, 10, {"cpu_temp": 50.0, "gpu_temp": 50.0})
        self.assertEqual(cpu, 100 - cfg.max_switch_per_step)
        self.assertEqual(gpu, 100 - cfg.max_switch_per_step)

    def test_apply_snaps_to_grid(self):
        cfg = Config()
        sh = SafetyShield(cfg)
        idx, cpu, gpu = sh.apply(0, {"cpu_temp": 45.0, "gpu_temp": 45.0})
        self.assertIn(cpu, cfg.cpu_levels)
        self.assertIn(gpu, cfg.gpu_levels)
        self.assertEqual(decode_action(idx), (int(cpu), int(gpu)))


class SimEnvTest(unittest.TestCase):
    def test_step_contract_and_done(self):
        cfg = Config(sim_episode_len=20)
        env = SimEnv(cfg, seed=3, scenario="game")
        obs = env.reset()
        self.assertIn("cpu_util", obs)
        steps = 0
        done = False
        while not done:
            obs, r, done, info = env.step(0)
            steps += 1
            self.assertTrue(np.isfinite(r))
            self.assertIn("perf", info)
            self.assertEqual(env.scenario, "game")
            if steps > 100:
                self.fail("episode did not terminate")
        self.assertEqual(steps, 20)

    def test_reward_is_finite_for_all_actions(self):
        cfg = Config(sim_episode_len=5)
        n = num_actions()
        for a in range(n):
            env = SimEnv(cfg, seed=4, scenario="mixed")
            env.reset()
            for _ in range(5):
                _, r, _, _ = env.step(a)
                self.assertTrue(np.isfinite(r))


class RewardAgreementTest(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.previous = {
            "prev_cpu_pct": 60,
            "prev_gpu_pct": 65,
        }
        self.current = {
            "cpu_util": 0.98,
            "gpu_util": 0.50,
            "cpu_temp": 84.0,
            "gpu_temp": 79.0,
            "cpu_power": 32.5,
            "gpu_power": 57.5,
        }

    def test_observed_reward_components_are_stable(self):
        terms = observed_reward_components(self.cfg, self.previous, 75, 50, self.current)
        self.assertEqual(terms["sat_cpu"], 1.0)
        self.assertEqual(terms["sat_gpu"], 0.0)
        self.assertAlmostEqual(terms["perf"], 0.5)
        self.assertAlmostEqual(terms["energy"], 0.5 * (32.5 / 65.0 + 57.5 / 115.0))
        self.assertAlmostEqual(terms["thermal"], 0.2)
        self.assertAlmostEqual(terms["switch"], (15.0 + 15.0) / 200.0)

    def test_gradual_saturation(self):
        for util, expected in ((.87, 0), (.94, .5), (.99, 1)):
            now = dict(self.current, cpu_util=util)
            terms = observed_reward_components(self.cfg, self.previous, 75, 50, now)
            self.assertAlmostEqual(terms["sat_cpu"], expected)

    def test_reward_tracker_delegates_to_observed_definition(self):
        tracker = RewardTracker(self.cfg)
        expected = observed_reward(self.cfg, self.previous, 75, 50, self.current)
        self.assertAlmostEqual(tracker.reward(self.previous, 75, 50, self.current), expected)
        self.assertAlmostEqual(expected, 0.5 - 0.5 - 0.4 * 0.5 - 0.6 * 0.2 - 0.05 * 0.15)


class AgentTest(unittest.TestCase):
    def test_save_load_roundtrip(self):
        cfg = Config(hidden=16, warmup=10, batch=8)
        ag = DQNAgent(cfg, FEATURE_DIM, 6, seed=0)
        for i in range(20):
            x = np.random.randn(FEATURE_DIM).astype(np.float32)
            ag.observe(x, i % 6, 0.5, x, False)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.npz")
            ag.save(p)
            ag2 = DQNAgent.load(cfg, FEATURE_DIM, 6, p)
            x = np.random.randn(FEATURE_DIM).astype(np.float32)
            self.assertEqual(ag.act(x, greedy=True), ag2.act(x, greedy=True))

    def test_agent_produces_valid_action(self):
        cfg = Config(hidden=16)
        ag = DQNAgent(cfg, FEATURE_DIM, 30, seed=0)
        x = np.zeros(FEATURE_DIM, dtype=np.float32)
        for _ in range(10):
            a = ag.act(x)
            self.assertTrue(0 <= a < 30)


class DuelingNetTest(unittest.TestCase):
    def test_deep_dueling_forward_backward_and_export(self):
        net = DeepDuelingMLP(FEATURE_DIM, (8, 12, 10), 30, seed=12)
        x = np.random.default_rng(13).standard_normal((4, FEATURE_DIM)).astype(np.float32)
        q, cache = net.forward(x)
        self.assertEqual(q.shape, (4, 30))
        grads = net.backward(cache, np.ones_like(q))
        self.assertEqual(len(grads), len(net.params))
        self.assertTrue(all(np.all(np.isfinite(g)) for g in grads))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "deep-policy.txt")
            info = export_policy(net, Config(), path)
            self.assertEqual(info["deep"], True)
            meta = read_policy(path)
            self.assertEqual(meta["version"], "v2")
            self.assertEqual(meta["layer_sizes"], [FEATURE_DIM, 8, 12, 10])
            back, _ = net_from_policy(path)
            np.testing.assert_allclose(back.forward(x)[0], q, rtol=1e-5, atol=1e-5)

    def test_forward_matches_dueling_formula(self):
        net = DuelingMLP(FEATURE_DIM, 16, 30, seed=3)
        x = np.random.default_rng(0).standard_normal(FEATURE_DIM).astype(np.float32)
        q, cache = net.forward(x)
        _, _, h, v, a = cache
        expect = v[0, 0] + a[0] - a[0].mean()
        self.assertEqual(q.shape, (30,))
        np.testing.assert_allclose(q, expect, rtol=1e-4, atol=1e-5)

    def test_backward_shapes_and_finite(self):
        net = DuelingMLP(FEATURE_DIM, 16, 30, seed=4)
        x = np.random.default_rng(1).standard_normal(FEATURE_DIM).astype(np.float32)
        q, cache = net.forward(x)
        dq = np.zeros((1, 30), dtype=np.float32)
        dq[0, 5] = 1.0
        grads = net.backward(cache, dq)
        self.assertEqual(len(grads), 6)
        for g in grads:
            self.assertTrue(np.all(np.isfinite(g)))
        self.assertEqual(grads[0].shape, net.W1.shape)
        self.assertEqual(grads[4].shape, net.Wa.shape)

    def test_save_load_roundtrip(self):
        net = DuelingMLP(FEATURE_DIM, 16, 30, seed=5)
        x = np.random.default_rng(2).standard_normal(FEATURE_DIM).astype(np.float32)
        q1, _ = net.forward(x)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "d.npz")
            net.save(path)
            back = load_net(path)
            self.assertIsInstance(back, DuelingMLP)
            q2, _ = back.forward(x)
        self.assertLess(float(np.max(np.abs(q1 - q2))), 1e-5)

    def test_widen_preserves_q_and_adds_capacity(self):
        old = DuelingMLP(FEATURE_DIM, 48, 30, seed=5)
        wide = widen_net(old, 64, seed=9)
        x = np.random.default_rng(23).standard_normal((11, FEATURE_DIM)).astype(np.float32)
        q_old, _ = old.forward(x)
        q_wide, _ = wide.forward(x)
        np.testing.assert_allclose(q_old, q_wide, rtol=2e-6, atol=2e-6)
        self.assertEqual(sum(p.size for p in wide.params), 3231)
        self.assertGreater(sum(p.size for p in wide.params), sum(p.size for p in old.params))
        dq = np.zeros_like(q_wide)
        dq[:, 3] = 1.0
        wide.adam_step(wide.backward(wide.forward(x)[1], dq), lr=1e-3)
        self.assertGreater(float(np.linalg.norm(wide.Wa[48:])), 0.0)


class D3QNAgentTest(unittest.TestCase):
    def test_double_target_uses_online_argmax(self):
        cfg = Config()
        cfg.warmup = 0
        ag = DQNAgent(cfg, FEATURE_DIM, 30, seed=0)
        ag.q.adam_step([np.ones_like(p) * 0.01 for p in ag.q.params], lr=0.1)
        x2 = np.random.default_rng(3).standard_normal((2, FEATURE_DIM)).astype(np.float32)
        r = np.array([1.0, -1.0], dtype=np.float32)
        done = np.zeros(2, dtype=np.float32)
        y = ag.td_target(x2, r, done)
        q_online, _ = ag.q.forward(x2)
        q_target, _ = ag.target.forward(x2)
        a2 = np.argmax(q_online, axis=1)
        expect = r + cfg.gamma * q_target[np.arange(2), a2]
        np.testing.assert_allclose(y, expect, rtol=1e-5, atol=1e-6)

    def test_learn_updates_dueling_weights(self):
        cfg = Config()
        cfg.warmup = 0
        cfg.batch = 4
        ag = DQNAgent(cfg, FEATURE_DIM, 30, seed=1)
        before = ag.q.Wa.copy()
        rng = np.random.default_rng(4)
        for _ in range(6):
            x = rng.standard_normal(FEATURE_DIM).astype(np.float32)
            x2 = rng.standard_normal(FEATURE_DIM).astype(np.float32)
            ag.observe(x, int(rng.integers(30)), float(rng.normal()), x2, False)
        self.assertFalse(np.allclose(before, ag.q.Wa))

    def test_save_load_keeps_dueling_type(self):
        cfg = Config()
        ag = DQNAgent(cfg, FEATURE_DIM, 30, seed=2)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.npz")
            ag.save(path)
            back = DQNAgent.load(cfg, FEATURE_DIM, 30, path)
        self.assertIsInstance(back.q, DuelingMLP)
        self.assertIsInstance(back.target, DuelingMLP)


class ExportTest(unittest.TestCase):
    def test_device_inputs_and_reproducible_replay(self):
        from freqmind.train import train_dqn
        cfg = Config(hidden=16, warmup=8, batch=8)
        first, _ = train_dqn(cfg, steps=35, seed=9, verbose=False)
        second, _ = train_dqn(cfg, steps=35, seed=9, verbose=False)
        for a, b in zip(first.q.params, second.q.params):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(first.q.W1[12:15], 0)
        self.assertGreater(first.q.t, 0)

    def test_online_parameters_are_independent(self):
        cfg = Config(lr=0.009, device_lr=0.00005, device_eps=0.005)
        net = DuelingMLP(FEATURE_DIM, cfg.hidden, 30)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "policy.txt")
            export_policy(net, cfg, path)
            meta = read_policy(path)
            self.assertEqual(meta["lr"], cfg.device_lr)
            self.assertEqual(meta["eps"], cfg.device_eps)
            self.assertEqual((meta["batch"], meta["learn_every"], meta["replay_size"]), (16, 4, 512))

    def test_dueling_export_roundtrip(self):
        cfg = Config()
        net = DuelingMLP(FEATURE_DIM, cfg.hidden, 30, seed=6)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "policy.txt")
            info = export_policy(net, cfg, path)
            self.assertTrue(info["dueling"])
            meta = read_policy(path)
            self.assertEqual(meta["feature_dim"], FEATURE_DIM)
            self.assertEqual(meta["hidden"], cfg.hidden)
            self.assertEqual(meta["n_actions"], 30)
            self.assertEqual(meta["cpu_levels"], list(cfg.cpu_levels))
            self.assertEqual(meta["gpu_levels"], list(cfg.gpu_levels))
            back, _ = net_from_policy(path)
            x = np.random.default_rng(7).standard_normal(FEATURE_DIM).astype(np.float32)
            q1, _ = net.forward(x)
            q2, _ = back.forward(x)
            self.assertLess(float(np.max(np.abs(q1 - q2))), 1e-4)

    def test_classic_export_roundtrip(self):
        cfg = Config()
        net = MLP(FEATURE_DIM, cfg.hidden, 30, seed=8)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "policy.txt")
            info = export_policy(net, cfg, path)
            self.assertFalse(info["dueling"])
            back, meta = net_from_policy(path)
            self.assertIsInstance(back, MLP)
            x = np.random.default_rng(9).standard_normal(FEATURE_DIM).astype(np.float32)
            q1, _ = net.forward(x)
            q2, _ = back.forward(x)
            self.assertLess(float(np.max(np.abs(q1 - q2))), 1e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
