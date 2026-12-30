from dataclasses import replace
import unittest
from unittest.mock import patch

from freqmind import tune


class OnlineEvaluationTest(unittest.TestCase):
    path = tune.OUT.parent / "policy_d3qn_seed0.npz"

    def setUp(self):
        cfg = tune.Config.for_policy(self.path)
        self.cfg = replace(cfg, sim_episode_len=12, batch=4, replay_size=8,
                           lr=cfg.device_lr, eps_end=0., target_sync=7)

    def test_pause_breaks_transition_and_defers_learning(self):
        updates = []
        with (
            patch.object(tune.DQNAgent, "learn", autospec=True,
                         side_effect=lambda agent, **kw: updates.append(len(agent.replay))),
            patch.object(tune, "build_features", wraps=tune.build_features) as features,
        ):
            tune.evaluate(self.path, "game", [42], online=self.cfg, policy=self.cfg,
                          paused=lambda i: i in (3, 4), learn_every=1)
        self.assertEqual(updates, [4, 8])
        self.assertEqual([i for i, call in enumerate(features.call_args_list)
                          if call.args[1] is None], [0, 4, 5])

    def test_paused_online_disables_exploration_and_learning(self):
        cfg = replace(self.cfg, eps_end=1.)
        expected = tune.evaluate(self.path, "game", [42], paused=True, policy=cfg)
        with patch.object(tune.DQNAgent, "learn") as learn:
            actual = tune.evaluate(self.path, "game", [42], paused=True, policy=cfg, online=cfg)
        learn.assert_not_called()
        self.assertEqual(expected, actual)

    def test_cached_policy_isolated_between_seeds(self):
        cfg = replace(self.cfg, target_sync=0)
        with patch.object(tune.DQNAgent, "load", wraps=tune.DQNAgent.load) as load:
            scores = tune.evaluate(self.path, "game", [42, 42], online=cfg, policy=cfg)
        load.assert_called_once()
        self.assertEqual(scores["std"], 0.)

    def test_small_replay_still_learns(self):
        cfg = replace(self.cfg, replay_size=3, batch=8)
        with patch.object(tune.DQNAgent, "learn", autospec=True) as learn:
            tune.evaluate(self.path, "game", [42], online=cfg, policy=cfg)
        self.assertEqual(learn.call_count, 2)
        self.assertEqual(learn.call_args.args[0].cfg.batch, 3)
        self.assertEqual(cfg.batch, 8)

    def test_sync_at_first_update_after_threshold(self):
        agent = tune.DQNAgent.load(self.cfg, tune.FEATURE_DIM,
                                   tune.num_actions(), str(self.path))
        with (
            patch.object(tune.DQNAgent, "load", return_value=agent),
            patch.object(tune, "deepcopy", return_value=agent),
            patch.object(agent.target, "copy_from") as sync,
        ):
            tune.evaluate(self.path, "game", [42], online=self.cfg, policy=self.cfg,
                          learn_every=5)
        sync.assert_called_once_with(agent.q)
