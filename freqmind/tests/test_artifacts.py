"""模型产物与模型卡测试（v1.3.0 重构：默认策略 = D3QN 训练产物，模块侧有模型卡校验）。

运行：
  python -m unittest discover -s freqmind/tests -v
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from freqmind.artifacts import (ARTIFACTS, DEFAULT_MODEL_CARD, DEFAULT_POLICY_TXT,
                                build_model_card, resolve_metrics_json, sha256_file,
                                resolve_policy_npz, verify_model_card)
from freqmind.config import Config
from freqmind.export import export_policy
from freqmind.model import load_net


class DefaultArtifactTest(unittest.TestCase):
    def test_default_policy_is_d3qn(self):
        pol = resolve_policy_npz()
        self.assertTrue(os.path.exists(pol))
        self.assertIn("policy_d3qn_seed", os.path.basename(pol))

    def test_metrics_lookup(self):
        pol = resolve_policy_npz()
        m = resolve_metrics_json(pol)
        self.assertIsNotNone(m)
        self.assertTrue(m.endswith(".json"))
        with open(m, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f).get("algo"), "d3qn")

    def test_module_side_paths(self):
        self.assertTrue(DEFAULT_POLICY_TXT.endswith(os.path.join("freqforge", "ai", "policy.txt")))
        self.assertTrue(DEFAULT_MODEL_CARD.endswith(os.path.join("freqforge", "ai", "model.json")))

    def test_default_binary_model_matches_card(self):
        with open(DEFAULT_MODEL_CARD, "r", encoding="utf-8") as f:
            card = json.load(f)
        binary = os.path.join(os.path.dirname(DEFAULT_MODEL_CARD), "model.bin")
        self.assertTrue(os.path.exists(binary))
        self.assertEqual(card["binary_model"]["bytes"], os.path.getsize(binary))
        self.assertEqual(card["binary_model"]["sha256"], sha256_file(binary))
        self.assertGreaterEqual(card["binary_model"]["bytes"], 10 * 1024 * 1024)


class ModelCardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fmcard_")
        self.pol_txt = os.path.join(self.tmp, "policy.txt")
        self.card = os.path.join(self.tmp, "model.json")
        net = load_net(resolve_policy_npz())
        export_policy(net, Config(), self.pol_txt)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_card_roundtrip_and_verify(self):
        npz = resolve_policy_npz()
        card = build_model_card(npz, self.pol_txt, resolve_metrics_json(npz), self.card)
        self.assertEqual(card["schema"], "freqmind-model-card v1")
        self.assertEqual(card["architecture"]["hidden"], 1280)
        self.assertEqual(card["architecture"]["hidden_layers"], [1280, 1280, 1280])
        self.assertEqual(card["architecture"]["n_actions"], 30)
        self.assertEqual(card["architecture"]["feature_dim"], 18)
        self.assertTrue(card["architecture"]["dueling"])
        self.assertEqual(card["training"]["algo"], "d3qn")
        ok, msg = verify_model_card(self.card, self.pol_txt)
        self.assertTrue(ok, msg)

    def test_verify_rejects_tampered_policy(self):
        npz = resolve_policy_npz()
        build_model_card(npz, self.pol_txt, resolve_metrics_json(npz), self.card)
        with open(self.pol_txt, "a", encoding="utf-8") as f:
            f.write("\n")
        ok, msg = verify_model_card(self.card, self.pol_txt)
        self.assertFalse(ok)
        self.assertIn("不一致", msg)

    def test_verify_rejects_missing_card(self):
        ok, msg = verify_model_card(os.path.join(self.tmp, "nope.json"), self.pol_txt)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
