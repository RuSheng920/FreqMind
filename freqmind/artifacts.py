"""模型产物定位与模型卡：训练产物 -> 设备端模块的唯一事实来源。

重构要点（v1.3.0）：
  * 训练、导出、在线运行、设备端模块全部只认这一处默认路径；
  * 默认策略固定为 D3QN 训练产物（policy_d3qn_seed0.npz），不再回落到旧 MLP；
  * 导出时顺带生成 ai/model.json（模型卡），设备端 freqforge ai check 用它校验 policy.txt。

CLI:
  python -m freqmind.artifacts                      # 打印解析结果 + 重建模型卡
  python -m freqmind.artifacts --verify             # 只校验 ai/model.json 与 ai/policy.txt
  python -m freqmind.artifacts --npz ... --out ...  # 指定源/输出
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS = os.path.join(HERE, "artifacts")
REPO = os.path.dirname(HERE)
MODULE_DIR = os.path.join(REPO, "freqforge")
DEFAULT_POLICY_TXT = os.path.join(MODULE_DIR, "ai", "policy.txt")
DEFAULT_MODEL_CARD = os.path.join(MODULE_DIR, "ai", "model.json")
with open(os.path.join(REPO, "VERSION"), encoding="utf-8") as version_file:
    MODEL_VERSION = "v" + version_file.read().strip()
CARD_SCHEMA = "freqmind-model-card v1"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_policy_npz(prefer: str | None = None) -> str:
    """默认策略解析顺序：显式指定 > d3qn seed0 > 其它 d3qn seed > best > last > 任意 policy_*.npz。"""
    if prefer:
        if not os.path.exists(prefer):
            raise FileNotFoundError("策略文件不存在: %s" % prefer)
        return prefer
    cands = [os.path.join(ARTIFACTS, "policy_d3qn_seed0.npz")]
    if os.path.isdir(ARTIFACTS):
        d3 = sorted(f for f in os.listdir(ARTIFACTS)
                    if f.startswith("policy_d3qn_seed") and f.endswith(".npz"))
        cands += [os.path.join(ARTIFACTS, f) for f in d3]
    for name in ("policy_best.npz", "policy_last.npz"):
        cands.append(os.path.join(ARTIFACTS, name))
    if os.path.isdir(ARTIFACTS):
        cands += [os.path.join(ARTIFACTS, f) for f in sorted(os.listdir(ARTIFACTS))
                  if f.startswith("policy_") and f.endswith(".npz")]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("找不到训练产物：%s 下没有 policy_*.npz" % ARTIFACTS)


def resolve_metrics_json(npz_path: str) -> str | None:
    """由 policy_<algo>_seed<k>.npz 推出 metrics_<algo>_seed<k>.json，找不到返回 None。"""
    base = os.path.basename(npz_path)
    stem = base[:-4] if base.endswith(".npz") else base
    cand = []
    if stem.startswith("policy_"):
        cand.append(os.path.join(os.path.dirname(npz_path), "metrics_" + stem[len("policy_"):] + ".json"))
    cand.append(os.path.join(os.path.dirname(npz_path), "metrics.json"))
    for c in cand:
        if os.path.exists(c):
            return c
    return None


def _rel(path: str) -> str:
    try:
        return os.path.relpath(path, MODULE_DIR).replace(os.sep, "/")
    except ValueError:
        return path.replace(os.sep, "/")


def _summarize_metrics(metrics: dict) -> dict:
    out = {"algo": metrics.get("algo"), "steps": metrics.get("steps"),
           "seed": metrics.get("seed"), "episodes_train": metrics.get("episodes_train")}
    dqn = metrics.get("dqn") or {}
    out["dqn"] = {"mean_return": dqn.get("mean_return"), "std_return": dqn.get("std_return")}
    out["baselines"] = {k: (v.get("mean_return") if isinstance(v, dict) else v)
                        for k, v in (metrics.get("baselines") or {}).items()}
    per = metrics.get("per_scenario") or {}
    out["per_scenario"] = {k: dict(v) for k, v in per.items()}
    for key in ("parameters", "evaluation"):
        if key in metrics:
            out[key] = metrics[key]
    return out


def build_model_card(npz_path: str, policy_txt: str, metrics_path: str | None,
                     out_path: str) -> dict:
    """由 npz + policy.txt + metrics 生成 ai/model.json，返回卡片字典。"""
    import numpy as np
    from .export import read_policy
    from .model import DeepDuelingMLP, DuelingMLP, load_net

    net = load_net(npz_path)
    dueling = isinstance(net, (DuelingMLP, DeepDuelingMLP))
    deep = isinstance(net, DeepDuelingMLP)
    n_act = int(net.Wa.shape[1] if dueling else net.W2.shape[1])
    hidden = int(net.hidden_layers[-1] if deep else net.W1.shape[1])
    hidden_layers = list(net.hidden_layers) if deep else [hidden]
    n_params = int(sum(np.asarray(p).size for p in net.params))

    meta = read_policy(policy_txt)
    from .config import Config
    cfg = Config.for_policy(npz_path)
    if tuple(meta["cpu_levels"]) != cfg.cpu_levels or tuple(meta["gpu_levels"]) != cfg.gpu_levels:
        raise ValueError("policy.txt 与 npz 动作网格不一致")
    if int(meta["hidden"]) != hidden or int(meta["n_actions"]) != n_act \
            or bool(meta.get("dueling", 1)) != dueling:
        raise ValueError("policy.txt 与 npz 架构不一致: txt(h=%s,a=%s,dueling=%s) vs npz(h=%d,a=%d,dueling=%s)"
                         % (meta["hidden"], meta["n_actions"], meta.get("dueling"),
                            hidden, n_act, dueling))

    metrics = None
    if metrics_path and os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    card = {
        "schema": CARD_SCHEMA,
        "module": "freqforge",
        "model_version": MODEL_VERSION,
        "module_version": MODEL_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_npz": {"path": _rel(npz_path), "bytes": os.path.getsize(npz_path),
                       "sha256": sha256_file(npz_path)},
        "policy_txt": {"path": _rel(policy_txt), "bytes": os.path.getsize(policy_txt),
                       "sha256": sha256_file(policy_txt)},
        "architecture": {
            "type": "dueling_double_dqn" if dueling else "dqn",
            "feature_dim": int(meta["feature_dim"]),
            "hidden": hidden,
            "hidden_layers": hidden_layers,
            "layers": len(hidden_layers),
            "n_actions": n_act,
            "dueling": dueling,
            "params": n_params,
            "cpu_levels": meta["cpu_levels"],
            "gpu_levels": meta["gpu_levels"],
            "feature_names": list(meta.get("feature_names") or []),
        },
        "training": _summarize_metrics(metrics) if metrics else None,
        "runtime": {
            "binary": "bin/freqmindd",
            "device_online_learning": bool(meta.get("learn", 1)),
            "device_batch": int(meta.get("batch", 8)),
            "device_lr": float(meta["lr"]),
            "device_gamma": float(meta["gamma"]),
            "device_learn_every": max(4, int(meta.get("learn_every", 1))),
            "device_eps": float(meta.get("eps", 0.05)),
            "device_replay_size": int(meta.get("replay_size", 32)),
            "archive_capacity": 4096,
            "profile_capacity": 256,
            "scenes_per_app": 4,
            "adaptive_rates": True,
            "target_sync_unit": "accepted_samples",
            "device_target_sync": int(meta.get("target_sync", 200)),
        },
        "safety": {
            "temp_soft": float(meta.get("temp_soft", 80.0)),
            "temp_hard": float(meta.get("temp_hard", 92.0)),
            "soft_cpu_pct": int(meta.get("soft_cpu_pct", 75)),
            "soft_gpu_pct": int(meta.get("soft_gpu_pct", 70)),
            "min_cpu_pct": int(meta.get("min_cpu_pct", 25)),
            "min_gpu_pct": int(meta.get("min_gpu_pct", 25)),
            "max_switch": int(meta.get("max_switch", 60)),
        },
    }
    binary_path = os.path.join(os.path.dirname(os.path.abspath(policy_txt)), "model.bin")
    if os.path.exists(binary_path):
        card["binary_model"] = {
            "path": _rel(binary_path), "bytes": os.path.getsize(binary_path),
            "sha256": sha256_file(binary_path), "dtype": "float32-le"
        }
    tmp = out_path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    os.replace(tmp, out_path)
    return card


def verify_model_card(card_path: str, policy_txt: str) -> tuple[bool, str]:
    """校验 ai/model.json 与 ai/policy.txt 是否配套（sha256 + 架构字段）。"""
    if not os.path.exists(card_path):
        return False, "缺少模型卡: %s" % card_path
    if not os.path.exists(policy_txt):
        return False, "缺少策略文件: %s" % policy_txt
    with open(card_path, "r", encoding="utf-8") as f:
        card = json.load(f)
    if card.get("schema") != CARD_SCHEMA:
        return False, "模型卡 schema 不符: %s" % card.get("schema")
    want = (card.get("policy_txt") or {}).get("sha256")
    got = sha256_file(policy_txt)
    if want != got:
        return False, "policy.txt 与模型卡不一致: card=%s file=%s" % (want, got)
    from .export import read_policy
    meta = read_policy(policy_txt)
    arch = card.get("architecture") or {}
    if any(arch.get(k) != meta[k] for k in ("cpu_levels", "gpu_levels")):
        return False, "模型卡动作网格与 policy.txt 不符"
    if int(arch.get("hidden", -1)) != int(meta["hidden"]) \
            or int(arch.get("n_actions", -1)) != int(meta["n_actions"]):
        return False, "模型卡架构与 policy.txt 不符"
    if "layer_sizes" in meta and arch.get("hidden_layers") is not None \
            and list(arch["hidden_layers"]) != list(meta["layer_sizes"][1:]):
        return False, "模型卡隐藏层结构与 policy.txt 不符"
    binary = card.get("binary_model")
    if binary:
        binary_path = os.path.join(os.path.dirname(os.path.abspath(policy_txt)), "model.bin")
        if not os.path.exists(binary_path):
            return False, "模型卡记录了 model.bin 但文件不存在"
        if binary.get("sha256") != sha256_file(binary_path):
            return False, "model.bin 与模型卡不一致"
    return True, "ok sha256=%s hidden=%s n_actions=%s" % (got, meta["hidden"], meta["n_actions"])


def main():
    ap = argparse.ArgumentParser(description="FreqMind 产物解析 / 模型卡")
    ap.add_argument("--npz", default=None)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--policy-txt", default=DEFAULT_POLICY_TXT)
    ap.add_argument("--out", default=DEFAULT_MODEL_CARD)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        ok, msg = verify_model_card(args.out, args.policy_txt)
        print(("[card] OK  " if ok else "[card] FAIL ") + msg)
        raise SystemExit(0 if ok else 1)

    npz = resolve_policy_npz(args.npz)
    metrics = args.metrics if args.metrics is not None else resolve_metrics_json(npz)
    print("[artifacts] npz    =", npz)
    print("[artifacts] metrics=", metrics)
    print("[artifacts] policy =", args.policy_txt)
    card = build_model_card(npz, args.policy_txt, metrics, args.out)
    print("[artifacts] card   = %s (sha256=%s)" % (args.out, card["policy_txt"]["sha256"]))
    ok, msg = verify_model_card(args.out, args.policy_txt)
    print("[artifacts] verify :", msg)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
