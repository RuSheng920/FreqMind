"""策略导出：npz（numpy 训练产物） -> policy.txt（纯文本权重，供设备端 freqmindd 加载）。

格式（token 流，空白分隔，C 端用 fscanf 读取）：
  freqmind-policy v1
  feature_dim 18
  hidden 64
  n_actions 30
  dueling 1
  cpu_levels 6 30 45 60 75 87 100
  gpu_levels 5 30 50 65 82 100
  feature_names cpu_util gpu_util ... bias
  W1 864
  <864 个数>
  b1 64
  <64 个数>
  ...  Dueling: Wv bv Wa ba ; 经典: W2 b2
"""
import argparse
import os
import struct

import numpy as np

from .config import Config, num_actions
from .features import FEATURE_NAMES, FEATURE_DIM
from .model import DeepDuelingMLP, DuelingMLP, MLP, load_net, make_net

_BINARY_MAGIC = b"FMP2MOD\0"
_BINARY_MAX_LAYERS = 8
_BINARY_MAX_LEVELS = 16


def _fmt(vals):
    out = []
    line = []
    for v in vals:
        line.append("%.9g" % float(v))
        if len(line) == 10:
            out.append(" ".join(line))
            line = []
    if line:
        out.append(" ".join(line))
    return "\n".join(out)


def export_policy(net, cfg, path: str, device: dict | None = None):
    """把网络权重写成 policy.txt，返回写入的元信息。

    device 可独立覆盖设备端在线学习超参。默认周期与样本容量和 C 端一致。
    """
    dev = {"batch": 16, "eps": cfg.device_eps, "lr": cfg.device_lr, "target_sync": cfg.target_sync,
           "learn": 1, "learn_every": 4, "replay_size": 512}
    if device:
        dev.update(device)
    dueling = isinstance(net, (DuelingMLP, DeepDuelingMLP))
    deep = isinstance(net, DeepDuelingMLP)
    n_act = net.Wa.shape[1] if dueling else net.W2.shape[1]
    hidden_width = int(net.hidden_layers[-1] if deep else net.W1.shape[1])
    if n_act != num_actions(cfg.cpu_levels, cfg.gpu_levels):
        raise ValueError("输出维度与动作网格不一致")
    if deep:
        arrays = []
        for i, (w, b) in enumerate(zip(net.Ws, net.bs)):
            arrays += [(f"W{i}", w), (f"b{i}", b)]
    else:
        arrays = [("W1", net.W1), ("b1", net.b1)]
    if dueling and not deep:
        arrays += [("Wv", net.Wv), ("bv", net.bv), ("Wa", net.Wa), ("ba", net.ba)]
    elif dueling:
        arrays += [("Wv", net.Wv), ("bv", net.bv), ("Wa", net.Wa), ("ba", net.ba)]
    else:
        arrays += [("W2", net.W2), ("b2", net.b2)]

    head = [
        "freqmind-policy %s" % ("v2" if deep else "v1"),
        "feature_dim %d" % FEATURE_DIM,
        "hidden %d" % hidden_width,
        *( ["layers %d" % len(net.hidden_layers),
            "layer_sizes %d %s" % (len(net.layer_sizes), " ".join(str(int(v)) for v in net.layer_sizes))]
           if deep else [] ),
        "n_actions %d" % int(n_act),
        "dueling %d" % (1 if dueling else 0),
        "cpu_levels %d %s" % (len(cfg.cpu_levels), " ".join(str(int(v)) for v in cfg.cpu_levels)),
        "gpu_levels %d %s" % (len(cfg.gpu_levels), " ".join(str(int(v)) for v in cfg.gpu_levels)),
        "feature_names %s" % " ".join(FEATURE_NAMES),
        # ---- 设备端在线学习超参（freqmindd 读取）----
        "lr %.9g" % dev["lr"],
        "gamma %.9g" % cfg.gamma,
        "eps %.9g" % dev["eps"],
        "batch %d" % int(dev["batch"]),
        "target_sync %d" % int(dev["target_sync"]),
        "learn %d" % int(dev["learn"]),
        "learn_every %d" % int(dev["learn_every"]),
        "replay_size %d" % int(dev["replay_size"]),
        # ---- 安全层与奖励（与 freqmind 同参数）----
        "temp_soft %.9g" % cfg.temp_soft,
        "temp_hard %.9g" % cfg.temp_hard,
        "soft_cpu_pct %d" % cfg.soft_cpu_pct,
        "soft_gpu_pct %d" % cfg.soft_gpu_pct,
        "min_cpu_pct %d" % cfg.min_cpu_pct,
        "min_gpu_pct %d" % cfg.min_gpu_pct,
        "max_switch %d" % cfg.max_switch_per_step,
        "w_perf %.9g" % cfg.w_perf,
        "w_energy %.9g" % cfg.w_energy,
        "w_lat %.9g" % cfg.w_lat,
        "w_thermal %.9g" % cfg.w_thermal,
        "w_switch %.9g" % cfg.w_switch,
    ]
    body = []
    for name, arr in arrays:
        flat = np.asarray(arr, dtype=np.float32).ravel()
        body.append("%s %d" % (name, flat.size))
        body.append(_fmt(flat))
    text = "\n".join(head + body) + "\n"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)
    return {"path": path, "dueling": dueling, "deep": deep, "n_actions": int(n_act),
            "hidden": hidden_width,
            "hidden_layers": list(net.hidden_layers) if deep else None,
            "bytes": len(text)}


def export_binary(net, cfg, path: str, device: dict | None = None):
    """导出设备端直接加载的 little-endian FP32 模型。

    二进制文件包含架构、动作网格、在线学习超参和所有权重。文本策略仍然
    保留用于兼容、审计和 SHA 校验，freqmindd 在发现 model.bin 时优先使用它。
    """
    dev = {"batch": 16, "eps": cfg.device_eps, "lr": cfg.device_lr,
           "target_sync": cfg.target_sync, "learn": 1, "learn_every": 4,
           "replay_size": 512}
    if device:
        dev.update(device)
    deep = isinstance(net, DeepDuelingMLP)
    dueling = isinstance(net, (DuelingMLP, DeepDuelingMLP))
    n_act = int(net.Wa.shape[1] if dueling else net.W2.shape[1])
    if deep:
        layers = tuple(int(v) for v in net.layer_sizes)
        arrays = []
        for w, b in zip(net.Ws, net.bs):
            arrays.extend((w, b))
    else:
        layers = (int(net.W1.shape[0]), int(net.W1.shape[1]))
        arrays = [net.W1, net.b1]
    if dueling:
        arrays.extend((net.Wv, net.bv, net.Wa, net.ba))
    else:
        arrays.extend((np.zeros((net.W2.shape[0],), dtype=np.float32),
                       np.zeros((1,), dtype=np.float32), net.W2, net.b2))
    if len(layers) < 2 or len(layers) > _BINARY_MAX_LAYERS + 1:
        raise ValueError("模型层数超出二进制格式限制")
    n_layers = len(layers) - 1
    if len(arrays) != 2 * n_layers + 4:
        raise ValueError("二进制模型数组数量不匹配")
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(_BINARY_MAGIC)
        f.write(struct.pack("<7I", 2, layers[0], n_layers, n_act, int(dueling),
                            len(cfg.cpu_levels), len(cfg.gpu_levels)))
        f.write(struct.pack("<I", len(layers)))
        f.write(struct.pack("<%di" % len(layers), *layers))
        f.write(struct.pack("<%di" % len(cfg.cpu_levels), *map(int, cfg.cpu_levels)))
        f.write(struct.pack("<%di" % len(cfg.gpu_levels), *map(int, cfg.gpu_levels)))
        f.write(struct.pack("<5f", float(dev["lr"]), float(cfg.gamma), float(dev["eps"]),
                            float(cfg.temp_soft), float(cfg.temp_hard)))
        f.write(struct.pack("<7i", int(dev["batch"]), int(dev["target_sync"]),
                            int(cfg.soft_cpu_pct), int(cfg.soft_gpu_pct), int(cfg.min_cpu_pct),
                            int(cfg.min_gpu_pct), int(cfg.max_switch_per_step)))
        f.write(struct.pack("<5f", float(cfg.w_perf), float(cfg.w_energy), float(cfg.w_lat),
                            float(cfg.w_thermal), float(cfg.w_switch)))
        f.write(struct.pack("<4i", int(dev["learn"]), int(dev["learn_every"]),
                            int(dev["replay_size"]), len(arrays)))
        for arr in arrays:
            flat = np.asarray(arr, dtype=np.float32).ravel()
            f.write(struct.pack("<I", flat.size))
            f.write(flat.tobytes(order="C"))
    os.replace(tmp, path)
    return {"path": path, "bytes": os.path.getsize(path), "params": int(sum(np.asarray(p).size for p in net.params))}


def read_policy(path: str) -> dict:
    """解析 policy.txt -> {meta..., arrays{name: ndarray}}。"""
    with open(path, "r", encoding="utf-8") as f:
        toks = f.read().split()
    it = iter(toks)
    magic = next(it)
    if magic != "freqmind-policy":
        raise ValueError("不是 freqmind-policy 文件")
    version = next(it)
    if version not in ("v1", "v2"):
        raise ValueError("不支持的版本: %s" % version)
    meta = {"version": version, "arrays": {}}
    int_keys = {"feature_dim", "hidden", "layers", "n_actions", "dueling", "batch", "target_sync",
                "learn", "learn_every", "replay_size", "soft_cpu_pct", "soft_gpu_pct",
                "min_cpu_pct", "min_gpu_pct", "max_switch"}
    float_keys = {"lr", "gamma", "eps", "temp_soft", "temp_hard",
                  "w_perf", "w_energy", "w_lat", "w_thermal", "w_switch"}
    while True:
        try:
            key = next(it)
        except StopIteration:
            break
        if key in int_keys:
            meta[key] = int(next(it))
        elif key in float_keys:
            meta[key] = float(next(it))
        elif key in ("cpu_levels", "gpu_levels"):
            n = int(next(it))
            meta[key] = [int(next(it)) for _ in range(n)]
        elif key == "layer_sizes":
            n = int(next(it))
            meta[key] = [int(next(it)) for _ in range(n)]
        elif key == "feature_names":
            meta["feature_names"] = [next(it) for _ in range(FEATURE_DIM)]
        else:
            n = int(next(it))
            meta["arrays"][key] = np.array([float(next(it)) for _ in range(n)], dtype=np.float32)
    return meta


def net_from_policy(path: str):
    """把 policy.txt 还原成网络对象，同时做维度校验。"""
    meta = read_policy(path)
    arr = meta["arrays"]
    d_in = int(meta["feature_dim"])
    hidden = int(meta["hidden"])
    n_act = int(meta["n_actions"])
    dueling = bool(meta.get("dueling", 1))
    if d_in != FEATURE_DIM:
        raise ValueError("feature_dim 不匹配: %d != %d" % (d_in, FEATURE_DIM))
    layers = meta.get("layer_sizes")
    if layers:
        if len(layers) < 3 or layers[0] != d_in or layers[-1] != hidden:
            raise ValueError("layer_sizes 不匹配")
        net = make_net(d_in, tuple(layers[1:]), n_act, dueling=dueling)
        for i, width in enumerate(net.hidden_layers):
            wname, bname = f"W{i}", f"b{i}"
            if wname not in arr or bname not in arr:
                raise ValueError("缺少数组 %s/%s" % (wname, bname))
            net.Ws[i] = arr[wname].reshape(net.layer_sizes[i], width)
            net.bs[i] = arr[bname].reshape(width)
        net.W1, net.b1 = net.Ws[0], net.bs[0]
        net.Wv = arr["Wv"].reshape(hidden, 1)
        net.bv = arr["bv"].reshape(1)
        net.Wa = arr["Wa"].reshape(hidden, n_act)
        net.ba = arr["ba"].reshape(n_act)
        net.params = []
        for w, b in zip(net.Ws, net.bs):
            net.params += [w, b]
        net.params += [net.Wv, net.bv, net.Wa, net.ba]
        net.m = [np.zeros_like(p) for p in net.params]
        net.v = [np.zeros_like(p) for p in net.params]
        return net, meta
    net = make_net(d_in, hidden, n_act, dueling=dueling)
    if dueling:
        for name in ("W1", "b1", "Wv", "bv", "Wa", "ba"):
            if name not in arr:
                raise ValueError("缺少数组 %s" % name)
        net.W1 = arr["W1"].reshape(d_in, hidden)
        net.b1 = arr["b1"].reshape(hidden)
        net.Wv = arr["Wv"].reshape(hidden, 1)
        net.bv = arr["bv"].reshape(1)
        net.Wa = arr["Wa"].reshape(hidden, n_act)
        net.ba = arr["ba"].reshape(n_act)
        net.params = [net.W1, net.b1, net.Wv, net.bv, net.Wa, net.ba]
    else:
        for name in ("W1", "b1", "W2", "b2"):
            if name not in arr:
                raise ValueError("缺少数组 %s" % name)
        net.W1 = arr["W1"].reshape(d_in, hidden)
        net.b1 = arr["b1"].reshape(hidden)
        net.W2 = arr["W2"].reshape(hidden, n_act)
        net.b2 = arr["b2"].reshape(n_act)
        net.params = [net.W1, net.b1, net.W2, net.b2]
    net.m = [np.zeros_like(p) for p in net.params]
    net.v = [np.zeros_like(p) for p in net.params]
    return net, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="训练产物 npz")
    ap.add_argument("--out", default=None, help="导出目标 policy.txt")
    ap.add_argument("--check", action="store_true", help="导出后往返校验")
    args = ap.parse_args()

    from .artifacts import (DEFAULT_POLICY_TXT, build_model_card,
                            resolve_metrics_json, resolve_policy_npz)
    pol = resolve_policy_npz(args.policy)
    cfg = Config.for_policy(pol)
    out = args.out or DEFAULT_POLICY_TXT
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    net = load_net(pol)
    info = export_policy(net, cfg, out)
    print("[export] src =", pol)
    print("[export]", info)
    binary = os.path.join(os.path.dirname(os.path.abspath(out)), "model.bin")
    print("[export]", export_binary(net, cfg, binary))
    card_path = os.path.join(os.path.dirname(os.path.abspath(out)), "model.json")
    card = build_model_card(pol, out, resolve_metrics_json(pol), card_path)
    print("[export] card -> %s (sha256=%s)" % (card_path, card["policy_txt"]["sha256"]))
    if args.check:
        back, meta = net_from_policy(out)
        rng = np.random.default_rng(7)
        x = rng.standard_normal(FEATURE_DIM).astype(np.float32)
        q1, _ = net.forward(x)
        q2, _ = back.forward(x)
        diff = float(np.max(np.abs(q1 - q2)))
        print("[export] roundtrip max|Q1-Q2| = %.3e" % diff)
        if diff > 1e-4:
            raise SystemExit("往返误差过大")
        print("[export] OK")


if __name__ == "__main__":
    main()
