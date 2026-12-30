"""Fit an isolated candidate from JieTune log-edition transitions.

Use a chronological validation tail and a fixed, shipped target for comparison.
Logged actions alone cannot establish the value of a different policy.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .agent import DQNAgent
from .artifacts import resolve_policy_npz
from .config import Config, encode_action, num_actions
from .features import build_features, FEATURE_DIM
from .reward import observed_reward
from .sim import SimEnv


def decode(line):
    fields = dict(part.split("=", 1) for part in line.split() if "=" in part)
    if fields.get("mode") != "ai" or fields.get("train") != "1" or fields.get("screen") != "on":
        return None

    def value(key, low, high):
        n = int(fields[key])
        if not low <= n <= high:
            raise ValueError(key)
        return n

    obs = {"gpu_mem_ratio": 0.}
    caps = []
    for axis in ("cpu", "gpu"):
        cap = value("prev_" + axis + "_pct", 25, 100)
        util = value(axis + "_util_pct", 0, 100) / 100.
        obs["prev_" + axis + "_pct"] = cap
        obs[axis + "_util"] = util
        obs[axis + "_freq_ratio"] = value(axis + "_ratio_pct", 0, 100) / 100.
        obs[axis + "_temp"] = value(axis + "_temp_decic", -1, 2000) / 10.
        power = SimEnv._power_cpu if axis == "cpu" else SimEnv._power_gpu
        obs[axis + "_power"] = power(cap / 100, util)
        caps.append(value(axis + "_pct", 25, 100))
    if obs["cpu_temp"] <= 0 or max(obs["cpu_temp"], obs["gpu_temp"]) >= 80:
        return None
    if obs["gpu_temp"] < 0:
        obs["gpu_temp"] = obs["cpu_temp"]
    watts = None
    if fields.get("charging") == "0":
        try:
            current = abs(int(fields["battery_current_now"]))
            voltage = int(fields["battery_voltage_now"])
            if 10000 <= current <= 12000000 and 2500000 <= voltage <= 5500000:
                watts = current * voltage / 1e12
        except (KeyError, ValueError):
            pass
    return (value("ts", 1, 10**11), value("interval_s", 1, 60),
            value("train_samples", 0, 2**31-1), value("app_changed", 0, 1), obs, caps, watts)


def transitions(lines, cfg):
    previous = None
    for line in lines:
        try:
            row = decode(line)
        except (KeyError, ValueError):
            row = None
        if not row:
            previous = None
            continue
        ts, interval, count, switched, obs, caps, watts = row
        if previous:
            old_ts, delay, old_count, prev, old_caps, old_x = previous
            if (switched or count != old_count + 1 or not (delay <= ts - old_ts <= delay + 3)
                    or old_caps != [obs["prev_cpu_pct"], obs["prev_gpu_pct"]]):
                previous = None
        x = build_features(obs, previous[3] if previous else None)
        if previous:
            action = encode_action(*old_caps, cfg.cpu_levels, cfg.gpu_levels)
            reward = observed_reward(cfg, prev, *old_caps, obs)
            yield (old_x, action, reward, x, False), watts
        previous = ts, interval, count, obs, caps, x


def fit(lines, output=None):
    path = resolve_policy_npz()
    cfg = Config.for_policy(path)
    rows = list(transitions(lines, cfg))
    if len(rows) < 80:
        raise ValueError("至少需要 80 条有效连续经验，请检查日志版本、传感器和训练状态")
    split = int(len(rows) * .8)
    cfg = replace(cfg, batch=16, replay_size=split, lr=cfg.device_lr)
    agent = DQNAgent.load(cfg, FEATURE_DIM, num_actions(cfg.cpu_levels, cfg.gpu_levels), path)
    agent.replay.extend(record for record, _ in rows[:split])
    # Leave one transition between train and evaluation to avoid shared endpoints.
    x, actions, rewards, x2, done = map(np.asarray, zip(*(r for r, _ in rows[split+1:])))
    targets = agent.td_target(x2, rewards, done)
    initial = agent.q.forward(x)[0]

    def mae(q):
        return float(np.mean(np.abs(q[np.arange(len(x)), actions] - targets)))

    before = mae(initial)
    for _ in range(min(500, split // 4)):
        agent.learn(replacement=True)
    final = agent.q.forward(x)[0]
    after = mae(final)
    drift = max(float(np.max(np.abs(w - b))) for w, b in zip(agent.q.params, agent.target.params))
    watts = [power for _, power in rows if power is not None]
    accept = np.isfinite(after) and after < before and drift <= .01
    result = dict(accepted_samples=len(rows), validation=len(x), updates=agent.q.t,
                  td_mae_before=before, td_mae_after=after, max_drift=drift,
                  changed_actions=int(np.sum(initial.argmax(1) != final.argmax(1))),
                  discharge_samples=len(watts), median_device_w=float(np.median(watts)) if watts else None,
                  passed=bool(accept), saved=False)
    if output and accept:
        output = Path(output)
        if output.suffix != ".npz" or output.resolve().is_relative_to(Path(path).resolve().parent):
            raise ValueError("候选权重须另存到基准目录以外的 .npz 文件")
        with output.open("xb") as f:
            agent.save(f)
        result["saved"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8") as f:
        print(json.dumps(fit(f, args.candidate), indent=2))


if __name__ == "__main__":
    main()
