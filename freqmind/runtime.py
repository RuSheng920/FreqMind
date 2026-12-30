"""在线运行：真实遥测 -> 安全层 -> 执行 -> 在线学习（持续微调 + 持久化）。

用法:
  python -m freqmind.runtime --policy artifacts/policy_seed0.npz --steps 200          # dry-run
  python -m freqmind.runtime --policy artifacts/policy_seed0.npz --steps 200 --apply # 真写
  python -m freqmind.runtime --steps 0 --benchmark                                        # 仅采集

每步:
  1. telemetry.sample() 取观测
  2. build_features 组特征
  3. Q 网络贪心选动作，安全层 clamp（温度/限幅/冷却）
  4. telemetry.apply(cpu_pct, gpu_pct) 落系统
  5. 下一步拿到新观测后计算奖励，放入 replay 在线 learn()
  6. 定期保存 policy_last.npz，支持 Ctrl+C 打断保存
"""
import argparse
import json
import os
import signal
import time

import numpy as np

from .agent import DQNAgent
from .config import Config, decode_action, num_actions
from .features import FEATURE_DIM, build_features
from .safety import SafetyShield
from .telemetry import Telemetry


class RewardTracker:
    """用相邻两帧观测算奖励（与 sim.py 的奖励定义一致）。"""

    def __init__(self, cfg):
        self.cfg = cfg

    def reward(self, obs_prev, act_cpu, act_gpu, obs_now):
        cfg = self.cfg
        cap_c = act_cpu / 100.0
        cap_g = act_gpu / 100.0
        cpu_util = float(obs_now.get("cpu_util", 0.0))
        gpu_util = float(obs_now.get("gpu_util", 0.0))
        # 利用率接近饱和说明供给不足（欠频），性能受损
        loss_c = max(0.0, min(1.0, cpu_util) - 1.0 + 0.0)  # 利用率本身<=1，改看"是否顶到 100%"
        sat_c = 1.0 if cpu_util >= 0.97 else 0.0
        sat_g = 1.0 if gpu_util >= 0.97 else 0.0
        perf = 1.0 - 0.5 * (sat_c + sat_g)
        p_cpu = float(obs_now.get("cpu_power", 0.0))
        p_gpu = float(obs_now.get("gpu_power", 0.0))
        energy = 0.5 * (p_cpu / 65.0 + p_gpu / 115.0)
        temp = max(float(obs_now.get("cpu_temp", 45.0)), float(obs_now.get("gpu_temp", 45.0)))
        thermal = max(0.0, temp - cfg.temp_soft) / 20.0
        switch = (abs(act_cpu - float(obs_prev.get("prev_cpu_pct", act_cpu)))
                  + abs(act_gpu - float(obs_prev.get("prev_gpu_pct", act_gpu)))) / 200.0
        return (cfg.w_perf * perf - cfg.w_energy * energy
                - cfg.w_lat * 0.5 * (sat_c + sat_g)
                - cfg.w_thermal * thermal - cfg.w_switch * switch)


class OnlineRuntime:
    def __init__(self, cfg, policy_path=None, apply=False):
        self.cfg = cfg
        self.apply_flag = apply
        self.telemetry = Telemetry()
        self.shield = SafetyShield(cfg)
        self.tracker = RewardTracker(cfg)
        self.n_actions = num_actions(cfg.cpu_levels, cfg.gpu_levels)
        if policy_path and os.path.exists(policy_path):
            self.agent = DQNAgent.load(cfg, FEATURE_DIM, self.n_actions, policy_path)
        else:
            self.agent = DQNAgent(cfg, FEATURE_DIM, self.n_actions)
        self.agent.cfg.eps_start = 0.1
        self.agent.cfg.eps_end = 0.02
        self.agent.cfg.eps_decay = 2000
        self.stop = False
        signal.signal(signal.SIGINT, self._on_sig)

    def _on_sig(self, *_):
        self.stop = True

    def run(self, steps=200, interval=None, save_every=50, out=None):
        cfg = self.cfg
        interval = cfg.interval_s if interval is None else interval
        obs = self.telemetry.sample()
        prev_obs = None
        prev_act = None
        prev_action_idx = None
        ep = 0
        history = []
        here = os.path.dirname(os.path.abspath(__file__))
        out = out or os.path.join(here, "artifacts", "policy_last.npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        self.shield.reset(cpu_pct=100, gpu_pct=100)

        for step in range(1, steps + 1):
            if self.stop:
                break
            x = build_features(obs, prev_obs, cfg)
            raw_action = self.agent.act(x)
            action_idx, cpu_pct, gpu_pct = self.shield.apply(raw_action, obs)
            self.telemetry.apply(cpu_pct, gpu_pct, dry_run=not self.apply_flag)
            if prev_act is not None and prev_obs is not None and prev_action_idx is not None:
                r = self.tracker.reward(prev_obs, prev_act[0], prev_act[1], obs)
                x_prev = build_features(prev_obs, None, cfg)
                self.agent.observe(x_prev, prev_action_idx, r, x, False)
                history.append({"step": step - 1, "reward": float(r),
                                "cpu_pct": prev_act[0], "gpu_pct": prev_act[1],
                                "cpu_temp": float(obs.get("cpu_temp", 0)),
                                "gpu_temp": float(obs.get("gpu_temp", 0)),
                                "cpu_util": float(obs.get("cpu_util", 0)),
                                "gpu_util": float(obs.get("gpu_util", 0))})
            prev_act = (cpu_pct, gpu_pct)
            prev_action_idx = action_idx
            prev_obs = obs

            if step % cfg.log_every == 0:
                print(f"[run] step {step:5d} | cpu {cpu_pct:3.0f}% gpu {gpu_pct:3.0f}% | "
                      f"T={max(obs.get('cpu_temp',0), obs.get('gpu_temp',0)):.1f}C | "
                      f"util c={obs.get('cpu_util',0):.2f} g={obs.get('gpu_util',0):.2f}")
            if step % save_every == 0:
                self.agent.save(out)
            if step < steps:
                time.sleep(interval)
            obs = self.telemetry.sample()

        self.agent.save(out)
        if history:
            rep = {"steps": len(history),
                   "mean_reward": float(np.mean([h["reward"] for h in history])),
                   "cpu_pct_values": sorted(set(h["cpu_pct"] for h in history)),
                   "gpu_pct_values": sorted(set(h["gpu_pct"] for h in history))}
            rp = os.path.join(here, "artifacts", "runtime_report.json")
            with open(rp, "w", encoding="utf-8") as f:
                json.dump({"report": rep, "history": history}, f, ensure_ascii=False, indent=2)
            print(f"[run] saved policy -> {out}")
            print(f"[run] report -> {rp} | mean_reward {rep['mean_reward']:+.4f}")
            return rep
        print(f"[run] saved policy -> {out}")
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--interval", type=float, default=None)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    from .artifacts import resolve_policy_npz
    pol = resolve_policy_npz(args.policy)
    cfg = Config.for_policy(pol)
    print("[runtime] policy =", pol)
    rt = OnlineRuntime(cfg, policy_path=pol, apply=args.apply)
    if args.benchmark or args.steps <= 0:
        for i in range(5):
            o = rt.telemetry.sample()
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in o.items()}, ensure_ascii=False))
            time.sleep(1)
        return
    rt.run(steps=args.steps, interval=args.interval, save_every=args.save_every)


if __name__ == "__main__":
    main()
