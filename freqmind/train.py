"""离线训练与评估：在 SimEnv 上训练 DQN 策略，保存 policy.npz 与评估结果。

用法:
  python -m freqmind.train --factored --steps 30000 --updates 13000 --seed 0 --export
  python -m freqmind.train --quick
"""
import argparse
from dataclasses import replace
import json
import os
import time

import numpy as np

from .agent import DQNAgent
from .config import Config, encode_action, num_actions
from .features import build_features, FEATURE_DIM
from .sim import SimEnv, SCENARIOS


class StaticPolicy:
    """固定策略基线：始终输出同一 (cpu_pct, gpu_pct)。"""

    def __init__(self, cpu_pct, gpu_pct, cfg):
        self.a = encode_action(cpu_pct, gpu_pct, cfg.cpu_levels, cfg.gpu_levels)

    def act(self, x, greedy=False):
        return self.a


def train_dqn(cfg, steps=15000, seed=0, log_every=1000, verbose=True, device_inputs=True):
    env = SimEnv(cfg, seed=seed)
    n_actions = num_actions(cfg.cpu_levels, cfg.gpu_levels)
    agent = DQNAgent(cfg, FEATURE_DIM, n_actions, seed=seed)
    if device_inputs:
        # 模拟频率只是上限的副本，模拟显存直接泄露 GPU 需求。设备均无此保证。
        # 同时清零输入和对应初始权重，以免导出时引入未训练过的随机系数。
        agent.q.W1[12:15] = 0
        agent.target.W1[12:15] = 0
    obs = env.reset()
    prev_obs = None
    ep_ret = 0.0
    ep_returns = []
    recent = []
    t0 = time.time()

    for step in range(1, steps + 1):
        x = build_features(obs, prev_obs, cfg)
        a = agent.act(x)
        obs2, r, done, info = env.step(a)
        x2 = build_features(obs2, obs, cfg)
        if device_inputs:
            x[12:15] = x2[12:15] = 0
        agent.observe(x, a, r, x2, done)
        ep_ret += r
        recent.append(r)
        prev_obs, obs = obs, obs2

        if done:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            prev_obs = None
            obs = env.reset()

        if verbose and step % log_every == 0:
            avg = float(np.mean(recent[-500:]))
            esc = ep_returns[-20:] if ep_returns else [0.0]
            print(f"step {step:6d} | eps {agent.epsilon():.3f} | "
                  f"mean_r(500) {avg:+.4f} | ep_ret(last20) {np.mean(esc):+.2f} | "
                  f"replay {len(agent.replay):5d} | {time.time() - t0:.1f}s")

    return agent, ep_returns


def evaluate_agent(agent, cfg, episodes=6, seed=12345, scenario=None):
    env = SimEnv(cfg, seed=seed, scenario=scenario)
    totals = []
    for _ in range(episodes):
        obs = env.reset()
        prev_obs = None
        ret = 0.0
        while True:
            x = build_features(obs, prev_obs, cfg)
            a = agent.act(x, greedy=True)
            obs2, r, done, info = env.step(a)
            ret += r
            prev_obs, obs = obs, obs2
            if done:
                break
        totals.append(ret)
    return {
        "mean_return": float(np.mean(totals)),
        "std_return": float(np.std(totals)),
        "returns": [float(v) for v in totals],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--factored", action="store_true", help="分路预训练后合并 CPU/GPU 动作价值")
    ap.add_argument("--updates", type=int, default=13000, help="分路预训练时每路更新次数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--algo", choices=["d3qn", "dqn"], default="d3qn",
                    help="d3qn=Dueling+Double，dqn=经典（做 A/B 对比）")
    ap.add_argument("--export", action="store_true", help="训练后导出 policy.txt")
    ap.add_argument("--export-out", default=None)
    args = ap.parse_args()
    if args.factored and args.algo != "d3qn":
        ap.error("--factored 只支持 d3qn")
    if args.quick:
        args.steps = min(args.steps, 4000)
        args.updates = min(args.updates, 1000)
        args.episodes = min(args.episodes, 3)

    cfg = Config()
    cfg.dueling = args.algo == "d3qn"
    cfg.double_dqn = args.algo == "d3qn"
    here = os.path.dirname(os.path.abspath(__file__))
    art = os.path.join(here, "artifacts")
    os.makedirs(art, exist_ok=True)
    out = args.out or os.path.join(art, f"policy_{args.algo}_seed{args.seed}.npz")

    print(f"[train] {args.algo.upper()} steps={args.steps} seed={args.seed} hidden={cfg.hidden} "
          f"actions={num_actions(cfg.cpu_levels, cfg.gpu_levels)} "
          f"dueling={cfg.dueling} double={cfg.double_dqn}")
    params = {"lr": cfg.lr, "gamma": cfg.gamma, "w_lat": cfg.w_lat, "w_switch": cfg.w_switch,
              "masked": ["cpu_freq", "gpu_freq", "gpu_mem"]}
    if args.factored:
        from .factored import CHANGE_COST, PAUSED_FRACTION, SATURATION_COST, train_factored
        offline = replace(cfg, lr=0.002, w_lat=0.45)
        params.update(method="factored", updates_per_axis=args.updates, lr=offline.lr,
                      w_lat=offline.w_lat, change_cost=CHANGE_COST, saturation_cost=SATURATION_COST,
                      paused_fraction=PAUSED_FRACTION)
        print(f"[train] factored updates_per_axis={args.updates}")
        agent = train_factored(offline, args.steps, args.updates, args.seed)
        episodes_train = args.steps // cfg.sim_episode_len
    else:
        agent, ep_returns = train_dqn(cfg, steps=args.steps, seed=args.seed)
        episodes_train = len(ep_returns)
    agent.save(out)
    print(f"[train] saved -> {out}")

    if args.export:
        from .export import export_policy
        exp_out = args.export_out or os.path.join(here, "..", "freqforge", "ai", "policy.txt")
        os.makedirs(os.path.dirname(os.path.abspath(exp_out)), exist_ok=True)
        info = export_policy(agent.q, cfg, exp_out)
        print(f"[train] exported -> {exp_out} ({info['bytes']} bytes, dueling={info['dueling']})")

    baselines = {
        "fixed_100": StaticPolicy(100, 100, cfg),
        "fixed_80": StaticPolicy(80, 80, cfg),
        "fixed_60": StaticPolicy(60, 60, cfg),
        "fixed_45": StaticPolicy(45, 50, cfg),
    }

    # 固定旧版评分权重，避免改变奖励尺度后误判为提升。
    scoring = replace(cfg, w_lat=0.5, w_switch=0.02)
    dqn_all = evaluate_agent(agent, scoring, episodes=args.episodes, seed=12345)
    base_all = {k: evaluate_agent(p, scoring, episodes=args.episodes, seed=12345)
                for k, p in baselines.items()}

    print("\n[eval] 混合情景（每策略 %d 个 episode，同一 seed）" % args.episodes)
    print(f"  {args.algo.upper():14s} {dqn_all['mean_return']:+8.2f} ± {dqn_all['std_return']:.2f}")
    for k, v in base_all.items():
        print(f"  {k:14s} {v['mean_return']:+8.2f} ± {v['std_return']:.2f}")

    per_scen = {}
    print("\n[eval] 分情景（固定情景，每情景 4 个 episode）")
    print(f"  {'scenario':10s} {args.algo.upper():>9s} {'fixed_100':>10s} {'fixed_80':>9s} {'fixed_60':>9s}")
    for sc in SCENARIOS:
        d = evaluate_agent(agent, scoring, episodes=4, seed=777, scenario=sc)
        b100 = evaluate_agent(baselines["fixed_100"], scoring, episodes=4, seed=777, scenario=sc)
        b80 = evaluate_agent(baselines["fixed_80"], scoring, episodes=4, seed=777, scenario=sc)
        b60 = evaluate_agent(baselines["fixed_60"], scoring, episodes=4, seed=777, scenario=sc)
        per_scen[sc] = {"dqn": d["mean_return"], "fixed_100": b100["mean_return"],
                        "fixed_80": b80["mean_return"], "fixed_60": b60["mean_return"]}
        print(f"  {sc:10s} {d['mean_return']:+9.2f} {b100['mean_return']:+10.2f} "
              f"{b80['mean_return']:+9.2f} {b60['mean_return']:+9.2f}")

    rep = {"algo": args.algo, "steps": args.steps, "seed": args.seed,
           "episodes_train": episodes_train,
           "parameters": params,
           "evaluation": {"w_lat": scoring.w_lat, "w_switch": scoring.w_switch,
                          "mixed_seed": 12345, "scenario_seed": 777},
           "dqn": dqn_all, "baselines": base_all, "per_scenario": per_scen}
    stem = os.path.splitext(os.path.basename(out))[0].removeprefix("policy_")
    rep_path = os.path.join(os.path.dirname(out), f"metrics_{stem}.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    print(f"\n[eval] metrics -> {rep_path}")
    if args.export:
        from .artifacts import build_model_card
        card_path = os.path.join(os.path.dirname(exp_out), "model.json")
        build_model_card(out, exp_out, rep_path, card_path)


if __name__ == "__main__":
    main()
