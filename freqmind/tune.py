"""Reproduce the Android parameter sweep without overwriting the shipped policy."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from .agent import DQNAgent
from .artifacts import sha256_file
from .config import Config, LEGACY_CPU_LEVELS, LEGACY_GPU_LEVELS, num_actions
from .features import FEATURE_DIM, build_features
from .runtime import RewardTracker
from .safety import SafetyShield
from .sim import SCENARIOS, SimEnv
from .train import train_dqn


OUT = Path(__file__).parent / "artifacts" / "sweep"
V170 = Config(cpu_levels=LEGACY_CPU_LEVELS, gpu_levels=LEGACY_GPU_LEVELS,
              hidden=48, lr=0.001, gamma=0.35, w_lat=0.4, w_switch=0.05,
              device_lr=5e-5, device_eps=0.005)
STEPS = 60000
# lr, gamma, w_lat, w_switch. Keep the network size and the action grid fixed.
TRIALS = {
    "masked": (0.002, 0.85, 0.5, 0.02),
    "balanced": (0.001, 0.70, 0.5, 0.06),
    "responsive": (0.001, 0.70, 0.75, 0.06),
    "steady": (0.0008, 0.55, 0.65, 0.10),
    "short": (0.001, 0.35, 0.6, 0.05),
    "smooth": (0.001, 0.80, 0.60, 0.12),
    "economy": (0.001, 0.35, 0.40, 0.05),
    "medium": (0.001, 0.35, 0.50, 0.08),
    "cool": (0.0008, 0.20, 0.45, 0.06),
}


def trial_config(name):
    lr, gamma, latency, switch = TRIALS[name]
    return replace(V170, lr=lr, gamma=gamma, w_lat=latency, w_switch=switch)


def train_trial(name):
    agent, _ = train_dqn(trial_config(name), steps=STEPS, seed=0, verbose=False)
    agent.save(str(OUT / f"{name}.npz"))
    print("trained", name, flush=True)


def evaluate(path, scenario, seeds, *, online=None, paused=False, policy=V170, device_power=False,
             learn_every=4):
    """Score with the v1.6 reward. paused can be a flag or a function of the step index."""
    ref = replace(policy, w_perf=1., w_energy=1., w_lat=0.5, w_switch=0.02, w_thermal=0.6)
    actions = num_actions(ref.cpu_levels, ref.gpu_levels)
    cfg = ref
    if online is not None:
        capacity = min(512, max(1, online.replay_size))
        cfg = replace(online, replay_size=capacity, batch=min(capacity, max(1, online.batch)))
    learn_every = max(4, learn_every)
    base = DQNAgent.load(cfg, FEATURE_DIM, actions, str(path))
    if base.n_actions != actions or base.q.ba.size != actions:
        raise ValueError("policy action count does not match scoring grid")
    rows = []
    for seed in seeds:
        env = SimEnv(ref, seed=seed, scenario=scenario)
        obs = env.reset()
        shield = SafetyShield(ref)
        agent = deepcopy(base) if online else base
        agent.replay_rng.seed(seed)
        train_samples = 0
        rng = np.random.default_rng(seed + 30000)
        tracker = RewardTracker(cfg)
        prev = last_x = last_action = None
        totals = np.zeros(7)
        previous_pair = None
        peak = 0
        for step in range(ref.sim_episode_len):
            obs["gpu_mem_ratio"] = 0.0
            if device_power:
                # Like freqmindd, derive the power features from noisy utilization, not latent demand.
                obs["cpu_power"] = env._power_cpu(obs["prev_cpu_pct"] / 100, obs["cpu_util"])
                obs["gpu_power"] = env._power_gpu(obs["prev_gpu_pct"] / 100, obs["gpu_util"])
            is_paused = paused(step) if callable(paused) else paused
            training = online is not None and not is_paused
            x = build_features(obs, prev, ref)
            if training and rng.random() < cfg.eps_end:
                best = agent.act(x, greedy=True)
                ng = len(cfg.gpu_levels)
                neighbors = [i for i in (best-ng, best+ng, best-1, best+1)
                             if 0 <= i < actions and
                             abs(i//ng - best//ng) + abs(i%ng - best%ng) == 1]
                action = int(rng.choice(neighbors)) if neighbors else best
            else:
                action = agent.act(x, greedy=True)
            action, _, _ = shield.apply(action, obs)
            if training and prev is not None:
                # Python approximation of the C runtime, using the executed action.
                reward = tracker.reward(prev, obs["prev_cpu_pct"], obs["prev_gpu_pct"], obs)
                agent.replay.append((last_x, last_action, reward, x, False))
                train_samples += 1
                if len(agent.replay) >= cfg.batch and train_samples % learn_every == 0:
                    agent.learn(replacement=True)
                    if cfg.target_sync > 0 and train_samples % cfg.target_sync < learn_every:
                        agent.target.copy_from(agent.q)
            reversal = previous_pair == action and action != last_action
            previous_pair, last_x, last_action = last_action, x, action
            prev = None if is_paused else obs
            obs, r, _, info = env.step(action)
            temp = max(info["T_cpu"], info["T_gpu"])
            peak = max(peak, temp)
            totals += (r, info["loss"], info["energy"], info["switch"], temp >= 80, info["perf"], reversal)
        totals[1:] /= ref.sim_episode_len
        rows.append([*totals, peak])
    keys = ("return", "loss", "energy", "switch", "hot_share", "perf", "reversal", "peak")
    result = dict(zip(keys, np.mean(rows, axis=0).round(6).tolist()))
    result["std"] = round(float(np.std(np.asarray(rows)[:, 0])), 6)
    return result


def release_case(job):
    path, mode, scenario, seeds, steps = job
    cfg = replace(Config.for_policy(path), sim_episode_len=steps)
    online = None
    if mode != "paused":
        online = replace(cfg, batch=16, replay_size=512, lr=cfg.device_lr, eps_end=cfg.device_eps)
    return evaluate(path, None if scenario == "random" else scenario, seeds, policy=cfg,
                    paused=mode == "paused", online=online, device_power=True)


def compare_release(pool):
    paths = {"v170": OUT.parent / "policy_v170.npz",
             "v180": OUT.parent / "policy_d3qn_seed0.npz"}
    report = {"sha256": {key: sha256_file(path) for key, path in paths.items()},
              "reference": "v1.6 reward, SafetyShield, gpu_mem_ratio=0, power from observed util"}
    for mode in ("online", "paused", "long_online"):
        if mode == "long_online":
            cases, seeds, steps = ("random", "game", "d_game"), range(13000, 13006), 5500
        else:
            cases, seeds, steps = ("random", *SCENARIOS), range(12000, 12012), 400
        results = {key: {} for key in paths}
        report[mode] = dict(results, seeds=list(seeds), steps=steps)
        keys = [(name, sc) for sc in cases for name in paths]
        jobs = [(paths[name], mode, sc, seeds, steps) for name, sc in keys]
        for (name, sc), score in zip(keys, pool.map(release_case, jobs)):
            results[name][sc] = score
            if name == "v180":
                print(mode, sc, results["v170"][sc]["return"], score["return"], flush=True)
    (OUT.parent / "comparison_v180.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def validate(name):
    path = OUT / f"{name}.npz"
    if name == "v160":
        path = OUT.parent / "policy_v160.npz"
    cases = ("random", "game", "d_game", "idle", "web", "video", "d_camera", "compile", "gpu_train")
    results = {sc: evaluate(path, None if sc == "random" else sc, range(350, 354)) for sc in cases}
    print(name, *(round(v["return"], 2) for v in results.values()), flush=True)
    return results


def online_trial(job):
    name, lr, eps, seeds = job
    cfg = trial_config(name) if name != "v160" else replace(V170, lr=0.002, gamma=0.85, w_lat=0.5, w_switch=0.02)
    cfg.batch, cfg.replay_size, cfg.lr, cfg.eps_end = 8, 64, lr, eps
    path = OUT.parent / "policy_v160.npz" if name == "v160" else OUT / f"{name}.npz"
    return {sc: evaluate(path, None if sc == "random" else sc, seeds, online=cfg)
            for sc in ("random", "game", "d_game", "web", "idle")}


def held_out(job):
    name, sc, paused = job
    path = OUT.parent / "policy_v160.npz" if name == "v160" else OUT / f"{name}.npz"
    return evaluate(path, None if sc == "random" else sc, range(8000, 8012), paused=paused)


def compare(pool, selected):
    assert trial_config(selected) == V170, "v1.7 training config differs from selected trial"
    names = ["v160", selected]
    cases = ["random", *SCENARIOS]
    jobs = [(name, sc, False) for name in names for sc in cases]
    result = {name: {} for name in names}
    for (name, sc, _), scores in zip(jobs, pool.map(held_out, jobs)):
        result[name][sc] = scores
    jobs = [(name, sc, True) for name in names for sc in ("random", "game", "d_game")]
    paused = {name: {} for name in names}
    for (name, sc, _), scores in zip(jobs, pool.map(held_out, jobs)):
        paused[name][sc] = scores
    cfg = V170
    jobs = [("v160", 0.002, 0.05, range(8000, 8012)),
            (selected, cfg.device_lr, cfg.device_eps, range(8000, 8012))]
    online = dict(zip(names, pool.map(online_trial, jobs)))
    report = {"seeds": list(range(8000, 8012)), "steps_per_episode": cfg.sim_episode_len,
              "reference": "v1.6.0 reward, gpu_mem_ratio=0, SafetyShield",
              "inference": result, "paused": paused, "simulated_online": online}
    (OUT / "holdout.json").write_text(json.dumps(report, indent=2))
    for sc in cases:
        print(sc, *(result[name][sc]["return"] for name in names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--only", nargs="+", choices=TRIALS)
    parser.add_argument("--online", choices=TRIALS)
    parser.add_argument("--compare", choices=TRIALS)
    parser.add_argument("--release", action="store_true", help="compare v1.7 and v1.8 on held-out loads")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        if args.release:
            compare_release(pool)
        elif args.compare:
            compare(pool, args.compare)
        elif args.online:
            rates = [(0.002, 0.05), (0.0005, 0.02), (0.0002, 0.01), (0.0001, 0.01), (0.00005, 0.005)]
            jobs = [(args.online, lr, eps, range(450, 454)) for lr, eps in rates]
            scores = {f"{lr}/{eps}": score for (lr, eps), score in zip(rates, pool.map(online_trial, jobs))}
            (OUT / "online.json").write_text(json.dumps(scores, indent=2))
            for key, cases in scores.items():
                print(key, [v["return"] for v in cases.values()])
        elif args.validate:
            names = ["v160", *TRIALS]
            scores = dict(zip(names, pool.map(validate, names)))
            (OUT / "validation.json").write_text(json.dumps(scores, indent=2))
        else:
            list(pool.map(train_trial, args.only or TRIALS))
