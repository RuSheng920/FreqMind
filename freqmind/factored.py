"""离线分别拟合 CPU / GPU 的动作价值，导出时合并成一个标准 D3QN。"""
from dataclasses import replace

import numpy as np

from .agent import DQNAgent
from .config import num_actions
from .features import FEATURE_DIM, build_features
from .model import DuelingMLP
from .sim import SimEnv


# 仅预训练使用。设备继续用原有的奖励函数和小批量在线更新。
CHANGE_COST = 0.008
SATURATION_COST = 0.45
PAUSED_FRACTION = 0.4
# 每路依次使用利用率、需求、需求差分、余量、上限、温度、功率和常数。
AXIS_FEATURES = ([0, 2, 4, 6, 8, 10, 15, 17], [1, 3, 5, 7, 9, 11, 16, 17])


def _collect(cfg, samples, seed):
    """混合随机动作和贴近需求的动作。仿真器内部需求只用于生成训练标签。"""
    rng = np.random.default_rng(seed)
    env = SimEnv(cfg, seed)
    prev, obs = None, env.reset()
    features = np.empty((samples, FEATURE_DIM), np.float32)
    labels = np.empty((samples, 7), np.float32)
    cpu = np.asarray(cfg.cpu_levels) * 0.01
    gpu = np.asarray(cfg.gpu_levels) * 0.01
    for i in range(samples):
        features[i] = build_features(obs, prev)
        if rng.random() < PAUSED_FRACTION:
            features[i, 4:6] = 0
        dc, dg = env.d_cpu, env.d_gpu
        labels[i, :4] = dc, dg, env.T_cpu, env.T_gpu
        if rng.random() < 0.45:
            action = rng.integers(len(cpu) * len(gpu))
        else:
            ci = np.argmin(abs(cpu - dc - rng.normal(0, 0.09)))
            gi = np.argmin(abs(gpu - dg - rng.normal(0, 0.09)))
            action = ci * len(gpu) + gi
        prev = obs
        obs, _, done, _ = env.step(action)
        labels[i, 4:] = env.d_cpu, env.d_gpu, done
        if done:
            prev, obs = None, env.reset()
    return features, labels


def _transitions(cfg, axis, x, labels, seed):
    """同一条负载轨迹复用于该路全部档位，返回每档的即时奖励与下一帧特征。"""
    levels = cfg.gpu_levels if axis else cfg.cpu_levels
    cap = np.asarray(levels, np.float32)[None, :] / 100
    old = x[:, 4:5]
    demand, temp, next_demand = labels[:, axis:6:2].T[:, :, None]
    power = SimEnv._power_gpu if axis else SimEnv._power_cpu
    scale = 115 if axis else 65
    watts = power(cap, np.minimum(1, demand / cap))
    steady = 35 + (55 * watts / 95 if axis else 50 * watts / 45)
    next_temp = temp + (steady - temp) / (30 if axis else 40)
    delta = np.abs(cap - old)
    reward = (0.5 * cfg.w_perf * np.minimum(1, cap / np.maximum(0.001, demand))
              - 0.5 * cfg.w_energy * watts / scale
              - cfg.w_lat * np.maximum(0, demand - cap)
              - cfg.w_thermal * np.maximum(0, next_temp - cfg.temp_soft) / 20
              - 0.5 * cfg.w_switch * delta - CHANGE_COST * (delta > 0.01).astype(np.float32))
    # 接近满载时，利用率无法区分恰好够用和严重欠频。鼓励在 90% 以内试探升档。
    saturation = np.clip((x[:, :1] - 0.96) * 25, 0, 1)
    probe = np.minimum(old * (1 + 0.16 * saturation), 0.90)
    reward -= SATURATION_COST * np.maximum(0, probe - cap) * saturation

    rng = np.random.default_rng(seed + 100 + axis)
    util = np.minimum(1, next_demand / cap)
    y = np.empty((len(x), len(levels), x.shape[1]), np.float32)
    y[:, :, 0] = np.clip(util + rng.normal(0, 0.015, demand.shape), 0, 1)
    y[:, :, 1] = y[:, :, 0] * cap
    y[:, :, 2] = y[:, :, 1] - x[:, 1:2]
    y[x[:, 2] == 0, :, 2] = 0
    y[:, :, 3] = cap - y[:, :, 1]
    y[:, :, 4] = cap
    y[:, :, 5] = next_temp / 100
    y[:, :, 6] = power(cap, util) / scale
    y[:, :, 7] = 1
    return reward, y


def _fit_axis(cfg, axis, features, labels, updates, seed):
    x = features[:, AXIS_FEATURES[axis]]
    reward, successors = _transitions(cfg, axis, x, labels, seed)
    agent = DQNAgent(replace(cfg, hidden=cfg.hidden // 2), x.shape[1], reward.shape[1], seed + axis)
    # 固定两个 ReLU 拐点在 90% 和 96%，其输出权重仍由训练决定。
    agent.q.W1[:, :2] = 0
    agent.q.W1[0, :2] = [5, 10]
    agent.q.b1[:2] = [-4.5, -9.6]
    agent.target.copy_from(agent.q)
    rng = np.random.default_rng(seed)
    for step in range(updates):
        idx = rng.integers(0, len(x), cfg.batch)
        q, cache = agent.q.forward(x[idx])
        future = agent.td_target(successors[idx].reshape(-1, x.shape[1]), 0., 0.)
        target = reward[idx] + (1 - labels[idx, 6:7]) * future.reshape(q.shape)
        dq = (q - target) / q.size
        # 优先学习接近最优的档位之间的差异。
        dq *= 1 + 2 * (target > target.max(axis=1, keepdims=True) - 0.06)
        grads = agent.q.backward(cache, dq)
        grads[0][:, :2] = 0
        grads[1][:2] = 0
        decay = min(1, 0.05 + (updates - step) / (0.45 * updates))
        agent.q.adam_step(grads, lr=cfg.lr * decay)
        if (step + 1) % cfg.target_sync == 0:
            agent.target.copy_from(agent.q)
    return agent.q


def merge_axes(cpu, gpu):
    """动作顺序与 decode_action 一致。V 和中心化后的 A 都可以直接相加。"""
    nc, ng = cpu.ba.size, gpu.ba.size
    split = cpu.b1.size
    net = DuelingMLP(FEATURE_DIM, split + gpu.b1.size, nc * ng)
    net.W1.fill(0)
    net.W1[AXIS_FEATURES[0], :split] = cpu.W1
    net.W1[AXIS_FEATURES[1], split:] = gpu.W1
    net.b1[:] = np.concatenate((cpu.b1, gpu.b1))
    net.Wv[:] = np.vstack((cpu.Wv, gpu.Wv))
    net.bv[:] = cpu.bv + gpu.bv
    net.Wa[:split] = np.repeat(cpu.Wa, ng, axis=1)
    net.Wa[split:] = np.tile(gpu.Wa, nc)
    net.ba[:] = np.repeat(cpu.ba, ng) + np.tile(gpu.ba, nc)
    return net


def train_factored(cfg, samples=30000, updates=13000, seed=0):
    if not cfg.dueling or not cfg.double_dqn or cfg.hidden < 4 or cfg.hidden % 2:
        raise ValueError("分路预训练需要 D3QN，隐藏单元数须为偶数且至少为 4")
    if samples < 1 or updates < 1:
        raise ValueError("采样数和每路更新次数必须为正")
    features, labels = _collect(cfg, samples, seed)
    nets = [_fit_axis(cfg, axis, features, labels, updates, seed) for axis in (0, 1)]
    agent = DQNAgent(cfg, FEATURE_DIM, num_actions(cfg.cpu_levels, cfg.gpu_levels), seed)
    agent.q = merge_axes(*nets)
    agent.target.copy_from(agent.q)
    return agent
