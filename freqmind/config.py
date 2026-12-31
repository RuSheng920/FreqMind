"""FreqMind 配置：动作网格、模型超参、安全阈值、奖励权重。"""
from dataclasses import dataclass, asdict
from typing import Tuple

# 动作网格：CPU 上限百分比 × GPU 上限百分比
CPU_LEVELS = (30, 45, 60, 75, 87, 100)
GPU_LEVELS = (30, 50, 65, 82, 100)
LEGACY_CPU_LEVELS = (30, 45, 60, 75, 90, 100)
LEGACY_GPU_LEVELS = (30, 50, 70, 90, 100)


def num_actions(cpu_levels=CPU_LEVELS, gpu_levels=GPU_LEVELS) -> int:
    return len(cpu_levels) * len(gpu_levels)


def decode_action(idx: int, cpu_levels=CPU_LEVELS, gpu_levels=GPU_LEVELS):
    """动作编号 -> (cpu_pct, gpu_pct)。"""
    n_gpu = len(gpu_levels)
    idx = int(idx) % (len(cpu_levels) * n_gpu)
    return cpu_levels[idx // n_gpu], gpu_levels[idx % n_gpu]


def encode_action(cpu_pct: int, gpu_pct: int, cpu_levels=CPU_LEVELS, gpu_levels=GPU_LEVELS) -> int:
    """(cpu_pct, gpu_pct) -> 最接近的动作编号。"""
    ci = min(range(len(cpu_levels)), key=lambda i: abs(cpu_levels[i] - cpu_pct))
    gi = min(range(len(gpu_levels)), key=lambda i: abs(gpu_levels[i] - gpu_pct))
    return ci * len(gpu_levels) + gi


@dataclass
class Config:
    # ---- 动作网格 ----
    cpu_levels: Tuple[int, ...] = CPU_LEVELS
    gpu_levels: Tuple[int, ...] = GPU_LEVELS

    # ---- 算法（D3QN）----
    dueling: bool = True           # Dueling 双头：Q = V + A - mean(A)
    double_dqn: bool = True        # Double DQN：在线网选动作、目标网估值

    # ---- 模型 ----
    hidden: int = 64
    lr: float = 1e-3
    gamma: float = 0.35
    batch: int = 32
    replay_size: int = 5000
    target_sync: int = 200
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: int = 20000
    warmup: int = 300

    # ---- 安全 ----
    temp_soft: float = 80.0        # 软阈值：限制到中档
    temp_hard: float = 92.0        # 硬阈值：强制最低档
    soft_cpu_pct: int = 75
    soft_gpu_pct: int = 70
    min_cpu_pct: int = 25
    min_gpu_pct: int = 25
    max_switch_per_step: int = 60  # 单步最大升降百分比

    # ---- 奖励权重 ----
    w_perf: float = 1.0            # 性能（上限是否满足需求）
    w_energy: float = 1.0          # 能耗（功耗按频率的 2.5 次方增长）
    w_lat: float = 0.4             # 欠频损失
    w_thermal: float = 0.6         # 超温惩罚
    w_switch: float = 0.05         # 抖动惩罚
    w_fps: float = 0.0             # 帧率奖励（设备端可选，默认关闭）

    # ---- 循环 ----
    interval_s: float = 3.0
    log_every: int = 50

    # ---- 仿真 ----
    sim_episode_len: int = 400
    sim_dt: float = 3.0

    # Android 小样本在线学习，独立于仿真预训练参数。
    device_lr: float = 2e-6
    device_eps: float = 0.005

    def save(self, path: str):
        d = asdict(self)
        d["cpu_levels"] = list(d["cpu_levels"])
        d["gpu_levels"] = list(d["gpu_levels"])
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "Config":
        import json
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        d["cpu_levels"] = tuple(d.get("cpu_levels", CPU_LEVELS))
        d["gpu_levels"] = tuple(d.get("gpu_levels", GPU_LEVELS))
        return Config(**{k: v for k, v in d.items() if k in Config.__dataclass_fields__})

    @staticmethod
    def for_policy(path) -> "Config":
        """旧 NPZ 没有动作表。两版都是 30 个动作，不能只靠输出维度判断。"""
        import numpy as np
        with np.load(path) as data:
            if "cpu_levels" not in data and "gpu_levels" not in data:
                return Config(cpu_levels=LEGACY_CPU_LEVELS, gpu_levels=LEGACY_GPU_LEVELS,
                              device_lr=5e-5)
            return Config(cpu_levels=tuple(data["cpu_levels"].tolist()),
                          gpu_levels=tuple(data["gpu_levels"].tolist()),
                          device_lr=float(data["device_lr"]), device_eps=float(data["device_eps"]),
                          gamma=float(data["gamma"]))
