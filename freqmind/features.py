"""特征工程：把遥测字典变成固定长度向量。

观测字典字段（仿真与真实后端一致）：
  cpu_util, gpu_util            : 0..1 当前利用率（相对当前频率上限）
  cpu_temp, gpu_temp            : 摄氏度
  cpu_freq_ratio, gpu_freq_ratio: 0..1 当前频率 / 最高频率
  gpu_mem_ratio                 : 0..1 显存占用
  cpu_power, gpu_power          : 瓦
  prev_cpu_pct, prev_gpu_pct    : 上一步执行的上限百分比

派生特征：
  demand = min(2, util * cap)   绝对负载需求（相对满频）
  headroom = cap - demand       当前上限相对需求的余量
"""
import numpy as np

FEATURE_NAMES = [
    "cpu_util", "gpu_util",
    "demand_cpu", "demand_gpu",
    "demand_cpu_d", "demand_gpu_d",
    "headroom_cpu", "headroom_gpu",
    "cpu_cap", "gpu_cap",
    "cpu_temp", "gpu_temp",
    "cpu_freq", "gpu_freq",
    "gpu_mem", "cpu_power", "gpu_power",
    "bias",
]
FEATURE_DIM = len(FEATURE_NAMES)


def _clip01(v):
    return float(min(1.0, max(0.0, v)))


def _demand(obs: dict):
    cu = _clip01(obs.get("cpu_util", 0.0))
    gu = _clip01(obs.get("gpu_util", 0.0))
    cc = _clip01(float(obs.get("prev_cpu_pct", 100)) / 100.0)
    gc = _clip01(float(obs.get("prev_gpu_pct", 100)) / 100.0)
    return min(2.0, cu * cc), min(2.0, gu * gc), cc, gc


def build_features(obs: dict, prev_obs: dict | None = None, cfg=None) -> np.ndarray:
    """obs -> float32 特征向量。prev_obs 用于需求差分特征，缺省为 0 差分。"""
    cpu_util = _clip01(obs.get("cpu_util", 0.0))
    gpu_util = _clip01(obs.get("gpu_util", 0.0))
    demand_cpu, demand_gpu, cpu_cap, gpu_cap = _demand(obs)
    if prev_obs:
        p_dc, p_dg, _, _ = _demand(prev_obs)
    else:
        p_dc, p_dg = demand_cpu, demand_gpu

    cpu_temp = float(obs.get("cpu_temp", 45.0)) / 100.0
    gpu_temp = float(obs.get("gpu_temp", 45.0)) / 100.0
    cpu_freq = _clip01(obs.get("cpu_freq_ratio", 0.5))
    gpu_freq = _clip01(obs.get("gpu_freq_ratio", 0.5))
    gpu_mem = _clip01(obs.get("gpu_mem_ratio", 0.0))
    cpu_power = float(obs.get("cpu_power", 0.0)) / 65.0
    gpu_power = float(obs.get("gpu_power", 0.0)) / 115.0
    headroom_cpu = max(-1.0, min(1.0, cpu_cap - demand_cpu))
    headroom_gpu = max(-1.0, min(1.0, gpu_cap - demand_gpu))

    return np.array([
        cpu_util, gpu_util,
        demand_cpu, demand_gpu,
        demand_cpu - p_dc, demand_gpu - p_dg,
        headroom_cpu, headroom_gpu,
        cpu_cap, gpu_cap,
        cpu_temp, gpu_temp,
        cpu_freq, gpu_freq,
        gpu_mem, cpu_power, gpu_power,
        1.0,
    ], dtype=np.float32)
