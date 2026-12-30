"""端侧可观测奖励的共享定义。

设备端只能使用利用率、功耗、温度和已执行上限计算奖励。该函数与
``freqmindd.c`` 的 ``reward_of`` 保持同一项顺序和归一化口径，便于
Python 侧在线评估与 C 端实现做数值回归。
"""


def observed_reward_components(cfg, obs_prev: dict, act_cpu: float, act_gpu: float,
                               obs_now: dict) -> dict:
    """返回端侧可观测奖励的分项，不包含权重合成。"""
    cpu_util = float(obs_now.get("cpu_util", 0.0))
    gpu_util = float(obs_now.get("gpu_util", 0.0))
    sat_cpu = 1. if cpu_util >= .98 else max(0., (cpu_util - .90) / .08)
    sat_gpu = 1. if gpu_util >= .98 else max(0., (gpu_util - .90) / .08)
    perf = 1.0 - 0.5 * (sat_cpu + sat_gpu)
    cpu_power = float(obs_now.get("cpu_power", 0.0))
    gpu_power = float(obs_now.get("gpu_power", 0.0))
    energy = 0.5 * (cpu_power / 65.0 + gpu_power / 115.0)
    temp = max(float(obs_now.get("cpu_temp", 45.0)),
               float(obs_now.get("gpu_temp", 45.0)))
    thermal = max(0.0, temp - cfg.temp_soft) / 20.0
    switch = (abs(float(act_cpu) - float(obs_prev.get("prev_cpu_pct", act_cpu)))
              + abs(float(act_gpu) - float(obs_prev.get("prev_gpu_pct", act_gpu)))) / 200.0
    return {
        "perf": perf,
        "energy": energy,
        "thermal": thermal,
        "switch": switch,
        "sat_cpu": sat_cpu,
        "sat_gpu": sat_gpu,
    }


def observed_reward(cfg, obs_prev: dict, act_cpu: float, act_gpu: float,
                    obs_now: dict) -> float:
    """计算与设备端 ``reward_of`` 对齐的可观测奖励。"""
    terms = observed_reward_components(cfg, obs_prev, act_cpu, act_gpu, obs_now)
    return (cfg.w_perf * terms["perf"] - cfg.w_energy * terms["energy"]
            - cfg.w_lat * 0.5 * (terms["sat_cpu"] + terms["sat_gpu"])
            - cfg.w_thermal * terms["thermal"]
            - cfg.w_switch * terms["switch"])
