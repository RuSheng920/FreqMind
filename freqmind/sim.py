"""SimEnvEnv：多情景 CPU/GPU 负载仿真，用于离线训练与对比评估。

情景：idle / web / video / game / compile / gpu_train / mixed
每步（dt 秒）：
  demand 做 AR(1) 游走并叠加突发
  按动作的 cap 计算利用率、性能缺口、功耗、温度
  奖励 = w_perf*性能 - w_energy*能耗 - w_lat*缺口 - w_thermal*过温 - w_switch*切换
"""
import numpy as np
from .config import Config, decode_action


SCENARIOS = {
    "idle":      dict(cpu=(0.04, 0.12), gpu=(0.02, 0.08), burst=0.01, burst_add=0.35, burst_len=3),
    "web":       dict(cpu=(0.18, 0.45), gpu=(0.08, 0.22), burst=0.06, burst_add=0.30, burst_len=4),
    "video":     dict(cpu=(0.15, 0.32), gpu=(0.35, 0.55), burst=0.03, burst_add=0.20, burst_len=5),
    "game":      dict(cpu=(0.42, 0.70), gpu=(0.62, 0.90), burst=0.08, burst_add=0.15, burst_len=4),
    "compile":   dict(cpu=(0.70, 0.95), gpu=(0.05, 0.15), burst=0.04, burst_add=0.10, burst_len=6),
    "gpu_train": dict(cpu=(0.22, 0.45), gpu=(0.80, 0.98), burst=0.03, burst_add=0.10, burst_len=8),
    "mixed":     dict(cpu=(0.30, 0.60), gpu=(0.30, 0.60), burst=0.05, burst_add=0.25, burst_len=4),
    # ---- 设备场景（对齐社区调度模块的 SCENE_* 分组，用于上机前评估）----
    "d_static":  dict(cpu=(0.02, 0.06), gpu=(0.02, 0.06), burst=0.005, burst_add=0.10, burst_len=2),
    "d_media":   dict(cpu=(0.10, 0.25), gpu=(0.20, 0.40), burst=0.02, burst_add=0.15, burst_len=4),
    "d_music":   dict(cpu=(0.05, 0.15), gpu=(0.03, 0.10), burst=0.01, burst_add=0.10, burst_len=3),
    "d_social":  dict(cpu=(0.15, 0.35), gpu=(0.10, 0.25), burst=0.05, burst_add=0.20, burst_len=4),
    "d_reading": dict(cpu=(0.03, 0.10), gpu=(0.02, 0.08), burst=0.01, burst_add=0.10, burst_len=3),
    "d_nav":     dict(cpu=(0.20, 0.45), gpu=(0.25, 0.50), burst=0.04, burst_add=0.20, burst_len=4),
    "d_camera":  dict(cpu=(0.40, 0.75), gpu=(0.45, 0.80), burst=0.06, burst_add=0.15, burst_len=4),
    "d_game":    dict(cpu=(0.45, 0.75), gpu=(0.65, 0.95), burst=0.08, burst_add=0.15, burst_len=4),
}


class SimEnv:
    def __init__(self, cfg: Config, seed: int = 0, scenario: str | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.episode_len = cfg.sim_episode_len
        self.dt = cfg.sim_dt
        self.fixed_scenario = scenario
        self.scenario_names = list(SCENARIOS.keys())
        self.reset()

    # ---- 情景与需求 ----
    def _pick_scenario(self):
        if self.fixed_scenario:
            self.scenario = self.fixed_scenario
        else:
            self.scenario = str(self.rng.choice(self.scenario_names))

    def _sample_demand(self):
        sc = SCENARIOS[self.scenario]
        self.d_cpu = float(self.rng.uniform(*sc["cpu"]))
        self.d_gpu = float(self.rng.uniform(*sc["gpu"]))
        self.scenario_left = int(self.rng.integers(60, 140))

    def _switch_scenario(self):
        if self.fixed_scenario is None:
            self._pick_scenario()
        self._sample_demand()

    # ---- 环境状态 ----
    def reset(self):
        self.t = 0
        self._pick_scenario()
        self._sample_demand()
        self.burst_left = 0
        self.burst_add = 0.0
        self.T_cpu = 42.0
        self.T_gpu = 42.0
        self.prev_cpu_pct = 100
        self.prev_gpu_pct = 100
        self.last_action = None
        return self._obs()

    def _obs(self):
        cpu_cap = self.prev_cpu_pct / 100.0
        gpu_cap = self.prev_gpu_pct / 100.0
        util_c = min(1.0, self.d_cpu / max(cpu_cap, 1e-3))
        util_g = min(1.0, self.d_gpu / max(gpu_cap, 1e-3))
        n = 0.015
        return {
            "cpu_util": float(np.clip(util_c + self.rng.normal(0, n), 0, 1)),
            "gpu_util": float(np.clip(util_g + self.rng.normal(0, n), 0, 1)),
            "cpu_temp": float(self.T_cpu + self.rng.normal(0, 0.4)),
            "gpu_temp": float(self.T_gpu + self.rng.normal(0, 0.4)),
            "cpu_freq_ratio": float(cpu_cap),
            "gpu_freq_ratio": float(gpu_cap),
            "gpu_mem_ratio": float(np.clip(0.15 + 0.6 * self.d_gpu, 0, 1)),
            "cpu_power": float(self._power_cpu(cpu_cap, util_c)),
            "gpu_power": float(self._power_gpu(gpu_cap, util_g)),
            "prev_cpu_pct": self.prev_cpu_pct,
            "prev_gpu_pct": self.prev_gpu_pct,
        }

    # ---- 物理模型 ----
    @staticmethod
    def _power_cpu(cap, util):
        return 3.0 + 42.0 * (cap ** 2.5) * (0.25 + 0.75 * util)

    @staticmethod
    def _power_gpu(cap, util):
        return 5.0 + 90.0 * (cap ** 2.5) * (0.25 + 0.75 * util)

    def _update_thermal(self, p_cpu, p_gpu):
        # 一阶热模型：稳态 T = amb + k * 归一化功率
        amb = 35.0
        tau_c, tau_g = 40.0, 30.0
        t_c_ss = amb + 50.0 * (p_cpu / 45.0)
        t_g_ss = amb + 55.0 * (p_gpu / 95.0)
        self.T_cpu += (t_c_ss - self.T_cpu) / tau_c
        self.T_gpu += (t_g_ss - self.T_gpu) / tau_g

    def _update_demand(self):
        sc = SCENARIOS[self.scenario]
        self.scenario_left -= 1
        if self.scenario_left <= 0:
            self._switch_scenario()
            sc = SCENARIOS[self.scenario]
        # AR(1) 游走（向情景区间均值回归）
        mid_c = 0.5 * sum(sc["cpu"])
        mid_g = 0.5 * sum(sc["gpu"])
        self.d_cpu = float(np.clip(self.d_cpu + 0.15 * (mid_c - self.d_cpu)
                                   + self.rng.normal(0, 0.045), 0.0, 1.15))
        self.d_gpu = float(np.clip(self.d_gpu + 0.15 * (mid_g - self.d_gpu)
                                   + self.rng.normal(0, 0.045), 0.0, 1.15))
        # 突发
        if self.burst_left > 0:
            self.burst_left -= 1
            self.d_cpu = min(1.15, self.d_cpu + self.burst_add)
        elif self.rng.random() < sc["burst"]:
            self.burst_left = sc["burst_len"]
            self.burst_add = sc["burst_add"] * self.rng.uniform(0.5, 1.2)

    # ---- 交互 ----
    def step(self, action_idx: int):
        cpu_pct, gpu_pct = decode_action(action_idx, self.cfg.cpu_levels, self.cfg.gpu_levels)
        cap_c, cap_g = cpu_pct / 100.0, gpu_pct / 100.0
        cfg = self.cfg

        # 性能：需求超过上限才有缺口
        perf_c = min(1.0, cap_c / max(self.d_cpu, 1e-3))
        perf_g = min(1.0, cap_g / max(self.d_gpu, 1e-3))
        loss_c = max(0.0, self.d_cpu - cap_c)
        loss_g = max(0.0, self.d_gpu - cap_g)

        util_c = min(1.0, self.d_cpu / max(cap_c, 1e-3))
        util_g = min(1.0, self.d_gpu / max(cap_g, 1e-3))
        p_cpu = self._power_cpu(cap_c, util_c)
        p_gpu = self._power_gpu(cap_g, util_g)
        self._update_thermal(p_cpu, p_gpu)

        energy = 0.5 * (p_cpu / 65.0 + p_gpu / 115.0)
        thermal = max(0.0, self.T_cpu - cfg.temp_soft) / 20.0 + max(0.0, self.T_gpu - cfg.temp_soft) / 20.0
        switch = (abs(cpu_pct - self.prev_cpu_pct) + abs(gpu_pct - self.prev_gpu_pct)) / 200.0

        perf = 0.5 * (perf_c + perf_g)
        reward = (cfg.w_perf * perf - cfg.w_energy * energy
                  - cfg.w_lat * (loss_c + loss_g)
                  - cfg.w_thermal * thermal
                  - cfg.w_switch * switch)

        self.prev_cpu_pct = cpu_pct
        self.prev_gpu_pct = gpu_pct
        self._update_demand()
        self.t += 1
        done = self.t >= self.episode_len
        obs = self._obs()
        info = {
            "perf": perf, "energy": energy, "thermal": thermal,
            "loss": loss_c + loss_g, "switch": switch,
            "cpu_pct": cpu_pct, "gpu_pct": gpu_pct,
            "demand_cpu": self.d_cpu, "demand_gpu": self.d_gpu,
            "T_cpu": self.T_cpu, "T_gpu": self.T_gpu,
            "scenario": self.scenario,
        }
        return obs, float(reward), done, info
