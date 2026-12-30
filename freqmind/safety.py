"""安全层：任何动作在执行前都要过这里，防止模型学出过热/抖动/过激策略。

规则（硬约束，不可被学习绕过）：
  1. 温度 >= temp_hard  : 强制降到最低档
  2. 温度 >= temp_soft  : 上限压到 (soft_cpu_pct, soft_gpu_pct)
  3. 最低档保护          : cpu >= min_cpu_pct, gpu >= min_gpu_pct
  4. 单步变化限幅        : 每步升降不超过 max_switch_per_step 个百分点
  5. 连续过热计数        : 连续 3 步硬阈值触发后，冷却 10 步锁最低档
"""
from .config import decode_action, encode_action


class SafetyShield:
    def __init__(self, cfg):
        self.cfg = cfg
        self.hot_streak = 0
        self.cooldown = 0
        self.prev_cpu = 100
        self.prev_gpu = 100

    def reset(self, cpu_pct=100, gpu_pct=100):
        self.hot_streak = 0
        self.cooldown = 0
        self.prev_cpu = cpu_pct
        self.prev_gpu = gpu_pct

    def clamp(self, cpu_pct, gpu_pct, obs: dict):
        cfg = self.cfg
        cpu = float(cpu_pct)
        gpu = float(gpu_pct)
        cpu_temp = float(obs.get("cpu_temp", 45.0))
        gpu_temp = float(obs.get("gpu_temp", 45.0))
        temp = max(cpu_temp, gpu_temp)

        if temp >= cfg.temp_hard:
            self.hot_streak += 1
        else:
            self.hot_streak = 0
        if self.hot_streak >= 3:
            self.cooldown = 10
            self.hot_streak = 0
        hard = False
        if self.cooldown > 0:
            self.cooldown -= 1
            hard = True
            cpu = min(cpu, cfg.min_cpu_pct)
            gpu = min(gpu, cfg.min_gpu_pct)
        elif temp >= cfg.temp_hard:
            hard = True
            cpu = min(cpu, cfg.min_cpu_pct)
            gpu = min(gpu, cfg.min_gpu_pct)
        elif temp >= cfg.temp_soft:
            cpu = min(cpu, cfg.soft_cpu_pct)
            gpu = min(gpu, cfg.soft_gpu_pct)

        cpu = max(cpu, cfg.min_cpu_pct)
        gpu = max(gpu, cfg.min_gpu_pct)
        if hard:
            # 硬温度/冷却属于紧急保护：直接落最低档，不受单步限幅拖慢
            cpu = min(cpu, cfg.min_cpu_pct)
            gpu = min(gpu, cfg.min_gpu_pct)
        else:
            lim = cfg.max_switch_per_step
            cpu = min(max(cpu, self.prev_cpu - lim), self.prev_cpu + lim)
            gpu = min(max(gpu, self.prev_gpu - lim), self.prev_gpu + lim)

        self.prev_cpu, self.prev_gpu = cpu, gpu
        return cpu, gpu

    def apply(self, action_idx: int, obs: dict):
        """动作编号 -> 经安全层修正并吸附到动作网格后的 (idx, cpu_pct, gpu_pct)。"""
        cfg = self.cfg
        cpu, gpu = decode_action(action_idx, cfg.cpu_levels, cfg.gpu_levels)
        cpu, gpu = self.clamp(cpu, gpu, obs)
        cpu = float(min(cfg.cpu_levels, key=lambda l: abs(l - cpu)))
        gpu = float(min(cfg.gpu_levels, key=lambda l: abs(l - gpu)))
        self.prev_cpu, self.prev_gpu = cpu, gpu
        return encode_action(int(cpu), int(gpu), cfg.cpu_levels, cfg.gpu_levels), cpu, gpu
