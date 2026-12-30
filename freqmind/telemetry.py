"""真实机器遥测与执行后端（Windows / Linux 通用，nvidia-smi 可选）。

只读遥测：psutil + nvidia-smi，不需要管理员权限。
写控制：默认 dry_run，只打印将要执行的命令；--apply 才真正调用
        powercfg（CPU 最高频上限）与 nvidia-smi -lgc（GPU 锁频）。
"""
import math
import os
import shutil
import subprocess
import time

import psutil


def _run(cmd, timeout=5.0):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as e:  # noqa: BLE001
        return 127, "", str(e)


class Telemetry:
    def __init__(self):
        self.has_smi = shutil.which("nvidia-smi") is not None
        self.prev_cpu_times = psutil.cpu_times()
        self.prev_ts = time.time()
        self.prev_cpu_pct = 100
        self.prev_gpu_pct = 100
        self.gpu_name = ""
        self.gpu_max_mhz = 0
        self.gpu_mem_ratio = 0.0
        self.gpu_temp = 45.0
        self.gpu_power = 0.0
        self.gpu_util = 0.0
        self.gpu_clock = 0
        self.cpu_max_khz = self._cpu_max_khz()
        self.is_windows = os.name == "nt"

    # ---------- 只读遥测 ----------
    def _cpu_max_khz(self):
        try:
            freqs = psutil.cpu_freq(percpu=False)
            if freqs and getattr(freqs, "max", 0):
                return float(freqs.max)
        except Exception:  # noqa: BLE001
            pass
        return 3000.0

    def _cpu_util(self):
        now = psutil.cpu_times()
        dt = time.time() - self.prev_ts
        if dt <= 0:
            return 0.0
        busy = (now.user - self.prev_cpu_times.user) + (now.system - self.prev_cpu_times.system)
        total = busy + (now.idle - self.prev_cpu_times.idle)
        self.prev_cpu_times = now
        self.prev_ts = time.time()
        return float(min(1.0, max(0.0, busy / total))) if total > 0 else 0.0

    def _cpu_temp(self):
        try:
            temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else None
        except Exception:  # noqa: BLE001
            temps = None
        if temps:
            for key in ("coretemp", "k10temp", "cpu_thermal", "acpitz"):
                if key in temps and temps[key]:
                    return float(temps[key][0].current)
            for arr in temps.values():
                if arr:
                    return float(arr[0].current)
        return 50.0

    def _gpu_smi(self):
        if not self.has_smi:
            return
        rc, out, _ = _run([
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,"
            "temperature.gpu,power.draw,clocks.current.graphics,clocks.max.graphics",
            "--format=csv,noheader,nounits",
        ])
        if rc != 0 or not out:
            return
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 8:
            return
        try:
            self.gpu_name = parts[0]
            self.gpu_util = float(parts[1]) / 100.0
            mem_used, mem_total = float(parts[2]), max(1.0, float(parts[3]))
            self.gpu_mem_ratio = mem_used / mem_total
            self.gpu_temp = float(parts[4])
            self.gpu_power = float(parts[5])
            self.gpu_clock = float(parts[6])
            self.gpu_max_mhz = float(parts[7]) or self.gpu_max_mhz
        except Exception:  # noqa: BLE001
            pass

    def sample(self):
        self._gpu_smi()
        cpu_util = self._cpu_util()
        cpu_temp = self._cpu_temp()
        cpu_freq = psutil.cpu_freq()
        cur = float(cpu_freq.current) if cpu_freq else self.cpu_max_khz * 0.5
        return {
            "cpu_util": cpu_util,
            "gpu_util": self.gpu_util,
            "cpu_temp": cpu_temp,
            "gpu_temp": self.gpu_temp,
            "cpu_freq_ratio": float(min(1.0, cur / max(self.cpu_max_khz, 1.0))),
            "gpu_freq_ratio": float(min(1.0, self.gpu_clock / max(self.gpu_max_mhz, 1.0))) if self.gpu_max_mhz else 0.5,
            "gpu_mem_ratio": self.gpu_mem_ratio,
            "cpu_power": 0.0,
            "gpu_power": self.gpu_power,
            "prev_cpu_pct": self.prev_cpu_pct,
            "prev_gpu_pct": self.prev_gpu_pct,
        }

    # ---------- 执行 ----------
    def apply(self, cpu_pct, gpu_pct, dry_run=True):
        """把百分比上限落到系统。返回已执行命令列表。"""
        cmds = []
        cpu_mhz = int(round(self.cpu_max_khz * cpu_pct / 100.0))
        if self.is_windows:
            cmds.append(["powercfg", "/setacvalueindex", "SCHEME_CURRENT", "SUB_PROCESSOR",
                         "PROCFREQMAX", str(cpu_mhz)])
            cmds.append(["powercfg", "/setactive", "SCHEME_CURRENT"])
        else:
            # Linux: 通过 sysfs 写各 policy 的 scaling_max_freq 由调用方决定，这里仅记录
            cmds.append(["echo", f"cpu_max_mhz={cpu_mhz}"])
        if self.has_smi and self.gpu_max_mhz:
            gpu_mhz = int(round(self.gpu_max_mhz * gpu_pct / 100.0))
            cmds.append(["nvidia-smi", "-lgc", f"0,{gpu_mhz}"])

        for c in cmds:
            if dry_run:
                print(f"[dry-run] {' '.join(c)}")
            else:
                rc, out, err = _run(c)
                if rc != 0:
                    print(f"[warn] cmd failed rc={rc}: {' '.join(c)} :: {err[:120]}")
        self.prev_cpu_pct = int(cpu_pct)
        self.prev_gpu_pct = int(gpu_pct)
        return cmds
