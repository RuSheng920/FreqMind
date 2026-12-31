"""Run after build-ai.sh. Only a temporary copy of the policy receives updates."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "build" / "freqmindd-host.exe"


class OnlineTraining(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "ai").mkdir()
        shutil.copyfile(ROOT / "ai/policy.txt", self.root / "ai/policy.txt")
        binary = ROOT / "ai/model.bin"
        if binary.exists():
            shutil.copyfile(binary, self.root / "ai/model.bin")
        self.state = self.root / "state/ai"
        self.live = self.state / "live.bin"
        self.replay = self.state / "replay.bin"

    def command(self, action, train=True, new_session=False, app=None, hints=False, debug=None,
                obs="45,35,48", busy=False, train_temp=None, walls=None, counters=None, battery=None):
        env = dict(os.environ, FREQFORGE_MODDIR=str(self.root), FREQFORGE_TRAIN=str(int(train)))
        for key in ("FREQFORGE_NEW_SESSION", "FREQFORGE_APP", "FREQFORGE_HINTS", "FREQFORGE_DEBUG"):
            env.pop(key, None)
        env["FM_TEST_OBS"] = obs
        env.pop("FREQFORGE_TRAIN_TEMP_C", None)
        if train_temp is not None:
            env["FREQFORGE_TRAIN_TEMP_C"] = train_temp
        for key, value in zip(("SOFT_C", "HARD_C", "BATTERY_C", "ASSIST_C"), walls or (None,) * 4):
            env.pop("FREQFORGE_" + key, None)
            if value is not None:
                env["FREQFORGE_" + key] = str(value)
        for key, value in (("FREQFORGE_THERMAL_STATE", counters), ("FM_TEST_BATTERY", battery)):
            env.pop(key, None)
            if value is not None:
                env[key] = str(value)
        env.pop("FM_TEST_SENSORS", None)
        if (self.root / "sensors").is_dir():
            env["FM_TEST_SENSORS"] = str(self.root / "sensors")
        env.pop("FM_TEST_BUSY", None)
        if busy:
            env["FM_TEST_BUSY"] = "1"
        if new_session:
            env["FREQFORGE_NEW_SESSION"] = "1"
        if app is not None:
            env["FREQFORGE_APP"] = app
        if hints:
            env["FREQFORGE_HINTS"] = "1"
        if debug is not None:
            env["FREQFORGE_DEBUG"] = debug
        return subprocess.check_output([HOST, action], env=env, text=True)

    def status(self, steps, samples, updates):
        values = dict(row.split("=") for row in self.command("status").splitlines())
        self.assertEqual([int(values[k]) for k in ("steps", "replay", "adam_t", "learn_every")],
                         [steps, samples, updates, 4])

    def test_cadence_and_pause(self):
        for _ in range(16):
            self.command("step")
        self.status(16, 15, 0)
        self.assertFalse(self.live.exists())
        self.command("step")
        self.status(17, 16, 1)
        files = (self.live, self.replay)
        before = [(f.stat().st_mtime_ns, f.read_bytes()) for f in files]
        for _ in range(5):
            caps = self.command("step", train=False).split()
            self.assertEqual(len(caps), 2)
            self.assertTrue(all(1 <= int(v) <= 100 for v in caps))
        self.status(22, 16, 1)
        self.assertEqual(before, [(f.stat().st_mtime_ns, f.read_bytes()) for f in files])
        self.command("step")
        self.status(23, 16, 1)
        for _ in range(3):
            self.command("step")
        self.status(26, 19, 1)
        self.assertEqual(self.live.stat().st_mtime_ns, before[0][0])
        self.command("step", new_session=True)
        self.status(27, 19, 1)
        self.command("step")
        self.status(28, 20, 2)
        self.assertNotEqual(self.live.read_bytes(), before[0][1])

    def test_app_boundaries_and_pause(self):
        first, second = "com.example.first", "com.example.second"
        for _ in range(2):
            self.command("step", app=first)
        self.status(2, 1, 0)
        self.command("step", app=second)
        self.status(3, 1, 0)
        self.command("step", app=second)
        self.status(4, 2, 0)
        self.command("step", app=second, train=False)
        self.command("step", app=second)
        self.status(6, 2, 0)
        before = self.replay.read_bytes()
        for app in ("", "com.example/bad"):
            with self.subTest(app=app):
                for _ in range(2):
                    self.command("step", app=app)
                self.assertEqual(self.replay.read_bytes(), before)
        self.command("step", app=first)
        self.status(11, 2, 0)
        self.command("step", app=first)
        self.status(12, 3, 0)

    def test_hints_and_profile_reset(self):
        app = "com.example.game"
        self.assertEqual(len(self.command("step", app=app).split()), 2)
        cpu, gpu, delay = map(int, self.command("step", app=app, hints=True).split())
        self.assertTrue(1 <= cpu <= 100 and 1 <= gpu <= 100)
        self.assertGreaterEqual(delay, 0)
        values = dict(row.split("=") for row in self.command("status").splitlines())
        self.assertEqual([int(values[k]) for k in ("prev_cpu", "prev_gpu", "extra_delay")],
                         [cpu, gpu, delay])
        profiles = self.state / "profiles.bin"
        profiles.write_bytes(b"mock profile")
        self.assertEqual(self.command("reset").strip(), "OK")
        self.assertFalse(profiles.exists())
        self.status(0, 0, 0)

    def test_debug_requires_hints_and_explicit_opt_in(self):
        app = "com.example.private"
        self.assertEqual(len(self.command("step", app=app, debug="1").split()), 2)
        for flag in ("0", "true", "10"):
            self.assertEqual(len(self.command("step", app=app, hints=True, debug=flag).split()), 3)
        for _ in range(12):
            self.command("step", app=app)
        keys = set("cpu_util_pct gpu_util_pct cpu_temp_decic gpu_temp_decic battery_pct "
                   "battery_temp_decic charging mem_pressure io_pressure cpu_pressure raw_cpu "
                   "raw_gpu train train_samples adam_t profile_samples context_deferred "
                   "hot_streak cooldown".split())
        keys.update("scene invalid_samples explorations rollbacks lr_nano eps_ppm td_milli reward_milli "
                    "prev_cpu_pct prev_gpu_pct cpu_ratio_pct gpu_ratio_pct".split())
        for train in (True, False):
            result = self.command("step", app=app, hints=True, debug="1", train=train)
            self.assertEqual(len(result.splitlines()), 1)
            self.assertNotIn(app, result)
            self.assertNotIn(str(self.root), result)
            cpu, gpu, delay, *fields = result.split()
            values = dict(field.split("=") for field in fields)
            self.assertEqual(len(fields), len(keys))
            self.assertEqual(set(values), keys)
            values = {k: int(v) for k, v in values.items()}
            self.assertEqual(values["train"], int(train))
            self.assertEqual(values["train_samples"], 16)
            self.assertEqual(values["adam_t"], 1)
            self.assertTrue(1 <= values["raw_cpu"] <= 100 and 1 <= values["raw_gpu"] <= 100)
            status = dict(row.split("=") for row in self.command("status").splitlines())
            self.assertEqual([cpu, gpu, delay],
                             [status[k] for k in ("prev_cpu", "prev_gpu", "extra_delay")])
            for key in values.keys() & status.keys():
                self.assertEqual(values[key], int(status[key]), key)

    def read_status(self):
        return dict(row.split("=") for row in self.command("status").splitlines())

    def test_training_temperature_limit(self):
        for value in (None, "", "39", "121", "080", "0", "81x", "off "):
            self.command("step", obs="45,35,80", train_temp=value)
            self.assertEqual(self.read_status()["train_reason"], "thermal", value)
        self.assertEqual(self.read_status()["thermal_supported"], "1")
        for temp, reason, count in [(69, "session", 0), (69, "active", 1),
                                    (70, "thermal", 1), (69, "session", 1), (69, "active", 2)]:
            self.command("step", obs=f"45,35,{temp}", train_temp="70")
            s = self.read_status()
            self.assertEqual((s["train_reason"], int(s["train_samples"])), (reason, count))
        self.command("step", obs="99,99,85", train_temp="86")
        s = self.read_status()
        self.assertEqual(s["train_reason"], "active")
        self.assertLessEqual(int(s["prev_cpu"]), 75)
        self.assertLessEqual(int(s["prev_gpu"]), 70)
        self.assertEqual(float(s["active_eps_pct"]), 0)

    def test_thermal_override_preserves_shield_and_other_guards(self):
        for _ in range(17):
            self.command("step", obs="99,99,84", train_temp="off")
        self.status(17, 16, 1)
        for _ in range(3):
            self.assertEqual(self.command("step", obs="99,99,92", train_temp="off").strip(), "30 30")
        self.assertEqual(self.read_status()["train_reason"], "active")
        self.assertEqual(self.command("step", train_temp="off").strip(), "30 30")
        self.assertEqual(float(self.read_status()["active_eps_pct"]), 0)
        self.command("step", train_temp="92")
        self.assertEqual(self.read_status()["train_reason"], "thermal")
        for kwargs, reason in [({"busy": True}, "context"), ({"train": False}, "off"),
                               ({"obs": "45,35,-1"}, "telemetry")]:
            self.command("step", train_temp="off", **kwargs)
            self.assertEqual(self.read_status()["train_reason"], reason)

    def test_global_walls_without_training(self):
        walls = (65, 76, 38, 55)
        def decide(temp, battery=300, counters="", limits=walls):
            cpu, gpu, _, state = self.command("step", train=False, hints=True, obs=f"99,99,{temp}",
                                              walls=limits, counters=counters, battery=battery).split()
            return int(cpu), int(gpu), state
        self.assertEqual(decide(64, 379)[2], "normal:0:0")
        for temp, battery, reason in [(65, 379, "soft"), (64, 380, "battery")]:
            cpu, gpu, state = decide(temp, battery)
            self.assertEqual(state, reason + ":0:0")
            self.assertLessEqual(cpu, 75)
            self.assertLessEqual(gpu, 70)
        self.assertEqual(decide(76), (30, 30, "hard:1:0"))
        self.assertEqual(decide(76, counters="2:0"), (30, 30, "hard:0:9"))
        self.assertEqual(decide(50, counters="0:1"), (30, 30, "hard:0:0"))
        self.assertEqual(decide(92, limits=(90, 99, 50, 89))[:2], (30, 30))
        self.assertEqual(self.read_status()["train_samples"], "0")

    def test_temperature_fallback_does_not_trip_a_low_wall(self):
        result = self.command("step", hints=True, counters="", obs="99,99,-1", walls=(40, 41, 42, 35))
        self.assertEqual(result.split()[3], "unknown:0:0")
        s = self.read_status()
        self.assertEqual((s["train_reason"], s["hot_streak"]), ("telemetry", "0"))

    def test_fixed_mode_thermal_probe(self):
        root = self.root / "sensors"
        zone = root / "thermal_zone0"
        zone.mkdir(parents=True)
        (zone / "type").write_text("GPU")
        def probe(temp, counters="", battery=300):
            (zone / "temp").write_text(str(temp))
            return self.command("thermal", walls=(64, 78, 37, 55), counters=counters, battery=battery).strip()
        self.assertEqual(probe("invalid"), "unknown:0:0")
        self.assertEqual(probe(63999), "normal:0:0")
        self.assertEqual(probe(64000), "soft:0:0")
        self.assertEqual(probe(78000, "2:0"), "hard:0:9")
        self.assertEqual(probe(50000, "0:9"), "hard:0:8")
        self.assertEqual(probe(50000, battery=370), "battery:0:0")
        self.assertFalse(self.state.exists())

    def test_aatempspoof_battery_and_system_fallback(self):
        root = self.root / "sensors"
        system = root / "sys/class/power_supply/battery/temp"
        cache = root / "dev/aatempspoof/real_batt_temp"
        system.parent.mkdir(parents=True)
        cache.parent.mkdir(parents=True)
        zone = root / "thermal_zone0"
        zone.mkdir()
        (zone / "type").write_text("cpu")
        (zone / "temp").write_text("45800")

        def check(source, value):
            status = self.read_status()
            self.assertEqual(status["battery_temp_source"], source)
            self.assertEqual(status.get("battery_temp_decic"), value)

        check("unavailable", None)
        system.write_text("360\n")
        check("system", "360")
        cache.write_text("304\n")
        check("aatempspoof", "304")
        system.unlink()
        check("aatempspoof", "304")
        system.write_text("360\n")
        self.assertEqual(self.command("thermal", walls=(80, 92, 35, 75)).strip(), "normal:0:0")
        cache.write_text("429\n")
        check("aatempspoof", "429")
        self.assertEqual(self.command("thermal").strip(), "battery:0:0")
        result = self.command("step", hints=True, debug="1", train_temp="off")
        self.assertIn("battery_temp_decic=429", result.split())
        self.assertEqual(self.read_status()["train_reason"], "context")
        for bad in ("", "304C", "30.4", "304\n345", "30400", "-1", "-401"):
            cache.write_text(bad)
            check("system", "360")
        cache.write_text("304")
        for age in (240, -60):
            timestamp = time.time() - age
            os.utime(cache, (timestamp, timestamp))
            check("system", "360")
        cache.unlink()
        check("system", "360")

    def test_passive_cpu_and_gpu_zones_ignore_trip_points(self):
        root = self.root / "sensors"
        def zone(index, kind, temp, mode="disabled"):
            path = root / f"thermal_zone{index}"
            path.mkdir(parents=True, exist_ok=True)
            (path / "type").write_text(kind)
            (path / "mode").write_text(mode)
            (path / "temp").write_text(str(temp))

        def sample():
            result = self.command("step", train=False, hints=True, debug="1")
            values = dict(item.split("=") for item in result.split()[3:])
            return values["cpu_temp_decic"], values["gpu_temp_decic"]

        zone(55, "cpu-hw-trip-0", 95000)
        zone(60, "Cpu-TriP-1", 95000, "enabled")
        zone(94, "socd", 23, "enabled")
        self.assertEqual(sample(), ("-1", "-1"))
        zone(5, "cpu-0-0-0", 43700)
        zone(27, "cpu-1-1-1", 45800)
        zone(36, "gpuss-0", 46200)
        self.assertEqual(sample(), ("458", "462"))
        self.assertEqual(self.command("thermal").strip(), "normal:0:0")
        zone(27, "cpu-1-1-1", 93000)
        self.assertEqual(self.command("thermal").strip(), "hard:1:0")
        zone(8, "cpu-gpu", 455, "enabled")
        self.assertEqual(sample(), ("455", "455"))
        zone(8, "cpu-gpu", 930, "enabled")
        self.assertEqual(self.command("thermal").strip(), "hard:1:0")
        zone(8, "cpu-gpu", 1210, "enabled")
        self.assertEqual(sample(), ("1210", "1210"))

    def test_gpu_table_units_and_devfreq(self):
        root = self.root / "sensors" / "sys" / "class"
        kgsl = root / "kgsl" / "kgsl-3d0"
        kgsl.mkdir(parents=True)
        (kgsl / "gpuclk").write_text("600000000")
        (kgsl / "max_clock_mhz").write_text("600")
        def ratio():
            result = self.command("step", train=False, hints=True, debug="1")
            return dict(item.split("=") for item in result.split()[3:])["gpu_ratio_pct"]

        table = kgsl / "gpu_available_frequencies"
        for values in ("300, 900 600", "300000000 900000000\n600000000\n"):
            table.write_text(values)
            self.assertEqual(ratio(), "67")
        table.write_text("900 600000000")
        self.assertEqual(ratio(), "50")
        (kgsl / "freq_table_mhz").write_text("1200 600 342")
        (kgsl / "gpuclk").write_text("342000000")
        self.assertEqual(ratio(), "29")
        (kgsl / "gpuclk").unlink()
        mali = root / "devfreq" / "1234.mali"
        mali.mkdir(parents=True)
        (mali / "cur_freq").write_text("400000000")
        (mali / "available_frequencies").write_text("400000000, 1000000000 700000000")
        self.assertEqual(ratio(), "40")

    def test_three_digit_walls(self):
        zone = self.root / "sensors" / "thermal_zone0"
        zone.mkdir(parents=True)
        (zone / "type").write_text("cpu")
        def probe(temp, walls, battery=300):
            (zone / "temp").write_text(str(temp * 1000))
            return self.command("thermal", walls=walls, battery=battery).split(":")[0]
        high = (119, 120, 120, 120)
        self.assertEqual(probe(118, high), "normal")
        self.assertEqual(probe(119, high), "soft")
        self.assertEqual(probe(120, high), "hard")
        self.assertEqual(probe(121, high), "hard")
        self.assertEqual(probe(119, (120,) * 4, 1199), "normal")
        self.assertEqual(probe(120, (120,) * 4), "hard")
        self.assertEqual(probe(50, high, 1200), "battery")
        self.assertEqual(probe(92, (121,) * 4), "hard")
        self.assertEqual(probe(50, (121,) * 4, 420), "battery")

    def test_ai_shield_and_three_digit_training_wall(self):
        for temp, reason in [(119, "session"), (120, "thermal")]:
            out = self.command("step", obs=f"85,85,{temp}", train_temp="120", walls=(120,) * 4)
            self.assertEqual(out.strip(), "30 30")
            self.assertEqual(self.read_status()["train_reason"], reason)
        for temp in (70, 78, 80):
            self.command("step", obs=f"80,80,{temp}", train_temp="120", walls=(120,) * 4)
            self.assertEqual(float(self.read_status()["active_eps_pct"]) > 0, temp == 78)

    def test_custom_battery_and_assist(self):
        walls = (65, 76, 38, 55)
        for temp in (50, 54, 55):
            self.command("step", obs=f"70,70,{temp}", walls=walls)
            status = self.read_status()
            self.assertEqual(float(status["active_eps_pct"]) > 0, temp == 54)
        self.command("step", walls=walls, battery=380, train_temp="off")
        self.assertEqual(self.read_status()["train_reason"], "context")

    def test_invalid_telemetry_breaks_both_edges(self):
        app = "com.example.invalid"
        for _ in range(17):
            self.command("step", app=app)
        before = [file.read_bytes() for file in (self.live, self.replay, self.state/"profiles.bin")]
        for obs in ("-1,-1,50", "-1,25,45", "40,-1,43", "30,20,-1"):
            self.command("step", app=app, obs=obs)
            s = self.read_status()
            self.assertEqual(s["train_reason"], "telemetry")
            self.assertEqual(float(s["active_lr"]) + float(s["active_eps_pct"]), 0)
            self.command("step", app=app)
            self.assertEqual(self.read_status()["train_reason"], "session")
        self.command("step", app=app, busy=True)
        self.assertEqual(self.read_status()["train_reason"], "context")
        self.command("step", app=app, obs="80,80,92")
        s = self.read_status()
        self.assertEqual((s["train_reason"], s["prev_cpu"], s["prev_gpu"]), ("thermal","30","30"))
        self.assertEqual((s["invalid_samples"], s["train_samples"]), ("4","16"))
        self.assertEqual(before, [f.read_bytes() for f in (self.live, self.replay, self.state/"profiles.bin")])

    def test_real_weights_and_stable_recovery(self):
        for _ in range(17):
            self.command("step")
        stable = (self.state/"stable.bin").read_bytes()
        self.assertEqual(stable, self.live.read_bytes())
        for _ in range(4):
            self.command("step")
        current = self.live.read_bytes()
        self.assertNotEqual(stable, current)
        self.assertEqual(len(stable),len(current))
        for bad in (current[:36], current[:60] + struct.pack("f",float("nan")) + current[64:]):
            self.live.write_bytes(bad)
            self.command("step")
            self.assertEqual(self.live.read_bytes(),stable)
            self.assertEqual(self.read_status()["train_reason"], "rollback")
        self.assertEqual(self.read_status()["rollbacks"], "2")
        self.command("reset")
        self.assertFalse((self.state/"stable.bin").exists())
        self.status(0,0,0)

    def test_invalid_sensor_holds_that_axis_until_thermal_override(self):
        self.assertEqual(self.command("step", obs="-1,-1,45").strip(), "100 100")
        self.assertEqual(self.command("step", obs="-1,-1,93").strip(), "30 30")
        self.status(2, 0, 0)
        self.assertFalse(self.replay.exists())

    def test_core_deltas_and_hottest_zone(self):
        root = self.root / "sensors"
        root.mkdir()
        for i, (kind, temp) in enumerate([("soc", 48000), ("CPU0", 49000), ("cpu7", 51000),
                                          ("gpu0", 47), ("gpu1", 52000), ("battery_soc", 99)]):
            zone = root / f"thermal_zone{i}"
            zone.mkdir()
            (zone / "type").write_text(f"{kind}\n")
            (zone / "temp").write_text(f"{temp}\n")

        def sample(i, present=True):
            # One of eight CPUs is busy. Guest ticks are included in user ticks.
            rows = f"cpu  {100*i} 0 0 {700*i} 0 0 0 0 {100*i} 0\n"
            if present:
                rows += f"cpu7 {100*i} 0 0 0 0 0 0 0 {100*i} 0\n"
            (root / "stat").write_text(rows)
            cpu, gpu, delay, *fields = self.command(
                "step", obs="0,5,45", hints=True, debug="1", train=False).split()
            return int(cpu), int(gpu), int(delay), dict(item.split("=") for item in fields)

        self.assertEqual(sample(1)[3]["cpu_util_pct"], "-1")
        cpu, _, delay, fields = sample(2)
        self.assertEqual(fields["cpu_util_pct"], "13")
        self.assertEqual((fields["cpu_temp_decic"], fields["gpu_temp_decic"]), ("510", "520"))
        self.assertLess(int(fields["raw_cpu"]), 60)
        self.assertGreaterEqual(cpu, 60)
        self.assertEqual(delay, 0)
        sample(3, present=False)
        cpu, _, _, fields = sample(4)
        self.assertEqual(cpu, int(fields["raw_cpu"]))
        (root / "thermal_zone2/temp").write_text("93000\n")
        self.assertEqual(sample(5)[:2], (30, 30))
        (root / "thermal_zone2/temp").write_text("invalid\n")
        (root / "thermal_zone4/temp").write_text("92000\n")
        self.assertEqual(sample(6)[:2], (30, 30))

    def test_short_cpu_pressure_interrupts_learning_only_on_good_deltas(self):
        root = self.root / "sensors"
        zone = root / "thermal_zone0"
        zone.mkdir(parents=True)
        (zone / "type").write_text("cpu")
        (zone / "temp").write_text("45700")
        pressure = root / "proc" / "pressure"
        pressure.mkdir(parents=True)

        def sample(seconds, total, avg=4, new=False):
            (root / "stat").write_text(f"cpu  {seconds * 30} 0 0 {seconds * 70}\n")
            (root / "proc" / "uptime").write_text(f"{seconds}.00 150.20\n")
            (pressure / "cpu").write_text(f"some avg10={avg}.00 total={total}\n")
            self.command("step", app="com.example.psi", new_session=new)
            status = self.read_status()
            self.assertEqual(status["last_cpu_avg10"], str(avg))
            self.assertEqual(status["last_cpu_temp_decic"], "457")
            self.assertEqual(status["last_gpu_temp_decic"], "-1")
            return status["last_cpu_stall_pct"], status["train_reason"], status["train_samples"]

        self.assertEqual(sample(10, 1000000), ("-1", "telemetry", "0"))
        self.assertEqual(sample(13, 1150000), ("5", "session", "0"))
        self.assertEqual(sample(16, 1300000), ("5", "active", "1"))
        self.assertEqual(sample(19, 3100000), ("60", "context", "1"))
        self.assertEqual(sample(22, 3100000), ("0", "session", "1"))
        self.assertEqual(sample(25, 3200000, avg=51), ("3", "context", "1"))
        self.assertEqual(sample(28, 5200000, new=True), ("-1", "session", "1"))
        self.assertEqual(sample(31, 0), ("-1", "active", "2"))
        self.assertEqual(sample(34, "bad"), ("-1", "active", "3"))
        self.assertEqual(sample(37, 2700000), ("-1", "active", "4"))

    def test_saturation_and_missing_utilization(self):
        for _ in range(4):
            self.command("step", train=False, obs="5,5,45")
        caps = []
        for _ in range(4):
            caps.append(tuple(map(int, self.command("step", train=False, obs="100,100,50").split())))
        self.assertGreaterEqual(min(caps[-1]), 90)
        self.assertTrue(all(c <= nc and g <= ng for (c,g),(nc,ng) in zip(caps, caps[1:])))
        self.assertEqual(self.command("step", obs="-1,-1,45").strip(), "%d %d" % caps[-1])
        cpu, gpu = map(int, self.command("step", obs="100,100,80").split())
        self.assertLessEqual(cpu, 75)
        self.assertLessEqual(gpu, 70)

    def test_scene_profiles_and_decay(self):
        app = "com.example.mix"
        for _ in range(35):
            self.command("step", app=app, obs="5,5,40")
        s = self.read_status()
        self.assertAlmostEqual(float(s["active_lr"]), 1e-6, places=9)
        self.assertEqual(float(s["active_eps_pct"]), .25)
        for _ in range(6):
            self.command("step", app=app, obs="100,100,55")
        s = self.read_status()
        self.assertEqual(s["profile_apps"], "1")
        self.assertGreaterEqual(int(s["profile_scenes"]), 2)
        self.assertEqual(float(s["active_eps_pct"]), .5)

    def test_archive_wrap_and_corruption(self):
        # Exercise the same ring implementation with a smaller test policy.
        policy = self.root / "ai/policy.txt"
        # The binary artifact carries the replay capacity too. Force the
        # compatibility text loader after editing the policy for this test.
        binary = self.root / "ai/model.bin"
        if binary.exists():
            binary.unlink()
        policy.write_text(policy.read_text().replace("replay_size 512","replay_size 16"))
        for _ in range(23):
            self.command("step", obs="10,10,40")
        self.status(23,16,2)
        self.assertEqual(self.read_status()["archive"], "6")
        data = bytearray(self.replay.read_bytes())
        self.assertEqual(len(data), 32 + 22 * 160)
        data[32:36] = struct.pack("f",float("nan"))
        self.replay.write_bytes(data)
        for _ in range(12):
            self.command("step", obs="10,10,40")
        self.assertEqual(self.read_status()["adam_t"], "5")
        self.replay.write_bytes(self.replay.read_bytes()[:-1])
        self.status(35,0,5)
        self.command("step")
        self.status(36,1,5)
        self.replay.write_bytes(b"corrupt")
        self.status(36,0,5)

    def test_capacity_and_old_state(self):
        for _ in range(69):
            self.command("step")
        self.status(69,68,14)
        self.assertEqual(self.read_status()["replay_capacity"],"512")
        state = self.state / "state.txt"
        state.write_text(state.read_text().split("train_samples")[0])
        for _ in range(4):
            self.command("step")
        self.status(73,72,15)


if __name__ == "__main__":
    unittest.main()
