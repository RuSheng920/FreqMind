"""Run after build-ai.sh. Only a temporary copy of the policy receives updates."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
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
        self.state = self.root / "state/ai"
        self.live = self.state / "live.bin"
        self.replay = self.state / "replay.bin"

    def command(self, action, train=True, new_session=False, app=None, hints=False, debug=None, obs="45,35,48", busy=False):
        env = dict(os.environ, FREQFORGE_MODDIR=str(self.root), FREQFORGE_TRAIN=str(int(train)))
        for key in ("FREQFORGE_NEW_SESSION", "FREQFORGE_APP", "FREQFORGE_HINTS", "FREQFORGE_DEBUG"):
            env.pop(key, None)
        env["FM_TEST_OBS"] = obs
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
        self.assertNotEqual(stable[24:24+2431*4], current[24:24+2431*4])
        self.assertEqual(len(stable),len(current))
        for bad in (current[:36], current[:24] + struct.pack("f",float("nan")) + current[28:]):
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
