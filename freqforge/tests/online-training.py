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

    def command(self, action, train=True, new_session=False, app=None, hints=False, debug=None):
        env = dict(os.environ, FREQFORGE_MODDIR=str(self.root), FREQFORGE_TRAIN=str(int(train)))
        for key in ("FREQFORGE_NEW_SESSION", "FREQFORGE_APP", "FREQFORGE_HINTS", "FREQFORGE_DEBUG"):
            env.pop(key, None)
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
        for _ in range(8):
            self.command("step")
        self.status(8, 7, 0)
        self.assertFalse(self.live.exists())
        self.command("step")
        self.status(9, 8, 1)
        files = (self.live, self.replay)
        before = [(f.stat().st_mtime_ns, f.read_bytes()) for f in files]
        for _ in range(5):
            caps = self.command("step", train=False).split()
            self.assertEqual(len(caps), 2)
            self.assertTrue(all(1 <= int(v) <= 100 for v in caps))
        self.status(14, 8, 1)
        self.assertEqual(before, [(f.stat().st_mtime_ns, f.read_bytes()) for f in files])
        self.command("step")
        self.status(15, 8, 1)
        for _ in range(3):
            self.command("step")
        self.status(18, 11, 1)
        self.assertEqual(self.live.stat().st_mtime_ns, before[0][0])
        self.command("step", new_session=True)
        self.status(19, 11, 1)
        self.command("step")
        self.status(20, 12, 2)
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
        for _ in range(4):
            self.command("step", app=app)
        keys = set("cpu_util_pct gpu_util_pct cpu_temp_decic gpu_temp_decic battery_pct "
                   "battery_temp_decic charging mem_pressure io_pressure cpu_pressure raw_cpu "
                   "raw_gpu train train_samples adam_t profile_samples context_deferred "
                   "hot_streak cooldown".split())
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
            self.assertEqual(values["train_samples"], 8)
            self.assertEqual(values["adam_t"], 1)
            self.assertTrue(1 <= values["raw_cpu"] <= 100 and 1 <= values["raw_gpu"] <= 100)
            status = dict(row.split("=") for row in self.command("status").splitlines())
            self.assertEqual([cpu, gpu, delay],
                             [status[k] for k in ("prev_cpu", "prev_gpu", "extra_delay")])
            for key in values.keys() & status.keys():
                self.assertEqual(values[key], int(status[key]), key)

    def test_replay_capacity_and_old_state(self):
        for _ in range(69):
            self.command("step")
        self.status(69, 64, 16)
        self.assertEqual(struct.unpack_from("i", self.replay.read_bytes()), (64,))
        state = self.state / "state.txt"
        state.write_text(state.read_text().split("train_samples")[0])
        for _ in range(4):
            self.command("step")
        self.status(73, 64, 17)
        self.live.write_bytes(self.live.read_bytes()[:36])
        self.status(73, 64, 0)

    def test_shrink_wrap_and_corrupt_replay(self):
        for _ in range(7):
            self.command("step")
        policy = self.root / "ai/policy.txt"
        policy.write_text(policy.read_text().replace("replay_size 64", "replay_size 3"))
        record = struct.Struct("36fifi")
        data = bytearray(self.replay.read_bytes())
        self.assertEqual(len(data), 4 + 6 * record.size)
        for i in range(6):
            struct.pack_into("f", data, 4 + i * record.size, float(i))
        self.replay.write_bytes(data)
        self.command("step")
        self.status(8, 3, 0)
        data = bytearray(self.replay.read_bytes())
        self.assertEqual(len(data), 4 + 3 * record.size)
        self.assertEqual([record.unpack_from(data, 4 + i * record.size)[0]
                          for i in range(2)], [4.0, 5.0])
        self.command("step")
        self.status(9, 3, 1)
        truncated = data[:-1]
        struct.pack_into("i", data, 4 + 36 * 4, -1)
        self.replay.write_bytes(data)
        self.status(9, 0, 1)
        self.replay.write_bytes(truncated)
        self.status(9, 0, 1)
        self.command("step")
        self.status(10, 1, 1)


if __name__ == "__main__":
    unittest.main()
