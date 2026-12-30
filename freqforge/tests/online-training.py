"""Run after build-ai.sh. Only a temporary copy of the policy receives updates."""
import os
from pathlib import Path
import shutil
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

    def command(self, action, train=True, new_session=False):
        env = dict(os.environ, FREQFORGE_MODDIR=str(self.root), FREQFORGE_TRAIN=str(int(train)))
        env.pop("FREQFORGE_NEW_SESSION", None)
        if new_session:
            env["FREQFORGE_NEW_SESSION"] = "1"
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

    def test_replay_capacity_and_old_state(self):
        for _ in range(69):
            self.command("step")
        self.status(69, 64, 16)
        state = self.state / "state.txt"
        state.write_text(state.read_text().split("train_samples")[0])
        for _ in range(4):
            self.command("step")
        self.status(73, 64, 17)
        self.live.write_bytes(self.live.read_bytes()[:36])
        self.status(73, 64, 0)


if __name__ == "__main__":
    unittest.main()
