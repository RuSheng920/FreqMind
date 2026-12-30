#!/usr/bin/env bash
# FreqMind 设备端二进制构建脚本
#   1. 定位 zig（PATH / $ZIG / pip 的 ziglang 包）
#   2. 编译 host 版（x86_64-windows）并跑 selftest
#   3. 交叉编译 aarch64-linux-android 静态二进制 -> freqforge/bin/freqmindd
#   4. 数值对齐：numpy 前向 vs C 前向（<1e-3）
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/src/freqmindd.c"
OUT="$HERE/bin/freqmindd"
HOST="$HERE/build/freqmindd-host.exe"

ZIG="${ZIG:-}"
if [ -z "$ZIG" ] && command -v zig >/dev/null 2>&1; then ZIG="$(command -v zig)"; fi
if [ -z "$ZIG" ]; then
  ZIG="$(python - <<'PY'
import os
try:
    import ziglang
    exe = "zig.exe" if os.name == "nt" else "zig"
    print(os.path.join(os.path.dirname(ziglang.__file__), exe))
except Exception:
    print("")
PY
)"
fi
if [ -z "$ZIG" ] || [ ! -x "$ZIG" ]; then
  echo "ERR: 找不到 zig。请先执行: python -m pip install ziglang==0.13.0" >&2
  exit 1
fi
echo "[1/4] zig: $ZIG ($("$ZIG" version))"

mkdir -p "$HERE/build" "$HERE/bin"
echo "[2/4] host build + selftest"
"$ZIG" cc -O2 -DFREQMIND_TEST_OBS -o "$HOST" "$SRC" -lm
"$HOST" selftest 200

echo "[3/4] cross build aarch64-linux-musl (静态，Android 可直接运行)"
"$ZIG" cc -Os -s -static -target aarch64-linux-musl -o "$OUT" "$SRC" -lm
chmod 0755 "$OUT"
ls -l "$OUT"

echo "[4/4] parity check (numpy vs C)"
python - "$HERE" "$HOST" <<'PY'
import os, subprocess, sys
here, exe = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(here, ".."))
import numpy as np
from freqmind.export import net_from_policy
from freqmind.features import FEATURE_DIM

policy = os.path.join(here, "ai", "policy.txt")
if not os.path.exists(policy):
    raise SystemExit("ERR: 缺少 %s，先跑 python -m freqmind.train --export" % policy)
net, meta = net_from_policy(policy)
rng = np.random.default_rng(11)
x = rng.standard_normal(FEATURE_DIM).astype(np.float32)
q_np, _ = net.forward(x)
env = dict(os.environ, FREQFORGE_MODDIR=here)
out = subprocess.check_output([exe, "q"] + ["%.9g" % float(v) for v in x], env=env).decode().split()
q_c = np.array([float(v) for v in out], dtype=np.float32)
diff = float(np.max(np.abs(q_np - q_c)))
print("[parity] dueling=%s hidden=%s max|Q_numpy-Q_c| = %.3e" % (meta.get("dueling"), meta.get("hidden"), diff))
if diff > 1e-3:
    raise SystemExit("parity FAIL")
print("[parity] OK")
PY

echo "BUILD OK -> $OUT"
