"""Simulated Focusrite / Blue Yeti takes -> check the Auto channel choice and level warnings."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.recorder import pick_channel  # noqa: E402

sr = 48000
t = np.arange(sr * 2) / sr
v = 0.3 * np.sin(2 * np.pi * 220 * t)
rng = np.random.default_rng(0)


def hiss():
    return 0.0005 * rng.standard_normal(len(t))


cases = {
    "Focusrite, mic in input 1": (np.stack([v, hiss()], 1), "input 1"),
    "Focusrite, mic in input 2": (np.stack([hiss(), v], 1), "input 2"),
    "Blue Yeti (stereo)": (np.stack([v, 0.9 * v + hiss()], 1), "both"),
    "Gain too high": (np.stack([np.clip(4 * v, -1, 1)] * 2, 1), "Clipping"),
    "Too quiet": (np.stack([0.01 * v] * 2, 1), "quiet"),
}
ok = True
for name, (data, expect) in cases.items():
    y, r = pick_channel(data, "Auto")
    text = r["channel_used"] + " " + r["warning"]
    good = expect in text and np.max(np.abs(y)) > 0.002
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  {name:26s} -> {r['channel_used']:36s} peak {r['peak']:.2f} {r['warning'][:40]}")
sys.exit(0 if ok else 1)
