r"""Live: is swapping a playing part's stem seamless? (steady tone, N swaps)

    .venv\Scripts\python.exe engine\swap_check.py [swaps]

Plays a constant 220 Hz tone stem on the Yeti (WASAPI shared) and replaces it
with identical copies under new names while it plays. A steady tone has a
constant block level, so any block below it is a dropout caused by the swap.
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from acapella.audio.realtime import Connection  # noqa: E402

n_swaps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
d = tempfile.mkdtemp(prefix="strata_swap_")
sr = 48000
t = np.arange(sr * (n_swaps + 4)) / sr
sf.write(d + "/a.wav", (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, subtype="FLOAT")
for k in range(n_swaps):
    shutil.copy(d + "/a.wav", d + f"/b{k}.wav")
c = Connection()
c.start()
try:
    c.call("open", type="Windows Audio", output="Speakers (Yeti Stereo Microphone)", input="", rate=48000, block=480)
    c.call("scene_reset")
    c.call("owner_add", id="s", kind="track")
    c.call("stem", id="s", file=d + "/a.wav")
    c.call("owner_set", id="s", gain=0.3)
    c.call("play", sec=0.0)
    time.sleep(1.0)
    t0 = c.call("status")["now"]
    swaps = []
    for k in range(n_swaps):
        r = c.call("stem", id="s", file=d + f"/b{k}.wav")
        swaps.append((r["t_recv"], r["t_done"] - r["t_recv"]))
        time.sleep(0.7)
    b = np.array(c.call("blocks", since=t0, limit=100000)["blocks"])
    c.call("stop")
    bad = 0
    for k, (ts, took) in enumerate(swaps):
        m = (b[:, 0] >= ts - 50) & (b[:, 0] <= ts + 500)
        lv = b[m, 1]
        dips = int((lv < lv.max() - 1.0).sum())
        bad += dips > 0
        print(f"swap {k + 1}: swap took {took:.0f} ms; {lv.size} blocks, min {lv.min():.1f} dB, dips {dips}")
    print(f"{bad} of {n_swaps} swaps had a dropout")
finally:
    c.close()
    shutil.rmtree(d, ignore_errors=True)
