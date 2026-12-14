"""Short live recording check through the real-time server (WASAPI shared).

    .venv\\Scripts\\python.exe engine\\record_check.py [seconds<=10]

Opens the Yeti (mic in, speakers out) in shared mode through EngineClient, records
a few seconds with monitoring off, and checks the take that comes back: its length,
its level, and how the device's xrun counter behaved. Nothing is played except
silence; the take is written to a temp folder and deleted. Hard cap 60 s.
"""
from __future__ import annotations

import faulthandler
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.audio import devices as dv  # noqa: E402
from acapella.audio.realtime import EngineClient  # noqa: E402


def main() -> None:
    secs = min(10.0, float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 3.0)
    arg = lambda name, default: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)
    channels = int(arg("channels", "1"))
    asio = arg("asio", "")
    faulthandler.dump_traceback_later(60, exit=True)
    devices = dv.list_devices()
    if asio:
        inp = dv.find_by_name(asio, "in", devices)
        out = dv.find_by_name(asio, "out", devices)
    else:
        inp = dv.find_by_name("Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]", "in", devices)
        out = dv.find_by_name("Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]", "out", devices)
    engine = EngineClient()
    engine.configure(inp, out, sample_rate=48000, block_size=256 if asio else 480, exclusive=bool(asio),
                     in_channels=channels)
    tmp = Path(tempfile.mkdtemp(prefix="strata_rec_check_"))
    try:
        engine.open(attempts=1)
        print("device:", engine.last_status, engine.sample_rate, engine.block_size)
        engine.call("scene_reset")
        tap: list = []
        engine.input_tap = tap                       # the assistant's voice input path
        time.sleep(1.0)
        got = sum(len(c) for c in tap)
        print(f"input tap: {got} samples in ~1 s (expected ~{engine.sample_rate})")
        engine.input_tap = None
        time.sleep(0.5)
        x0 = engine.server_xruns
        late0 = engine.xruns
        engine.start_record(tmp / "take.wav", 0, channels=channels)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < secs:
            time.sleep(0.25)
        engine.stop()
        res = engine.stop_record()
        x1 = engine.server_xruns
        print(f"device xrun counter during the take: {x1 - x0}  (late callbacks total {engine.xruns - late0})")
        if res is None:
            print("no take came back")
            return
        audio, sr = sf.read(str(res.path), dtype="float32", always_2d=True)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
        print(f"take: {res.frames} frames @ {res.sample_rate} Hz = {res.frames / res.sample_rate:.2f} s "
              f"(asked {secs:.2f} s), {res.channels} ch, file {audio.shape}, "
              f"peak {20*np.log10(peak+1e-9):.1f} dBFS, rms {20*np.log10(rms+1e-9):.1f} dBFS, "
              f"start_frame {res.start_frame}, latency to trim {res.latency_samples}")
        print(f"live peaks drawn while recording: {engine.recording_peaks().size}")
    finally:
        engine.close()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
