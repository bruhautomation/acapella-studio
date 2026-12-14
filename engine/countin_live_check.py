"""Live count-in check through the real-time server, with the clicks actually played.

    .venv\\Scripts\\python.exe engine\\countin_live_check.py [--out=PATH]

Plays through "Realtek Digital Output" and records from "Stereo Mix" (Windows'
loopback of that output), so the take holds exactly what was heard. Guide tones
and every track are silenced: the only sound is the click. Records from beat 8
with a two-bar count-in, logs what the playhead and the countdown reported during
the count-in, then finds the clicks in the captured file and prints their spacing.
Hard cap 90 s. Uses a scratch config folder; the user's preferences are untouched.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-countin-live-"))
os.environ.pop("ACAPELLA_NO_AUDIO", None)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

OUT_NAME = "Realtek Digital Output"
IN_NAME = "Stereo Mix"


def onsets(x: np.ndarray, sr: int, threshold: float) -> list[int]:
    loud = np.abs(x) > threshold
    starts = np.flatnonzero(loud & ~np.concatenate([[False], loud[:-1]]))
    keep, last = [], -sr
    for s in starts:
        if s - last > sr // 10:
            keep.append(int(s))
            last = s
    return keep


def main() -> int:
    faulthandler.dump_traceback_later(90, exit=True)
    from acapella.audio import devices as dv
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from tests.midi_fixtures import satb_multitrack

    devices = dv.list_devices()
    inp = next((d for d in devices if IN_NAME in d.name and "WASAPI" in d.host_api and d.max_input_channels), None)
    out = next((d for d in devices if OUT_NAME in d.name and "WASAPI" in d.host_api and d.max_output_channels), None)
    if inp is None or out is None:
        print("no loopback pair found:", inp, out)
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="strata-countin-proj-"))
    studio = Studio(Session.new("Count-in live"))
    studio.prefs.audio_engine = "realtime"
    studio.engine.close()
    studio.engine = studio._make_engine()
    studio.engine.on_stop = studio._on_transport_stopped
    studio.import_midi(satb_multitrack(tmp / "satb.mid"))
    studio.save_project(tmp / "Count-in live")
    st = studio.project.settings
    st.input_device, st.output_device = dv.device_label(inp) if hasattr(dv, "device_label") else inp.name, \
        dv.device_label(out) if hasattr(dv, "device_label") else out.name
    st.exclusive_mode = False
    st.count_in_bars, st.count_in_enabled = 2, True
    st.click_enabled, st.click_gain_db = ("--metronome" in sys.argv), 0.0   # off: the count-in must still sound
    st.guide_tones_enabled = False
    st.latency_mode = "manual"
    for t in studio.project.tracks:
        t.armed, t.mute = False, True
    studio.project.tracks[0].armed = True
    status = studio.apply_audio_settings()
    print("audio:", status, "| realtime:", studio.realtime, "| engine:", type(studio.engine).__name__)
    if not studio.audio.ready:
        return 3
    time.sleep(1.5)
    tm = studio.project.score.tempo_map
    try:
        at = float(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--at=")), "8"))
        studio.engine.call("capture", seconds=12.0)            # record the device output itself
        studio.start_recording(at_beat=at)
        ctx = studio._recording_context
        print(f"record from beat {ctx['record_beat']:.2f}, take starts at {ctx['start_beat']:.2f}")
        t0 = time.monotonic()
        lead = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
        seen = []
        while time.monotonic() - t0 < lead + 2.0:
            studio.service()
            state = studio.count_in_state()
            seen.append((round(time.monotonic() - t0, 2), round(studio.position_beat, 2),
                         None if state is None else state["remaining"]))
            time.sleep(0.05)
        takes = studio.finish_recording()
        # What the server actually sent to the output device: its output tap
        # records each block's peak, after everything (preview voice included).
        blocks = studio.engine.call("blocks", since=0.0, limit=60000).get("blocks", [])
        heard = Path(tempfile.mkdtemp()) / "device-output.wav"
        studio.engine.call("capture_save", file=str(heard))
        out_audio, out_sr = sf.read(str(heard), dtype="float32", always_2d=True)
        y = out_audio.mean(axis=1)
        hits_out = onsets(y, out_sr, max(0.02, float(np.max(np.abs(y))) * 0.3)) if len(y) else []
        beat_s_ = tm.beat_to_time(1.0) - tm.beat_to_time(0.0)
        print(f"DEVICE OUTPUT (recorded): {len(hits_out)} clicks at",
              [round(h / out_sr, 3) for h in hits_out])
        if len(hits_out) > 1:
            g = np.diff(hits_out) / out_sr
            print(f"  spacing mean {g.mean() * 1000:.1f} ms (beat {beat_s_ * 1000:.1f} ms), "
                  f"max error {np.max(np.abs(g - beat_s_)) * 1000:.2f} ms")
    finally:
        studio.engine.close()
    blocks = [(float(t), float(db)) for t, db in blocks]
    if blocks:
        t_end = blocks[-1][0]
        window = [(t, db) for t, db in blocks if t >= t_end - (lead + 3.0) * 1000.0]
        out_hits, quiet = [], True
        for t, db in window:
            if quiet and db > -40.0:
                out_hits.append(t)
                quiet = False
            elif db < -60.0:
                quiet = True
        beat_ms = 1000.0 * (tm.beat_to_time(1.0) - tm.beat_to_time(0.0))
        print(f"OUTPUT (server tap): {len(out_hits)} clicks; times (ms from first):",
              [round(t - out_hits[0]) for t in out_hits] if out_hits else [])
        if len(out_hits) > 1:
            g = np.diff(out_hits)
            print(f"  spacing mean {g.mean():.1f} ms (a beat is {beat_ms:.1f} ms), max error {np.max(np.abs(g - beat_ms)):.1f} ms")
    shown = [s for s in seen if s[2] is not None]
    print(f"countdown shown on {len(shown)}/{len(seen)} polls; numbers seen: "
          f"{sorted({s[2] for s in shown}, reverse=True)}")
    print("polls (t, beat, remaining):", seen[:40:3], "...", seen[-3:])
    if not takes:
        print("no take came back")
        return 4
    take = takes[0]
    data, sr = sf.read(str(studio.session.audio_dir / take.file), dtype="float32", always_2d=True)
    x = data.mean(axis=1)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    hits = onsets(x, sr, max(0.02, peak * 0.3))
    beat_s = 60.0 / tm.bpm_at(0) if hasattr(tm, "bpm_at") else 60.0 / tm.events[0].bpm
    print(f"take: {len(x) / sr:.2f} s, peak {peak:.3f}; clicks found: {len(hits)}")
    if len(hits) > 1:
        gaps = np.diff(hits) / sr
        print("click times (s):", [round(h / sr, 3) for h in hits])
        print(f"spacing: mean {gaps.mean():.3f} s (a beat is {beat_s:.3f} s), max error "
              f"{np.max(np.abs(gaps - beat_s)) * 1000:.1f} ms")
    if args := [a for a in sys.argv if a.startswith("--out=")]:
        sf.write(args[0].split("=", 1)[1], data, sr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
