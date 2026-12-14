"""Live check: in Replace mode the old part is silent from the moment recording starts.

    .venv\\Scripts\\python.exe engine\\replace_live_check.py [replace|new]

Real-time server ("Realtek Digital Output" out, the Yeti mic in). The armed track
holds a loud steady tone over the whole song; metronome and monitoring off, so the
tone is the only sound. Records at beat 8 (60 bpm: 8 s) with a one-bar count-in
and reads the server's output tap: the level before and after the record point.
Replace must be silent from it; New take (the control) keeps playing. Cap 90 s.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-replace-live-"))
os.environ.pop("ACAPELLA_NO_AUDIO", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402


def main() -> int:
    faulthandler.dump_traceback_later(90, exit=True)
    mode = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "replace"
    bars = int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--bars=")), "1"))
    from acapella.audio import devices as dv
    from acapella.core.model import Clip, Take
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.core.timebase import TempoEvent

    studio = Studio(Session.new("Replace live"))
    studio.prefs.audio_engine = "realtime"
    studio.engine.close()
    studio.engine = studio._make_engine()
    studio.engine.on_stop = studio._on_transport_stopped
    studio.project.score.tempo_map.events = [TempoEvent(0.0, 60.0)]
    lead = studio.add_track("Lead")
    tmp = Path(tempfile.mkdtemp())
    studio.save_project(tmp / "Replace live")
    sr = 48000
    t = np.arange(sr * 30) / sr
    path = studio.session.audio_dir / "old-part.wav"
    sf.write(str(path), (0.5 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), sr)
    take = Take(track_id=lead.id, file=path.name, duration=30.0, sample_rate=sr, name="Old part")
    studio.project.takes.append(take)
    studio.project.clips.append(Clip(track_id=lead.id, take_id=take.id, start_beat=0.0, name="Old part"))
    for slot in lead.fx.slots:
        slot.bypass = True
    devs = dv.list_devices()
    inp = next(d for d in devs if "Yeti" in d.name and "WASAPI" in d.host_api and d.max_input_channels)
    out = next(d for d in devs if "Realtek Digital Output" in d.name and "WASAPI" in d.host_api)
    st = studio.project.settings
    st.input_device, st.output_device, st.exclusive_mode = inp.label("in"), out.label("out"), False
    st.count_in_bars, st.count_in_enabled, st.click_enabled = max(1, bars), bars > 0, False
    st.monitor_enabled, st.guide_tones_enabled, st.record_mode = False, False, mode
    st.latency_mode = "manual"
    lead.armed = True
    studio.apply_audio_settings()
    print("realtime:", studio.realtime, "| mode:", studio.record_mode())
    if not studio.realtime:
        return 2
    # Let the first render reach the server.
    t0 = time.monotonic()
    while time.monotonic() - t0 < 8.0:
        studio.service()
        time.sleep(0.05)
    try:
        server_now = lambda: float(studio.engine.call("status").get("now", 0.0))  # noqa: E731
        studio.start_recording(at_beat=8.0)
        start_ms = server_now()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 7.5:                    # 4 s count-in + 3.5 s of the take
            studio.service()
            time.sleep(0.03)
        studio.finish_recording()
        blocks = studio.engine.call("blocks", since=start_ms - 100.0, limit=60000).get("blocks", [])
    finally:
        studio.engine.close()
    pts = [(float(t) - start_ms, float(db)) for t, db in blocks]
    if not pts:
        print("no output blocks")
        return 3
    # The record point: one bar (4 s at 60 bpm) after Record with a count-in; at once without.
    rp = 4000.0 * bars
    def level(a, b):
        sel = [db for t, db in pts if a <= t < b]
        return (max(sel) if sel else -120.0, len(sel))
    for a, b, label in ((500, rp - 200, "count-in (old part may play)"), (rp + 1, rp + 3000, "after the record point")):
        peak, n = level(a, b)
        print(f"  {label:32s}: peak {peak:7.1f} dBFS over {n} blocks")
    loud_before = [t for t, db in pts if t < rp + 500 and db > -50.0]
    print("  old part last heard:", f"{loud_before[-1]:.0f} ms after Record (the record point is ~{rp:.0f} ms)"
          if loud_before else "never")
    loud_after = [t for t, db in pts if t >= rp and db > -50.0]
    print("  last loud block after the record point:", f"{loud_after[-1] - rp:.0f} ms" if loud_after else "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
