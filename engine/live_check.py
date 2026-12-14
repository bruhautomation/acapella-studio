"""Short live check of the real-time engine through the real Studio (no window).

    .venv\\Scripts\\python.exe engine\\live_check.py [seconds<=20]

Opens a temporary copy of the Mary song with a temporary ACAPELLA_CONFIG_DIR, uses
the Yeti in WASAPI *shared* mode, plays for a few seconds, moves a fader and mutes a
part while playing, and prints what the engine reported. Hard cap: 60 s.
"""
from __future__ import annotations

import faulthandler
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"


def main() -> None:
    secs = min(20.0, float(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else 8.0)
    faulthandler.dump_traceback_later(60, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_live_cfg_")
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    sys.path.insert(0, str(ROOT))
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    work = Path(tempfile.mkdtemp(prefix="strata_live_")) / SONG.name
    shutil.copytree(SONG, work)
    studio = Studio(Session.open(work))
    s = studio.project.settings
    asio = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--asio=")), None)
    if asio:                      # e.g. --asio="FL Studio ASIO  [ASIO, 2 ch]"
        s.input_device = s.output_device = asio
        s.exclusive_mode = True
    else:
        s.input_device = "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
        s.output_device = "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
        s.exclusive_mode = False
    s.sample_rate = 48000
    s.click_enabled = False
    t0 = time.perf_counter()
    status = studio.apply_audio_settings()
    print(f"engine: {type(studio.engine).__name__} realtime={studio.realtime}  "
          f"audio: {status.ready} {status.message} {status.warning}  ({time.perf_counter()-t0:.2f} s)")
    if not status.ready:
        studio.shutdown()
        return
    t1 = time.perf_counter()
    studio.request_render("live check")
    studio.wait_for_render(40)
    print(f"first sync (stems) {time.perf_counter()-t1:.2f} s; warnings: {studio.render_state.warnings[:3]}")
    bpm = studio.project.score.tempo_map.events[0].bpm
    studio.play(20.0 * bpm / 60.0)
    time.sleep(0.3)
    lead = next(t for t in studio.project.tracks if t.name == "Lead")
    marks = []
    start = time.perf_counter()
    while time.perf_counter() - start < secs:
        el = time.perf_counter() - start
        if not marks and el > secs * 0.33:
            tc = time.perf_counter()
            studio.session.begin("live fader")
            lead.gain_db = -20.0
            studio.session.commit("mixer")
            studio.request_render("mixer")
            marks.append(("fader -20 dB on Lead", (time.perf_counter() - tc) * 1000))
        if len(marks) == 1 and el > secs * 0.66:
            tc = time.perf_counter()
            studio.session.begin("live mute")
            lead.mute = True
            studio.session.commit("mixer")
            studio.request_render("mixer")
            marks.append(("mute Lead", (time.perf_counter() - tc) * 1000))
        lv = studio.render_state.last_result
        lead_lv = lv.level_at(lead.id, 0) if lv is not None else 0.0
        master = lv.level_at("master", 0) if lv is not None else 0.0
        print(f"  t={el:4.1f}s pos={studio.engine.position / studio.engine.sample_rate:6.2f}s "
              f"state={studio.engine.state.value:8s} lead={lead_lv:.3f} master={master:.3f} "
              f"cpu={studio.engine.cpu:.3f} xruns={studio.engine.xruns}")
        time.sleep(0.5)
    studio.stop()
    for what, ms in marks:
        print(f"{what}: edit -> sent to engine in {ms:.1f} ms")
    studio.shutdown()
    time.sleep(0.5)
    shutil.rmtree(work.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
