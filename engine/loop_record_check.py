"""Live loop recording through the Studio, on either engine (WASAPI shared).

    .venv\\Scripts\\python.exe engine\\loop_record_check.py [realtime|classic]

A temporary copy of the Mary song; its first section is shortened to 4 beats
(~2.3 s), the count-in is off, the Lead is armed (monitoring off), and the section
is loop-recorded for ~5.6 s from the Yeti. Expected: 2 complete passes as takes
(a third, cut short just after the wrap, is dropped), the newest complete one heard.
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
    which = sys.argv[1] if len(sys.argv) > 1 else "realtime"
    faulthandler.dump_traceback_later(90, exit=True)
    cfg = tempfile.mkdtemp(prefix="strata_loop_cfg_")
    os.environ["ACAPELLA_CONFIG_DIR"] = cfg
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    sys.path.insert(0, str(ROOT))
    import json
    (Path(cfg) / "Acapella Studio").mkdir()
    (Path(cfg) / "Acapella Studio" / "preferences.json").write_text(json.dumps(
        {"audio_engine": "realtime" if which == "realtime" else "classic", "audio_configured": True}))
    import soundfile as sf

    from acapella.core.session import Session
    from acapella.core.studio import Studio

    work = Path(tempfile.mkdtemp(prefix="strata_loop_")) / SONG.name
    shutil.copytree(SONG, work)
    st = Studio(Session.open(work))
    orig = type(st)._loop_takes
    def spy(self, data, sr, result, context, preroll):
        print(f"   [debug] capture {len(data)/sr:.2f} s, preroll {preroll/sr:.2f} s, latency {result.latency_samples} samples, frames {result.frames}")
        return orig(self, data, sr, result, context, preroll)
    type(st)._loop_takes = spy
    s = st.project.settings
    s.input_device = "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
    s.output_device = "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
    s.exclusive_mode, s.click_enabled, s.count_in_bars, s.sample_rate = False, False, 0, 48000
    s.monitor_enabled = False
    section = st.project.ordered_sections()[0]
    section.end_beat = section.start_beat + 4.0
    lead = next(t for t in st.project.tracks if t.name == "Lead")
    lead.armed = True
    status = st.apply_audio_settings()
    print(f"engine: {type(st.engine).__name__}  audio: {status.message}")
    st.wait_for_render(120)
    takes_before = len(st.project.takes)
    st.start_recording(section, loop=True)      # may first wait (<=3.5 s) for the latency figure
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 5.6:
        time.sleep(0.1)
    takes = st.finish_recording()
    tm = st.project.score.tempo_map
    loop_s = tm.beat_to_time(section.end_beat) - tm.beat_to_time(section.start_beat)
    print(f"loop {loop_s:.2f} s, recorded ~5.6 s -> {len(takes)} takes (expected 2): "
          + ", ".join(f"{t.name} {t.duration:.2f} s" for t in takes))
    for t in takes:
        audio, sr = sf.read(str(st.session.audio_dir / t.file), dtype="float32")
        print(f"   {t.name}: {len(audio) / sr:.2f} s of audio")
    heard = [c for c in st.project.clips_on(lead.id) if not c.mute and c.take_id in {t.id for t in takes}]
    print(f"heard: {[c.name for c in heard]}; lanes shown: {lead.show_takes}; "
          f"takes in project {takes_before} -> {len(st.project.takes)}; messages: {st.messages[-1:]}")
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
