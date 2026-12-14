"""Live: edit notes while the song plays on the real-time engine. Any gap?

    .venv\\Scripts\\python.exe engine\\live_edit_check.py

Temporary copy of the Mary song, the Yeti in WASAPI shared mode. Plays from 20 s
with only the Lead audible, from 60 s (where it sings without a break), makes three pitch edits to notes ahead of the
playhead the way the pitch editor does, and checks the server's per-block output
trace around each stem swap for a dropout, plus the underrun counter. ~15 s.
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
    faulthandler.dump_traceback_later(90, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_liveedit_cfg_")
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.dsp import correct as co

    work = Path(tempfile.mkdtemp(prefix="strata_liveedit_")) / SONG.name
    shutil.copytree(SONG, work)
    st = Studio(Session.open(work))
    s = st.project.settings
    s.input_device = "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
    s.output_device = "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
    s.exclusive_mode, s.click_enabled, s.guide_tones_enabled, s.sample_rate = False, False, False, 48000
    lead = next(t for t in st.project.tracks if t.name == "Lead")
    for t in st.project.tracks:
        t.solo = t is lead
    clip = st.project.clips_on(lead.id)[0]
    clip.correction.enabled = True
    status = st.apply_audio_settings()
    print("audio:", status.message)
    st.wait_for_render(120)
    conn = st.engine.conn
    sent = []
    call = st._bridge.sync.call

    def spy(cmd, **kw):
        if cmd == "stem" and kw.get("id") == lead.id:
            sent.append(conn.call("ping")["t_recv"])
        return call(cmd, **kw)

    st._bridge.sync.call = spy
    bpm = st.project.score.tempo_map.events[0].bpm
    st.play(60.0 * bpm / 60.0)          # the Lead sings continuously from ~52 s to ~139 s
    time.sleep(1.5)
    u0 = st.engine.underruns
    t_start = conn.call("status")["now"]
    an = st.renderer.analyse(clip)
    clip_t0 = st.project.score.tempo_map.beat_to_time(clip.start_beat)
    for i in range(3):
        pos = st.engine.position / st.engine.sample_rate - clip_t0
        ahead = [n for n in an.notes if n.start > pos + 1.0]
        note = ahead[0]
        t0 = time.perf_counter()
        st.session.begin("live edit")
        clip.note_edit(co.note_key_for(an, note)).pitch += 1.0
        st.session.commit("live edit")
        st.invalidate_clip(clip.id)
        st.wait_for_render(20)
        print(f"edit {i + 1}: note at {note.start + clip_t0:.2f} s (playhead {pos + clip_t0:.2f} s) "
              f"-> engine has it after {time.perf_counter() - t0:.2f} s")
        time.sleep(1.5)
        stt = conn.call("status"); info = [o for o in conn.call("scene_info")["owners"] if o["id"] == lead.id][0]
        print(f"   after: playing={stt['playing']} pos={stt['position']:.2f} lead clips={info['clips']} mute={info['mute']} stem=...{info['stem'][-28:]} meters_lead={stt['meters_db'] if 'meters_db' in stt else '-'}")
    blocks = conn.call("blocks", since=t_start, limit=200000)["blocks"]
    st.stop()
    print(f"underruns during the edits: {st.engine.underruns - u0}; capture glitches: {st.engine.capture_glitches}")
    t = np.array([b[0] for b in blocks]); pk = np.array([b[1] for b in blocks])
    for k, ts in enumerate(sent):
        m = (t >= ts - 100) & (t <= ts + 300)
        lv = pk[m]
        print(f"swap {k + 1}: blocks around it {lv.size}, quietest {lv.min():.1f} dB, "
              f"median {np.median(lv):.1f} dB, blocks under -80 dB: {int((lv < -80).sum())}")
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
