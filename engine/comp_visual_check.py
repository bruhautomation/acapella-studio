"""Visual check: loop-recorded takes in the lanes, comping, and Flatten comp.

    .venv\\Scripts\\python.exe engine\\comp_visual_check.py

The real window (Qt offscreen, app theme, Windows fonts) on a temporary copy of
the Mary song, audio disabled. A three-pass loop capture is fed through the
Studio's own pass splitter (as if the Lead had been loop-recorded over its first
section), then a stretch of pass 1 is comped in and the comp flattened.
Screenshots go to engine/results/comp/.
"""
from __future__ import annotations

import faulthandler
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"
OUT = Path(__file__).resolve().parent / "results" / "comp"


def main() -> None:
    faulthandler.dump_traceback_later(90, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_comp_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import soundfile as sf

    from acapella.audio.engine import RecordResult
    from acapella.ui.app import build_app

    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="strata_comp_")) / SONG.name
    shutil.copytree(SONG, work)
    app, w = build_app(["x", str(work)])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio
    st.wait_for_render(120)

    lead = next(t for t in st.project.tracks if t.name == "Lead")
    # A short first section to loop (the temp copy only), and the imported whole-song
    # Lead clip muted, as you would before comping a new performance over it.
    first, second = st.project.ordered_sections()[:2]
    first.end_beat = first.start_beat + 8.0
    second.start_beat = first.end_beat
    for c in st.project.clips_on(lead.id):
        c.mute = True
    section = first
    tm = st.project.score.tempo_map
    sr = st.renderer.sample_rate
    loop_len = int(round((tm.beat_to_time(section.end_beat) - tm.beat_to_time(section.start_beat)) * sr))
    # Three passes of the Lead's own singing over this section, at three levels.
    dry = st.renderer.track_dry(lead)
    a = int(round(tm.beat_to_time(section.start_beat) * sr))
    one = dry[a:a + loop_len] if dry is not None else np.zeros(loop_len, np.float32)
    capture = np.concatenate([one * g for g in (0.6, 1.0, 0.8)]).astype(np.float32)
    raw = st.session.audio_dir / "raw-visual-loop.wav"
    sf.write(str(raw), capture, sr, subtype="FLOAT")
    result = RecordResult(path=raw, start_frame=0, frames=len(capture), sample_rate=sr,
                          channels=1, latency_samples=0)
    context = {"tracks": [lead.id], "section_id": section.id, "record_beat": section.start_beat,
               "start_beat": section.start_beat, "stamp": "visual",
               "loop": (section.start_beat, section.end_beat)}
    takes = st._takes_from_recording(result, context)
    st.emit("project")
    w.arrangement.refresh()
    w.tabs.setCurrentWidget(w.takes)
    for name in ("set_context", "show_track", "set_track"):
        fn = getattr(w.takes, name, None)
        if fn is not None:
            try:
                fn(lead.id, section.id)
                break
            except TypeError:
                continue
    if hasattr(w.takes, "refresh"):
        w.takes.refresh()

    def shot(name):
        for _ in range(8):
            app.processEvents()
        w.grab().save(str(OUT / f"{name}.png"))
        print("saved", name)

    shot("1_loop_takes_in_lanes")
    # Comp the middle of pass 1 into the heard pass 2, then flatten.
    mid = (section.start_beat + section.end_beat) / 2.0
    st.comp_take(lead.id, takes[0].id, mid - 1.0, mid + 1.0)
    st.emit("project")
    w.arrangement.refresh()
    shot("2_comped")
    flat = st.flatten_comp(lead.id, section.id)
    w.arrangement.refresh()
    if hasattr(w.takes, "refresh"):
        w.takes.refresh()
    shot("3_flattened")
    print(f"takes from the loop: {[t.name for t in takes]}; flattened clip: {flat.name if flat else None}")
    print(f"undo: {st.session.undo()} -> audible on Lead in section: "
          f"{[c.name for c in st.project.clips_on(lead.id) if not c.mute and c.section_id == section.id]}")
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
