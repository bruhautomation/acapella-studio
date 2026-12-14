"""Visual check: FL-style patterns -- the pattern bar, melodic patterns painted on an
instrument part's lane (and looped), a drum pattern on a beat track, and a melodic
pattern open in the piano roll.

    .venv\\Scripts\\python.exe engine\\patterns_visual_check.py

Qt offscreen, audio disabled, temporary preferences, a new song. Screenshots go to
engine/results/patterns/.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "patterns"


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_pat_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from acapella.ui.app import build_app

    OUT.mkdir(parents=True, exist_ok=True)
    app, w = build_app(["x"])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio

    def pump():
        for _ in range(10):
            app.processEvents()

    bass = st.add_instrument_track("Synth bass", preset="pluck")
    keys = st.add_instrument_track("Keys", preset="organ")
    beat = st.add_track("Beat")
    beat_track = st.project.track_by_id(beat.id)
    beat_track.kind = "beat"
    riff = st.create_note_pattern("Bass riff", bars=1)
    st.add_score_notes(riff.id, [(0, 0.75, 36, 110), (0.75, 1.5, 36, 90), (1.5, 2, 43, 100),
                                 (2, 2.75, 41, 110), (2.75, 3.5, 41, 90), (3.5, 4, 39, 100)])
    chords = st.create_note_pattern("Pad line", bars=2)
    st.add_score_notes(chords.id, [(0, 2, 67, 90), (2, 4, 69, 90), (4, 6, 71, 90), (6, 8, 72, 90)])
    drums = st.create_pattern("Groove", bars=1)
    for b in (0, 2):
        st.add_hit(drums.id, float(b), "kick")
    for b in (1, 3):
        st.add_hit(drums.id, float(b), "snare")
    st.paint_pattern(bass.id, riff.id, 0.0, 16.0)          # looped four times
    st.paint_pattern(bass.id, riff.id, 20.0, 4.0)
    st.paint_pattern(keys.id, chords.id, 8.0, 16.0)
    st.paint_pattern(beat.id, drums.id, 0.0, 24.0)
    w._refresh_all()
    w.arrangement.pattern_bar.select(riff.id)
    pump()
    w.grab().save(str(OUT / "1_arrangement_patterns.png"))
    w._open_pattern(riff.id)
    pump()
    w.grab().save(str(OUT / "2_pattern_in_piano_roll.png"))
    notes = st.renderer.instrument_notes(st.project.track_by_id(bass.id))
    print("bass plays", len(notes), "notes; brush:", w.arrangement.lanes.brush_pattern == riff.id,
          "; roll shows:", w.note_editor.part_combo.currentText())
    st.shutdown()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
