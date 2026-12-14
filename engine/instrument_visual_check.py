"""Visual check: the instrument picker (after a real plug-in scan), an instrument
part in the arrangement, and the Notes editor as its piano roll.

    .venv\\Scripts\\python.exe engine\\instrument_visual_check.py

Real window, Qt offscreen, app theme, audio disabled, a temporary copy of the Mary
song and temporary preferences. Screenshots go to engine/results/instruments/.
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
OUT = Path(__file__).resolve().parent / "results" / "instruments"


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_inst_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from acapella.core.model import Note
    from acapella.ui.app import build_app
    from acapella.ui.instrument_picker import InstrumentPicker

    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="strata_inst_")) / SONG.name
    shutil.copytree(SONG, work)
    app, w = build_app(["x", str(work)])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio

    def pump():
        for _ in range(8):
            app.processEvents()

    picker = InstrumentPicker(st, None, w)
    picker.resize(620, 560)
    picker.show()
    picker._scan()                                    # the real scan of this PC
    pump()
    picker.grab().save(str(OUT / "1_picker_after_scan.png"))
    print("picker:", picker.status.text())
    picker.builtin.setChecked(True)
    picker.preset.setCurrentIndex(picker.preset.findData("soft"))
    picker._accept()
    track = st.project.track_by_id(picker.track_id)
    part = st.project.part_for_track(track)
    # A little arpeggio over the first bars.
    base = st.project.ordered_sections()[0].start_beat
    for i, p in enumerate([60, 64, 67, 72, 67, 64] * 4):
        part.notes.append(Note(start_beat=base + i * 0.5, end_beat=base + i * 0.5 + 0.45, pitch=p, velocity=96))
    st.emit("score")
    st.emit("project")
    w._refresh_all()
    pump()
    w.grab().save(str(OUT / "2_instrument_part.png"))
    w._show_notes_for(track.id)                         # what "Edit this part's notes" does
    w.tabs.setCurrentWidget(w.note_editor)
    w.note_editor.canvas.frame_part() if hasattr(w.note_editor.canvas, "frame_part") else None
    pump()
    w.grab().save(str(OUT / "3_piano_roll.png"))
    dry = st.renderer.track_dry(track)
    import numpy as np
    print(f"instrument part '{track.name}' kind={track.kind} preset={track.instrument.preset}; "
          f"{len(part.notes)} notes; rendered peak {float(np.max(np.abs(dry))):.3f}")
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
