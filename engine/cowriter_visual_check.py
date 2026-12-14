"""Visual check: the co-writer panel in the Notes tab, with ideas shown as ghost notes.

    .venv\\Scripts\\python.exe engine\\cowriter_visual_check.py

A temporary copy of the Mary song; the Bass part's bars 17-20; the three options
are ones Claude really gave for these bars during development (kept here so the
check needs no Claude call). Screenshots: engine/results/cowriter/.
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
OUT = Path(__file__).resolve().parent / "results" / "cowriter"

#: (label, why, [(start beat, name, length)]) -- a real answer for Bass, bars 17-20.
IDEAS = [
    ("Walking Bass Ascent",
     "A stepwise ascending line through bar 17 (A-B-C#-D) connects to E then settles on roots, "
     "mirroring the original's scalar momentum with a simpler rhythm.",
     [(68.17, "A2", 0.5), (68.67, "B2", 0.5), (69.17, "C#3", 0.92), (70.17, "D3", 1.08), (71.25, "E3", 1.5),
      (72.75, "D3", 0.5), (73.25, "F#3", 0.75), (74.75, "F#2", 1.5), (76.25, "G2", 2.0), (78.25, "D3", 0.5),
      (78.75, "G3", 1.0), (79.75, "A3", 0.5), (80.25, "E3", 1.0), (81.25, "A2", 2.0)]),
    ("Sustained Roots",
     "Long held roots and fifths let the upper voices carry the rhythm: C#3 under Amaj9/C#, D3 under "
     "Dsus4, then a low F#2 pedal before resolving to A2.",
     [(67.75, "C#3", 2.0), (69.75, "D3", 1.5), (71.25, "E3", 1.5), (72.75, "F#2", 2.5), (75.25, "F#2", 3.0),
      (78.75, "G2", 1.0), (79.75, "A2", 3.5)]),
    ("Gospel Chromatic Walk",
     "Chromatic neighbour tones add gospel inflection: a G#-A turn in bar 17, an Eb passing tone through "
     "bar 18, and a G#-A approach into bar 20.",
     [(67.75, "A2", 0.5), (68.25, "G#2", 0.5), (68.75, "A2", 0.5), (69.25, "B2", 0.5), (69.75, "D3", 1.5),
      (71.25, "E3", 1.25), (72.75, "D#3", 0.5), (73.25, "D3", 0.75), (74.25, "C#3", 0.75), (75.0, "F#2", 0.75),
      (75.75, "G2", 1.0), (76.75, "F#2", 0.5), (77.25, "G2", 2.0), (79.25, "G#2", 0.5), (79.75, "A2", 1.5),
      (81.75, "E3", 1.5)]),
]


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_cw_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from acapella.compose import cowriter as cw
    from acapella.ui.app import build_app

    OUT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="strata_cw_")) / SONG.name
    shutil.copytree(SONG, work, ignore=shutil.ignore_patterns("render", "backups", "exports"))
    app, w = build_app(["x", str(work)])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio
    st.project.settings.song_brief = ("Gospel-tinged a cappella Christmas ballad, intimate verses "
                                      "building to a powerful climax.")

    def pump():
        for _ in range(10):
            app.processEvents()

    bass_track = next(t for t in st.project.tracks if t.name == "Bass")
    w._show_notes_for(bass_track.id)
    w.tabs.setCurrentWidget(w.note_editor)
    editor = w.note_editor
    editor.cowriter_toggle.setChecked(True)
    panel = editor.cowriter
    tm = st.project.score.tempo_map
    part = st.project.part_for_track(bass_track)
    req = cw.Request("variations", part.id, tm.bar_to_beat(16), tm.bar_to_beat(20), options=3)
    panel.request = req
    options = [cw.Option(label, why, [(s, s + n, cw.pitch_from_name(name), 90) for s, name, n in notes],
                         [])
               for label, why, notes in IDEAS]
    options[0].warnings = ["2 parallel fifth(s)/octave(s) with another part"]
    panel._serial += 1
    panel._answered(panel._serial, options, "")
    pump()
    # Scroll the roll to the bars.
    x = editor.canvas.x_of(req.start_beat) - 120
    editor.scroll.horizontalScrollBar().setValue(max(0, x))
    pump()
    w.grab().save(str(OUT / "1_cowriter_ghosts.png"))
    panel.list.setCurrentRow(2)
    pump()
    editor.grab().save(str(OUT / "2_gospel_walk_ghosts.png"))
    print("ghost notes:", len(editor.canvas.ghost), "options:", [o.label for o in panel.options])
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
