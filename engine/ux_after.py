"""Screenshots of the usability overhaul: tracks (vocal / instrument / beat), the Add track
choice, PLAY MODE in Loop with the loop band, the co-writer's steps, the MIDI keyboard page,
the instrument picker's test, and the tour.

    .venv\\Scripts\\python.exe engine\\ux_after.py
    python engine/ux_after.py
Qt offscreen, audio disabled, temporary preferences. Screenshots: engine/results/ux_after/.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "ux_after"


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_uxa_cfg_")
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

    def pump(n=12):
        for _ in range(n):
            app.processEvents()

    def shot(name, widget=None):
        pump()
        (widget or w).grab().save(str(OUT / f"{name}.png"))

    st.new_from_template("5-part pop a cappella")
    keys = st.add_instrument_track("Keys", preset="soft")
    beat = st.add_beat_track()
    riff = st.create_note_pattern("Bass riff", bars=1)
    st.add_score_notes(riff.id, [(0, 1, 48), (0, 1, 55), (1, 2, 50), (2, 3, 52), (3, 4, 55)])
    st.paint_pattern(keys.id, riff.id, 8.0, 16.0)
    from acapella.core import form
    st.project.sections = form._make(["Intro", "Verse", "Chorus", "Verse", "Chorus"],
                                     [(0, 16), (16, 48), (48, 80), (80, 112), (112, 144)], 144.0)
    w._refresh_all()
    w.arrangement._select_track(keys.id)
    shot("1_tracks_song_mode")
    st.set_play_mode("loop")
    w.transport.section.setCurrentIndex(2)
    w.transport._sync_mode()
    w.arrangement.set_selected_section(w.transport.selected_section_id())
    w._refresh_light()
    shot("2_loop_mode")
    st.set_play_mode("song")
    w.transport._sync_mode()
    from acapella.ui.add_track import AddTrackDialog
    d = AddTrackDialog(w)
    d.show()
    shot("3_add_track", d)
    d.close()
    w._show_notes_for(keys.id)
    w._reveal_tab(w.note_editor)
    w.note_editor.cowriter_toggle.setChecked(True)
    shot("4_cowriter")
    from acapella.ui.midi_panel import MidiDialog
    m = MidiDialog(st, w)
    m.show()
    shot("5_midi_keyboard", m)
    m.close()
    w.show_tour()
    shot("6_tour_step1")
    w._tour.go(1)
    shot("7_tour_step2")
    w._tour.finish()
    print("tour_seen:", st.prefs.tour_seen)
    st.shutdown()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
