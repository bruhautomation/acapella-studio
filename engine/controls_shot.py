"""Screenshots of the bigger track and mixer controls and the Plugin button, at the
user's real window size (2560 x 1400, maximised on a 2560 x 1440 screen).

    .venv\\Scripts\\python.exe engine\\controls_shot.py
Qt offscreen, audio disabled, temporary preferences. Screenshots: engine/results/controls/.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "controls"
LABS = r"C:\Program Files\VSTPlugins\LABS (64 Bit).vst3"


def main() -> None:
    faulthandler.dump_traceback_later(120, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_ctl_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from PySide6.QtCore import QRect
    from acapella.ui.app import build_app

    OUT.mkdir(parents=True, exist_ok=True)
    app, w = build_app(["x"])
    w.resize(2560, 1400)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio

    def pump(n=15):
        for _ in range(n):
            app.processEvents()

    st.new_from_template("5-part pop a cappella")
    st.add_instrument_track("LABS piano", plugin_path=LABS, plugin_name="LABS")
    st.add_instrument_track("Pad", preset="pad")
    st.add_beat_track()
    w._refresh_all()
    pump()
    w.grab().save(str(OUT / "1_window_tracks.png"))
    headers = w.arrangement.headers
    headers.grab().save(str(OUT / "2_track_headers.png"))
    one = next(h for h in headers.headers.values() if not h.plugin_button.isHidden())
    one.grab().save(str(OUT / "3_instrument_header_closeup.png"))
    print("header", one.width(), "x", one.height(), "| fader", one.fader.width(), "x", one.fader.height(),
          "| M", one.mute.width(), "x", one.mute.height(), "| plugin button", one.plugin_button.width(),
          "x", one.plugin_button.height(), repr(one.plugin_button.text()))
    w._show_mixer()
    pump()
    w.grab().save(str(OUT / "4_window_mixer.png"))
    from acapella.ui.mixer import ChannelStrip

    strips = [s for s in w.mixer.findChildren(ChannelStrip) if s.isVisible()]
    labs = next((s for s in strips if not s.plugin.isHidden()), None)
    if labs is not None:
        labs.grab().save(str(OUT / "5_mixer_strip_closeup.png"))
        print("strip", labs.width(), "x", labs.height(), "| fader", labs.fader.width(), "x", labs.fader.height(),
              "| M", labs.mute.width(), "x", labs.mute.height(), "| plugin", repr(labs.plugin.text()))
    # The note editor: velocity lane (and Glide / Slide / Press / Lift).
    keys = next(t for t in st.project.tracks if t.name == "Pad")
    part = st.project.part_for_track(keys)
    st.replace_score_span(part.id, 0, 16, [(i * 0.5, i * 0.5 + 0.5, 60 + (i % 8), 30 + i * 6) for i in range(16)])
    st.set_note_expression(part.id, part.notes[3].id, "bend", [(0, 0.0), (0.25, 2.0)])
    w._show_notes_for(keys.id)
    pump()
    w.grab().save(str(OUT / "6_notes_velocity_lane.png"))
    w.note_editor.lanes.buttons["bend"].click()
    w.note_editor.canvas.selected = {part.notes[3].id}
    pump()
    w.note_editor.grab().save(str(OUT / "7_notes_glide_lane.png"))
    # The MIDI setup with a simulated Lightpad playing two fingers.
    import sys as _s
    _s.path.insert(0, str(ROOT / "tests"))
    from test_mpe import lightpad_stream
    from acapella.ui.midi_panel import MidiDialog

    for t, m in lightpad_stream()[:-2]:
        st._on_midi_expression({"event": "midi", "device": "Lightpad BLOCK LKVK", "t": 100 + t, "raw": list(m)})
    st.midi_device_names = ["Lightpad BLOCK LKVK", "Keystation 49"]
    d = MidiDialog(st, w)
    d.panel.mapping.refresh(["Lightpad BLOCK LKVK", "Keystation 49"])
    d.resize(760, 900)
    d.show()
    pump()
    d.panel.mapping._tick()
    pump()
    d.grab().save(str(OUT / "8_midi_mapping_lightpad.png"))
    d.close()
    w.close()


if __name__ == "__main__":
    main()
