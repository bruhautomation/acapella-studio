"""Reproduce what the user saw: the real window, with a copy of their preferences in a
temporary config folder (their own settings are never touched), audio disabled.

    .venv\\Scripts\\python.exe engine\\ux_repro.py [out-folder-name]

Screenshots: the empty new song, the track headers with one sung and one instrument
track, the transport, the Notes tab with the co-writer, the instrument picker (VSTs),
and Audio > Set up audio's first page.
"""
from __future__ import annotations

import faulthandler
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    out = Path(__file__).resolve().parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "ux_before")
    out.mkdir(parents=True, exist_ok=True)
    cfg = Path(tempfile.mkdtemp(prefix="strata_ux_cfg_"))
    real = Path(os.environ.get("APPDATA", "")) / "Acapella Studio" / "preferences.json"
    (cfg / "Acapella Studio").mkdir(parents=True, exist_ok=True)
    if real.is_file():
        prefs = json.loads(real.read_text(encoding="utf-8"))
        prefs["recent_projects"] = []
        (cfg / "Acapella Studio" / "preferences.json").write_text(json.dumps(prefs), encoding="utf-8")
    os.environ["ACAPELLA_CONFIG_DIR"] = str(cfg)
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from acapella.core.model import Note
    from acapella.ui.app import build_app

    app, w = build_app(["x"])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio

    def pump(n=10):
        for _ in range(n):
            app.processEvents()

    def shot(name, widget=None):
        pump()
        (widget or w).grab().save(str(out / f"{name}.png"))

    shot("1_new_song")
    v = st.add_track("Track 1")
    inst = st.add_instrument_track("Keys", preset="soft")
    part = st.project.part_for_track(inst)
    st.add_score_notes(part.id, [(0, 2, 60), (0, 2, 64), (2, 4, 62)])
    w._refresh_all()
    w.arrangement._select_track(inst.id) if hasattr(w.arrangement, "_select_track") else None
    shot("2_two_tracks")
    w.transport.grab().save(str(out / "3_transport.png"))
    w._show_notes_for(inst.id)
    w._reveal_tab(w.note_editor) if hasattr(w, "_reveal_tab") else w.tabs.setCurrentWidget(w.note_editor)
    w.note_editor.cowriter_toggle.setChecked(True)
    shot("4_notes_cowriter")

    def grab_modal(name):
        def go():
            top = QApplication.activeModalWidget()
            if top is not None:
                top.grab().save(str(out / f"{name}.png"))
                top.reject()
        QTimer.singleShot(700, go)

    from acapella.ui.instrument_picker import InstrumentPicker
    picker = InstrumentPicker(st, inst.id, w)
    picker.resize(640, 640)
    picker.show()
    shot("5_instrument_picker", picker)
    picker.close()
    try:
        from acapella.ui.audio_setup import AudioSetupWizard
        wiz = AudioSetupWizard(st, w)
        wiz.resize(760, 600)
        wiz.show()
        shot("6_audio_setup", wiz)
        wiz.close()
    except Exception as exc:  # noqa: BLE001
        print("wizard:", exc)
    print("vst_instruments in prefs:", st.prefs.vst_instruments)
    print("screenshots:", out)
    st.shutdown()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
