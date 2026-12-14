"""Visual check for stages 4-5: the sidechain picker in the Effects tab, the
keyboard shortcuts dialog (Ableton scheme), the template picker, a song made from
the 5-part pop template in the mixer, and the crash-recovery prompt.

    .venv\\Scripts\\python.exe engine\\polish_visual_check.py

Qt offscreen, audio disabled, temporary preferences. Screenshots go to
engine/results/polish/.
"""
from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results" / "polish"


def main() -> None:
    faulthandler.dump_traceback_later(150, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_polish_cfg_")
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox

    from acapella.core import recovery, templates
    from acapella.core.model import Project
    from acapella.ui import shortcuts
    from acapella.ui.app import build_app

    OUT.mkdir(parents=True, exist_ok=True)
    app, w = build_app(["x"])
    w.resize(1600, 950)
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio

    def pump():
        for _ in range(8):
            app.processEvents()

    # A song from the 5-part pop template, its mixer, and the Backing bus's effects.
    st.new_from_template("5-part pop a cappella")
    w._refresh_all()
    w._show_mixer()
    pump()
    w.grab().save(str(OUT / "1_pop_template_mixer.png"))
    backing = next(b for b in st.project.buses if b.name == "Backing")
    w._show_fx("bus", backing.id)
    pump()
    w.grab().save(str(OUT / "2_sidechain_picker.png"))
    rack = w.fx_rack
    keyed = [sw for sw in rack._slot_widgets if sw.key is not None]
    print("sidechain picker:", [(sw.slot.name, sw.key.currentText()) for sw in keyed])

    # The shortcuts dialog on the Ableton scheme, with one key changed into a clash.
    dialog = shortcuts.ShortcutsDialog(w.shortcut_defaults(), "Ableton Live", {}, w)
    dialog.set_key("Transport > Metronome", "Space")
    dialog.show()
    pump()
    dialog.grab().save(str(OUT / "3_shortcuts_dialog.png"))
    print("shortcut clash shown:", bool(dialog.warning.text()))
    dialog.close()

    # The template picker (the real dialog, grabbed while open).
    def grab_open_dialog(name):
        def shoot():
            top = QApplication.activeModalWidget()
            if top is not None:
                top.grab().save(str(OUT / name))
                top.reject() if hasattr(top, "reject") else top.close()
        QTimer.singleShot(400, shoot)

    grab_open_dialog("4_template_picker.png")
    w._new_from_template()

    # The crash-recovery prompt, for a song a "crashed" run never saved.
    folder = recovery.recovery_dir()
    guard = recovery.Guard(folder)
    guard.pid, guard.marker = 9999990, folder / "running-9999990.json"
    guard.snapshot = folder / "unsaved-9999990.json"
    guard.start()
    guard.snapshot_unsaved(Project(name="Friday rehearsal"))
    grab_open_dialog("5_recovery_prompt.png")
    w.start_recovery()
    QTimer.singleShot(1500, app.quit)
    app.exec()
    print("templates:", templates.names(st.prefs))
    st.shutdown()
    if st.recovery is not None:
        st.recovery.stop()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
