"""Visual check of the guided audio setup on the real server and devices.

    .venv\\Scripts\\python.exe engine\\setup_visual_check.py

Qt offscreen (Windows fonts), temporary preferences, the real-time engine. Picks the
Focusrite first (not connected here) to show the failure page, then the Yeti in
shared Windows audio, plays the test tone, runs the 10 s glitch test, and saves a
screenshot of every page to engine/results/setup/. Hard cap 90 s.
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
OUT = Path(__file__).resolve().parent / "results" / "setup"


def main() -> None:
    faulthandler.dump_traceback_later(90, exit=True)
    cfg = Path(tempfile.mkdtemp(prefix="strata_setup_cfg_"))
    (cfg / "Acapella Studio").mkdir()
    (cfg / "Acapella Studio" / "preferences.json").write_text(json.dumps({"audio_engine": "auto", "audio_configured": True}))
    os.environ["ACAPELLA_CONFIG_DIR"] = str(cfg)
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    sys.path.insert(0, str(ROOT))
    from PySide6.QtWidgets import QApplication

    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui import audio_setup as ui

    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication(["x"])
    from acapella.ui import theme
    theme.apply(app)                      # as the real app does (acapella/ui/app.py)
    studio = Studio(Session.new("Setup check"))
    w = ui.AudioSetupWizard(studio)
    w.resize(760, 600)
    w.show()
    notes = []

    def shot(name):
        for _ in range(5):
            app.processEvents()
        w.grab().save(str(OUT / f"{name}.png"))
        notes.append(name)

    def pump(sec):
        import time
        end = time.monotonic() + sec
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.02)

    page = w.currentPage()
    shot("1_interface")
    pick = lambda box, driver: next(i for i, (b, o) in page.options.items()
                                    if b.name == box and o.driver == driver)
    # A box that isn't plugged in: the plain-words failure.
    if any(b.name == "Focusrite USB" for b, _ in page.options.values()):
        page.group.button(pick("Focusrite USB", "ASIO")).setChecked(True)
        w.next()
        pump(0.5)
        if w.currentPage() is page:          # not plugged in: the plain-words failure
            notes.append("focusrite: " + page.problem.text())
            shot("1b_interface_not_connected")
        else:                                # plugged in: it opened; go back for the Yeti run
            notes.append(f"focusrite: opened ({studio.audio.message})")
            shot("1b_interface_focusrite_opened")
            w.back()
            pump(0.5)
            page = w.currentPage()
    page.group.button(pick("Yeti Stereo Microphone", "Windows Audio (Exclusive Mode)")).setChecked(True)
    shot("1c_interface_yeti_recommended")
    page.group.button(pick("Yeti Stereo Microphone", "Windows Audio")).setChecked(True)   # shared for the test
    w.next()
    pump(1.0)
    notes.append(f"opened: {studio.audio.message} realtime={studio.realtime}")
    page = w.currentPage()
    page.tone.click()
    pump(2.0)
    shot("2_channels")
    w.next()
    page = w.currentPage()
    page.test.click()
    pump(ui.GLITCH_TEST_SECONDS + 1.5)
    notes.append("glitch test: " + page.result.text())
    shot("3_buffer")
    w.next()
    shot("4_latency")
    w.next()
    shot("4b_midi_keyboard")
    w.next()
    shot("5_summary")
    w.reject()
    studio.shutdown()
    for n in notes:
        print(n)
    print("screenshots in", OUT)
    sys.stdout.flush()
    shutil.rmtree(cfg, ignore_errors=True)
    os._exit(0)


if __name__ == "__main__":
    main()
