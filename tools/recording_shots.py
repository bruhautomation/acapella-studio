"""Offscreen screenshots of the recording controls: the METRONOME group with its
Count-in box, the count-in countdown, and the loop-record banner.

    .venv\\Scripts\\python.exe tools\\recording_shots.py OUTPUT_FOLDER
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")     # offscreen has no fonts of its own
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-shots-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtCore import QRect, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import tooltip_audit  # noqa: E402


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    guard = QTimer()
    guard.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().close())
    guard.start(200)
    with tempfile.TemporaryDirectory() as tmp:
        app, studio, win = tooltip_audit.build_window(Path(tmp))
        try:
            t = win.transport
            studio.project.settings.count_in_bars = 2
            t.refresh()
            app.processEvents()
            # 1. The METRONOME group: Click, level, Count-in box, bars.
            a = t.click.mapTo(win, t.click.rect().topLeft())
            b = t.count_in.mapTo(win, t.count_in.rect().bottomRight())
            area = QRect(a.x() - 12, a.y() - 20, b.x() - a.x() + 24, b.y() - a.y() + 30)
            win.grab(area).save(str(out / "metronome_group.png"))
            # ...and unticked: the bars field greys out.
            t.count_in_on.setChecked(False)
            app.processEvents()
            win.grab(area).save(str(out / "metronome_group_off.png"))
            t.count_in_on.setChecked(True)

            # 2. The countdown, half way through a two-bar count-in.
            studio.project.tracks[0].armed = True
            studio.audio.ready = True
            studio.engine.start_record = lambda *a, **k: None
            section = studio.project.ordered_sections()[0]
            studio.start_recording(section)
            first = studio._recording_context["record_beat"]
            studio.engine._pos = studio.beat_to_frame(first + 5.2)     # bar 2, beat 2
            t.update_position(studio.position_beat)
            app.processEvents()
            win.grab().save(str(out / "countdown.png"))
            studio._recording_context = None
            studio.engine._pos = 0
            t.update_countdown()
            studio.project.tracks[0].armed = False

            # 3. The loop-record banner: Loop on, an instrument track armed.
            keys = [x for x in studio.project.tracks if x.kind == "instrument"][0]
            keys.armed = True
            studio.set_play_mode("loop")
            win._tick()
            app.processEvents()
            bar = win.arrangement.pattern_bar
            origin = bar.mapTo(win, bar.rect().topLeft())
            win.grab(QRect(0, origin.y() - 4, win.width(), bar.height() + 8)).save(
                str(out / "loop_record_banner.png"))
            win.grab().save(str(out / "loop_record_window.png"))
        finally:
            tooltip_audit.close_window(studio, win)
    print("saved to", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("shots"))
