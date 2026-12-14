"""Every control says what it is and what it does when you hover it.

Three checks, because no one of them sees everything:

* the main window, walked tab by tab: every visible button, check box and combo
  box must have a tooltip (with an instrument track armed in Loop mode, so the
  loop-record banner is showing too);
* every command in the menu bar must have a tooltip of its own, not just its name;
* the source: a control created anywhere in acapella/ui -- dialogs and pop-ups the
  window walk never opens -- must be given a tooltip (tools/tooltip_scan.py).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import tooltip_audit  # noqa: E402
import tooltip_scan  # noqa: E402


@pytest.fixture
def built(tmp_path):
    app = QApplication.instance() or QApplication([])
    guard = QTimer()          # a modal dialog would hang an offscreen run: close any
    guard.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().close())
    guard.start(200)
    app, studio, win = tooltip_audit.build_window(tmp_path)
    try:
        yield app, studio, win
    finally:
        guard.stop()
        tooltip_audit.close_window(studio, win)


def test_every_visible_control_in_the_window_has_a_tooltip(built):
    app, studio, win = built
    keys = [t for t in studio.project.tracks if getattr(t, "kind", "") == "instrument"][0]
    keys.armed = True
    studio.set_play_mode("loop")
    app.processEvents()
    win._tick()
    assert not win.arrangement.pattern_bar.banner.isHidden(), "the loop-record banner is part of the walk"
    # Qt's own select-all corner of a table has no meaning to explain.
    missing = [m for m in tooltip_audit.walk(win, app)
               if not (m.startswith("QAbstractButton ''") and "in  QTableWidget" in m)]
    assert not missing, "controls without a tooltip:\n" + "\n".join(missing)


def test_every_menu_command_explains_itself(built):
    app, studio, win = built
    bare = []

    def walk(menu, path):
        menu.aboutToShow.emit()
        for action in menu.actions():
            if action.isSeparator():
                continue
            if action.menu() is not None:
                walk(action.menu(), path + [action.text()])
                continue
            tip = action.toolTip().replace("&", "").strip()
            if not tip or tip == action.text().replace("&", "").strip():
                bare.append(" > ".join(p.replace("&", "") for p in path + [action.text()]))

    for action in win.menuBar().actions():
        if action.menu() is not None:
            walk(action.menu(), [action.text()])
    assert not bare, "menu commands without a tooltip:\n" + "\n".join(bare)


def test_no_control_in_the_source_is_made_without_one(capsys):
    assert tooltip_scan.main() == 0, capsys.readouterr().out
