"""List every visible button, check box and combo box in the main window without a tooltip.

    .venv\\Scripts\\python.exe tools\\tooltip_audit.py

Builds the window offscreen (no audio device, scratch preferences), visits every
tab, and prints each control that has no tooltip, with its text and the widgets
it sits in, so it can be found in the source. Exit status 1 if any were found.
tests/test_tooltips.py runs the same walk.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata-tooltip-audit-"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QApplication,
    QComboBox,
    QTabWidget,
    QToolButton,
    QWidget,
)

#: Qt's own pieces that carry no meaning of their own (scroll arrows, the line
#: edit inside a combo box, the tab bar's scroll buttons).
_QT_INTERNAL = ("qt_scrollarea", "ScrollLeftButton", "ScrollRightButton", "qt_spinbox")


def describe(widget: QWidget) -> str:
    chain = []
    w = widget
    while w is not None and len(chain) < 5:
        name = w.objectName() or type(w).__name__
        chain.append(name)
        w = w.parentWidget()
    text = ""
    if isinstance(widget, QAbstractButton):
        text = widget.text()
    elif isinstance(widget, QComboBox):
        text = widget.currentText()
    return f"{type(widget).__name__} {text!r}  in  {' < '.join(chain[1:])}"


def needs_tooltip(widget: QWidget) -> bool:
    if not isinstance(widget, (QAbstractButton, QComboBox)):
        return False
    if not widget.isVisible() or widget.width() <= 1:
        return False
    name = widget.objectName()
    if any(name.startswith(p) for p in _QT_INTERNAL):
        return False
    parent = widget.parentWidget()
    # The arrow buttons Qt puts on a tab bar or a scroll area.
    if isinstance(widget, QToolButton) and parent is not None and type(parent).__name__ in ("QTabBar",):
        return False
    return True


def has_tooltip(widget: QWidget) -> bool:
    if widget.toolTip().strip():
        return True
    action = getattr(widget, "defaultAction", lambda: None)()
    return bool(action is not None and action.toolTip().strip() and action.toolTip() != action.text())


def missing_in(root: QWidget) -> list[QWidget]:
    return [w for w in root.findChildren(QWidget) if needs_tooltip(w) and not has_tooltip(w)]


def walk(window, app) -> list[str]:
    """Every tab of every tab widget, then the whole window; descriptions of offenders."""
    seen: dict[int, str] = {}

    def collect():
        app.processEvents()
        for w in missing_in(window):
            seen.setdefault(id(w), describe(w))

    collect()
    for tabs in window.findChildren(QTabWidget):
        if not tabs.isVisible():
            continue
        for i in range(tabs.count()):
            if not tabs.isTabVisible(i):
                continue
            tabs.setCurrentIndex(i)
            collect()
    return sorted(set(seen.values()))


def build_window(tmp: Path):
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow
    from tests.midi_fixtures import satb_multitrack

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    studio = Studio(Session.new("Tooltip Audit"))
    studio.import_midi(satb_multitrack(tmp / "satb.mid"))
    studio.save_project(tmp / "Tooltip Audit")
    studio.add_instrument_track("Keys")
    win = MainWindow(studio)
    win.resize(1600, 950)
    win.show()
    app.processEvents()
    return app, studio, win


def close_window(studio, win) -> None:
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def main() -> int:
    from PySide6.QtCore import QTimer

    app = QApplication.instance() or QApplication([])
    # Never hang on a modal: close any that opens.
    guard = QTimer()
    guard.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().close())
    guard.start(200)
    with tempfile.TemporaryDirectory() as tmp:
        app, studio, win = build_window(Path(tmp))
        try:
            missing = walk(win, app)
        finally:
            close_window(studio, win)
    for line in missing:
        print(line)
    print(f"{len(missing)} control(s) without a tooltip")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
