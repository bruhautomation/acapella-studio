"""Clicking File > Import... must open its window.

Regression: QAction.triggered passes checked=False, which landed in the handlers' optional path argument;
the sheet-music and recording dialogs then failed building their file box from False, and under the
console-less launcher the error went nowhere -- the menu item simply did nothing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog  # noqa: E402


@pytest.fixture()
def window(monkeypatch):
    from acapella.ui.app import build_app

    app, w = build_app(["test"])
    # the MIDI item asks for a file first: answer "cancelled" instead of blocking on a file picker
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("", "")))
    monkeypatch.setattr(w, "_confirm_discard", lambda: True)
    yield app, w
    w.close()


def _menu_action(w, text):
    for m in w.menuBar().actions():
        if m.text() == "&File":
            for a in m.menu().actions():
                if a.text() == text:
                    return a
    raise AssertionError(f"no File menu item {text!r}")


@pytest.mark.parametrize("text, title", [
    ("Import &sheet music (PDF or MusicXML)...", "Import sheet music"),
    ("Import from a &recording...", "Import from a recording"),
    ("New song from sheet &music...", "Import sheet music"),
])
def test_clicking_an_import_item_opens_its_window(window, text, title):
    app, w = window
    seen: list[str] = []
    errors: list[BaseException] = []

    def close_dialog():
        dlg = QApplication.activeModalWidget()
        if isinstance(dlg, QDialog):
            seen.append(dlg.windowTitle())
            dlg.reject()

    old_hook = sys.excepthook
    sys.excepthook = lambda t, e, tb: errors.append(e)
    try:
        QTimer.singleShot(300, close_dialog)
        _menu_action(w, text).trigger()
        app.processEvents()
    finally:
        sys.excepthook = old_hook
    assert not errors, errors
    assert seen == [title]


def test_clicking_import_midi_asks_for_a_file_without_crashing(window):
    app, w = window
    errors: list[BaseException] = []
    old_hook = sys.excepthook
    sys.excepthook = lambda t, e, tb: errors.append(e)
    try:
        _menu_action(w, "&Import MIDI score...").trigger()
        app.processEvents()
    finally:
        sys.excepthook = old_hook
    assert not errors, errors
