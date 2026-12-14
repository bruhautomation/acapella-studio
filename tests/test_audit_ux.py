"""Usability fixes from the beginner audit (Dec 2026): what a first-time user trips on."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture()
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.main_window import MainWindow

    studio = Studio(Session.new("UX"))
    win = MainWindow(studio)
    win.resize(1366, 705)
    win.show()
    qt_app.processEvents()
    try:
        yield win
    finally:
        win._timer.stop()
        studio.session._dirty = False
        win.close()
        studio.engine.close()


def test_play_with_no_sound_device_says_so(window):
    assert not window.studio.audio.ready
    window._toggle_play()
    assert "Set up audio" in window.statusBar().currentMessage()


def test_cancelling_the_save_question_leaves_nothing_armed(window, monkeypatch):
    track = window.studio.add_track("Vocal 1")
    window._refresh_all()
    window.arrangement._select_track(track.id)
    monkeypatch.setattr(window, "_save_first", lambda *_a, **_k: False)
    assert not window._prepare_to_record()
    assert not track.armed
    assert "Recording on" not in window.statusBar().currentMessage()


def test_a_song_with_several_voices_opens_with_its_tracks_in_view_on_a_laptop(window, qt_app):
    studio = window.studio
    if window._bottom_collapsed:
        window._toggle_bottom_fold()
    studio.new_project()
    for name in ("Soprano", "Alto", "Tenor", "Bass"):
        studio.add_track(name)
    window._shown_session = None
    window._on_studio_event("project")
    assert window._bottom_collapsed
