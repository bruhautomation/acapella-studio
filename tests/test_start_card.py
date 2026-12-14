"""The "Start your song" card (the user, Dec 2026): "it never goes away -- no close button, I can't just
start from scratch or open a previous file".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    w.show()
    QApplication.processEvents()
    yield w
    w.close()


def card(w):
    return w.arrangement._start_card


def test_the_card_closes_into_an_empty_song_and_stays_closed(window):
    assert card(window).isVisible() and not window.studio.project.tracks
    window.arrangement._card_close.click()
    QApplication.processEvents()
    tracks = window.studio.project.tracks
    assert len(tracks) == 1 and tracks[0].kind == "voice"          # one empty singing track
    assert not card(window).isVisible()
    assert window.arrangement.selected_track_id() == tracks[0].id
    window._refresh_all()
    assert not card(window).isVisible()


def test_escape_closes_it_too(window):
    card(window).setFocus()
    window.arrangement._card_buttons["part"].setFocus()
    QTest.keyClick(window.arrangement._card_buttons["part"], Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert len(window.studio.project.tracks) == 1 and not card(window).isVisible()


def test_the_card_offers_open_and_recent_songs(window, tmp_path, monkeypatch):
    studio = window.studio
    saved = tmp_path / "My song"
    studio.add_track("Lead")
    studio.save_project(saved)
    opened = []
    monkeypatch.setattr(studio, "open_project", lambda folder: opened.append(str(folder)))
    studio.new_project()
    window._refresh_all()
    QApplication.processEvents()
    assert card(window).isVisible()
    assert "Ctrl+O" in window.arrangement._card_buttons["open"].text()
    recents = window.arrangement._card_recents
    assert recents and recents[0].text() == "My song"
    recents[0].click()                                              # one click opens it
    assert opened == [str(studio.prefs.existing_recent()[0])] and opened[0].startswith(str(saved))


def test_adding_a_track_puts_the_card_away_and_it_never_blocks(window):
    assert card(window).isVisible()
    assert QApplication.activeModalWidget() is None                 # menus and transport still work
    window.studio.add_track("Tenor")
    window._refresh_all()
    assert not card(window).isVisible()


def test_dont_show_at_startup_makes_new_songs_start_empty(window):
    window.arrangement._card_startup.setChecked(False)
    assert window.studio.prefs.start_card is False
    window._new_project()
    QApplication.processEvents()
    assert len(window.studio.project.tracks) == 1                   # straight to an empty singing track
    assert not window.studio.session.dirty                          # nothing to save yet
    assert not card(window).isVisible()
