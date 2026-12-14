"""Audit of the song as a whole and the window shell: each test is a bug a singer hit, fixed."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


def _pump(app, seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


def _make_window(qt_app, studio: Studio | None = None) -> MainWindow:
    win = MainWindow(studio or Studio(Session.new("Audit")))
    win.resize(1500, 900)
    win.show()
    _pump(qt_app)
    return win


def _close(win: MainWindow) -> None:
    win._timer.stop()
    win.studio.session._dirty = False
    win.close()


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ACAPELLA_SONGS_DIR", str(tmp_path / "songs"))
    win = _make_window(qt_app)
    yield win
    _close(win)


def test_renaming_a_track_in_its_header_renames_it_in_the_notes_editor(window, qt_app):
    track = window.studio.add_track("Vocal 1")
    window._refresh_all()
    window.arrangement._select_track(track.id)
    _pump(qt_app)
    header = window.arrangement.headers.headers[track.id]
    header.begin_rename()
    header.name.selectAll()
    QTest.keyClicks(header.name, "Melody")
    QTest.keyClick(header.name, Qt.Key.Key_Return)
    _pump(qt_app)
    assert window.studio.project.track_by_id(track.id).name == "Melody"
    combo = window.note_editor.part_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["Melody"]


def test_undo_names_say_track_not_part_and_not_a_bare_track(window):
    from acapella.ui.undo_history import human

    track = window.studio.add_track("Tenor")
    window._update_actions()
    assert window._undo_action.text() == "&Undo add track"
    assert human("track trk_1234abcd ") == "Change track"
    assert human("reorder parts") == "Move track"
    assert human("part colour") == "Track colour"
    assert track is not None


def test_file_menu_lists_recent_songs_and_opens_one(window, qt_app, tmp_path, monkeypatch):
    studio = window.studio
    first = tmp_path / "songs" / "First Song.acapproj"
    studio.project.name = "First Song"
    studio.save_project(first)
    studio.new_project()
    monkeypatch.setattr(window, "_confirm_discard", lambda: True)
    window._fill_recent_menu()
    actions = [a for a in window._recent_menu.actions() if a.isEnabled()]
    assert [a.text() for a in actions] == ["First Song"]
    assert actions[0].toolTip() == str(first)
    actions[0].trigger()
    _pump(qt_app)
    assert studio.session.folder == first
    # The song that is open is not offered again.
    window._fill_recent_menu()
    assert not [a for a in window._recent_menu.actions() if a.isEnabled()]


def test_bar_one_at_the_playhead_says_the_song_moved_and_keeps_notes_on_the_grid(window, qt_app, monkeypatch):
    studio = window.studio
    studio.add_track("Lead")
    with studio.one_undo_step("note"):
        part = studio.project.part_for_track(studio.project.tracks[0])
        from acapella.core.model import Note

        part.notes.append(Note(start_beat=0.0, end_beat=1.0, pitch=60))
    studio.seek_beat(2.0)
    # The audio clock never says exactly 2.0.
    monkeypatch.setattr(type(studio), "position_beat", property(lambda self: 1.99999027))
    window._set_bar_origin_here()
    note = studio.project.part_for_track(studio.project.tracks[0]).notes[0]
    assert note.start_beat == pytest.approx(2.0, abs=1e-9)          # on the grid, not 1.99999...
    message = window.statusBar().currentMessage()
    assert "moved 2 beats later" in message and "the music did not" not in message


def test_bar_one_at_the_playhead_on_a_bar_line_says_so(window):
    window.studio.add_track("Lead")
    window.studio.seek_beat(0.0)
    window._set_bar_origin_here()
    assert "already on a bar line" in window.statusBar().currentMessage()


def test_the_sections_page_shows_which_section_is_being_worked_on(window, qt_app):
    studio = window.studio
    studio.add_section(None)
    second = studio.add_section(None)
    window._refresh_all()
    window._section_selected(second.id)
    lit = [b.property("section_id") for b in window.sections._buttons if b.property("current")]
    assert lit == [second.id]
    assert "split" not in window.sections._buttons[0].toolTip()       # the menu has no Split


def test_the_claude_page_left_open_is_open_again_next_time(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    win = _make_window(qt_app)
    win._show_assistant(settings=False)
    _pump(qt_app)
    assert win.left_panel.state()["open"] == "claude"
    _close(win)
    again = _make_window(qt_app)
    try:
        assert not again.left_panel.folded
        assert again.left_panel.current_key() == "claude" and again.assistant_dock is not None
    finally:
        _close(again)


def test_the_conversation_box_has_a_row_of_its_own(window, qt_app):
    window._show_assistant(settings=False)
    _pump(qt_app, 0.2)
    panel = window.assistant_dock.widget()
    # Not squeezed beside New / Delete / Settings: as wide as the panel's text.
    assert panel.threads.width() >= panel.view.width() - 4


def test_tapping_the_tempo_is_one_undo_step_and_needs_three_taps(window, qt_app):
    transport = window.transport
    before = window.studio.project.score.tempo_map.bpm_at(0.0)
    steps = len(window.studio.session.history()[0])
    now = time.monotonic()
    transport._taps = [now - 1.0]
    transport._tap()                                  # two taps: one gap, not enough
    assert window.studio.project.score.tempo_map.bpm_at(0.0) == before
    transport._taps = [now - 1.5, now - 1.0, now - 0.5]
    transport._tap()
    transport._tap()
    assert window.studio.project.score.tempo_map.bpm_at(0.0) != before
    assert len(window.studio.session.history()[0]) == steps + 1


def test_reopening_an_unsaved_song_after_a_crash_keeps_a_copy_at_once(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    from acapella.core import recovery
    from acapella.core.model import Track

    folder = recovery.recovery_dir()
    crashed = recovery.Guard(folder)
    crashed.pid = 999999
    crashed.marker = folder / "running-999999.json"
    crashed.snapshot = folder / "unsaved-999999.json"
    song = Session.new("Lost Song")
    song.project.tracks.append(Track(name="Precious"))
    crashed.snapshot_unsaved(song.project)
    left = recovery.leftovers(folder)
    assert len(left) == 1

    studio = Studio(Session.new("Untitled Song"))
    guard = recovery.Guard(folder)
    guard.start()
    studio.recovery = guard
    studio.recover(left[0])
    assert [t.name for t in studio.project.tracks] == ["Precious"]
    # The crashed run's copy is gone; this run's must already exist, before any edit.
    assert guard.snapshot.exists()
    assert [l.name for l in recovery.leftovers(folder)] == []      # this run is alive
    guard.stop()


def test_palette_arrow_keys_skip_greyed_commands(window, qt_app):
    from PySide6.QtGui import QAction

    from acapella.ui.command_palette import CommandPalette

    on, off, on2 = QAction("A", window), QAction("B", window), QAction("C", window)
    off.setEnabled(False)
    palette = CommandPalette([("X > One", on, ""), ("X > Two", off, ""), ("X > Three", on2, "")], window,
                             can_ask=False)
    palette.show()
    _pump(qt_app)
    assert palette.list.currentItem().text() == "X > One"
    QTest.keyClick(palette.box, Qt.Key.Key_Down)
    assert palette.list.currentItem().text() == "X > Three"
    palette.close()


def test_audio_setup_does_not_recommend_singing_into_a_speaker(window, qt_app, monkeypatch):
    import json

    from PySide6.QtWidgets import QRadioButton

    from acapella.audio import setup as su
    from acapella.ui import audio_setup

    real = json.loads((Path(__file__).parent / "golden" / "engine_devices.json").read_text())
    monkeypatch.setattr(audio_setup.AudioSetupWizard, "scan",
                        lambda self: setattr(self, "boxes", su.catalog(real)))
    wizard = audio_setup.AudioSetupWizard(window.studio, window)
    page = audio_setup.InterfacePage(wizard)
    page._populate()
    speakers_only = {box.name for box in wizard.boxes if not box.has_input}
    assert speakers_only, "the golden list has an output-only device"
    for index, (box, opt) in page.options.items():
        button = page.group.button(index)
        assert isinstance(button, QRadioButton)
        if box.name in speakers_only:
            assert "— recommended" not in button.text()
            assert "playback only" in button.toolTip()
    wizard.deleteLater()
