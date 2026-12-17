"""A first-time user's path through Acapella Studio: what used to stop them, and what happens now.

From a hands-on audit as a complete beginner (Dec 2026): Record refused twice in a row on a new song,
the piano roll wrote a note on every stray click, the Clip panel opened on every take, Export wrote a
silent file and called it a success, and the jargon ("SATB", "Stems", "LUFS", "arm") went unexplained.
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
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    yield w
    w.close()


def test_record_on_a_new_song_offers_to_save_and_cancel_arms_nothing(window, monkeypatch):
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[1]) or QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail(f"warned: {a[2]}"))
    track = window.studio.add_track("Vocal 1")
    window._refresh_all()
    window.arrangement.lanes.selected_track = ""          # nothing selected: the only track is meant
    window._toggle_record()
    assert asked == ["Save your song first"]               # asked, not refused
    assert not window.studio.project.track_by_id(track.id).armed   # Cancel leaves nothing armed
    assert not window.studio.recording


def test_record_with_no_tracks_says_what_to_do(window, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
    window._toggle_record()
    assert said and "Add a vocal track" in said[0]


def test_the_piano_roll_selects_by_default_and_d_v_switch_tools(window):
    editor = window.note_editor
    assert editor.canvas.tool == "select" and editor.select_tool.isChecked()
    QTest.keyClick(editor.canvas, Qt.Key.Key_D)
    assert editor.canvas.tool == "draw" and editor.draw_tool.isChecked()
    QTest.keyClick(editor.canvas, Qt.Key.Key_V)
    assert editor.canvas.tool == "select"


def test_the_tempo_box_sets_the_tempo_and_tap_measures_it(window):
    t = window.transport
    t.bpm.setValue(96)
    assert window.studio.project.score.tempo_map.bpm_at(0.0) == pytest.approx(96.0)
    import time
    t._taps = [time.monotonic() - 1.5, time.monotonic() - 1.0, time.monotonic() - 0.5]
    t._tap()                                                # ... and one more, 0.5 s on
    assert t.bpm.value() == pytest.approx(120, abs=2)


def test_modes_say_something_only_when_they_are_not_the_usual(window):
    t = window.transport
    assert t.rec_hint.isHidden() and t.mode_hint.isHidden()
    t.rec_mode.setCurrentIndex(t.rec_mode.findData("replace"))
    assert not t.rec_hint.isHidden() and t.rec_hint.text()       # says what Replace does (its words: recording session)
    t.rec_mode.setCurrentIndex(t.rec_mode.findData("new"))
    assert t.rec_hint.isHidden()


def test_voicings_are_spelled_out():
    from acapella.ui.song_library import voicing_label, voicing_words

    assert voicing_words("SATB") == "Soprano, Alto, Tenor, Bass"
    assert voicing_words("SSA") == "Soprano 1, Soprano 2, Alto"
    assert voicing_label("TTBB") == "4-part harmony (TTBB)"


def test_export_names_things_plainly_and_flags_a_silent_file(window):
    from acapella.ui.dialogs import ExportDialog

    d = ExportDialog(window.studio, window)
    assert d.stems.text() == "Each track as its own file"
    assert "LUFS" not in d.lufs.suffix() and "LUFS" in d.lufs.toolTip()
    d._export_silent("song.wav is silent: nothing is recorded yet.")
    assert "silent" in d.status.text()
    d.close()


def test_the_start_card_offers_the_demo_and_the_library(window):
    window.show()
    QApplication.processEvents()
    from PySide6.QtWidgets import QPushButton

    labels = {b.text() for b in window.arrangement._start_card.findChildren(QPushButton)}
    assert {"Add a track", "Try the demo song", "Song library…"} <= labels


def test_ctrl_k_finds_effects(window):
    names = [n for n, _a, _h in window._palette_commands()]
    assert "Effects > Reverb" in names


def test_the_tutorial_overlay_follows_the_window(window):
    """Opened at one size and then maximized (or moved to a screen with other scaling), the dimming
    used to keep its first size and cover only part of the window."""
    window.resize(1200, 800)
    window.show()
    window.studio.prefs.tour_seen = False
    window.show_tour()
    tour = window._tour
    QApplication.processEvents()
    window.resize(1500, 950)
    for _ in range(5):
        QApplication.processEvents()
    assert tour.geometry() == window.rect()
    tour.finish()


def test_the_track_list_narrows_and_widens(window):
    from acapella.ui.arrangement import COMPACT_HEADER_WIDTH, HEADER_WIDTH

    window.studio.add_track("Soprano with a long name")
    window._refresh_all()
    view = window.arrangement
    header = next(iter(view.headers.headers.values()))
    view.narrow_button.setChecked(True)
    assert view.headers.width() == COMPACT_HEADER_WIDTH and header.compact
    header._show_details(True)
    assert header.details.isHidden(), "no fader rows in the narrow list"
    view.narrow_button.setChecked(False)
    assert view.headers.width() == HEADER_WIDTH and not header.compact


def test_tracks_resize_collapse_and_undo(window):
    from acapella.ui.arrangement import (COLLAPSED_LANE_HEIGHT, DEFAULT_LANE_HEIGHT, lane_height,
                                         full_take_lane_height)

    studio = window.studio
    track = studio.add_track("Lead")
    other = studio.add_track("Bass")
    window._refresh_all()
    assert track.height == 64 and lane_height(track) == DEFAULT_LANE_HEIGHT     # the old default shows as before
    header = window.arrangement.headers.headers[track.id]
    header.toggle_collapsed()                                                  # double-click on the edge
    assert lane_height(track) == COLLAPSED_LANE_HEIGHT
    assert header.height() == COLLAPSED_LANE_HEIGHT and lane_height(other) == DEFAULT_LANE_HEIGHT
    studio.undo()
    assert lane_height(studio.project.track_by_id(track.id)) == DEFAULT_LANE_HEIGHT
    window.arrangement.scale_heights(2.0)                                      # Ctrl+Alt+wheel / View menu
    tall = studio.project.track_by_id(track.id)
    assert lane_height(tall) == 2 * DEFAULT_LANE_HEIGHT
    assert full_take_lane_height(tall) > 30                                         # take lanes follow
    window.arrangement.set_all_heights(COLLAPSED_LANE_HEIGHT)
    assert all(lane_height(t) == COLLAPSED_LANE_HEIGHT for t in studio.project.tracks)


def test_lane_bottom_edge_resizes_like_the_header(window):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QEvent

    from acapella.ui.arrangement import DEFAULT_LANE_HEIGHT, TAKE_LANE_HEIGHT, lane_height, full_take_lane_height

    studio = window.studio
    track = studio.add_track("Lead")
    window._refresh_all()
    lanes = window.arrangement.lanes
    edge_y = DEFAULT_LANE_HEIGHT
    assert lanes.height_edge_at(edge_y) is track and lanes.height_edge_at(edge_y - 20) is None
    assert lanes.height_edge_at(edge_y - 4) is None and lanes.height_edge_at(edge_y + 2) is None  # clips' own edges

    def send(kind, y, buttons):
        local = QPointF(300, y)
        glob = QPointF(lanes.mapToGlobal(QPoint(300, y)))
        event = QMouseEvent(kind, local, glob, Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)
        {QEvent.Type.MouseButtonPress: lanes.mousePressEvent, QEvent.Type.MouseMove: lanes.mouseMoveEvent,
         QEvent.Type.MouseButtonRelease: lanes.mouseReleaseEvent}[kind](event)

    send(QEvent.Type.MouseButtonPress, edge_y, Qt.MouseButton.LeftButton)
    send(QEvent.Type.MouseMove, edge_y + 60, Qt.MouseButton.LeftButton)
    assert lane_height(track) == DEFAULT_LANE_HEIGHT + 60                      # live while dragging
    send(QEvent.Type.MouseButtonRelease, edge_y + 60, Qt.MouseButton.NoButton)
    resized = studio.project.track_by_id(track.id)
    assert lane_height(resized) == DEFAULT_LANE_HEIGHT + 60
    studio.undo()                                                              # one step
    assert lane_height(studio.project.track_by_id(track.id)) == DEFAULT_LANE_HEIGHT
    studio.project.track_by_id(track.id).height = 34
    assert full_take_lane_height(studio.project.track_by_id(track.id)) == TAKE_LANE_HEIGHT   # takes stay readable


def test_ctrl_alt_wheel_zooms_every_track_height(window):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    from acapella.ui.arrangement import DEFAULT_LANE_HEIGHT, lane_height

    studio = window.studio
    studio.add_track("Lead")
    studio.add_track("Bass")
    window._refresh_all()
    lanes = window.arrangement.lanes
    # Windows turns Alt+wheel sideways: the step arrives on x.
    event = QWheelEvent(QPointF(50, 20), QPointF(lanes.mapToGlobal(QPoint(50, 20))), QPoint(), QPoint(120, 0),
                        Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier,
                        Qt.ScrollPhase.NoScrollPhase, False)
    lanes.wheelEvent(event)
    assert all(lane_height(t) > DEFAULT_LANE_HEIGHT for t in studio.project.tracks)


def test_first_use_hints_show_once_and_stay_gone(window, monkeypatch):
    from acapella.core.prefs import Preferences
    from acapella.ui import hints

    manager = window.hints
    monkeypatch.setattr(manager, "_quiet", lambda: False)        # offscreen: never the active window
    window.show()
    manager.tick()
    assert manager.current is None, "an empty song has nothing to point at"
    window.studio.add_track("Lead")
    window._refresh_all()
    QApplication.processEvents()
    manager.tick()
    assert manager.current is not None and manager.current.key == "record"
    assert manager.bubble.isVisible() and len(manager.current.text.split()) <= 9
    hints.used("record")                                       # recording started
    assert manager.current is None and not manager.bubble.isVisible()
    assert "record" in Preferences.load().hints_seen           # remembered across runs

    window.tabs.setCurrentWidget(window.mixer)
    QApplication.processEvents()
    for _ in range(4):                                         # past any other hint that is on screen
        manager.tick()
        if manager.current is not None and manager.current.key == "mixer":
            break
        if manager.current is not None:
            manager.dismiss()
    assert manager.current is not None and manager.current.key == "mixer"
    manager.dismiss()                                          # the close button
    assert "mixer" in manager.seen()
    manager.tick()
    assert manager.current is None or manager.current.key not in ("mixer", "record")

    window._reset_hints()                                      # Help > Reset hints
    assert manager.seen() == set()
    assert any(a.text().replace("&", "") == "Reset hints" for a in window.menuBar().actions()[-1].menu().actions())


def test_mixer_fader_moves_the_track_header_fader_too(window):
    track = window.studio.add_track("Lead")
    window._refresh_all()
    window.studio.project.track_by_id(track.id).gain_db = -6.0                 # what a strip's drag sets
    window.mixer.levelsChanged.emit()
    header = window.arrangement.headers.headers[track.id]
    assert header.fader.value() == -60 and header.gain_readout.text() == "-6.0 dB"


def test_edit_menu_says_what_undo_takes_back(window):
    track = window.studio.add_track("Lead")
    window._refresh_all()
    window.arrangement.headers.headers[track.id].toggle_collapsed()
    window._update_actions()
    assert window._undo_action.text().replace("&", "") == "Undo collapse track"
    window.studio.undo()
    window._update_actions()
    assert window._redo_action.text().replace("&", "") == "Redo collapse track"
