"""Painting patterns into the playlist, driven through the real window.

FL Studio's workflow: choose a pattern, click a beat track to paint it in, drag
blocks about, drag an edge to loop one for longer. Every gesture here is sent as
real mouse and key events and checked against the model, because a gesture that
paints nicely but never commits -- or commits to the wrong track -- is exactly
what a model-only test cannot see.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import Pattern  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402
from tests.test_ui import paint  # noqa: E402
from tests.test_ui_gestures import PX, click, drag, send_mouse  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path):
    studio = Studio(Session.new("Playlist"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Playlist")
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)

    beat = studio.add_beat_track()
    pattern = studio.create_pattern()
    studio.set_steps(pattern.id, "kick", [0, 8], True)
    studio.set_steps(pattern.id, "snare", [4, 12], True)

    win = MainWindow(studio)
    win.resize(1500, 900)
    win.show()
    lanes = win.arrangement.lanes
    lanes.px_per_beat = win.arrangement.ruler.px_per_beat = PX
    win._refresh_all()
    lanes.recompute_size()
    qt_app.processEvents()
    yield win, studio, beat, pattern
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def lane_y(win, track_id: str) -> int:
    top, height = win.arrangement.lanes.lane_of(track_id)
    return top + height // 2


# --------------------------------------------------------------------------
# The tab and the brush
# --------------------------------------------------------------------------
def test_the_beat_box_tab_is_there(window):
    """Beat Box is a page of the contextual Editor (its switch), reached like any tab."""
    win, *_ = window
    assert "Beat Box" in [b.text() for b in win.editor.buttons.values()]
    win.tabs.setCurrentWidget(win.beatbox)
    assert win.tabs.currentWidget() is win.beatbox
    assert win.tabs.tabText(win.tabs.currentIndex()) == "Editor"


def test_choosing_a_pattern_makes_it_the_brush(window):
    win, studio, _beat, pattern = window
    other = studio.create_pattern()
    win.beatbox.refresh()
    win.beatbox.set_pattern(other.id)
    assert win.arrangement.lanes.brush_pattern == other.id
    win.beatbox.set_pattern(pattern.id)
    assert win.arrangement.lanes.brush_pattern == pattern.id


# --------------------------------------------------------------------------
# Painting
# --------------------------------------------------------------------------
def test_clicking_a_beat_track_paints_the_brush(window):
    win, studio, beat, pattern = window
    lanes = win.arrangement.lanes
    lanes.brush_pattern = pattern.id
    click(lanes, lanes.x_of(4.2), lane_y(win, beat.id))

    placed = studio.project.pattern_clips_on(beat.id)
    assert len(placed) == 1
    assert placed[0].pattern_id == pattern.id
    assert placed[0].start_beat == pytest.approx(lanes.snap(4.2))


def test_painting_is_one_undo_step(window):
    win, studio, beat, pattern = window
    lanes = win.arrangement.lanes
    lanes.brush_pattern = pattern.id
    depth = len(studio.session._undo)
    click(lanes, lanes.x_of(8.0), lane_y(win, beat.id))
    assert len(studio.session._undo) == depth + 1


def test_with_no_brush_a_beat_track_is_not_a_dead_zone(window):
    """An empty lane with nothing to paint still moves the playhead."""
    win, studio, beat, _pattern = window
    lanes = win.arrangement.lanes
    lanes.brush_pattern = ""
    seeks = []
    lanes.seek.connect(seeks.append)
    click(lanes, lanes.x_of(6.0), lane_y(win, beat.id))
    assert studio.project.pattern_clips == []
    assert seeks, "the click should still have moved the playhead"


def test_a_singing_part_is_never_painted_on(window):
    win, studio, _beat, pattern = window
    lanes = win.arrangement.lanes
    lanes.brush_pattern = pattern.id
    voice = studio.project.tracks[0]
    click(lanes, lanes.x_of(12.0), lane_y(win, voice.id))
    assert studio.project.pattern_clips == []


# --------------------------------------------------------------------------
# Picking up blocks
# --------------------------------------------------------------------------
def test_clicking_a_block_selects_it_and_shows_its_pattern(window):
    win, studio, beat, pattern = window
    other = studio.create_pattern()
    win.beatbox.refresh()
    win.beatbox.set_pattern(other.id)
    block = studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes

    click(lanes, lanes.x_of(1.0), lane_y(win, beat.id))
    assert block.id in lanes.selected_patterns
    assert win.beatbox.current_pattern_id() == pattern.id


def test_dragging_a_block_moves_it_along_the_grid(window):
    win, studio, beat, pattern = window
    block = studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    y = lane_y(win, beat.id)
    drag(lanes, (lanes.x_of(1.0), y), (lanes.x_of(1.0) + 4 * PX + 5, y))
    assert block.start_beat == pytest.approx(4.0)


def test_a_drag_is_one_undo_step(window):
    win, studio, beat, pattern = window
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    y = lane_y(win, beat.id)
    depth = len(studio.session._undo)
    drag(lanes, (lanes.x_of(1.0), y), (lanes.x_of(9.0), y))
    assert len(studio.session._undo) == depth + 1


def test_drums_can_be_dragged_onto_any_track(window):
    win, studio, beat, pattern = window
    block = studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    voice = studio.project.tracks[0]
    drag(lanes, (lanes.x_of(1.0), lane_y(win, beat.id)),
         (lanes.x_of(1.0), lane_y(win, voice.id)))
    assert block.track_id == voice.id


def test_a_block_can_be_dragged_to_another_beat_track(window, qt_app):
    win, studio, beat, pattern = window
    second = studio.add_beat_track("Second")
    win._refresh_all()
    win.arrangement.lanes.recompute_size()
    qt_app.processEvents()
    block = studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    drag(lanes, (lanes.x_of(1.0), lane_y(win, beat.id)),
         (lanes.x_of(1.0), lane_y(win, second.id)))
    assert block.track_id == second.id


def test_dragging_the_right_edge_loops_it_for_longer(window):
    win, studio, beat, pattern = window
    block = studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    rect = lanes.pattern_rect_of(block)
    y = lane_y(win, beat.id)
    drag(lanes, (rect.right(), y), (lanes.x_of(12.0), y))
    assert block.length_beats == pytest.approx(12.0)


# --------------------------------------------------------------------------
# Keys, menus, shortcuts
# --------------------------------------------------------------------------
def test_backspace_deletes_the_selected_blocks(window):
    win, studio, beat, pattern = window
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    click(lanes, lanes.x_of(1.0), lane_y(win, beat.id))
    QTest.keyClick(lanes, Qt.Key.Key_Backspace)
    assert studio.project.pattern_clips == []


def test_the_delete_shortcut_reaches_pattern_blocks(window):
    """Del is an action shortcut, so it never reaches the canvas's key handler."""
    win, studio, beat, pattern = window
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    click(lanes, lanes.x_of(1.0), lane_y(win, beat.id))
    win.arrangement.delete_selected()
    assert studio.project.pattern_clips == []


def test_the_mute_shortcut_reaches_pattern_blocks(window):
    win, studio, beat, pattern = window
    block = studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    click(lanes, lanes.x_of(1.0), lane_y(win, beat.id))
    win.arrangement.toggle_mute_selected()
    assert block.mute
    win.arrangement.toggle_mute_selected()
    assert not block.mute


def test_arrow_keys_nudge_the_selected_blocks(window):
    win, studio, beat, pattern = window
    block = studio.paint_pattern(beat.id, pattern.id, 4.0)
    lanes = win.arrangement.lanes
    click(lanes, lanes.x_of(5.0), lane_y(win, beat.id))
    QTest.keyClick(lanes, Qt.Key.Key_Right)
    assert block.start_beat == pytest.approx(4.0 + lanes.grid_step())


def test_double_clicking_a_block_opens_it_in_beat_box(window):
    win, studio, beat, pattern = window
    other = studio.create_pattern()
    win.beatbox.refresh()
    win.beatbox.set_pattern(other.id)
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    send_mouse(lanes, QEvent.Type.MouseButtonDblClick, lanes.x_of(1.0), lane_y(win, beat.id))
    assert win.tabs.currentWidget() is win.beatbox
    assert win.beatbox.current_pattern_id() == pattern.id


def test_making_a_block_unique_from_the_canvas(window):
    win, studio, beat, pattern = window
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    second = studio.paint_pattern(beat.id, pattern.id, 8.0)
    win.arrangement.lanes._act_pattern(studio.make_pattern_unique, second.id)
    assert second.pattern_id != pattern.id


def test_picking_a_singing_clip_drops_the_pattern_selection(window):
    win, studio, beat, pattern = window
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    lanes = win.arrangement.lanes
    click(lanes, lanes.x_of(1.0), lane_y(win, beat.id))
    assert lanes.selected_patterns

    voice = studio.project.tracks[0]
    click(lanes, lanes.x_of(2.0), lane_y(win, voice.id))
    assert lanes.selected_patterns == set()


# --------------------------------------------------------------------------
# Keeping the window responsive, and recording
# --------------------------------------------------------------------------
def test_a_pattern_edit_does_not_rebuild_the_whole_window(window, qt_app, monkeypatch):
    """A step toggle must not remake every panel, as "project" does."""
    win, studio, _beat, pattern = window
    rebuilds = []
    monkeypatch.setattr(win, "_refresh_all", lambda: rebuilds.append(1))
    studio.toggle_step(pattern.id, "hat", 2)
    qt_app.processEvents()
    assert rebuilds == []


def test_recording_arms_only_the_beat_track(window, monkeypatch):
    """Anything else left armed would record the beatboxing as a sung take."""
    win, studio, beat, _pattern = window
    rolled = []
    monkeypatch.setattr(win, "_toggle_record", lambda: rolled.append(1))
    studio.project.tracks[0].armed = True

    win.beatbox._record()
    assert rolled == [1]
    assert [t.id for t in studio.project.tracks if t.armed] == [beat.id]


def test_a_freshly_recorded_pattern_is_shown_and_becomes_the_brush(window):
    win, studio, _beat, _pattern = window
    fresh = Pattern(name="Beat 2", source_take_id="take_from_a_recording")
    studio.project.patterns.append(fresh)
    win.beatbox.refresh()
    assert win.beatbox.current_pattern_id() == fresh.id
    assert win.arrangement.lanes.brush_pattern == fresh.id


def test_a_pattern_made_by_hand_does_not_steal_the_editor(window):
    """Only a new recording jumps the view; New already selects its own."""
    win, studio, _beat, pattern = window
    win.beatbox.set_pattern(pattern.id)
    studio.project.patterns.append(Pattern(name="Hand made"))
    win.beatbox.refresh()
    assert win.beatbox.current_pattern_id() == pattern.id


# --------------------------------------------------------------------------
# Drums anywhere, converting, and watching a take
# --------------------------------------------------------------------------
def test_a_drum_block_on_a_singing_track_can_be_picked_up(window):
    """Where converted drums land -- they must not be stuck there."""
    win, studio, _beat, pattern = window
    voice = studio.project.tracks[0]
    block = studio.paint_pattern(voice.id, pattern.id, 40.0)
    lanes = win.arrangement.lanes
    click(lanes, lanes.x_of(41.0), lane_y(win, voice.id))
    assert block.id in lanes.selected_patterns


def test_add_drums_here_works_on_any_track(window):
    win, studio, _beat, pattern = window
    voice = studio.project.tracks[0]
    lanes = win.arrangement.lanes
    lanes._add_drums(voice.id, pattern.id, 16.3)
    placed = studio.project.pattern_clips_on(voice.id)
    assert len(placed) == 1
    assert placed[0].start_beat == pytest.approx(lanes.snap(16.3))


def test_a_new_drum_pattern_opens_in_beat_box_ready_to_fill_in(window, qt_app):
    win, studio, _beat, _pattern = window
    voice = studio.project.tracks[0]
    win.arrangement.lanes._add_drums(voice.id, "", 20.0)
    qt_app.processEvents()
    newest = studio.project.patterns[-1]
    assert win.tabs.currentWidget() is win.beatbox
    assert win.beatbox.current_pattern_id() == newest.id


def test_converting_nothing_says_so_instead_of_doing_nothing(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    win, studio, _beat, _pattern = window
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: told.append(a))
    monkeypatch.setattr(studio, "convert_clips_to_beatbox", lambda ids: 0)
    win.arrangement.lanes._convert_to_beatbox(["clip_that_holds_no_hits"])
    assert told


def test_a_take_is_drawn_while_it_records(window, monkeypatch):
    import numpy as np

    win, studio, beat, _pattern = window
    monkeypatch.setattr(studio, "recording_view", lambda: {
        "tracks": [beat.id], "start_beat": -2.0,
        "peaks": list(np.linspace(0.0, 1.0, 400)),
        "frames_per_peak": 256.0, "sample_rate": SR,
    })
    paint(win.arrangement.lanes)


def test_everything_paints_including_mid_gesture(window, qt_app):
    win, studio, beat, pattern = window
    lanes = win.arrangement.lanes
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    stretched = studio.paint_pattern(beat.id, pattern.id, 8.0, length_beats=12.0)
    muted = studio.paint_pattern(beat.id, pattern.id, 24.0)
    studio.mute_pattern_clips([muted.id], True)
    paint(lanes)

    y = lane_y(win, beat.id)
    for start, end in (
        ((lanes.x_of(1.0), y), (lanes.x_of(5.0), y)),                      # move
        ((lanes.pattern_rect_of(stretched).right(), y), (lanes.x_of(28.0), y)),  # loop
    ):
        send_mouse(lanes, QEvent.Type.MouseButtonPress, *start)
        send_mouse(lanes, QEvent.Type.MouseMove, *end, button=Qt.MouseButton.NoButton,
                   buttons=Qt.MouseButton.LeftButton)
        paint(lanes)
        send_mouse(lanes, QEvent.Type.MouseButtonRelease, *end)
    paint(win.arrangement)


def test_deleting_the_brushs_pattern_clears_the_brush(window):
    """The bar fell back to "(no brush)" with its signals blocked, and the lanes went on painting
    the deleted pattern."""
    win, studio, _beat, pattern = window
    bar = win.arrangement.pattern_bar
    bar.refresh()
    bar.combo.setCurrentIndex(bar.combo.findData(pattern.id))
    assert win.arrangement.lanes.brush_pattern == pattern.id
    studio.delete_pattern(pattern.id)
    bar.refresh()
    assert bar.current() == ""
    assert win.arrangement.lanes.brush_pattern == ""
