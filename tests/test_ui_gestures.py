"""The editing gestures, driven through the real widgets.

Each test sends the mouse and key events a person would -- press, drag,
release -- to the actual canvas, then checks the model. That is what catches a
gesture that paints nicely but never commits, or commits the wrong thing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.arrangement import TAKE_LANE_HEIGHT, lane_height, row_height  # noqa: E402
from acapella.ui.dialogs import ExportDialog, SongSettingsDialog  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_clip_edit import add_audio, tone  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402
from tests.test_ui import paint  # noqa: E402

PX = 40.0          # pixels per beat for every test: a half-beat grid


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path):
    studio = Studio(Session.new("Gestures"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Gestures")
    for voice in range(2):
        add_take(studio.session, voice, sing_part(voice, 0.0), correct=False)
        studio.project.clips[-1].fade_in = 0.005

    win = MainWindow(studio)
    win.resize(1500, 900)
    win.show()
    lanes = win.arrangement.lanes
    lanes.px_per_beat = win.arrangement.ruler.px_per_beat = PX
    lanes.recompute_size()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


# --------------------------------------------------------------------------
# Event helpers
# --------------------------------------------------------------------------
def send_mouse(widget, kind, x, y, button=Qt.MouseButton.LeftButton,
               buttons=None, mods=Qt.KeyboardModifier.NoModifier):
    local = QPointF(x, y)
    global_pos = QPointF(widget.mapToGlobal(QPoint(int(x), int(y))))
    if buttons is None:
        buttons = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    event = QMouseEvent(kind, local, global_pos, button, buttons, mods)
    QApplication.sendEvent(widget, event)


def drag(widget, start, end, mods=Qt.KeyboardModifier.NoModifier, steps=4):
    x0, y0 = start
    x1, y1 = end
    send_mouse(widget, QEvent.Type.MouseButtonPress, x0, y0, mods=mods)
    for i in range(1, steps + 1):
        x = x0 + (x1 - x0) * i / steps
        y = y0 + (y1 - y0) * i / steps
        send_mouse(widget, QEvent.Type.MouseMove, x, y, button=Qt.MouseButton.NoButton,
                   buttons=Qt.MouseButton.LeftButton, mods=mods)
    send_mouse(widget, QEvent.Type.MouseButtonRelease, x1, y1, mods=mods)


def click(widget, x, y, mods=Qt.KeyboardModifier.NoModifier):
    send_mouse(widget, QEvent.Type.MouseButtonPress, x, y, mods=mods)
    send_mouse(widget, QEvent.Type.MouseButtonRelease, x, y, mods=mods)


def right_click(widget, x, y):
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(int(x), int(y)),
                              widget.mapToGlobal(QPoint(int(x), int(y))))
    QApplication.sendEvent(widget, event)


def lane_top(window, index):
    lanes = window.arrangement.lanes
    return lanes.lane_rects()[index][1]


def first_clip(window, index=0):
    project = window.studio.project
    return project.clips_on(project.tracks[index].id)[0]


def action(window, text):
    return next(a for a in window.arrangement.actions() if a.text() == text)


# ==========================================================================
# Clips in the arrangement
# ==========================================================================
def test_dragging_a_clip_moves_it_along_the_grid(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    y = lane_top(window, 0) + 40
    drag(lanes, (lanes.x_of(2.0), y), (lanes.x_of(2.0) + 2 * PX + 7, y))
    assert clip.start_beat == pytest.approx(2.0), "snapped to the half-beat grid"


def test_alt_drag_does_not_snap(window):
    """Holding Alt *during* a move turns snapping off. Changed on purpose: Alt held
    when the drag starts on a clip's body is now slip (the audio moves inside the
    clip), so the move starts plain and Alt comes in once it is moving."""
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    y = lane_top(window, 0) + 40
    x0, x1 = lanes.x_of(2.0), lanes.x_of(2.0) + 1.3 * PX
    alt = Qt.KeyboardModifier.AltModifier
    send_mouse(lanes, QEvent.Type.MouseButtonPress, x0, y)
    for i in range(1, 5):
        send_mouse(lanes, QEvent.Type.MouseMove, x0 + (x1 - x0) * i / 4, y, button=Qt.MouseButton.NoButton,
                   buttons=Qt.MouseButton.LeftButton, mods=alt)
    send_mouse(lanes, QEvent.Type.MouseButtonRelease, x1, y, mods=alt)
    assert clip.start_beat == pytest.approx(1.3, abs=0.03)


def test_alt_drag_from_the_start_slips_instead(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    window.studio.trim_clip(clip.id, "end", 3.0)          # room in the take to slide into
    clip = window.studio.project.clip_by_id(clip.id)
    y = lane_top(window, 0) + 40
    before = (clip.start_beat, clip.source_start)
    drag(lanes, (lanes.x_of(2.0), y), (lanes.x_of(2.0) - 1.0 * PX, y),
         mods=Qt.KeyboardModifier.AltModifier)
    assert clip.start_beat == pytest.approx(before[0]), "the clip stays put"
    assert clip.source_start > before[1], "dragged left: later audio shows here"


def test_dragging_a_clip_down_puts_it_on_another_part(window):
    lanes = window.arrangement.lanes
    project = window.studio.project
    clip = first_clip(window)
    start = (lanes.x_of(2.0), lane_top(window, 0) + 40)
    drag(lanes, start, (start[0], lane_top(window, 2) + 40))
    assert clip.track_id == project.tracks[2].id
    assert clip.start_beat == pytest.approx(0.0)


def test_ctrl_drag_copies_instead_of_moving(window):
    lanes = window.arrangement.lanes
    project = window.studio.project
    clip = first_clip(window)
    before = len(project.clips)
    y = lane_top(window, 0) + 40
    drag(lanes, (lanes.x_of(2.0), y), (lanes.x_of(2.0) + 16 * PX, y),
         mods=Qt.KeyboardModifier.ControlModifier)
    assert len(project.clips) == before + 1
    assert clip.start_beat == pytest.approx(0.0), "the original stays put"
    copy = next(c for c in project.clips if c.id not in {clip.id} and c.take_id == clip.take_id)
    assert copy.start_beat == pytest.approx(16.0)


def test_dragging_the_right_edge_trims_the_clip(window):
    lanes = window.arrangement.lanes
    project = window.studio.project
    clip = first_clip(window)
    rect = lanes.rect_of(clip)
    old_end = project.clip_end_beat(clip)
    y = rect.center().y()
    drag(lanes, (rect.right(), y), (rect.right() - 2 * PX, y))
    assert project.clip_end_beat(clip) == pytest.approx(lanes.snap(old_end - 2.0), abs=0.05)
    assert clip.start_beat == pytest.approx(0.0)


def test_dragging_the_left_edge_trims_the_start_in_place(window):
    lanes = window.arrangement.lanes
    project = window.studio.project
    clip = first_clip(window)
    rect = lanes.rect_of(clip)
    y = rect.center().y()
    drag(lanes, (rect.left() + 1, y), (rect.left() + 1 + 2 * PX, y))
    assert clip.start_beat == pytest.approx(2.0, abs=0.05)
    tm = project.score.tempo_map
    assert clip.source_start == pytest.approx(tm.beat_to_time(clip.start_beat), abs=1e-3)


def test_dragging_the_fade_handle_sets_a_fade(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    rect = lanes.rect_of(clip)
    handle_x = lanes._handles(clip, rect)[0]
    drag(lanes, (handle_x, rect.top() + 4), (handle_x + PX, rect.top() + 4))
    tm = window.studio.project.score.tempo_map
    assert clip.fade_in == pytest.approx(tm.beat_to_time(handle_x / PX + 1.0), abs=0.03)


def test_dragging_a_box_selects_clips(window):
    lanes = window.arrangement.lanes
    empty_y = lane_top(window, 2) + 40          # the tenor lane has no clip
    drag(lanes, (lanes.x_of(1.0), empty_y), (lanes.x_of(3.0), lane_top(window, 0) + 10))
    assert set(lanes.selected_ids()) == {first_clip(window, 0).id, first_clip(window, 1).id}


def test_ctrl_click_adds_and_removes_from_the_selection(window):
    lanes = window.arrangement.lanes
    soprano, alto = first_clip(window, 0), first_clip(window, 1)
    click(lanes, lanes.x_of(2.0), lane_top(window, 0) + 40)
    click(lanes, lanes.x_of(2.0), lane_top(window, 1) + 40, Qt.KeyboardModifier.ControlModifier)
    assert set(lanes.selected_ids()) == {soprano.id, alto.id}
    click(lanes, lanes.x_of(2.0), lane_top(window, 0) + 40, Qt.KeyboardModifier.ControlModifier)
    assert lanes.selected_ids() == [alto.id]


def test_split_delete_mute_and_duplicate_from_the_edit_menu(window):
    studio = window.studio
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    click(lanes, lanes.x_of(1.0), lane_top(window, 0) + 40)
    studio.seek_beat(3.0)
    assert studio.position_beat == pytest.approx(3.0, abs=0.01)

    action(window, "Split clips at the playhead").trigger()
    pieces = studio.project.clips_on(clip.track_id)
    assert len(pieces) == 2

    lanes.select([pieces[1].id])
    action(window, "Mute / unmute clips").trigger()
    assert pieces[1].mute
    action(window, "Duplicate clips").trigger()
    assert len(studio.project.clips_on(clip.track_id)) == 3
    action(window, "Delete clips").trigger()
    assert len(studio.project.clips_on(clip.track_id)) == 2


def test_clip_keys_only_fire_in_the_arrangement(window):
    """Delete typed in the note editor must delete notes, not clips."""
    for text, key in (("Delete clips", "Del"), ("Split clips at the playhead", "S")):
        found = action(window, text)
        assert found.shortcut().toString() == key
        assert found.shortcutContext() == Qt.ShortcutContext.WidgetWithChildrenShortcut


def test_arrow_keys_nudge_the_selected_clips(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    click(lanes, lanes.x_of(2.0), lane_top(window, 0) + 40)
    QTest.keyClick(lanes, Qt.Key.Key_Right)
    assert clip.start_beat == pytest.approx(lanes.grid_step())


def test_a_clip_edit_refreshes_the_inspector_and_the_pitch_editor(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    click(lanes, lanes.x_of(2.0), lane_top(window, 0) + 40)
    assert window.inspector.clip_id == clip.id
    window.pitch_editor.clip_id = clip.id
    action(window, "Delete clips").trigger()
    assert window.pitch_editor.clip_id != clip.id
    assert window.inspector.clip is None


# ==========================================================================
# Take lanes and comping
# ==========================================================================
def test_the_take_lanes_open_under_their_part_and_the_header_grows(window, qt_app):
    studio = window.studio
    track = studio.project.tracks[0]
    add_audio(studio, tone(64, 4.0), 0, clip=False, name="Take 2")
    header = window.arrangement.headers.headers[track.id]
    header.takes_pill.click()
    qt_app.processEvents()
    assert track.show_takes
    assert header.height() == row_height(studio.project, track)
    assert row_height(studio.project, track) == lane_height(track) + 2 * TAKE_LANE_HEIGHT
    paint(window.arrangement.lanes)


def test_swiping_across_a_take_comps_it_in(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    track = studio.project.tracks[0]
    take, _ = add_audio(studio, tone(64, 4.0), 0, clip=False, name="Take 2")
    studio.set_show_takes(track.id, True)
    qt_app.processEvents()
    top = next(t for tr, tk, t in lanes.take_lanes() if tk.id == take.id)

    drag(lanes, (lanes.x_of(1.0), top + 12), (lanes.x_of(3.0), top + 12))
    comped = [c for c in studio.project.clips_on(track.id) if c.take_id == take.id]
    assert len(comped) == 1
    assert comped[0].start_beat == pytest.approx(1.0, abs=0.1)
    assert studio.project.clip_end_beat(comped[0]) == pytest.approx(3.0, abs=0.1)
    assert lanes.selected_ids() == [comped[0].id]


def test_double_clicking_a_take_lane_uses_it_for_the_section(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    track = studio.project.tracks[0]
    take, _ = add_audio(studio, tone(64, 30.0), 0, clip=False, name="Long take")
    studio.set_show_takes(track.id, True)
    qt_app.processEvents()
    top = next(t for tr, tk, t in lanes.take_lanes() if tk.id == take.id)
    verse = studio.project.ordered_sections()[0]

    send_mouse(lanes, QEvent.Type.MouseButtonDblClick, lanes.x_of(1.0), top + 12)
    used = [c for c in studio.project.clips_on(track.id) if c.take_id == take.id]
    assert used and used[0].start_beat == pytest.approx(verse.start_beat, abs=0.1)


# ==========================================================================
# Automation
# ==========================================================================
def test_clicking_the_automation_lane_adds_a_point_and_dragging_moves_it(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    track = studio.project.tracks[0]
    header = window.arrangement.headers.headers[track.id]
    header._show_automation("volume")
    qt_app.processEvents()
    top, height = lanes.lane_of(track.id)

    y0 = lanes.auto_y("volume", 0.0, top, height)
    click(lanes, lanes.x_of(2.0), y0)
    points = track.automation["volume"]
    assert len(points) == 1
    assert points[0].beat == pytest.approx(2.0)
    assert points[0].value == pytest.approx(0.0, abs=1.0)

    y1 = lanes.auto_y("volume", -20.0, top, height)
    drag(lanes, (lanes.x_of(2.0), y0), (lanes.x_of(4.0), y1))
    assert len(track.automation["volume"]) == 1, "dragging a point must not add another"
    assert points[0].beat == pytest.approx(4.0)
    assert points[0].value == pytest.approx(-20.0, abs=1.0)

    paint(lanes)
    right_click(lanes, lanes.x_of(4.0), y1)
    assert "volume" not in track.automation


def test_clips_cannot_be_dragged_while_automation_is_showing(window):
    studio = window.studio
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    studio.set_automation_view(clip.track_id, "pan")
    y = lane_top(window, 0) + 40
    drag(lanes, (lanes.x_of(2.0), y), (lanes.x_of(6.0), y))
    assert clip.start_beat == pytest.approx(0.0)


# ==========================================================================
# Part headers
# ==========================================================================
def test_parts_can_be_reordered_from_the_header(window, qt_app):
    studio = window.studio
    first = studio.project.tracks[0]
    header = window.arrangement.headers.headers[first.id]
    header._move(1)
    qt_app.processEvents()
    assert studio.project.tracks[1].id == first.id
    assert list(window.arrangement.headers.headers)[1] == first.id, "headers follow"


def test_parts_menu_moves_the_selected_part(window, qt_app):
    studio = window.studio
    second = studio.project.tracks[1]
    window.arrangement._select_track(second.id)
    window._move_part(-1)
    assert studio.project.tracks[0].id == second.id


# ==========================================================================
# Pitch editor: sliding a note in time
# ==========================================================================
def test_sliding_a_note_in_time_is_stored_and_undoable(window):
    studio = window.studio
    editor = window.pitch_editor
    clip = first_clip(window)
    editor.clip_id = clip.id
    editor._set_time_offset("", "1.250", 0.06)
    assert clip.note_edits["1.250"].time == 0.06
    assert studio.session.undo()
    # Undo restores a snapshot, so look the clip up again rather than trusting
    # the old object -- exactly what the editor itself does.
    assert studio.project.clip_by_id(clip.id).note_edits == {}

    editor._set_time_offset("", "1.250", 0.06)
    assert studio.project.clip_by_id(clip.id).note_edits["1.250"].time == 0.06
    editor._reset()
    assert studio.project.clip_by_id(clip.id).note_edits == {}


# ==========================================================================
# Note editor: the pencil and the clipboard
# ==========================================================================
def open_notes(window, qt_app):
    editor = window.note_editor
    window.tabs.setCurrentWidget(editor)
    editor.show_track(window.studio.project.tracks[0].id)
    editor.canvas.set_zoom(PX)
    qt_app.processEvents()
    return editor.canvas


def test_the_pencil_writes_a_note_and_dragging_sets_its_length(window, qt_app):
    canvas = open_notes(window, qt_app)
    window.note_editor.draw_tool.click()       # the pencil; Select is the default
    part = canvas.part
    before = len(part.notes)
    pitch = canvas.highest
    y = canvas.y_of(pitch) + 5
    x = canvas.x_of(20.2)
    drag(canvas, (x, y), (x + 2 * PX, y))
    assert len(part.notes) == before + 1
    note = next(n for n in part.notes if n.pitch == pitch)
    assert note.start_beat == pytest.approx(20.0), "starts in the cell clicked"
    assert note.duration == pytest.approx(2.5, abs=0.01)


def test_the_select_tool_draws_a_box_instead(window, qt_app):
    canvas = open_notes(window, qt_app)
    window.note_editor.select_tool.click()
    assert canvas.tool == "select"
    before = len(canvas.part.notes)
    y = canvas.y_of(canvas.highest) + 5
    drag(canvas, (canvas.x_of(20.0), y), (canvas.x_of(22.0), y))
    assert len(canvas.part.notes) == before


def test_copy_paste_and_duplicate_notes(window, qt_app):
    canvas = open_notes(window, qt_app)
    part = canvas.part
    first_two = sorted(part.notes, key=lambda n: n.start_beat)[:2]
    canvas.selected = {n.id for n in first_two}
    before = len(part.notes)

    QTest.keyClick(canvas, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    canvas.playhead_beat = 40.0
    depth = len(window.studio.session._undo)
    QTest.keyClick(canvas, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    assert len(part.notes) == before + 2
    assert len(window.studio.session._undo) == depth + 1, "a paste is one undo step"
    pasted = sorted((n for n in part.notes if n.id in canvas.selected), key=lambda n: n.start_beat)
    assert pasted[0].start_beat == pytest.approx(40.0)
    assert [n.pitch for n in pasted] == [n.pitch for n in first_two]

    QTest.keyClick(canvas, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    assert len(part.notes) == before + 4

    QTest.keyClick(canvas, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert canvas.selected == {n.id for n in part.notes}


def test_the_roll_reaches_well_past_the_song(window, qt_app):
    canvas = open_notes(window, qt_app)
    assert canvas.song_beats() >= window.studio.project.end_beat() + 32


# ==========================================================================
# Song settings, export
# ==========================================================================
def test_the_song_dialog_sets_tempo_changes_metre_and_key(window, qt_app):
    studio = window.studio
    dialog = SongSettingsDialog(studio, window)
    dialog.tempo.cellWidget(0, 1).setValue(110.0)
    dialog._add_tempo_row(9, 70.0)
    dialog.metre.cellWidget(0, 1).setValue(3)
    dialog.key_root.setCurrentIndex(2)
    dialog.key_mode.setCurrentIndex(1)
    dialog._apply()

    tm = studio.project.score.tempo_map
    assert tm.bpm_at(0.0) == pytest.approx(110.0)
    assert tm.bpm_at(tm.bar_to_beat(8) + 0.1) == pytest.approx(70.0)
    assert tm.beats_per_bar(0) == pytest.approx(3.0)
    assert (studio.project.score.key_root, studio.project.score.key_mode) == (2, "minor")

    window._refresh_all()
    assert window.transport.bpm.value() == pytest.approx(110.0)       # the tempo box beside the chip
    assert "3/4" in window.transport.song.text()


def test_detecting_the_key_fills_the_boxes_without_saving(window, monkeypatch):
    """The dialog's contract: nothing is written until OK.

    A Detect button that called ``set_key`` itself would make Cancel a lie, and
    would overwrite a key just typed with no way back.
    """
    studio = window.studio
    from acapella.dsp.key import Key

    monkeypatch.setattr(studio, "detect_key", lambda *a, **kw: Key(9, "minor", 0.9))
    before = (studio.project.score.key_root, studio.project.score.key_mode)

    dialog = SongSettingsDialog(studio, window)
    dialog._detect_key()
    assert dialog.key_root.currentIndex() == 9
    assert dialog.key_mode.currentData() == "minor"
    assert "A minor" in dialog.key_note.text()
    assert (studio.project.score.key_root, studio.project.score.key_mode) == before

    dialog._apply()
    assert (studio.project.score.key_root, studio.project.score.key_mode) == (9, "minor")


def test_an_undetectable_key_says_so_and_changes_nothing(window, monkeypatch):
    studio = window.studio
    monkeypatch.setattr(studio, "detect_key", lambda *a, **kw: None)
    dialog = SongSettingsDialog(studio, window)
    was = dialog.key_root.currentIndex()

    dialog._detect_key()
    assert dialog.key_root.currentIndex() == was, "a guess must not be invented"
    assert "by hand" in dialog.key_note.text()


def test_the_export_dialog_offers_mp3(window):
    dialog = ExportDialog(window.studio, window)
    index = dialog.format.findData("mp3")
    assert index >= 0
    dialog.format.setCurrentIndex(index)
    assert dialog.path.text().endswith(".mp3")


def test_everything_paints_mid_gesture(window, qt_app):
    """A paint in the middle of each drag kind, so preview code is exercised."""
    studio = window.studio
    lanes = window.arrangement.lanes
    track = studio.project.tracks[0]
    add_audio(studio, tone(64, 4.0), 0, clip=False, name="Take 2")
    studio.set_show_takes(track.id, True)
    studio.add_automation_point(studio.project.tracks[1].id, "pan", 2.0, 0.5)
    studio.set_automation_view(studio.project.tracks[1].id, "pan")
    qt_app.processEvents()
    clip = first_clip(window)
    rect = lanes.rect_of(clip)
    y = rect.center().y()
    for start, end in (
        ((lanes.x_of(2.0), y), (lanes.x_of(5.0), y)),                 # move
        ((rect.right(), y), (rect.right() - 60, y)),                     # trim
        ((lanes._handles(clip, lanes.rect_of(clip))[0], rect.top() + 4),
         (lanes._handles(clip, lanes.rect_of(clip))[0] + 30, rect.top() + 4)),  # fade
    ):
        send_mouse(lanes, QEvent.Type.MouseButtonPress, *start)
        send_mouse(lanes, QEvent.Type.MouseMove, *end, button=Qt.MouseButton.NoButton,
                   buttons=Qt.MouseButton.LeftButton)
        paint(lanes)
        send_mouse(lanes, QEvent.Type.MouseButtonRelease, *end)
    paint(window.arrangement)
