"""The pitch editor without tools: drag, right-click, double-click, sliders.

There used to be six tool buttons, and a note did something different when
dragged depending on which was lit. Now a drag always moves the note, a
right-click always deletes it, a double-click always splits, and what else can
be changed about a note lives in the sliders that appear once it is selected.

A synthetic mouse-move carries no held-button state through Qt, so drags here
set what the move handler would have computed and then release -- the same
shortcut tests/test_audition.py takes.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from acapella.dsp import correct as co  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.pitch_editor import PitchEditor  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import sing_part  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def editor(qt_app, tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    widget = PitchEditor(studio)
    widget.resize(900, 480)
    widget.listen.setChecked(False)
    widget.clip_id = clip.id
    widget._compute(studio.renderer.analyse(clip))
    qt_app.processEvents()
    assert widget.analysis is not None and widget.analysis.notes
    yield widget
    studio.engine.close()


def a_note(editor):
    """A note in the middle of the take, and its key."""
    note = editor.analysis.notes[1]
    return note, co.note_key_for(editor.analysis, note)


def _mouse(editor, kind, seconds, midi, button=Qt.MouseButton.LeftButton):
    scene = editor.plot.plotItem.vb.mapViewToScene(QPointF(seconds, midi))
    pos = editor.plot.mapFromScene(scene)
    buttons = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    editor.eventFilter(editor.plot.viewport(), QMouseEvent(
        kind, QPointF(pos.x(), pos.y()), button, buttons, Qt.KeyboardModifier.NoModifier,
    ))


def grab(editor, note) -> None:
    _mouse(editor, QEvent.Type.MouseButtonPress, note.start + note.duration / 2, note.midi)


def let_go(editor) -> None:
    editor.eventFilter(editor.plot.viewport(), QMouseEvent(
        QEvent.Type.MouseButtonRelease, QPointF(0.0, 0.0),
        Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    ))


def take_of(editor):
    return editor.studio.project.take_by_id(editor.clip.take_id)


def undo_depth(editor) -> int:
    return len(editor.studio.session._undo)


# --------------------------------------------------------------------------
# No modes
# --------------------------------------------------------------------------
def test_there_are_no_tool_buttons(editor):
    from PySide6.QtWidgets import QToolButton

    labels = {b.text() for b in editor.findChildren(QPushButton)}
    labels |= {b.text() for b in editor.findChildren(QToolButton)}
    for old in ("Pitch", "Vibrato", "Drift", "Formant", "Level", "Separate",
                "Analyse", "Level out", "Harmonise", "De-ess", "Reset edits"):
        assert old not in labels, f"{old!r} should have gone into a slider or the ⋯ menu"
    assert {"Melody", "Beatbox hits", "Fit", "⋯"} <= labels


def test_the_rare_actions_live_in_the_menu(editor):
    texts = [a.text() for a in editor.more_menu.actions()]
    joined = " ".join(texts)
    assert "harmonies" in joined.lower()   # "Take the old in-take harmonies off"
    assert "loudness" in joined.lower()
    assert editor.listen in editor.more_menu.actions()
    assert editor.others in editor.more_menu.actions()


# --------------------------------------------------------------------------
# Dragging moves the note
# --------------------------------------------------------------------------
def test_a_drag_retunes_and_retimes_in_one_undo_step(editor):
    note, key = a_note(editor)
    depth = undo_depth(editor)
    grab(editor, note)
    editor._drag_semitones = 2
    editor._drag_time_live = True
    editor._drag_seconds = 0.05
    let_go(editor)

    edit = editor.clip.note_edits[key]
    assert edit.pitch == pytest.approx(2.0)
    assert edit.time == pytest.approx(0.05)
    assert undo_depth(editor) == depth + 1, "one drag, one undo step"


def test_a_sideways_wobble_below_the_deadzone_does_not_move_it_in_time(editor):
    note, key = a_note(editor)
    grab(editor, note)
    editor._drag_semitones = -1
    editor._drag_seconds = 0.03          # the hand drifted, but never far enough
    let_go(editor)
    edit = editor.clip.note_edits[key]
    assert edit.pitch == pytest.approx(-1.0)
    assert edit.time == 0.0


def test_a_retuned_note_stays_where_it_was_dropped(editor):
    """The complaint that started this: a note snapped back after the drag.

    It was drawn at the pitch it was *sung*, so after moving it up two the
    shape jumped back while only its pitch line moved. It is drawn, and
    grabbed, where it was put.
    """
    note, key = a_note(editor)
    grab(editor, note)
    editor._drag_semitones = 2
    let_go(editor)
    middle = note.start + note.duration / 2
    assert editor._note_at(QPointF(middle, note.midi + 2.0)) == (editor.clip_id, key)
    assert editor._note_at(QPointF(middle, note.midi)) != (editor.clip_id, key)

    grab_again = QPointF(middle, note.midi + 2.0)
    _mouse(editor, QEvent.Type.MouseButtonPress, grab_again.x(), grab_again.y())
    editor._drag_semitones = 1
    let_go(editor)
    assert editor.clip.note_edits[key].pitch == pytest.approx(3.0), "moves add up"


def test_a_late_analysis_does_not_undo_newer_edits(editor):
    note, key = a_note(editor)
    stale = co.build_ratio_curve(editor.analysis, editor.clip.correction,
                                 editor.reference, {})
    editor._set_offset("", key, 4.0)
    editor._analysis_ready(editor.analysis, (stale, editor.reference, [], editor.clip_id))
    assert editor.correction.moved_notes == 1


def test_an_analysis_for_another_clip_is_ignored(editor):
    before = editor.correction
    editor._analysis_ready(editor.analysis, (before, [], [], "clip_elsewhere"))
    assert editor.correction is before


def test_a_press_with_no_drag_changes_nothing(editor):
    note, key = a_note(editor)
    grab(editor, note)
    let_go(editor)
    assert editor.selected_key == key
    assert editor.clip.note_edits == {}


def test_while_dragging_the_old_place_is_outlined_and_the_pitch_line_travels(editor):
    """Everything a drag moves is a drag item now, so one frame rebuilds four
    of them rather than all 490."""
    import pyqtgraph as pg

    note, _key = a_note(editor)
    grab(editor, note)
    editor._drag_live = True
    editor._drag_semitones = 3
    editor._redraw()
    outlines = [i for i in editor._drag_items
                if hasattr(i, "pen") and i.pen().style() == Qt.PenStyle.DashLine]
    assert outlines, "a dashed outline where the note was"
    assert any(isinstance(i, pg.PlotDataItem) for i in editor._drag_items), \
        "and its own pitch line travelling with it"
    labels = [i.textItem.toPlainText() for i in editor._drag_items if hasattr(i, "textItem")]
    assert any("+3 st" in text for text in labels), "it says where it is going"
    let_go(editor)
    assert editor._drag_items == [], "and all of it goes away when it lands"


# --------------------------------------------------------------------------
# Right-click deletes
# --------------------------------------------------------------------------
def test_right_click_deletes_and_restores(editor):
    note, key = a_note(editor)
    _mouse(editor, QEvent.Type.MouseButtonPress, note.start + note.duration / 2,
           note.midi, Qt.MouseButton.RightButton)
    assert editor.clip.note_edits[key].mute
    _mouse(editor, QEvent.Type.MouseButtonPress, note.start + note.duration / 2,
           note.midi, Qt.MouseButton.RightButton)
    assert key not in editor.clip.note_edits


def test_right_click_on_empty_space_is_swallowed(editor):
    """Otherwise pyqtgraph turns a right-drag into a zoom: the view moves."""
    handled = editor.eventFilter(editor.plot.viewport(), QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(3.0, 3.0), Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
    ))
    assert handled
    assert editor.clip.note_edits == {}


def test_delete_key_deletes_the_selected_note(editor):
    note, key = a_note(editor)
    grab(editor, note)
    let_go(editor)
    editor.keyPressEvent(_key_event(Qt.Key.Key_Delete))
    assert editor.clip.note_edits[key].mute
    editor.keyPressEvent(_key_event(Qt.Key.Key_M))
    assert key not in editor.clip.note_edits


def test_a_deleted_note_is_drawn_dashed_and_labelled(editor):
    _note, key = a_note(editor)
    editor._toggle_delete("", key)
    item = next(i for i in editor._note_items if i.data(0) == key and i.data(1))
    assert item.pen().style() == Qt.PenStyle.DashLine
    labels = [i.textItem.toPlainText() for i in editor._note_items if hasattr(i, "textItem")]
    assert any("cut" in text for text in labels)


def _key_event(key):
    from PySide6.QtGui import QKeyEvent

    return QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)


# --------------------------------------------------------------------------
# Double-click splits and joins
# --------------------------------------------------------------------------
def test_double_click_inside_a_note_splits_it(editor):
    note, _key = a_note(editor)
    before = len(editor.analysis.notes)
    _mouse(editor, QEvent.Type.MouseButtonDblClick, note.start + note.duration / 2, note.midi)
    assert len(take_of(editor).note_splits) == 1
    assert len(editor.analysis.notes) == before + 1
    assert editor.clip.note_edits == {}, "where a note begins is not a tuning decision"


def test_a_double_click_between_two_notes_merges_nothing(editor):
    """Merging is explicit now (Ctrl+J, or "Merge with previous"): a click near a
    note's start used to dissolve it into the note before, with nothing on screen
    saying so."""
    notes = editor.analysis.notes
    first, second = notes[0], notes[1]
    _mouse(editor, QEvent.Type.MouseButtonDblClick, (first.end + second.start) / 2.0,
           first.midi)
    assert take_of(editor).note_joins == []
    assert len(editor.analysis.notes) == len(notes)


def test_merge_with_previous_joins_the_selected_note_to_the_one_before(editor):
    notes = editor.analysis.notes
    second = co.note_key_for(editor.analysis, notes[1])
    editor._select(editor.clip_id, [second], second)
    assert editor.merge_previous_button.isEnabled()
    editor.merge_previous_button.click()
    assert len(take_of(editor).note_joins) == 1
    assert len(editor.analysis.notes) == len(notes) - 1


# --------------------------------------------------------------------------
# The selected note's sliders
# --------------------------------------------------------------------------
def test_sliders_are_off_until_a_note_is_selected(editor):
    assert all(not s.isEnabled() for s, _scale in editor.sliders.values())
    note, _key = a_note(editor)
    grab(editor, note)
    let_go(editor)
    assert all(s.isEnabled() for s, _scale in editor.sliders.values())
    assert editor.note_label.text().startswith("Note ")


def test_sliders_start_from_what_you_hear(editor):
    clip = editor.clip
    clip.correction.vibrato_retain = 0.6
    clip.correction.drift_correction = 0.4
    clip.correction.enabled = False
    assert editor.note_value("vibrato", None, clip) == pytest.approx(1.0), "auto-tune off: as sung"
    assert editor.note_value("drift", None, clip) == pytest.approx(0.0), "auto-tune off: drift as sung"
    clip.correction.enabled = True
    assert editor.note_value("vibrato", None, clip) == pytest.approx(0.6)
    assert editor.note_value("drift", None, clip) == pytest.approx(0.4)
    assert editor.note_value("gain_db", None, clip) == pytest.approx(0.0)

    _note, key = a_note(editor)
    edit = clip.note_edit(key)
    edit.vibrato, edit.drift, edit.gain_db, edit.formant = 0.25, 0.75, -5.0, 2.0
    assert editor.note_value("vibrato", edit, clip) == pytest.approx(0.25)
    assert editor.note_value("formant", edit, clip) == pytest.approx(2.0)


@pytest.mark.parametrize("field,shown,stored", [
    ("vibrato", 0.0, 0.0),
    ("vibrato", 175.0, 1.75),
    ("drift", 0.0, 1.0),
    ("drift", 150.0, -0.5),
    ("centre", 100.0, 1.0),
    ("formant", -4.0, -4.0),
    ("gain_db", -8.5, -8.5),
])
def test_a_slider_writes_that_field_of_the_selected_note(editor, field, shown, stored):
    note, key = a_note(editor)
    grab(editor, note)
    let_go(editor)
    slider, _scale = editor.sliders[field]
    slider.valueChanged.emit(shown)
    editor._flush_sliders()
    assert getattr(editor.clip.note_edits[key], field) == pytest.approx(stored)
    assert list(editor.clip.note_edits) == [key], "only the selected note"


def test_a_slide_is_one_undo_step(editor):
    note, key = a_note(editor)
    grab(editor, note)
    let_go(editor)
    depth = undo_depth(editor)
    slider, _scale = editor.sliders["gain_db"]
    for value in (-1.0, -3.0, -6.0, -9.0):
        slider.valueChanged.emit(value)
    assert undo_depth(editor) == depth, "nothing commits while the hand moves"
    editor._flush_sliders()
    assert undo_depth(editor) == depth + 1
    assert editor.studio.session.undo()
    assert key not in editor.studio.project.clip_by_id(editor.clip_id).note_edits


def test_selecting_another_note_lands_a_pending_slide_on_the_first(editor):
    note, key = a_note(editor)
    grab(editor, note)
    let_go(editor)
    editor.sliders["gain_db"][0].valueChanged.emit(-6.0)

    other = editor.analysis.notes[2]
    grab(editor, other)
    let_go(editor)
    assert editor.clip.note_edits[key].gain_db == pytest.approx(-6.0)
    other_key = co.note_key_for(editor.analysis, other)
    assert other_key not in editor.clip.note_edits


def test_reset_note_puts_one_note_back(editor):
    note, key = a_note(editor)
    other_key = co.note_key_for(editor.analysis, editor.analysis.notes[2])
    editor._set_offset("", other_key, 1.0)
    grab(editor, note)
    let_go(editor)
    editor._set_offset("", key, 3.0)
    editor._reset_note()
    assert key not in editor.clip.note_edits
    assert other_key in editor.clip.note_edits, "only the selected note"


def test_a_moved_note_still_keeps_its_level(editor):
    note, key = a_note(editor)
    editor._set_note_field("", key, "gain_db", -3.0)
    grab(editor, note)
    editor._drag_semitones = 2
    let_go(editor)
    edit = editor.clip.note_edits[key]
    assert edit.pitch == pytest.approx(2.0)
    assert edit.gain_db == pytest.approx(-3.0)


# --------------------------------------------------------------------------
# Notes and Beats
# --------------------------------------------------------------------------
def test_switching_to_beats_and_back(editor):
    editor.set_view("beats")
    assert editor.stack.currentWidget() is editor.beats
    assert editor.beats_button.isChecked()
    editor.set_view("notes")
    assert editor.stack.currentIndex() == 0
    assert editor.notes_button.isChecked()
