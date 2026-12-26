"""Offscreen tests for the note editor and the editable section ribbon.

These drive real Qt mouse events rather than calling the controller directly,
so the geometry, hit-testing and gesture handling are all covered.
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
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.arrangement import RULER_HEIGHT, RulerCanvas  # noqa: E402
from acapella.ui.notes import NoteEditor  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    s = Studio(Session.new("Editors"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    s.project.settings.sample_rate = SR
    verse, chorus = s.project.ordered_sections()
    verse.start_beat, verse.end_beat = 0.0, 16.0
    chorus.start_beat, chorus.end_beat = 16.0, 32.0
    s.save_project(tmp_path / "Editors")
    yield s
    s.engine.close()


def press(widget, x, y, button=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.NoModifier):
    widget.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(x, y), button, button, modifiers))


def move(widget, x, y, button=Qt.MouseButton.LeftButton):
    widget.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, QPointF(x, y), Qt.MouseButton.NoButton,
        button, Qt.KeyboardModifier.NoModifier))


def release(widget, x, y, button=Qt.MouseButton.LeftButton,
            modifiers=Qt.KeyboardModifier.NoModifier):
    widget.mouseReleaseEvent(QMouseEvent(
        QEvent.Type.MouseButtonRelease, QPointF(x, y), button,
        Qt.MouseButton.NoButton, modifiers))


def double_click(widget, x, y):
    widget.mouseDoubleClickEvent(QMouseEvent(
        QEvent.Type.MouseButtonDblClick, QPointF(x, y), Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))


def key(widget, code, modifiers=Qt.KeyboardModifier.NoModifier):
    widget.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, code, modifiers))


def paint(widget) -> QImage:
    image = QImage(max(64, widget.width()), max(64, widget.height()),
                   QImage.Format.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


# ==========================================================================
# Note editor
# ==========================================================================
@pytest.fixture
def editor(qt_app, studio):
    ed = NoteEditor(studio)
    ed.resize(1200, 520)
    ed.canvas.resize(1200, 480)
    qt_app.processEvents()
    return ed


def test_the_editor_opens_on_a_real_part(editor, studio):
    assert editor.canvas.part is not None
    assert editor.canvas.part.notes
    assert editor.part_combo.count() == 4
    paint(editor.canvas)
    paint(editor.keys)


def test_switching_parts_follows_the_selected_track(editor, studio):
    tenor = studio.project.tracks[2]
    editor.show_track(tenor.id)
    assert editor.canvas.part_id == tenor.part_id
    assert editor.part_combo.currentData() == tenor.part_id


def test_clicking_a_note_selects_it(editor):
    canvas = editor.canvas
    note = canvas.part.notes[0]
    rect = canvas.note_rect(note)
    press(canvas, rect.center().x(), rect.center().y())
    release(canvas, rect.center().x(), rect.center().y())
    assert canvas.selected == {note.id}


def test_dragging_a_note_moves_it_in_time_and_pitch(editor, studio):
    canvas = editor.canvas
    canvas.snap_beats = 1.0
    note = canvas.part.notes[0]
    note_id = note.id
    start, pitch = note.start_beat, note.pitch
    rect = canvas.note_rect(note)

    press(canvas, rect.center().x(), rect.center().y())
    # Two beats right, two rows up. Asked of the canvas rather than assumed:
    # rows grow to fill the window now, so a hard-coded 13 px was two rows on
    # one screen and one on another.
    two_rows = 2 * canvas.row_height()
    move(canvas, rect.center().x() + canvas.px_per_beat * 2,
         rect.center().y() - two_rows)
    release(canvas, rect.center().x() + canvas.px_per_beat * 2,
            rect.center().y() - two_rows)

    moved = next(n for n in canvas.part.notes if n.id == note_id)
    assert moved.start_beat == pytest.approx(start + 2.0)
    assert moved.pitch == pitch + 2


def test_dragging_the_right_edge_lengthens_a_note(editor):
    canvas = editor.canvas
    canvas.snap_beats = 1.0
    note = canvas.part.notes[1]
    note_id = note.id
    length = note.end_beat - note.start_beat
    rect = canvas.note_rect(note)

    press(canvas, rect.right() - 1, rect.center().y())
    assert canvas._mode == "resize"
    move(canvas, rect.right() - 1 + canvas.px_per_beat, rect.center().y())
    release(canvas, rect.right() - 1 + canvas.px_per_beat, rect.center().y())

    resized = next(n for n in canvas.part.notes if n.id == note_id)
    assert resized.end_beat - resized.start_beat > length


def test_double_click_adds_a_note_where_you_click(editor):
    canvas = editor.canvas
    canvas.snap_beats = 1.0
    before = len(canvas.part.notes)
    x = canvas.x_of(20.0) + 4
    y = canvas.y_of(65) + 4

    double_click(canvas, x, y)
    assert len(canvas.part.notes) == before + 1
    added = next(n for n in canvas.part.notes if n.start_beat >= 19.5)
    assert added.pitch == 65
    assert canvas.selected == {added.id}


def test_right_click_deletes_a_note(editor):
    canvas = editor.canvas
    note = canvas.part.notes[0]
    before = len(canvas.part.notes)
    rect = canvas.note_rect(note)
    press(canvas, rect.center().x(), rect.center().y(), Qt.MouseButton.RightButton)
    # Committed on release, so a right-drag that sweeps more notes is still
    # one undo step (FL Studio's paint-delete).
    release(canvas, rect.center().x(), rect.center().y(), Qt.MouseButton.RightButton)
    assert len(canvas.part.notes) == before - 1


def test_delete_key_removes_the_selection(editor):
    canvas = editor.canvas
    note = canvas.part.notes[0]
    canvas.selected = {note.id}
    before = len(canvas.part.notes)
    key(canvas, Qt.Key.Key_Delete)
    assert len(canvas.part.notes) == before - 1


def test_arrow_keys_nudge(editor):
    canvas = editor.canvas
    canvas.snap_beats = 0.5
    note = canvas.part.notes[0]
    note_id, start, pitch = note.id, note.start_beat, note.pitch
    canvas.selected = {note_id}

    key(canvas, Qt.Key.Key_Right)
    key(canvas, Qt.Key.Key_Up)
    moved = next(n for n in canvas.part.notes if n.id == note_id)
    assert moved.start_beat == pytest.approx(start + 0.5)
    assert moved.pitch == pitch + 1

    key(canvas, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier)
    moved = next(n for n in canvas.part.notes if n.id == note_id)
    assert moved.pitch == pitch + 13


def test_rubber_band_selects_several_notes(editor):
    canvas = editor.canvas
    part = canvas.part
    assert len(part.notes) >= 3

    # Draw is the default tool (an empty-space click writes a note); the
    # Select tool is the one that draws a selection box.
    editor.select_tool.click()
    press(canvas, 0, 0)
    assert canvas._mode == "band"
    move(canvas, canvas.width(), canvas.height())
    release(canvas, canvas.width(), canvas.height())
    assert len(canvas.selected) == len(part.notes)


def test_transpose_and_quantize_buttons(editor):
    canvas = editor.canvas
    part = canvas.part
    pitches = [n.pitch for n in part.notes]
    editor._transpose(12)
    assert [n.pitch for n in canvas.part.notes] == [p + 12 for p in pitches]

    for note in canvas.part.notes:
        note.start_beat += 0.13
    editor.canvas.snap_beats = 1.0
    editor._quantize()
    assert all(abs(n.start_beat - round(n.start_beat)) < 1e-6 for n in canvas.part.notes)


def test_snap_choices_apply(editor):
    editor.snap.setCurrentIndex(0)               # Bar
    assert editor.canvas.snap_beats == -1.0
    assert editor.canvas.snap(3.9) == pytest.approx(4.0)
    editor.snap.setCurrentIndex(7)               # Off
    assert editor.canvas.snap_beats == 0.0
    assert editor.canvas.snap(3.9) == pytest.approx(3.9)


def test_editing_notes_is_undoable_from_the_editor(editor, studio):
    canvas = editor.canvas
    before = [(n.start_beat, n.pitch) for n in canvas.part.notes]
    editor._transpose(-5)
    assert [(n.start_beat, n.pitch) for n in canvas.part.notes] != before
    assert studio.session.undo()
    assert [(n.start_beat, n.pitch) for n in canvas.part.notes] == before


# ==========================================================================
# Section ribbon
# ==========================================================================
@pytest.fixture
def ruler(qt_app, studio):
    canvas = RulerCanvas(studio)
    canvas.resize(1200, RULER_HEIGHT)
    canvas.px_per_beat = 20.0
    qt_app.processEvents()
    return canvas


def test_boundary_hit_testing(ruler, studio):
    verse, chorus = studio.project.ordered_sections()
    x = ruler.x_of(verse.end_beat)
    assert ruler.boundary_at(x) == (verse.id, "end")
    assert ruler.boundary_at(x + 40) is None
    assert ruler.boundary_at(ruler.x_of(verse.start_beat)) == (verse.id, "start")


def test_dragging_the_boundary_between_two_sections(ruler, studio):
    verse, chorus = studio.project.ordered_sections()
    y = RULER_HEIGHT - 6
    x = ruler.x_of(verse.end_beat)

    press(ruler, x, y)
    assert ruler._drag == (verse.id, "end")
    move(ruler, ruler.x_of(11.0), y)
    # Still only a preview at this point.
    assert verse.end_beat == pytest.approx(16.0)

    release(ruler, ruler.x_of(11.0), y)
    # Zoomed in this far, edges land on the beat you dragged to. Whole-bar-only
    # boundaries could not express a chorus that starts on beat 3, or a
    # half-bar turnaround.
    assert verse.end_beat == pytest.approx(11.0)
    assert chorus.start_beat == pytest.approx(11.0)


def test_zoomed_out_a_boundary_still_snaps_to_the_bar(ruler, studio):
    verse, chorus = studio.project.ordered_sections()
    ruler.px_per_beat = 8.0                     # bars are all you can aim at
    y = RULER_HEIGHT - 6
    press(ruler, ruler.x_of(verse.end_beat), y)
    move(ruler, ruler.x_of(11.0), y)
    release(ruler, ruler.x_of(11.0), y)
    assert verse.end_beat == pytest.approx(12.0)


def test_alt_puts_a_boundary_exactly_where_you_drop_it(ruler, studio):
    from PySide6.QtCore import Qt as _Qt

    verse, _chorus = studio.project.ordered_sections()
    y = RULER_HEIGHT - 6
    press(ruler, ruler.x_of(verse.end_beat), y)
    move(ruler, ruler.x_of(11.4), y)
    release(ruler, ruler.x_of(11.4), y, modifiers=_Qt.KeyboardModifier.AltModifier)
    assert verse.end_beat == pytest.approx(11.4, abs=0.1)


def test_clicking_the_ribbon_selects_rather_than_seeks(ruler, studio):
    chosen = []
    seeks = []
    ruler.sectionClicked.connect(chosen.append)
    ruler.seek.connect(seeks.append)

    press(ruler, ruler.x_of(20.0), RULER_HEIGHT - 6)
    assert chosen == [studio.project.ordered_sections()[1].id]
    assert seeks == []


def test_clicking_above_the_ribbon_seeks(ruler):
    seeks = []
    ruler.seek.connect(seeks.append)
    press(ruler, 200, 6)
    release(ruler, 200, 6)
    assert seeks == [pytest.approx(ruler.beat_at(200))]


def test_the_ribbon_paints_with_a_drag_in_progress(ruler, studio):
    verse = studio.project.ordered_sections()[0]
    press(ruler, ruler.x_of(verse.end_beat), RULER_HEIGHT - 6)
    move(ruler, ruler.x_of(10.0), RULER_HEIGHT - 6)
    paint(ruler)
    release(ruler, ruler.x_of(10.0), RULER_HEIGHT - 6)


# ==========================================================================
# Scrubbing the arrangement ruler
# ==========================================================================
ALT = Qt.KeyboardModifier.AltModifier


def drag(widget, x, y, buttons=Qt.MouseButton.LeftButton):
    widget.mouseMoveEvent(QMouseEvent(
        QEvent.Type.MouseMove, QPointF(x, y), Qt.MouseButton.NoButton,
        buttons, Qt.KeyboardModifier.NoModifier))


def test_alt_on_the_ruler_starts_a_scrub(ruler, studio):
    seeks = []
    ruler.seek.connect(seeks.append)
    press(ruler, 300, 6, modifiers=ALT)
    assert ruler._scrubbing
    assert seeks and seeks[0] == pytest.approx(ruler.beat_at(300))
    release(ruler, 300, 6)
    assert not ruler._scrubbing


def test_alt_dragging_along_the_ruler_keeps_seeking(ruler, studio):
    seeks = []
    ruler.seek.connect(seeks.append)
    press(ruler, 200, 6, modifiers=ALT)
    for x in (240, 280, 320):
        drag(ruler, x, 6)
    release(ruler, 320, 6)
    assert len(seeks) >= 4
    assert seeks[-1] == pytest.approx(ruler.beat_at(320))


def test_scrubbing_sounds_the_mix_under_the_cursor(ruler, studio, monkeypatch):
    studio.audio.ready = True
    studio.request_render("scrub")
    assert studio.wait_for_render(120)

    heard = []
    monkeypatch.setattr(studio, "scrub", lambda beat, **k: heard.append(beat) or True)
    press(ruler, 260, 6, modifiers=ALT)
    assert heard, "a scrub should sound something"

    studio.playback._last_scrub = 0.0   # bypass the throttle (it lives in the playback model)
    drag(ruler, 340, 6)
    assert len(heard) == 2
    release(ruler, 340, 6)


def test_scrubbing_is_throttled(ruler, studio, monkeypatch):
    studio.audio.ready = True
    heard = []
    monkeypatch.setattr(studio, "scrub", lambda beat, **k: heard.append(beat) or True)
    press(ruler, 200, 6, modifiers=ALT)
    for x in range(210, 260, 5):     # a burst of moves inside one interval
        drag(ruler, x, 6)
    release(ruler, 260, 6)
    assert len(heard) == 1, "a fast drag must not fire a grain per pixel"


def test_scrubbing_stays_out_of_the_way_during_playback(ruler, studio, monkeypatch):
    from acapella.audio.engine import TransportState

    studio.audio.ready = True
    heard = []
    monkeypatch.setattr(studio, "scrub", lambda beat, **k: heard.append(beat) or True)
    monkeypatch.setattr(
        type(studio.engine), "state",
        property(lambda self: TransportState.PLAYING),
    )
    seeks = []
    ruler.seek.connect(seeks.append)

    press(ruler, 300, 6, modifiers=ALT)
    assert seeks, "it should still move the playhead"
    assert not heard, "but not scrub over the top of playback"
    release(ruler, 300, 6)


def test_a_drag_on_the_ribbon_still_resizes_rather_than_scrubbing(ruler, studio):
    verse = studio.project.ordered_sections()[0]
    press(ruler, ruler.x_of(verse.end_beat), RULER_HEIGHT - 6)
    assert ruler._drag is not None
    assert not ruler._scrubbing
    release(ruler, ruler.x_of(verse.end_beat), RULER_HEIGHT - 6)
