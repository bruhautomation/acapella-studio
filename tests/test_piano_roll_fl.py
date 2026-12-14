"""The Notes tab's piano roll works like FL Studio's.

Left-click writes a note as long as the last one used, left-drag moves and
lengthens, right-click deletes, right-drag deletes everything it sweeps (one
undo step), Ctrl-drag selects, and a time ruler over the roll moves the
playhead and scrubs.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.notes import NoteEditor  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402

LEFT = Qt.MouseButton.LeftButton
RIGHT = Qt.MouseButton.RightButton
NONE = Qt.KeyboardModifier.NoModifier
CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    s = Studio(Session.new("PianoRoll"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    s.save_project(tmp_path / "PianoRoll")
    yield s
    s.engine.close()


@pytest.fixture
def editor(qt_app, studio):
    ed = NoteEditor(studio)
    ed.resize(1200, 560)
    ed.show()
    qt_app.processEvents()
    ed.canvas.snap_beats = 0.5
    return ed


def _event(kind, x, y, button, buttons, modifiers=NONE):
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, buttons, modifiers)


def press(widget, x, y, button=LEFT, modifiers=NONE):
    widget.mousePressEvent(_event(QEvent.Type.MouseButtonPress, x, y, button, button, modifiers))


def move(widget, x, y, button=LEFT, modifiers=NONE):
    widget.mouseMoveEvent(_event(QEvent.Type.MouseMove, x, y, Qt.MouseButton.NoButton,
                                 button, modifiers))


def release(widget, x, y, button=LEFT, modifiers=NONE):
    widget.mouseReleaseEvent(_event(QEvent.Type.MouseButtonRelease, x, y, button,
                                    Qt.MouseButton.NoButton, modifiers))


def click(widget, x, y, button=LEFT, modifiers=NONE):
    press(widget, x, y, button, modifiers)
    release(widget, x, y, button, modifiers)


def centre(canvas, note):
    rect = canvas.note_rect(note)
    return rect.center().x(), rect.center().y()


def empty_spot(canvas, beat, pitch):
    """A point at ``beat``/``pitch`` that no note of the part covers."""
    x = canvas.x_of(beat) + 2
    y = canvas.y_of(pitch) + canvas.row_height() // 2
    assert canvas.note_at(QPoint(x, y)) is None
    return x, y


# -- left button ---------------------------------------------------------------
def test_click_on_empty_space_writes_a_note_of_the_last_used_length(editor):
    canvas = editor.canvas
    canvas.tool = "draw"                      # the pencil; Select is the default
    part = canvas.part
    end = max(n.end_beat for n in part.notes)
    # Clicking an existing note sets the "last used length" (FL Studio).
    first = part.notes[0]
    click(canvas, *centre(canvas, first))
    assert canvas._last_length == pytest.approx(first.duration)

    canvas._last_length = 1.5                    # as if a note were resized to 1.5
    before = len(part.notes)
    x, y = empty_spot(canvas, end + 4.2, 70)
    click(canvas, x, y)
    assert len(canvas.part.notes) == before + 1
    added = next(n for n in canvas.part.notes if n.start_beat >= end + 3.9)
    assert added.pitch == 70
    assert added.start_beat == pytest.approx(end + 4.0)   # snapped down to 1/8
    assert added.duration == pytest.approx(1.5)

    # And the next one comes out the same length.
    x, y = empty_spot(canvas, end + 8.1, 68)
    click(canvas, x, y)
    second = next(n for n in canvas.part.notes if n.start_beat >= end + 7.9)
    assert second.duration == pytest.approx(1.5)


def test_first_note_defaults_to_the_snap_length(editor):
    canvas = editor.canvas
    canvas.tool = "draw"                      # the pencil; Select is the default
    canvas._last_length = 0.0
    end = max(n.end_beat for n in canvas.part.notes)
    x, y = empty_spot(canvas, end + 2.1, 70)
    click(canvas, x, y)
    added = next(n for n in canvas.part.notes if n.start_beat >= end + 1.9)
    assert added.duration == pytest.approx(0.5)


def test_click_then_drag_sets_the_new_notes_length_in_one_undo_step(editor, studio):
    canvas = editor.canvas
    canvas.tool = "draw"                      # the pencil; Select is the default
    canvas._last_length = 0.5
    end = max(n.end_beat for n in canvas.part.notes)
    before = len(canvas.part.notes)
    x, y = empty_spot(canvas, end + 2.1, 70)
    press(canvas, x, y)
    move(canvas, x + int(2 * canvas.px_per_beat), y)
    release(canvas, x + int(2 * canvas.px_per_beat), y)
    added = next(n for n in canvas.part.notes if n.start_beat >= end + 1.9)
    assert added.duration == pytest.approx(2.5)
    assert canvas._last_length == pytest.approx(2.5)
    assert studio.undo()
    assert len(canvas.part.notes) == before


def test_left_drag_moves_a_note_in_time_and_pitch(editor):
    canvas = editor.canvas
    note = canvas.part.notes[0]
    note_id, start, pitch = note.id, note.start_beat, note.pitch
    x, y = centre(canvas, note)
    to_x = x + int(1.0 * canvas.px_per_beat)
    to_y = y - 2 * canvas.row_height()
    press(canvas, x, y)
    move(canvas, to_x, to_y)
    release(canvas, to_x, to_y)
    moved = next(n for n in canvas.part.notes if n.id == note_id)
    assert moved.start_beat == pytest.approx(start + 1.0)
    assert moved.pitch == pitch + 2


def test_dragging_the_right_edge_resizes_and_sets_the_last_length(editor):
    canvas = editor.canvas
    canvas.set_zoom(96.0)
    part = canvas.part
    note = part.notes[-1]                         # nothing after it to collide with
    note_id, duration = note.id, note.duration
    rect = canvas.note_rect(note)
    x, y = rect.right(), rect.center().y()
    press(canvas, x, y)
    assert canvas._mode == "resize"
    move(canvas, x + int(1.0 * canvas.px_per_beat), y)
    release(canvas, x + int(1.0 * canvas.px_per_beat), y)
    resized = next(n for n in canvas.part.notes if n.id == note_id)
    assert resized.duration == pytest.approx(duration + 1.0)
    assert canvas._last_length == pytest.approx(duration + 1.0)


# -- right button --------------------------------------------------------------
def test_right_click_on_a_note_deletes_it_without_a_menu(editor):
    canvas = editor.canvas
    note = canvas.part.notes[2]
    before = len(canvas.part.notes)
    click(canvas, *centre(canvas, note), button=RIGHT)
    assert len(canvas.part.notes) == before - 1
    assert all(n.id != note.id for n in canvas.part.notes)


def test_right_click_on_empty_space_deletes_nothing(editor):
    canvas = editor.canvas
    before = len(canvas.part.notes)
    end = max(n.end_beat for n in canvas.part.notes)
    x, y = empty_spot(canvas, end + 3.0, 70)
    click(canvas, x, y, button=RIGHT)
    assert len(canvas.part.notes) == before


def test_right_drag_deletes_every_note_it_sweeps_as_one_undo_step(editor, studio):
    canvas = editor.canvas
    part = canvas.part
    notes = sorted(part.notes, key=lambda n: n.start_beat)[:3]
    ids = [n.id for n in notes]
    before = len(part.notes)
    points = [centre(canvas, n) for n in notes]
    press(canvas, *points[0], button=RIGHT)
    for x, y in points[1:]:
        move(canvas, x, y, button=RIGHT)
        # Swept notes vanish from view at once but stay in the score until
        # the button comes up.
        assert len(canvas.part.notes) == before
    assert set(ids) <= canvas._erasing
    release(canvas, *points[-1], button=RIGHT)
    remaining = {n.id for n in canvas.part.notes}
    assert not (set(ids) & remaining)
    assert len(canvas.part.notes) == before - 3

    assert studio.undo()                          # one undo brings back all three
    restored = {n.id for n in canvas.part.notes}
    assert len(canvas.part.notes) == before
    assert len(restored) == before


def test_right_drag_catches_notes_a_fast_sweep_jumps_over(editor):
    canvas = editor.canvas
    notes = sorted(canvas.part.notes, key=lambda n: n.start_beat)
    # Three consecutive notes; one mouse move from the first to the third.
    a, c = notes[0], notes[2]
    xa, ya = centre(canvas, a)
    xc, yc = centre(canvas, c)
    press(canvas, xa, ya, button=RIGHT)
    move(canvas, xc, yc, button=RIGHT)
    swept = set(canvas._erasing)
    release(canvas, xc, yc, button=RIGHT)
    assert a.id in swept and c.id in swept
    left = {n.id for n in canvas.part.notes}
    assert a.id not in left and c.id not in left


# -- selection -----------------------------------------------------------------
def test_ctrl_drag_on_empty_space_rubber_band_selects(editor):
    canvas = editor.canvas
    part = canvas.part
    notes = sorted(part.notes, key=lambda n: n.start_beat)[:2]
    low = min(n.pitch for n in notes)
    high = max(n.pitch for n in notes)
    before = len(part.notes)
    x0 = canvas.x_of(0.0) + 1
    y0 = canvas.y_of(high + 3)
    x1 = canvas.x_of(notes[1].end_beat) - 2
    y1 = canvas.y_of(low - 3)
    assert canvas.note_at(QPoint(x0, y0)) is None
    press(canvas, x0, y0, modifiers=CTRL)
    move(canvas, x1, y1, modifiers=CTRL)
    release(canvas, x1, y1, modifiers=CTRL)
    assert {n.id for n in notes} <= canvas.selected
    assert len(canvas.part.notes) == before        # nothing written


# -- ruler / scrubbing ---------------------------------------------------------
def test_the_ruler_follows_the_roll_zoom_and_scroll(editor, qt_app):
    ruler, canvas = editor.ruler, editor.canvas
    assert ruler.x_of(4.0) == canvas.x_of(4.0)
    editor.scroll.horizontalScrollBar().setValue(100)
    qt_app.processEvents()
    assert ruler.offset == editor.scroll.horizontalScrollBar().value()
    assert ruler.x_of(4.0) == canvas.x_of(4.0) - ruler.offset
    canvas.set_zoom(96.0)
    assert ruler.beat_at(ruler.x_of(8.0)) == pytest.approx(8.0, abs=0.02)


def test_clicking_the_ruler_moves_the_playhead(editor, studio):
    ruler = editor.ruler
    x = ruler.x_of(6.0)
    click(ruler, x, 10)
    assert studio.position_beat == pytest.approx(6.0, abs=0.05)
    assert editor.canvas.playhead_beat == pytest.approx(6.0, abs=0.05)
    assert ruler.playhead_beat == pytest.approx(6.0, abs=0.05)


def test_dragging_the_ruler_scrubs(editor, studio):
    ruler = editor.ruler
    seen = []
    ruler.seek.connect(seen.append)
    press(ruler, ruler.x_of(1.0), 10)
    for beat in (2.0, 3.0, 4.5):
        move(ruler, ruler.x_of(beat), 10)
        assert studio.position_beat == pytest.approx(beat, abs=0.05)
    release(ruler, ruler.x_of(4.5), 10)
    assert len(seen) == 4
    assert seen[-1] == pytest.approx(4.5, abs=0.05)
    # Moving after release no longer scrubs.
    move(ruler, ruler.x_of(9.0), 10, button=Qt.MouseButton.NoButton)
    assert studio.position_beat == pytest.approx(4.5, abs=0.05)


def test_the_editor_paints_with_its_ruler(editor):
    from PySide6.QtGui import QImage
    image = QImage(editor.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    editor.render(image)
    editor.set_playhead(3.0)
    assert editor.ruler.playhead_beat == 3.0
