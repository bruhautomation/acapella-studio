"""Velocity editing (bars to drag, set / scale / humanize, a value box) and each note's
own expression lanes (Glide, Slide, Press, Lift) under the piano roll."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402

from tests.test_clip_edit import make  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def keys_with_notes(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    part = studio.project.part_for_track(track)
    studio.replace_score_span(part.id, 0, 8, [(0, 1, 60, 80), (1, 2, 62, 80), (2, 3, 64, 80), (3, 4, 65, 80)])
    return studio, part


def test_set_scale_and_humanize(tmp_path):
    studio, part = keys_with_notes(tmp_path)
    first = part.notes[0].id
    studio.set_velocity(part.id, [first], 120)
    assert part.notes[0].velocity == 120 and part.notes[1].velocity == 80
    studio.scale_velocity(part.id, None, 50)
    assert [n.velocity for n in part.notes] == [60, 40, 40, 40]
    studio.scale_velocity(part.id, None, 1000)
    assert all(n.velocity == 127 for n in part.notes)               # kept in range
    studio.set_velocity(part.id, None, 64)
    studio.humanize_velocity(part.id, None, 10, seed=3)
    values = [n.velocity for n in part.notes]
    assert all(54 <= v <= 74 for v in values) and len(set(values)) > 1
    assert studio.session.undo()                                     # each is one undo step
    assert all(n.velocity == 64 for n in studio.project.score.part_by_id(part.id).notes)


def test_expression_curves_are_kept_per_note(tmp_path):
    studio, part = keys_with_notes(tmp_path)
    a, b = part.notes[0].id, part.notes[1].id
    studio.set_note_expression(part.id, a, "bend", [(0.0, 0.0), (0.5, 2.0)])
    studio.set_note_expression(part.id, b, "press", [(0.25, 0.7)])
    assert part.notes[0].expression == {"bend": [[0.0, 0.0], [0.5, 2.0]]}
    assert part.notes[1].expression == {"press": [[0.25, 0.7]]}
    studio.set_note_expression(part.id, a, "bend", [])
    assert part.notes[0].expression == {}
    with pytest.raises(ValueError):
        studio.set_note_expression(part.id, a, "wobble", [(0, 1)])


def press(widget, x, y, button=Qt.MouseButton.LeftButton, kind=None):
    from PySide6.QtCore import QEvent

    kind = kind or QEvent.Type.MouseButtonPress
    ev = QMouseEvent(kind, QPointF(x, y), QPointF(widget.mapToGlobal(QPoint(x, y))), button,
                     button if kind != QEvent.Type.MouseButtonRelease else Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier)
    {QEvent.Type.MouseButtonPress: widget.mousePressEvent, QEvent.Type.MouseMove: widget.mouseMoveEvent,
     QEvent.Type.MouseButtonRelease: widget.mouseReleaseEvent}[kind](ev)


def test_the_lane_drags_velocity_bars_and_draws_curves(tmp_path, app):
    from PySide6.QtCore import QEvent

    from acapella.ui.notes import NoteEditor

    studio, part = keys_with_notes(tmp_path)
    editor = NoteEditor(studio)
    editor.resize(1200, 700)
    editor.show()
    editor.refresh()
    index = editor.part_combo.findData(part.id)
    editor.part_combo.setCurrentIndex(index)
    app.processEvents()
    lane = editor.lanes.lane
    assert lane.canvas.part.id == part.id
    # Sweep from the first bar near the top to the third bar near the bottom: a ramp.
    x0 = lane.x_of(part.notes[0].start_beat)
    x2 = lane.x_of(part.notes[2].start_beat)
    press(lane, x0, 6)
    press(lane, x2, lane.height() - 10, kind=QEvent.Type.MouseMove)
    press(lane, x2, lane.height() - 10, kind=QEvent.Type.MouseButtonRelease)
    notes = studio.project.score.part_by_id(part.id).notes
    assert notes[0].velocity > 110 and notes[2].velocity < 30 and notes[0].velocity > notes[1].velocity > notes[2].velocity
    assert notes[3].velocity == 80                                    # untouched
    assert studio.session.undo()
    assert [n.velocity for n in studio.project.score.part_by_id(part.id).notes] == [80, 80, 80, 80]

    # Glide: drag along the second note.
    editor.lanes.buttons["bend"].click()
    assert lane.kind == "bend"
    n1 = studio.project.score.part_by_id(part.id).notes[1]
    xa, xb = lane.x_of(n1.start_beat) + 2, lane.x_of(n1.end_beat) - 2
    press(lane, xa, lane.height() // 2)
    press(lane, xb, 8, kind=QEvent.Type.MouseMove)
    press(lane, xb, 8, kind=QEvent.Type.MouseButtonRelease)
    bend = studio.project.score.part_by_id(part.id).notes[1].expression["bend"]
    assert abs(bend[0][1]) < 1.0 and bend[-1][1] > 8.0                 # rises to near the top (+12)
    # Right-click clears it.
    press(lane, xa + 5, 20, button=Qt.MouseButton.RightButton)
    assert "bend" not in studio.project.score.part_by_id(part.id).notes[1].expression
    # The value box sets the selection.
    editor.canvas.selected = {notes[3].id}
    editor.velocity.setValue(33)
    editor._velocity_typed()
    assert studio.project.score.part_by_id(part.id).notes[3].velocity == 33
    editor.close()
    studio.shutdown()
