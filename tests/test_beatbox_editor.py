"""The Beat Box tab, driven through its widgets.

Real mouse events on the real grid, then checks on the model. What matters most
is the app-wide rule for gestures: a drag commits once, on release, as one undo
step -- a drag across a bar of hi-hats must not be sixteen things to undo.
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
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.dsp import drums  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.beatbox_editor import BeatBoxEditor, StepGrid  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def editor(qt_app, tmp_path):
    studio = make(tmp_path)
    widget = BeatBoxEditor(studio)
    widget.resize(1200, 420)
    yield widget, studio
    studio.engine.close()


def with_pattern(editor_and_studio, bars: int = 1):
    widget, studio = editor_and_studio
    pattern = studio.create_pattern(bars=bars)
    widget.refresh()
    widget.set_pattern(pattern.id)
    return widget, studio, pattern


def send(widget, kind, x, y, button=Qt.MouseButton.LeftButton, buttons=None):
    if buttons is None:
        buttons = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    event = QMouseEvent(kind, QPointF(x, y),
                        QPointF(widget.mapToGlobal(QPoint(int(x), int(y)))),
                        button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


def centre(grid: StepGrid, lane: str, step: int) -> tuple[int, int]:
    rect = grid.cell_rect(drums.LANES.index(lane), step)
    return rect.center().x(), rect.center().y()


def drag(grid, lane, first, last):
    x0, y = centre(grid, lane, first)
    x1, _ = centre(grid, lane, last)
    send(grid, QEvent.Type.MouseButtonPress, x0, y)
    for step in range(first, last + 1):
        x, _ = centre(grid, lane, step)
        send(grid, QEvent.Type.MouseMove, x, y,
             button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton)
    send(grid, QEvent.Type.MouseButtonRelease, x1, y)


# --------------------------------------------------------------------------
# The grid
# --------------------------------------------------------------------------
def test_a_point_maps_to_its_drum_and_step(editor):
    widget, _studio, _pattern = with_pattern(editor)
    grid = widget.grid
    x, y = centre(grid, "snare", 5)
    assert grid.cell_at(QPoint(x, y)) == ("snare", 5)
    assert grid.cell_at(QPoint(2, y)) is None, "the name column is not a cell"


def test_the_grid_is_as_wide_as_the_pattern(editor):
    widget, studio, pattern = with_pattern(editor, bars=2)
    assert widget.grid.steps() == 32
    studio.set_pattern_grid(pattern.id, division=8)
    widget.refresh()
    assert widget.grid.steps() == 16


def test_clicking_a_cell_paints_it(editor):
    widget, studio, pattern = with_pattern(editor)
    grid = widget.grid
    x, y = centre(grid, "kick", 0)
    send(grid, QEvent.Type.MouseButtonPress, x, y)
    send(grid, QEvent.Type.MouseButtonRelease, x, y)
    assert grid.is_on("kick", 0)


def test_clicking_it_again_rubs_it_out(editor):
    widget, _studio, _pattern = with_pattern(editor)
    grid = widget.grid
    x, y = centre(grid, "kick", 0)
    for _ in range(2):
        send(grid, QEvent.Type.MouseButtonPress, x, y)
        send(grid, QEvent.Type.MouseButtonRelease, x, y)
    assert not grid.is_on("kick", 0)


def test_dragging_paints_a_run_as_one_undo_step(editor):
    widget, studio, pattern = with_pattern(editor)
    depth = len(studio.session._undo)
    drag(widget.grid, "hat", 0, 7)
    assert all(widget.grid.is_on("hat", s) for s in range(8))
    assert len(studio.session._undo) == depth + 1, "one gesture, one undo step"


def test_a_drag_starting_on_a_painted_cell_rubs_out_the_run(editor):
    widget, studio, pattern = with_pattern(editor)
    studio.set_steps(pattern.id, "hat", range(8), True)
    drag(widget.grid, "hat", 0, 7)
    assert not any(widget.grid.is_on("hat", s) for s in range(8))


def test_a_drag_stays_in_the_drum_it_started_on(editor):
    widget, _studio, _pattern = with_pattern(editor)
    grid = widget.grid
    x0, y0 = centre(grid, "kick", 0)
    x1, y1 = centre(grid, "snare", 3)
    send(grid, QEvent.Type.MouseButtonPress, x0, y0)
    send(grid, QEvent.Type.MouseMove, x1, y1,
         button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton)
    send(grid, QEvent.Type.MouseButtonRelease, x1, y1)
    assert grid.is_on("kick", 0)
    assert not grid.is_on("snare", 3)


def test_clicking_a_drums_name_plays_it(editor):
    widget, _studio, _pattern = with_pattern(editor)
    heard = []
    widget.grid.laneAuditioned.connect(heard.append)
    rect = widget.grid.cell_rect(drums.LANES.index("snare"), 0)
    send(widget.grid, QEvent.Type.MouseButtonPress, 20, rect.center().y())
    assert heard == ["snare"]


def test_clicking_with_no_pattern_does_nothing(editor):
    widget, studio = editor
    assert widget.grid.pattern is None
    x, y = centre(widget.grid, "kick", 0)
    send(widget.grid, QEvent.Type.MouseButtonPress, x, y)
    send(widget.grid, QEvent.Type.MouseButtonRelease, x, y)
    assert studio.project.patterns == []


# --------------------------------------------------------------------------
# The controls
# --------------------------------------------------------------------------
def test_new_adds_a_pattern_and_selects_it(editor):
    widget, studio = editor
    chosen = []
    widget.patternChosen.connect(chosen.append)
    widget._new()
    assert len(studio.project.patterns) == 1
    assert widget.current_pattern_id() == studio.project.patterns[0].id


def test_choosing_a_pattern_offers_it_as_the_brush(editor):
    widget, studio = editor
    first = studio.create_pattern()
    second = studio.create_pattern()
    widget.refresh()
    chosen = []
    widget.patternChosen.connect(chosen.append)
    widget.set_pattern(second.id)
    assert chosen and chosen[-1] == second.id
    widget.set_pattern(first.id)
    assert chosen[-1] == first.id


def test_a_grid_choice_commits_straight_away(editor):
    widget, studio, pattern = with_pattern(editor)
    widget.division.setCurrentIndex(widget.division.findData(8))
    assert pattern.grid_division == 8


def test_sliding_quantize_is_one_undo_step_not_one_per_movement(editor):
    """The fader undo flooding noted in the review, not repeated here."""
    widget, studio, pattern = with_pattern(editor)
    depth = len(studio.session._undo)
    for value in (90.0, 70.0, 55.0, 40.0):
        widget.strength.valueChanged.emit(value)
    assert len(studio.session._undo) == depth, "nothing commits while the hand moves"
    widget._flush_grid()
    assert pattern.strength == pytest.approx(0.40)
    assert len(studio.session._undo) == depth + 1


def test_swing_and_quantize_settle_together(editor):
    widget, studio, pattern = with_pattern(editor)
    widget.strength.valueChanged.emit(60.0)
    widget.swing.valueChanged.emit(25.0)
    widget._flush_grid()
    assert (pattern.strength, pattern.swing) == pytest.approx((0.60, 0.25))


def test_changing_pattern_does_not_lose_a_pending_slide(editor):
    widget, studio, pattern = with_pattern(editor)
    other = studio.create_pattern()
    widget.refresh()
    widget.set_pattern(pattern.id)
    widget.swing.valueChanged.emit(30.0)
    widget.set_pattern(other.id)
    assert pattern.swing == pytest.approx(0.30), "the slide landed on its own pattern"
    assert other.swing == 0.0


def test_clear_empties_the_pattern(editor):
    widget, studio, pattern = with_pattern(editor)
    studio.set_steps(pattern.id, "kick", [0, 4, 8], True)
    widget._clear()
    assert pattern.hits == []


def test_delete_removes_it_from_the_picker(editor):
    widget, studio, pattern = with_pattern(editor)
    widget._delete()
    assert studio.project.patterns == []
    assert widget.picker.count() == 0


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
def test_recording_with_no_beat_track_makes_one(editor):
    widget, studio = editor
    asked = []
    widget.recordRequested.connect(asked.append)
    widget._record()
    beats = [t for t in studio.project.tracks if t.kind == "beat"]
    assert len(beats) == 1 and asked == [beats[0].id]


def test_recording_reuses_the_beat_track_that_exists(editor):
    widget, studio = editor
    track = studio.add_beat_track()
    asked = []
    widget.recordRequested.connect(asked.append)
    widget._record()
    assert asked == [track.id]
    assert sum(t.kind == "beat" for t in studio.project.tracks) == 1


# --------------------------------------------------------------------------
def test_it_paints_empty_full_and_mid_drag(editor, qt_app):
    from PySide6.QtGui import QPixmap

    widget, studio = editor
    pixmap = QPixmap(widget.size())
    widget.render(pixmap)                                  # no pattern at all

    widget, studio, pattern = with_pattern(editor, bars=2)
    studio.set_pattern_grid(pattern.id, swing=0.3, strength=0.6)
    studio.set_steps(pattern.id, "kick", [0, 8, 16, 24], True)
    studio.set_steps(pattern.id, "open_hat", [14, 30], True)
    widget.grid.recompute_size()
    widget.render(pixmap)

    x, y = centre(widget.grid, "snare", 4)
    send(widget.grid, QEvent.Type.MouseButtonPress, x, y)
    widget.grid.render(QPixmap(widget.grid.size()))        # mid-drag preview
    send(widget.grid, QEvent.Type.MouseButtonRelease, x, y)
    assert not pixmap.isNull()
