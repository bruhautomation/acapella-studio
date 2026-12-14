"""The Beats view: tightening a beatbox take that stays a recording.

Driven with real mouse events. What matters most is that the marks sit on the
sound they came from, that a drag moves the audio and not a symbol, and that
the way out to sliced beatboxing is one button.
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
from PySide6.QtGui import QMouseEvent, QPixmap, QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.dsp import beatbox  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.beats_view import BeatsView  # noqa: E402
from acapella.ui.pitch_editor import PitchEditor  # noqa: E402
from tests.test_beat_studio import beatboxed, record_into  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402
from tests.test_sampler import GROOVE, SR  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def recorded(qt_app, tmp_path):
    studio = make(tmp_path)
    studio.project.settings.sample_rate = SR
    track = studio.add_beat_track()
    record_into(studio, track, beatboxed(studio, GROOVE))
    yield studio, studio.project.clips[-1]
    studio.engine.close()


@pytest.fixture
def view(recorded, qt_app):
    studio, clip = recorded
    widget = BeatsView(studio)
    widget.listen = lambda: False
    widget.resize(1000, 340)
    widget.load(clip.id)
    qt_app.processEvents()
    widget.canvas.resize(1000, 260)
    return widget, studio, clip


def send(widget, kind, x, y, button=Qt.MouseButton.LeftButton):
    buttons = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    if kind == QEvent.Type.MouseMove:
        button = Qt.MouseButton.NoButton
    QApplication.sendEvent(widget, QMouseEvent(
        kind, QPointF(x, y), QPointF(widget.mapToGlobal(QPoint(int(x), int(y)))),
        button, buttons, Qt.KeyboardModifier.NoModifier,
    ))


def middle(widget) -> float:
    return widget.canvas.height() / 2.0


# --------------------------------------------------------------------------
def test_every_mark_sits_on_its_sound_in_the_recording(view):
    widget, studio, clip = view
    onsets = beatbox.find_onsets(studio.renderer.clip_source(clip), SR)
    assert widget.rows
    for row in widget.rows:
        assert min(abs(row["performed"] - o) for o in onsets) < 0.002


def test_dragging_a_hit_moves_the_recording(view):
    widget, studio, clip = view
    row = widget.rows[1]
    x, y = widget.canvas.x_of(row["sounds_at"]), middle(widget)
    depth = len(studio.session._undo)

    send(widget.canvas, QEvent.Type.MouseButtonPress, x, y)
    send(widget.canvas, QEvent.Type.MouseMove, x + 20, y)
    send(widget.canvas, QEvent.Type.MouseMove, x + 45, y)
    send(widget.canvas, QEvent.Type.MouseButtonRelease, x + 45, y)

    edits = studio.project.clip_by_id(clip.id).beat_edits
    assert row["key"] in edits and edits[row["key"]].time > 0
    assert len(studio.session._undo) == depth + 1, "one drag, one undo step"


def test_dragging_up_and_down_sets_that_hits_level(view):
    widget, studio, clip = view
    row = widget.rows[2]
    x, y = widget.canvas.x_of(row["sounds_at"]), middle(widget)

    send(widget.canvas, QEvent.Type.MouseButtonPress, x, y)
    send(widget.canvas, QEvent.Type.MouseMove, x, y + 40)
    send(widget.canvas, QEvent.Type.MouseButtonRelease, x, y + 40)

    edit = studio.project.clip_by_id(clip.id).beat_edits.get(row["key"])
    assert edit is not None and edit.gain_db < -3.0
    assert edit.time == 0.0, "a level change does not nudge it in time"


def test_a_click_on_a_hit_changes_nothing(view):
    widget, studio, _clip = view
    row = widget.rows[0]
    x, y = widget.canvas.x_of(row["sounds_at"]), middle(widget)
    depth = len(studio.session._undo)
    send(widget.canvas, QEvent.Type.MouseButtonPress, x, y)
    send(widget.canvas, QEvent.Type.MouseButtonRelease, x, y)
    assert len(studio.session._undo) == depth


def test_right_click_silences_a_hit_and_puts_it_back(view):
    widget, studio, clip = view
    row = widget.rows[1]
    x, y = widget.canvas.x_of(row["sounds_at"]), middle(widget)

    send(widget.canvas, QEvent.Type.MouseButtonPress, x, y, Qt.MouseButton.RightButton)
    assert studio.project.clip_by_id(clip.id).beat_edits[row["key"]].mute
    send(widget.canvas, QEvent.Type.MouseButtonPress, x, y, Qt.MouseButton.RightButton)
    assert not studio.project.clip_by_id(clip.id).beat_edits


def test_the_tighten_slider_quantizes(view):
    widget, studio, clip = view
    widget.tighten.valueChanged.emit(100.0)
    # Tighten now settles like every other slider in the app, so the value
    # lands when the hand stops rather than on every notch of the drag.
    widget._flush_grid()
    assert studio.project.clip_by_id(clip.id).beat_quantize == pytest.approx(1.0)
    widget.reset_button.click()
    assert studio.project.clip_by_id(clip.id).beat_quantize == 0.0


def test_clicking_empty_space_seeks(view):
    widget, _studio, _clip = view
    heard = []
    widget.seekRequested.connect(heard.append)
    send(widget.canvas, QEvent.Type.MouseButtonPress, widget.canvas.width() - 4, 4)
    send(widget.canvas, QEvent.Type.MouseButtonRelease, widget.canvas.width() - 4, 4)
    assert heard and heard[0] > 0


def test_the_wheel_scrolls_and_ctrl_wheel_zooms(view):
    widget, _studio, _clip = view
    canvas = widget.canvas
    span = canvas.x1 - canvas.x0
    start = canvas.x0

    def wheel(modifier):
        QApplication.sendEvent(canvas, QWheelEvent(
            QPointF(500, 100), QPointF(500, 100), QPoint(0, 0), QPoint(0, -240),
            Qt.MouseButton.NoButton, modifier, Qt.ScrollPhase.NoScrollPhase, False,
        ))

    wheel(Qt.KeyboardModifier.NoModifier)
    assert canvas.x0 > start
    assert canvas.x1 - canvas.x0 == pytest.approx(span), "scrolling, not zooming"

    wheel(Qt.KeyboardModifier.ControlModifier)
    assert canvas.x1 - canvas.x0 > span
    widget.fit()
    assert canvas.x0 == 0.0


# --------------------------------------------------------------------------
# The two ways of beatboxing
# --------------------------------------------------------------------------
def test_slicing_hands_the_take_to_the_beat_box_tab(recorded, qt_app):
    studio, clip = recorded
    editor = PitchEditor(studio)
    editor.resize(1000, 480)
    editor.listen.setChecked(False)
    editor.load(clip.id)
    assert editor.view_mode == "beats", "a beat track opens on its beats"

    opened = []
    editor.openBeatBox.connect(opened.append)
    editor.beats.slice_button.click()

    assert studio.beats_for_clip(clip.id) is not None, "a pattern was made"
    pattern, _placement = studio.beats_for_clip(clip.id)
    assert pattern.sounds, "with the singer's own sounds as its kit"
    assert opened == [pattern.id]


def test_tightening_and_slicing_are_independent(recorded, qt_app):
    """Processed and sliced are two ways of using the same take, not a sequence."""
    studio, clip = recorded
    studio.set_beat_grid(clip.id, quantize=1.0)
    studio.convert_clip_to_beatbox(clip.id)
    assert studio.project.clip_by_id(clip.id).beat_quantize == pytest.approx(1.0)


def test_it_paints_in_every_state(view, qt_app):
    widget, studio, clip = view
    pixmap = QPixmap(widget.size())
    widget.render(pixmap)

    studio.set_beat_grid(clip.id, quantize=1.0)
    studio.silence_beat_hit(clip.id, widget.rows[0]["key"])
    widget.refresh()
    widget.render(pixmap)

    row = widget.rows[1]
    x, y = widget.canvas.x_of(row["sounds_at"]), middle(widget)
    send(widget.canvas, QEvent.Type.MouseButtonPress, x, y)
    send(widget.canvas, QEvent.Type.MouseMove, x + 30, y - 20)
    widget.canvas.render(QPixmap(widget.canvas.size()))        # mid-drag
    send(widget.canvas, QEvent.Type.MouseButtonRelease, x + 30, y - 20)

    empty = BeatsView(studio)
    empty.resize(400, 200)
    empty.render(QPixmap(empty.size()))
    assert not pixmap.isNull()
