"""Dragging the EQ.

The gesture worth guarding is the region sweep: drag across a stretch of the
spectrum and the band that lands there should be centred on it, with a Q that
follows how wide the sweep was. Everything else in an EQ is a number you could
type; that one is the reason for having a display at all.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import FxSlot  # noqa: E402
from acapella.fx import builtins as bi  # noqa: E402
from acapella.fx import eq  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.eq_editor import EqEditor  # noqa: E402

SR = 48000


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def editor(qt_app):
    spec = bi.get("eq")
    slot = FxSlot(kind="builtin", name="eq", params=spec.defaults())
    widget = EqEditor(slot, SR)
    widget.resize(600, 200)
    return widget


def send(widget, kind, x, y, button=Qt.MouseButton.LeftButton, buttons=None):
    if buttons is None:
        buttons = (
            Qt.MouseButton.NoButton
            if kind == QEvent.Type.MouseButtonRelease else button
        )
    event = QMouseEvent(
        kind, QPointF(x, y),
        QPointF(widget.mapToGlobal(QPoint(int(x), int(y)))),
        button, buttons, Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, event)


def sweep(widget, x0, x1, y):
    send(widget, QEvent.Type.MouseButtonPress, x0, y)
    send(widget, QEvent.Type.MouseMove, (x0 + x1) / 2, y,
         button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton)
    send(widget, QEvent.Type.MouseMove, x1, y,
         button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton)
    send(widget, QEvent.Type.MouseButtonRelease, x1, y)


# --------------------------------------------------------------------------
# The axes
# --------------------------------------------------------------------------
def test_frequency_and_pixels_round_trip(editor):
    for freq in (50.0, 440.0, 3000.0, 15000.0):
        assert editor.freq_at(editor.x_of(freq)) == pytest.approx(freq, rel=0.02)


def test_an_octave_is_the_same_width_anywhere(editor):
    low = editor.x_of(400.0) - editor.x_of(200.0)
    high = editor.x_of(6400.0) - editor.x_of(3200.0)
    assert low == pytest.approx(high, rel=0.01)


def test_zero_db_is_the_middle(editor):
    assert editor.y_of(0.0) == pytest.approx(editor.height() / 2.0)
    assert editor.db_at(editor.y_of(6.0)) == pytest.approx(6.0, abs=0.01)


# --------------------------------------------------------------------------
# Sweeping out a region
# --------------------------------------------------------------------------
# Note on reading results back: `editor.bands()[editor.apply_region(...)]` looks
# fine and is wrong. Python evaluates `editor.bands()` *before* the index
# expression, so it reads the band list from before the sweep and reports the
# defaults. Call the sweep first, then read. Two tests here failed on exactly
# that and sent me looking for a bug in the EQ that was never there.
def test_sweeping_a_region_puts_a_band_in_it(editor):
    index = editor.apply_region(800.0, 1600.0, 6.0)
    band = editor.bands()[index]
    assert band.kind == eq.PEAK
    assert 800.0 <= band.freq <= 1600.0
    assert band.gain_db == pytest.approx(6.0, abs=0.01)


def test_a_narrow_sweep_gives_a_narrow_band(editor):
    narrow = editor.apply_region(980.0, 1020.0, 6.0)
    tight = editor.bands()[narrow].q
    wide = editor.apply_region(500.0, 2000.0, 6.0)
    broad = editor.bands()[wide].q
    assert tight > broad, "a narrow sweep should be the surgical one"


def test_a_sweep_can_duck_as_well_as_boost(editor):
    index = editor.apply_region(2000.0, 4000.0, -9.0)
    assert editor.bands()[index].gain_db == pytest.approx(-9.0, abs=0.01)


def test_the_swept_region_is_what_the_curve_does(editor):
    """The promise of the whole feature: ask for less there, get less there."""
    editor.apply_region(2000.0, 4000.0, -12.0)
    centre = float(np.sqrt(2000.0 * 4000.0))
    at_centre = eq.response_db(editor.slot.params, [centre], SR)[0]
    far_below = eq.response_db(editor.slot.params, [120.0], SR)[0]
    assert at_centre < -6.0
    assert abs(far_below) < 1.0


def test_sweeping_twice_uses_two_bands(editor):
    first = editor.apply_region(300.0, 500.0, 4.0)
    second = editor.apply_region(4000.0, 6000.0, -4.0)
    assert first != second, "a spare band should be used before reusing one"


def test_with_no_spare_bands_the_nearest_is_reused(editor):
    for i in range(eq.BANDS):
        editor.slot.params[eq.key_for(i, "gain")] = 3.0
    used = editor.apply_region(1900.0, 2100.0, -6.0)
    reread = editor.bands()
    assert reread[used].gain_db == pytest.approx(-6.0, abs=0.01)
    assert eq.DEFAULT_FREQS[used] == pytest.approx(2000.0), "the nearest band"


def test_a_sweep_announces_the_change(editor):
    seen = []
    editor.changed.connect(lambda: seen.append(1))
    editor.apply_region(700.0, 900.0, 5.0)
    assert seen, "the rack has to know to re-render"


def test_a_click_on_empty_space_is_not_a_sweep(editor):
    before = dict(editor.slot.params)
    sweep(editor, 300, 303, 60)                # shorter than SWEEP_MIN
    assert editor.slot.params == before
    assert editor.selected == -1


def test_a_real_drag_across_the_display_creates_a_band(editor):
    before = dict(editor.slot.params)
    sweep(editor, 120, 320, 40)
    assert editor.slot.params != before
    assert editor.selected >= 0


# --------------------------------------------------------------------------
# Handles
# --------------------------------------------------------------------------
def test_dragging_a_handle_moves_its_band(editor):
    band = editor.bands()[2]
    x, y = editor.x_of(band.freq), editor.y_of(0.0)

    send(editor, QEvent.Type.MouseButtonPress, x, y)
    send(editor, QEvent.Type.MouseMove, x + 60, y - 30,
         button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton)
    send(editor, QEvent.Type.MouseButtonRelease, x + 60, y - 30)

    moved = editor.bands()[2]
    assert moved.freq > band.freq, "dragging right raises the frequency"
    assert moved.gain_db > 0.0, "dragging up boosts"


def test_a_pass_filter_handle_ignores_vertical_dragging(editor):
    """A high-pass has no gain; dragging it up must not invent one."""
    editor.slot.params[eq.key_for(0, "type")] = eq.HIGH_PASS
    band = editor.bands()[0]
    x, y = editor.x_of(band.freq), editor.y_of(0.0)

    send(editor, QEvent.Type.MouseButtonPress, x, y)
    send(editor, QEvent.Type.MouseMove, x, y - 50,
         button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton)
    send(editor, QEvent.Type.MouseButtonRelease, x, y - 50)

    assert editor.bands()[0].gain_db == pytest.approx(0.0)


def test_right_clicking_a_handle_switches_the_band_off(editor):
    band = editor.bands()[1]
    send(editor, QEvent.Type.MouseButtonPress,
         editor.x_of(band.freq), editor.y_of(0.0),
         button=Qt.MouseButton.RightButton)
    assert editor.bands()[1].kind == eq.OFF


def test_an_off_band_cannot_be_grabbed(editor):
    editor.slot.params[eq.key_for(1, "type")] = eq.OFF
    band = eq.bands_from(editor.slot.params)[1]
    assert editor._handle_at(QPoint(int(editor.x_of(band.freq)),
                                    int(editor.y_of(0.0)))) != 1


def test_a_band_stays_inside_its_limits(editor):
    index = editor.apply_region(10.0, 30000.0, 99.0)
    band = editor.bands()[index]
    assert eq.FREQ_MIN <= band.freq <= eq.FREQ_MAX
    assert eq.GAIN_MIN <= band.gain_db <= eq.GAIN_MAX
    assert eq.Q_MIN <= band.q <= eq.Q_MAX


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def test_it_paints_flat_and_shaped(editor, qt_app):
    from PySide6.QtGui import QPixmap

    for setup in (lambda: None, lambda: editor.apply_region(900.0, 1800.0, 8.0)):
        setup()
        pixmap = QPixmap(editor.size())
        editor.render(pixmap)
        assert not pixmap.isNull()


def test_it_draws_at_the_songs_sample_rate(qt_app):
    """The curve is only the audio if it is computed at the right rate."""
    spec = bi.get("eq")
    slot = FxSlot(kind="builtin", name="eq", params=spec.defaults())
    assert EqEditor(slot, 192000).sample_rate == 192000
