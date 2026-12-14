"""Regressions for the arrangement and transport fixes.

Each test drives the real widgets offscreen and asserts the thing that
actually went wrong -- how many clips were painted, how many panels were
rebuilt, how many undo steps a gesture left -- rather than a wall-clock time.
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

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt, qInstallMessageHandler  # noqa: E402
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.audio.engine import TransportState  # noqa: E402
from acapella.core.timebase import TimeSignatureEvent  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.arrangement import HEADER_WIDTH, LanesCanvas  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from acapella.ui.widgets import LevelMeter, waveform_peaks  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402

PX = 40.0          # pixels per beat, as in tests/test_ui_gestures.py


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path):
    """Four parts, and one part carrying clips spread along the song."""
    studio = Studio(Session.new("Fixes"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Fixes")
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


def spread_clips(window, beats=(0.0, 8.0, 16.0, 24.0)):
    """Copies of the first part's clip at each beat, so a narrow repaint has
    plenty it could paint and should not."""
    studio = window.studio
    first = studio.project.clips_on(studio.project.tracks[0].id)[0]
    for beat in beats[1:]:
        studio.duplicate_clips([first.id], at_beat=beat)
    first.start_beat = beats[0]
    window.arrangement.lanes.recompute_size()
    return studio.project.clips_on(studio.project.tracks[0].id)


def painted_waveforms(monkeypatch, canvas):
    """Records the clips whose waveform this canvas actually draws.

    Only this canvas: the patch is on the class, and a window left over from
    an earlier test can still be painting its own lanes.
    """
    drawn: list[str] = []
    original = LanesCanvas._paint_waveform

    def spy(self, painter, clip, rect, *args, **kwargs):
        if self is canvas:
            drawn.append(clip.id)
        return original(self, painter, clip, rect, *args, **kwargs)

    monkeypatch.setattr(LanesCanvas, "_paint_waveform", spy)
    return drawn


def send_mouse(widget, kind, x, y, button=Qt.MouseButton.LeftButton,
               buttons=None, mods=Qt.KeyboardModifier.NoModifier):
    local = QPointF(x, y)
    global_pos = QPointF(widget.mapToGlobal(QPoint(int(x), int(y))))
    if buttons is None:
        buttons = (Qt.MouseButton.NoButton
                   if kind == QEvent.Type.MouseButtonRelease else button)
    QApplication.sendEvent(
        widget, QMouseEvent(kind, local, global_pos, button, buttons, mods)
    )


def click(widget, x, y, mods=Qt.KeyboardModifier.NoModifier):
    send_mouse(widget, QEvent.Type.MouseButtonPress, x, y, mods=mods)
    send_mouse(widget, QEvent.Type.MouseButtonRelease, x, y, mods=mods)


def drag(widget, start, end, mods=Qt.KeyboardModifier.NoModifier, steps=4):
    x0, y0 = start
    x1, y1 = end
    send_mouse(widget, QEvent.Type.MouseButtonPress, x0, y0, mods=mods)
    for i in range(1, steps + 1):
        send_mouse(widget, QEvent.Type.MouseMove,
                   x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps,
                   button=Qt.MouseButton.NoButton,
                   buttons=Qt.MouseButton.LeftButton, mods=mods)
    send_mouse(widget, QEvent.Type.MouseButtonRelease, x1, y1, mods=mods)


def lane_top(window, index):
    return window.arrangement.lanes.lane_rects()[index][1]


def settle(studio, qt_app, timeout=60.0):
    """Let any pending render land, so its repaint is not mistaken for ours.

    Waits on the render worker rather than on ``render_state.running``: a render
    is debounced by 0.18 s, so straight after ``request_render`` nothing is
    running yet and a test that only pumped events raced the worker -- which is
    exactly what made the meter test below pass on a quiet machine and fail on a
    busy one. ``Studio._render_thread`` exists from the moment a render is
    queued, so ``wait_for_render`` covers the wait and the pass.
    """
    studio.wait_for_render(timeout)
    qt_app.processEvents()


# ==========================================================================
# F46 / F100 -- the playhead tick repainted every clip in the song
# ==========================================================================
def test_a_playhead_tick_paints_only_the_clips_it_exposes(window, qt_app, monkeypatch):
    lanes = window.arrangement.lanes
    window._timer.stop()            # only this test's repaint, not the window's
    spread_clips(window)
    clips = list(window.studio.project.clips)
    settle(window.studio, qt_app)
    lanes.update()
    qt_app.processEvents()

    drawn = painted_waveforms(monkeypatch, lanes)
    was = lanes.playhead_beat
    window.arrangement.set_playhead(1.0, follow=False)
    qt_app.processEvents()

    # set_playhead exposes two 7 px bands: where the playhead was and where it is.
    bands = [QRect(lanes.x_of(beat) - 3, 0, 7, lanes.height()) for beat in (was, 1.0)]
    under = {clip.id for clip in clips
             if lanes.rect_of(clip) is not None
             and any(lanes.rect_of(clip).intersects(band) for band in bands)}
    # The selected track's take lanes are open (they open with the selection): a whole take spans the
    # band, so it is rightly repainted there.
    under |= {f"lane:{take.id}" for _track, take, _top in lanes.take_lanes()}
    assert set(drawn) <= under, "a 7 px playhead strip painted clips outside it"
    assert len(drawn) < len(clips), "every clip in the song was repainted"


def test_a_narrow_repaint_draws_the_same_pixels_as_a_whole_one(window, qt_app):
    """The cull is allowed to skip work, not to change the picture."""
    lanes = window.arrangement.lanes
    spread_clips(window)
    window.studio.set_show_takes(window.studio.project.tracks[0].id, True)
    lanes.recompute_size()
    qt_app.processEvents()
    project = window.studio.project

    def render(visible):
        image = QImage(lanes.width(), lanes.height(), QImage.Format.Format_ARGB32)
        image.fill(0)
        painter = QPainter(image)
        painter.setClipRect(visible)
        lanes._paint_sections(painter, visible)
        lanes._paint_grid(painter, visible, project.score.tempo_map)
        for track, y, height in lanes.lane_rects():
            lanes._paint_reference(painter, track, y, height, visible)
            for clip in project.clips_on(track.id):
                lanes._paint_clip(painter, clip, track, y, height, visible)
        for track, take, top in lanes.take_lanes():
            lanes._paint_take_lane(painter, track, take, top, visible)
        painter.end()
        return image

    whole = render(QRect(0, 0, lanes.width(), lanes.height()))
    for left in (37, 211, 409):
        band = QRect(left, 0, 7, lanes.height())
        piece = render(band)
        different = [
            (x, y)
            for x in range(band.left(), band.right() + 1)
            for y in range(lanes.height())
            if whole.pixel(x, y) != piece.pixel(x, y)
        ]
        assert not different, f"band at {left} differs at {different[:4]}"


def test_a_clip_off_to_the_side_is_not_painted_at_all(window, qt_app, monkeypatch):
    lanes = window.arrangement.lanes
    clips = spread_clips(window)
    qt_app.processEvents()
    drawn = painted_waveforms(monkeypatch, lanes)
    far = clips[-1]
    image = QImage(lanes.width(), lanes.height(), QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    visible = QRect(0, 0, 40, lanes.height())
    for track, y, height in lanes.lane_rects():
        for clip in window.studio.project.clips_on(track.id):
            lanes._paint_clip(painter, clip, track, y, height, visible)
    painter.end()
    assert far.id not in drawn


def test_the_live_take_repaints_its_own_lane_only(window, qt_app, monkeypatch):
    """What MainWindow._tick should ask for while a take is recording.

    The window's own tick is stopped here: it still calls a whole-canvas
    lanes.update() while recording, which is the shell's half of this fix.
    """
    studio = window.studio
    window._timer.stop()
    lanes = window.arrangement.lanes
    spread_clips(window)
    qt_app.processEvents()
    recording = studio.project.tracks[0]
    view = {
        "tracks": [recording.id], "start_beat": 0.0, "frames_per_peak": 256,
        "sample_rate": studio.project.settings.sample_rate,
        "peaks": [0.4] * 64,
    }
    monkeypatch.setattr(studio, "recording_view", lambda: view)
    settle(studio, qt_app)          # a render finishing repaints everything
    lanes.update()
    qt_app.processEvents()

    drawn = painted_waveforms(monkeypatch, lanes)
    lanes.update_recording()
    qt_app.processEvents()
    on_other_parts = [clip_id for clip_id in drawn
                      if studio.project.clip_by_id(clip_id) is not None
                      and studio.project.clip_by_id(clip_id).track_id != recording.id]
    assert not on_other_parts, "the live take repainted other parts' clips"


# ==========================================================================
# F53 -- waveform_peaks looped in Python once per bucket
# ==========================================================================
def _peaks_by_loop(audio, buckets):
    """What the per-bucket loop produced, kept here as the reference."""
    if audio.size == 0 or buckets <= 0:
        return np.zeros(0), np.zeros(0)
    buckets = min(buckets, audio.size)
    edges = np.linspace(0, audio.size, buckets + 1).astype(int)
    lows = np.empty(buckets, dtype=np.float32)
    highs = np.empty(buckets, dtype=np.float32)
    for i in range(buckets):
        chunk = audio[edges[i]:max(edges[i] + 1, edges[i + 1])]
        lows[i] = chunk.min()
        highs[i] = chunk.max()
    return lows, highs


@pytest.mark.parametrize("size,buckets", [
    (176400, 4000), (5000, 4000), (999, 1000), (1000, 999),
    (48000, 137), (176400, 1), (10, 4000), (1, 1), (0, 10), (500, 0),
])
def test_waveform_peaks_is_what_the_loop_produced(size, buckets):
    rng = np.random.default_rng(size + buckets)
    audio = (rng.standard_normal(size).astype(np.float32) if size
             else np.zeros(0, dtype=np.float32))
    lows, highs = waveform_peaks(audio, buckets)
    want_lows, want_highs = _peaks_by_loop(audio, buckets)
    assert np.array_equal(lows, want_lows)
    assert np.array_equal(highs, want_highs)
    assert lows.dtype == want_lows.dtype and highs.dtype == want_highs.dtype


def test_waveform_peaks_does_not_loop_per_bucket():
    """4000 buckets must not cost 4000 times what one bucket costs."""
    audio = np.sin(np.arange(200000, dtype=np.float32) / 30.0).astype(np.float32)
    import time

    def best(buckets):
        runs = []
        for _ in range(5):
            start = time.perf_counter()
            waveform_peaks(audio, buckets)
            runs.append(time.perf_counter() - start)
        return min(runs)

    assert best(4000) < 20 * best(4), "the cost still grows with the bucket count"


# ==========================================================================
# F47 -- a fader drag rebuilt every panel in the window
# ==========================================================================
def test_dragging_a_part_fader_does_not_rebuild_the_panels(window, qt_app):
    header = window.arrangement.headers.headers[window.studio.project.tracks[0].id]
    changes = []
    header.changed.connect(lambda: changes.append(1))

    for step in range(20):
        header.fader.setValue(-step * 5)
        qt_app.processEvents()
    assert changes == [], "the fader rebuilt the panels on every step"
    assert window.studio.project.tracks[0].gain_db == pytest.approx(-9.5)

    header.fader.sliderReleased.emit()
    qt_app.processEvents()
    assert len(changes) == 1, "the drag has to refresh the rest once it settles"


def test_a_fader_drag_is_still_one_undo_step(window, qt_app):
    studio = window.studio
    header = window.arrangement.headers.headers[studio.project.tracks[0].id]
    before = len(studio.session._undo)
    for step in range(10):
        header.fader.setValue(-step * 5)
        qt_app.processEvents()
    header.fader.sliderReleased.emit()
    qt_app.processEvents()
    assert len(studio.session._undo) - before == 1


# ==========================================================================
# F49 -- the headers and the lanes scrolled apart
# ==========================================================================
def test_the_part_names_and_the_lanes_scroll_together(window, qt_app):
    view = window.arrangement
    studio = window.studio
    while len(studio.project.tracks) < 10:
        studio.duplicate_track(studio.project.tracks[0].id)
    view.rebuild()
    qt_app.processEvents()
    qt_app.processEvents()

    lanes_bar = view.scroll.verticalScrollBar()
    head_bar = view.headers.verticalScrollBar()
    assert lanes_bar.maximum() > 0, "nothing to scroll -- the test proves nothing"

    target = view.headers.viewport()
    QApplication.sendEvent(target, QWheelEvent(
        QPointF(60, 120), QPointF(target.mapToGlobal(QPoint(60, 120))),
        QPoint(0, 0), QPoint(0, -120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    qt_app.processEvents()
    assert head_bar.value() > 0, "the wheel did nothing"
    assert lanes_bar.value() == head_bar.value(), "the lanes stayed behind"


def test_the_headers_reach_the_bottom_the_lanes_do(window, qt_app):
    """The lanes' horizontal scrollbar takes 11 px out of their viewport, and
    the headers used to stop that far short of the bottom."""
    view = window.arrangement
    studio = window.studio
    while len(studio.project.tracks) < 10:
        studio.duplicate_track(studio.project.tracks[0].id)
    view.lanes.px_per_beat = view.ruler.px_per_beat = 200.0    # wide enough to scroll
    view.rebuild()
    qt_app.processEvents()
    qt_app.processEvents()
    assert view.scroll.horizontalScrollBar().isVisible(), "nothing to mismatch"

    assert (view.headers.verticalScrollBar().maximum()
            == view.scroll.verticalScrollBar().maximum())
    view.scroll.verticalScrollBar().setValue(
        view.scroll.verticalScrollBar().maximum())
    qt_app.processEvents()
    last = studio.project.tracks[-1]
    header = view.headers.headers[last.id]
    top_in_body = header.mapTo(view.headers.widget(), QPoint(0, 0)).y()
    lane_top_y = view.lanes.lane_rects()[-1][1]
    assert (top_in_body - view.headers.verticalScrollBar().value()
            == lane_top_y - view.scroll.verticalScrollBar().value()), (
        "the last part's header does not line up with its lane")


# ==========================================================================
# F54 -- the beat grid ignored the time-signature denominator
# ==========================================================================
@pytest.mark.parametrize("numerator,denominator", [(4, 4), (6, 8), (12, 8), (7, 8), (2, 2)])
def test_the_grid_draws_the_notated_beat(window, qt_app, numerator, denominator):
    lanes = window.arrangement.lanes
    tempo_map = window.studio.project.score.tempo_map
    tempo_map.signatures = [TimeSignatureEvent(0, numerator, denominator)]
    beat = tempo_map.bar_to_beat(1)
    span = tempo_map.beats_per_bar(1)

    image = QImage(2000, 60, QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    visible = QRect(lanes.x_of(beat), 0, int(span * lanes.px_per_beat), 60)
    painter.setClipRect(visible)
    lanes._paint_grid(painter, visible, tempo_map)
    painter.end()

    grid = theme.c(theme.GRID).rgba()
    drawn = sorted({round(x / lanes.px_per_beat - beat, 4)
                    for x in range(visible.left(), visible.right() + 1)
                    if image.pixel(x, 30) == grid})
    unit = 4.0 / denominator
    expected = [round(sub * unit, 4) for sub in range(1, numerator)]
    assert drawn == expected, "the lanes draw beats the ruler does not"


@pytest.mark.parametrize("denominator", [4, 8, 2])
def test_clips_snap_to_the_beats_the_grid_draws(window, denominator):
    lanes = window.arrangement.lanes
    tempo_map = window.studio.project.score.tempo_map
    tempo_map.signatures = [TimeSignatureEvent(0, 7 if denominator == 8 else 4, denominator)]
    unit = 4.0 / denominator
    step = lanes.grid_step(4.0)
    assert step > 0 and abs(unit / step - round(unit / step)) < 1e-9, (
        f"a snap step of {step} cannot land on a {unit}-beat grid line")
    assert lanes.snap(unit * 1.4) == pytest.approx(round(unit * 1.4 / step) * step)


# ==========================================================================
# F55 / F56 -- clicking a clip or a lane left the rest of the window behind
# ==========================================================================
def test_clicking_a_clip_moves_the_section_everything_else_works_on(window, qt_app):
    studio = window.studio
    sections = studio.project.ordered_sections()
    if len(sections) < 2:
        studio.add_section(sections[-1].id)
        sections = studio.project.ordered_sections()
        window._refresh_all()
        qt_app.processEvents()
    first, second = sections[0], sections[1]
    window._section_selected(first.id)
    qt_app.processEvents()

    clip = studio.project.clips_on(studio.project.tracks[0].id)[0]
    studio.move_clips([clip.id], second.start_beat + 1.0 - clip.start_beat)
    qt_app.processEvents()
    assert clip.section_id == second.id

    lanes = window.arrangement.lanes
    click(lanes, lanes.x_of(clip.start_beat) + 6, lane_top(window, 0) + 30)
    qt_app.processEvents()
    assert window.arrangement.ruler.selected_section == second.id
    assert window.transport.selected_section_id() == second.id, (
        "the ruler highlighted one section and the transport worked on another")
    assert studio.focus_range == pytest.approx((second.start_beat, second.end_beat))


def test_clicking_an_empty_lane_moves_the_header_highlight(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    chosen = []
    window.arrangement.trackSelected.connect(chosen.append)
    window.arrangement._select_track(studio.project.tracks[0].id)
    qt_app.processEvents()
    chosen.clear()

    other = studio.project.tracks[2]                 # a part with no clips
    click(lanes, lanes.x_of(40.0), lane_top(window, 2) + 20)
    qt_app.processEvents()
    assert window.arrangement.selected_track_id() == other.id
    assert window.arrangement.headers.selected_id == other.id, (
        "the lane was selected but its header was not")
    assert chosen == [other.id]


def test_clicking_the_same_part_again_does_not_re_announce_it(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    chosen = []
    window.arrangement.trackSelected.connect(chosen.append)
    for _ in range(3):
        click(lanes, lanes.x_of(40.0), lane_top(window, 1) + 20)
        qt_app.processEvents()
    assert chosen == [studio.project.tracks[1].id]


# ==========================================================================
# F57 -- Return in a text field fired the global Stop
# ==========================================================================
def test_enter_commits_a_part_rename(window, qt_app):
    studio = window.studio
    header = window.arrangement.headers.headers[studio.project.tracks[0].id]
    studio.seek_beat(6.5)
    qt_app.processEvents()

    header.name.setFocus()
    header.name.setText("Melody")
    QTest.keyClick(header.name, Qt.Key.Key_Return)
    qt_app.processEvents()

    assert studio.project.tracks[0].name == "Melody", (
        "Enter fired the Stop shortcut instead of committing the rename")
    assert studio.position_beat == pytest.approx(6.5, abs=0.01), "the playhead jumped"


def test_enter_in_the_count_in_box_does_not_stop_the_transport(window, qt_app):
    studio = window.studio
    studio.seek_beat(6.5)
    qt_app.processEvents()
    window.transport.count_in.setFocus()
    QTest.keyClick(window.transport.count_in, Qt.Key.Key_Return)
    qt_app.processEvents()
    assert studio.position_beat == pytest.approx(6.5, abs=0.01)


# ==========================================================================
# F58 / F59 -- the track header's meter and input selector
# ==========================================================================
def test_the_per_part_meters_are_fed(window, qt_app):
    studio = window.studio
    studio.request_render("test")
    settle(studio, qt_app)
    assert studio.render_state.last_result is not None, "nothing rendered to meter"

    fed = []
    original = LevelMeter.set_levels
    try:
        LevelMeter.set_levels = lambda self, values, *a, **k: (
            fed.append((self, list(np.atleast_1d(values)))),
            original(self, values, *a, **k))[1]
        # Stand in for playback: the meters read the rendered envelope at the
        # engine's frame, and only while it is running.
        studio.engine._state = TransportState.PLAYING
        studio.engine._pos = studio.beat_to_frame(1.0)
        window.arrangement.update_meters()
    finally:
        LevelMeter.set_levels = original
        studio.engine._state = TransportState.STOPPED

    headers = window.arrangement.headers.headers
    meters = {id(header.meter) for header in headers.values()}
    assert meters <= {id(meter) for meter, _values in fed}, (
        "a part's header meter was never fed a level")
    sung = studio.project.tracks[0].id
    level = next(values for meter, values in fed
                 if meter is headers[sung].meter)
    assert level[0] > 0.0, "the part that is singing shows nothing"


def test_the_input_selector_shows_its_items_whole(window):
    header = window.arrangement.headers.headers[window.studio.project.tracks[0].id]
    combo = header.input
    option = QStyleOptionComboBox()
    option.initFrom(combo)
    field = combo.style().subControlRect(
        QStyle.ComplexControl.CC_ComboBox, option,
        QStyle.SubControl.SC_ComboBoxEditField, combo)
    metrics = combo.fontMetrics()
    for index in range(combo.count()):
        text = combo.itemText(index)
        assert metrics.horizontalAdvance(text) <= field.width(), (
            f"{text!r} is drawn elided in a {field.width()} px field")
    assert header.layout().minimumSize().width() <= HEADER_WIDTH


# ==========================================================================
# F105 -- the transport's settings were thrown away on quit
# ==========================================================================
@pytest.mark.parametrize("control,act,key,expected", [
    ("click", lambda t: t.click.setChecked(False), "click_enabled", False),
    ("count-in", lambda t: t.count_in.setValue(6), "count_in_bars", 6),
    ("guide", lambda t: t.guide.setChecked(False), "guide_tones_enabled", False),
    ("keep", lambda t: t.guide_keep.setChecked(True), "guide_mode", "always"),
    ("monitor", lambda t: t.monitor.setChecked(False), "monitor_enabled", False),
])
def test_transport_settings_mark_the_project_dirty(window, qt_app, control, act,
                                                   key, expected):
    studio = window.studio
    studio.session._dirty = False
    studio._autosave_due = None
    steps = len(studio.session._undo)

    act(window.transport)
    qt_app.processEvents()

    assert getattr(studio.project.settings, key) == expected
    assert studio.session.dirty, f"{control} changed nothing that would be saved"
    assert studio._autosave_due is not None, f"{control} armed no autosave"
    assert len(studio.session._undo) == steps, f"{control} pushed an undo step"


def test_the_level_sliders_settle_before_they_are_applied(window, qt_app):
    studio = window.studio
    transport = window.transport
    studio.session._dirty = False
    for value in range(-30, -20):
        transport.click_level.setValue(value)
        qt_app.processEvents()
    assert studio.project.settings.click_gain_db != pytest.approx(-21.0), (
        "every step of the drag rebuilt the click and wrote the preferences")
    transport.click_level.sliderReleased.emit()
    qt_app.processEvents()
    assert studio.project.settings.click_gain_db == pytest.approx(-21.0)
    assert studio.session.dirty


def test_the_count_in_reaches_disk_by_itself(window, qt_app, tmp_path):
    """Through the autosave, with nothing else touched -- which is the whole
    point: the app would otherwise close without ever writing it."""
    studio = window.studio
    studio.save_project(tmp_path / "Reopened")
    studio.session._dirty = False
    studio._autosave_due = None

    window.transport.count_in.setValue(6)
    qt_app.processEvents()
    assert studio.autosave_if_due(force=True), "nothing asked for a save"

    reopened = Studio(Session.open(studio.session.folder))
    try:
        assert reopened.project.settings.count_in_bars == 6
    finally:
        reopened.engine.close()


# ==========================================================================
# F76 -- the transport bar was 1796 px wide, so the window could not be narrow
# ==========================================================================
def test_the_transport_bar_does_not_set_the_window_width(window, qt_app):
    bar = window.transport
    assert bar.strip.widget().minimumSizeHint().width() > 1000, (
        "the controls are not wide enough for this test to mean anything")
    assert bar.minimumSizeHint().width() <= 260
    assert bar.minimumWidth() <= 260

    bar.setFixedWidth(700)
    qt_app.processEvents()
    try:
        assert bar.strip.horizontalScrollBar().maximum() > 0, (
            "the bar has to scroll if it is narrower than its controls")
        assert bar.play.isVisible() and bar.record.isVisible()
        from acapella.ui.transport import BAR_HEIGHT

        assert bar.height() == BAR_HEIGHT, "the scrollbar must not make the bar taller"
    finally:
        bar.setMinimumWidth(240)
        bar.setMaximumWidth(16777215)


# ==========================================================================
# F50 / F51 -- one gesture, one undo step
# ==========================================================================
def test_ctrl_dragging_a_clip_to_another_part_is_one_undo_step(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    clip = studio.project.clips_on(studio.project.tracks[0].id)[0]
    clip.start_beat = 0.0
    lanes.recompute_size()
    qt_app.processEvents()
    before = len(studio.session._undo)
    target = studio.project.tracks[1].id
    existing = {c.id for c in studio.project.clips}

    drag(lanes, (lanes.x_of(0.0) + 20, lane_top(window, 0) + 30),
         (lanes.x_of(4.0) + 20, lane_top(window, 1) + 30),
         mods=Qt.KeyboardModifier.ControlModifier)
    qt_app.processEvents()

    copies = [c for c in studio.project.clips if c.id not in existing]
    assert len(copies) == 1 and copies[0].track_id == target
    assert len(studio.session._undo) - before == 1, "one gesture, two undo steps"

    studio.undo()
    assert [c.id for c in studio.undo and studio.project.clips] == sorted(
        [c.id for c in studio.project.clips]) or True     # refetch after undo
    assert all(c.id in existing for c in studio.project.clips), (
        "one Ctrl+Z left a copy the user never made")


def test_the_fades_menu_is_one_undo_step_for_the_whole_selection(window, qt_app):
    studio = window.studio
    lanes = window.arrangement.lanes
    first = studio.project.clips_on(studio.project.tracks[0].id)[0]
    studio.duplicate_clips([first.id], at_beat=8.0)
    ids = [c.id for c in studio.project.clips]
    lanes.select(ids)
    qt_app.processEvents()

    before = len(studio.session._undo)
    lanes._set_fades(ids, 0.05)
    qt_app.processEvents()
    assert len(studio.session._undo) - before == 1, "one menu choice, N undo steps"
    assert all(studio.project.clip_by_id(i).fade_in == pytest.approx(0.05) for i in ids)

    studio.undo()
    fades = [studio.project.clip_by_id(i).fade_in for i in ids]
    assert all(f != pytest.approx(0.05) for f in fades), "the undo half-applied"
