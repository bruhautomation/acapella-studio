"""Practice shows what you sang where you sang it, and says plainly whether you are on pitch.

User: "It's really not clear how practicing works ... the practice mode should have a clear
indicator of when you're on pitch vs not in addition to the trace. Also, it seemed like maybe
what I was actually singing vs what it was showing was off. Make sure it's actually lined up
in all the places." And: "by default all notes should be shown in the piano roll when opening
a track."

What was off: every live pitch was pinned to the playhead at the moment the GUI read the
microphone. The singing in that audio was sung to music played a round trip earlier (the
latency a recorded take is trimmed by), it arrived a tick before it was read, and YIN's pitch
is of a whole 43 ms window -- so the trace ran late, to the right of the notes, and the score
judged the end of each note against the start of the next.
"""
from __future__ import annotations

import base64
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.practice import PracticeSession  # noqa: E402
from acapella.dsp.live_pitch import LivePitch  # noqa: E402

SR = 48000
LATENCY = 2400            # 50 ms round trip, a typical WASAPI figure


def voice(midi_at, frames: int, sr: int = SR) -> np.ndarray:
    """A sung line: ``midi_at(sample)`` gives the pitch (0: silence) at each sample, phase-continuous."""
    midi = np.array([midi_at(i) for i in range(0, frames, 48)], dtype=float)
    midi = np.repeat(midi, 48)[:frames]
    hz = np.where(midi > 0, 440.0 * 2 ** ((midi - 69) / 12.0), 0.0)
    phase = 2 * np.pi * np.cumsum(hz) / sr
    return np.where(midi > 0, 0.3 * np.sin(phase) + 0.08 * np.sin(2 * phase), 0.0).astype(np.float32)


@pytest.fixture
def practising(tmp_path):
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    for t in studio.project.tracks:
        t.armed = False
    alto = studio.project.tracks[1]
    alto.armed = True
    studio.audio.ready = True
    settings = studio.project.settings
    settings.latency_mode = "manual"
    settings.input_latency_samples, settings.output_latency_samples = LATENCY, 0
    settings.latency_samples_rate = settings.sample_rate
    yield studio, alto
    studio._listening = None
    studio.engine.close()


# --------------------------------------------------------------------------
# Timing: the trace is dated by when it was sung, not by the playhead
# --------------------------------------------------------------------------
def test_a_reading_is_dated_by_the_tap_less_the_round_trip_and_half_the_window(practising):
    studio, _alto = practising
    sr = int(studio.project.settings.sample_rate)
    studio.engine._pos = 10 * sr                     # the playhead has moved on since...
    studio.engine.tap_frame = 9 * sr                 # ...the newest microphone sample came in
    window = LivePitch(sr).window
    expected = studio.frame_to_beat(9 * sr - LATENCY - window // 2)
    assert studio.sung_beat(window) == pytest.approx(expected)
    assert studio.sung_beat(window) < studio.position_beat


def test_without_a_tap_time_the_playhead_stands_in(practising):
    studio, _alto = practising
    sr = int(studio.project.settings.sample_rate)
    studio.engine._pos = 4 * sr
    studio.engine.tap_frame = None
    assert studio.sung_beat(0) == pytest.approx(studio.frame_to_beat(4 * sr - LATENCY))


def test_just_after_a_loop_comes_round_the_singing_belongs_to_the_end_of_the_loop(practising):
    studio, _alto = practising
    sr = int(studio.project.settings.sample_rate)
    engine = studio.engine
    engine.set_loop(2 * sr, 6 * sr, True)
    engine.tap_frame = 2 * sr + 100                  # 100 samples into the loop's next pass
    beat = studio.sung_beat(0)
    assert beat == pytest.approx(studio.frame_to_beat(6 * sr + 100 - LATENCY))


def test_the_classic_engine_stamps_the_tap_with_the_block_it_came_with():
    from acapella.audio.engine import AudioEngine, TransportState

    engine = AudioEngine(SR, 256)
    engine._input_device = object()
    engine._in_channels = 1
    engine.input_tap = []
    engine._state = TransportState.PLAYING
    engine._pos = 1000
    engine._callback(np.zeros((256, 1), np.float32), np.zeros((256, 2), np.float32), 256, None, None)
    assert engine.input_tap and engine.tap_frame == 1256


def test_the_realtime_engine_stamps_the_tap_with_the_song_position(tmp_path):
    from tests.test_realtime_engine import make_client

    engine = make_client(tmp_path)
    try:
        engine.input_tap = []
        engine._remote_pos, engine._remote_at = 3.0, time.monotonic()
        chunk = np.zeros(480, np.float32)
        engine._on_event({"event": "input_tap", "data": base64.b64encode(chunk.tobytes()).decode()})
        assert engine.input_tap and engine.tap_frame == engine.position == int(3.0 * engine.sample_rate)
    finally:
        engine.close()


def _sing_through(studio, alto, sharp_cents: float = 0.0):
    """A singer exactly on time and on pitch, heard through the round trip: the microphone at song
    frame f carries the note due at f - LATENCY. Fed in 10 ms blocks, each stamped like the engine."""
    tm = studio.project.score.tempo_map
    sr = int(studio.project.settings.sample_rate)
    studio.engine.sample_rate = sr                   # the device runs at the song's rate
    notes = studio.practice_targets(alto)[:4]
    end = int(tm.beat_to_time(notes[-1][1]) * sr)

    def due(i):
        beat = tm.time_to_beat(max(0.0, (i - LATENCY) / sr))
        for a, b, pitch in notes:
            if a <= beat < b:
                return pitch + sharp_cents / 100.0
        return 0.0

    signal = voice(due, end + LATENCY, sr)
    studio.seek_beat(0.0)
    assert studio.start_practice()
    readings = []
    block = 480
    for f in range(0, end + LATENCY - block, block):
        studio.engine._pos = f + block
        studio.engine.tap_frame = f + block
        studio.engine.input_tap.append(signal[f:f + block].copy())
        readings.append(studio.practice_tick())
    return notes, readings


def test_singing_on_time_lands_on_the_notes_it_was_sung_to(practising):
    studio, alto = practising
    notes, readings = _sing_through(studio, alto)
    sung = [r for r in readings if r is not None and r.sung > 0]
    assert sung
    # Every voiced reading sits inside the note whose pitch it has (give or take the
    # onset, where YIN's window straddles two notes).
    misplaced = []
    for r in sung:
        holding = [n for n in notes if n[0] <= r.beat < n[1]]
        if holding and abs(r.sung - holding[0][2]) > 0.5:
            edge = min(abs(r.beat - n[0]) for n in notes)
            if edge > 0.08:
                misplaced.append((round(r.beat, 3), round(r.sung, 2), holding[0][2]))
    assert not misplaced, misplaced
    result = studio.stop_practice()
    assert result["score"] == pytest.approx(1.0)


def test_the_old_playhead_dating_put_the_trace_late(practising):
    """The same singing, dated the old way (the playhead), lands a round trip and more to the right."""
    studio, alto = practising
    _notes, readings = _sing_through(studio, alto)
    window = studio._listening["tracker"].window
    late = studio.frame_to_beat(LATENCY + window // 2) - studio.frame_to_beat(0)
    last = readings[-1]
    assert studio.position_beat - last.beat == pytest.approx(late, abs=1e-6)
    assert late > 0.08, "50 ms of latency and half a window is most of a sixteenth note at 96 BPM"


# --------------------------------------------------------------------------
# "On pitch or not?" in words, and the note being sung lit up
# --------------------------------------------------------------------------
def test_a_reading_carries_the_note_it_was_matched_to():
    session = PracticeSession([(0.0, 1.0, 60), (1.0, 2.0, 64)])
    reading = session.feed(1.5, 64.05)
    assert (reading.target, reading.target_start, reading.target_end) == (64, 1.0, 2.0)
    assert session.feed(5.0, 0.0).target_start is None


@pytest.mark.parametrize("sung,expect,colour", [
    (60.05, "ON PITCH", "green"),
    (60.55, "A little sharp", "amber"),
    (59.45, "A little flat", "amber"),
    (60.9, "Too high", "red"),
    (58.0, "Too low", "red"),
])
def test_the_meter_says_whether_you_are_on_pitch_and_which_way_to_go(sung, expect, colour):
    from acapella.ui.practice_view import STATUS_COLOURS, indicator

    session = PracticeSession([(0.0, 4.0, 60)])
    reading = None
    for k in range(20):
        reading = session.feed(1.0 + 0.01 * k, sung)
    headline, detail, shown = indicator(reading)
    assert headline.startswith(expect), (headline, detail)
    assert shown == STATUS_COLOURS[colour]
    assert "C4" in detail


def test_the_meter_asks_for_the_note_when_nothing_is_sung_and_rests_between_notes():
    from acapella.ui.practice_view import IDLE_COLOUR, indicator

    session = PracticeSession([(0.0, 1.0, 60)])
    assert indicator(session.feed(0.5, 0.0))[0] == "Sing C4"
    assert indicator(session.feed(3.0, 0.0))[0] == "Rest"
    assert indicator(None)[2] == IDLE_COLOUR


def test_a_one_reading_glitch_is_not_drawn_as_a_wall_across_the_roll():
    from acapella.ui.practice_view import steady_trail

    trail = [(0.0, 60.0, "green"), (0.01, 60.1, "green"), (0.02, 36.0, "red"),
             (0.03, 60.0, "green"), (0.04, 64.0, "green")]
    kept = [p[1] for p in steady_trail(trail)]
    assert 36.0 not in kept and kept == [60.0, 60.1, 60.0, 64.0]


# --------------------------------------------------------------------------
# The window: Practice always over this track's notes, its bar off the roll
# --------------------------------------------------------------------------
def _window(studio):
    from PySide6.QtWidgets import QApplication

    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    win = MainWindow(studio)
    win.resize(1600, 1000)
    win.show()
    app.processEvents()
    return app, win


def _close(app, studio, win):
    from PySide6.QtCore import QTimer

    for timer in win.findChildren(QTimer):
        timer.stop()
    studio.session._dirty = False
    win.close()
    win.deleteLater()
    app.processEvents()


def test_practice_from_the_mixer_opens_the_armed_tracks_notes_with_the_meter_off_the_roll(practising):
    from PySide6.QtCore import QPoint

    studio, alto = practising
    app, win = _window(studio)
    try:
        win._reveal_tab(win.mixer) if hasattr(win, "mixer") else None
        app.processEvents()
        win._toggle_practice()
        app.processEvents()
        win._tick()
        app.processEvents()
        layer = win.practice_layer
        assert win.note_editor.isVisible()
        assert win.note_editor.canvas.part_id == studio.project.part_for_track(alto).id
        banner = layer.banner
        assert banner.isVisible() and banner.meter.isVisible(), "the pitch meter shows during a pass"
        assert "on pitch" in banner.text.text() and "off" in banner.text.text(), "the colours are explained"
        viewport = win.note_editor.scroll.viewport()
        roll_top = viewport.mapTo(win, QPoint(0, 0)).y()
        assert banner.geometry().bottom() < roll_top, "the banner covers the toolbar, not the notes"
        win._stop()
        win._tick()
        app.processEvents()
        assert not banner.meter.isVisible(), "between passes the score shows instead"
    finally:
        studio.exit_practice()
        _close(app, studio, win)


def test_the_idle_banner_says_how_practice_works(practising):
    studio, alto = practising
    app, win = _window(studio)
    try:
        win._toggle_practice()
        win._stop()
        studio.practice_result = None
        win._tick()
        app.processEvents()
        text = win.practice_layer.banner.text.text()
        assert "Play (Space)" in text and "sing your part" in text and "on pitch" in text
    finally:
        studio.exit_practice()
        _close(app, studio, win)


# --------------------------------------------------------------------------
# The piano roll opens with every note on screen
# --------------------------------------------------------------------------
@pytest.fixture
def long_part_editor(tmp_path):
    import mido
    from PySide6.QtWidgets import QApplication

    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui import theme
    from acapella.ui.notes import NoteEditor

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Bass", time=0))
    # 40 bars of a bass line over an octave and a half (D#2..F#3): wider and longer than the roll.
    for b in range(160):
        pitch = 39 + (b * 5) % 20
        track.append(mido.Message("note_on", note=pitch, velocity=90, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=480))
    mid.tracks.append(track)
    path = tmp_path / "bass.mid"
    mid.save(str(path))
    studio = Studio(Session.new("Fit"))
    studio.import_midi(path)
    editor = NoteEditor(studio)
    editor.resize(1200, 330)                 # a short editor pane, as in the window
    editor.show()
    editor.refresh()
    for _ in range(5):
        app.processEvents()
    yield app, studio, editor
    editor.close()
    studio.engine.close()


def _all_on_screen(editor) -> bool:
    canvas, viewport = editor.canvas, editor.scroll.viewport()
    h, v = editor.scroll.horizontalScrollBar().value(), editor.scroll.verticalScrollBar().value()
    for note in canvas.part.notes:
        rect = canvas.note_rect(note).translated(-h, -v)
        if rect.left() < 0 or rect.right() > viewport.width() or rect.top() < 0 \
                or rect.bottom() > viewport.height():
            return False
    return True


def test_opening_a_part_shows_every_note(long_part_editor):
    app, studio, editor = long_part_editor
    assert editor.canvas.part is not None and len(editor.canvas.part.notes) == 160
    assert _all_on_screen(editor), (editor.canvas.px_per_beat, editor.canvas.row_height())


def test_f_puts_every_note_back_after_zooming_in(long_part_editor):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    app, studio, editor = long_part_editor
    editor.canvas.set_zoom(120.0)
    editor.scroll.horizontalScrollBar().setValue(3000)
    assert not _all_on_screen(editor)
    editor.canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_F, Qt.KeyboardModifier.NoModifier))
    app.processEvents()
    assert _all_on_screen(editor)
    assert "Show all notes  (F)" in [a.text() for a in editor.more_button.menu().actions()]


def test_a_short_part_is_not_blown_up_to_fill_the_roll(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui import notes as notes_ui
    from acapella.ui.notes import NoteEditor
    from tests.test_studio import make_studio

    app = QApplication.instance() or QApplication([])
    studio = make_studio(tmp_path)                        # 8 beats a part
    editor = NoteEditor(studio)
    editor.resize(1200, 400)
    editor.show()
    editor.refresh()
    for _ in range(5):
        app.processEvents()
    try:
        assert editor.canvas.px_per_beat <= notes_ui.FIT_MAX_PX_PER_BEAT
        assert _all_on_screen(editor)
    finally:
        editor.close()
        studio.engine.close()
