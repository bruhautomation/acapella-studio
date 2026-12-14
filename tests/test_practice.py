"""Round 8: the count-in that never counted in, the MIC IN meter, Practice mode."""
from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.practice import PracticeSession  # noqa: E402
from acapella.dsp.live_pitch import LivePitch, hz_to_midi, yin  # noqa: E402

SR = 48000


def tone(midi: float, seconds: float, sr: int = SR, vibrato_cents: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    f = 440.0 * 2 ** ((midi - 69) / 12.0)
    cents = vibrato_cents * np.sin(2 * np.pi * 5.5 * t)
    phase = 2 * np.pi * np.cumsum(f * 2 ** (cents / 1200.0)) / sr
    return (0.3 * np.sin(phase) + 0.08 * np.sin(2 * phase)).astype(np.float32)


# --------------------------------------------------------------------------
# 1. The count-in on the real-time engine: before 0 s it is played by the client
# --------------------------------------------------------------------------
def test_a_count_in_before_the_song_waits_then_starts_at_zero(tmp_path):
    """Live finding: asked to start at -8 beats, Tracktion rolled back about one beat
    and started the song half a second in, under the rest of the count-in -- so
    nobody was counted in, and the countdown flashed '1' and vanished."""
    from acapella.core.timebase import TempoMap
    from tests.test_realtime_engine import make_client, sent

    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        tm = TempoMap()
        engine.click_gain = 0.5
        engine.set_click_from_tempo(tm, 32.0, count_in_bars=1, count_in_from_beat=0.0)
        engine._start_lead = 0.0
        lead = tm.beat_to_time(4.0)
        engine.start_record(tmp_path / "take.wav", -int(round(lead * SR)))
        cmds = [m["cmd"] for m in sent(tmp_path / "log.jsonl")]
        assert "preview" in cmds and "record_start" not in cmds, "clicks first, transport waits"
        p0 = engine.position
        time.sleep(0.3)
        assert p0 < engine.position < 0, "the playhead counts up through the count-in"
        deadline = time.monotonic() + lead + 2.0
        while time.monotonic() < deadline and "record_start" not in [m["cmd"] for m in sent(tmp_path / "log.jsonl")]:
            time.sleep(0.02)
        start = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "record_start"]
        assert start and start[0]["sec"] == pytest.approx(0.0), "then the take starts at 0 s"
        result = engine.stop_record() if engine.stop() is None else None
        assert result is not None and result.start_frame == 0 and result.started_late
    finally:
        engine.close()


def test_stopping_inside_the_count_in_records_nothing(tmp_path):
    from acapella.core.timebase import TempoMap
    from tests.test_realtime_engine import make_client, sent

    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.set_click_from_tempo(TempoMap(), 32.0, count_in_bars=2, count_in_from_beat=0.0)
        engine.start_record(tmp_path / "take.wav", -SR * 4)
        engine.stop()
        assert engine.stop_record() is None
        time.sleep(0.2)
        assert "record_start" not in [m["cmd"] for m in sent(tmp_path / "log.jsonl")]
    finally:
        engine.close()


def test_a_take_that_began_at_zero_is_placed_at_zero(tmp_path):
    """The Studio places the take by where capture began, not the count-in it asked for."""
    import soundfile as sf

    from acapella.audio.engine import RecordResult
    from tests.test_record_at_playhead import studio as _studio_fixture  # noqa: F401
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    for t in studio.project.tracks:
        t.armed = False
    studio.project.tracks[0].armed = True
    studio.audio.ready = True
    studio.project.settings.count_in_bars = 1
    studio.engine.start_record = lambda *a, **k: None
    studio.start_recording(at_beat=0.0)
    assert studio._recording_context["record_beat"] < 0
    frames = SR * 2
    path = studio.session.audio_dir / "raw-zero.wav"
    sf.write(str(path), np.full((frames, 1), 0.2, np.float32), studio.project.settings.sample_rate)
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, started_late=True, frames=frames, sample_rate=studio.project.settings.sample_rate,
        channels=1, latency_samples=0, input_name="Test")
    take, = studio.finish_recording()
    clip = next(c for c in studio.project.clips if c.take_id == take.id)
    assert clip.start_beat == pytest.approx(0.0)
    assert clip.source_start == pytest.approx(0.0), "no count-in in the file to skip"
    studio.engine.close()


def test_the_countdown_says_go_on_the_last_beat(tmp_path):
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    studio.project.tracks[0].armed = True
    studio.audio.ready = True
    studio.project.settings.count_in_bars = 1
    studio.engine.start_record = lambda *a, **k: None
    studio.start_recording(at_beat=8.0)
    first = studio._recording_context["record_beat"]
    labels = []
    for k in range(4):
        studio.engine._pos = studio.beat_to_frame(first + k + 0.2)
        labels.append(studio.count_in_state()["label"])
    assert labels == ["1", "2", "3", "GO"]
    studio._recording_context = None
    studio.engine.close()


# --------------------------------------------------------------------------
# 2. MIC IN: metered whether Monitor is on or not
# --------------------------------------------------------------------------
def test_the_input_is_kept_metered_while_the_device_runs(tmp_path, monkeypatch):
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    calls = []
    studio.engine.meter_input = lambda on, channel=None: (calls.append((on, channel)),
                                                         setattr(studio.engine, "_meter_input", on))
    monkeypatch.setattr(type(studio.engine), "is_open", property(lambda self: True))
    try:
        studio.service()
        studio.set_session_setting("monitor_enabled", False)
        studio.service()
        assert calls and calls[0][0] is True
        assert len(calls) == 1, "asked once, not every tick"
    finally:
        studio.engine.close()


# --------------------------------------------------------------------------
# 3. Practice: pitch, judging, scoring
# --------------------------------------------------------------------------
@pytest.mark.parametrize("midi", [40.0, 52.3, 64.0, 76.5, 83.0])
def test_yin_finds_sung_pitches_within_a_cent(midi):
    hz, conf = yin(tone(midi, 0.05), SR)
    assert abs(hz_to_midi(hz) - midi) * 100 < 1.0 and conf > 0.9


def test_vibrato_round_the_note_is_in_tune_and_off_notes_are_not():
    session = PracticeSession([(0.0, 100.0, 64)])
    tracker = LivePitch(SR)
    audio = tone(64.0, 3.0, vibrato_cents=40.0)          # a trained voice's vibrato
    chunk = SR // 30
    for i in range(0, len(audio), chunk):
        tracker.feed(audio[i:i + chunk])
        midi, conf = tracker.current()
        session.feed(i / chunk * 0.1, midi, conf)
    assert session.score() > 0.9
    sharp = PracticeSession([(0.0, 100.0, 64)])
    for k in range(60):
        sharp.feed(k * 0.1, 64.8, 1.0)                    # 80 cents sharp throughout
    assert sharp.score() == 0.0 and sharp.history[-1].status == "red"
    assert sharp.weak_spots()[0]["drift"] == "sharp"


def test_an_octave_away_counts_as_the_note():
    session = PracticeSession([(0.0, 10.0, 72)])
    for k in range(20):
        r = session.feed(k * 0.1, 60.05, 1.0)
    assert r.status == "green" and abs(r.cents - 5.0) < 1e-6


def test_the_scoop_into_a_note_is_not_scored():
    session = PracticeSession([(0.0, 10.0, 60)])
    session.feed(0.0, 58.0, 1.0)                          # two semitones under, sliding up
    session.feed(0.1, 59.0, 1.0)
    session.feed(0.2, 59.7, 1.0)
    for k in range(3, 20):
        session.feed(k * 0.1, 60.0, 1.0)
    assert session.score() > 0.7


# --------------------------------------------------------------------------
# Practice through the Studio and the window
# --------------------------------------------------------------------------
@pytest.fixture
def practising(tmp_path):
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    for t in studio.project.tracks:
        t.armed = False
    alto = studio.project.tracks[1]
    alto.armed = True
    studio.audio.ready = True
    yield studio, alto
    studio._listening = None
    studio.engine.close()


def test_practice_listens_without_recording_and_scores_the_pass(practising):
    studio, alto = practising
    takes_before = len(studio.project.takes)
    assert studio.start_practice()
    assert studio.practicing and studio.engine.input_tap is not None
    note = studio.practice_targets(alto)[0]
    studio.engine._pos = studio.beat_to_frame(note[0] + 0.05)
    for k in range(12):
        studio.engine.input_tap.append(tone(note[2], 1 / 30))
        studio.engine._pos = studio.beat_to_frame(min(note[1] - 0.01, note[0] + 0.05 + 0.04 * k))
        reading = studio.practice_tick()
    assert reading.target == note[2] and reading.status == "green"
    result = studio.stop_practice()
    assert result["score"] == pytest.approx(1.0) and result["summary"] == "100% in tune"
    assert len(studio.project.takes) == takes_before, "practice records nothing"
    assert studio.engine.input_tap is None


def test_the_pitch_shows_while_recording_a_vocal_take_too(practising):
    studio, alto = practising
    studio.engine.start_record = lambda *a, **k: None
    studio.start_recording(at_beat=4.0)
    assert studio.listening and not studio.practicing
    assert studio.engine.input_tap is not None
    studio._recording_context = None
    studio._stop_listening("take")
    assert studio.practice_result["kind"] == "take"


def test_stop_ends_the_pass_but_practice_stays_on(practising):
    studio, alto = practising
    studio.start_practice()
    assert studio.practice_mode and studio.practicing
    studio.stop()                                     # Stop / Space: the pass ends, scored
    assert studio.practice_mode and not studio.practicing
    assert studio.practice_result is not None
    studio.engine.play(0)                             # Play again: a new pass is listened to
    studio.service()
    assert studio.practicing
    studio.exit_practice()                            # the ✕ / Esc: Practice off
    assert not studio.practice_mode and not studio.listening and studio.practice_result is None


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


def test_practice_is_an_overlay_and_has_one_way_out(practising):
    """User: "double check that the practice mode window isn't overriding the note and
    pitch editor ... it's not really clear how to toggle practice mode off"."""
    studio, alto = practising
    app, win = _window(studio)
    try:
        win._tick()
        assert win.transport.practice.property("armed") is True
        assert alto.name in win.transport.practice.toolTip()
        win._toggle_practice()                         # on: a pass plays
        app.processEvents()
        layer = win.practice_layer
        assert studio.practice_mode and win.transport.practice.isChecked()
        assert win.note_editor.isVisible(), "the editor is still there, under the overlay"
        assert layer.testAttribute(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        assert layer.banner.isVisible() and layer.banner.exit.isVisible()
        assert "PRACTISING" in layer.banner.text.text() and alto.name in layer.banner.text.text()
        win._stop()                                    # Stop: pass ends, Practice stays on
        win._tick()
        app.processEvents()
        assert studio.practice_mode and layer.state() == "idle"
        assert "in tune" in layer.banner.text.text() or "No singing" in layer.banner.text.text()
        assert win._exit_practice_action.isEnabled(), "Esc leaves Practice"
        layer.banner.exit.click()                      # ✕: out
        win._tick()
        app.processEvents()
        assert not studio.practice_mode and not layer.isVisible() and not layer.banner.isVisible()
        assert not win.transport.practice.isChecked() and not win._exit_practice_action.isEnabled()
    finally:
        _close(app, studio, win)


def test_recording_shows_the_same_overlay_labelled_recording(practising):
    studio, alto = practising
    studio.engine.start_record = lambda *a, **k: None
    app, win = _window(studio)
    try:
        studio.start_recording(at_beat=4.0)
        win._tick()
        app.processEvents()
        layer = win.practice_layer
        assert layer.state() == "recording" and "RECORDING" in layer.banner.text.text()
        assert not layer.banner.exit.isVisible(), "Stop ends a recording; no practice exit here"
    finally:
        studio._recording_context = None
        studio._listening = None
        _close(app, studio, win)


# --------------------------------------------------------------------------
# Calibrated on real singers (tools/practice_calibrate.py has the full table)
# --------------------------------------------------------------------------
def test_a_trained_singer_on_her_own_part_scores_high_and_a_wrong_part_low():
    """Dagstuhl ChoirSet soprano (single-singer mic), Locus iste, against her own
    annotated part: >= 85 % in tune at the Normal level. A semitone off < 10 %."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import practice_calibrate as cal

    if not (cal.DCS / "DCS_LI_QuartetA_Take01_S2_DYN.wav").exists():
        pytest.skip("the Dagstuhl ChoirSet test data is not on this machine")
    reads = cal.readings("S", 140.0)
    part = cal.notes("S")
    own = cal.score(reads, part)
    off = cal.score(reads, [(a, b, n + 1) for a, b, n in part])
    assert own >= 0.85 and off < 0.10, (own, off)



# --------------------------------------------------------------------------
# Beginner-pass findings (round 8, C5)
# --------------------------------------------------------------------------
def test_the_clock_reads_negative_time_properly_during_a_count_in():
    from acapella.ui.transport import format_clock

    assert format_clock(-0.7) == "-0:00.7"
    assert format_clock(-65.0) == "-1:05.0"
    assert format_clock(0.0) == "0:00.0" and format_clock(83.4) == "1:23.4"


def test_far_off_singing_reads_as_semitones_and_the_note_to_aim_for():
    from acapella.core.practice import Reading
    from acapella.ui.practice_view import readout

    near = Reading(1.0, 60.12, 60, 12.0, "green")
    far = Reading(1.0, 54.4, 60, -560.0, "red")
    assert readout(near) == "C4 +12¢"
    assert readout(far) == "6 semitones low → aim for C4"


def test_a_beatbox_track_is_never_the_practice_target(practising):
    from acapella.core.model import PartRole

    studio, alto = practising
    alto.role = PartRole.VOCAL_PERCUSSION
    assert studio.practice_track() is None or studio.practice_track().id != alto.id


def test_the_banner_names_the_track_and_says_why_when_not_the_selected_one(practising):
    studio, alto = practising
    app, win = _window(studio)
    try:
        studio.selected_track_id = studio.project.tracks[0].id      # another track selected
        studio.start_practice()
        win._tick()
        app.processEvents()
        text = win.practice_layer.banner.text.text()
        assert alto.name in text and "armed" in text
    finally:
        studio.exit_practice()
        _close(app, studio, win)


# --------------------------------------------------------------------------
# On the real-time engine client (fake server): a pass ends with a score
# --------------------------------------------------------------------------
@pytest.mark.parametrize("ending", ["stop", "server_stopped"])
def test_a_practice_pass_on_the_realtime_engine_is_scored(tmp_path, ending):
    """Audit report: no score after a pass on the real-time engine. (It was a
    screenshot script pressing Practice again -- which exits -- but this pins the
    real-time path: tap events in, Stop or the server stopping by itself, a score.)"""
    from tests.test_realtime_engine import make_client
    from tests.test_studio import make_studio

    (tmp_path / "song").mkdir()
    studio = make_studio(tmp_path / "song")
    for t in studio.project.tracks:
        t.armed = False
    alto = studio.project.tracks[1]
    alto.armed = True
    studio.engine.close()
    engine = make_client(tmp_path)
    engine.open(attempts=1)
    studio.engine = engine
    studio.engine.on_stop = studio._on_transport_stopped
    studio.audio.ready = True
    try:
        note = studio.practice_targets(alto)[0]
        studio.seek_beat(note[0])
        studio.start_practice()
        assert studio.practicing and engine.input_tap is not None
        sr = int(engine.sample_rate)
        for k in range(20):                          # the server's input_tap events, ~10 ms each
            chunk = tone(note[2], 0.01, sr=sr)
            engine._on_event({"event": "input_tap", "data": base64.b64encode(chunk.tobytes()).decode()})
            engine._remote_pos = studio.project.score.tempo_map.beat_to_time(
                min(note[1] - 0.01, note[0] + 0.05 + 0.02 * k))
            engine._remote_at = time.monotonic()
            studio.practice_tick()
        if ending == "stop":
            studio.stop()
        else:                                        # the song ended: the server stops by itself
            engine._was_playing_remote, engine._local_stop = True, False
            engine._on_event({"event": "status", "playing": False, "position": engine._remote_pos})
            studio.service()
        assert studio.practice_mode, "the pass ended; Practice is still on"
        assert studio.practice_result is not None and studio.practice_result["score"] is not None
        assert studio.practice_result["summary"].endswith("in tune")
    finally:
        studio.exit_practice()
        engine.close()
