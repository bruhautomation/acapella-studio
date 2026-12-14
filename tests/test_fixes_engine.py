"""Regression tests for the nine-way review's engine findings (2026-09-23).

Each one is the reviewer's reproduction turned into an assertion, and each
failed before its fix. The order follows the findings: F1 the click race, F4 the
unbounded recording summary, F5 the unscaled calibration, F6 the frozen fade
lengths, F7 the count-in click left installed, F9 the latency statistics in the
callback, F10 the meter hold and the clip latch, F11 the unbracketed rescan,
F12 song mode never stopping.

The engine is driven by handing ``_callback`` synthetic numpy blocks. Nothing
here opens a device.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.audio import devices as dv  # noqa: E402
from acapella.audio.engine import (  # noqa: E402
    CLIP_LEVEL,
    LATENCY_STATS_EVERY,
    LATENCY_WARMUP,
    LATENCY_WINDOW,
    REC_PEAK_COLUMNS,
    AudioEngine,
    EngineError,
    TransportState,
)
from acapella.core.model import Project, ProjectSettings  # noqa: E402
from acapella.util.serial import from_jsonable  # noqa: E402
from tests.test_studio import make_studio  # noqa: E402

SR = 48000
BLOCK = 256


def fake_device(ins: int = 2, outs: int = 2) -> dv.DeviceInfo:
    return dv.DeviceInfo(
        index=0, name="Fake", host_api="ASIO", max_input_channels=ins,
        max_output_channels=outs, default_samplerate=48000.0,
        low_input_latency=0.003, low_output_latency=0.003,
    )


def steady(engine: AudioEngine, mix: np.ndarray, pos: int) -> None:
    """An engine already playing at ``pos``, as if many blocks had gone by."""
    engine.set_mix(mix)
    engine._xfade = None
    engine.play(pos)
    engine._last_state = TransportState.PLAYING
    engine._expected_pos = pos


def pull(engine: AudioEngine, frames: int = BLOCK) -> np.ndarray:
    out = np.zeros((frames, 2), dtype=np.float32)
    engine._callback(out, frames, None, None)
    return out


def feed(engine: AudioEngine, level: float, frames: int, time_info=None) -> np.ndarray:
    """One recorded block at ``level``, through the real callback."""
    indata = np.full((frames, 1), level, dtype=np.float32)
    outdata = np.zeros((frames, 2), dtype=np.float32)
    engine._callback(indata, outdata, frames, time_info, None)
    return outdata


class FakeTimeInfo:
    def __init__(self, adc: float, dac: float) -> None:
        self.inputBufferAdcTime = adc
        self.outputBufferDacTime = dac


# ==========================================================================
# F1  the click track is published in one rebind
# ==========================================================================
class WatchingEngine(AudioEngine):
    """An engine that runs one audio callback after every attribute write.

    The race is microseconds wide in reality -- the GUI thread refreshing the
    click track while the audio thread mixes it -- so a wall-clock test of it is
    a coin toss (the review's own two-thread probe caught it in 1 run of 3751).
    This makes it certain instead: any state the engine publishes in more than
    one write is *guaranteed* to be seen half-published here.
    """

    def __init__(self, *args, **kwargs) -> None:
        object.__setattr__(self, "_watching", False)
        object.__setattr__(self, "seen", [])
        super().__init__(*args, **kwargs)

    def __setattr__(self, name: str, value) -> None:
        object.__setattr__(self, name, value)
        if not self._watching:
            return
        object.__setattr__(self, "_watching", False)   # the callback writes too
        try:
            self.seen.append((self._click_pos, self._click_acc))
            pull(self)
        finally:
            object.__setattr__(self, "_watching", True)


def test_a_refreshed_click_track_is_never_seen_half_published():
    engine = WatchingEngine(SR, BLOCK)
    tempo_map = Project().score.tempo_map

    steady(engine, np.zeros((SR * 60, 2), np.float32), 0)
    # Playing lays the click minutes ahead (keep_click_ahead); take that back
    # off, so the track the callback starts on really is the short one.
    engine._click_horizon_s = 0.0
    engine.set_click_from_tempo(tempo_map, 8.0)            # the short track
    old_pos, old_acc = engine._click_pos.copy(), engine._click_acc.copy()

    engine.click_gain = 0.5
    # A block holding a click that only the *long* track has: beat 20 is past
    # the end of the 8-beat one, which is what made the stale index fatal.
    probe = int(round(tempo_map.beat_to_time(20.0) * SR))
    engine._pos = engine._expected_pos = probe
    object.__setattr__(engine, "_watching", True)
    try:
        # What Ctrl+Z on a tempo change does: Studio._step_history ->
        # refresh_click() -> set_click_from_tempo, with a longer track.
        engine.set_click_from_tempo(tempo_map, 400.0)
    finally:
        object.__setattr__(engine, "_watching", False)

    new_pos, new_acc = engine._click_pos.copy(), engine._click_acc.copy()
    assert new_pos.size > old_pos.size, "the refresh has to lengthen the track"
    assert engine.seen, "no callback ran during the refresh -- the test is vacuous"

    for positions, accents in engine.seen:
        # Not merely "the sizes matched": the callback must have seen one of the
        # two *published* pairs, whole. Anything else is a torn read, and a
        # longer positions array against a shorter accents array is the
        # IndexError that PortAudio answers with paAbort.
        if positions.size == old_pos.size:
            assert np.array_equal(positions, old_pos)
            assert np.array_equal(accents, old_acc), "new positions, old accents"
        else:
            assert np.array_equal(positions, new_pos)
            assert np.array_equal(accents, new_acc), "new positions, old accents"


def test_the_probe_block_really_contains_a_click():
    """Guards the test above: it only proves anything if a click is mixed."""
    engine = AudioEngine(SR, BLOCK)
    tempo_map = Project().score.tempo_map
    engine.set_click_from_tempo(tempo_map, 400.0)
    steady(engine, np.zeros((SR * 60, 2), np.float32), 0)
    engine.click_gain = 0.5
    engine._pos = engine._expected_pos = int(round(tempo_map.beat_to_time(20.0) * SR))
    assert np.max(np.abs(pull(engine))) > 0.0


def test_the_click_pair_stays_readable_under_the_old_names():
    engine = AudioEngine(SR, BLOCK)
    engine.set_click_from_tempo(Project().score.tempo_map, 16.0)
    positions, accents = engine._click
    assert engine._click_pos is positions
    assert engine._click_acc is accents
    assert positions.size == accents.size


# ==========================================================================
# F4  the live recording summary is bounded
# ==========================================================================
def fold_blocks(engine: AudioEngine, peaks) -> None:
    for peak in peaks:
        engine._fold_rec_peak(float(peak))


def test_the_recording_summary_is_bounded_however_long_the_take():
    engine = AudioEngine(192000, 256)
    engine._reset_rec_peaks()
    # Eight minutes at 192 kHz / 256 frames: 750 blocks a second, 360000 of
    # them. As a per-block list that was 360000 Python floats, 13.9 ms to walk.
    blocks = 360_000
    fold_blocks(engine, np.zeros(blocks, dtype=np.float32))
    summary = engine.recording_peaks()
    assert summary.size <= REC_PEAK_COLUMNS, (
        f"{summary.size} columns for {blocks} blocks -- the cost of drawing a "
        f"take still grows with its length"
    )
    assert summary.size > REC_PEAK_COLUMNS // 2, "resolution thrown away too early"
    assert engine._rec_peak_blocks >= blocks // REC_PEAK_COLUMNS


def test_folding_keeps_a_transient_at_its_true_level_and_place():
    engine = AudioEngine(192000, 256)
    engine._reset_rec_peaks()
    blocks = 40_000
    peaks = np.full(blocks, 0.02, dtype=np.float32)
    hit = int(blocks * 0.75)
    peaks[hit] = 0.91                       # one loud block, three quarters in
    fold_blocks(engine, peaks)

    summary = engine.recording_peaks()
    assert summary.size <= REC_PEAK_COLUMNS
    # Max, not mean: averaging a transient away would draw a take that looks
    # quieter than it was, which is the one thing this waveform is for.
    assert float(summary.max()) == pytest.approx(0.91, abs=1e-6)
    where = float(summary.argmax()) / max(1, summary.size - 1)
    assert where == pytest.approx(0.75, abs=0.02), (
        f"the transient moved to {where:.3f} of the take"
    )
    quiet = np.delete(summary, summary.argmax())
    assert float(quiet.max()) == pytest.approx(0.02, abs=1e-6)


def test_the_callback_fills_the_summary_and_a_take_starts_clean(tmp_path):
    engine = AudioEngine(SR, BLOCK)
    engine._input_device = fake_device(ins=1)
    engine._in_channels = 1

    engine.start_record(tmp_path / "take.wav", 0, channels=1)
    assert engine.recording_peaks().size == 0, "a new take starts with nothing drawn"
    try:
        for level in (0.25, 0.80, 0.10):
            feed(engine, level, BLOCK)
    finally:
        engine.stop_record()
    summary = engine.recording_peaks()
    assert summary.size == 3
    assert summary == pytest.approx([0.25, 0.80, 0.10], abs=1e-6)

    # The last take's peaks must not stay resident into the next one.
    engine.start_record(tmp_path / "take2.wav", 0, channels=1)
    try:
        assert engine.recording_peaks().size == 0
    finally:
        engine.stop_record()


def test_recording_view_cost_does_not_grow_with_the_take(tmp_path):
    studio = make_studio(tmp_path)
    engine = studio.engine
    studio._recording_context = {"tracks": [], "record_beat": 0.0}
    try:
        engine._reset_rec_peaks()
        fold_blocks(engine, np.full(4_000, 0.3, dtype=np.float32))
        engine._rec_frames = 4_000 * BLOCK
        short = len(studio.recording_view()["peaks"])

        fold_blocks(engine, np.full(356_000, 0.3, dtype=np.float32))
        engine._rec_frames = 360_000 * BLOCK
        long = len(studio.recording_view()["peaks"])
    finally:
        studio._recording_context = None

    assert short <= REC_PEAK_COLUMNS and long <= REC_PEAK_COLUMNS
    # 90x the take, no more than 2x the work: before, this was 4000 -> 360000.
    assert long <= 2 * short, f"{short} peaks became {long}"


def test_the_view_still_spans_the_whole_take(tmp_path):
    """frames_per_peak x peaks has to still reach the end of the capture."""
    studio = make_studio(tmp_path)
    engine = studio.engine
    engine._reset_rec_peaks()
    fold_blocks(engine, np.full(9_000, 0.4, dtype=np.float32))
    engine._rec_frames = 9_000 * BLOCK
    studio._recording_context = {"tracks": [], "record_beat": 0.0}
    try:
        view = studio.recording_view()
    finally:
        studio._recording_context = None
    span = len(view["peaks"]) * view["frames_per_peak"]
    assert span == pytest.approx(9_000 * BLOCK, rel=1e-9)


# ==========================================================================
# F5  a calibration is scaled to the rate the project is at
# ==========================================================================
def test_a_calibration_follows_the_project_to_another_sample_rate(tmp_path):
    studio = make_studio(tmp_path)
    settings = studio.project.settings
    settings.sample_rate = 48000
    settings.latency_mode = "manual"
    settings.input_latency_samples = 528          # 11.0 ms at 48 kHz
    settings.output_latency_samples = 0
    settings.latency_samples_rate = 48000

    assert studio.effective_latency_samples == 528
    assert "measured with a loopback" in studio.latency_summary()

    # The interface moves to 192 kHz -- what devices.negotiate() is written to
    # follow. Nothing else changes.
    settings.sample_rate = 192000
    frames = studio.effective_latency_samples
    assert frames == 2112, f"{frames} samples instead of 528 x 4"
    milliseconds = 1000.0 * frames / settings.sample_rate
    assert milliseconds == pytest.approx(11.0, abs=0.01), (
        "the duration that was measured is what has to survive a rate change"
    )
    summary = studio.latency_summary()
    assert "converted" in summary and "48 kHz" in summary, summary
    assert "measured with a loopback" not in summary, (
        "a rescaled figure must not be reported as a measurement"
    )


def test_an_uncalibrated_rate_keeps_the_old_reading(tmp_path):
    studio = make_studio(tmp_path)
    settings = studio.project.settings
    settings.sample_rate = 192000
    settings.latency_mode = "manual"
    settings.input_latency_samples = 500
    settings.output_latency_samples = 100
    settings.latency_samples_rate = 0             # a project saved before this

    assert studio.effective_latency_samples == 600
    assert "measured with a loopback" in studio.latency_summary()
    assert not studio.latency_was_rescaled


def test_an_old_project_without_the_rate_still_loads():
    saved = {"sample_rate": 96000, "input_latency_samples": 400}
    settings = from_jsonable(ProjectSettings, saved)
    assert settings.sample_rate == 96000
    assert settings.input_latency_samples == 400
    assert settings.latency_samples_rate == 0


def test_the_wizard_records_the_rate_it_measured_at(tmp_path, monkeypatch):
    from acapella.audio import calibrate

    studio = make_studio(tmp_path)
    settings = studio.project.settings
    settings.sample_rate = 48000
    settings.input_device = settings.output_device = "Fake"

    device = fake_device()
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: [device])
    monkeypatch.setattr(dv, "find_by_name", lambda *a, **k: device)
    monkeypatch.setattr(
        calibrate, "measure",
        lambda *a, **k: calibrate.CalibrationResult(528, 48000, 0.9, 400),
    )

    result = studio.measure_latency()
    assert result.trustworthy
    assert settings.latency_samples_rate == 48000, (
        "the rate is half the measurement; without it the samples are unusable"
    )


def test_the_auto_fallback_is_scaled_too(tmp_path):
    studio = make_studio(tmp_path)
    settings = studio.project.settings
    settings.latency_mode = "auto"
    settings.sample_rate = 192000
    settings.input_latency_samples = 528
    settings.latency_samples_rate = 48000
    studio.engine.reset_latency_estimate()
    # The driver has said nothing yet, so the hand-measured figure is used --
    # and it is just as rate-dependent there.
    assert studio.effective_latency_samples == 2112


# ==========================================================================
# F6  the fades are recomputed when the rate changes
# ==========================================================================
def stop_fade_frames(engine: AudioEngine, rate: int, block: int) -> int:
    """How many frames the fade-out on Stop actually covers."""
    n = 4 * rate
    t = np.arange(n, dtype=np.float32) / rate
    mix = np.column_stack([0.8 * np.sin(2 * np.pi * 80 * t)] * 2).astype(np.float32)
    steady(engine, mix, rate // 2)
    engine.stop()
    tail = pull(engine, block)[:, 0]
    nonzero = np.nonzero(tail)[0]
    return int(nonzero[-1] + 1) if nonzero.size else 0


def test_configuring_a_new_rate_rescales_every_fade():
    engine = AudioEngine()                              # Studio builds it at 48 kHz
    assert engine._declick_frames == int(48000 * 0.004)
    engine.configure(fake_device(), fake_device(), sample_rate=192000, block_size=256)

    assert engine.sample_rate == 192000
    for name, seconds in (
        ("_declick_frames", 0.004),
        ("_patch_fade_frames", 0.004),
        ("_preview_tail_frames", 0.005),
    ):
        frames = getattr(engine, name)
        assert frames == int(192000 * seconds), (
            f"{name} is {1000.0 * frames / 192000:.2f} ms, not {1000 * seconds:.0f} ms"
        )


def test_the_stop_fade_is_the_same_length_however_the_rate_arrived():
    """4 ms of fade whether the engine was built at 192 kHz or moved to it."""
    built = AudioEngine(192000, 1024)
    moved = AudioEngine()
    moved.configure(fake_device(), fake_device(), sample_rate=192000, block_size=1024)

    want = stop_fade_frames(built, 192000, 1024)
    got = stop_fade_frames(moved, 192000, 1024)
    assert want == pytest.approx(int(192000 * 0.004), abs=2)
    assert got == want, (
        f"{1000.0 * got / 192000:.2f} ms of fade instead of "
        f"{1000.0 * want / 192000:.2f} ms -- the step it hides is still there"
    )


# ==========================================================================
# F7  a refused Record does not leave the count-in's clicks behind
# ==========================================================================
def test_a_record_the_engine_refuses_puts_the_song_click_back(tmp_path):
    studio = make_studio(tmp_path)
    studio.project.settings.count_in_bars = 1
    section = studio.project.ordered_sections()[0]
    # A section start snapped to an eighth, so the count-in's beats do not
    # coincide with the song's and a leftover count-in is off the grid.
    section.start_beat = 14.5
    studio.project.tracks[0].armed = True
    studio.audio.ready = True                  # opened output-only: ready, no input
    studio.refresh_click()
    want = studio.engine._click_pos.copy()
    want_accents = studio.engine._click_acc.copy()

    with pytest.raises(EngineError):
        studio.start_recording(section)

    assert studio.recording is False
    assert np.array_equal(studio.engine._click_pos, want), (
        "the count-in's clicks were left installed, so the metronome clicks "
        "off the beat grid for the rest of the session"
    )
    assert np.array_equal(studio.engine._click_acc, want_accents)


def test_a_refused_record_leaves_no_off_grid_clicks(tmp_path):
    """The same failure, stated as the user hears it."""
    studio = make_studio(tmp_path)
    studio.project.settings.count_in_bars = 1
    section = studio.project.ordered_sections()[0]
    section.start_beat = 14.5
    studio.project.tracks[0].armed = True
    studio.audio.ready = True
    studio.refresh_click()

    with pytest.raises(EngineError):
        studio.start_recording(section)

    tempo_map = studio.project.score.tempo_map
    # The engine's own clock: clicks are positioned in engine frames, which is
    # the project's rate only once a device has been opened (clocks_agree()).
    rate = studio.engine.sample_rate
    positions = studio.engine._click_pos
    beats = np.array([tempo_map.time_to_beat(p / rate) for p in positions])
    window = beats[(beats >= 8.0) & (beats <= 20.0)]
    off_grid = [float(b) for b in window if abs(b - round(b)) > 1e-6]
    assert not off_grid, f"clicks off the beat grid: {off_grid}"


# ==========================================================================
# F9  the latency statistics run at a bounded rate
# ==========================================================================
def jittery_time_info(index: int, jitter: float = 0.004):
    """A driver whose p85-p15 spread never falls under LATENCY_STABLE_SPREAD."""
    base = index * 0.01
    delta = 0.008 + (jitter if index % 2 else -jitter) * 0.5
    return FakeTimeInfo(base, base + delta)


def test_a_driver_that_never_settles_does_not_pay_for_statistics_every_block(
    monkeypatch,
):
    engine = AudioEngine(192000, 256)
    calls = {"n": 0}
    real = AudioEngine._update_latency_stats

    def counted(self):
        calls["n"] += 1
        return real(self)

    monkeypatch.setattr(AudioEngine, "_update_latency_stats", counted)

    blocks = 2000
    for i in range(blocks):
        feed(engine, 0.1, 256, jittery_time_info(i))

    assert not engine.latency_settled, (
        "the test needs a driver that never settles -- that is the case the "
        "`or not latency_settled` clause made pay full price forever"
    )
    assert engine.latency_spread_seconds > 0.0015
    ceiling = blocks // LATENCY_STATS_EVERY + 1
    assert calls["n"] <= ceiling, (
        f"{calls['n']} statistics passes in {blocks} callbacks (cap {ceiling}); "
        f"unbounded, that is 0.141 ms of a 1.333 ms block budget every block"
    )
    # And it is still measuring: a bound that switched the estimate off would
    # leave every overdub compensated by nothing at all.
    assert engine.round_trip_frames > 0
    assert engine.round_trip_seconds == pytest.approx(0.008, abs=0.002)


def test_every_block_is_still_observed():
    """The append is cheap, so no observation is thrown away."""
    engine = AudioEngine(192000, 256)
    blocks = LATENCY_WARMUP + LATENCY_WINDOW
    for i in range(blocks):
        feed(engine, 0.0, 256, FakeTimeInfo(i * 0.01, i * 0.01 + 0.008))
    assert len(engine._round_trip_samples) == blocks
    assert engine.round_trip_frames > 0, (
        "the estimate has to arrive within warmup+window blocks, not 4x that"
    )


def test_observe_latency_still_does_the_whole_job():
    """Kept whole for callers outside the audio thread."""
    engine = AudioEngine(sample_rate=48000)
    for i in range(LATENCY_WARMUP + LATENCY_WINDOW):
        engine._observe_latency(FakeTimeInfo(i * 0.01, i * 0.01 + 0.008))
    assert engine.round_trip_frames == 384
    assert engine.latency_settled


# ==========================================================================
# F10  the meter hold is a time constant, and a clip is latched
# ==========================================================================
def level_after_a_clipped_block(rate: int, block: int = 256) -> float:
    """What the meter reads one 33 ms GUI frame after a full-scale block."""
    engine = AudioEngine(rate, block)
    engine.configure(fake_device(ins=1), fake_device(), sample_rate=rate,
                     block_size=block, in_channels=1)
    feed(engine, 1.0, block)
    for _ in range(int(round(0.033 * rate / block))):
        feed(engine, 0.0, block)
    return engine.input_peak


def test_the_meter_hold_is_the_same_time_at_every_sample_rate():
    at_48 = level_after_a_clipped_block(48000)
    at_192 = level_after_a_clipped_block(192000)
    # Per-block decay gave 0.377 at 48 kHz and 0.050 (-26 dBFS) at 192 kHz for
    # the same sound: the hold depended on the block rate, not on time.
    assert at_192 == pytest.approx(at_48, rel=0.05), (
        f"48 kHz reads {at_48:.4f}, 192 kHz reads {at_192:.4f}"
    )
    # 20 dB/s over 33 ms is 0.66 dB, so a full-scale peak is still near the top.
    assert at_48 > 0.85, f"a clipped block faded to {at_48:.4f} within one frame"


def test_the_hold_follows_the_block_the_driver_actually_gives():
    """On ASIO the driver picks the buffer and negotiate() reports 0 for it, so
    ``self.block_size`` is a guess. The hold has to come from the real block."""
    engine = AudioEngine(192000, 256)           # asked for 256...
    for frames in (512, 1024):                  # ...the driver hands over these
        engine.input_peak = 0.0
        engine.configure(fake_device(ins=1), fake_device(), sample_rate=192000,
                         block_size=0, in_channels=1)
        assert engine.block_size == 256, "block_size 0 leaves the guess in place"
        feed(engine, 1.0, frames)
        for _ in range(int(round(0.033 * 192000 / frames))):
            feed(engine, 0.0, frames)
        # 20 dB/s over 33 ms is 0.66 dB whatever the buffer length.
        assert engine.input_peak == pytest.approx(0.927, abs=0.02), (
            f"a {frames}-frame block decayed to {engine.input_peak:.4f}"
        )


def test_a_single_clipped_block_is_latched(tmp_path):
    engine = AudioEngine(192000, 256)
    engine.configure(fake_device(ins=1), fake_device(), sample_rate=192000,
                     block_size=256, in_channels=1)
    assert not engine.input_clipped

    feed(engine, 0.90, 256)
    for _ in range(25):
        feed(engine, 0.0, 256)
    assert not engine.input_clipped, "0.90 is loud, not clipping"

    feed(engine, 1.0, 256)
    for _ in range(200):                      # a quarter of a second of silence
        feed(engine, 0.0, 256)
    assert engine.input_peak < CLIP_LEVEL, "the held peak has decayed, as it should"
    assert engine.input_clipped, (
        "one clipped block at 192 kHz is 1.33 ms long and the GUI looks every "
        "33 ms, so nothing but a latch can report it"
    )

    engine.clear_clip()
    assert not engine.input_clipped


def test_the_clip_latch_survives_the_end_of_the_take(tmp_path):
    engine = AudioEngine(192000, 256)
    engine._input_device = fake_device(ins=1)
    engine._in_channels = 1
    engine.start_record(tmp_path / "hot.wav", 0, channels=1)
    try:
        feed(engine, 1.0, 256)
    finally:
        engine.stop_record()
    assert engine.input_clipped, (
        "the take is distorted and Stop is exactly when the user looks at the meter"
    )
    # ...but the next take starts with a clean indication.
    engine.start_record(tmp_path / "cool.wav", 0, channels=1)
    try:
        assert not engine.input_clipped
    finally:
        engine.stop_record()


def test_the_output_meter_latches_a_clip_too():
    engine = AudioEngine(192000, 256)
    mix = np.full((192000, 2), 1.0, dtype=np.float32)
    steady(engine, mix, 0)
    pull(engine)
    assert engine.output_clipped
    engine.clear_clip()

    quiet = AudioEngine(192000, 256)
    steady(quiet, np.full((192000, 2), 0.5, dtype=np.float32), 0)
    pull(quiet)
    assert not quiet.output_clipped


# ==========================================================================
# F11  a rescan releases the device first and puts it back
# ==========================================================================
class StubEngine:
    """Just enough engine for available_devices: it cannot open a real stream."""

    def __init__(self) -> None:
        self.is_open = True
        self.closes = 0

    def close(self) -> None:
        self.closes += 1
        self.is_open = False


def test_a_rescan_closes_the_stream_before_terminating_portaudio(monkeypatch, tmp_path):
    studio = make_studio(tmp_path)
    stub = StubEngine()
    studio.engine = stub
    log: list[str] = []

    def listing(refresh=False):
        log.append(f"list(refresh={bool(refresh)}) open={stub.is_open}")
        return []

    monkeypatch.setattr(dv, "list_devices", listing)

    def reopen():
        log.append("reopen")
        stub.is_open = True
        return studio.audio

    monkeypatch.setattr(studio, "apply_audio_settings", reopen)

    studio.available_devices(refresh=True)

    assert stub.closes == 1, "PortAudio was terminated under a live stream"
    assert log == ["list(refresh=True) open=False", "reopen"], log
    assert stub.is_open, "the device was released and never given back"


def test_a_plain_listing_leaves_the_stream_alone(monkeypatch, tmp_path):
    studio = make_studio(tmp_path)
    stub = StubEngine()
    studio.engine = stub
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: [])
    monkeypatch.setattr(
        studio, "apply_audio_settings", lambda: pytest.fail("reopened for nothing")
    )

    studio.available_devices()
    assert stub.closes == 0 and stub.is_open


def test_a_rescan_finishes_an_open_take_first(monkeypatch, tmp_path):
    studio = make_studio(tmp_path)
    stub = StubEngine()
    studio.engine = stub
    studio._recording_context = {"tracks": [], "record_beat": 0.0}
    log: list[str] = []

    def finish():
        log.append("finish")
        studio._recording_context = None
        return []

    monkeypatch.setattr(studio, "finish_recording", finish)
    monkeypatch.setattr(
        dv, "list_devices",
        lambda refresh=False: log.append(f"list({bool(refresh)})") or [],
    )
    monkeypatch.setattr(studio, "apply_audio_settings", lambda: studio.audio)

    studio.available_devices(refresh=True)
    assert log == ["finish", "list(True)"], (
        "the take stopped being captured with nothing noticing: stream_lost is "
        "never set by a terminate, so service() never finishes it"
    )


def test_a_closed_engine_is_not_reopened_by_a_rescan(monkeypatch, tmp_path):
    studio = make_studio(tmp_path)
    stub = StubEngine()
    stub.is_open = False
    studio.engine = stub
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: [])
    monkeypatch.setattr(
        studio, "apply_audio_settings",
        lambda: pytest.fail("audio was not running; a rescan must not start it"),
    )
    studio.available_devices(refresh=True)
    assert stub.closes == 0


# ==========================================================================
# F12  song mode stops at the end of the song
# ==========================================================================
def test_song_mode_playback_is_given_an_end(tmp_path):
    studio = make_studio(tmp_path)
    studio.audio.ready = True
    studio.project.settings.play_mode = "song"
    studio.project.settings.click_enabled = False    # with the metronome on, Play runs until Stop
    studio.engine.loop_enabled = False

    studio.play(0.0)
    stop_at = studio.engine._stop_at
    assert stop_at is not None, (
        "with no _stop_at the callback never leaves PLAYING, so the transport "
        "runs through silence for as long as the app is left alone"
    )
    assert stop_at == studio.song_end_frame()
    end = studio.beat_to_frame(studio.project.end_beat())
    assert stop_at >= end, "playback must not stop before the last note"
    tail = (stop_at - end) / studio.project.settings.sample_rate
    assert 0.0 < tail <= 4.0, f"{tail:.1f} s of tail past the song"


def test_the_transport_actually_returns_to_stopped_at_the_end(tmp_path):
    studio = make_studio(tmp_path)
    studio.audio.ready = True
    studio.project.settings.click_enabled = False    # with the metronome on, Play runs until Stop
    studio.play(0.0)
    engine = studio.engine
    stop_at = engine._stop_at
    engine.set_mix(np.zeros((stop_at + 4 * BLOCK, 2), dtype=np.float32))

    engine._pos = engine._expected_pos = stop_at - 2 * BLOCK
    engine._last_state = TransportState.PLAYING
    pull(engine)
    assert engine.state is TransportState.PLAYING, "stopped a block too early"
    pull(engine)
    pull(engine)
    assert engine.state is TransportState.STOPPED, (
        "the transport ran on past the end of the song"
    )
    # Give the on_stop helper thread a moment, as the real transport does.
    time.sleep(0.05)


def test_loop_mode_is_still_unbounded(tmp_path):
    studio = make_studio(tmp_path)
    studio.audio.ready = True
    section = studio.project.ordered_sections()[0]
    studio.play_section(section, loop=True)
    assert studio.engine.loop_enabled
    assert studio.engine._stop_at is None, (
        "a loop bounds itself at the seam; an end would stop the repeat"
    )


def test_an_explicit_end_still_wins(tmp_path):
    studio = make_studio(tmp_path)
    studio.audio.ready = True
    studio.play(0.0, 4.0)
    assert studio.engine._stop_at == studio.beat_to_frame(4.0)
