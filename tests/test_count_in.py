"""Counting a singer in.

Two faults lived here, and the second hid the first. The pre-roll was clamped
away at the start of the song, so recording the first section began exactly on
the downbeat with no bars to breathe. And the count-in *click* was never
generated anywhere: `count_in_positions` has always returned the negative
offsets for it, but the only caller of `set_click_from_tempo` left
`count_in_bars` at its default of zero -- so on later sections you waited
through a pre-roll with nothing to count you in, which looks like the feature
working until you try to come in on time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_render import SR  # noqa: E402
from tests.test_studio import make_studio  # noqa: E402


@pytest.fixture
def ready(tmp_path):
    """A studio that believes a device is open, with one part armed."""
    studio = make_studio(tmp_path)
    studio.project.tracks[0].armed = True
    studio.audio.ready = True

    started: dict = {}

    def fake_start_record(path, from_frame, **kwargs):
        started["path"] = path
        started["from_frame"] = from_frame
        started.update(kwargs)

    studio.engine.start_record = fake_start_record
    yield studio, started
    studio._recording_context = None
    studio.engine.close()


def beats_of(studio, frame: int) -> float:
    return studio.frame_to_beat(frame)


# --------------------------------------------------------------------------
# The pre-roll
# --------------------------------------------------------------------------
def test_the_first_section_gets_its_count_in(ready):
    """The fault: at bar 1 the pre-roll used to be clamped to nothing."""
    studio, started = ready
    section = studio.project.ordered_sections()[0]
    assert section.start_beat == pytest.approx(0.0), "this must be the first section"
    studio.project.settings.count_in_bars = 2

    studio.start_recording(section)
    assert started["from_frame"] < 0, "recording should begin before the downbeat"

    tm = studio.project.score.tempo_map
    expected = -2 * tm.beats_per_bar(0)
    assert beats_of(studio, started["from_frame"]) == pytest.approx(expected, abs=0.05)


def test_a_later_section_still_gets_one(ready):
    studio, started = ready
    sections = studio.project.ordered_sections()
    if len(sections) < 2:
        pytest.skip("the fixture has only one section")
    section = sections[1]
    studio.project.settings.count_in_bars = 2

    studio.start_recording(section)
    tm = studio.project.score.tempo_map
    bar, _ = tm.beat_to_bar(section.start_beat)
    expected = section.start_beat - 2 * tm.beats_per_bar(bar)
    assert beats_of(studio, started["from_frame"]) == pytest.approx(expected, abs=0.05)


def test_no_count_in_means_starting_on_the_downbeat(ready):
    studio, started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 0

    studio.start_recording(section)
    assert started["from_frame"] == 0


def test_the_take_is_placed_where_recording_began(ready):
    """So the singing lands where it was sung, count-in included."""
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 2

    studio.start_recording(section)
    assert studio._recording_context["record_beat"] < 0.0


# --------------------------------------------------------------------------
# The click
# --------------------------------------------------------------------------
def test_the_count_in_actually_clicks(ready):
    """It has to be audible before the downbeat, or it counts nobody in."""
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 2

    studio.start_recording(section)
    positions = studio.engine._click_pos
    assert positions.size, "there should be clicks at all"
    assert np.any(positions < 0), "and some of them before beat 0"


def test_the_clicks_run_up_to_the_downbeat(ready):
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 2
    studio.start_recording(section)

    before = studio.engine._click_pos[studio.engine._click_pos < 0]
    tm = studio.project.score.tempo_map
    lead = 2 * tm.beats_per_bar(0)

    # Clicks are counted in *engine* frames, not project frames. The two agree
    # whenever a device is actually open, because open_audio sets both from the
    # same negotiation -- but this fixture only pretends to be open, so they
    # differ here and the expectation has to use the clock the clicks live on.
    engine_sr = studio.engine.sample_rate
    earliest = -int(round(tm.beat_to_time(lead) * engine_sr))

    assert before.min() >= earliest - engine_sr // 10, "the count-in starts too early"
    assert before.max() < 0, "and every one of them lands before the downbeat"

    spacing = np.diff(np.sort(before))
    assert np.allclose(spacing, spacing[0], rtol=0.02), "the count-in should be even"


def test_the_song_still_clicks_after_the_count_in(ready):
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 2
    studio.project.settings.click_enabled = True        # the metronome starts off
    studio.start_recording(section)

    positions = studio.engine._click_pos
    assert np.any(positions >= 0), "the song's own beats must still be there"


def test_no_count_in_bars_means_no_negative_clicks(ready):
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 0
    studio.start_recording(section)
    assert not np.any(studio.engine._click_pos < 0)


# --------------------------------------------------------------------------
# The guards around it
# --------------------------------------------------------------------------
def test_recording_needs_something_armed(ready):
    from acapella.audio.engine import EngineError

    studio, _started = ready
    for track in studio.project.tracks:
        track.armed = False
    with pytest.raises(EngineError):
        studio.start_recording(studio.project.ordered_sections()[0])


def test_recording_needs_the_audio_running(ready):
    from acapella.audio.engine import EngineError

    studio, _started = ready
    studio.audio.ready = False
    with pytest.raises(EngineError):
        studio.start_recording(studio.project.ordered_sections()[0])


# --------------------------------------------------------------------------
# The Count-in box, and the click being off
# --------------------------------------------------------------------------
def test_unticking_count_in_starts_on_the_downbeat(ready):
    studio, started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 2
    studio.project.settings.count_in_enabled = False

    studio.start_recording(section)
    assert started["from_frame"] == 0
    assert not np.any(studio.engine._click_pos < 0)


def test_the_count_in_sounds_with_the_metronome_off(ready):
    """The second way it 'wasn't working': Click off silenced the count-in too."""
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    settings = studio.project.settings
    settings.count_in_bars = 2
    settings.click_enabled = False
    studio.refresh_click()
    assert studio.engine.click_gain == 0.0

    studio.start_recording(section)
    positions = studio.engine._click_pos
    assert np.any(positions < 0), "the count-in is still there"
    assert not np.any(positions >= 0), "but the song itself stays silent"
    assert studio.engine.click_gain > 0.0, "and it is audible"


def test_the_countdown_follows_the_playhead(ready):
    studio, _started = ready
    section = studio.project.ordered_sections()[0]
    studio.project.settings.count_in_bars = 2
    studio.start_recording(section)
    tm = studio.project.score.tempo_map
    per_bar = int(round(tm.beats_per_bar(0)))
    first = studio._recording_context["record_beat"]

    studio.engine._pos = studio.beat_to_frame(first + 0.1)
    state = studio.count_in_state()
    assert state["remaining"] == 2 * per_bar and state["bar"] == 2 and state["beat"] == 1

    studio.engine._pos = studio.beat_to_frame(-0.5)
    state = studio.count_in_state()
    assert state["remaining"] == 1 and state["bar"] == 1 and state["beat"] == per_bar

    studio.engine._pos = studio.beat_to_frame(0.25)
    assert studio.count_in_state() is None, "past the downbeat it is gone"


# --------------------------------------------------------------------------
# The real-time (Tracktion) engine: what actually comes out
# --------------------------------------------------------------------------
def _onsets(audio: np.ndarray, sr: int) -> np.ndarray:
    """Sample indices where a click begins (rising through a threshold)."""
    loud = np.abs(audio) > 0.05
    starts = np.flatnonzero(loud & ~np.concatenate([[False], loud[:-1]]))
    keep, last = [], -sr
    for s in starts:
        if s - last > sr // 20:
            keep.append(s)
            last = s
    return np.asarray(keep)


@pytest.mark.parametrize("midi_only", [False, True])
def test_the_realtime_engine_plays_the_count_in(tmp_path, midi_only):
    """Tracktion clamps clips at 0 s, so the click stem cannot hold a count-in that
    starts before bar 1 -- the clicks were dropped and Record was silent until the
    downbeat. Now they are sent as a one-shot the moment recording starts, for a
    sung take and an instrument (MIDI-only) take alike."""
    import base64

    from acapella.core.timebase import TempoMap
    from tests.test_realtime_engine import make_client, sent

    tm = TempoMap.constant(120.0, 4, 4) if hasattr(TempoMap, "constant") else TempoMap()
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        sr = int(engine.sample_rate)
        engine.click_gain = 0.5
        engine.set_click_from_tempo(tm, 32.0, count_in_bars=2, count_in_from_beat=0.0)
        lead = tm.beat_to_time(8.0)
        from_frame = -int(round(lead * sr))
        kw = {"midi": True, "channels": 0} if midi_only else {}
        engine.start_record(tmp_path / "take.wav", from_frame, **kw)

        previews = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "preview"]
        assert previews, "the count-in was never sent to the server"
        audio = np.frombuffer(base64.b64decode(previews[-1]["data"]), dtype=np.float32)
        onsets = _onsets(audio, sr)
        assert len(onsets) == 8, f"two bars of four: {len(onsets)} clicks"
        beat = tm.beat_to_time(1.0) * sr
        assert np.allclose(np.diff(onsets), beat, atol=sr * 0.003), "evenly on the beat"
        # The last click is one beat before the downbeat (where the take starts),
        # give or take the few ms the client trims for the transport already rolling.
        assert abs((len(audio) - engine._click_len) - onsets[-1] - beat) < sr * 0.02
        # The accent is on each bar's first beat.
        peaks = [np.abs(audio[o:o + 200]).max() for o in onsets]
        assert peaks[0] > peaks[1] and peaks[4] > peaks[5]
    finally:
        engine.close()


def test_the_realtime_click_stem_survives_a_count_in_only_click(tmp_path):
    """All-negative positions (metronome off, count-in on) once made a stem of
    negative length."""
    from acapella.core.timebase import TempoMap
    from tests.test_realtime_engine import make_client

    tm = TempoMap.constant(120.0, 4, 4) if hasattr(TempoMap, "constant") else TempoMap()
    engine = make_client(tmp_path)
    try:
        engine.open(attempts=1)
        engine.set_click_from_tempo(tm, 32.0, count_in_bars=2, count_in_from_beat=0.0,
                                    song_clicks=False)
        assert engine._click_sent
    finally:
        engine.close()
