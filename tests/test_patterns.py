"""Playing a pattern back from where it has been painted.

The property that matters most is tested first rather than discovered later:
a windowed render must match the same stretch of a full one. That bug family
has turned up three times in this renderer already, always silently.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import DrumHit, Pattern, PatternClip  # noqa: E402
from acapella.core.timebase import TempoMap  # noqa: E402
from acapella.dsp import drums, patterns  # noqa: E402

SR = 48000


def tempo(bpm: float = 120.0) -> TempoMap:
    tm = TempoMap()
    tm.events[0].bpm = bpm
    return tm


def pattern(*hits, bars: int = 1, strength: float = 1.0, swing: float = 0.0) -> Pattern:
    return Pattern(
        bars=bars, grid_division=16, strength=strength, swing=swing,
        hits=[DrumHit(beat=b, lane=lane, velocity=v) for b, lane, v in hits],
    )


def onset_frames(audio: np.ndarray) -> list[int]:
    """Where sound starts after silence -- enough to check placement."""
    loud = np.abs(audio) > 1e-4
    starts = np.nonzero(loud & ~np.concatenate([[False], loud[:-1]]))[0]
    merged: list[int] = []
    for s in starts:
        if not merged or s - merged[-1] > SR // 50:
            merged.append(int(s))
    return merged


# --------------------------------------------------------------------------
# Where hits land
# --------------------------------------------------------------------------
def test_a_hit_on_the_downbeat_plays_at_the_clip_start():
    p = pattern((0.0, "kick", 1.0))
    clip = PatternClip(pattern_id=p.id, start_beat=2.0, length_beats=4.0)
    tm = tempo(120.0)
    audio = patterns.render_clip(p, clip, tm, SR, 0, int(4.0 * SR))
    expected = int(round(tm.beat_to_time(2.0) * SR))
    assert onset_frames(audio)[0] == pytest.approx(expected, abs=2)


def test_a_late_hit_is_played_on_the_grid():
    p = pattern((1.06, "snare", 1.0))           # performed a touch late
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(1.0)


def test_no_strength_plays_it_as_performed():
    p = pattern((1.06, "snare", 1.0), strength=0.0)
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(1.06)


def test_half_strength_plays_it_half_way():
    p = pattern((1.08, "snare", 1.0), strength=0.5)
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(1.04)


def test_swing_delays_the_offbeat_sixteenths():
    p = pattern((0.25, "hat", 1.0), swing=0.3)
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(0.25 + 0.25 * 0.3)


def test_changing_the_grid_needs_no_new_take():
    """Quantizing is applied on playback, never written into the hits."""
    p = pattern((1.06, "snare", 1.0))
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(1.0)
    p.strength = 0.0
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(1.06)
    assert p.hits[0].beat == pytest.approx(1.06), "the performance is untouched"


def test_an_early_downbeat_plays_on_the_downbeat_not_at_the_end():
    """Wrapping the raw beat would send a slightly early "b" to beat 3.99."""
    p = pattern((-0.03, "kick", 1.0))
    assert patterns.positions(p, 4.0)[0][0] == pytest.approx(0.0)


def test_a_hit_well_before_the_downbeat_is_outside_the_pattern():
    """Not wrapped round as a pickup: see the resizing tests below for why."""
    p = pattern((-0.25, "snare", 1.0))
    assert patterns.positions(p, 4.0) == []


def test_shortening_a_pattern_hides_what_no_longer_fits():
    """Bar two must not be folded on top of bar one."""
    p = pattern((0.0, "kick", 1.0), (5.0, "snare", 1.0), bars=2)
    p.bars = 1
    assert [lane for _b, lane, _v in patterns.positions(p, 4.0)] == ["kick"]


def test_lengthening_it_again_brings_the_hidden_hits_back():
    """Resizing is non-destructive: nothing was deleted, only not played."""
    p = pattern((0.0, "kick", 1.0), (5.0, "snare", 1.0), bars=2)
    p.bars = 1
    p.bars = 2
    beats = [b for b, _l, _v in patterns.positions(p, 8.0)]
    assert beats == pytest.approx([0.0, 5.0])


# --------------------------------------------------------------------------
# Looping
# --------------------------------------------------------------------------
def test_a_longer_placement_loops_the_pattern():
    p = pattern((0.0, "kick", 1.0), (2.0, "snare", 1.0))
    beats = [b for b, _l, _v in patterns.positions(p, 12.0)]
    assert beats == pytest.approx([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])


def test_a_shorter_placement_stops_triggering_at_its_end():
    p = pattern((0.0, "kick", 1.0), (3.0, "snare", 1.0))
    lanes = [lane for _b, lane, _v in patterns.positions(p, 2.0)]
    assert lanes == ["kick"], "the snare at beat 3 is past the end"


def test_a_partial_final_loop_plays_only_what_fits():
    p = pattern((0.0, "kick", 1.0), (3.0, "snare", 1.0))
    beats = [b for b, _l, _v in patterns.positions(p, 6.0)]
    assert beats == pytest.approx([0.0, 3.0, 4.0])


def test_a_two_bar_pattern_loops_every_two_bars():
    p = pattern((0.0, "kick", 1.0), (6.0, "snare", 1.0), bars=2)
    beats = [b for b, _l, _v in patterns.positions(p, 16.0)]
    assert beats == pytest.approx([0.0, 6.0, 8.0, 14.0])


# --------------------------------------------------------------------------
# The sound
# --------------------------------------------------------------------------
def test_velocity_scales_the_hit():
    tm = tempo()
    loud = patterns.render_clip(pattern((0.0, "snare", 1.0)),
                                PatternClip(length_beats=4.0), tm, SR, 0, SR)
    soft = patterns.render_clip(pattern((0.0, "snare", 0.25)),
                                PatternClip(length_beats=4.0), tm, SR, 0, SR)
    assert np.max(np.abs(soft)) == pytest.approx(np.max(np.abs(loud)) * 0.25, rel=1e-3)


def test_a_muted_placement_is_silent():
    p = pattern((0.0, "kick", 1.0))
    clip = PatternClip(length_beats=4.0, mute=True)
    assert not np.any(patterns.render_clip(p, clip, tempo(), SR, 0, SR))


def test_an_empty_pattern_is_silent():
    assert not np.any(patterns.render_clip(pattern(), PatternClip(), tempo(), SR, 0, SR))


def test_a_lane_that_does_not_exist_is_skipped_not_fatal():
    """A project from a newer build might name a drum this one lacks."""
    p = pattern((0.0, "kick", 1.0))
    p.hits.append(DrumHit(beat=1.0, lane="cowbell"))
    assert [lane for _b, lane, _v in patterns.positions(p, 4.0)] == ["kick"]


def test_the_kit_is_what_plays():
    p = pattern((0.0, "hat", 1.0))
    audio = patterns.render_clip(p, PatternClip(length_beats=4.0), tempo(), SR, 0, SR)
    hat = drums.voice("hat", SR)
    assert np.allclose(audio[: hat.size], hat)


# --------------------------------------------------------------------------
# Windowed renders agree with full ones
# --------------------------------------------------------------------------
@pytest.mark.parametrize("window_start_beat", [0.0, 0.9, 1.5, 3.2, 5.0])
def test_a_window_matches_the_same_stretch_of_the_full_render(window_start_beat):
    """Sample for sample, including hits that started before the window."""
    p = pattern((0.0, "kick", 1.0), (0.75, "open_hat", 0.8), (1.0, "snare", 1.0),
                (1.5, "hat", 0.6), (3.0, "open_hat", 1.0), strength=0.8, swing=0.2)
    p.hits.append(DrumHit(beat=2.06, lane="snare", velocity=0.7))
    clip = PatternClip(start_beat=1.0, length_beats=8.0)
    tm = tempo(97.0)

    full = patterns.render_clip(p, clip, tm, SR, 0, int(8.0 * SR))
    start = int(round(tm.beat_to_time(window_start_beat) * SR))
    length = int(0.7 * SR)
    window = patterns.render_clip(p, clip, tm, SR, start, length)

    assert np.array_equal(window, full[start:start + length])


def test_an_open_hat_ringing_into_a_window_is_not_dropped():
    """The specific way a naive renderer would get the property wrong."""
    p = pattern((0.0, "open_hat", 1.0))
    clip = PatternClip(length_beats=4.0)
    tm = tempo()
    begins_inside_the_ring = int(0.1 * SR)
    window = patterns.render_clip(p, clip, tm, SR, begins_inside_the_ring, SR // 10)
    assert np.max(np.abs(window)) > 0.01, "the tail of the hat went missing"
