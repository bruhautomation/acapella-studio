"""Splicing a partial re-render into the playing mix must not click.

The audio callback reads the mix without a lock -- as it must, since an audio
thread cannot wait on one -- so a patch lands underneath a read already in
progress. Two things make that audible: the abrupt swap itself, and the fact
that a partial render begins with a cold master chain, so its first samples do
not match what they replace. This fires on every edit made while playing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import AudioEngine  # noqa: E402

SR = 48000


@pytest.fixture
def engine():
    made = AudioEngine(sample_rate=SR)
    yield made
    made.close()


def flat(frames: int, value: float) -> np.ndarray:
    return np.full((frames, 2), value, dtype=np.float32)


def biggest_step(block: np.ndarray) -> float:
    mono = block.mean(axis=1)
    return float(np.max(np.abs(np.diff(mono)))) if mono.size > 1 else 0.0


# --------------------------------------------------------------------------
def test_a_patch_replaces_the_middle(engine):
    engine.set_mix(flat(SR, 0.2))
    engine.patch_mix(1000, flat(2000, 0.9))

    mix = engine._mix
    assert mix[1500].mean() == pytest.approx(0.9, abs=0.01), "the middle is new"
    assert mix[500].mean() == pytest.approx(0.2, abs=0.01), "before it is untouched"
    assert mix[4000].mean() == pytest.approx(0.2, abs=0.01), "after it is untouched"


def test_the_seams_do_not_step(engine):
    """The fault: 0.2 to 0.9 in one sample, twice, on every edit."""
    engine.set_mix(flat(SR, 0.2))
    engine.patch_mix(1000, flat(2000, 0.9))

    around_start = engine._mix[900:1200]
    around_end = engine._mix[2900:3200]
    assert biggest_step(around_start) < 0.05, "the leading seam clicks"
    assert biggest_step(around_end) < 0.05, "the trailing seam clicks"


def test_the_whole_patched_region_is_smooth(engine):
    engine.set_mix(flat(SR, 0.2))
    engine.patch_mix(1000, flat(2000, 0.9))
    assert biggest_step(engine._mix[:6000]) < 0.05


def test_it_still_gets_there(engine):
    """A crossfade that never reaches the new material would be no fix at all."""
    engine.set_mix(flat(SR, 0.2))
    engine.patch_mix(1000, flat(4000, 0.9))

    middle = engine._mix[2500:3500].mean()
    assert middle == pytest.approx(0.9, abs=0.01)


def test_a_patch_at_the_very_start_is_safe(engine):
    engine.set_mix(flat(SR, 0.2))
    engine.patch_mix(0, flat(1000, 0.9))
    assert engine._mix[500].mean() == pytest.approx(0.9, abs=0.05)


def test_a_patch_running_past_the_end_is_clipped(engine):
    engine.set_mix(flat(1000, 0.2))
    engine.patch_mix(800, flat(4000, 0.9))
    assert len(engine._mix) == 1000, "the mix must not grow"


def test_a_patch_beyond_the_end_does_nothing(engine):
    engine.set_mix(flat(1000, 0.2))
    engine.patch_mix(5000, flat(100, 0.9))
    assert engine._mix.mean() == pytest.approx(0.2, abs=0.01)


def test_a_tiny_patch_is_safe(engine):
    """Shorter than the crossfade itself: must not raise or overrun."""
    engine.set_mix(flat(SR, 0.2))
    engine.patch_mix(1000, flat(4, 0.9))
    assert len(engine._mix) == SR


def test_an_empty_patch_does_nothing(engine):
    engine.set_mix(flat(1000, 0.2))
    engine.patch_mix(100, np.zeros((0, 2), dtype=np.float32))
    assert engine._mix.mean() == pytest.approx(0.2, abs=0.01)


def test_patching_an_empty_mix_does_nothing(engine):
    engine.set_mix(None)
    engine.patch_mix(0, flat(100, 0.9))
    assert engine.mix_frames <= 1


def test_the_fade_is_short_enough_to_be_inaudible(engine):
    assert engine._patch_fade_frames <= int(SR * 0.01)
