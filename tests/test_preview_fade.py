"""Replacing an audition must not click.

Dragging a note auditions about twelve times a second and scrubbing fires a
grain every 80 ms, so previews are almost always replaced *mid-flight*. The
audition's own 6 ms taper only helps a buffer allowed to reach its end, and one
being replaced never is -- it used to be dropped at whatever amplitude it had
reached, which is a click every single time.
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


def steady(seconds: float = 0.5, value: float = 0.8) -> np.ndarray:
    """Deliberately not tapered: every sample at full level.

    A buffer that is already silent at the edges would hide the very fault
    these tests are about.
    """
    return np.full((int(seconds * SR), 2), value, dtype=np.float32)


def pull(engine: AudioEngine, frames: int) -> np.ndarray:
    out = np.zeros((frames, 2), dtype=np.float32)
    engine._mix_preview(out, frames)
    return out


def biggest_step(block: np.ndarray) -> float:
    """The largest jump between one sample and the next."""
    mono = block.mean(axis=1)
    return float(np.max(np.abs(np.diff(mono)))) if mono.size > 1 else 0.0


# --------------------------------------------------------------------------
def test_a_preview_plays(engine):
    engine.preview(steady())
    block = pull(engine, 256)
    assert np.max(np.abs(block)) > 0.5


def test_replacing_one_mid_flight_does_not_jump(engine):
    """The fault: the outgoing buffer used to stop dead at full amplitude."""
    engine.preview(steady(value=0.8))
    pull(engine, 512)                       # get it going, well short of the end

    engine.preview(np.zeros((int(0.5 * SR), 2), dtype=np.float32))
    block = pull(engine, 512)

    # It has to come down, and come down smoothly rather than in one step.
    assert np.max(np.abs(block)) > 0.0, "the old preview should still be audible"
    assert biggest_step(block) < 0.05, "a step that size is the click"


def test_the_outgoing_preview_actually_fades_to_nothing(engine):
    engine.preview(steady(value=0.8))
    pull(engine, 512)
    engine.preview(None)

    faded = pull(engine, engine._preview_tail_frames + 64)
    mono = np.abs(faded.mean(axis=1))
    assert mono[0] > 0.1, "it starts where the old one was"
    assert mono[-1] == pytest.approx(0.0, abs=1e-6), "and ends at silence"


def test_stopping_a_preview_fades_it_too(engine):
    engine.preview(steady(value=0.8))
    pull(engine, 512)
    engine.stop_preview()

    block = pull(engine, 256)
    assert np.max(np.abs(block)) > 0.0, "stop is a fade, not a guillotine"
    assert biggest_step(block) < 0.05


def test_the_fade_is_short_enough_not_to_pile_up(engine):
    """Twelve auditions a second must not sound like a chord."""
    assert engine._preview_tail_frames <= int(SR * 0.02)


def test_the_tail_runs_out_and_stops(engine):
    """Drained in blocks, the way the callback actually asks for it."""
    engine.preview(steady(value=0.8))
    pull(engine, 512)
    engine.preview(None)

    block = 128
    for _ in range(engine._preview_tail_frames // block + 3):
        pull(engine, block)

    assert engine._preview_tail is None
    assert np.max(np.abs(pull(engine, 256))) == 0.0


def test_a_replacement_is_still_heard(engine):
    """Fading the old one must not swallow the new one."""
    engine.preview(steady(value=0.8))
    pull(engine, 512)
    engine.preview(steady(value=0.5))

    block = pull(engine, engine._preview_tail_frames + 512)
    assert np.max(np.abs(block[-256:])) == pytest.approx(0.5, abs=0.05)


def test_repeated_replacement_never_steps(engine):
    """What a drag actually does: replace, over and over, part-way through."""
    engine.preview(steady(value=0.8))
    worst = 0.0
    for _ in range(12):
        pull(engine, 128)                   # part-way, never to the end
        engine.preview(steady(value=0.8))
        worst = max(worst, biggest_step(pull(engine, 128)))
    assert worst < 0.05, f"still clicking: biggest jump {worst:.3f}"


def test_a_preview_shorter_than_the_tail_is_safe(engine):
    engine.preview(np.full((16, 2), 0.8, dtype=np.float32))
    pull(engine, 8)
    engine.preview(steady())                # must not raise or overrun
    assert pull(engine, 64).shape == (64, 2)
