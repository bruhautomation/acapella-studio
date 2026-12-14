"""A windowed render must agree with the full one.

This is the bug family this renderer keeps producing, and every instance has
been silent -- plausible level, wrong audio:

* a windowed part written at the clip's offset wrote 7% of its samples;
* writing it at the window's start instead left the total level identical and
  slid every note early;
* harmony voices reached the full render and not the windowed one, so an extra
  voice appeared or vanished depending on how much you were listening to.

So rather than another one-off test, this asserts the property directly: for
any clip and any window, `clip_audio_window(clip, a, b)` should carry the same
audio as the matching stretch of `clip_audio(clip)`.

Compared by energy *profile* rather than sample by sample. The window's edges
are approximate by design -- the effects and the grain train both start cold at
the margin -- and comparing totals is exactly what hid the placement bug. A
per-block profile catches material that has moved, which is the failure that
matters.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

SCALE = (60, 62, 64, 65, 67, 69, 71, 72)
#: Ignore this much at each end of the window: the grain train and the effects
#: start cold there, and the docstring on clip_audio_window says so.
EDGE_SECONDS = 0.06
#: Energy is compared in blocks this long.
BLOCK_SECONDS = 0.02


def phrase(count: int = 8) -> np.ndarray:
    return np.concatenate([
        voice_like(float(midi_to_hz(SCALE[i % len(SCALE)])), 0.45, sr=SR)
        for i in range(count)
    ])


def profile(audio: np.ndarray) -> np.ndarray:
    """Energy per short block -- where the sound is, not just how much."""
    mono = audio.mean(axis=1) if audio.ndim > 1 else np.asarray(audio)
    step = max(1, int(BLOCK_SECONDS * SR))
    blocks = len(mono) // step
    if blocks == 0:
        return np.zeros(0)
    view = mono[: blocks * step].reshape(blocks, step)
    return np.sqrt(np.mean(np.square(view), axis=1))


def assert_agrees(windowed: np.ndarray, full: np.ndarray, what: str) -> None:
    edge = int(EDGE_SECONDS * SR)
    shared = min(len(windowed), len(full))
    assert shared > 4 * edge, f"{what}: too little overlap to compare"

    a = profile(windowed[edge:shared - edge])
    b = profile(full[edge:shared - edge])
    size = min(len(a), len(b))
    a, b = a[:size], b[:size]
    assert size > 4, f"{what}: not enough blocks to compare"

    reference = float(np.sqrt(np.mean(np.square(b))))
    assert reference > 1e-6, f"{what}: the full render is silent here"

    error = float(np.sqrt(np.mean(np.square(a - b))))
    assert error < 0.35 * reference, (
        f"{what}: the windowed render differs by {error / reference:.0%} "
        f"of the signal -- material has moved or gone missing"
    )


def edited_clip(tmp_path, **edits):
    """A clip with enough going on that the windowed path is taken."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, phrase())
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    assert len(analysis.notes) >= 4

    note = analysis.notes[len(analysis.notes) // 2]
    edit = clip.note_edit(note_key_for(analysis, note))
    for field, value in edits.items():
        setattr(edit, field, value)
    return studio, clip, analysis, note


def compare(studio, clip, low: float, high: float, what: str) -> None:
    # A fresh renderer for the window: it refuses once the whole clip is cached.
    windowed = Renderer(studio.session).clip_audio_window(clip, low, high)
    assert windowed is not None, f"{what}: the clip should have been windowed"

    full = Renderer(studio.session).clip_audio(clip)
    lo, hi = int(low * SR), int(high * SR)
    assert_agrees(windowed, full[lo:hi], what)


# --------------------------------------------------------------------------
@pytest.mark.parametrize("edits,what", [
    ({"pitch": 2.0}, "a retuned note"),
    ({"pitch": -1.0}, "a note pulled down"),
    ({"gain_db": -6.0}, "a quietened note"),
    ({"formant": 4.0}, "a formant shift"),
    ({"harmonies": [7.0]}, "a harmony voice"),
    ({"pitch": 1.0, "gain_db": 3.0}, "pitch and level together"),
])
def test_the_window_matches_the_whole_clip(tmp_path, edits, what):
    studio, clip, _analysis, note = edited_clip(tmp_path, **edits)
    middle = (note.start + note.end) / 2.0
    compare(studio, clip, max(0.0, middle - 0.3), middle + 0.3, what)


def test_a_window_early_in_the_clip_matches(tmp_path):
    studio, clip, _analysis, _note = edited_clip(tmp_path, pitch=2.0)
    compare(studio, clip, 0.0, 0.6, "the opening")


def test_a_window_over_a_note_boundary_matches(tmp_path):
    """Where two notes meet is where a misplacement shows up first."""
    studio, clip, analysis, _note = edited_clip(tmp_path, pitch=2.0)
    first, second = analysis.notes[1], analysis.notes[2]
    seam = (first.end + second.start) / 2.0
    compare(studio, clip, max(0.0, seam - 0.35), seam + 0.35, "a note boundary")


def test_two_windows_of_the_same_clip_do_not_disagree(tmp_path):
    """Neighbouring windows must line up with each other, not just the whole."""
    studio, clip, _analysis, note = edited_clip(tmp_path, pitch=2.0)
    middle = (note.start + note.end) / 2.0
    compare(studio, clip, max(0.0, middle - 0.5), middle + 0.1, "the earlier window")
    compare(studio, clip, max(0.0, middle - 0.1), middle + 0.5, "the later window")


def test_a_window_past_the_end_of_a_retimed_clip_matches(tmp_path):
    """The last window of a clip that got *longer* than its recording.

    None of the cases above builds a time map -- they are all pitch, level,
    formant and harmony -- so none of them could see this: `clip_audio_window`
    is asked for a range in the clip's *output* time and clamped it against
    `source.size / sr`, the *input* duration. With every note slid +250 ms those
    differ, so every window reaching past the recording's length came back short
    and `_render_track_uncached` wrote silence for the rest: 0.100 s of audio
    where 0.350 s was asked for, and 200 ms of singing simply absent from the
    preview until the full render landed behind it.
    """
    studio = make(tmp_path)
    _take, clip = add_audio(studio, phrase())
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    assert len(analysis.notes) >= 4
    for note in analysis.notes:
        clip.note_edit(note_key_for(analysis, note)).time = 0.25

    renderer = Renderer(studio.session)
    source_seconds = renderer.clip_source(clip).size / SR
    full = renderer.clip_audio(clip)
    grew = len(full) / SR - source_seconds
    assert grew > 0.2, "every note slid later, so the output has to be longer"

    # A window whose end lands past the recording's own duration -- exactly the
    # stretch the clamp used to throw away.
    high = source_seconds + grew * 0.5
    low = high - 0.6
    windowed = Renderer(studio.session).clip_audio_window(clip, low, high)
    assert windowed is not None, "the clip should have been windowed"
    assert len(windowed) == pytest.approx(int(0.6 * SR), abs=4), (
        f"asked for 0.600 s of output and got {len(windowed) / SR:.3f} s"
    )
    assert_agrees(windowed, full[int(low * SR):int(high * SR)], "the stretched tail")


def test_an_untouched_clip_declines_to_window(tmp_path):
    """Not a bug: with nothing to process, slicing the source is free."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, phrase())
    clip.correction = CorrectionSettings(enabled=False)
    assert Renderer(studio.session).clip_audio_window(clip, 0.5, 1.0) is None
