"""Turning one sung note into several.

A harmony voice is not an edit to a note, it is an *extra* one: the same
recorded note sounded again at a different pitch, on top of itself. So the
things worth guarding are that it is actually audible at the interval asked
for, that it only touches the notes that asked for it, and that a windowed
render and a full one agree -- a voice that appears only when you are zoomed out
would be the worst kind of bug, because you would not believe it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, NoteEdit  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import Renderer, harmony_spans  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def sung(midi: float, seconds: float = 0.6) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


def two_notes(tmp_path, first: float = 60.0, second: float = 67.0):
    """A clip of two clearly different sung notes, correction off."""
    studio = make(tmp_path)
    audio = np.concatenate([sung(first), sung(second)])
    _take, clip = add_audio(studio, audio)
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    assert len(analysis.notes) >= 2, "the fixture needs two notes to tell apart"
    return studio, clip, analysis


def key_of(analysis, index: int) -> str:
    return note_key_for(analysis, analysis.notes[index])


def tone_energy(audio: np.ndarray, start: float, end: float, midi: float) -> float:
    """How much of this exact pitch is in that stretch.

    A single-bin DFT rather than peak picking, for two reasons learned the hard
    way here. Peak picking against a threshold missed the fundamental entirely
    -- a synthesised voice's harmonics are stronger than its first partial, so
    "the strongest peaks" are not the note. And an octave-tolerant comparison
    cannot tell an added fifth from the note's own third harmonic, which sits
    at exactly that pitch class.

    Used differentially: the same stretch is measured with and without the
    harmony, so resynthesis colouration cancels out and what is left is the
    voice that was added.
    """
    segment = audio[int(start * SR):int(end * SR)]
    if segment.ndim > 1:
        segment = segment.mean(axis=1)
    if segment.size < 64:
        return 0.0
    window = np.hanning(segment.size)
    t = np.arange(segment.size) / SR
    freq = float(midi_to_hz(midi))
    real = float(np.sum(segment * window * np.cos(2.0 * np.pi * freq * t)))
    imag = float(np.sum(segment * window * np.sin(2.0 * np.pi * freq * t)))
    return float(np.hypot(real, imag) / segment.size)


def clip_audio(studio, clip) -> np.ndarray:
    return Renderer(studio.session).clip_audio(clip)


# --------------------------------------------------------------------------
# Which notes asked for what
# --------------------------------------------------------------------------
def test_spans_are_found_for_the_interval_asked_for(tmp_path):
    _studio, clip, analysis = two_notes(tmp_path)
    clip.note_edit(key_of(analysis, 0)).harmonies = [4.0]
    spans = harmony_spans(analysis, clip.note_edits, 4.0)
    assert len(spans) == 1
    assert spans[0][0] == pytest.approx(analysis.notes[0].start, abs=1e-6)


def test_a_different_interval_finds_nothing(tmp_path):
    _studio, clip, analysis = two_notes(tmp_path)
    clip.note_edit(key_of(analysis, 0)).harmonies = [4.0]
    assert harmony_spans(analysis, clip.note_edits, 7.0) == []


def test_intervals_are_collected_once_each(tmp_path):
    _studio, clip, analysis = two_notes(tmp_path)
    clip.note_edit(key_of(analysis, 0)).harmonies = [4.0, 7.0]
    clip.note_edit(key_of(analysis, 1)).harmonies = [7.0]
    assert clip.harmony_intervals() == [4.0, 7.0], "one pass per interval, not per note"


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------
def test_a_harmony_is_a_real_edit(tmp_path):
    """It must survive pruning; an empty list must not."""
    _studio, clip, analysis = two_notes(tmp_path)
    key = key_of(analysis, 0)
    clip.note_edit(key).harmonies = [4.0]
    clip.prune_note_edits()
    assert key in clip.note_edits

    clip.note_edits[key].harmonies = []
    clip.prune_note_edits()
    assert key not in clip.note_edits, "an empty list says nothing"


def test_a_clip_knows_whether_it_has_any(tmp_path):
    _studio, clip, analysis = two_notes(tmp_path)
    assert not clip.has_harmonies()
    clip.note_edit(key_of(analysis, 0)).harmonies = [4.0]
    assert clip.has_harmonies()


def test_a_zero_offset_is_not_a_harmony(tmp_path):
    """Doubling a note at unison is not what the feature is for."""
    edit = NoteEdit(harmonies=[0.0])
    assert not edit.adds_voices()
    assert not edit.touched()


# --------------------------------------------------------------------------
# The audio
# --------------------------------------------------------------------------
def test_the_harmony_is_audible_at_the_interval(tmp_path):
    studio, clip, analysis = two_notes(tmp_path)
    note = analysis.notes[0]
    low, high = note.start + 0.1, note.end - 0.1

    before = clip_audio(studio, clip).copy()
    clip.note_edit(note_key_for(analysis, note)).harmonies = [7.0]
    after = clip_audio(studio, clip)

    assert tone_energy(after, low, high, 67.0) > \
        tone_energy(before, low, high, 67.0) * 3.0, "no fifth was added"
    assert tone_energy(after, low, high, 60.0) > \
        tone_energy(before, low, high, 60.0) * 0.6, "the sung note went missing"


def test_an_unharmonised_note_is_left_alone(tmp_path):
    """The gate must pass the extra voice only where it was asked for.

    Compared sample by sample rather than by looking for a pitch: the main
    audio path is untouched by a harmony, so a note that asked for nothing
    should come back exactly as it went in. That cannot be fooled by the
    note's own harmonics, which a spectral check can be.
    """
    studio, clip, analysis = two_notes(tmp_path)
    second = analysis.notes[1]
    before = clip_audio(studio, clip).copy()

    clip.note_edit(key_of(analysis, 0)).harmonies = [7.0]
    after = clip_audio(studio, clip)

    lo = int((second.start + 0.12) * SR)
    hi = int((second.end - 0.12) * SR)
    assert hi > lo, "the fixture's second note has to be long enough to sample"
    assert np.allclose(before[lo:hi], after[lo:hi], atol=1e-6)


def test_two_intervals_both_sound(tmp_path):
    studio, clip, analysis = two_notes(tmp_path)
    note = analysis.notes[0]
    low, high = note.start + 0.1, note.end - 0.1

    before = clip_audio(studio, clip).copy()
    clip.note_edit(note_key_for(analysis, note)).harmonies = [4.0, 7.0]
    after = clip_audio(studio, clip)

    assert tone_energy(after, low, high, 64.0) > \
        tone_energy(before, low, high, 64.0) * 3.0, "the third is missing"
    assert tone_energy(after, low, high, 67.0) > \
        tone_energy(before, low, high, 67.0) * 3.0, "the fifth is missing"


def test_a_harmony_makes_the_note_louder_not_the_rest(tmp_path):
    studio, clip, analysis = two_notes(tmp_path)
    first, second = analysis.notes[0], analysis.notes[1]
    before = clip_audio(studio, clip)

    clip.note_edit(note_key_for(analysis, first)).harmonies = [7.0]
    after = clip_audio(studio, clip)

    def level(audio, start, end):
        seg = audio[int(start * SR):int(end * SR)]
        return float(np.sqrt(np.mean(np.square(seg)))) if seg.size else 0.0

    grew = level(after, first.start + 0.1, first.end - 0.1)
    kept = level(before, first.start + 0.1, first.end - 0.1)
    assert grew > kept * 1.1, "an added voice should add energy"

    same_after = level(after, second.start + 0.1, second.end - 0.1)
    same_before = level(before, second.start + 0.1, second.end - 0.1)
    assert same_after == pytest.approx(same_before, rel=0.1)


def test_no_harmony_leaves_the_audio_exactly_as_it_was(tmp_path):
    """The feature must cost nothing when it is not used."""
    studio, clip, analysis = two_notes(tmp_path)
    plain = clip_audio(studio, clip)

    clip.note_edit(key_of(analysis, 0)).harmonies = []
    clip.prune_note_edits()
    again = Renderer(studio.session).clip_audio(clip)
    assert np.array_equal(plain, again)


def test_adding_a_harmony_invalidates_the_cached_audio(tmp_path):
    """The de-esser's failure shape: stored perfectly, heard nowhere."""
    studio, clip, analysis = two_notes(tmp_path)
    renderer = Renderer(studio.session)
    before = renderer.clip_audio(clip).copy()

    clip.note_edit(key_of(analysis, 0)).harmonies = [7.0]
    after = renderer.clip_audio(clip)
    assert not np.array_equal(before, after), "the clip key must cover harmonies"


def test_a_windowed_render_has_the_harmony_too(tmp_path):
    """It must not appear or vanish depending on what is being listened to."""
    studio, clip, analysis = two_notes(tmp_path)
    note = analysis.notes[0]
    key = note_key_for(analysis, note)
    middle = (note.start + note.end) / 2.0
    low, high = max(0.0, middle - 0.15), middle + 0.15

    # The baseline needs an edit of its own, or the windowed path refuses the
    # request outright -- with nothing to do, slicing the source is free and it
    # returns None. An inaudible pitch nudge puts both renders through the same
    # resynthesis, so what is left between them is the added voice and not the
    # difference between filtered and unfiltered audio.
    clip.note_edit(key).pitch = 0.001

    # A fresh renderer each time: a window is refused once the whole clip is
    # already cached under its key.
    plain = Renderer(studio.session).clip_audio_window(clip, low, high)
    clip.note_edit(key).harmonies = [7.0]
    harmonised = Renderer(studio.session).clip_audio_window(clip, low, high)

    assert plain is not None and harmonised is not None, "the fixture must window"
    assert tone_energy(harmonised, 0.05, 0.25, 67.0) > \
        tone_energy(plain, 0.05, 0.25, 67.0) * 3.0, "the fifth vanishes when windowed"


def test_the_harmony_follows_a_retuned_note(tmp_path):
    """Move the note and its harmony moves with it, staying a fifth away."""
    studio, clip, analysis = two_notes(tmp_path)
    note = analysis.notes[0]
    low, high = note.start + 0.1, note.end - 0.1
    edit = clip.note_edit(note_key_for(analysis, note))

    edit.pitch = 2.0                      # the sung note goes up a tone
    moved = clip_audio(studio, clip).copy()

    edit.harmonies = [7.0]
    both = clip_audio(studio, clip)

    # A fifth above where the note *now* is, not where it was sung.
    assert tone_energy(both, low, high, 69.0) > \
        tone_energy(moved, low, high, 69.0) * 3.0, "the harmony did not follow"


def test_a_harmony_does_not_click(tmp_path):
    """It is gated in and out, so the seams must not step."""
    studio, clip, analysis = two_notes(tmp_path)
    note = analysis.notes[0]
    clip.note_edit(note_key_for(analysis, note)).harmonies = [7.0]

    audio = clip_audio(studio, clip)
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    step = float(np.max(np.abs(np.diff(mono))))
    assert step < 0.2, f"a step of {step:.3f} at a seam is a click"


def test_it_survives_a_silly_interval(tmp_path):
    studio, clip, analysis = two_notes(tmp_path)
    clip.note_edit(key_of(analysis, 0)).harmonies = [36.0, -36.0]
    audio = clip_audio(studio, clip)
    assert np.all(np.isfinite(audio))


def test_a_harmony_on_a_note_that_is_gone_is_ignored(tmp_path):
    """Keys outlive resegmentation; a stale one must not raise."""
    studio, clip, analysis = two_notes(tmp_path)
    clip.note_edits["999.000"] = NoteEdit(harmonies=[7.0])
    audio = clip_audio(studio, clip)
    assert np.all(np.isfinite(audio))
