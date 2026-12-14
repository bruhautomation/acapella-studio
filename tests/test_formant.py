"""Formants per note -- changing a note's vowel character, not its pitch.

Formants are the resonances that make a voice sound like that voice. Shifting
them moves the colour of a note while the pitch stays put, which is what
Melodyne's formant tool does. Measured here as the spectral centroid of the
rendered note, with the pitch checked alongside to prove it did not move.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, NoteEdit  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import hz_to_midi, midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import Renderer, note_formant_curve  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_hand_edits import render  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

HELD = 1.2


def two_notes(tmp_path):
    studio = make(tmp_path)
    audio = np.concatenate([
        voice_like(float(midi_to_hz(60)), HELD, sr=SR),
        np.zeros(int(SR * 0.12), dtype=np.float32),
        voice_like(float(midi_to_hz(62)), HELD, sr=SR),
    ])
    _take, clip = add_audio(studio, audio)
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    notes = sorted(analysis.notes, key=lambda n: n.start)
    assert len(notes) >= 2, f"expected two notes, got {len(notes)}"
    return studio, clip, analysis, notes[0], notes[1]


def inside(note) -> tuple[float, float]:
    return note.start + 0.2, note.end - 0.2


def centroid(audio, start_s: float, end_s: float) -> float:
    """Where the energy sits, in Hz -- a plain proxy for vowel colour."""
    seg = audio[int(start_s * SR):int(end_s * SR)]
    seg = seg.mean(axis=1) if seg.ndim > 1 else seg
    if seg.size < 64:
        return 0.0
    spectrum = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
    freqs = np.fft.rfftfreq(seg.size, 1.0 / SR)
    return float((spectrum * freqs).sum() / max(spectrum.sum(), 1e-9))


def pitch(audio, start_s: float, end_s: float) -> float:
    seg = audio[int(start_s * SR):int(end_s * SR)]
    seg = seg.mean(axis=1) if seg.ndim > 1 else seg
    hz = an.analyze_f0(seg, SR).median_hz()
    return float(hz_to_midi(hz)) if hz > 0 else float("nan")


# --------------------------------------------------------------------------
# The sound
# --------------------------------------------------------------------------
def shifted(studio, clip, key, semitones):
    """Two renders that differ *only* in one note's formant.

    The baseline sets an inaudible 0.001 semitones rather than nothing at all,
    so that both renders go through PSOLA. Any pitch, timing or formant edit
    currently resynthesises the whole clip, which colours it slightly
    everywhere; comparing against the raw take would charge that colouration to
    the formant tool and flatter it.
    """
    clip.note_edit(key).formant = 0.001
    before = render(studio)
    clip.note_edits[key].formant = semitones
    return before, render(studio)


def test_raising_a_notes_formants_brightens_it_without_moving_the_pitch(tmp_path):
    studio, clip, analysis, first, _second = two_notes(tmp_path)
    before, after = shifted(studio, clip, note_key_for(analysis, first), 5.0)

    assert centroid(after, *inside(first)) > centroid(before, *inside(first)) * 1.10
    assert pitch(after, *inside(first)) == pytest.approx(
        pitch(before, *inside(first)), abs=0.3
    ), "the note must not move in pitch"


def test_lowering_a_notes_formants_darkens_it(tmp_path):
    studio, clip, analysis, first, _second = two_notes(tmp_path)
    before, after = shifted(studio, clip, note_key_for(analysis, first), -5.0)
    assert centroid(after, *inside(first)) < centroid(before, *inside(first)) * 0.92


def test_the_neighbouring_note_is_left_alone(tmp_path):
    studio, clip, analysis, first, second = two_notes(tmp_path)
    before, after = shifted(studio, clip, note_key_for(analysis, first), 6.0)
    assert centroid(after, *inside(second)) == pytest.approx(
        centroid(before, *inside(second)), rel=0.06
    )


def test_no_formant_edits_means_no_formant_work(tmp_path):
    """Nothing set: the render must be untouched, not merely similar."""
    studio, clip, analysis, first, _second = two_notes(tmp_path)
    before = render(studio)
    clip.note_edit(note_key_for(analysis, first)).formant = 0.0
    clip.prune_note_edits()
    assert np.array_equal(render(studio), before)


def test_the_clip_wide_formant_shift_still_works(tmp_path):
    studio, clip, analysis, first, _second = two_notes(tmp_path)
    before = render(studio)
    clip.correction.formant_shift = 5.0
    clip.correction.preserve_formants = True
    after = render(studio)
    assert centroid(after, *inside(first)) > centroid(before, *inside(first)) * 1.10


# --------------------------------------------------------------------------
# The curve handed to PSOLA
# --------------------------------------------------------------------------
def test_the_curve_is_flat_where_nothing_was_edited(tmp_path):
    studio, clip, analysis, first, second = two_notes(tmp_path)
    clip.note_edit(note_key_for(analysis, first)).formant = 4.0
    times, values = note_formant_curve(analysis, clip.note_edits)

    assert times is not None and values.shape == times.shape
    middle = int((first.start + first.duration / 2) / 0.005)
    assert values[middle] == pytest.approx(4.0, abs=0.2)

    away = int((second.start + second.duration / 2) / 0.005)
    assert values[away] == pytest.approx(0.0, abs=0.05)
    # The take opens on the edited note, so the curve rightly starts at its
    # value; what matters is that it returns to nothing once the note is over.
    assert values[-1] == pytest.approx(0.0, abs=0.05)


def test_an_untouched_clip_gets_no_curve_at_all(tmp_path):
    _studio, clip, analysis, _first, _second = two_notes(tmp_path)
    assert note_formant_curve(analysis, clip.note_edits) == (None, None)


def test_the_curve_does_not_jump_between_frames(tmp_path):
    """Steps sharp enough to click are what the taper is there to prevent."""
    _studio, clip, analysis, first, _second = two_notes(tmp_path)
    clip.note_edit(note_key_for(analysis, first)).formant = 8.0
    _times, values = note_formant_curve(analysis, clip.note_edits)
    assert np.max(np.abs(np.diff(values))) < 4.0


# --------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------
def test_a_formant_edit_is_remembered_and_counted(tmp_path):
    studio, clip, analysis, first, _second = two_notes(tmp_path)
    assert not clip.has_formant_edits()

    key = note_key_for(analysis, first)
    clip.note_edit(key).formant = 3.0
    assert clip.has_formant_edits()
    assert NoteEdit(formant=3.0).touched()
    assert not NoteEdit(formant=3.0).moves_pitch(), "colour is not pitch"

    renderer = Renderer(studio.session)
    before = renderer._clip_key(clip)
    clip.note_edits[key].formant = 4.0
    assert renderer._clip_key(clip) != before, "the cached audio must be dropped"

    studio.save_project()
    reopened = Session.open(studio.session.folder).project.clips[0]
    assert reopened.note_edits[key].formant == 4.0
