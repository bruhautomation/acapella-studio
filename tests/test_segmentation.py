"""Where one sung note ends and the next begins.

The regression these guard: a held note sung with ordinary vibrato came back
as a dozen 90 ms fragments, because each swing of the vibrato looked like a
change of pitch. Every fragment then got tuned to whatever semitone it sat on,
which made correction worse than leaving the take alone.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import midi_to_hz, vibrato_free  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def wobble_fraction(semitones: float) -> float:
    """voice_like wants vibrato as a fraction of the frequency."""
    return 2.0 ** (semitones / 12.0) - 1.0


def sung(midi: float, seconds: float, vibrato_semitones: float = 0.0) -> np.ndarray:
    return voice_like(
        float(midi_to_hz(midi)), seconds, sr=SR,
        vibrato=wobble_fraction(vibrato_semitones),
    )


def notes_in(audio: np.ndarray):
    track = an.analyze_f0(audio, SR)
    return an.segment_notes(track, an.detect_onsets(audio, SR))


# --------------------------------------------------------------------------
# Vibrato is decoration, not a new note
# --------------------------------------------------------------------------
@pytest.mark.parametrize("depth", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_a_held_note_with_vibrato_is_one_note(depth):
    notes = notes_in(sung(60, 1.3, depth))
    assert len(notes) == 1, (
        f"+/-{depth} semitone vibrato came back as {len(notes)} notes: "
        f"{[round(n.duration, 2) for n in notes]}"
    )
    assert notes[0].midi == pytest.approx(60.0, abs=0.3)
    assert notes[0].duration > 1.0


def test_the_note_keeps_its_true_centre_pitch():
    """The median of a vibrato is the note, not the top or bottom of the swing."""
    notes = notes_in(sung(62, 1.2, 0.9))
    assert len(notes) == 1
    assert notes[0].midi == pytest.approx(62.0, abs=0.3)


# --------------------------------------------------------------------------
# Real changes still split
# --------------------------------------------------------------------------
def test_two_notes_a_tone_apart_still_split():
    audio = np.concatenate([sung(60, 0.7, 0.5), sung(62, 0.7, 0.5)])
    notes = notes_in(audio)
    assert len(notes) == 2
    assert notes[0].midi == pytest.approx(60.0, abs=0.3)
    assert notes[1].midi == pytest.approx(62.0, abs=0.3)
    assert notes[1].start == pytest.approx(0.7, abs=0.15), "split at the join"


def test_a_leap_splits_even_with_heavy_vibrato():
    audio = np.concatenate([sung(60, 0.7, 1.0), sung(67, 0.7, 1.0)])
    pitches = [round(n.midi) for n in notes_in(audio)]
    assert 60 in pitches and 67 in pitches


def test_a_rest_between_notes_splits_them():
    audio = np.concatenate([
        sung(60, 0.6, 0.5), np.zeros(int(SR * 0.2), dtype=np.float32), sung(60, 0.6, 0.5),
    ])
    assert len(notes_in(audio)) == 2, "same pitch twice, but two notes"


def test_the_same_note_sung_twice_splits_on_the_re_attack():
    """A short gap, too brief to read as a rest: the onset is what splits it."""
    note = sung(60, 0.6, 0.3)
    audio = np.concatenate([note, np.zeros(int(SR * 0.04), dtype=np.float32), note])
    assert len(notes_in(audio)) == 2


def test_a_dip_in_level_splits_a_repeated_note():
    note = sung(60, 0.5, 0.3)
    audio = np.concatenate([note, note * 0.2, note])
    assert len(notes_in(audio)) >= 2


# --------------------------------------------------------------------------
# Onsets: a change of brightness is not a new note
# --------------------------------------------------------------------------
def test_vibrato_swings_are_not_taken_for_onsets():
    """Vibrato sweeps the harmonics across the formants, so the level wobbles
    once per cycle. Those wobbles used to be read as one onset each."""
    onsets = an.detect_onsets(sung(62, 1.2, 0.9), SR)
    assert len(onsets) <= 1, f"a swing per cycle was taken as an onset: {onsets}"


def test_a_real_re_attack_is_still_an_onset():
    note = sung(60, 0.6, 0.3)
    audio = np.concatenate([note, np.zeros(int(SR * 0.04), dtype=np.float32), note])
    onsets = an.detect_onsets(audio, SR)
    assert any(0.55 < t < 0.75 for t in onsets), f"missed the re-attack: {onsets}"


# --------------------------------------------------------------------------
# The curve the decision is made on
# --------------------------------------------------------------------------
def test_vibrato_free_flattens_a_wobble_but_keeps_the_pitch():
    hop = 0.0058
    t = np.arange(0, 1.2, hop)
    wobbly = 60.0 + 0.8 * np.sin(2 * np.pi * 5.5 * t)
    steady = vibrato_free(wobbly, hop)

    assert np.std(steady) < np.std(wobbly) * 0.25
    assert float(np.median(steady)) == pytest.approx(60.0, abs=0.1)


def test_vibrato_free_still_follows_a_real_change():
    hop = 0.0058
    curve = np.concatenate([np.full(200, 60.0), np.full(200, 62.0)])
    steady = vibrato_free(curve, hop)
    assert steady[20] == pytest.approx(60.0, abs=0.15)
    assert steady[-20] == pytest.approx(62.0, abs=0.15)


def test_vibrato_free_copes_with_gaps_and_tiny_input():
    hop = 0.0058
    with_holes = np.array([60.0, np.nan, 60.2, np.nan, 59.9] * 40)
    assert np.all(np.isfinite(vibrato_free(with_holes, hop)))
    assert vibrato_free(np.array([60.0, 61.0]), hop).size == 2
