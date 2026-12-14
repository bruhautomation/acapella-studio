"""Finding the "s" sounds.

Melodyne separates the pitched part of a vocal from the unpitched part, so a
take can be tuned without shifting its consonants and de-essed precisely. The
measurement that makes this possible is brightness: loudness cannot tell an "s"
from a breath (a loud breath outweighs a quiet sibilant) and voicing reads
*higher* on a quiet sibilant than on a quiet breath.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import (  # noqa: E402
    SIBILANT_BRIGHTNESS,
    brightness_curve,
    find_sibilants,
    midi_to_hz,
    slice_analysis,
)
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

rng = np.random.default_rng(11)


def noise(seconds: float, gain: float, tilt_hz: float, below: float,
          above: float) -> np.ndarray:
    """Noise shaped around ``tilt_hz``, for making an "s" or a breath."""
    n = int(seconds * SR)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spectrum[freqs < tilt_hz] *= below
    spectrum[freqs >= tilt_hz] *= above
    out = np.fft.irfft(spectrum, n)
    return (out / (np.max(np.abs(out)) + 1e-9) * gain).astype(np.float32)


def sibilant(seconds=0.2, gain=0.6) -> np.ndarray:
    return noise(seconds, gain, 4000.0, 0.05, 1.0)


def breath(seconds=0.25, gain=0.4) -> np.ndarray:
    return noise(seconds, gain, 3000.0, 1.0, 0.30)


def vowel(midi=60, seconds=0.6) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


def spans_of(audio) -> list[tuple[float, float]]:
    return an.analyze(audio, SR).sibilants


def covers(spans, moment: float) -> bool:
    return any(lo <= moment <= hi for lo, hi in spans)


# --------------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------------
def median_brightness(audio) -> float:
    track = an.analyze_f0(audio, SR)
    values = brightness_curve(audio, SR, track.times)
    assert values.shape == track.times.shape
    return float(np.median(values))


def test_brightness_orders_the_three_sounds():
    """Vowel, then breath, then sibilant -- with the threshold above the breath.

    Deliberately no assertion on what a breath *measures*: that depends on the
    analysis rate and the window, and pinning it would fix an implementation
    detail that carries no meaning. What matters is the order and which side of
    the threshold each one falls.
    """
    quiet_vowel = median_brightness(vowel())
    a_breath = median_brightness(breath())
    an_ess = median_brightness(sibilant())

    assert quiet_vowel < a_breath < an_ess
    assert an_ess > SIBILANT_BRIGHTNESS
    assert a_breath < SIBILANT_BRIGHTNESS
    assert quiet_vowel < 0.05


def test_the_threshold_has_room_either_side():
    """Real sibilants are messier than synthetic ones, so the margin matters."""
    assert median_brightness(sibilant()) - SIBILANT_BRIGHTNESS > 0.1
    assert SIBILANT_BRIGHTNESS - median_brightness(breath()) > 0.1


def test_an_empty_axis_is_handled():
    assert brightness_curve(sibilant(), SR, np.zeros(0)).size == 0


# --------------------------------------------------------------------------
# Finding them
# --------------------------------------------------------------------------
def test_a_sibilant_between_two_notes_is_found():
    audio = np.concatenate([vowel(60), sibilant(), vowel(62)])
    spans = spans_of(audio)
    assert spans, "the s was missed"
    middle = len(vowel(60)) / SR + 0.1
    assert covers(spans, middle)


def test_a_sung_vowel_is_never_a_sibilant():
    assert spans_of(vowel(60, 1.0)) == []


def test_a_breath_is_not_a_sibilant():
    """The pair that matters: a loud breath must not be de-essed."""
    audio = np.concatenate([vowel(60), breath(0.3, 0.5), vowel(62)])
    middle = len(vowel(60)) / SR + 0.15
    assert not covers(spans_of(audio), middle)


def test_a_quiet_sibilant_is_still_found():
    """Level is no guide: this is quieter than the breath above."""
    audio = np.concatenate([vowel(60), sibilant(0.2, 0.15), vowel(62)])
    middle = len(vowel(60)) / SR + 0.1
    assert covers(spans_of(audio), middle)


def test_silence_is_not_a_sibilant():
    audio = np.concatenate([vowel(60), np.zeros(int(SR * 0.3), dtype=np.float32)])
    assert spans_of(audio) == []


def test_a_click_is_too_short_to_count():
    audio = np.concatenate([vowel(60), sibilant(0.01, 0.6), vowel(62)])
    assert all(hi - lo >= 0.02 for lo, hi in spans_of(audio))


def test_the_span_lines_up_with_the_sound():
    lead = vowel(60)
    audio = np.concatenate([lead, sibilant(0.25), vowel(62)])
    start = len(lead) / SR
    spans = spans_of(audio)
    assert spans
    found = max(spans, key=lambda s: s[1] - s[0])
    assert found[0] == pytest.approx(start, abs=0.08)
    assert found[1] == pytest.approx(start + 0.25, abs=0.08)


# --------------------------------------------------------------------------
# Carried through the analysis
# --------------------------------------------------------------------------
def test_the_analysis_carries_the_spans():
    audio = np.concatenate([vowel(60), sibilant(), vowel(62)])
    analysis = an.analyze(audio, SR)
    assert analysis.sibilants
    assert all(hi > lo for lo, hi in analysis.sibilants)


def test_slicing_a_clip_keeps_the_spans_it_covers():
    lead = vowel(60)
    audio = np.concatenate([lead, sibilant(0.25), vowel(62)])
    whole = an.analyze(audio, SR)
    assert whole.sibilants

    start = len(lead) / SR - 0.1
    part = slice_analysis(whole, start, start + 0.5)
    assert part.sibilants, "the s is inside this clip"
    assert all(lo >= -0.001 for lo, _hi in part.sibilants), "rebased to the clip"


def test_slicing_away_from_the_sibilant_drops_it():
    lead = vowel(60, 1.0)
    audio = np.concatenate([lead, sibilant(0.25), vowel(62)])
    whole = an.analyze(audio, SR)
    assert slice_analysis(whole, 0.0, 0.5).sibilants == []


def test_an_older_analysis_without_spans_still_slices():
    analysis = an.analyze(vowel(60), SR)
    del analysis.sibilants
    part = slice_analysis(analysis, 0.1, 0.4)
    assert part.sibilants == []


def test_the_cache_key_retires_analyses_from_before_this():
    assert an.ANALYSIS_VERSION >= 3


# --------------------------------------------------------------------------
# The detector on its own
# --------------------------------------------------------------------------
def test_the_detector_needs_all_three_signals():
    audio = sibilant(0.3)
    track = an.analyze_f0(audio, SR)
    level = an.level_envelope(audio, SR, track.times)
    bright = brightness_curve(audio, SR, track.times)

    assert find_sibilants(track, level, bright), "bright, unvoiced and audible"
    assert find_sibilants(track, level, np.zeros_like(bright)) == [], "not bright"
    assert find_sibilants(track, np.zeros_like(level), bright) == [], "not audible"


def test_mismatched_curves_are_refused():
    audio = sibilant(0.3)
    track = an.analyze_f0(audio, SR)
    level = an.level_envelope(audio, SR, track.times)
    assert find_sibilants(track, level, np.zeros(3)) == []
