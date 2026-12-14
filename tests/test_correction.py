from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import (  # noqa: E402
    CorrectionSettings,
    PitchMode,
    QuantizeMode,
    QuantizeSettings,
)
from acapella.dsp import analysis, correct, psola, quantize  # noqa: E402
from acapella.dsp.analysis import hz_to_midi, midi_to_hz  # noqa: E402
from tests.test_psola import SR, voice_like  # noqa: E402


def phrase(notes: list[tuple[float, float]], gap: float = 0.02) -> np.ndarray:
    """Concatenate (hz, seconds) notes with short silences between them."""
    pieces = []
    for hz, seconds in notes:
        pieces.append(voice_like(hz, seconds))
        pieces.append(np.zeros(int(SR * gap), dtype=np.float32))
    return np.concatenate(pieces)


def median_midi_between(y: np.ndarray, start: float, end: float) -> float:
    seg = y[int(start * SR):int(end * SR)]
    track = analysis.analyze_f0(seg, SR)
    return float(hz_to_midi(track.median_hz()))


def test_flat_and_sharp_notes_are_pulled_into_tune():
    flat = midi_to_hz(57) * 2 ** (-0.42 / 12)      # A3, 42 cents flat
    sharp = midi_to_hz(60) * 2 ** (0.35 / 12)      # C4, 35 cents sharp
    y = phrase([(float(flat), 0.9), (float(sharp), 0.9)])

    clip = analysis.analyze(y, SR)
    assert len(clip.notes) >= 2

    reference = [
        correct.RefNote(0.0, 0.9, 57),
        correct.RefNote(0.92, 1.82, 60),
    ]
    settings = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.0
    )
    result = correct.build_ratio_curve(clip, settings, reference)
    assert result.skipped_notes == 0

    out = psola.process(
        y, SR, clip.f0.times, clip.f0.f0, clip.f0.voiced,
        pitch_ratio_times=result.times, pitch_ratio=result.ratio,
    )

    assert median_midi_between(out, 0.15, 0.8) == pytest.approx(57, abs=0.12)
    assert median_midi_between(out, 1.05, 1.7) == pytest.approx(60, abs=0.12)


def test_strength_half_moves_half_way():
    flat = midi_to_hz(57) * 2 ** (-0.5 / 12)
    y = phrase([(float(flat), 1.0)])
    clip = analysis.analyze(y, SR)
    reference = [correct.RefNote(0.0, 1.0, 57)]

    settings = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=0.5, vibrato_retain=0.0
    )
    result = correct.build_ratio_curve(clip, settings, reference)
    out = psola.process(
        y, SR, clip.f0.times, clip.f0.f0, clip.f0.voiced,
        pitch_ratio_times=result.times, pitch_ratio=result.ratio,
    )
    assert median_midi_between(out, 0.15, 0.9) == pytest.approx(57 - 0.25, abs=0.12)


def test_a_wrong_note_is_left_alone():
    wrong = midi_to_hz(52)                          # a fifth below what is written
    y = phrase([(float(wrong), 0.9)])
    clip = analysis.analyze(y, SR)
    reference = [correct.RefNote(0.0, 0.9, 57)]

    settings = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=1.0, max_shift_semitones=4.0
    )
    result = correct.build_ratio_curve(clip, settings, reference)
    assert result.skipped_notes == 1
    assert np.allclose(result.ratio, 1.0, atol=1e-6)


def test_scale_mode_snaps_to_the_key():
    off = midi_to_hz(61.4)                          # between C#4 and D4
    y = phrase([(float(off), 0.9)])
    clip = analysis.analyze(y, SR)

    settings = CorrectionSettings(
        enabled=True, mode=PitchMode.SCALE, strength=1.0, vibrato_retain=0.0,
        scale_root=0, scale_type="major",
    )
    result = correct.build_ratio_curve(clip, settings)
    out = psola.process(
        y, SR, clip.f0.times, clip.f0.f0, clip.f0.voiced,
        pitch_ratio_times=result.times, pitch_ratio=result.ratio,
    )
    # C major has no C#, so 61.4 belongs to D (62).
    assert median_midi_between(out, 0.15, 0.8) == pytest.approx(62, abs=0.15)


def test_vibrato_survives_correction():
    y = voice_like(float(midi_to_hz(57)) * 2 ** (-0.3 / 12), 1.4, vibrato=0.02)
    clip = analysis.analyze(y, SR)
    reference = [correct.RefNote(0.0, 1.4, 57)]

    settings = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=1.0
    )
    result = correct.build_ratio_curve(clip, settings, reference)
    out = psola.process(
        y, SR, clip.f0.times, clip.f0.f0, clip.f0.voiced,
        pitch_ratio_times=result.times, pitch_ratio=result.ratio,
    )

    track = analysis.analyze_f0(out, SR)
    midi = track.midi[track.voiced]
    midi = midi[np.isfinite(midi)]
    assert np.median(midi) == pytest.approx(57, abs=0.15)
    # Vibrato depth should still be there: peak-to-peak well above a few cents.
    assert float(np.percentile(midi, 90) - np.percentile(midi, 10)) > 0.15


def test_vibrato_can_be_flattened():
    y = voice_like(float(midi_to_hz(57)), 1.4, vibrato=0.02)
    clip = analysis.analyze(y, SR)
    reference = [correct.RefNote(0.0, 1.4, 57)]
    settings = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.0,
        retune_ms=8.0, transition_ms=8.0,
    )
    result = correct.build_ratio_curve(clip, settings, reference)
    out = psola.process(
        y, SR, clip.f0.times, clip.f0.f0, clip.f0.voiced,
        pitch_ratio_times=result.times, pitch_ratio=result.ratio,
    )
    track = analysis.analyze_f0(out, SR)
    midi = track.midi[track.voiced]
    midi = midi[np.isfinite(midi)]
    spread = float(np.percentile(midi, 90) - np.percentile(midi, 10))
    assert spread < 0.2


def test_quantize_moves_a_late_note_earlier():
    y = np.concatenate([
        np.zeros(int(SR * 0.35), dtype=np.float32),      # sung 150 ms late
        voice_like(float(midi_to_hz(57)), 0.8),
    ])
    clip = analysis.analyze(y, SR)
    assert clip.notes

    reference = [correct.RefNote(0.20, 1.0, 57)]
    settings = QuantizeSettings(
        enabled=True, mode=QuantizeMode.MIDI, strength=1.0,
        window_ms=300.0, max_shift_ms=250.0,
    )
    tmap = quantize.build_time_map(clip, settings, reference=reference)
    out = psola.process(
        y, SR, clip.f0.times, clip.f0.f0, clip.f0.voiced, time_map=tmap
    )

    moved = analysis.analyze(out, SR)
    assert moved.notes
    assert moved.notes[0].start == pytest.approx(0.20, abs=0.05)


def test_quantize_respects_strength_and_cap():
    y = np.concatenate([
        np.zeros(int(SR * 0.40), dtype=np.float32),
        voice_like(float(midi_to_hz(57)), 0.8),
    ])
    clip = analysis.analyze(y, SR)
    reference = [correct.RefNote(0.20, 1.0, 57)]

    settings = QuantizeSettings(
        enabled=True, mode=QuantizeMode.MIDI, strength=1.0,
        window_ms=400.0, max_shift_ms=60.0,      # cap the move
    )
    tmap = quantize.build_time_map(clip, settings, reference=reference)
    sung = clip.notes[0].start
    assert float(tmap.to_output(sung)) == pytest.approx(sung - 0.06, abs=0.02)


def test_disabled_settings_are_a_no_op():
    y = phrase([(220.0, 0.5)])
    clip = analysis.analyze(y, SR)
    result = correct.build_ratio_curve(clip, CorrectionSettings(enabled=False))
    assert np.allclose(result.ratio, 1.0)
    tmap = quantize.build_time_map(clip, QuantizeSettings(enabled=False))
    assert np.allclose(tmap.input_times, tmap.output_times)
