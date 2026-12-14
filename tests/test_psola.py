from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp import analysis, psola  # noqa: E402

SR = 44100


def voice_like(f0: float, seconds: float, sr: int = SR, vibrato: float = 0.0) -> np.ndarray:
    """A crude but pitched vowel: sawtooth through three formant resonances."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    freq = f0 * (1.0 + vibrato * np.sin(2 * np.pi * 5.5 * t))
    phase = 2 * np.pi * np.cumsum(freq) / sr
    saw = np.zeros(n)
    for h in range(1, 24):
        saw += np.sin(h * phase) / h
    saw *= 0.25

    from scipy.signal import butter, sosfilt

    out = np.zeros(n)
    for centre, gain, q in ((730, 1.0, 8), (1090, 0.5, 10), (2440, 0.25, 12)):
        bw = centre / q
        sos = butter(2, [max(20, centre - bw), centre + bw], btype="band",
                     fs=sr, output="sos")
        out += gain * sosfilt(sos, saw)
    out /= np.max(np.abs(out)) + 1e-9
    env = np.minimum(1.0, np.minimum(t, seconds - t) * 40)
    return (out * env * 0.6).astype(np.float32)


def measured_f0(y: np.ndarray, sr: int = SR) -> float:
    track = analysis.analyze_f0(y, sr)
    return track.median_hz()


def test_analysis_finds_the_pitch():
    y = voice_like(220.0, 1.0)
    assert measured_f0(y) == pytest.approx(220.0, rel=0.02)


def test_pitch_shift_up_three_semitones():
    y = voice_like(200.0, 1.2)
    track = analysis.analyze_f0(y, SR)
    ratio = np.full(track.times.size, 2 ** (3 / 12))

    out = psola.process(
        y, SR, track.times, track.f0, track.voiced,
        pitch_ratio_times=track.times, pitch_ratio=ratio,
    )
    assert len(out) == pytest.approx(len(y), rel=0.02)
    assert measured_f0(out) == pytest.approx(200.0 * 2 ** (3 / 12), rel=0.03)


def test_pitch_shift_down_keeps_length():
    y = voice_like(300.0, 1.0)
    track = analysis.analyze_f0(y, SR)
    ratio = np.full(track.times.size, 2 ** (-4 / 12))

    out = psola.process(
        y, SR, track.times, track.f0, track.voiced,
        pitch_ratio_times=track.times, pitch_ratio=ratio,
    )
    assert measured_f0(out) == pytest.approx(300.0 * 2 ** (-4 / 12), rel=0.03)
    assert len(out) == pytest.approx(len(y), rel=0.02)


def test_time_stretch_keeps_pitch():
    y = voice_like(220.0, 1.0)
    track = analysis.analyze_f0(y, SR)
    duration = len(y) / SR
    tmap = psola.TimeMap(
        output_times=np.array([0.0, duration * 1.5]),
        input_times=np.array([0.0, duration]),
    )

    out = psola.process(y, SR, track.times, track.f0, track.voiced, time_map=tmap)
    assert len(out) / SR == pytest.approx(duration * 1.5, rel=0.02)
    assert measured_f0(out) == pytest.approx(220.0, rel=0.03)


def test_identity_pass_is_close_to_the_original():
    y = voice_like(200.0, 0.8)
    track = analysis.analyze_f0(y, SR)
    out = psola.process(y, SR, track.times, track.f0, track.voiced)

    assert len(out) == pytest.approx(len(y), rel=0.02)
    n = min(len(out), len(y))
    ref, got = y[:n], out[:n]
    # PSOLA re-lays grains, so compare energy and pitch rather than samples.
    assert measured_f0(got) == pytest.approx(measured_f0(ref), rel=0.02)
    rms_ref = np.sqrt(np.mean(ref ** 2))
    rms_got = np.sqrt(np.mean(got ** 2))
    assert rms_got == pytest.approx(rms_ref, rel=0.35)


def test_formant_shift_moves_the_envelope_not_the_pitch():
    y = voice_like(200.0, 1.0)
    track = analysis.analyze_f0(y, SR)
    out = psola.process(
        y, SR, track.times, track.f0, track.voiced, formant_semitones=4.0
    )
    assert measured_f0(out) == pytest.approx(200.0, rel=0.03)

    def centroid(sig: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
        freqs = np.fft.rfftfreq(len(sig), 1 / SR)
        return float(np.sum(spec * freqs) / (np.sum(spec) + 1e-12))

    n = min(len(y), len(out))
    assert centroid(out[:n]) > centroid(y[:n]) * 1.05


def test_time_map_is_forced_monotonic():
    tmap = psola.TimeMap(
        output_times=np.array([0.0, 0.5, 1.0]),
        input_times=np.array([0.0, 0.8, 0.4]),   # goes backwards
    ).sanitise()
    assert np.all(np.diff(tmap.input_times) >= 0)
