"""Live pitch for Practice mode: YIN on the newest stretch of the microphone.

pYIN (dsp.analysis) is the right tool for a recorded take, but it wants the
whole file. Practice needs a pitch every few tens of milliseconds from audio
that is still arriving, so this is plain YIN (de Cheveigne & Kawahara, 2002) on
one window: difference function by FFT, cumulative-mean normalisation, the first
dip under a threshold, parabolic interpolation. ~1 ms per call on a 2048-sample
window at 48 kHz.
"""
from __future__ import annotations

import math

import numpy as np

#: The singing range looked for, Hz (a low bass to a high soprano).
FMIN, FMAX = 65.0, 1100.0
#: YIN's "aperiodicity" threshold: lower is stricter (fewer, surer pitches).
THRESHOLD = 0.15
#: Quieter than this (RMS) is not singing.
SILENCE_RMS = 0.004


def yin(frame: np.ndarray, sample_rate: int, fmin: float = FMIN, fmax: float = FMAX,
        threshold: float = THRESHOLD) -> tuple[float, float]:
    """(frequency Hz, confidence 0..1) of one window; (0, 0) when unvoiced."""
    x = np.asarray(frame, dtype=np.float64)
    n = len(x)
    if n < 64 or float(np.sqrt(np.mean(x * x))) < SILENCE_RMS:
        return 0.0, 0.0
    x = x - x.mean()
    max_lag = min(n // 2, int(sample_rate / fmin) + 2)
    min_lag = max(2, int(sample_rate / fmax))
    w = n - max_lag
    if w <= min_lag:
        return 0.0, 0.0
    # Difference function d(tau) = sum (x[j] - x[j+tau])^2 over j < w, via FFT.
    size = 1 << int(math.ceil(math.log2(n + w)))
    fx = np.fft.rfft(x, size)
    fs = np.fft.rfft(x[:w], size)
    corr = np.fft.irfft(fx * np.conj(fs), size)[:max_lag]
    energy = np.cumsum(x * x)
    e0 = energy[w - 1]
    lags = np.arange(max_lag)
    tail = energy[np.minimum(lags + w - 1, n - 1)] - np.concatenate([[0.0], energy[:max_lag - 1]])
    diff = e0 + tail - 2.0 * corr
    diff[0] = 0.0
    cum = np.cumsum(diff[1:])
    cmnd = np.ones(max_lag)
    cmnd[1:] = diff[1:] * np.arange(1, max_lag) / np.maximum(cum, 1e-12)
    below = np.flatnonzero(cmnd[min_lag:] < threshold)
    if below.size:
        tau = int(below[0]) + min_lag
        while tau + 1 < max_lag and cmnd[tau + 1] < cmnd[tau]:
            tau += 1                                   # to the bottom of that dip
    else:
        tau = int(np.argmin(cmnd[min_lag:])) + min_lag
        if cmnd[tau] > 0.35:
            return 0.0, 0.0
    if 0 < tau < max_lag - 1:                          # parabolic interpolation
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    else:
        shift = 0.0
    period = tau + max(-1.0, min(1.0, shift))
    if period <= 0:
        return 0.0, 0.0
    return float(sample_rate / period), float(max(0.0, min(1.0, 1.0 - cmnd[tau])))


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0) if hz > 0 else 0.0


NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def note_name(midi: float) -> str:
    m = int(round(midi))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


class LivePitch:
    """Feed it microphone chunks as they arrive; ask it for the pitch now."""

    def __init__(self, sample_rate: int, window: int = 2048) -> None:
        self.sample_rate = int(sample_rate)
        # ``window`` is in samples at 48 kHz. YIN can only see periods up to half
        # the window, so at 96 or 192 kHz a fixed 2048 lost every pitch below
        # 94 or 187 Hz -- most male voices. Scaled, it covers the same time.
        self.window = int(window) * max(1, self.sample_rate // 48000)
        self._buf = np.zeros(0, dtype=np.float32)

    def feed(self, chunk: np.ndarray) -> None:
        if chunk is None or len(chunk) == 0:
            return
        self._buf = np.concatenate([self._buf, np.asarray(chunk, dtype=np.float32).ravel()])[-4 * self.window:]

    def current(self) -> tuple[float, float]:
        """(MIDI pitch with cents as the fraction, confidence) of the newest window."""
        if len(self._buf) < self.window:
            return 0.0, 0.0
        hz, conf = yin(self._buf[-self.window:], self.sample_rate)
        return hz_to_midi(hz), conf
