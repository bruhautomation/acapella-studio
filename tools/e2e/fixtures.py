"""Sounds to feed the app: a sung-like melody with known pitches, and a beatbox with known hits.

Made here, not recorded, so a test knows exactly what it put in (which notes, how far out
of tune, where each hit is) and can check what comes out of the speakers against it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

RATE = 48000


def midi_hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def sung_melody(path: Path, notes: list[tuple[int, float]], bpm: float = 120.0,
                detune_cents: float = 0.0, lead_in_beats: float = 0.0, gap: float = 0.06,
                level_db: float = -12.0) -> Path:
    """A voice-like line: each (midi, beats) note is a bright harmonic tone with a little vibrato,
    a soft attack and a short breath gap, ``detune_cents`` off the written pitch."""
    spb = 60.0 / bpm
    out = [np.zeros(int(lead_in_beats * spb * RATE), dtype=np.float64)]
    rng = np.random.default_rng(7)
    for midi, beats in notes:
        dur = beats * spb
        n = int(dur * RATE)
        t = np.arange(n) / RATE
        f0 = midi_hz(midi + detune_cents / 100.0) * (1.0 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
        phase = 2 * np.pi * np.cumsum(f0) / RATE
        tone = sum((0.8 ** k) * np.sin(k * phase) for k in range(1, 12))
        env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, np.maximum(0.0, (dur - gap - t) / 0.05))
        tone = tone * env + 0.002 * rng.standard_normal(n) * env
        out.append(tone)
    x = np.concatenate(out)
    x *= 10 ** (level_db / 20.0) / max(1e-9, float(np.max(np.abs(x))))
    sf.write(str(path), x.astype(np.float32), RATE)
    return path


def _kick(n: int) -> np.ndarray:
    t = np.arange(n) / RATE
    f = 50 + 90 * np.exp(-t * 30)
    return np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-t * 18)


def _snare(n: int, rng) -> np.ndarray:
    t = np.arange(n) / RATE
    noise = rng.standard_normal(n)
    # a "k"/"pf": a mid noise burst
    from numpy.fft import irfft, rfft

    spec = rfft(noise)
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    spec[(freqs < 800) | (freqs > 5000)] *= 0.1
    # a "pf" / "k" snare: a noisy burst over a short low body, as the mouth makes it
    body = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 35)
    return (irfft(spec, n) * np.exp(-t * 22) * 0.6 + 0.5 * body)


def _hat(n: int, rng) -> np.ndarray:
    t = np.arange(n) / RATE
    noise = rng.standard_normal(n)
    from numpy.fft import irfft, rfft

    spec = rfft(noise)
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    spec[freqs < 7000] *= 0.02
    return irfft(spec, n) * np.exp(-t * 60) * 0.5


def beatbox(path: Path, bars: int = 2, bpm: float = 100.0, swing_ms: float = 0.0,
            level_db: float = -10.0) -> tuple[Path, list[tuple[float, str]]]:
    """A beatbox groove: kick on 1 and 3, snare on 2 and 4, hats on every eighth.
    Returns the file and its (beat, kind) hits."""
    rng = np.random.default_rng(3)
    spb = 60.0 / bpm
    total = int((bars * 4 + 1) * spb * RATE)
    x = np.zeros(total)
    hits: list[tuple[float, str]] = []
    for bar in range(bars):
        for eighth in range(8):
            beat = bar * 4 + eighth / 2.0
            kinds = []
            if eighth in (0, 4):
                kinds.append("kick")
            if eighth in (2, 6):
                kinds.append("snare")
            if eighth % 2 == 1 or not kinds:
                kinds.append("hat")
            for kind in kinds:
                at = int(beat * spb * RATE)
                n = int(0.25 * RATE)
                sound = {"kick": _kick(n), "snare": _snare(n, rng), "hat": _hat(n, rng)}[kind]
                x[at:at + n] += sound[: max(0, min(n, total - at))]
                hits.append((beat, kind))
    x *= 10 ** (level_db / 20.0) / max(1e-9, float(np.max(np.abs(x))))
    sf.write(str(path), x.astype(np.float32), RATE)
    return path, hits
