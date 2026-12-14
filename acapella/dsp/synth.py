"""Acapella Studio's built-in instrument: a small, deterministic polyphonic synth.

Deliberately simple -- three sine partials and an ADSR -- because it exists so an
instrument part sounds the same everywhere it is played: rendered here for the
classic engine and for exports, and by an exact C++ twin inside the real-time
engine (engine/server/StrataSynth.h) for live playing. Both compute every sample
from the same formula in double precision, from the note's own start sample, so
they agree to float rounding (see tests/test_instruments.py and
engine/synth_parity.py).

Presets change only the partial mix and the envelope.

MPE: a note that carries its own expression (played on an MPE controller, or drawn
in the Notes tab) follows it -- Glide bends its pitch, Slide brightens it (more of
the upper partials: the synth's filter), Press sets its level. A note without
expression is computed exactly as before, so the twins still agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: name -> (partial gains for harmonics 1..3, attack s, decay s, sustain, release s)
PRESETS: dict[str, tuple[tuple[float, float, float], float, float, float, float]] = {
    "soft": ((1.0, 0.30, 0.12), 0.010, 0.120, 0.70, 0.150),
    "organ": ((1.0, 0.50, 0.33), 0.005, 0.000, 1.00, 0.060),
    "pluck": ((1.0, 0.40, 0.20), 0.002, 0.300, 0.00, 0.100),
    "pad": ((1.0, 0.20, 0.05), 0.300, 0.500, 0.80, 0.600),
}
DEFAULT_PRESET = "soft"
#: Overall level, so a few voices together stay well under full scale.
LEVEL = 0.25


@dataclass(frozen=True)
class SynthNote:
    start: int          # sample
    end: int            # sample (note-off)
    pitch: int          # MIDI
    velocity: int       # 1..127
    #: MPE expression, in samples from the note's start: ((name, ((offset, value), ...)), ...)
    #: names "bend" (semitones), "slide", "press" (0..1). Empty: a plain note.
    expression: tuple = ()


def envelope(n: int, held: int, sr: float, preset: str) -> np.ndarray:
    """ADSR over ``n`` samples for a note held ``held`` samples (then released)."""
    _p, a, d, s, r = PRESETS.get(preset, PRESETS[DEFAULT_PRESET])
    t = np.arange(n, dtype=np.float64) / sr
    env = np.empty(n, dtype=np.float64)
    a = max(a, 1.0 / sr)
    attack = t < a
    env[attack] = t[attack] / a
    rest = ~attack
    if d > 0:
        env[rest] = s + (1.0 - s) * np.exp(-(t[rest] - a) / (d / 4.0))
    else:
        env[rest] = s
    if held < n:
        level_at_release = env[held - 1] if held > 0 else 0.0
        tr = (np.arange(n - held, dtype=np.float64)) / sr
        env[held:] = level_at_release * np.maximum(0.0, 1.0 - tr / max(r, 1.0 / sr))
    return env


def _curve(points, n: int, default: float) -> np.ndarray:
    """A stepped curve ((sample offset, value), ...) as one value per sample."""
    out = np.full(n, default, dtype=np.float64)
    for at, value in sorted(points):
        at = int(max(0, min(n, at)))
        out[at:] = value
    return out


def _expressive_voice(note: SynthNote, sr: float, preset: str) -> np.ndarray:
    partials, _a, _d, _s, r = PRESETS.get(preset, PRESETS[DEFAULT_PRESET])
    held = max(1, note.end - note.start)
    n = held + int(np.ceil(r * sr))
    exp = dict(note.expression)
    bend = _curve(exp.get("bend", ()), n, 0.0)
    freq = 440.0 * 2.0 ** ((note.pitch - 69 + bend) / 12.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr - 2.0 * np.pi * freq[0] / sr   # starts at 0, like t
    wave = np.zeros(n, dtype=np.float64)
    if "slide" in exp:
        slide = _curve(exp["slide"], n, 0.5)
        # Slide is the filter: 0 keeps the fundamental, 1 opens the upper partials up.
        weights = [np.ones(n)] + [np.clip(2.0 * slide, 0.0, 2.0) ** 1.5 for _ in partials[1:]]
    else:
        weights = [1.0 for _ in partials]
    for h, (g, w) in enumerate(zip(partials, weights), start=1):
        if g and freq[0] * h < 0.45 * sr:
            wave += g * w * np.sin(h * phase)
    gain = LEVEL * (max(1, min(127, note.velocity)) / 127.0) / sum(partials)
    if "press" in exp:
        wave *= 0.3 + 0.7 * _curve(exp["press"], n, 1.0)        # Press: how loud it is held
    return wave * envelope(n, held, sr, preset) * gain


def voice(note: SynthNote, sr: float, preset: str) -> np.ndarray:
    """One note's samples, from its start to the end of its release."""
    if note.expression:
        return _expressive_voice(note, sr, preset)
    partials, _a, _d, _s, r = PRESETS.get(preset, PRESETS[DEFAULT_PRESET])
    held = max(1, note.end - note.start)
    n = held + int(np.ceil(r * sr))
    freq = 440.0 * 2.0 ** ((note.pitch - 69) / 12.0)
    t = np.arange(n, dtype=np.float64) / sr
    wave = np.zeros(n, dtype=np.float64)
    for h, g in enumerate(partials, start=1):
        if g and freq * h < 0.45 * sr:
            wave += g * np.sin(2.0 * np.pi * freq * h * t)
    gain = LEVEL * (max(1, min(127, note.velocity)) / 127.0) / sum(partials)
    return wave * envelope(n, held, sr, preset) * gain


def render(notes: list[SynthNote], length: int, sr: float, preset: str = DEFAULT_PRESET) -> np.ndarray:
    """Mono float32 of ``length`` samples."""
    out = np.zeros(length, dtype=np.float64)
    for note in notes:
        if note.start >= length:
            continue
        v = voice(note, sr, preset)
        lo = max(0, note.start)
        hi = min(length, note.start + len(v))
        if hi > lo:
            out[lo:hi] += v[lo - note.start:hi - note.start]
    return out.astype(np.float32)


def notes_for(part_notes, tempo_map, sr: float) -> list[SynthNote]:
    """Score notes (beats) as sample-accurate synth notes."""
    out = []
    for n in part_notes:
        a = int(round(tempo_map.beat_to_time(n.start_beat) * sr))
        b = int(round(tempo_map.beat_to_time(n.end_beat) * sr))
        if b > a:
            expression = ()
            for name, curve in sorted((getattr(n, "expression", None) or {}).items()):
                if curve:
                    points = tuple((int(round(tempo_map.beat_to_time(n.start_beat + float(off)) * sr)) - a,
                                    float(v)) for off, v in curve)
                    expression += ((name, points),)
            out.append(SynthNote(a, b, int(n.pitch), int(getattr(n, "velocity", 96) or 96), expression))
    return out
