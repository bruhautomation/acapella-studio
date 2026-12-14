"""Metronome click: where the beats fall, and what they sound like."""
from __future__ import annotations

import numpy as np

from ..core.timebase import TempoMap


def make_click_samples(sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (downbeat, beat) one-shots: short, bright, and out of the way."""

    def blip(freq: float, ms: float, gain: float) -> np.ndarray:
        n = int(sample_rate * ms / 1000.0)
        t = np.arange(n, dtype=np.float32) / sample_rate
        env = np.exp(-t * (5000.0 / ms)).astype(np.float32)
        tone = np.sin(2 * np.pi * freq * t, dtype=np.float32)
        tone += 0.35 * np.sin(2 * np.pi * freq * 2 * t, dtype=np.float32)
        return (tone * env * gain).astype(np.float32)

    return blip(1600.0, 28.0, 0.9), blip(1000.0, 22.0, 0.55)


def beat_positions(
    tempo_map: TempoMap,
    start_beat: float,
    end_beat: float,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample positions of every notated beat in the range, plus accent flags.

    Positions are relative to beat 0 of the song, so a negative value means the
    count-in before the song starts.
    """
    positions: list[int] = []
    accents: list[bool] = []

    bar, _off = tempo_map.beat_to_bar(max(0.0, start_beat))
    beat = tempo_map.bar_to_beat(bar)
    # Step back to catch count-in bars before the start of the song.
    while beat > start_beat and bar > 0:
        bar -= 1
        beat = tempo_map.bar_to_beat(bar)

    guard = 0
    while beat < end_beat and guard < 1_000_000:
        guard += 1
        sig = tempo_map.signature_at_bar(bar)
        beat_unit = 4.0 / sig.denominator
        bar_start = tempo_map.bar_to_beat(bar)
        for i in range(sig.numerator):
            b = bar_start + i * beat_unit
            if b < start_beat - 1e-9 or b >= end_beat:
                continue
            positions.append(int(round(tempo_map.beat_to_time(b) * sample_rate)))
            accents.append(i == 0)
        bar += 1
        beat = tempo_map.bar_to_beat(bar)

    return (
        np.asarray(positions, dtype=np.int64),
        np.asarray(accents, dtype=bool),
    )


def count_in_positions(
    tempo_map: TempoMap, start_beat: float, bars: int, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Beats of a ``bars``-long count-in ending at ``start_beat``.

    Returns (positions, accents, length_in_samples). Positions are negative
    offsets relative to ``start_beat``.
    """
    if bars <= 0:
        return np.zeros(0, np.int64), np.zeros(0, bool), 0

    bar, _ = tempo_map.beat_to_bar(start_beat)
    sig = tempo_map.signature_at_bar(bar)
    beat_unit = 4.0 / max(1, sig.denominator)
    per_bar = max(1, sig.numerator)
    count = max(1, int(round(bars * per_bar)))

    # Counted back from where recording begins, beat by beat, through the tempo
    # map. Measuring from an earlier bar line instead meant a section that does
    # not start on one got the wrong number of clicks, spaced off the grid --
    # and several silent beats before the first of them.
    origin = tempo_map.beat_to_time(start_beat)
    positions: list[int] = []
    accents: list[bool] = []
    for i in range(count, 0, -1):
        beat = start_beat - i * beat_unit
        offset = tempo_map.beat_to_time(beat) - origin
        positions.append(int(round(offset * sample_rate)))
        accents.append((count - i) % per_bar == 0)
    total = -positions[0] if positions else 0
    return np.asarray(positions, np.int64), np.asarray(accents, bool), int(total)
