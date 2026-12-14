"""Tightening a beatbox take without replacing it.

The "processed" half of beatboxing: the recording stays, and the hits in it are
moved, silenced or levelled where they sit. That is what a drummer's editor
does to a real kit take -- cut at each hit, slide the slice, leave everything
else alone -- and it keeps the sound of the singer's own mouth rather than
triggering a sample of it (that is the "sliced" half, see dsp/patterns.py).

Only hits that actually change are touched, so a take with nothing done to it
comes back exactly as it was recorded, sample for sample.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np

#: Fade at the edges of a moved slice, in seconds. Long enough to stop a click,
#: short enough not to soften an attack.
EDGE_SECONDS = 0.003
#: How much of the gap after a hit belongs to it: its ring-out. Capped so a
#: slice never swallows the next hit.
TAIL_SECONDS = 0.45


@dataclass(frozen=True)
class Move:
    """One hit: where it is, where it should go, and what to do to it."""

    start: float          # seconds into the clip's audio
    end: float
    target: float         # where its start should land, in seconds
    gain: float = 1.0
    mute: bool = False

    @property
    def shift(self) -> float:
        return self.target - self.start

    def changes_anything(self) -> bool:
        return self.mute or abs(self.shift) > 1e-6 or abs(self.gain - 1.0) > 1e-6


def slices(times, duration: float) -> list[tuple[float, float]]:
    """Where each hit's audio begins and ends: up to the next hit, or its tail."""
    ordered = sorted(float(t) for t in times)
    out: list[tuple[float, float]] = []
    for i, start in enumerate(ordered):
        following = ordered[i + 1] if i + 1 < len(ordered) else duration
        out.append((start, min(following, start + TAIL_SECONDS, duration)))
    return out


def apply(audio: np.ndarray, sample_rate: int, moves: list[Move]) -> np.ndarray:
    """Move, silence and level the hits in ``audio``.

    Each changed hit is lifted out of where it was played and laid down at its
    target, both ends faded. Untouched audio -- the room between hits, and every
    hit that has not been edited -- is left exactly as it was.
    """
    if audio.size == 0:
        return audio
    work = [m for m in moves if m.changes_anything()]
    if not work:
        return audio

    sr = float(sample_rate)
    edge = max(1, int(EDGE_SECONDS * sr))
    longest = max((m.target + (m.end - m.start)) for m in work)
    length = max(audio.size, int(np.ceil(longest * sr)) + edge)
    out = np.zeros(length, dtype=np.float32)
    out[:audio.size] = audio

    fade_in = np.linspace(0.0, 1.0, edge, dtype=np.float32)
    fade_out = fade_in[::-1]

    # Where every hit's audio sits, edited or not. The feather below has to know,
    # because `slices` ends each hit at the *next* hit's onset: for any groove
    # faster than one hit every TAIL_SECONDS the slices are contiguous, and a
    # feather running past the end of one landed squarely on the next hit's
    # attack transient. Turning hit 1 down cost the untouched hit 2 5.6 dB of its
    # peak and 6.2 dB of the energy in its first 3 ms.
    starts = sorted(int(round(m.start * sr)) for m in moves)
    ends = sorted(int(round(m.end * sr)) for m in moves)

    def room_before(lo: int) -> int:
        """Samples of room -- nobody's slice -- just before ``lo``."""
        i = bisect.bisect_right(ends, lo)
        return lo - ends[i - 1] if i else lo

    def room_after(hi: int) -> int:
        """Samples of room just after ``hi``."""
        i = bisect.bisect_left(starts, hi)
        return (starts[i] if i < len(starts) else out.size) - hi

    def lift(lo: int, hi: int) -> np.ndarray:
        """Take a copy of a slice and fade out what is left behind."""
        piece = np.array(audio[lo:hi], dtype=np.float32, copy=True)
        if piece.size > 2 * edge:
            piece[:edge] *= fade_in
            piece[-edge:] *= fade_out
        out[lo:hi] = 0.0
        # Feather the hole so the room tone either side does not click -- and
        # only into room tone. A neighbour's slice butting straight onto this one
        # leaves no room, and needs none: a neighbour that is being lifted too
        # has its own region zeroed, and one that is not has to come back bit for
        # bit, which is what this module promises.
        head = min(edge, room_before(lo))
        if head > 0:
            out[lo - head:lo] *= np.linspace(1.0, 0.0, head, dtype=np.float32)
        tail = min(edge, room_after(hi), max(0, out.size - hi))
        if tail > 0:
            out[hi:hi + tail] *= np.linspace(0.0, 1.0, tail, dtype=np.float32)
        return piece

    pieces: list[tuple[int, np.ndarray]] = []
    for move in work:
        lo = max(0, int(round(move.start * sr)))
        hi = min(audio.size, int(round(move.end * sr)))
        if hi <= lo:
            continue
        # Lifted first, always: a silenced hit still has to be taken out of
        # where it was played, and it is the lift that does the taking out.
        piece = lift(lo, hi)
        pieces.append((
            int(round(move.target * sr)),
            np.zeros(0, dtype=np.float32) if move.mute else piece * float(move.gain),
        ))

    for at, piece in pieces:
        if piece.size == 0:
            continue
        lo = max(0, at)
        hi = min(out.size, at + piece.size)
        if hi > lo:
            out[lo:hi] += piece[lo - at:hi - at]
    return out
