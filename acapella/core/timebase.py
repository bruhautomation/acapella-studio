"""Musical <-> wall-clock time.

Everything musical in the project is stored in *beats* (quarter notes from the
start of the song). Audio is stored in seconds/samples. The tempo map is the
only bridge between the two, so tempo changes never corrupt clip placement.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field


@dataclass
class TempoEvent:
    beat: float
    bpm: float


@dataclass
class TimeSignatureEvent:
    bar: int          # 0-based bar index where this signature takes effect
    numerator: int
    denominator: int


@dataclass
class TempoMap:
    """Piecewise-constant tempo over beats."""

    events: list[TempoEvent] = field(default_factory=lambda: [TempoEvent(0.0, 120.0)])
    signatures: list[TimeSignatureEvent] = field(
        default_factory=lambda: [TimeSignatureEvent(0, 4, 4)]
    )
    #: Where bar 1 begins, in beats. Music does not always start on a bar line:
    #: a MIDI file with a pickup, or anything counted in, begins part way
    #: through a bar. Bar 1 was pinned to beat 0, so every bar line, section
    #: edge and snap point disagreed with the music by that much. Moving this
    #: moves the bar grid alone -- notes, clips and takes keep their beats.
    bar_origin_beat: float = 0.0

    # -- internal cache ----------------------------------------------------
    def _segments(self) -> tuple[list[float], list[float], list[float]]:
        """Return (beats, times, bpms) at each tempo change, sorted by beat."""
        evs = sorted(self.events, key=lambda e: e.beat) or [TempoEvent(0.0, 120.0)]
        if evs[0].beat > 0:
            evs = [TempoEvent(0.0, evs[0].bpm)] + evs
        beats = [e.beat for e in evs]
        bpms = [max(1e-6, e.bpm) for e in evs]
        times = [0.0]
        for i in range(1, len(evs)):
            dt = (beats[i] - beats[i - 1]) * 60.0 / bpms[i - 1]
            times.append(times[-1] + dt)
        return beats, times, bpms

    # -- conversions -------------------------------------------------------
    def beat_to_time(self, beat: float) -> float:
        beats, times, bpms = self._segments()
        i = max(0, bisect.bisect_right(beats, beat) - 1)
        return times[i] + (beat - beats[i]) * 60.0 / bpms[i]

    def time_to_beat(self, seconds: float) -> float:
        beats, times, bpms = self._segments()
        i = max(0, bisect.bisect_right(times, seconds) - 1)
        return beats[i] + (seconds - times[i]) * bpms[i] / 60.0

    def bpm_at(self, beat: float) -> float:
        beats, _times, bpms = self._segments()
        return bpms[max(0, bisect.bisect_right(beats, beat) - 1)]

    # -- bars --------------------------------------------------------------
    def signature_at_bar(self, bar: int) -> TimeSignatureEvent:
        sigs = sorted(self.signatures, key=lambda s: s.bar) or [TimeSignatureEvent(0, 4, 4)]
        cur = sigs[0]
        for s in sigs:
            if s.bar <= bar:
                cur = s
            else:
                break
        return cur

    def beats_per_bar(self, bar: int) -> float:
        sig = self.signature_at_bar(bar)
        return sig.numerator * 4.0 / sig.denominator

    def bar_to_beat(self, bar: int) -> float:
        """Start of ``bar`` (0-based) in beats.

        Bars before the song's first one -- a pickup, or a count-in -- are
        negative, and all use the first signature.
        """
        beat = self.bar_origin_beat
        if bar >= 0:
            for b in range(bar):
                beat += self.beats_per_bar(b)
        else:
            beat -= self.beats_per_bar(0) * (-bar)
        return beat

    def beat_to_bar(self, beat: float) -> tuple[int, float]:
        """Return (bar index, beat offset inside the bar)."""
        origin = self.bar_origin_beat
        if beat < origin - 1e-9:
            span = self.beats_per_bar(0)
            bars = int((origin - beat) / span - 1e-9) + 1
            return -bars, beat - (origin - bars * span)
        bar, acc = 0, origin
        while True:
            span = self.beats_per_bar(bar)
            if acc + span > beat + 1e-9:
                return bar, beat - acc
            acc += span
            bar += 1
            if bar > 100_000:  # pathological input guard
                return bar, 0.0

    def format_position(self, beat: float) -> str:
        """``bar.beat.tick`` in the 1-based form musicians expect."""
        bar, off = self.beat_to_bar(beat)
        sig = self.signature_at_bar(bar)
        beat_unit = 4.0 / sig.denominator          # length of one notated beat, in quarters
        b = off / beat_unit
        # Round the whole position to ticks first, so 0.9999 carries into the next
        # beat (and bar) instead of printing tick 960.
        whole, ticks = divmod(int(round(b * 960)), 960)
        span = self.beats_per_bar(bar if bar >= 0 else 0)
        if whole * beat_unit >= span - 1e-9:
            bar, whole = bar + 1, 0
        return f"{bar + 1}.{whole + 1}.{ticks:03d}"
