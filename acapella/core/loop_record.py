"""Recording a keyboard straight into a looping pattern.

Loop mode on, an instrument track armed, Record: the section repeats, and what is
played lands in a melodic pattern one loop long -- pass after pass -- ready to be
painted on any instrument track. This module is the arithmetic of that, kept free
of the engine and the GUI so it can be driven by a simulated keyboard in tests.

Times come in as *seconds since the transport started* (the count-in included),
which never wrap. They are turned into "unwrapped" loop beats -- pass * length +
position -- through the tempo map, so a tempo change inside the loop still puts a
note where it was played.

What a new pass does to the notes already there ("replace", the default):

    A pass replaces the stretch of the loop you actually played in it: from its
    first note-on to its last note-off. Notes there go; notes outside it stay.

That is the musical choice between the two obvious ones. Replacing the *whole*
loop every pass wipes the pattern the moment you stop to listen for a pass.
Replacing *per pitch* leaves the rest of an old chord sounding under the new one,
and keeps wrong notes of a line you re-played with different pitches. Replacing
the range you played is what Logic's "Replace" and most loopers do: play bar 3
again and bar 3 is new, the rest untouched. A note already sounding into the
range is shortened to where the range starts.

"Overdub (merge)" keeps everything and adds the new notes on top (a key played
twice at the same spot is kept once).

The loop point: a note played a hair before the loop comes round (within
:data:`EARLY_BEATS`) belongs to the next pass's downbeat, as a drum hit sung a
little early does. A note *held* across the loop point keeps sounding to the end
of the loop and stops there: a pattern repeats, so it cannot ring on into its own
next pass without retriggering. It belongs to the pass in which it was pressed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .timebase import TempoMap

#: How far ahead of the loop start a note-on still counts as its downbeat, beats.
EARLY_BEATS = 0.125
#: Shortest note kept, beats (a key bounced, or a note quantized to nothing).
MIN_BEATS = 1.0 / 64.0

QUANTIZE_CHOICES: tuple[tuple[int, str], ...] = (
    (0, "Off"), (4, "1/4"), (8, "1/8"), (16, "1/16"), (32, "1/32"),
)


@dataclass
class PlayedNote:
    pitch: int
    velocity: int
    start: float          # unwrapped loop beats: pass * length + position
    end: float | None = None

    def pass_index(self, length: float) -> int:
        return int(math.floor((self.start + EARLY_BEATS) / length))


@dataclass
class LoopTarget:
    """Where a loop take goes, and the song beats it runs over."""

    loop_start_beat: float
    loop_end_beat: float
    record_beat: float           # where the transport started (before a count-in)

    @property
    def length(self) -> float:
        return max(1e-6, self.loop_end_beat - self.loop_start_beat)


@dataclass
class PatternLoopRecorder:
    """Collects note-ons and -offs and folds them into one loop's worth of notes."""

    tempo_map: TempoMap
    target: LoopTarget
    played: list[PlayedNote] = field(default_factory=list)
    _open: dict[int, PlayedNote] = field(default_factory=dict)

    # -- time ---------------------------------------------------------------
    def unwrapped_beat(self, seconds: float) -> float:
        """Seconds since the transport started -> pass * length + loop position."""
        tm, tg = self.tempo_map, self.target
        t0 = tm.beat_to_time(tg.record_beat)
        loop_t0 = tm.beat_to_time(tg.loop_start_beat)
        loop_secs = max(1e-9, tm.beat_to_time(tg.loop_end_beat) - loop_t0)
        at = t0 + max(0.0, float(seconds))
        if at < loop_t0:
            return tm.time_to_beat(at) - tg.loop_start_beat        # the count-in: negative
        n = int((at - loop_t0) // loop_secs)
        within = (at - loop_t0) - n * loop_secs
        return n * tg.length + (tm.time_to_beat(loop_t0 + within) - tg.loop_start_beat)

    def unwrap_song_seconds(self, song_sec: float, approx: float) -> float:
        """Seconds since the transport started, from an exact but *wrapped* song
        position (the server's ``song_sec``: it jumps back at every loop pass) and
        a rough unwrapped arrival time (``approx``, tens of ms of jitter). The
        exact position fixes where in the pass; the rough time picks which pass."""
        tm, tg = self.tempo_map, self.target
        t0 = tm.beat_to_time(tg.record_beat)
        loop_t0 = tm.beat_to_time(tg.loop_start_beat)
        loop_secs = max(1e-9, tm.beat_to_time(tg.loop_end_beat) - loop_t0)
        song_sec = float(song_sec)
        if song_sec < loop_t0 - 1e-9:
            return max(0.0, song_sec - t0)                     # the count-in: never wrapped
        within = song_sec - loop_t0
        n = round((float(approx) - (loop_t0 - t0) - within) / loop_secs)
        return (loop_t0 - t0) + max(0, n) * loop_secs + within

    # -- input --------------------------------------------------------------
    def note_on(self, seconds: float, pitch: int, velocity: int) -> None:
        if velocity <= 0:
            self.note_off(seconds, pitch)
            return
        self.note_off(seconds, pitch)                  # the same key again ends the last
        note = PlayedNote(int(pitch), int(velocity), self.unwrapped_beat(seconds))
        self._open[int(pitch)] = note
        self.played.append(note)

    def note_off(self, seconds: float, pitch: int) -> None:
        note = self._open.pop(int(pitch), None)
        if note is not None:
            note.end = self.unwrapped_beat(seconds)

    def feed(self, seconds: float, event: dict) -> None:
        """One message from the MIDI stream: {"type": "note_on"|"note_off", "note", "velocity"}."""
        kind = event.get("type")
        if kind == "note_on":
            self.note_on(seconds, int(event.get("note", 0)), int(event.get("velocity", 0)))
        elif kind == "note_off":
            self.note_off(seconds, int(event.get("note", 0)))

    def close(self, seconds: float) -> None:
        """Stop: every key still down ends here."""
        for pitch in list(self._open):
            self.note_off(seconds, pitch)

    # -- output -------------------------------------------------------------
    def passes(self, quantize: int = 0) -> list[list[tuple[float, float, int, int]]]:
        """The notes of each pass, in loop beats: [(start, end, pitch, velocity)].

        Notes from the count-in (before the loop, beyond :data:`EARLY_BEATS`) are
        dropped; ends are cut at the loop end.
        """
        length = self.target.length
        step = 4.0 / quantize if quantize else 0.0
        by_pass: dict[int, list[tuple[float, float, int, int]]] = {}
        for note in self.played:
            if note.start < -EARLY_BEATS:
                continue
            k = note.pass_index(length)
            start = note.start - k * length          # a hair below 0 when played early
            end = (note.end if note.end is not None else note.start + MIN_BEATS) - k * length
            if not step:
                start = max(0.0, start)
            else:
                # An early note can round to just before the loop: start it at 0.
                snapped = max(0.0, round(start / step) * step)
                end += snapped - start
                start = snapped
                if start >= length - 1e-9:      # snapped onto the next downbeat
                    end -= start
                    start = 0.0
                end = max(end, start + step / 2.0)
            end = min(end, length)
            if end - start < MIN_BEATS:
                continue
            by_pass.setdefault(k, []).append((start, end, note.pitch, note.velocity))
        return [sorted(by_pass[k]) for k in sorted(by_pass)]


def merge_pass(existing: list[tuple[float, float, int, int]],
               new: list[tuple[float, float, int, int]],
               overdub: bool) -> list[tuple[float, float, int, int]]:
    """Fold one pass into the pattern's notes (see the module notes for the rule)."""
    if not new:
        return list(existing)
    if overdub:
        out = list(existing)
        for note in new:
            if not any(p == note[2] and abs(s - note[0]) < 1e-3 for s, _e, p, _v in out):
                out.append(note)
        return sorted(out)
    lo = min(n[0] for n in new)
    hi = max(n[1] for n in new)
    kept: list[tuple[float, float, int, int]] = []
    for s, e, p, v in existing:
        if lo - 1e-9 <= s < hi:
            continue                              # inside what was played again: gone
        if s < lo < e:
            e = lo                                # ringing into it: cut where it starts
            if e - s < MIN_BEATS:
                continue
        kept.append((s, e, p, v))
    return sorted(kept + list(new))


def fold(existing: list[tuple[float, float, int, int]], recorder: PatternLoopRecorder,
         overdub: bool = False, quantize: int = 0) -> list[tuple[float, float, int, int]]:
    """The pattern's notes after the whole take: every pass merged in order."""
    notes = list(existing)
    for one in recorder.passes(quantize):
        notes = merge_pass(notes, one, overdub)
    return notes


def describe(pattern_name: str, bars: int, overdub: bool, quantize: int = 0,
             new: bool = False) -> str:
    """The banner: what Record will do with Loop on and an instrument track armed."""
    what = "merging with the notes there (overdub)" if overdub else "replacing notes"
    q = dict(QUANTIZE_CHOICES).get(quantize, "")
    tail = f"; quantized to {q}" if quantize else ""
    target = f"a new pattern '{pattern_name}'" if new else f"pattern '{pattern_name}'"
    return f"Recording into {target}, {bars} bar{'s' if bars != 1 else ''}, {what}{tail}; each pass loops"
