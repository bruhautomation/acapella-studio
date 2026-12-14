"""Practice mode: sing along, and see how close you are -- live, and after.

The song plays (or loops) and the microphone is listened to without recording.
What is sung is compared with the note the track should be singing then, from
its written part, by pitch class *and* octave choice: a singer an octave away
from the written line is judged against the nearest octave of the target.

How it judges -- calibrated on real singers (Dagstuhl ChoirSet, the four
single-singer takes of Locus iste against their annotated parts; see
tools/practice_calibrate.py). Judging every 10-33 ms reading against +-20 cents
told a trained choir soprano singing her own part that she was 47 % in tune:

* **A note is the unit.** A note is in tune when its pitch *centre* -- the median
  of its sustained middle, the first and last ``EDGE_SECONDS`` left out (the
  scoop in, the slide out) -- is within ``NOTE_TOLERANCE`` cents. The score is
  the share of the sung note time that was in tune. Vibrato and the scatter of a
  real voice (+-20 cents reading to reading) average out, as they do to the ear.
* **Timing slack.** A reading is matched to the nearest-pitched written note
  within ``TIMING_SLACK`` seconds of it, so a note sung a little early or late,
  or a part whose written timing is a little off, is still that note.
* **Live colour** is the median of the last ``LIVE_WINDOW`` seconds against the
  note: green within ``NOTE_TOLERANCE``, amber within ``CLOSE``, red beyond.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

from ..dsp.live_pitch import note_name

#: A note in tune: its centre within this many cents. "Normal" judging; the
#: Practice banner offers Strict (25) and Relaxed (50). Calibrated: at 40 the
#: trained Dagstuhl singers score 78-94 % on their own parts, 1-4 % a semitone
#: off, 6-19 % on another part (which shares chord notes).
NOTE_TOLERANCE = 40.0
LEVELS = (("strict", "Strict  ±25¢", 25.0), ("normal", "Normal  ±40¢", 40.0),
          ("relaxed", "Relaxed  ±50¢", 50.0))
#: Amber: close, within this many cents (at least 25 beyond the in-tune window).
CLOSE = 50.0
#: Kept for callers that read it: the in-tune window, cents.
IN_TUNE = NOTE_TOLERANCE
#: A reading counts only with at least this YIN confidence.
MIN_CONFIDENCE = 0.6
#: Seconds at each end of a note not used for its centre (scoop in, slide out).
EDGE_SECONDS = 0.10
#: A reading may belong to a written note up to this far away in time, seconds.
TIMING_SLACK = 0.12
#: The live colour: median over this much of the newest singing, seconds.
LIVE_WINDOW = 0.25
#: A note is scored once this much of its middle was sung, seconds.
MIN_SUNG = 0.12

#: Alternative rules the calibration script compares (label, {constant: value}).
CALIBRATION_RULES = [
    ("per-reading, +-20 c, no slack (old)", {"_PER_NOTE": False, "NOTE_TOLERANCE": 20.0, "TIMING_SLACK": 0.0,
                                             "EDGE_SECONDS": 0.0}),
    ("per-note, +-20 c, no slack", {"NOTE_TOLERANCE": 20.0, "TIMING_SLACK": 0.0}),
    ("per-note, +-25 c, no slack", {"NOTE_TOLERANCE": 25.0, "TIMING_SLACK": 0.0}),
    ("per-note, +-25 c, 120 ms slack (Strict)", {"NOTE_TOLERANCE": 25.0}),
    ("per-note, +-30 c, 120 ms slack", {"NOTE_TOLERANCE": 30.0}),
    ("per-note, +-25 c, 200 ms slack", {"NOTE_TOLERANCE": 25.0, "TIMING_SLACK": 0.2}),
    ("per-note, +-35 c, 120 ms slack", {"NOTE_TOLERANCE": 35.0}),
    ("per-note, +-40 c, 120 ms slack (Normal: shipped)", {}),
    ("per-note, +-50 c, 120 ms slack", {"NOTE_TOLERANCE": 50.0, "CLOSE": 75.0}),
]
#: Scoring by note (True) or by reading (the old rule, for comparison only).
_PER_NOTE = True


@dataclass
class Reading:
    """One moment: what was sung, against what, and how it looks."""

    beat: float
    sung: float                  # MIDI pitch, fractional; 0 when nothing is sung
    target: int | None           # MIDI note matched now; None between notes
    cents: float | None          # the live centre minus target (nearest octave), when both exist
    status: str                  # "green" | "amber" | "red" | "silent" | "rest"
    #: This reading alone (vibrato and all), for the moving ball; ``cents`` is the centre.
    raw_cents: float | None = None
    #: The matched written note's start and end beat (None between notes): the note the
    #: Practice view lights up as the one being sung.
    target_start: float | None = None
    target_end: float | None = None

    @property
    def sung_name(self) -> str:
        return note_name(self.sung) if self.sung else ""

    @property
    def target_name(self) -> str:
        return note_name(self.target) if self.target is not None else ""


def _off(sung: float, target: int) -> float:
    cents = (sung - target) * 100.0
    return cents - 1200.0 * round(cents / 1200.0)          # the nearest octave of the target


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


@dataclass
class _NoteStats:
    start: float
    end: float
    pitch: int
    cents: list = field(default_factory=list)       # readings in the note's middle
    frames: int = 0
    green: int = 0


@dataclass
class PracticeSession:
    """Targets (start, end, MIDI) in beats, readings in, a score at the end.

    ``seconds_per_beat`` turns the time rules (edges, slack, live window) into
    beats; 1.0 when beats are seconds. The Studio passes the song's tempo.
    """

    targets: list[tuple[float, float, int]]
    seconds_per_beat: float = 1.0
    #: In-tune window in cents (None: NOTE_TOLERANCE, the Normal level).
    tolerance: float | None = None
    history: list[Reading] = field(default_factory=list)
    _stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tolerance = float(self.tolerance if self.tolerance is not None else NOTE_TOLERANCE)
        self.close = max(CLOSE, self.tolerance + 25.0)
        self.targets = sorted((float(a), float(b), int(p)) for a, b, p in self.targets if b > a)
        self._starts = [a for a, _b, _p in self.targets]
        self._stats = {i: _NoteStats(a, b, p) for i, (a, b, p) in enumerate(self.targets)}
        self._live: list[tuple[float, float, int]] = []          # (beat, cents, target index)

    def _beats(self, seconds: float) -> float:
        return seconds / max(1e-6, self.seconds_per_beat)

    def _candidates(self, beat: float, slack: float):
        """Indices of written notes within ``slack`` beats of ``beat``."""
        lo = bisect.bisect_left(self._starts, beat - slack - 64.0)
        hi = bisect.bisect_right(self._starts, beat + slack)
        return [i for i in range(max(0, lo), hi)
                if self.targets[i][0] - slack <= beat < self.targets[i][1] + slack]

    def match_index(self, beat: float, sung: float | None):
        """The written note this reading belongs to: the one sounding now, or --
        within the timing slack -- the nearest in pitch to what is sung."""
        slack = self._beats(TIMING_SLACK)
        now = [i for i in self._candidates(beat, 0.0)]
        near = self._candidates(beat, slack) if slack > 0 else now
        if not near:
            return None
        if sung is None or sung <= 0:
            return now[0] if now else None
        return min(near, key=lambda i: (abs(_off(sung, self.targets[i][2])), i not in now))

    def feed(self, beat: float, sung_midi: float, confidence: float = 1.0) -> Reading:
        """One pitch reading at a song beat; returns how it looks and keeps the score."""
        voiced = sung_midi > 0 and confidence >= MIN_CONFIDENCE
        index = self.match_index(beat, sung_midi if voiced else None)
        target = self.targets[index][2] if index is not None else None
        span = self.targets[index][:2] if index is not None else (None, None)
        if not voiced:
            reading = Reading(beat, 0.0, target, None, "silent" if target is not None else "rest",
                              None, *span)
        elif index is None:
            reading = Reading(beat, sung_midi, None, None, "rest")
        else:
            raw = _off(sung_midi, target)
            window = self._beats(LIVE_WINDOW)
            self._live = [x for x in self._live if x[0] > beat - window and x[2] == index]
            self._live.append((beat, raw, index))
            centre = _median([c for _b, c, _i in self._live])
            status = "green" if abs(centre) <= self.tolerance else ("amber" if abs(centre) <= self.close else "red")
            reading = Reading(beat, sung_midi, target, centre, status, raw, *span)
            s = self._stats[index]
            edge = self._beats(EDGE_SECONDS)
            if s.start + edge <= beat < s.end - edge or s.end - s.start <= 2 * edge:
                s.cents.append(raw)
                s.frames += 1
                s.green += abs(raw) <= self.tolerance
        self.history.append(reading)
        if len(self.history) > 40000:
            del self.history[:10000]
        return reading

    # -- after a pass ---------------------------------------------------------------
    def _scored(self) -> list[tuple[_NoteStats, float]]:
        """(note, its centre in cents) for every note sung enough to judge."""
        need = self._beats(MIN_SUNG)
        out = []
        for s in self._stats.values():
            if not s.cents:
                continue
            sung_beats = len(s.cents) * self._reading_beats()
            if sung_beats < need and len(s.cents) < 3:
                continue
            out.append((s, _median(s.cents)))
        return out

    def _reading_beats(self) -> float:
        h = self.history
        if len(h) < 2:
            return self._beats(0.01)
        span = h[-1].beat - h[0].beat
        return max(1e-6, span / (len(h) - 1))

    def score(self) -> float | None:
        """Share of the sung note time that was in tune, 0..1 (None if nothing sung)."""
        if not _PER_NOTE:
            frames = sum(s.frames for s in self._stats.values())
            return None if not frames else sum(s.green for s in self._stats.values()) / frames
        scored = self._scored()
        total = sum(s.end - s.start for s, _c in scored)
        if total <= 0:
            return None
        good = sum(s.end - s.start for s, c in scored if abs(c) <= self.tolerance)
        return good / total

    def weak_spots(self, limit: int = 5, min_frames: int = 3) -> list[dict]:
        """The notes furthest out of tune, worst first: start/end beat, note, how much
        of it was within the window, and whether it ran sharp or flat."""
        rows = []
        for s, centre in self._scored():
            if abs(centre) <= self.tolerance or len(s.cents) < min_frames:
                continue
            share = sum(abs(c) <= self.tolerance for c in s.cents) / len(s.cents)
            rows.append({"start": s.start, "end": s.end, "pitch": s.pitch, "note": note_name(s.pitch),
                         "in_tune": share, "cents": centre, "drift": "sharp" if centre > 0 else "flat"})
        rows.sort(key=lambda r: -abs(r["cents"]))
        return rows[:limit]

    def summary(self) -> str:
        score = self.score()
        if score is None:
            return "No singing heard on the notes -- is the microphone on?"
        return f"{round(score * 100)}% in tune"
