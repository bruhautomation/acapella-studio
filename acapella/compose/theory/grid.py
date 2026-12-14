"""The melody's grid: beats that follow the singer, the meter, the pickup, quantised notes and the key.

A melody sung without a click has no fixed tempo: in the five test takes (the voice-training session) the gap
between notes wanders by +-40 % within a phrase. A constant-tempo grid fitted to that put 1 note in 45 on a
beat. So the grid here follows the singer:

1. :func:`track_beats` -- dynamic-programming beat tracking (Ellis 2007) on the *note onsets*, each weighted
   by how long the note is held: the beat sequence that lands on the strongest onsets while keeping a
   steady-ish period. Several periods around the audio tracker's guess are tried (x1/2 .. x2) and scored.
2. The beats become a tempo map (one tempo per beat), so the song's bar lines bend with the singing and the
   take stays exactly as it was sung; harmony written on those bars lines up with it.
3. :func:`sung_meter` picks 3 or 4 beats per bar (2/4 folds into 4) phrase by phrase -- each phrase between
   breaths gets its own bar phase, since a singer's held phrase ends make the beat count slip -- and
   :func:`fit_meter`'s accents (time held by notes starting on each beat, a little for a leap) place the
   downbeat, which gives the pickup. The wizard still asks the user to confirm.
4. :func:`quantise` snaps each onset to the nearest sixteenth (or triplet) of its own beat when it is close,
   and lets a note run on to the next across a short gap (a breath is not a rest).
5. :func:`detect_key`: Krumhansl-Schmuckler on duration-weighted pitch classes, plus a bonus for the key whose
   tonic is the last note.

Pure numpy; a 60-note melody takes a few milliseconds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
FRAME = 0.02


@dataclass
class Grid:
    beats: np.ndarray            # beat times (s, into the take), ascending
    beats_per_bar: int = 4
    downbeat: int = 0            # index into ``beats`` of the first downbeat (bar 1); notes before it: a pickup
    subdivision: int = 4         # 4 = sixteenths, 3 = triplets
    confidence: float = 0.0
    meter_margin: float = 0.0
    #: 6/8: each tracked beat is a dotted quarter, two to a bar (beats_per_bar is then 2)
    compound: bool = False

    @property
    def signature(self) -> tuple[int, int]:
        return self.beats_per_bar, 4

    @property
    def bpm(self) -> float:
        return float(60.0 / np.median(np.diff(self.beats))) if len(self.beats) > 1 else 100.0

    def beat_of(self, t: float) -> float:
        """Time (s) -> fractional beat index, interpolated between the tracked beats (extrapolated outside)."""
        b = self.beats
        if len(b) < 2:
            return (t - (b[0] if len(b) else 0.0)) * 100.0 / 60.0
        if t <= b[0]:
            return (t - b[0]) / (b[1] - b[0])
        if t >= b[-1]:
            return len(b) - 1 + (t - b[-1]) / (b[-1] - b[-2])
        k = int(np.searchsorted(b, t) - 1)
        return k + (t - b[k]) / (b[k + 1] - b[k])

    def time_of(self, beat: float) -> float:
        b = self.beats
        if len(b) < 2:
            return float(b[0] if len(b) else 0.0) + beat * 0.6
        if beat <= 0:
            return float(b[0] + beat * (b[1] - b[0]))
        if beat >= len(b) - 1:
            return float(b[-1] + (beat - len(b) + 1) * (b[-1] - b[-2]))
        k = int(math.floor(beat))
        return float(b[k] + (beat - k) * (b[k + 1] - b[k]))

    def tempos(self) -> list[tuple[float, float]]:
        """[(beat, bpm)] for a tempo map whose beat 0 is the first tracked beat; one entry per beat, merged
        where the tempo hardly changes."""
        out: list[tuple[float, float]] = []
        for k in range(len(self.beats) - 1):
            bpm = 60.0 / max(1e-3, self.beats[k + 1] - self.beats[k])
            if not out or abs(bpm / out[-1][1] - 1) > 0.015:
                out.append((float(k), round(bpm, 2)))
        return out or [(0.0, 100.0)]


def _weights(onsets: np.ndarray, ends: np.ndarray) -> np.ndarray:
    ioi = np.diff(np.append(onsets, onsets[-1] + max(0.3, ends[-1] - onsets[-1])))
    held = np.minimum(np.maximum(ends - onsets, 0.05), 2.0)
    return np.clip(0.6 * ioi + 0.4 * held, 0.05, 2.5)


def _envelope(onsets, w, length):
    n = int(length / FRAME) + 2
    env = np.zeros(n)
    idx = np.clip((onsets / FRAME).astype(int), 0, n - 1)
    np.add.at(env, idx, w)
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.25) ** 2)              # +-60 ms of give
    return np.convolve(env, k / k.max(), mode="same")


def _dp_beats(env: np.ndarray, period: int, tight: float = 6.0) -> tuple[np.ndarray, float]:
    """Ellis's DP: beats on strong onsets, each about ``period`` frames after the last."""
    n = len(env)
    score = env.copy()
    back = np.full(n, -1)
    lo, hi = max(1, int(period * 0.6)), int(period * 1.6)
    offs = np.arange(lo, hi + 1)
    penalty = -tight * np.log(offs / period) ** 2
    for t in range(lo, n):
        cand = t - offs
        ok = cand >= 0
        if not ok.any():
            continue
        vals = score[cand[ok]] + penalty[ok]
        j = int(np.argmax(vals))
        if vals[j] > 0:
            score[t] = env[t] + vals[j]
            back[t] = cand[ok][j]
    # end on the best score in the last period
    tail = max(0, n - period)
    t = tail + int(np.argmax(score[tail:]))
    beats = [t]
    while back[t] >= 0:
        t = back[t]
        beats.append(t)
    beats = np.array(beats[::-1]) * FRAME
    return beats, float(score.max())


def track_beats(onsets, ends, guess_bpm: float = 0.0) -> tuple[np.ndarray, float]:
    """(beat times, quality) following the singer's tempo."""
    onsets, ends = np.asarray(onsets, float), np.asarray(ends, float)
    if len(onsets) < 3:
        p = 60.0 / (guess_bpm or 100.0)
        start = float(onsets[0]) if len(onsets) else 0.0
        return start + p * np.arange(max(2, int((ends.max() - start) / p) + 2 if len(ends) else 2)), 0.0
    w = _weights(onsets, ends)
    env = _envelope(onsets, w, float(ends.max()) + 1.0)
    guesses = []
    if guess_bpm > 0:                                  # the tracker's guess and its common mistakes
        guesses += [guess_bpm * r for r in (0.5, 2 / 3, 0.75, 1.0, 4 / 3, 1.5, 2.0)]
    ioi = np.diff(onsets)
    ioi = ioi[(ioi > 0.2) & (ioi < 2.0)]
    if len(ioi):
        guesses += [60.0 / float(np.median(ioi))]
    best = None
    for bpm in guesses:
        if not 50 <= bpm <= 170:
            continue
        period = int(round(60.0 / bpm / FRAME))
        beats, _s = _dp_beats(env, period)
        if len(beats) < 3:
            continue
        # how much of the held time starts on a beat, per beat -- and prefer walking tempi
        hit = 0.0
        for t, wt in zip(onsets, w):
            d = np.min(np.abs(beats - t)) / (60.0 / bpm)
            hit += wt * math.exp(-0.5 * (d / 0.12) ** 2)
        reg = float(np.std(np.diff(beats)) / np.mean(np.diff(beats)))
        prior = math.exp(-0.5 * (math.log2(bpm / 90.0) / 0.5) ** 2)
        q = hit / w.sum() * (0.6 + 0.4 * prior) * (1.0 - min(0.5, reg))
        if best is None or q > best[1]:
            best = (beats, q)
    beats, q = best if best else (onsets, 0.0)
    # extend to cover every note, at the edge tempo
    p0, p1 = beats[1] - beats[0], beats[-1] - beats[-2]
    while beats[0] > onsets.min() + 0.15 * p0:
        beats = np.insert(beats, 0, beats[0] - p0)
    while beats[-1] < ends.max():
        beats = np.append(beats, beats[-1] + p1)
    return beats, q


def fit_meter(beat_pos: np.ndarray, weights: np.ndarray, pitches: np.ndarray | None = None,
              first_beat: int = 0, last_beat: int = 0) -> tuple[int, int, float]:
    """(beats per bar 3 or 4, downbeat beat index, margin over the other meter) from onsets in beats."""
    if len(beat_pos) == 0:
        return 4, 0, 0.0
    n = max(last_beat, int(math.ceil(beat_pos.max()))) + 2
    accent = np.zeros(n)
    idx = np.round(beat_pos).astype(int)
    near = (np.abs(beat_pos - idx) < 0.25) & (idx >= 0)
    np.add.at(accent, idx[near], weights[near])
    if pitches is not None and len(pitches) > 1:
        jump = np.abs(np.diff(pitches, prepend=pitches[0]))
        sel = near & (jump >= 3)
        np.add.at(accent, idx[sel], 0.2)
    accent = accent / (accent.max() or 1.0)
    span = np.arange(max(0, first_beat), n)
    best: dict[int, tuple[float, int]] = {}
    for m in (2, 3, 4):
        for o in range(m):
            down = span[(span - (first_beat + o)) % m == 0]
            others = span[(span - (first_beat + o)) % m != 0]
            if len(down) < 2 or not len(others):
                continue
            score = accent[down].mean() - accent[others].mean()
            if m not in best or score > best[m][0]:
                best[m] = (score, first_beat + o)
    s2, s3, s4 = best.get(2, (-9, 0)), best.get(3, (-9, 0)), best.get(4, (-9, 0))
    duple = max(s2, s4)
    if s3[0] > duple[0] + 0.03:
        return 3, s3[1], s3[0] - duple[0]
    down = s4[1] if s4[0] >= s2[0] - 0.05 else s2[1]
    return 4, down, duple[0] - s3[0]


#: Sung takes, bar templates on the eighth grid (beat 1, its "and", beat 2 ...).
SUNG_TEMPLATES = {3: (1.0, 0.1, 0.35, 0.1, 0.35, 0.1), 4: (1.0, 0.1, 0.3, 0.1, 0.6, 0.1, 0.3, 0.1)}
#: Tuned on 72 Bach sopranos (36 in 3/4, 36 in 4/4) performed like sung takes -- rubato, held phrase ends,
#: breaths, jitter, split notes -- then checked on the real takes (tools/meter_eval.py).
SUNG = {"dur_exp": 0.8, "leap": 0.3, "phrase_hold": 3.0, "min_notes": 3, "four_bias": 0.06, "period": 0.5,
        "margin_scale": 1.5}


def _phrases(starts: np.ndarray, durs: np.ndarray, hold: float) -> list[np.ndarray]:
    """Index runs between breaths: a rest of half a beat or more, or a note held ``hold`` beats or longer."""
    out, cur = [], []
    for i in range(len(starts)):
        cur.append(i)
        if i + 1 == len(starts) or starts[i + 1] - (starts[i] + durs[i]) >= 0.5 or durs[i] >= hold:
            out.append(np.array(cur))
            cur = []
    return out


def sung_meter(notes: list) -> tuple[int, float]:
    """(3 or 4 beats a bar, margin) for a sung take's notes on its tracked beats.

    A singer without a click holds phrase ends and breathes as long as they like, so the tracked beat count
    slips at every breath and one bar phase for the whole take falls apart after the first phrase (2 of 5
    right on the voice-session takes). Here each phrase picks its own bar phase: the meter whose strong beats
    best catch the held notes *within* phrases wins, with the accent series' periodicity at one and two bars
    (also within phrases) as a second vote. 2/4 folds into 4/4; 6/8 is the user's call (its beats are
    tracked as three quarters a bar, so it reads as 3)."""
    P = SUNG
    st = np.array([n.start for n in notes], float)
    du = np.array([max(0.0, n.end - n.start) for n in notes], float)
    pi = np.array([n.pitch for n in notes], float)
    if len(st) < 6:
        return 4, 0.0
    w = np.clip(du, 0.1, 4.0) ** P["dur_exp"]
    w = w + P["leap"] * (np.abs(np.diff(pi, prepend=pi[0])) >= 3)
    e = np.round(st * 2).astype(int)
    runs = [r for r in _phrases(st, du, P["phrase_hold"]) if len(r) >= P["min_notes"]] or [np.arange(len(st))]
    count = sum(len(r) for r in runs)
    score = {}
    for m, tpl in SUNG_TEMPLATES.items():
        t = np.asarray(tpl, float)
        t = (t - t.mean()) / t.std()
        L = len(t)
        fit_sum = period_sum = 0.0
        for r in runs:
            fit_sum += max(float(np.sum(w[r] * t[(e[r] - o) % L]) / w[r].sum()) for o in range(0, L, 2)) * len(r)
            ee = e[r] - e[r].min()
            series = np.zeros(int(ee.max()) + 1)
            np.add.at(series, ee, w[r])
            series -= series.mean()
            d = float(series @ series) or 1.0
            lags = [k for k in (2 * m, 4 * m) if k < len(series)]
            period_sum += (np.mean([series[:-k] @ series[k:] / d for k in lags]) if lags else 0.0) * len(r)
        score[m] = (fit_sum + P["period"] * period_sum) / count
    diff = score[3] - score[4] - P["four_bias"]
    return (3 if diff > 0 else 4), round(abs(diff) * P["margin_scale"], 3)


def detect_key(pitches, durations, last_pitch: int | None = None) -> tuple[int, str, float]:
    """(tonic pitch class, "major"/"minor", correlation) for a melody."""
    hist = np.zeros(12)
    for p, d in zip(pitches, durations):
        hist[int(p) % 12] += float(d)
    if hist.sum() == 0:
        return 0, "major", 0.0
    best = (-9.0, 0, "major")
    for root in range(12):
        for prof, mode in ((MAJOR, "major"), (MINOR, "minor")):
            r = float(np.corrcoef(hist, np.roll(prof, root))[0, 1])
            if last_pitch is not None and int(last_pitch) % 12 == root:
                r += 0.12
            if r > best[0]:
                best = (r, root, mode)
    return best[1], best[2], best[0]


@dataclass
class QNote:
    start: float        # beats from the grid's first beat
    end: float
    pitch: int
    sung: float = 0.0
    amp: float = 0.7


def quantise(onsets, ends, pitches, grid: Grid, sung=None, amps=None, tolerance: float = 0.4) -> list[QNote]:
    """Notes on the grid: an onset within ``tolerance`` of a subdivision of its beat snaps to it (else to the
    nearest twelfth); a note runs on to the next onset across a gap of under half a beat."""
    sub = grid.subdivision
    out: list[QNote] = []
    for i, (t, e, p) in enumerate(zip(onsets, ends, pitches)):
        b = grid.beat_of(t)
        q = round(b * sub) / sub
        start = q if abs(b - q) <= tolerance / sub else round(b * 12) / 12
        out.append(QNote(start, grid.beat_of(e), int(p), float(sung[i]) if sung is not None else float(p),
                         float(amps[i]) if amps is not None else 0.7))
    out.sort(key=lambda n: n.start)
    merged: list[QNote] = []
    for n in out:                            # two onsets on one grid point: the longer note wins
        if merged and abs(n.start - merged[-1].start) < 1e-6:
            if n.end - n.start > merged[-1].end - merged[-1].start:
                merged[-1] = n
            continue
        merged.append(n)
    for a, b in zip(merged, merged[1:]):
        gap = b.start - a.end
        a.end = b.start if gap < 0.5 else round(a.end * sub) / sub
        a.end = min(max(a.end, a.start + 1.0 / sub), b.start)
    if merged:
        last = merged[-1]
        last.end = max(last.start + 1.0 / sub, round(last.end * sub) / sub)
    return merged


def fit(onsets, ends, pitches, guess_bpm: float = 0.0, sung=None, amps=None,
        meter: int | None = None) -> tuple[Grid, list[QNote]]:
    """The whole grid of a sung melody (seconds in) and its notes on it. ``meter`` forces 3 or 4."""
    from .threads import one_thread

    with one_thread():
        return _fit(onsets, ends, pitches, guess_bpm, sung, amps, meter)


def _fit(onsets, ends, pitches, guess_bpm: float = 0.0, sung=None, amps=None,
         meter: int | None = None) -> tuple[Grid, list[QNote]]:
    onsets, ends = np.asarray(onsets, float), np.asarray(ends, float)
    pitches = np.asarray(pitches, int)
    beats, q = track_beats(onsets, ends, guess_bpm)
    grid = Grid(beats=beats, confidence=round(q, 3))
    w = _weights(onsets, ends) if len(onsets) else np.zeros(0)
    pos = np.array([grid.beat_of(t) for t in onsets]) if len(onsets) else np.zeros(0)
    first = int(math.floor(pos.min() + 0.25)) if len(pos) else 0
    m, down, margin = fit_meter(pos, w, pitches, first, len(beats) - 1)
    notes = quantise(onsets, ends, pitches, grid, sung, amps)
    sung_margin = None
    if meter not in (2, 3, 4) and len(notes) >= 6:      # sung: decide the bar phrase by phrase (sung_meter)
        meter, sung_margin = sung_meter(notes)
    if meter in (2, 3, 4):
        m2, down2, _ = fit_meter(pos, w, pitches, first, len(beats) - 1) if meter == m else (meter, first, 0.0)
        if meter != m:                         # the best downbeat for the meter asked for
            best = None
            for o in range(meter):
                span = np.arange(first, len(beats))
                dn = span[(span - (first + o)) % meter == 0]
                score = sum(w[i] for i in range(len(pos)) if abs(pos[i] - round(pos[i])) < 0.25
                            and int(round(pos[i])) in set(dn.tolist()))
                if best is None or score > best[0]:
                    best = (score, first + o)
            down2 = best[1]
        m, down, margin = meter, down2, (sung_margin if sung_margin is not None else 0.0)
    grid.beats_per_bar, grid.downbeat, grid.meter_margin = m, int(down), round(margin, 3)
    grid.notes_raw = (onsets, ends, pitches)
    return grid, notes


def fit_result(result: dict, meter: int | None = None) -> tuple[Grid, list[QNote]]:
    """``meter``: None (as found), 3, 4, or 6 (6/8: the tracked beats are dotted quarters, two a bar)."""
    if meter == 6:
        grid, notes = fit_result(result, 2)
        grid.compound = True
        return grid, notes
    return _fit_result(result, meter)


def meter_label(grid) -> str:
    return "6/8" if getattr(grid, "compound", False) else f"{grid.beats_per_bar}/4"


def meter_from_taps(taps: list[float], grid) -> tuple[int, int]:
    """(meter 3, 4 or 6, the beat index bar 1 starts on) from taps on the downbeats (seconds into the take): the
    taps' spacing, counted in the grid's tracked beats, is the bar."""
    taps = sorted(float(t) for t in taps)
    if len(taps) < 2:
        raise ValueError("Tap at least two downbeats.")
    spans = [grid.beat_of(b) - grid.beat_of(a) for a, b in zip(taps, taps[1:])]
    per_bar = float(np.median(spans))
    first = int(round(grid.beat_of(taps[0])))
    if per_bar < 2.5:
        meter = 6 if grid.subdivision == 3 else 4          # two tracked beats a bar: 6/8, or 2/4 read as 4/4
    elif per_bar < 3.5:
        meter = 3
    elif per_bar < 5.0:
        meter = 4
    else:
        meter = 6 if per_bar < 7.0 else 4                  # beats tracked at the eighth: 6 eighths a bar
    return meter, first


def _fit_result(result: dict, meter: int | None = None) -> tuple[Grid, list[QNote]]:
    """:func:`fit` on the ai/ engine's melody result (core.melody: notes [start, end, pitch, amp, sung])."""
    rows = result.get("notes", [])
    return fit([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
               float(result.get("tempo_bpm") or 0.0),
               [r[4] if len(r) > 4 else r[2] for r in rows], [r[3] if len(r) > 3 else 0.7 for r in rows], meter)


def on_grid_share(notes: list[QNote], sub: int = 2) -> float:
    """Share of notes starting on a beat or half beat (the audit's "on the grid")."""
    if not notes:
        return 0.0
    return sum(abs(n.start * sub - round(n.start * sub)) < 1e-6 for n in notes) / len(notes)


# --------------------------------------------------------------------------- meter, v2: metric templates
#: Metric weight of each eighth-note position in a bar (the strong beat first). 2/4 reads as 4/4.
TEMPLATES = {
    "4/4": (1.0, 0.05, 0.3, 0.05, 0.65, 0.05, 0.3, 0.05),
    "3/4": (1.0, 0.05, 0.4, 0.05, 0.4, 0.05),
    "6/8": (1.0, 0.2, 0.2, 0.65, 0.2, 0.2),
}
#: A small preference for the commoner meter when the evidence is even.
PRIOR = {"4/4": 0.03, "3/4": 0.0, "6/8": -0.02}
#: How much the bar-length periodicity counts against the template fit (tuned on 50 Bach sopranos).
PERIOD_WEIGHT = 1.0


def accent_weights(starts, durations, pitches=None) -> np.ndarray:
    """How strongly each note marks its place in the bar: held long (duration^1.2), a phrase end (a long note,
    or a rest after it) more, a leap into it a little."""
    starts, durations = np.asarray(starts, float), np.asarray(durations, float)
    if not len(starts):
        return np.zeros(0)
    d = np.clip(durations, 0.1, 4.0)
    w = d ** 1.2
    nxt = np.append(starts[1:], starts[-1] + durations[-1] + 1.0)
    gap = nxt - (starts + durations)
    med = float(np.median(d))
    w = w + np.where((gap >= 0.5) | (d >= 2 * med), 0.8, 0.0)
    if pitches is not None and len(pitches) > 1:
        jump = np.abs(np.diff(np.asarray(pitches, float), prepend=pitches[0]))
        w = w + np.where(jump >= 4, 0.2, 0.0)
    return w


def detect_meter(starts, durations, pitches=None) -> tuple[str, float, float, dict]:
    """(meter "4/4" | "3/4" | "6/8", downbeat offset in beats, margin over the runner-up, scores) for notes
    whose onsets are in quarter-note beats -- a score's, or a sung take's on its tracked beats.

    The accents (:func:`accent_weights`) are folded onto eighth-note positions and correlated with each meter's
    template at every phase; the bar length that lines the long notes and phrase ends up with its strong
    beats wins."""
    starts = np.asarray(starts, float)
    if len(starts) < 6:
        return "4/4", 0.0, 0.0, {}
    w = accent_weights(starts, durations, pitches)
    e = np.round(starts * 2).astype(int)                   # eighth-note positions
    # periodicity: phrases run 2 or 4 bars, so the accents repeat at 1, 2 and 4 bar lengths
    e0 = e - e.min()
    series = np.zeros(int(e0.max()) + 1)
    np.add.at(series, e0, w)
    series -= series.mean()
    denom = float(np.dot(series, series)) or 1.0

    def ac(lag: int) -> float:
        return float(np.dot(series[:-lag], series[lag:]) / denom) if 0 < lag < len(series) else 0.0

    period = {L: np.mean([ac(L * k) for k in (1, 2, 4)]) for L in (6, 8)}
    best: dict[str, tuple[float, int]] = {}
    for meter, tpl in TEMPLATES.items():
        t = np.asarray(tpl, float)
        t = (t - t.mean()) / t.std()
        L = len(t)
        for phase in range(L):
            score = float(np.sum(w * t[(e - phase) % L]) / w.sum()) + PRIOR[meter] + PERIOD_WEIGHT * period[L]
            if meter not in best or score > best[meter][0]:
                best[meter] = (score, phase)
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
    (meter, (score, phase)), runner = ranked[0], ranked[1][1][0]
    return meter, phase / 2.0, score - runner, {m: round(s, 3) for m, (s, _p) in best.items()}
