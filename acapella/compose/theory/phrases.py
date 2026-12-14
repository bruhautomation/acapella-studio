"""Melodic ideas for the co-writer: continue a line, answer a phrase, vary it, fill a gap, end it.

Every idea starts from the user's own motif (the selected notes, or the phrase before the cursor) and a known
musical move, so it sounds like *their* tune rather than a random walk:

* **sequence** -- the motif again a scale step higher or lower;
* **mirror** -- the motif upside down (its intervals inverted, in the key);
* **same rhythm, new notes** -- the motif's rhythm, the pitches re-chosen to land on chord tones;
* **stepwise to home** -- the motif's rhythm, the line stepping down to the tonic (an answer, an ending);
* **ornament** / **simplify** (variations) -- passing notes into the leaps, or only the strong-beat notes;
* **pickup** (fills) -- a short run that steps into the next note.

Each strategy makes a few candidates (seeded, so the same request gives the same ideas), and :func:`score`
rates them on what makes a line good to sing and right for the song: no leap wider than an octave, few wide
leaps, a leap turned back by step, the part's range and comfortable middle, chord tones on the strong beats,
notes in the key, a smooth join to the notes before and after, the motif's rhythm kept, and a cadence where
the intent needs one. :func:`ideas` returns the best few that differ from each other.

Pure numpy; a request takes a few milliseconds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
#: Chord per bar for new bars (scale degrees of the root, 0-based), by intent and number of bars.
TEMPLATES = {"continue": (3, 4, 0, 4), "answer": (0, 3, 4, 0), "ending": (4, 0), "variation": (), "fill": ()}


@dataclass
class Line:
    notes: list[tuple[float, float, int]]
    strategy: str
    label: str
    score: float = 0.0
    metrics: dict = field(default_factory=dict)


@dataclass
class Context:
    """Everything a melodic idea needs to know (all beats are song beats)."""
    tonic: int
    mode: str
    beats_per_bar: int
    bar_of: object                             # beat -> (bar, beat in bar)
    lo: int                                    # the part's range
    hi: int
    motif: list[tuple[float, float, int]]      # the notes the idea grows from
    before: list[tuple[float, float, int]]     # the part's notes before the span (context)
    after: list[tuple[float, float, int]]      # the part's notes after it
    start: float                               # the span the idea fills
    end: float
    chord_at: object = None                    # beat -> set of chord pitch classes, or None


def scale(tonic: int, mode: str) -> tuple[int, ...]:
    return tuple((tonic + i) % 12 for i in (MINOR if mode == "minor" else MAJOR))


def _ladder(tonic: int, mode: str, lo: int, hi: int) -> list[int]:
    pcs = set(scale(tonic, mode))
    return [p for p in range(lo - 12, hi + 13) if p % 12 in pcs]


def _deg_step(p: int, steps: int, ladder: list[int]) -> int:
    """``p`` moved ``steps`` scale steps (a note outside the key snaps to the nearest scale note first)."""
    i = int(np.argmin([abs(x - p) for x in ladder]))
    return ladder[max(0, min(len(ladder) - 1, i + steps))]


def _strong(ctx: Context, beat: float) -> bool:
    pos = ctx.bar_of(beat)[1]
    return abs(pos - round(pos)) < 1e-6 and (round(pos) == 0 or (ctx.beats_per_bar == 4 and round(pos) == 2))


def _bar_chords(ctx: Context, intent: str):
    """For new bars (nothing sung there yet): the template's chord on each bar, as pitch-class sets."""
    tpl = TEMPLATES.get(intent) or (0,)
    sc = scale(ctx.tonic, ctx.mode)
    b0 = ctx.bar_of(ctx.start)[0]
    b1 = ctx.bar_of(max(ctx.start, ctx.end - 1e-6))[0]
    n = b1 - b0 + 1
    seq = list(tpl[-n:]) if n <= len(tpl) else [tpl[k % len(tpl)] for k in range(n - len(tpl))] + list(tpl)

    def at(beat: float) -> set[int]:
        k = min(len(seq) - 1, max(0, ctx.bar_of(beat)[0] - b0))
        d = seq[k]
        return {sc[d % 7], sc[(d + 2) % 7], sc[(d + 4) % 7]}
    return at


def _fit_rhythm(motif, start: float, end: float) -> list[tuple[float, float]]:
    """The motif's rhythm (onsets and lengths relative to its first bar line) tiled over [start, end)."""
    if not motif:
        step = 1.0
        return [(t, min(end, t + step)) for t in np.arange(start, end - 1e-6, step)]
    m0 = motif[0][0]
    span = max(1.0, math.ceil((motif[-1][1] - m0) - 1e-6))
    out, base = [], start
    while base < end - 1e-6:
        for s, e, _p in motif:
            a, b = base + (s - m0), base + (e - m0)
            if a >= end - 1e-6:
                break
            out.append((a, min(b, end)))
        base += span
    return out


def _pitch_walk(rhythm, ctx: Context, chord_at, rng, start_pitch: int, home: bool, ladder,
                before=None) -> list[int]:
    """Pitches for a rhythm, one note at a time, each drawn from what real tunes do next (the melody model,
    :mod:`.melody_ngram`, given the notes before it), nudged to chord tones on strong beats, the part's
    comfortable middle, and home on the last note if asked. Without the model: mostly steps."""
    from . import melody_ngram as MN

    use_model = MN.available()
    out, p = [], start_pitch
    lead_in = list(ctx.before if before is None else before)[-8:]
    hist = MN.symbols(lead_in, ctx.tonic) if use_model else []
    prev = lead_in[-1][2] if lead_in else None
    mid = (ctx.lo + ctx.hi) / 2
    for k, (a, b) in enumerate(rhythm):
        last = k == len(rhythm) - 1
        options = []
        for step in (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5):
            q = _deg_step(p, step, ladder)
            if not ctx.lo <= q <= ctx.hi or q % 12 not in set(scale(ctx.tonic, ctx.mode)):
                continue
            if use_model:
                w = MN.prob(hist, MN.symbol(prev, q, b - a, ctx.tonic))
            else:
                w = {0: 0.5, 1: 3.0, -1: 3.0, 2: 1.6, -2: 1.6, 3: 0.6, -3: 0.6, 4: 0.3, -4: 0.3}.get(step, 0.1)
            if chord_at is not None and _strong(ctx, a):
                w *= 2.0 if q % 12 in chord_at(a) else 0.5
            w *= math.exp(-0.5 * ((q - mid) / 7.0) ** 2) + 0.2
            if last and home:
                w *= 8.0 if q % 12 == ctx.tonic else (1.5 if chord_at and q % 12 in chord_at(a) else 0.2)
            options.append((q, w))
        if not options:
            options = [(max(ctx.lo, min(ctx.hi, p)), 1.0)]
        options = list({q: w for q, w in options}.items())
        qs, ws = zip(*options)
        ws = np.asarray(ws, float)
        p = int(qs[int(rng.choice(len(qs), p=ws / ws.sum()))])
        out.append(p)
        if use_model:
            hist.append(MN.symbol(prev, p, b - a, ctx.tonic))
        prev = p
    return out


def _transform(motif, ctx: Context, ladder, start: float, steps: int = 0, invert: bool = False):
    """The motif moved to ``start``, ``steps`` scale steps away, or mirrored around its first note."""
    m0, first = motif[0][0], motif[0][2]
    i0 = int(np.argmin([abs(x - first) for x in ladder]))
    out = []
    for s, e, p in motif:
        i = int(np.argmin([abs(x - p) for x in ladder]))
        j = i0 - (i - i0) if invert else i
        j = max(0, min(len(ladder) - 1, j + steps))
        out.append((start + (s - m0), start + (e - m0), ladder[j]))
    return out


def _fit_range(notes, ctx: Context):
    if not notes:
        return notes
    ps = [p for *_x, p in notes]
    shift = 0
    while max(ps) + shift > ctx.hi and min(ps) + shift - 12 >= ctx.lo - 2:
        shift -= 12
    while min(ps) + shift < ctx.lo and max(ps) + shift + 12 <= ctx.hi + 2:
        shift += 12
    return [(s, e, p + shift) for s, e, p in notes]


def _clip(notes, start: float, end: float):
    out = [(max(start, s), min(end, e), p) for s, e, p in notes if s < end - 1e-6 and e > start + 1e-6]
    return [(s, e, p) for s, e, p in out if e - s > 1e-3]


# --------------------------------------------------------------------------- scoring
def score(notes, ctx: Context, intent: str, chord_at=None) -> tuple[float, dict]:
    """Higher is better. The parts, as plain numbers, are in the metrics."""
    if not notes:
        return -99.0, {}
    ps = np.array([p for *_x, p in notes])
    ivs = np.diff(ps) if len(ps) > 1 else np.zeros(0)
    a = np.abs(ivs)
    m = {"notes": len(notes), "lo": int(ps.min()), "hi": int(ps.max())}
    m["octave_plus_leaps"] = int(np.sum(a > 12))
    m["wide_leaps"] = int(np.sum(a > 7))
    m["step_share"] = round(float(np.mean(a <= 2)) if len(a) else 1.0, 3)
    m["repeat_share"] = round(float(np.mean(a == 0)) if len(a) else 0.0, 3)
    # a leap (5 semitones or more) should turn back by step
    unrecovered = 0
    for k in range(len(ivs) - 1):
        if abs(ivs[k]) >= 5 and not (np.sign(ivs[k + 1]) == -np.sign(ivs[k]) and abs(ivs[k + 1]) <= 2):
            unrecovered += 1
    m["unrecovered_leaps"] = unrecovered
    m["out_of_range"] = int(np.sum((ps < ctx.lo) | (ps > ctx.hi)))
    scl = scale(ctx.tonic, ctx.mode)
    sc = set(scl)
    m["out_of_key"] = int(sum(p % 12 not in sc for p in ps))
    mid = (ctx.lo + ctx.hi) / 2
    m["tessitura"] = round(float(np.mean(np.abs(ps - mid))) / 12, 3)
    strong = [(s, p) for s, _e, p in notes if _strong(ctx, s)]
    if chord_at is not None and strong:
        m["strong_chord_tones"] = round(sum(p % 12 in chord_at(s) for s, p in strong) / len(strong), 3)
    else:
        m["strong_chord_tones"] = 1.0
    join = 0.0
    if ctx.before:
        join += abs(notes[0][2] - ctx.before[-1][2])
    if ctx.after and intent in ("fill", "variation"):
        join += abs(ctx.after[0][2] - notes[-1][2])
    m["join"] = round(join, 1)
    if intent in ("answer", "ending"):
        m["cadence"] = 1.0 if ps[-1] % 12 == ctx.tonic else (0.5 if ps[-1] % 12 in (scl[2], scl[4]) else 0.0)
    elif intent == "continue":
        m["cadence"] = 1.0 if chord_at is None or ps[-1] % 12 in chord_at(notes[-1][0]) else 0.3
    else:
        m["cadence"] = 1.0
    if ctx.motif and intent in ("continue", "answer", "variation"):
        mr = {round((s - ctx.motif[0][0]) % ctx.beats_per_bar * 4) for s, *_x in ctx.motif}
        nr = {round((s - notes[0][0]) % ctx.beats_per_bar * 4) for s, *_x in notes}
        m["motif_rhythm"] = round(len(mr & nr) / max(1, len(mr | nr)), 3)
    else:
        m["motif_rhythm"] = 0.5
    # how natural the line is after the notes before it (bits per note under the melody model of real tunes):
    # the main term. Chord tones and steps alone rewarded aimless walks over the motif's own sequences (the
    # audit: the app's score had no relation to how natural an idea sounded)
    from . import melody_ngram as MN

    bpn = MN.bits(notes, ctx.tonic, ctx.before[-8:]) if MN.available() else 6.0
    m["bits_per_note"] = round(float(bpn), 3)
    # (no floor on it: a low figure is mostly the motif coming back, which real tunes do all the time; the
    # bland kind -- the same note over and over -- is the repeat penalty's job. The audit: with a floor at 3.5
    # the card ranked first beat only 58% of the candidates on idiomaticity, without it ~75%)
    m["motif_copy"] = 1.0 if ctx.motif and intent in ("continue", "answer") and _same_shape(notes, ctx.motif) \
        else 0.0
    # (an answer or an ending that does not come home is not one, however natural its notes)
    cadence_w = 4.0 if intent in ("answer", "ending") else 1.2
    total = (-4.0 * bpn + 1.2 * m["strong_chord_tones"] - 2.0 * m["motif_copy"] + cadence_w * m["cadence"]
             + 0.8 * m["motif_rhythm"] - 3.0 * max(0.0, m["repeat_share"] - 0.25)
             - 12.0 * m["octave_plus_leaps"] - 1.5 * m["wide_leaps"] - 0.35 * m["unrecovered_leaps"]
             - 6.0 * m["out_of_range"] - 1.5 * m["out_of_key"] - 1.2 * m["tessitura"] - 0.08 * max(0.0, join - 4))
    return round(float(total), 3), m


def _same_shape(a, b) -> bool:
    """The same notes in the same rhythm, wherever they start (a copy of the motif, not a continuation)."""
    if len(a) != len(b):
        return False
    return [(round((x[0] - a[0][0]) * 4), x[2] - a[0][2]) for x in a] == \
        [(round((y[0] - b[0][0]) * 4), y[2] - b[0][2]) for y in b] and a[0][2] == b[0][2]


def _distance(a, b) -> float:
    if not a or not b:
        return 1.0
    n = max(len(a), len(b))
    pa = [p for *_x, p in a] + [0] * (n - len(a))
    pb = [p for *_x, p in b] + [0] * (n - len(b))
    ra = [round(s * 4) for s, *_x in a] + [-1] * (n - len(a))
    rb = [round(s * 4) for s, *_x in b] + [-1] * (n - len(b))
    return (sum(x != y for x, y in zip(pa, pb)) + 0.5 * sum(x != y for x, y in zip(ra, rb))) / n


# --------------------------------------------------------------------------- the ideas
LABELS = {
    "sequence_up": "Sequence, a step up", "sequence_down": "Sequence, a step down",
    "mirror": "Mirror (upside down)", "rhythm": "Same rhythm, new notes", "home": "Steps down to home",
    "homeward": "Your rhythm, comes home",
    "ornament": "Ornamented (passing notes)", "simplify": "Simpler (strong beats only)",
    "pickup": "Pickup run into the next note", "again": "Your motif again, new ending", "neighbour": "Neighbour-note turn", "echo": "Echo, an octave away",
}


def candidates(intent: str, ctx: Context, seed: int = 0) -> list[Line]:
    rng = np.random.default_rng(seed)
    ladder = _ladder(ctx.tonic, ctx.mode, ctx.lo, ctx.hi)
    span = ctx.end - ctx.start
    new_bars = intent in ("continue", "answer", "ending")
    chord_at = ctx.chord_at if (ctx.chord_at is not None and not new_bars) else _bar_chords(ctx, intent)
    motif = ctx.motif or ctx.before[-8:]
    last = (ctx.before[-1][2] if ctx.before else (motif[-1][2] if motif else (ctx.lo + ctx.hi) // 2))
    out: list[Line] = []

    def add(notes, strategy):
        notes = _clip(_fit_range(notes, ctx), ctx.start, ctx.end)
        if notes:
            out.append(Line(notes, strategy, LABELS[strategy]))

    if intent in ("continue", "answer", "ending"):
        if motif:
            for steps, name in ((1, "sequence_up"), (-1, "sequence_down")):
                t = _transform(motif, ctx, ladder, ctx.start, steps=steps)
                add([(s, e, p) for s, e, p in _tile(t, ctx.start, ctx.end)], name)
            add(_tile(_transform(motif, ctx, ladder, ctx.start, invert=True), ctx.start, ctx.end), "mirror")
        rhythm = _fit_rhythm(motif, ctx.start, ctx.end)
        if motif and intent in ("continue", "answer"):
            # the commonest real continuation: the opening again, its last notes re-written to go somewhere
            # new (or home, for an answer)
            again = _tile(_transform(motif, ctx, ladder, ctx.start), ctx.start, ctx.end)
            again = [n for n in again if n[0] < ctx.end - 1e-6]
            keep = max(1, int(round(len(again) * 0.55)))
            for k in range(4):
                tail = _pitch_walk([(a, b) for a, b, _p in again[keep:]], ctx, chord_at, rng, again[keep - 1][2],
                                   intent == "answer" or k % 2 == 1, ladder,
                                   before=list(ctx.before) + again[:keep])
                add(again[:keep] + [(a, b, q) for (a, b, _p), q in zip(again[keep:], tail)], "again")
        for k in range(6):
            home = intent in ("answer", "ending") or k % 2 == 1
            ps = _pitch_walk(rhythm, ctx, chord_at, rng, last, home, ladder)
            add([(a, b, p) for (a, b), p in zip(rhythm, ps)], "homeward" if home and intent != "continue" else "rhythm")
        if intent in ("answer", "ending"):
            # a plain descent to the tonic on the motif's rhythm
            target = min((p for p in ladder if p % 12 == ctx.tonic and ctx.lo <= p <= ctx.hi),
                         key=lambda p: abs(p - last), default=last)
            n = len(rhythm)
            path = [_deg_step(target, n - 1 - k, ladder) for k in range(n)]
            add([(a, b, p) for (a, b), p in zip(rhythm, path)], "home")
    elif intent == "variation":
        src = ctx.motif
        if src:
            # ornament: passing notes into leaps of a third or more, in the first half of the longer note
            orn = []
            for k, (s, e, p) in enumerate(src):
                nxt = src[k + 1][2] if k + 1 < len(src) else None
                if nxt is not None and abs(nxt - p) >= 3 and e - s >= 1.0:
                    mid = s + (e - s) / 2
                    orn += [(s, mid, p), (mid, e, _deg_step(p, 1 if nxt > p else -1, ladder))]
                else:
                    orn.append((s, e, p))
            add(orn, "ornament")
            strong = [(s, e, p) for s, e, p in src if _strong(ctx, s) or e - s >= 1.0]
            simple = [(s, (strong[k + 1][0] if k + 1 < len(strong) else src[-1][1]), p) for k, (s, _e, p) in enumerate(strong)]
            add(simple, "simplify")
            rhythm = [(s, e) for s, e, _p in src]
            for k in range(5):
                ps = _pitch_walk(rhythm, ctx, chord_at, rng, ctx.before[-1][2] if ctx.before else src[0][2], False, ladder)
                add([(a, b, p) for (a, b), p in zip(rhythm, ps)], "rhythm")
            turn = []
            for s, e, p in src:
                if e - s >= 1.0:
                    q = (e - s) / 4
                    turn += [(s, s + q, p), (s + q, s + 2 * q, _deg_step(p, 1, ladder)), (s + 2 * q, e, p)]
                else:
                    turn.append((s, e, p))
            add(turn, "neighbour")
    elif intent == "fill":
        target = ctx.after[0][2] if ctx.after else last
        for n_notes, step in ((2, 1), (3, 1), (4, 1), (2, -1), (3, -1), (4, -1)):
            dur = min(span, n_notes * 0.5)
            t0 = ctx.end - dur
            run = [_deg_step(target, step * (n_notes - k), ladder) for k in range(n_notes)]
            add([(t0 + k * dur / n_notes, t0 + (k + 1) * dur / n_notes, p) for k, p in enumerate(run)], "pickup")
    for line in out:
        line.score, line.metrics = score(line.notes, ctx, intent, chord_at)
    return out


def _tile(notes, start: float, end: float):
    """A transformed motif repeated (each time a step further on) to fill [start, end)."""
    if not notes:
        return notes
    span = max(1.0, math.ceil(notes[-1][1] - notes[0][0] - 1e-6))
    out, k = [], 0
    while start + k * span < end - 1e-6 and k < 16:
        out += [(s + k * span, e + k * span, p) for s, e, p in notes]
        k += 1
    return out


def ideas(intent: str, ctx: Context, how_many: int = 3, seed: int = 0) -> list[Line]:
    """The best ``how_many`` candidates that differ from each other (and from the motif, for variations)."""
    pool = sorted(candidates(intent, ctx, seed), key=lambda x: -x.score)
    kept: list[Line] = []
    for line in pool:
        if intent == "variation" and ctx.motif and _distance(line.notes, ctx.motif) < 0.15:
            continue
        if all(_distance(line.notes, k.notes) >= 0.3 for k in kept) and \
                sum(k.strategy == line.strategy for k in kept) < 2:
            kept.append(line)
        if len(kept) >= how_many:
            break
    return kept
