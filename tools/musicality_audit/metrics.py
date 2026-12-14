"""Musicality metrics, written independently of the app's own evaluator (compose/theory/evaluate.py).

Why separate: the co-writer ranks its ideas with evaluate.py / phrases.score, and the existing eval scripts
(tools/cowriter_eval.py) grade the ideas with the same functions -- so "the top idea beats Bach" only says the
ranking agrees with itself. These metrics never touch that code. Every number here is also computed for real
music (Bach's own alto/tenor/bass, the sheet-music a cappella arrangements, the folk tunes' real bars), so a
generated result is judged by *how far it is from what real music measures*, not by a threshold we made up.

Notes are (start_beat, end_beat, midi_pitch). Beats are quarter notes; ``num`` is beats per bar and
``origin`` the beat where bar 1 starts (pickups are before it).
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass

import numpy as np

MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR_NAT = (0, 2, 3, 5, 7, 8, 10)
MINOR_ALL = (0, 2, 3, 5, 7, 8, 10, 11, 9)        # natural + harmonic + melodic

#: Chord templates: quality -> intervals above the root. Kept small and classical on purpose: the labeler only
#: has to find the root and the basic colour; extensions are reported as "added tones", not as new chords.
TEMPLATES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7),
}
#: Comfortable choral ranges (MIDI). Wider than the app's ROLE_RANGES on purpose: we only flag what a
#: competent amateur singer would really struggle with.
RANGES = {"S": (60, 79), "A": (53, 74), "T": (48, 69), "B": (40, 62)}


def scale_of(tonic: int, mode: str) -> set[int]:
    return {(tonic + i) % 12 for i in (MINOR_ALL if mode.startswith("min") else MAJOR)}


def sounding(notes, t):
    """Pitch sounding at beat t (the note that covers t), else None."""
    for s, e, p in notes:
        if s - 1e-6 <= t < e - 1e-6:
            return p
    return None


def onset_at(notes, t):
    return any(abs(s - t) < 1e-6 for s, _e, _p in notes)


# =========================================================================== chord labelling
def label(weights: np.ndarray, bass_pc: int | None):
    """(root pc, quality) of a 12-bin pitch-class weight vector, or None for no clear chord."""
    total = weights.sum()
    if total <= 0:
        return None
    w = weights / total
    best, best_s = None, -9.0
    for root in range(12):
        for q, iv in TEMPLATES.items():
            ts = [(root + i) % 12 for i in iv]
            inside = float(sum(w[p] for p in ts))
            missing = sum(1 for p in ts if w[p] < 0.03)
            s = inside - 1.2 * (1 - inside) - 0.3 * missing - 0.02 * len(ts)
            if bass_pc is not None and root == bass_pc:
                s += 0.12
            if w[root] < 0.03:
                s -= 0.4
            if s > best_s:
                best, best_s = (root, q), s
    return best if best_s > 0.2 else None


def beat_chords(parts: list[list], start: float, end: float, bass_index: int = -1):
    """One chord label per beat from all voices (duration-weighted, bass counted extra)."""
    out = []
    b = math.floor(start)
    while b < end - 1e-6:
        w = np.zeros(12)
        bass_p = None
        for k, notes in enumerate(parts):
            for s, e, p in notes:
                ov = min(e, b + 1) - max(s, b)
                if ov <= 1e-6:
                    continue
                w[p % 12] += ov * (1.5 if k == (len(parts) - 1 if bass_index == -1 else bass_index) else 1.0)
                if k == (len(parts) - 1 if bass_index == -1 else bass_index) and (bass_p is None or p < bass_p):
                    bass_p = p
        out.append((b, label(w, None if bass_p is None else bass_p % 12)))
        b += 1
    return out


# =========================================================================== harmony / ensemble metrics
def _pairs(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def harmony_metrics(voices: list[tuple[str, list]], melody: str, tonic: int, mode: str, num: int,
                    origin: float = 0.0) -> dict:
    """Everything we can measure on a texture without ears. ``voices`` top to bottom, bass last."""
    voices = [(n, sorted(v)) for n, v in voices if v]
    names = [n for n, _ in voices]
    parts = [v for _, v in voices]
    start = min(v[0][0] for v in parts)
    end = max(max(e for _s, e, _p in v) for v in parts)
    bars = max(1.0, (end - start) / num)
    mel = dict(voices)[melody]
    harm = [v for n, v in voices if n != melody]
    bass = parts[-1]
    sc = scale_of(tonic, mode)

    # ---- chords: labelled from the harmony voices AND melody together (what the ear hears)
    chords = beat_chords(parts, start, end)
    labs = [c for _b, c in chords]
    changes = sum(1 for a, b in zip(labs, labs[1:]) if a and b and a != b)
    root_changes = sum(1 for a, b in zip(labs, labs[1:]) if a and b and a[0] != b[0])
    labelled = [c for c in labs if c]
    unlabelled_share = 1 - len(labelled) / max(1, len(labs))
    chromatic_roots = sum(1 for r, _q in labelled if (r - tonic) % 12 not in
                          {(i) for i in (MINOR_ALL if mode.startswith("min") else MAJOR)}) / max(1, len(labelled))
    # root motion between successive *different* chords, as an interval class 1..6 with direction (+ = up a 4th)
    motions = []
    prev = None
    for c in labs:
        if c is None:
            continue
        if prev is not None and c[0] != prev[0]:
            motions.append((c[0] - prev[0]) % 12)
        prev = c
    motion_hist = np.bincount(motions, minlength=12)[1:].astype(float)
    qualities = collections.Counter(q for _r, q in labelled)

    # ---- vertical: how harsh the sonorities are, on beats where the chord is "held" (>= half a beat)
    harsh = held = 0
    t = math.floor(start)
    while t < end - 1e-6:
        ps = [sounding(v, t) for v in parts]
        ps = [p for p in ps if p is not None]
        if len(ps) >= 3:
            held += 1
            pcs = sorted({p % 12 for p in ps})
            # a semitone (or major 7th / minor 9th) between any two sounding pitch classes
            # a minor 2nd / minor 9th between any two sounding notes (the lower one a semitone under the
            # upper, any octave): the rub every style avoids on a held chord (major 7ths are not counted)
            sp = sorted(ps)
            if any((hi_ - lo_) % 12 == 1 for lo_, hi_ in itertools_pairs(sp)):
                harsh += 1
        t += 1.0
    # melody vs harmony voices: the melody a semitone from a harmony voice at a melody onset on the beat
    mel_clash = mel_on = 0
    for s, e, p in mel:
        if abs(s - round(s)) > 1e-6:
            continue
        others = [sounding(v, s) for v in harm]
        others = [o for o in others if o is not None]
        if not others:
            continue
        mel_on += 1
        if any((max(p, o) - min(p, o)) % 12 == 1 for o in others):     # m2 / m9 against the tune
            mel_clash += 1

    # ---- voice leading (between every pair, on an eighth grid)
    grid = np.arange(math.floor(start), end, 0.5)
    snap = [[sounding(v, t) for v in parts] for t in grid]
    par = anti = crossing = spacing = 0
    for k in range(1, len(snap)):
        a, b = snap[k - 1], snap[k]
        for i, j in _pairs(len(parts)):
            x0, y0, x1, y1 = a[i], a[j], b[i], b[j]
            if None in (x0, y0, x1, y1) or (x0 == x1 and y0 == y1):
                continue
            if x0 != x1 and y0 != y1:
                i0, i1 = abs(x0 - y0) % 12, abs(x1 - y1) % 12
                if i0 == i1 and i0 in (0, 7):
                    if (x1 - x0) * (y1 - y0) > 0:
                        par += 1
                    else:
                        anti += 1
    for row in snap:
        for i in range(len(parts) - 1):
            x, y = row[i], row[i + 1]
            if x is not None and y is not None:
                if x < y:
                    crossing += 1
                if i < len(parts) - 2 and x - y > 12:
                    spacing += 1

    # ---- per voice
    per = {}
    for n, v in voices:
        ivs = [b[2] - a[2] for a, b in zip(v, v[1:]) if b[0] - a[1] < 1.01]
        a = np.abs(ivs) if ivs else np.zeros(0)
        unrec = sum(1 for k in range(len(ivs) - 1) if abs(ivs[k]) >= 5 and
                    not (np.sign(ivs[k + 1]) == -np.sign(ivs[k]) and abs(ivs[k + 1]) <= 2))
        durs = [e - s for s, e, _p in v]
        offbeat = sum(1 for s, _e, _p in v if abs(s * 2 - round(s * 2)) > 1e-6 or abs(s - round(s)) > 1e-6) / max(1, len(v))
        per[n] = dict(notes=len(v), lo=min(p for *_x, p in v), hi=max(p for *_x, p in v),
                      notes_per_beat=round(len(v) / max(1.0, end - start), 3),
                      step=round(float(np.mean(a <= 2)) if len(a) else 1.0, 3),
                      repeat=round(float(np.mean(a == 0)) if len(a) else 0.0, 3),
                      leap_gt5=round(float(np.mean(a > 5)) if len(a) else 0.0, 3),
                      leap_gt8=round(float(np.mean(a > 8)) if len(a) else 0.0, 3),
                      tritone_leaps=int(np.sum(a == 6)), unrecovered=unrec,
                      short_share=round(sum(d < 0.5 - 1e-6 for d in durs) / max(1, len(durs)), 3),
                      offbeat_share=round(offbeat, 3),
                      out_of_key=round(sum(p % 12 not in sc for *_x, p in v) / max(1, len(v)), 3),
                      distinct=len({p for *_x, p in v}))

    # ---- rhythm: do the backing voices move together (a texture) or each on its own?
    harm_on = [set(round(s * 4) for s, _e, _p in v) for v in harm]
    mel_on_set = set(round(s * 4) for s, _e, _p in mel)
    all_harm = set().union(*harm_on) if harm_on else set()
    together = sum(1 for o in all_harm if sum(o in h for h in harm_on) >= 2) / max(1, len(all_harm))
    with_melody = len(all_harm & mel_on_set) / max(1, len(all_harm))

    # ---- the bass above another voice (the lowest part is not the lowest note)
    bass_above = 0
    for row in snap:
        b_ = row[-1]
        if b_ is not None and any(x is not None and x < b_ for x in row[:-1]):
            bass_above += 1
    # restrikes: a backing voice re-attacking the pitch it already holds (pads "chattering" on one note)
    restrike = tot = 0
    for v in harm:
        for a_, b_ in zip(v, v[1:]):
            if abs(b_[0] - a_[1]) < 1e-6:
                tot += 1
                restrike += a_[2] == b_[2]
    # ---- a minor 9th (b9) over the bass: only a dominant 7th(b9) carries it; anywhere else it is a wrong note
    b9 = nb9 = 0
    t = math.floor(start)
    while t < end - 1e-6:
        b_ = sounding(bass, t)
        if b_ is not None:
            nb9 += 1
            ups = [sounding(v, t) for v in parts[:-1]]
            b9 += any(u is not None and u > b_ and (u - b_) % 12 == 1 for u in ups)
        t += 1.0
    final_bass = sounding(bass, mel[-1][0])
    # ---- bass
    root_pos = n_b = 0
    for b, c in chords:
        p = sounding(bass, b)
        if c is None or p is None:
            continue
        n_b += 1
        root_pos += p % 12 == c[0]

    # ---- cadence at the end
    last = next((c for _b, c in reversed(chords) if c), None)
    pen = None
    for _b, c in reversed(chords):
        if c and last and c != last:
            pen = c
            break
    end_tonic = bool(last and last[0] == tonic % 12)
    auth = bool(end_tonic and pen and (pen[0] - tonic) % 12 in (7, 11))
    plagal = bool(end_tonic and pen and (pen[0] - tonic) % 12 == 5)

    return dict(
        bars=round(bars, 1),
        chord_changes_per_bar=round(changes / bars, 2),
        root_changes_per_bar=round(root_changes / bars, 2),
        unlabelled_beats=round(unlabelled_share, 3),
        chromatic_root_share=round(chromatic_roots, 3),
        root_motion=(motion_hist / max(1, motion_hist.sum())).round(3).tolist(),
        qualities={k: round(v / max(1, len(labelled)), 3) for k, v in qualities.most_common()},
        harsh_beat_share=round(harsh / max(1, held), 3),
        melody_semitone_clash=round(mel_clash / max(1, mel_on), 3),
        parallels_per_bar=round(par / bars, 2),
        antiparallels_per_bar=round(anti / bars, 2),
        crossings_per_bar=round(crossing / bars / 2, 2),
        spacing_gaps_per_bar=round(spacing / bars / 2, 2),
        backing_onsets_together=round(together, 3),
        backing_onsets_with_melody=round(with_melody, 3),
        bass_root_share=round(root_pos / max(1, n_b), 3),
        bass_above_share=round(bass_above / max(1, len(snap)), 3),
        b9_over_bass=round(b9 / max(1, nb9), 3),
        final_bass_tonic=bool(final_bass is not None and final_bass % 12 == tonic % 12),
        backing_restrike_share=round(restrike / max(1, tot), 3),
        ends_on_tonic=end_tonic, authentic_cadence=auth, plagal_cadence=plagal,
        voices=per,
    )


def itertools_pairs(xs):
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            yield xs[i], xs[j]


# =========================================================================== melody metrics
def melody_metrics(notes: list, tonic: int, mode: str, num: int, origin: float, before: list | None = None,
                   motif: list | None = None) -> dict:
    if not notes:
        return {}
    ps = np.array([p for *_x, p in notes])
    ivs = np.diff(ps) if len(ps) > 1 else np.zeros(0, int)
    a = np.abs(ivs)
    sc = scale_of(tonic, mode)
    durs = np.array([e - s for s, e, _p in notes])
    pos = np.array([((s - origin) % num) for s, _e, _p in notes])
    on_beat = np.abs(pos - np.round(pos)) < 1e-6
    downbeat = np.abs(pos) < 1e-6
    dirs = np.sign(ivs[ivs != 0])
    turns = int(np.sum(dirs[1:] != dirs[:-1])) if len(dirs) > 1 else 0
    unrec = sum(1 for k in range(len(ivs) - 1) if abs(ivs[k]) >= 5 and
                not (np.sign(ivs[k + 1]) == -np.sign(ivs[k]) and abs(ivs[k + 1]) <= 2))
    last_s, last_e, last_p = notes[-1]
    m = dict(
        notes=len(notes), range=int(ps.max() - ps.min()),
        step_share=round(float(np.mean(a <= 2)) if len(a) else 1.0, 3),
        repeat_share=round(float(np.mean(a == 0)) if len(a) else 0.0, 3),
        leap_gt7=int(np.sum(a > 7)), unrecovered_leaps=unrec,
        out_of_key=round(float(np.mean([p % 12 not in sc for p in ps])), 3),
        turns_per_note=round(turns / max(1, len(notes) - 1), 3),
        offbeat_share=round(float(1 - np.mean(on_beat)), 3),
        distinct_durations=len(set(np.round(durs * 12).astype(int))),
        ends_on_tonic=bool(last_p % 12 == tonic % 12),
        ends_long=bool(last_e - last_s >= max(1.0, float(np.median(durs)) * 1.5)),
        ends_strong=bool(abs(((last_s - origin) % num)) < 1e-6 or abs(((last_s - origin) % num) - num / 2) < 1e-6),
        join=int(abs(notes[0][2] - before[-1][2])) if before else 0,
    )
    if motif:
        mr = {round(((s - origin) % num) * 4) for s, *_x in motif}
        nr = {round(((s - origin) % num) * 4) for s, *_x in notes}
        m["motif_rhythm_overlap"] = round(len(mr & nr) / max(1, len(mr | nr)), 3)
        mi = [b[2] - a_[2] for a_, b in zip(motif, motif[1:])]
        ni = list(ivs)
        m["motif_interval_echo"] = round(_ngram_overlap(mi, ni, 2), 3)
    return m


def _ngram_overlap(a, b, n):
    A = {tuple(a[i:i + n]) for i in range(len(a) - n + 1)}
    B = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return len(A & B) / max(1, len(B))


# =========================================================================== a corpus model of melody
class MelodyModel:
    """A small IDyOM-style model: how surprising each note is, given the notes before it, in tunes people
    actually wrote. Symbols are (interval, duration class, scale-degree-of-the-note) with back-off over
    orders 3..0. The mean information content (bits per note) of a line is the number we compare: real
    continuations of real tunes vs the co-writer's vs a random walk. Lower = more idiomatic."""

    ORDERS = (3, 2, 1)

    def __init__(self):
        self.counts = {k: collections.defaultdict(collections.Counter) for k in self.ORDERS}
        self.uni = collections.Counter()

    @staticmethod
    def symbols(notes, tonic):
        out = []
        prev = None
        for s, e, p in notes:
            iv = 0 if prev is None else max(-12, min(12, p - prev))
            d = e - s
            dc = int(np.argmin([abs(d - x) for x in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)]))
            out.append((iv, dc, (p - tonic) % 12))
            prev = p
        return out

    def train(self, tunes):
        for notes, tonic in tunes:
            sy = self.symbols(notes, tonic)
            for i, x in enumerate(sy):
                self.uni[x] += 1
                for k in self.ORDERS:
                    if i >= k:
                        self.counts[k][tuple(sy[i - k:i])][x] += 1

    def ic(self, notes, tonic, context=None):
        ctx = self.symbols(list(context or []) + list(notes), tonic)
        n0 = len(context or [])
        total = sum(self.uni.values())
        V = 25 * 8 * 12
        bits = []
        for i in range(n0, len(ctx)):
            x = ctx[i]
            p = (self.uni[x] + 0.5) / (total + 0.5 * V)
            # back-off from low order to high (interpolated: each order refines the lower one)
            for k in sorted(self.ORDERS):
                if i >= k:
                    c = self.counts[k].get(tuple(ctx[i - k:i]))
                    if c:
                        n = sum(c.values())
                        lam = n / (n + 2.0)
                        p = lam * (c[x] / n) + (1 - lam) * p
            bits.append(-math.log2(max(p, 1e-12)))
        return float(np.mean(bits)) if bits else float("nan")


def js_distance(p, q) -> float:
    p = np.asarray(p, float) + 1e-9
    q = np.asarray(q, float) + 1e-9
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))
    return round(math.sqrt(max(0.0, 0.5 * kl(p, m) + 0.5 * kl(q, m))), 3)
