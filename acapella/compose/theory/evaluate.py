"""How good is an arrangement? The audit's metrics, as numbers the tests hold to bands per style.

:func:`analyse` is the read-only audit (scratchpad/audit/ai/analyse_arr.py) brought into the app so the engine
is gated on exactly what the audit measured: chord-tone share, harmonic rhythm (chord changes per bar on an
eighth-note grid), parallel 5ths/8ves per bar, dissonant pairs, and per voice the pitch variety, stepwise
motion, mean interval and the longest run of one bar rhythm. :func:`label_chords` names the chord on each beat
the same way the offline learner did (tools/learn_chord_tables.py), so a re-harmonised chorale can be compared
with Bach's own chords (:func:`chord_agreement`).
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass

from .chords import QUALITIES

PERFECT = {0, 7}
DISS = {1, 2, 6, 10, 11}
GRID = 0.5
_LABEL_QUALITIES = ("", "m", "dim", "aug", "7", "maj7", "m7", "m7b5", "dim7", "sus4")


def sounding(notes, t):
    for s, e, p in notes:
        if s <= t + 1e-6 < e:
            return p
    return None


def label_of(weights, bass_pc: int, tonic: int) -> str | None:
    """The learner's chord label for 12 pitch-class weights (see tools/learn_chord_tables.py)."""
    total = sum(weights)
    if total <= 0:
        return None
    w = [x / total for x in weights]
    best, best_score = None, -9.0
    for root in range(12):
        for q in _LABEL_QUALITIES:
            ts = {(root + i) % 12 for i in QUALITIES[q]}
            inside = sum(w[p] for p in ts)
            missing = sum(1 for p in ts if w[p] < 0.04)
            score = inside - 1.4 * (1 - inside) - 0.25 * missing - 0.03 * len(ts)
            score += 0.15 if root == bass_pc else 0.0
            score -= 0.3 if w[root] < 0.04 else 0.0
            if score > best_score:
                best, best_score = f"{(root - tonic) % 12}:{q}", score
    return best if best_score > 0.35 else None


def label_chords(parts: list[list[tuple[float, float, int]]], tonic: int, start: float, end: float) -> list:
    """The chord label on every beat [start, end) of a texture (the last part is the bass)."""
    out = []
    b = math.floor(start)
    while b < end - 1e-6:
        w = [0.0] * 12
        bass_pc, bass_p = -1, 999
        for k, notes in enumerate(parts):
            for s, e, p in notes:
                ov = min(e, b + 1) - max(s, b)
                if ov <= 0:
                    continue
                w[p % 12] += ov * (1.6 if k == len(parts) - 1 else 1.0)
                if k == len(parts) - 1 and p < bass_p and s <= b + 0.5:
                    bass_p, bass_pc = p, p % 12
        out.append(label_of(w, bass_pc, tonic))
        b += 1
    return out


def _root_and_base(label):
    if not label:
        return None
    deg, q = label.split(":")
    base = {"m7": "m", "maj7": "", "7": "", "m7b5": "dim", "dim7": "dim", "sus4": ""}.get(q, q)
    return int(deg), base


def chord_agreement(ours: list, truth: list) -> dict:
    """Beat-by-beat agreement with the reference: exact label, same root and triad (7ths ignored), same root."""
    pairs = [(a, b) for a, b in zip(ours, truth) if b]
    if not pairs:
        return {"exact": 0.0, "triad": 0.0, "root": 0.0, "beats": 0}
    exact = sum(a == b for a, b in pairs)
    triad = sum(_root_and_base(a) == _root_and_base(b) for a, b in pairs)
    root = sum(a is not None and a.split(":")[0] == b.split(":")[0] for a, b in pairs)
    n = len(pairs)
    return {"exact": round(exact / n, 3), "triad": round(triad / n, 3), "root": round(root / n, 3), "beats": n}


def voice_stats(notes, num):
    iv = [abs(b[2] - a[2]) for a, b in zip(notes, notes[1:]) if b[0] - a[1] < 1.0]
    bars = collections.defaultdict(list)
    for s, e, p in notes:
        bars[int(s // num)].append((round((s % num) * 12), round((e - s) * 12)))
    rh = [tuple(v) for _k, v in sorted(bars.items())]
    run = best = 0
    for i, r in enumerate(rh):
        run = run + 1 if i and r == rh[i - 1] else 1
        best = max(best, run)
    return dict(n=len(notes), lo=min(p for *_, p in notes), hi=max(p for *_, p in notes),
                pcs=len({p for *_, p in notes}), step=sum(i <= 2 for i in iv) / max(1, len(iv)),
                rep=sum(i == 0 for i in iv) / max(1, len(iv)), leap_gt7=sum(i > 7 for i in iv) / max(1, len(iv)),
                mean_iv=sum(iv) / max(1, len(iv)), distinct_bar_rhythms=len(set(rh)) / max(1, len(rh)),
                longest_rhythm_loop=best)


def analyse(parts: list[tuple[str, list]], melody: str, num: int) -> dict:
    """The audit's numbers for [(voice name, [(start, end, pitch)])], ``melody`` naming the tune."""
    from ..harmony import QUALITIES as HQ, name_chord, pc_name

    parts = [(n, sorted(ns)) for n, ns in parts if ns]
    names = [n for n, _ in parts]
    end = max(e for _, ns in parts for _, e, _ in ns)
    start = min(s for _, ns in parts for s, _, _ in ns)
    slices = []
    t = math.floor(start)
    while t < end:
        slices.append((t, {n: sounding(ns, t) for n, ns in parts}))
        t += GRID
    full = [(t, s) for t, s in slices if sum(v is not None for v in s.values()) >= 3]
    inside = 0.0
    chordal = mel_nct = mel_n = diss_pairs = pairs = 0
    names_seq = []
    named: dict = {}
    for t, s in full:
        ps = [p for p in s.values() if p is not None]
        w = [0.0] * 12
        for p in ps:
            w[p % 12] += 1
        key = (tuple(w), min(ps) % 12)              # slices repeat a lot: name each sonority once
        if key not in named:
            named[key] = name_chord(w, min(ps) % 12)
        nm, root = named[key]
        qual = None
        for sym, shape in HQ:
            if root >= 0 and nm.startswith(pc_name(root)) and nm[len(pc_name(root)):].split("/")[0] == sym:
                qual = shape
        ts = {(root + i) % 12 for i in (qual or (0, 4, 7))} if root >= 0 else set()
        share = sum(w[pc] for pc in ts) / sum(w)
        inside += share
        chordal += share == 1.0
        names_seq.append(nm)
        m = s.get(melody)
        if m is not None and abs(t - round(t)) < 1e-6:
            mel_n += 1
            mel_nct += (m % 12) not in ts
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                pairs += 1
                diss_pairs += abs(ps[i] - ps[j]) % 12 in DISS
    changes = sum(a != b for a, b in zip(names_seq, names_seq[1:]))
    par = trans = 0
    for (_t0, a), (_t1, b) in zip(slices, slices[1:]):
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                x0, y0, x1, y1 = a[names[i]], a[names[j]], b[names[i]], b[names[j]]
                if None in (x0, y0, x1, y1) or (x0 == x1 and y0 == y1):
                    continue
                trans += 1
                if x0 != x1 and y0 != y1 and (x1 - x0) * (y1 - y0) > 0:
                    if abs(x0 - y0) % 12 in PERFECT and abs(x1 - y1) % 12 == abs(x0 - y0) % 12:
                        par += 1
    bars = (end - start) / num
    return dict(bars=round(bars, 1), slices=len(full), chord_tone_share=round(inside / max(1, len(full)), 3),
                fully_chordal_slices=round(chordal / max(1, len(full)), 3),
                melody_nonchord_on_beats=round(mel_nct / max(1, mel_n), 3),
                dissonant_pair_share=round(diss_pairs / max(1, pairs), 3),
                parallels_per_bar=round(par / max(1, bars), 2), parallel_share=round(par / max(1, trans), 3),
                chord_changes_per_bar=round(changes / max(1, bars), 2),
                chords_seen=collections.Counter(names_seq).most_common(8),
                voices={n: voice_stats(ns, num) for n, ns in parts})


@dataclass(frozen=True)
class Band:
    """What a style's arrangement must measure (None = not checked)."""
    parallels_per_bar: float | None = None     # at most
    chord_tone_share: float = 0.95              # at least
    inner_step_share: float | None = 0.7        # inner voices (not melody, not bass): stepwise share, at least
    changes_per_bar: tuple[float, float] | None = None
    max_rhythm_loop: int | None = None          # longest run of one bar rhythm in any pad/bass voice
    min_pitches: int = 4                        # distinct pitches per harmony voice


#: Reference harmonic rhythm (the audit's chord changes per bar): Bach 4.8-5.5, Pentatonix MDYK 4.6, God Rest
#: Ye 4.3. Bands are +-30 % around the reference each style is held to.
BANDS: dict[str, Band] = {
    "choral": Band(parallels_per_bar=0.0, inner_step_share=0.7, changes_per_bar=(3.6, 6.8)),
    "madrigal": Band(parallels_per_bar=0.0, inner_step_share=0.7, changes_per_bar=(3.6, 6.8)),
    "carol": Band(parallels_per_bar=0.0, inner_step_share=0.7, changes_per_bar=(3.0, 6.8)),
    # the baritone weaves around the lead to complete each chord: leapier than a hymn's alto or tenor
    "barbershop": Band(parallels_per_bar=0.0, inner_step_share=0.5, changes_per_bar=(3.0, 6.0)),
    "jazz": Band(parallels_per_bar=0.5, chord_tone_share=0.9, inner_step_share=0.6, changes_per_bar=(3.0, 6.5)),
    "gospel": Band(parallels_per_bar=0.5, inner_step_share=0.6, changes_per_bar=(3.0, 6.5)),
    "pop": Band(parallels_per_bar=1.8, inner_step_share=0.6, changes_per_bar=(3.2, 6.0), max_rhythm_loop=4),
    "collegiate": Band(parallels_per_bar=1.5, inner_step_share=0.6, changes_per_bar=(3.0, 6.0), max_rhythm_loop=4),
    "doowop": Band(parallels_per_bar=1.5, inner_step_share=0.6, changes_per_bar=(3.0, 6.0), max_rhythm_loop=4),
    "closeharmony": Band(parallels_per_bar=1.5, chord_tone_share=0.9, inner_step_share=0.6, changes_per_bar=(3.0, 6.5),
                         max_rhythm_loop=4),
    "contemporary": Band(parallels_per_bar=1.0, chord_tone_share=0.9, inner_step_share=0.6, changes_per_bar=(1.5, 6.0),
                         max_rhythm_loop=4),
    # folk harmony shadows the tune in thirds and sixths (as leapy as the tune), over a drone (one pitch, by design)
    "folk": Band(parallels_per_bar=0.5, inner_step_share=None, changes_per_bar=(1.0, 6.0), min_pitches=1),
}


def check_band(metrics: dict, style: str, melody: str, bass: str | None, beats_per_bar: int = 4) -> list[str]:
    """What falls outside the style's band, in words ([] = all inside). Chords per bar scale with the bar:
    the bands are for 4/4, a 3/4 bar holds three quarters as many changes."""
    b = BANDS.get(style, Band())
    if b.changes_per_bar:
        f = beats_per_bar / 4.0
        b = Band(b.parallels_per_bar, b.chord_tone_share, b.inner_step_share,
                 (round(b.changes_per_bar[0] * f, 2), round(b.changes_per_bar[1] * f, 2)), b.max_rhythm_loop,
                 b.min_pitches)
    out = []
    if b.parallels_per_bar is not None and metrics["parallels_per_bar"] > b.parallels_per_bar + 1e-9:
        out.append(f"parallels/bar {metrics['parallels_per_bar']} > {b.parallels_per_bar}")
    if metrics["chord_tone_share"] < b.chord_tone_share:
        out.append(f"chord-tone share {metrics['chord_tone_share']} < {b.chord_tone_share}")
    if b.changes_per_bar and not b.changes_per_bar[0] <= metrics["chord_changes_per_bar"] <= b.changes_per_bar[1]:
        out.append(f"changes/bar {metrics['chord_changes_per_bar']} outside {b.changes_per_bar}")
    for name, v in metrics["voices"].items():
        if name == melody:
            continue
        if b.inner_step_share is not None and name != bass and v["step"] < b.inner_step_share:
            out.append(f"{name}: step share {v['step']:.2f} < {b.inner_step_share}")
        if b.max_rhythm_loop is not None and v["longest_rhythm_loop"] > b.max_rhythm_loop:
            out.append(f"{name}: one rhythm {v['longest_rhythm_loop']} bars running > {b.max_rhythm_loop}")
        if v["pcs"] < b.min_pitches:
            out.append(f"{name}: only {v['pcs']} pitches")
    return out
