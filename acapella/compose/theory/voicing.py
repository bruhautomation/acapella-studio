"""Voicing: which notes each voice sings in every chord, with the melody fixed -- a dynamic programme.

For each harmonic *event* (a span with one chord and the melody's notes over it):

1. **Enumerate** every legal voicing of the harmony voices: each voice on a chord tone (the bass on the root,
   or the fifth/third where the style allows inversions; the style's tensions for the upper voices), inside its
   range, in strict order top to bottom around the melody (voices above it stay above everything the melody
   sings in the event, voices below stay below), neighbouring upper voices no more than the style's spacing
   apart, and the chord's third (or its suspension) sounding somewhere.
2. **Static cost** of each: range comfort, a doubled third or leading tone, a missing fifth or seventh, how
   close or open the style wants it. The cheapest ``K`` go on.
3. **Transition cost** between consecutive events, for every pair of candidates at once (numpy): how far each
   voice moves (leaps beyond the style's limit cost a lot), parallel fifths and octaves between *any* two
   voices including the melody, voice overlap, a leading tone that does not rise to the tonic, a seventh that
   does not fall by step.
4. Viterbi over the events picks the cheapest path.

32 bars of four voices take a few tens of milliseconds.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .chords import parse, tones
from .styles import StyleTheory

K = 32

#: Which colour notes (semitones above the root) each kind of chord can take. A style's tensions are only
#: offered where the chord takes them: the altered ones (b9, #9, b13) belong to dominants; a natural 11 rubs a
#: semitone against a major 3rd (the classic "avoid note"); a b13 against a minor chord's 5th. Applying every
#: tension to every chord put b9s on I and IV chords (the audit: jazz had a minor 9th over the bass on 10 % of
#: beats against Bach's 1 %).
TENSIONS_BY_KIND = {
    "dominant": {1, 2, 3, 6, 8, 9},
    "major": {2, 6, 9},
    "minor": {2, 5, 9},
    "half_dim": {5, 8},
    "dim": {2, 5, 8, 11},
    "sus": {2, 9},
}


def chord_kind(q: str, deg: int = -1) -> str:
    if q in ("7", "9", "7sus4"):
        return "dominant"
    if q in ("m", "m7", "m9", "madd9", "m6"):
        return "minor"
    if q == "m7b5":
        return "half_dim"
    if q in ("dim", "dim7"):
        return "dim"
    if q in ("sus4", "sus2"):
        return "sus"
    return "major"


def allowed_tensions(q: str, deg: int, style_tensions) -> set[int]:
    return set(style_tensions) & TENSIONS_BY_KIND[chord_kind(q, deg)]


def _semitone_rub(a, b):
    """Elementwise: a minor 2nd or minor 9th (any octave) between pitches a and b."""
    return (np.abs(a - b) % 12 == 1)
#: How much a semitone of movement costs against the static costs (range comfort, doubling).
MOVE_WEIGHT = 1.0


@dataclass
class Event:
    start: float
    end: float
    label: str                 # key-relative chord
    mel_lo: int | None         # lowest and highest melody pitch sung in the event (None: the melody rests)
    mel_hi: int | None
    mel_start: int | None = None   # the melody's pitch at the event's start
    mel_end: int | None = None     # ... and at its end (what the next event's parallels are measured from)
    mel_all: tuple = ()            # every melody pitch sung in the event (a held pad must not rub any of them)
    final: bool = False            # a cadence (the song's or a section's last chord): the bass on the root


@dataclass
class VoiceSpec:
    name: str
    lo: int
    hi: int
    side: str                  # "above" | "below" | "bass"


def _candidates(ev: Event, voices: list[VoiceSpec], tonic: int, th: StyleTheory, mode: str):
    root, chord = tones(ev.label, tonic)
    deg, q = parse(ev.label)
    # the chord's third, or its suspension when it has none -- never the added 9th of an add9 / m9 chord
    # (taking the 9th for the third made it compulsory, so it sounded a semitone under a moving tune's 3rd)
    third = next((p for p in chord if (p - root) % 12 in (3, 4)), None)
    if third is None:
        third = next((p for p in chord if (p - root) % 12 in (5, 2)), None)
    fifth = next((p for p in chord if (p - root) % 12 in (6, 7, 8)), None)
    seventh = next((p for p in chord if (p - root) % 12 in (9, 10, 11)), None) if len(chord) > 3 else None
    tens = {(root + t) % 12 for t in allowed_tensions(q, deg, th.tensions)}
    upper_pcs = set(chord) | (tens if th.voicing in ("cluster", "drop2", "close") else set())
    options = []
    for v in voices:
        if v.side == "bass":
            if ev.final:
                pcs = {root}
            elif th.voicing == "barbershop" or th.bass_moves == "roots_fifths":
                pcs = {root} | ({fifth} if fifth is not None else set())
            elif th.voicing == "satb":           # inversions allowed, at a cost (below)
                pcs = {root} | {p for p in (third, fifth) if p is not None}
            elif th.bass_moves == "pedal":               # a drone: the tonic, or its fifth
                pcs = {tonic % 12, (tonic + 7) % 12}
            else:
                pcs = {root}
        else:
            pcs = upper_pcs
        lo, hi = v.lo, v.hi
        if v.side == "above" and ev.mel_hi is not None:
            lo = max(lo, ev.mel_hi + 1)
            hi = min(hi, max(ev.mel_hi + 12, lo))
        elif v.side == "below" and ev.mel_lo is not None:
            hi = min(hi, ev.mel_lo - 1)
        ps = [p for p in range(lo, hi + 1) if p % 12 in pcs]
        if not ps:                     # nothing fits: the nearest chord tone in the voice's own range
            ps = sorted((p for p in range(v.lo, v.hi + 1) if p % 12 in pcs),
                        key=lambda p: abs(p - (lo + hi) / 2))[:2] or [int((v.lo + v.hi) / 2)]
        options.append(ps)
    combos = np.array(list(itertools.product(*options)), dtype=np.int16) if options else np.zeros((1, 0), np.int16)
    if combos.size == 0:
        return combos, np.zeros(0)
    # strict order top to bottom (the melody sits between "above" and "below")
    if combos.shape[1] > 1:
        ok = np.all(combos[:, :-1] > combos[:, 1:], axis=1)
        combos = combos[ok] if ok.any() else combos
    n = len(voices)
    cost = np.zeros(len(combos))
    # spacing between neighbouring upper voices; the bass may sit lower
    for i in range(n - 1):
        gap = combos[:, i] - combos[:, i + 1]
        limit = 19 if voices[i + 1].side == "bass" else th.spacing
        cost += np.where(gap > limit, 6.0 + (gap - limit), 0.0)
    # the melody to its neighbours
    above = [i for i, v in enumerate(voices) if v.side == "above"]
    below = [i for i, v in enumerate(voices) if v.side != "above"]
    if ev.mel_start is not None:
        if above:
            g = combos[:, above[-1]] - ev.mel_start
            cost += np.where(g > th.spacing, 3.0 + 0.5 * (g - th.spacing), 0.0)
        if below:
            g = ev.mel_start - combos[:, below[0]]
            lim = 19 if voices[below[0]].side == "bass" else th.spacing
            cost += np.where(g > lim, 3.0 + 0.5 * (g - lim), 0.0)
    # a semitone (or minor 9th) against the tune, or between two voices, is a rub every style avoids on a
    # held chord: the colour of a 9th or a cluster is a whole tone, not a half step
    edge = {x for x in (ev.mel_start, ev.mel_end) if x is not None}
    for mp in edge | set(ev.mel_all):
        cost += (6.0 if mp in edge else 3.0) * np.sum(_semitone_rub(combos.astype(np.int32), mp), axis=1)
    if n > 1:
        ci = combos.astype(np.int32)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cost += np.where(_semitone_rub(ci[:, i], ci[:, j]), 1.5 if th.voicing == "cluster" else 3.0, 0.0)
    pcs_all = combos % 12
    mel = ev.mel_start % 12 if ev.mel_start is not None else -1

    def has(pc):
        return np.any(pcs_all == pc, axis=1) | (mel == pc)

    if third is not None:
        cost += np.where(has(third), 0.0, 9.0)               # no third: hollow
    if fifth is not None:
        cost += np.where(has(fifth), 0.0, 0.8)
    if seventh is not None:
        cost += np.where(has(seventh), 0.0, 2.0)
    cost += np.where(has(root), 0.0, 4.0)
    # doublings: the third of a major chord and the leading tone are not doubled
    lead = (tonic + 11) % 12
    if third is not None and q in ("", "7", "maj7", "6", "add9", "9"):
        cost += 1.5 * np.maximum(0, np.sum(pcs_all == third, axis=1) + (mel == third) - 1)
    cost += 5.0 * np.maximum(0, np.sum(pcs_all == lead, axis=1) + (mel == lead) - 1)
    # range comfort
    for i, v in enumerate(voices):
        centre, half = (v.lo + v.hi) / 2, max(3.0, (v.hi - v.lo) / 2)
        cost += 0.6 * ((combos[:, i] - centre) / half) ** 2
    # texture
    uppers = [i for i, v in enumerate(voices) if v.side != "bass"]
    if len(uppers) >= 2 and th.voicing in ("close", "barbershop", "cluster"):
        span = combos[:, uppers[0]] - combos[:, uppers[-1]]
        cost += 0.25 * np.maximum(0, span - (9 if th.voicing == "cluster" else 12))
    if th.voicing == "open":
        cost += 0.1 * np.maximum(0, 10 - (combos[:, 0] - combos[:, -1]))
    if th.voicing == "cluster":                            # seconds between voices are the colour
        seconds = np.zeros(len(combos))
        for i in range(n - 1):
            seconds += (np.abs(combos[:, i] - combos[:, i + 1]) <= 2)
        cost -= 0.6 * np.minimum(seconds, 2)
    # the bass off the root is an inversion: first inversion is fine now and then, second rarely
    bi = next((i for i, v in enumerate(voices) if v.side == "bass"), None)
    if bi is not None:
        bpc = combos[:, bi] % 12
        cost += np.where(bpc == root, 0.0, np.where(bpc == third, 1.2, np.where(bpc == fifth, 2.5, 0.0)))
    keep = np.argsort(cost)[:K]
    return combos[keep], cost[keep]


def _transition(prev: np.ndarray, cur: np.ndarray, pev: Event, cev: Event, voices: list[VoiceSpec], tonic: int,
                th: StyleTheory) -> np.ndarray:
    """(len(prev), len(cur)) cost of moving from each previous voicing to each next one."""
    a = prev[:, None, :].astype(np.int32)            # (P, 1, n)
    b = cur[None, :, :].astype(np.int32)             # (1, C, n)
    d = b - a
    ad = np.abs(d)
    n = len(voices)
    w = np.array([0.35 if v.side == "bass" else 1.0 for v in voices])
    cost = np.sum(w * ad, axis=2) * MOVE_WEIGHT * th.stepwise
    leap = np.array([12 if v.side == "bass" else th.max_leap for v in voices])
    cost = cost + np.sum(np.where(ad > leap, 6.0 + (ad - leap), 0.0), axis=2)
    cost = cost + np.sum(np.where((ad > 2) & (ad <= leap), 0.15 * np.maximum(ad - 2, 0) ** 1.4, 0.0) * w, axis=2)
    # every voice, the melody included, for parallels
    prev_mel = pev.mel_end if pev.mel_end is not None else pev.mel_start
    if prev_mel is not None and cev.mel_start is not None:
        ma = np.full(a.shape[:2] + (1,), prev_mel, np.int32)
        mb = np.full(b.shape[:2] + (1,), cev.mel_start, np.int32)
        A = np.concatenate([np.broadcast_to(a, (a.shape[0], 1, n)), np.broadcast_to(ma, (a.shape[0], 1, 1))], axis=2)
        B = np.concatenate([np.broadcast_to(b, (1, b.shape[1], n)), np.broadcast_to(mb, (1, b.shape[1], 1))], axis=2)
    else:
        A, B = a, b
    m = A.shape[2]
    I, J = np.triu_indices(m, 1)                     # every pair of voices at once
    A0i, A0j = A[:, :, I], A[:, :, J]                # (P, 1, pairs)
    B1i, B1j = B[:, :, I], B[:, :, J]                # (1, C, pairs)
    iv0 = np.abs(A0i - A0j) % 12
    iv1 = np.abs(B1i - B1j) % 12
    di, dj = B1i - A0i, B1j - A0j                    # (P, C, pairs)
    moving = (di != 0) & (dj != 0) & (di * dj > 0)
    par = np.sum(moving & ((iv0 == 0) | (iv0 == 7)) & (iv0 == iv1), axis=2)
    cost = cost + th.parallels * par
    # overlap: a voice moving past where its neighbour just was
    if n > 1:
        cost = cost + 2.5 * np.sum((b[:, :, :-1] < a[:, :, 1:]) | (b[:, :, 1:] > a[:, :, :-1]), axis=2)
    # tendency tones, when the chord changes
    if pev.label != cev.label:
        lead = (tonic + 11) % 12
        proot, pchord = tones(pev.label, tonic)
        croot, _ = tones(cev.label, tonic)
        dominant = (proot - tonic) % 12 in (7, 11)
        if dominant and (croot - tonic) % 12 in (0, 9):
            mask = (a % 12 == lead)
            cost = cost + np.sum(np.where(mask & (d != 1), np.where(np.array([v.side == "bass" for v in voices]),
                                                                    0.0, 2.5), 0.0), axis=2)
        if len(pchord) > 3:
            sev = (proot + QUAL_SEVENTH.get(parse(pev.label)[1], 10)) % 12
            mask = (a % 12 == sev)
            cost = cost + np.sum(np.where(mask & ~((d == -1) | (d == -2) | (d == 0)), 2.0, 0.0), axis=2)
    return cost


QUAL_SEVENTH = {"7": 10, "m7": 10, "m7b5": 10, "maj7": 11, "dim7": 9, "9": 10, "m9": 10, "maj9": 11, "7sus4": 10}


def solve(events: list[Event], voices: list[VoiceSpec], tonic: int, mode: str, th: StyleTheory) -> np.ndarray:
    """(len(events), len(voices)) MIDI pitches: the cheapest voice leading through the events."""
    if not events or not voices:
        return np.zeros((len(events), len(voices)), dtype=np.int16)
    cands, statics, keys = [], [], []
    made: dict[tuple, tuple] = {}                 # a hymn repeats chords over the same notes: solve each once
    for ev in events:
        key = (ev.label, ev.mel_lo, ev.mel_hi, ev.mel_start, ev.final, ev.mel_all)
        if key not in made:
            made[key] = _candidates(ev, voices, tonic, th, mode)
        c, s = made[key]
        cands.append(c)
        statics.append(s)
        keys.append(key)
    score = statics[0].copy()
    backs = []
    moves: dict[tuple, np.ndarray] = {}
    for t in range(1, len(events)):
        pk = keys[t - 1] + (events[t - 1].mel_end,)
        mk = (pk, keys[t])
        tr = moves.get(mk)
        if tr is None:
            tr = moves[mk] = _transition(cands[t - 1], cands[t], events[t - 1], events[t], voices, tonic, th)
        total = score[:, None] + tr
        bp = np.argmin(total, axis=0)
        score = total[bp, np.arange(total.shape[1])] + statics[t]
        backs.append(bp)
    j = int(np.argmin(score))
    path = [j]
    for bp in reversed(backs):
        j = int(bp[j])
        path.append(j)
    path.reverse()
    return np.array([cands[t][path[t]] for t in range(len(events))], dtype=np.int16)
