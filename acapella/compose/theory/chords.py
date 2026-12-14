"""The chords under a melody: a hidden Markov model solved with (k-best) Viterbi.

* **States**: the style's chord vocabulary (key-relative labels, :mod:`.styles`).
* **Slots**: beats. A chord may hold over many beats; the *harmonic-rhythm prior* says how likely a change is
  on each beat of the bar (downbeats most), scaled to the style's chords per bar.
* **Emission**: how well the melody sung over the slot fits the chord -- chord tones good, the style's tensions
  acceptable, a non-chord tone costly when it is accented (on the beat, held) and cheap when it passes. Each
  note weighs by how long it sounds in the slot and where the slot falls in the bar.
* **Transitions**: the Bach chorale table (learned offline from 365 chorales, tables/bach.json) blended with
  the style's own favourite moves (pop's I-V-vi-IV, jazz ii-V-I, barbershop's circle of dominants...).
* **Cadences**: the last beat of a section prefers the tonic, the beat before it the dominant.

:func:`solve` returns the best progressions (k-best Viterbi), and :func:`alternatives` picks the most
different ones per section -- what the director (Claude) and "Another version" choose from.
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import melody_model as MM
from .styles import StyleTheory

QUALITIES: dict[str, tuple[int, ...]] = {
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8), "5": (0, 7),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7), "7sus4": (0, 5, 7, 10), "add9": (0, 2, 4, 7), "madd9": (0, 2, 3, 7),
    "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9), "9": (0, 2, 4, 7, 10), "m9": (0, 2, 3, 7, 10), "maj9": (0, 2, 4, 7, 11),
}
#: A quality the Bach table does not know, read as the one it does.
BASE = {"add9": "", "sus2": "", "6": "", "maj9": "maj7", "9": "7", "7sus4": "7", "madd9": "m", "m9": "m7",
        "m6": "m", "5": "", "aug": ""}
#: Tuned on 14 training chorales (not the held-out test ones): how loud the melody is against the transitions.
EM_SCALE = 3.5
TRANS_WEIGHT = 1.0
#: Scale of the learned log-odds against the hand-set tone scores (+1 chord tone, -1 clash).
LEARN_SCALE = 1.0
ROMAN = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_TABLES: dict | None = None


def tables() -> dict:
    global _TABLES
    if _TABLES is None:
        f = Path(__file__).with_name("tables") / "bach.json"
        _TABLES = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return _TABLES


def parse(label: str) -> tuple[int, str]:
    deg, q = label.split(":", 1)
    return int(deg) % 12, q


def tones(label: str, tonic: int = 0) -> tuple[int, tuple[int, ...]]:
    """(root pitch class, chord-tone pitch classes) of a label in a key."""
    deg, q = parse(label)
    root = (tonic + deg) % 12
    return root, tuple((root + i) % 12 for i in QUALITIES.get(q, QUALITIES[""]))


def roman(label: str, mode: str = "major") -> str:
    deg, q = parse(label)
    base = BASE.get(q, q)
    minorish = base in ("m", "m7", "dim", "m7b5", "dim7")
    r = ROMAN[deg]
    if minorish:
        r = r.lower()
    suffix = {"": "", "m": "", "dim": "°", "m7b5": "ø7", "dim7": "°7", "aug": "+"}.get(q, q.replace("m", "", 1)
                                                                                     if minorish else q)
    return r + suffix


def name(label: str, tonic: int, flats: bool = False) -> str:
    deg, q = parse(label)
    from ..harmony import pc_name

    return pc_name((tonic + deg) % 12, flats) + q


@dataclass
class Chord:
    start: float
    end: float
    label: str


@dataclass
class Progression:
    chords: list[Chord]
    score: float
    slots: list[str] = field(default_factory=list)

    def at(self, beat: float) -> Chord | None:
        if not self.chords:
            return None
        starts = self.__dict__.get("_starts")
        if starts is None or len(starts) != len(self.chords):
            starts = [c.start for c in self.chords]
            self.__dict__["_starts"] = starts
        i = bisect.bisect_right(starts, beat + 1e-6) - 1
        if i < 0:
            return None
        c = self.chords[i]
        return c if beat < c.end - 1e-6 or i == len(self.chords) - 1 else None

    def summary(self, mode: str = "major", per_bar=None) -> str:
        return " ".join(roman(c.label, mode) for c in self.chords)


# --------------------------------------------------------------------------- the model
def change_prior(beats_per_bar: int, per_bar: float) -> np.ndarray:
    """P(change) on each beat of the bar, summing to about ``per_bar`` over the bar."""
    shape = {3: [1.0, 0.3, 0.45], 2: [1.0, 0.45]}.get(beats_per_bar, [1.0, 0.3, 0.7, 0.3] + [0.3] * max(0, beats_per_bar - 4))
    shape = np.array(shape[:beats_per_bar], float)
    return np.clip(shape * per_bar / shape.sum(), 0.02, 0.95)


def _bach_matrix(vocab: list[str], mode: str) -> np.ndarray:
    t = tables().get("major" if mode != "minor" else "minor", {}).get("trans", {})
    base = [f"{parse(v)[0]}:{BASE.get(parse(v)[1], parse(v)[1])}" for v in vocab]
    m = np.full((len(vocab), len(vocab)), 0.5)
    for i, a in enumerate(base):
        row = t.get(a, {})
        for j, b in enumerate(base):
            m[i, j] += row.get(b, 0.0)
    np.fill_diagonal(m, 0.0)
    return m / m.sum(axis=1, keepdims=True)


def transition_matrix(theory: StyleTheory, vocab: list[str], mode: str) -> np.ndarray:
    """log P(next | previous) for a chord *change* (the diagonal is unused)."""
    n = len(vocab)
    bach = _bach_matrix(vocab, mode)
    style = np.ones((n, n))
    index = {v: i for i, v in enumerate(vocab)}
    for a, b, w in theory.favourites:
        if a in index and b in index:
            style[index[a], index[b]] *= math.exp(1.6 * w)
    # moving by a fifth down (strong root motion) is good in every style; tritone sub counts as one
    for i, a in enumerate(vocab):
        for j, b in enumerate(vocab):
            step = (parse(b)[0] - parse(a)[0]) % 12
            if step == 5:
                style[i, j] *= 1.6
            elif step in (2, 10, 7):
                style[i, j] *= 1.15
    np.fill_diagonal(style, 0.0)
    style = style / style.sum(axis=1, keepdims=True)
    mix = theory.bach_weight * bach + (1 - theory.bach_weight) * style
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(mix, 1e-6))


def emissions(melody, slots: np.ndarray, beats_per_bar_at, vocab: list[str], tonic: int, theory: StyleTheory,
              bar_of, mode: str = "major") -> np.ndarray:
    """(slots, vocab) log-score of each chord under the melody in each slot (a beat)."""
    n, v = len(slots), len(vocab)
    tone = np.zeros((v, 12))       # +1 triad tone, 0.8 seventh, 0.5 added note, 0.15 tension, -1 clash
    from .voicing import allowed_tensions

    for j, lab in enumerate(vocab):
        root, ts = tones(lab, tonic)
        q = parse(lab)[1]
        ok_tensions = allowed_tensions(q, parse(lab)[0], theory.tensions)
        added = {2} if q in ("add9", "madd9", "9", "m9", "maj9") else ({9} if q in ("6", "m6") else set())
        for pc in range(12):
            rel = (pc - root) % 12
            if pc in ts:
                tone[j, pc] = 0.5 if rel in added else (0.8 if rel in (10, 11, 9) and len(ts) > 3 else 1.0)
            elif rel in ok_tensions:          # only the colours this kind of chord takes
                tone[j, pc] = 0.15
            else:
                tone[j, pc] = -1.0
    # learned from the chorales: how often each pitch class above the root sounds over each chord quality,
    # on the beat and off it (log-odds against chance), blended in as the style is classical
    learned = _learned_emissions(vocab, tonic, mode)
    if learned is not None and theory.bach_weight > 0:
        mix = min(1.0, theory.bach_weight + 0.1)
        on_t = mix * learned[0] + (1 - mix) * tone
        off_t = mix * learned[1] + (1 - mix) * tone
    else:
        on_t = off_t = tone
    starts = np.array([m[0] for m in melody], float)
    ends = np.array([m[1] for m in melody], float)
    pcs = np.array([m[2] % 12 for m in melody], int)
    positions = np.array([bar_of(b)[1] for b in slots])
    metric = np.where(positions < 1e-6, 1.4,
                      np.where((np.abs(positions - np.round(positions)) < 1e-6) & (np.round(positions) % 2 == 0),
                               1.1, 0.9))
    sl = np.asarray(slots, float)[:, None]
    ov = np.clip(np.minimum(ends[None, :], sl + 1.0) - np.maximum(starts[None, :], sl), 0.0, None)   # (n, notes)
    accented = (starts[None, :] >= sl - 1e-6) & (np.abs(starts[None, :] - sl) < 0.26)
    w = ov * metric[:, None] * np.where(accented, 1.25, 0.7)
    t_on, t_off = on_t[:, pcs].T, off_t[:, pcs].T                 # (notes, v)
    # a passing note (short, off the beat) hardly counts against a chord
    passing = (~accented) & (ov < 0.5) & (ov > 1e-6)
    out = (w * accented) @ t_on + (w * ~accented) @ t_off
    soft = (w * passing) @ (np.maximum(t_off, -0.15) - t_off)
    return EM_SCALE * (out + soft)


_LEARNED_Q = ("", "m", "dim", "aug", "7", "maj7", "m7", "m7b5", "dim7", "sus4")


def _learned_emissions(vocab: list[str], tonic: int, mode: str):
    """(on, off) arrays (vocab, 12): log-odds of a melody pitch class over each chord, from the chorales."""
    t = tables().get("minor" if mode == "minor" else "major", {}).get("emit")
    if not t:
        return None
    on = np.zeros((len(vocab), 12))
    off = np.zeros((len(vocab), 12))
    for j, lab in enumerate(vocab):
        deg, q = parse(lab)
        base = q if q in _LEARNED_Q else BASE.get(q, "")
        if base not in t:
            base = ""
        root = (tonic + deg) % 12
        for arr, key in ((on, "on"), (off, "off")):
            counts = np.asarray(t[base][key], float) + 0.5
            lp = np.log(counts / counts.sum()) - np.log(1 / 12)          # log-odds against chance
            for pc in range(12):
                arr[j, pc] = np.clip(LEARN_SCALE * lp[(pc - root) % 12], -1.6, 1.2)
    return on, off


CADENCE = 2.0
#: The melody-window network (melody_model.py): how loud its log-probabilities are, and how much of the
#: hand-set emission stays beside it, at full strength (choral). Tuned on training chorales only.
ML_SCALE = 3.5
ML_KEEP = 0.5
ORDER_PENALTY = 0.06


def ml_strength(theory: StyleTheory) -> float:
    """0..1: how much the Bach-trained network speaks for a style (choral 1, carol and madrigal most, pop 0)."""
    return float(min(1.0, max(0.0, (theory.bach_weight - 0.35) / 0.55)))


def ml_emissions(melody, slots: np.ndarray, tm, vocab: list[str], tonic: int, mode: str) -> np.ndarray | None:
    """(slots, vocab) log P(the chord's triad | the melody around each beat), or None without the network."""
    where = [tm.beat_to_bar(b) for b in slots]
    nums = [int(round(tm.beats_per_bar(bar))) if hasattr(tm, "beats_per_bar") else 4 for bar, _p in where]
    num = max(set(nums), key=nums.count) if nums else 4
    lp = MM.class_logprobs([(m[0], m[1], m[2]) for m in melody], tonic, mode, num, [p for _b, p in where],
                           len(slots), float(slots[0]))
    if lp is None:
        return None
    cls = np.array([max(0, MM.class_of(v)) for v in vocab])
    return lp[:, cls]


def phrase_ends(melody) -> list[float]:
    """Onsets of the notes that end a phrase: held at least two beats (and longer than most), or followed by
    a rest of half a beat or more. The song's last note is left to the section-end cadence."""
    if len(melody) < 3:
        return []
    durs = np.array([e - s for s, e, _p in melody])
    med = float(np.median(durs))
    out = []
    for i, (s, e, _p) in enumerate(melody[:-1]):
        gap = melody[i + 1][0] - e
        if gap >= 0.5 or (e - s >= max(2.0, 1.75 * med)):
            out.append(float(s))
    return out


def solve(melody, tm, start: float, end: float, tonic: int, mode: str, theory: StyleTheory,
          sections: list[tuple[str, float, float]] | None = None, k: int = 12, per_bar: float | None = None,
          vocab: list[str] | None = None) -> list[Progression]:
    """The k best progressions under ``melody`` [(start, end, pitch)] from beat ``start`` to ``end``."""
    vocab = list(vocab or (theory.vocab_minor if mode == "minor" else theory.vocab_major))
    slots = np.arange(math.floor(start), math.ceil(end - 1e-6), 1.0)
    n, v = len(slots), len(vocab)
    if n == 0:
        return []
    bar_of = tm.beat_to_bar
    em = emissions(melody, slots, None, vocab, tonic, theory, bar_of, mode)
    a = ml_strength(theory)
    ml = ml_emissions(melody, slots, tm, vocab, tonic, mode) if a > 0 else None
    if ml is None:
        a = 0.0
    else:
        em = (1 - a * ML_KEEP) * em + a * ML_SCALE * ml
    # a mild preference for the style's commoner chords (earlier in its list)
    em += -ORDER_PENALTY * np.arange(v)[None, :]
    tonic_like = np.array([parse(x)[0] == 0 and BASE.get(parse(x)[1], parse(x)[1]) in ("", "m", "maj7", "m7")
                           for x in vocab])
    dominant = np.array([parse(x)[0] == 7 and parse(x)[1] in ("", "7", "9", "sus4", "7sus4") for x in vocab])
    ends = sorted({e for _n, _s, e in (sections or [])} | {end})
    # a tune that ends on a note of the tonic chord ends on the tonic chord: a strong pull, so a colourful
    # style cannot outvote the cadence (the audit: pop styles ended away from I in 3 songs of 4)
    last_pc = (melody[-1][2] - tonic) % 12 if melody else None
    home_pcs = {0, 3, 7} if mode == "minor" else {0, 4, 7}
    final_pull = 6.0 if last_pc in home_pcs else 2.2
    for e in ends:
        last = int(np.searchsorted(slots, e - 1e-6) - 1)
        if 0 <= last < n:
            em[last] += np.where(tonic_like, final_pull if e >= end - 1e-6 else 2.2, 0.0)
            for back in (1, 2):
                if last - back >= 0 and bar_of(slots[last - back])[0] < bar_of(slots[last])[0]:
                    em[last - back] += np.where(dominant, 0.9, 0.0)
                    break
    em[0] += np.where(tonic_like, 0.8, 0.0)
    # phrase ends inside a section (a long note, or a rest after it): a cadence -- the tonic or the dominant
    # on it (full or half cadence), the dominant just before a tonic one
    ph = phrase_ends(melody)
    for t_end in ph:
        j = int(np.searchsorted(slots, t_end + 1e-6) - 1)
        if 0 <= j < n:
            em[j] += np.where(tonic_like, CADENCE, np.where(dominant, 0.6 * CADENCE, 0.0))
            if j - 1 >= 0:
                em[j - 1] += np.where(dominant, 0.5 * CADENCE, 0.0)
    trans = transition_matrix(theory, vocab, mode)
    sig = getattr(tm, "beats_per_bar", None)
    k = max(1, k)
    # k-best Viterbi: delta[s] (v, k)
    delta = np.full((v, k), -1e9)
    delta[:, 0] = em[0]
    back: list[tuple[np.ndarray, np.ndarray]] = []
    target = per_bar if per_bar is not None else theory.changes_per_bar
    where = [bar_of(b) for b in slots]
    per_bar_cache: dict[int, int] = {}
    for s in range(1, n):
        bar, pos = where[s]
        if bar not in per_bar_cache:
            per_bar_cache[bar] = int(round(tm.beats_per_bar(bar))) if sig else 4
        bpb = per_bar_cache[bar]
        p = change_prior(bpb, target)[min(int(round(pos)), bpb - 1)]
        stay, move = math.log(1 - p), math.log(p)
        m = TRANS_WEIGHT * trans + move
        np.fill_diagonal(m, stay)
        cand = delta[:, :, None] + m[:, None, :]          # (prev v, prev rank, next v)
        flat = cand.reshape(v * k, v)
        top = np.argpartition(-flat, kth=min(k, v * k) - 1, axis=0)[:k]   # (k, v)
        vals = np.take_along_axis(flat, top, axis=0)
        order = np.argsort(-vals, axis=0)
        top = np.take_along_axis(top, order, axis=0)
        vals = np.take_along_axis(vals, order, axis=0)
        delta = vals.T + em[s][:, None]
        back.append((top.T // k, top.T % k))               # (v, k) prev state, prev rank
    final = delta.reshape(-1)
    best = np.argsort(-final)[:k]
    out = []
    for flat_i in best:
        if final[flat_i] < -1e8:
            continue
        state, rank = divmod(int(flat_i), k)
        path = [state]
        for s in range(n - 1, 0, -1):
            ps, pr = back[s - 1][0][state, rank], back[s - 1][1][state, rank]
            state, rank = int(ps), int(pr)
            path.append(state)
        path = path[::-1]
        labels = [vocab[i] for i in path]
        chords: list[Chord] = []
        for b, lab in zip(slots, labels):
            if chords and chords[-1].label == lab:
                chords[-1].end = float(b + 1)
            else:
                chords.append(Chord(float(b), float(b + 1), lab))
        out.append(Progression(chords, float(final[flat_i]), labels))
    return out


def alternatives(progs: list[Progression], start: float, end: float, how_many: int = 4) -> list[Progression]:
    """The most different progressions over a span (greedy: each next one the farthest from those kept)."""
    def seq(p):
        if p.slots and p.chords:
            first = int(round(p.chords[0].start))
            a, b = int(round(start)) - first, int(round(end)) - first
            return p.slots[max(0, a):max(0, b)]
        return [(p.at(b).label if p.at(b) else "") for b in np.arange(start, end, 1.0)]

    pool = [(p, seq(p)) for p in progs]
    kept: list[tuple[Progression, list]] = []
    for p, s in pool:
        if not kept:
            kept.append((p, s))
            continue
        d = min(sum(a != b for a, b in zip(s, ks)) for _kp, ks in kept)
        if d >= max(1, len(s) // 8):
            kept.append((p, s))
        if len(kept) >= how_many:
            break
    return [p for p, _s in kept]


def splice(progs: list[Progression], choice: dict[str, int], sections: list[tuple[str, float, float]]) -> Progression:
    """One progression from several: section name -> which alternative (0 = the best) to use there."""
    base = progs[0]
    chords: list[Chord] = []
    for c_start in np.arange(base.chords[0].start, base.chords[-1].end, 1.0):
        sec = next((n for n, a, b in sections if a - 1e-6 <= c_start < b - 1e-6), None)
        k = min(choice.get(sec, 0), len(progs) - 1) if sec else 0
        c = progs[k].at(c_start) or base.at(c_start)
        if chords and chords[-1].label == c.label:
            chords[-1].end = c_start + 1.0
        else:
            chords.append(Chord(float(c_start), float(c_start + 1.0), c.label))
    return Progression(chords, base.score)
