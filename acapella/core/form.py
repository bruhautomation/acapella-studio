"""Finding a song's sections -- intro, verses, choruses, bridge, outro -- from its tracks.

Used when a score comes in (MIDI or sheet music) and by Sections > Detect sections.

1. **Marks first.** A MIDI marker or a printed rehearsal mark that names a section
   ("Verse 2", "Chorus", "Bridge", "Tag") is believed. A double or repeat barline
   (written as an unnamed "|" marker by the sheet converter) is a strong hint of
   a boundary but names nothing.
2. **What repeats.** Every bar is compared with every other bar, across *all*
   tracks: the line each voice sings (rhythm and intervals, so a tune that moves
   from the sopranos to the altos, or up a key, is still the same tune) and the
   harmony underneath. The words are compared separately. A run of bars that
   matches another run is a repeated passage; where such runs start and stop is
   where sections start and stop. A passage that repeats back to back (a
   strophic carol: verse, verse, verse) gives the length of one strophe.
3. **Where things change.** Section edges also come from the music changing
   character (novelty), the words starting or stopping, every track resting,
   long held notes and line-ending punctuation (cadences), and a change of key,
   time signature or texture. A cut is only made where the evidence is strong,
   on a bar line, and sections are whole phrases: nothing under four bars unless
   it is the very start or end of the song.
4. **Naming.** Sections with the same music are grouped. The same tune with new
   words is a verse; the same tune and the same words is the chorus; a short
   distinct span before each chorus is the pre-chorus; music heard once between
   choruses is the bridge; what has no words is the intro, an interlude or the
   outro; a short ending that repeats a line is a tag. Music with no clear
   verse/chorus pattern (through-composed, or no lyrics to tell a verse from a
   chorus) is lettered: Section A, B, A'.

Every section carries a short ``why`` ("same tune as bars 1-24, new words") so
the reasoning can be checked; every label is a starting point a person can
rename, merge or split.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

import numpy as np

from ..util.ids import new_id
from .model import Marker, ScorePart, Section
from .timebase import TempoMap

#: Recognised section words -> the canonical label.
SECTION_WORDS: list[tuple[str, str]] = [
    (r"pre[\s-]?chorus|pre[\s-]?refrain|lift|build", "Pre-Chorus"),
    (r"chorus|refrain|hook", "Chorus"),
    (r"verse|strophe|stanza|v(?=[0-9])", "Verse"),
    (r"bridge|middle\s*8|middle eight", "Bridge"),
    (r"intro|introduction|opening", "Intro"),
    (r"outro|ending|coda|fine", "Outro"),
    (r"tag", "Tag"),
    (r"interlude|instrumental|solo|break(down)?", "Interlude"),
]

#: Colours per kind of section, so the ruler reads at a glance.
COLOURS = {
    "Intro": "#3f4f5c", "Verse": "#3f5c4a", "Pre-Chorus": "#5c503f", "Chorus": "#5c3f4a",
    "Bridge": "#4a3f5c", "Interlude": "#47543c", "Outro": "#3c4557", "Tag": "#3c4557",
    "Section": "#3c4557",
}
#: Lettered sections get a colour per letter, so A and its returns match.
_LETTER_COLOURS = ["#3f5c4a", "#5c3f4a", "#4a3f5c", "#5c503f", "#3f4f5c", "#47543c"]


def label_for(text: str) -> tuple[str, str]:
    """("Verse", "2") for "Verse 2" / "VERSE II" / "v2"..., ("", "") if not a section word."""
    t = (text or "").strip().lower()
    for pattern, label in SECTION_WORDS:
        # The numeral must be a whole word ("Chorus vocals" is not Chorus 5) and may
        # follow the word directly ("v2"); named, so a group inside a pattern
        # ("break(down)?") is never read as the number.
        m = re.search(r"\b(?:" + pattern + r")(?:\b|(?=[0-9]))\.?\s*(?:(?P<num>[0-9]+|[ivx]+)\b)?", t)
        if m:
            number = m.group("num") or ""
            roman = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6"}
            number = roman.get(number, number) if number and not number.isdigit() else number
            return label, number
    return "", ""


#: Backing-vocal and beatbox sounds, not words: a bar sung only on these has no lyric.
VOCABLES = {
    "dm", "dmm", "dmmm", "da", "dah", "doo", "doot", "du", "dum", "dom", "dome", "bum", "bm", "ba", "bah",
    "oo", "ooo", "ooh", "oohs", "ah", "aa", "aah", "ahh", "ahs", "aahs", "oh", "ohh", "m", "mm", "mmm",
    "mmh", "hm", "hmm", "hmmm", "la", "lah", "lo", "loo", "na", "nah", "ya", "wah", "wa", "wo", "woah",
    "whoa", "jm", "dn", "dng", "n", "nn", "ng", "doh", "dat", "dit", "dee", "di", "din", "jin", "ts", "tss",
    "pf", "pff", "k", "b", "d", "t", "uo", "uh", "um", "ha", "hey", "yeah", "noo", "bop", "bow",
    # beatbox and bass syllables
    "dap", "clap", "clum", "bom", "boom", "chk", "ka", "kah", "dun", "dung", "bap", "pap", "tch", "tk",
    "kss", "psh", "drn", "doom", "vi", "tik", "tick", "ook", "ak", "frr", "brr", "tsh", "pah", "puh",
    "whoosh", "shh", "sh", "dl", "dd", "kk", "pt", "st", "tt",
}


def _token(text: str) -> str:
    return re.sub(r"[^a-z']", "", (text or "").lower()).strip("'")


def _is_word(text: str) -> bool:
    w = _token(text)
    if not w or w in VOCABLES:
        return False
    return len(w) > 1 or w in ("a", "i", "o")


# ============================================================================ bar features
@dataclass
class _Bar:
    index: int                                    # 0-based bar number in the song
    start: float
    end: float
    lines: list = field(default_factory=list)     # per track: ((offset, pitch, dur), ...) of notes starting here
    chroma: np.ndarray = field(default_factory=lambda: np.zeros(12))
    words: list = field(default_factory=list)     # real words, from the track singing the most of them
    raw: list = field(default_factory=list)       # the same lyrics as printed ("Ma-", "ry"), for display
    tokens: set = field(default_factory=set)      # real words from any track
    tails: list = field(default_factory=list)     # the last lyric each track sings in the bar (raw)
    singing: frozenset = frozenset()              # tracks with a note sounding in the bar
    sound: float = 0.0                            # fraction of the bar in which anyone sings
    notes: int = 0

    @property
    def texted(self) -> bool:
        return len(self.tokens) >= 1


class _Grid:
    """Bar lines, computed once (TempoMap walks from bar 0 on every call)."""

    def __init__(self, tm: TempoMap, last_bar: int) -> None:
        self.starts = [tm.bar_to_beat(0)]
        self.meters = []
        for b in range(last_bar + 2):
            self.meters.append(tm.beats_per_bar(b))
            self.starts.append(self.starts[-1] + self.meters[-1])

    def bar_of(self, beat: float) -> int:
        return max(0, bisect.bisect_right(self.starts, beat + 1e-9) - 1)


def _bars(parts: list[ScorePart], tm: TempoMap, end_beat: float) -> tuple[list[_Bar], _Grid]:
    voiced = [p for p in parts if p.notes]
    first = min((n.start_beat for p in voiced for n in p.notes), default=0.0)
    b0 = max(0, tm.beat_to_bar(first)[0])
    b1 = tm.beat_to_bar(max(first, end_beat - 1e-6))[0]
    grid = _Grid(tm, max(b1, 0))
    bars = [_Bar(i, grid.starts[i], grid.starts[i + 1]) for i in range(b0, b1 + 1)]
    if not bars:
        return [], grid
    index = {b.index: b for b in bars}
    lines = {b.index: [[] for _ in voiced] for b in bars}
    words = {b.index: [[] for _ in voiced] for b in bars}
    raw = {b.index: [[] for _ in voiced] for b in bars}
    tails = {b.index: [""] * len(voiced) for b in bars}
    singing: dict[int, set] = {b.index: set() for b in bars}
    cover = {b.index: np.zeros(48) for b in bars}
    for k, part in enumerate(voiced):
        for n in sorted(part.notes, key=lambda x: x.start_beat):
            sb = grid.bar_of(n.start_beat)
            eb = grid.bar_of(max(n.start_beat, n.end_beat - 1e-6))
            for bi in range(sb, eb + 1):
                bar = index.get(bi)
                if bar is None:
                    continue
                singing[bi].add(k)
                lo = max(n.start_beat, bar.start)
                hi = min(n.end_beat, bar.end)
                if hi > lo:
                    bar.chroma[n.pitch % 12] += hi - lo
                    span = bar.end - bar.start
                    cover[bi][int((lo - bar.start) / span * 48):int(np.ceil((hi - bar.start) / span * 48))] = 1
            bar = index.get(sb)
            if bar is None:
                continue
            bar.notes += 1
            off = round((n.start_beat - bar.start) * 4) / 4
            lines[sb][k].append((off, n.pitch, round(min(n.end_beat - n.start_beat, 8.0) * 2) / 2))
            if n.lyric:
                tails[sb][k] = n.lyric
                if _is_word(n.lyric):
                    words[sb][k].append(_token(n.lyric))
                    raw[sb][k].append(n.lyric.strip())
    for bar in bars:
        bar.lines = [tuple(x) for x in lines[bar.index]]
        ws = words[bar.index]
        best = max(range(len(ws)), key=lambda q: len(ws[q])) if ws else -1
        bar.words = ws[best] if ws else []
        bar.raw = raw[bar.index][best] if ws else []
        bar.tokens = {w for x in ws for w in x}
        bar.tails = tails[bar.index]
        bar.singing = frozenset(singing[bar.index])
        bar.sound = float(cover[bar.index].mean())
    return bars, grid


# ============================================================================ similarity
def _line_sim(a: tuple, b: tuple) -> float:
    """How alike two one-bar lines are: rhythm (onsets) and shape (intervals), so
    the same tune sung by another voice or in another key still matches."""
    oa = {o for o, _p, _d in a}
    ob = {o for o, _p, _d in b}
    rhythm = len(oa & ob) / len(oa | ob)
    pa = [p for _o, p, _d in a]
    pb = [p for _o, p, _d in b]
    ia = [y - x for x, y in zip(pa, pa[1:])]
    ib = [y - x for x, y in zip(pb, pb[1:])]
    if not ia and not ib:
        shape = 1.0
    elif not ia or not ib:
        shape = 0.0
    else:
        same = sum(1.0 if x == y else (0.5 if (x > 0) == (y > 0) and (x < 0) == (y < 0) else 0.0)
                   for x, y in zip(ia, ib))
        shape = same / max(len(ia), len(ib))
    key = 1.0 if (pa[0] - pb[0]) % 12 == 0 else 0.0
    return 0.45 * rhythm + 0.45 * shape + 0.10 * key


def _info(line: tuple) -> float:
    """How much a line says about the tune: one held note says little."""
    return min(1.0, 0.25 + 0.25 * (len(line) - 1))


def _similarity(bars: list[_Bar]) -> np.ndarray:
    """Bar-by-bar music similarity, 0..1: the best-matching pair of lines (any track
    against any track) blended with the harmony, leaning on the harmony when the
    lines are just held notes."""
    n = len(bars)
    ids: dict[tuple, int] = {}
    bar_ids: list[list[int]] = []
    for bar in bars:
        bar_ids.append(sorted({ids.setdefault(line, len(ids)) for line in bar.lines if line}))
    uniq = list(ids)
    u = len(uniq)
    lsim = np.eye(u)
    for i in range(u):
        for j in range(i + 1, u):
            lsim[i, j] = lsim[j, i] = _line_sim(uniq[i], uniq[j])
    info = np.array([_info(x) for x in uniq]) if u else np.zeros(0)
    chroma = np.array([b.chroma for b in bars])
    norms = np.linalg.norm(chroma, axis=1)
    norms[norms == 0] = 1.0
    unit = chroma / norms[:, None]
    harm = unit @ unit.T
    S = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = bar_ids[i], bar_ids[j]
            if not a and not b:
                quiet = bars[i].sound < 0.1 and bars[j].sound < 0.1
                s = 0.5 if quiet else harm[i, j]
            elif not a or not b:
                s = 0.6 * harm[i, j] if (bars[i].sound > 0.5 and bars[j].sound > 0.5) else 0.0
            else:
                mel = float(lsim[np.ix_(a, b)].max())
                alpha = 0.25 + 0.45 * float(min(info[a].max(), info[b].max()))
                s = alpha * mel + (1 - alpha) * harm[i, j]
            S[i, j] = S[j, i] = s
    return S


def _lyric_similarity(bars: list[_Bar]) -> np.ndarray:
    n = len(bars)
    W = np.zeros((n, n))
    for i in range(n):
        a = bars[i].tokens
        if not a:
            continue
        for j in range(i, n):
            b = bars[j].tokens
            if b:
                W[i, j] = W[j, i] = len(a & b) / len(a | b)
    return W


def _smooth(M: np.ndarray, reach: int = 1) -> np.ndarray:
    """Average along diagonals, so a match means a *passage* matches, not one bar."""
    n = len(M)
    out = np.zeros_like(M)
    count = np.zeros_like(M)
    for k in range(-reach, reach + 1):
        lo, hi = max(0, -k), min(n, n - k)
        out[lo:hi, lo:hi] += M[lo + k:hi + k, lo + k:hi + k]
        count[lo:hi, lo:hi] += 1
    return out / np.maximum(count, 1)


@dataclass
class _Run:
    start: int          # bar index where the passage starts
    end: int            # ... and ends (exclusive)
    lag: int            # it comes back this many bars later
    score: float

    @property
    def length(self) -> int:
        return self.end - self.start


def _runs(M: np.ndarray, threshold: float, min_lag: int, min_len: int) -> list[_Run]:
    """Passages that come back later: runs along the diagonals of M (a single weak
    bar inside a run is forgiven)."""
    n = len(M)
    found: list[_Run] = []
    for lag in range(min_lag, n - min_len + 1):
        d = np.diagonal(M, lag)
        good = d >= threshold
        i = 0
        while i < len(d):
            if not good[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(d) and (good[j + 1] or (j + 2 < len(d) and good[j + 2]
                                                       and d[j + 1] >= threshold - 0.2)):
                j += 1
            if j - i + 1 >= min_len:
                found.append(_Run(i, j + 1, lag, float(d[i:j + 1].mean())))
            i = j + 1
    # A run smeared onto the neighbouring diagonal is the same repetition again.
    keep = []
    for r in found:
        shadow = any(
            o is not r and abs(o.lag - r.lag) == 1
            and min(r.end, o.end) - max(r.start, o.start) > 0.5 * r.length
            and (o.score, o.length) > (r.score, r.length)
            for o in found)
        if not shadow:
            keep.append(r)
    return keep


def _run_edges(runs: list[_Run], n: int) -> np.ndarray:
    """Evidence for a boundary at each bar line from where repeated passages begin and end."""
    edges = np.zeros(n + 1)
    for r in runs:
        # Short matches happen by chance (one key, one style); a long one is structure.
        w = r.score * min(1.0, max(0.0, (r.length - 3) / 9.0))
        if w <= 0:
            continue
        if r.length >= r.lag:
            # Back to back (a strophe sung again and again): the period is the unit.
            k = r.start
            while k <= min(n, r.end + r.lag):
                edges[k] += w
                k += r.lag
            continue
        for e in (r.start, r.end, r.start + r.lag, r.end + r.lag):
            if 0 <= e <= n:
                edges[e] += w
    return edges


# ============================================================================ boundaries
def _novelty(S: np.ndarray, half: int = 4) -> np.ndarray:
    """Foote novelty: how different the bars just before a line are from those just after."""
    n = len(S)
    nov = np.zeros(n + 1)
    for b in range(2, n - 1):
        h = min(half, b, n - b)
        before = S[b - h:b, b - h:b]
        after = S[b:b + h, b:b + h]
        cross = S[b - h:b, b:b + h]
        nov[b] = max(0.0, (before.mean() + after.mean()) / 2 - cross.mean())
    peak = nov.max()
    return nov / peak if peak > 0 else nov


def _hook_edges(W: np.ndarray, half: int = 4) -> np.ndarray:
    """Where a hook starts or stops: the span on one side of the line sings the same
    words bar after bar, the span on the other side does not."""
    n = len(W)
    out = np.zeros(n + 1)

    sung = np.diag(W) > 0

    def inner(a, b):
        # Bars with no words (a "dm" fill between the hook lines) are left out.
        idx = [i for i in range(a, b) if sung[i]]
        if len(idx) < 2:
            return 0.0
        block = W[np.ix_(idx, idx)]
        return float((block.sum() - np.trace(block)) / (len(idx) * (len(idx) - 1)))

    for k in range(2, n - 1):
        h = min(half, k, n - k)
        before, after = inner(k - h, k), inner(k, k + h)
        cross = float(W[k - h:k, k:k + h].mean())
        if max(before, after) >= 0.5 and abs(after - before) >= 0.35 and cross < 0.5 * max(before, after):
            out[k] = max(0.05, min(1.0, abs(after - before) + 0.2 - cross))
    # One line per change: the strongest of neighbours.
    keep = out.copy()
    for k in range(1, n):
        if out[k] and (out[k - 1] > out[k] or out[k + 1] > out[k]):
            keep[k] = 0.0
    return keep


def _cadences(parts: list[ScorePart], bars: list[_Bar]) -> np.ndarray:
    """Phrase ends at each bar line: every track resting, tracks breathing or holding a
    long note into the line, and the words ending a line (punctuation)."""
    n = len(bars)
    out = np.zeros(n + 1)
    notes = [sorted(p.notes, key=lambda x: x.start_beat) for p in parts if p.notes]
    starts = [[x.start_beat for x in part] for part in notes]
    for k in range(1, n):
        b = bars[k].start
        sounding = breathing = 0
        anyone = False
        for part, st in zip(notes, starts):
            hi = bisect.bisect_left(st, b - 0.05)
            before = [x for x in part[max(0, hi - 8):hi] if x.end_beat > b - 3.0]
            if not before:
                continue
            sounding += 1
            last = max(before, key=lambda x: x.end_beat)
            if last.end_beat > b - 1.0:
                anyone = True
            if last.end_beat < b - 0.4 or last.end_beat - last.start_beat >= 1.5:
                breathing += 1
        s = 0.0
        if not anyone:
            s += 1.2                                    # everyone rests across the line
        if sounding:
            s += 0.8 * breathing / sounding
        tails = [t for t in bars[k - 1].tails if t]
        if tails and sum(1 for t in tails if re.search(r"[,.;:!?]\W*$", t)) >= max(1, len(tails) / 2):
            s += 0.6 if any(re.search(r"[.;:!?]\W*$", t) for t in tails) else 0.35
        out[k] = s
    return out


#: Krumhansl-Kessler key profiles.
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _key(chroma: np.ndarray) -> tuple[int, float]:
    """(key 0-23: major 0-11, minor 12-23; confidence) for a chroma vector."""
    if chroma.sum() <= 0 or np.allclose(chroma, chroma[0]):
        return -1, 0.0
    best, score = -1, -2.0
    for mode, prof in enumerate((_MAJOR, _MINOR)):
        for t in range(12):
            r = float(np.corrcoef(chroma, np.roll(prof, t))[0, 1])
            if r > score:
                best, score = mode * 12 + t, r
    return best, score


def _key_changes(bars: list[_Bar], span: int = 8) -> np.ndarray:
    """1 at a bar line where the eight bars before and after are confidently in
    different keys (a relative major/minor, same notes, does not count)."""
    n = len(bars)
    out = np.zeros(n + 1)
    if n < 2 * span:
        return out
    chroma = np.array([b.chroma for b in bars])
    for k in range(span, n - span + 1):
        kb, cb = _key(chroma[k - span:k].sum(axis=0))
        ka, ca = _key(chroma[k:k + span].sum(axis=0))
        if kb < 0 or ka < 0 or kb == ka or cb < 0.75 or ca < 0.75:
            continue
        if (kb < 12 and ka == 12 + (kb + 9) % 12) or (ka < 12 and kb == 12 + (ka + 9) % 12):
            continue
        out[k] = 1.0
    # A change shows over several lines as the windows slide; keep the middle one.
    keep = np.zeros_like(out)
    k = 0
    while k <= n:
        if out[k]:
            j = k
            while j + 1 <= n and out[j + 1]:
                j += 1
            keep[(k + j) // 2] = 1.0
            k = j + 1
        else:
            k += 1
    return keep


def _period(runs: list[_Run], n: int) -> tuple[int, int, int] | None:
    """(phase, period, last bar) when one long passage repeats back to back over most
    of the song -- verse after verse of a carol -- else None."""
    # A transition bar that differs (a pickup, a key-change link) breaks a run in two:
    # runs at the same lag with a short gap between are one.
    joined: list[_Run] = []
    for r in sorted(runs, key=lambda x: (x.lag, x.start)):
        last = joined[-1] if joined else None
        if last is not None and last.lag == r.lag and r.start - last.end <= 4:
            total = last.length + r.length
            joined[-1] = _Run(last.start, max(last.end, r.end), r.lag,
                              (last.score * last.length + r.score * r.length) / total)
        else:
            joined.append(r)
    best, value = None, 0.0
    for r in joined:
        if r.lag < 8 or r.length < 1.5 * r.lag:
            continue
        cover = r.end + r.lag - r.start
        if cover < 0.5 * n:
            continue
        if cover * r.score > value:
            best, value = (r.start, r.lag, min(n, r.end + r.lag)), cover * r.score
    return best


@dataclass
class _Evidence:
    total: np.ndarray
    parts: dict
    Sm: np.ndarray
    has_lyrics: bool


def _evidence(parts, bars, grid, S, W, hints) -> _Evidence:
    n = len(bars)
    Sm = _smooth(S, 1)
    Wm = _smooth(W, 1)
    min_lag = 6 if n >= 24 else 4
    # Bars of one song share a key and a style, so they all look somewhat alike: a
    # repeat has to stand out from that background, not just pass a fixed bar.
    off = Sm[np.triu_indices(n, 2)] if n > 2 else np.zeros(1)
    threshold = float(np.clip(off.mean() + 1.2 * off.std(), 0.72, 0.85))
    music_runs = _runs(Sm, threshold, min_lag, 4)
    rep = np.minimum(_run_edges(music_runs, n), 2.0)
    lyr = np.minimum(_run_edges(_runs(Wm, 0.45, min_lag, 3), n), 1.5)
    nov = _novelty(Sm)
    # Words that keep coming back inside a span ("Mary, did you know? Mary, did you
    # know?") mark a hook or refrain; the lines where that starts and stops show up as
    # novelty in the words.
    wnov = _hook_edges(W)
    cad = _cadences(parts, bars)
    has_lyrics = sum(1 for b in bars if b.texted) >= max(4, n // 5)
    words_edge = np.zeros(n + 1)
    if has_lyrics:
        texted = [b.texted for b in bars]
        k = 0
        while k < n:
            if texted[k]:
                k += 1
                continue
            j = k
            while j < n and not texted[j]:
                j += 1
            if j - k >= 2:                      # two bars or more with no words
                words_edge[k] += 1.0
                words_edge[j] += 1.0
            k = j
    texture = np.zeros(n + 1)
    count = np.array([len(b.singing) for b in bars], dtype=float)
    for k in range(2, n - 1):
        if abs(count[k:k + 2].mean() - count[k - 2:k].mean()) >= 1.5:
            texture[k] = 1.0
    meter = np.zeros(n + 1)
    for k in range(1, n):
        if abs(grid.meters[bars[k].index] - grid.meters[bars[k - 1].index]) > 1e-6:
            meter[k] = 1.0
    keys = _key_changes(bars)
    hint = np.zeros(n + 1)
    for k, bar in enumerate(bars):
        if bar.index in hints:
            hint[k] = 1.0
    # Repetition edges are only as sharp as the smoothing: a phrase end a bar away may claim them.
    rep_s, lyr_s = rep.copy(), lyr.copy()
    for k in range(1, n):
        for src, dst in ((rep, rep_s), (lyr, lyr_s)):
            near = max(src[k - 1], src[k + 1])
            if near > src[k] and cad[k] >= 0.8:
                dst[k] = max(dst[k], 0.7 * near)
    # Evidence that only says "the music changes here" (a phrase ends, the next line
    # is different) is everywhere inside a strophe; evidence about the song's form
    # (repeats, words starting and stopping, key and meter) is not.
    local = 0.7 * cad + 0.9 * nov + 0.35 * texture
    formal = (1.0 * rep_s + 1.2 * lyr_s + 1.0 * wnov + 1.1 * words_edge + 1.5 * meter + 0.8 * keys
              + 3.0 * hint)
    period = _period(music_runs, n)
    if period is not None:
        # A strophic song: the same long passage again and again, back to back. The
        # strophe is the unit; a cut inside one needs more than a phrase ending.
        phase, lag, stop = period
        inside = np.zeros(n + 1, dtype=bool)
        inside[phase:stop + 1] = True
        # Inside the strophes, keep only what happens at the same place in most of
        # them (a verse-to-chorus change does; a line two verses happen to share
        # does not).
        starts = list(range(phase, stop, lag))
        if len(starts) >= 2:
            consistent = formal.copy()
            for offset in range(1, lag):
                spots = [p0 + offset for p0 in starts if p0 + offset < min(stop, n)]
                if not spots:
                    continue
                seen = sorted(max(formal[max(0, j - 1):j + 2]) for j in spots)
                typical = seen[(len(seen) - 1) // 2] if len(seen) >= 2 else 0.0
                for j in spots:
                    consistent[j] = min(formal[j], typical)
            formal = consistent
        k = phase
        while k <= stop:
            lo, hi = max(1, k - 1), min(n, k + 1)
            best = max(range(lo, hi + 1), key=lambda j: (cad[j] + formal[j], -abs(j - k)))
            formal[best] += 2.0
            inside[best] = False
            k += lag
        local = np.where(inside, 0.4 * local, local)
    total = local + formal
    total[0] = 0.0
    named = dict(rep=rep_s, lyr=lyr_s, wnov=wnov, words=words_edge, cad=cad, nov=nov, texture=texture,
                 meter=meter, key=keys, hint=hint)
    return _Evidence(total, named, Sm, has_lyrics)


def _segment(evidence: np.ndarray, n: int, cut_cost: float = 2.0) -> list[tuple[int, int]]:
    """Cut bars 0..n into sections (half-open bar-index ranges): cuts where the
    evidence beats the cost of a cut, sections of whole phrases."""
    if n == 0:
        return []
    if n <= 6:
        return [(0, n)]

    def length_cost(length: int, first: bool, last: bool) -> float:
        if length < 2:
            return 3.0 if (first or last) else 9.0
        if length < 4:
            return 1.4 if (first or last) else 6.0
        if length > 32:
            return 0.25 * (length - 32)
        return 0.0 if length % 4 == 0 or length % 3 == 0 else 0.3

    best = [float("-inf")] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for end in range(1, n + 1):
        for start in range(max(0, end - 48), end):
            if best[start] == float("-inf"):
                continue
            cut = (evidence[start] - cut_cost) if start > 0 else 0.0
            score = best[start] + cut - length_cost(end - start, start == 0, end == n)
            if score > best[end]:
                best[end], back[end] = score, start
    cuts = []
    end = n
    while end > 0:
        cuts.append((back[end], end))
        end = back[end]
    return list(reversed(cuts))


# ============================================================================ grouping
def _section_sim(S: np.ndarray, x: tuple[int, int], y: tuple[int, int]) -> float:
    """How alike two sections' music is, bar by bar from their starts; a bar of slack
    either way (a pickup, a held ending) is allowed for."""
    la, lb = x[1] - x[0], y[1] - y[0]
    if la < 2 or lb < 2:
        return 0.0
    best = 0.0
    for shift in (-1, 0, 1):
        vals = [S[x[0] + k, y[0] + k + shift] for k in range(la) if y[0] <= y[0] + k + shift < y[1]]
        if len(vals) < 2:
            continue
        best = max(best, float(np.mean(vals)) * (len(vals) / max(la, lb)) ** 0.5)
    return best


def _prefix_sim(S: np.ndarray, x: tuple[int, int], y: tuple[int, int]) -> float:
    """How alike two sections are over the length of the shorter one (from their
    starts, a bar of slack either way): a verse that is cut short or extended still
    matches the verse."""
    m = min(x[1] - x[0], y[1] - y[0])
    if m < 4:
        return 0.0
    best = 0.0
    for shift in (-1, 0, 1):
        vals = [S[x[0] + k, y[0] + k + shift] for k in range(m) if y[0] <= y[0] + k + shift < y[1]]
        if len(vals) >= 4:
            best = max(best, float(np.mean(vals)))
    return best


def _word_sim(x: list[str], y: list[str]) -> float:
    """Shared *lines*, not shared words: runs of three words in common. Two
    verses share plenty of single words ("the", "born"); a chorus repeats lines."""
    if len(x) < 3 or len(y) < 3:
        return 0.0
    a = {tuple(x[i:i + 3]) for i in range(len(x) - 2)}
    b = {tuple(y[i:i + 3]) for i in range(len(y) - 2)}
    return len(a & b) / max(1, min(len(a), len(b)))


def _same_words(ws: list[list[str]]) -> float:
    """How much a group's members share their words (mean over pairs)."""
    ws = [w for w in ws if w]
    if len(ws) < 2:
        return 0.0
    pairs = [_word_sim(a, b) for k, a in enumerate(ws) for b in ws[k + 1:]]
    return sum(pairs) / len(pairs)


def _groups(S: np.ndarray, spans: list[tuple[int, int]], threshold: float = 0.62) -> tuple[list[int], np.ndarray]:
    """Sections that are the same music. Pairwise, not greedy: two sections are linked
    only if they are alike *and* nearly as alike as each is to its best match -- songs
    share a key, so a verse and a chorus can look 0.6 alike while two choruses are 0.95."""
    n = len(spans)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            sim[i, j] = sim[j, i] = _section_sim(S, spans[i], spans[j])
    best = sim.max(axis=1) if n else np.zeros(0)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold and sim[i, j] >= 0.9 * max(best[i], best[j]):
                parent[root(j)] = root(i)
    order: dict[int, int] = {}
    return [order.setdefault(root(i), len(order)) for i in range(n)], sim


def _sec_words(bars: list[_Bar], span: tuple[int, int]) -> list[str]:
    return [w for b in bars[span[0]:span[1]] for w in b.words]


def _is_wordless(bars: list[_Bar], span: tuple[int, int], has_lyrics: bool) -> bool:
    seg = bars[span[0]:span[1]]
    if has_lyrics:
        return sum(1 for b in seg if b.texted) <= len(seg) // 4
    return all(b.notes == 0 for b in seg)


def _snap_to_words(spans, bars, has_lyrics) -> list[tuple[int, int]]:
    """A sung section starts where its words start: a held chord or a hummed link bar
    after the last word of one section belongs to that section, not the next."""
    if not has_lyrics:
        return spans
    out = list(spans)
    for k in range(1, len(out)):
        a, b = out[k]
        pa, _ = out[k - 1]
        if _is_wordless(bars, out[k - 1], True) or _is_wordless(bars, (a, b), True):
            continue
        j = a
        while j < min(b - 1, a + 2) and not bars[j].texted:
            j += 1
        if j > a and b - j >= 3:
            out[k - 1] = (pa, j)
            out[k] = (j, b)
    return out


def _merge_cooccurring(spans, S, bars, has_lyrics) -> list[tuple[int, int]]:
    """Two kinds of section that always come together, in the same order, are one
    section cut in two (the halves of a strophe): join them -- unless the words say
    otherwise (one half's words change each time and the other's do not: a verse
    and its chorus), or one has words and the other none."""
    for _ in range(8):
        groups, _sim = _groups(S, spans)
        merged = False
        for g in sorted(set(groups)):
            idx = [i for i in range(len(spans)) if groups[i] == g]
            if len(idx) < 2 or idx[-1] + 1 >= len(spans):
                continue
            nxt = {groups[i + 1] for i in idx}
            if len(nxt) != 1:
                continue
            h = nxt.pop()
            if h == g or groups.count(h) != len(idx):
                continue
            if any(_is_wordless(bars, spans[i], has_lyrics) != _is_wordless(bars, spans[i + 1], has_lyrics)
                   for i in idx):
                continue
            if any(spans[i + 1][1] - spans[i][0] > 32 for i in idx):
                continue
            if has_lyrics:
                same_g = _same_words([_sec_words(bars, spans[i]) for i in idx])
                same_h = _same_words([_sec_words(bars, spans[i + 1]) for i in idx])
                if (same_g >= 0.5) != (same_h >= 0.5):
                    continue                        # verse + chorus: keep apart
            joined = set(i + 1 for i in idx)
            spans = [(sp[0], spans[i + 1][1]) if i in idx else sp
                     for i, sp in enumerate(spans) if i not in joined]
            merged = True
            break
        if not merged:
            break
    return spans


# ============================================================================ detect
def detect(parts: list[ScorePart], tm: TempoMap, end_beat: float,
           markers: list[Marker] | None = None) -> list[Section]:
    """Sections for a song, named, each with a ``why``. [] when there is nothing to go on."""
    markers = sorted(markers or [], key=lambda m: m.beat)
    named = [(m, label_for(m.name)) for m in markers if label_for(m.name)[0]]
    if len(named) >= 2 or (named and named[0][0].beat <= 1e-6):
        return _from_named(named, tm, end_beat)

    bars, grid = _bars(parts, tm, end_beat)
    if not bars:
        return []
    hints = {tm.beat_to_bar(m.beat)[0] for m in markers if not label_for(m.name)[0]}
    S = _similarity(bars)
    W = _lyric_similarity(bars)
    ev = _evidence(parts, bars, grid, S, W, hints)
    # A cut has to stand out from what this song's bar lines usually show: in a
    # very regular song (the same rhythm and a held note every bar) nearly every
    # line looks like a phrase end, so a fixed bar would chop it into pieces.
    inner = ev.total[1:len(bars)]
    cost = max(2.0, float(np.percentile(inner, 75))) if len(inner) else 2.0
    spans = _segment(ev.total, len(bars), cost)
    spans = _snap_to_words(spans, bars, ev.has_lyrics)
    spans = _merge_cooccurring(spans, ev.Sm, bars, ev.has_lyrics)
    return _name(spans, bars, ev, end_beat)


def _hook(bars: list[_Bar], span: tuple[int, int]) -> str:
    """The line a span keeps singing ("mary did you know"), or "" if it does not."""
    seg = [b for b in bars[span[0]:span[1]] if len(b.words) >= 2]
    lines = [tuple(b.words) for b in seg]
    text = {tuple(b.words): _say(b.raw) for b in seg}
    if len(lines) < 3:
        return ""
    counts: dict[tuple, int] = {}
    for x in lines:
        counts[x] = counts.get(x, 0) + 1
    line, times = max(counts.items(), key=lambda kv: kv[1])
    return text[line] if times >= 3 and times >= 0.4 * len(lines) else ""


def _say(raw: list[str]) -> str:
    """Printed syllables back into words: ["Ma-", "ry", "did"] -> "Mary did"."""
    text = " ".join(raw)
    text = re.sub(r"-\s*$", "", re.sub(r"(\w)\s*-+\s*", r"\1", text))
    return re.sub(r"\s+", " ", re.sub(r"[\"“”]", "", text)).strip(" ,;:")


def _bars_text(bars: list[_Bar], span: tuple[int, int]) -> str:
    a = bars[span[0]].index + 1
    b = bars[span[1] - 1].index + 1
    return f"bar {a}" if a == b else f"bars {a}–{b}"


def _name(spans, bars, ev: _Evidence, end_beat) -> list[Section]:
    has_lyrics = ev.has_lyrics
    groups, sim = _groups(ev.Sm, spans)
    m = len(spans)
    words = [_sec_words(bars, sp) for sp in spans]
    wordless = [_is_wordless(bars, sp, has_lyrics) for sp in spans]
    labels = [""] * m
    why = [""] * m

    def where(i):
        return _bars_text(bars, spans[i])

    # --- wordless spans: intro, interlude, outro
    if has_lyrics:
        k = 0
        while k < m - 1 and wordless[k]:
            labels[k], why[k] = "Intro", "no words yet: the tracks set things up before the singing"
            k += 1
        k = m - 1
        while k > 0 and not labels[k] and wordless[k]:
            labels[k], why[k] = "Outro", "no words: the song winds down after the last line"
            k -= 1
        for i in range(m):
            if not labels[i] and wordless[i]:
                labels[i], why[i] = "Interlude", "no words, between sung sections"
        for i in range(m):
            if not wordless[i]:
                continue
            same = [j for j in range(m) if j != i and groups[j] == groups[i]]
            sung = [j for j in same if not wordless[j]]
            if sung:
                why[i] += f"; the tune of {where(sung[0])}, without its words"
            elif same and same[0] < i:
                why[i] += f"; same music as {where(same[0])}"

    texted = [i for i in range(m) if not labels[i]]

    def texted_members(g):
        return [i for i in texted if groups[i] == g]

    repeated = sorted({groups[i] for i in texted if len(texted_members(groups[i])) >= 2})
    chorus_group = None
    verse_groups: list[int] = []
    if has_lyrics and repeated:
        def all_same(g):
            ws = [words[i] for i in texted_members(g) if words[i]]
            pairs = [_word_sim(a, b) for k, a in enumerate(ws) for b in ws[k + 1:]]
            # Every repeat has the same words, not just a shared refrain line.
            return min(pairs) if pairs and min(pairs) >= 0.4 else 0.0

        same = {g: all_same(g) for g in repeated}
        # The same tune and the same words, every time: the chorus. There has to be
        # verse material to set it against (words that change), or it is not a chorus
        # but the same verse sung again.
        changing = [i for i in texted if not (groups[i] in same and same[groups[i]] >= 0.5)]
        candidates = [g for g in repeated if same[g] >= 0.5]
        # A chorus is its own tune. The verse tune sung again with the first verse's
        # words (a reprise) is still a verse.
        verse_like = [i for i in changing]
        candidates = [g for g in candidates
                      if not any(sim[i, j] >= 0.9 * max(sim[i, k] for k in texted_members(g) if k != i)
                                 for i in texted_members(g) for j in verse_like if j not in texted_members(g))]
        if candidates and changing:
            chorus_group = max(candidates, key=lambda g: (len(texted_members(g)), max(texted_members(g))))
        verse_groups = [g for g in repeated if g != chorus_group]

    if chorus_group is None and not verse_groups:
        return _letters(spans, bars, groups, sim, labels, why, has_lyrics, end_beat)

    for g in verse_groups:
        idx = texted_members(g)
        # Pre-chorus: a short distinct span right before (nearly) every chorus.
        if chorus_group is not None and all(spans[i][1] - spans[i][0] <= 8 for i in idx) and \
                sum(1 for i in idx if i + 1 < m and groups[i + 1] == chorus_group) >= max(2, len(idx) - 1) and \
                any(h != g for h in verse_groups):
            for i in idx:
                labels[i], why[i] = "Pre-Chorus", "short, and comes right before the chorus each time"
            continue
        for k, i in enumerate(idx):
            labels[i] = "Verse"
            if k == 0:
                new_words = _word_sim(words[i], words[idx[1]]) < 0.5
                why[i] = "its tune comes back in " + ", ".join(where(j) for j in idx[1:4]) + \
                         (" with new words" if new_words else "")
                continue
            earlier = [j for j in idx[:k] if _word_sim(words[i], words[j]) >= 0.5]
            if earlier:
                why[i] = f"same tune and words as {where(earlier[0])}: sung again"
            else:
                why[i] = f"same tune as {where(idx[0])}, new words"
    if chorus_group is not None:
        idx = texted_members(chorus_group)
        for k, i in enumerate(idx):
            labels[i] = "Chorus"
            why[i] = ("comes back with the same tune and words in " + ", ".join(where(j) for j in idx[1:4])
                      if k == 0 else f"same tune and words as {where(idx[0])}")

    # --- one-off sections with words
    verses = [i for i in range(m) if labels[i] == "Verse"]
    for i in range(m):
        if labels[i]:
            continue
        hook = _hook(bars, spans[i])
        if hook and chorus_group is None:
            labels[i] = "Chorus"
            why[i] = f"sings the hook “{hook}” over and over"
            continue
        # The verse tune again, but changed (a shortened last verse, new harmony): a verse.
        # "Like" measured against how alike the verses are to each other, not a fixed bar:
        # in a song where every bar has the same rhythm everything is 0.6 alike.
        verse_sim = max((sim[a, b] for a in verses for b in verses if a < b), default=0.8)
        like = [j for j in verses if _prefix_sim(ev.Sm, spans[i], spans[j]) >= max(0.62, 0.8 * verse_sim)]
        if like:
            labels[i] = "Verse"
            why[i] = f"starts like the verse ({where(like[0])}), then goes its own way; new words"
    named_ = [i for i in range(m) if labels[i] in ("Verse", "Chorus", "Pre-Chorus")]
    choruses = [i for i in range(m) if labels[i] == "Chorus"]
    lo = named_[0]
    hi = named_[-1]

    def repeats_words(i, j):
        return bool(words[i]) and (set(words[i]) <= set(words[j]) or _word_sim(words[i], words[j]) > 0)

    bridge_done = False
    for i in range(m):
        if labels[i]:
            continue
        length = spans[i][1] - spans[i][0]
        if i < lo:
            labels[i], why[i] = "Intro", "before the first verse, and heard only once"
        elif i == m - 1 and i > hi and length <= 12:
            earlier = [j for j in range(i) if repeats_words(i, j)]
            if earlier and length <= 8:
                line = _say([w for b in bars[spans[i][0]:spans[i][1]] for w in b.raw])
                labels[i], why[i] = "Tag", (f"a short ending that sings “{line}” again, from {where(earlier[-1])}"
                                            if line else f"a short ending that repeats words from {where(earlier[-1])}")
            else:
                labels[i], why[i] = "Outro", "heard once, after the last verse or chorus"
        elif lo < i < hi and not bridge_done and length >= 4:
            labels[i] = "Bridge"
            bridge_done = True
            why[i] = "new music, heard once, " + ("between the choruses" if len(choruses) >= 2 and
                                                     choruses[0] < i < choruses[-1] else
                                                     "after the chorus" if choruses and choruses[0] < i else
                                                     "between the verses")
        else:
            labels[i], why[i] = "Section", "heard once; no clear role"
    return _make(labels, spans, bars, why, end_beat)


def _letters(spans, bars, groups, sim, labels, why, has_lyrics, end_beat) -> list[Section]:
    """No verse/chorus pattern to go on: letter the music (A, B, A')."""
    m = len(spans)
    open_ = [i for i in range(m) if not labels[i]]
    if len(open_) == 1 and has_lyrics:
        i = open_[0]
        labels[i], why[i] = "Verse", "one stanza; nothing in it comes back as a section"
        return _make(labels, spans, bars, why, end_beat)
    if not has_lyrics and len(open_) >= 3:
        # No words: a short one-off opening or ending with fewer tracks is the intro / outro.
        full = max(len(b.singing) for b in bars)

        def thin(i):
            return np.mean([len(b.singing) for b in bars[spans[i][0]:spans[i][1]]]) <= full - 1

        first, last = open_[0], open_[-1]
        if groups.count(groups[first]) == 1 and spans[first][1] - spans[first][0] <= 8 and thin(first):
            labels[first], why[first] = "Intro", "heard once at the start, with fewer tracks singing"
        if groups.count(groups[last]) == 1 and spans[last][1] - spans[last][0] <= 8 and thin(last):
            labels[last], why[last] = "Outro", "heard once at the end, with fewer tracks singing"
    letter_of: dict[int, str] = {}
    used = 0
    pairs = [sim[a, b] for a in range(m) for b in range(a + 1, m)]
    variant = max(0.5, float(np.mean(pairs) + np.std(pairs))) if len(pairs) >= 3 else 0.6
    for i in range(m):
        if labels[i]:
            continue
        g = groups[i]
        if g not in letter_of:
            # Close to an earlier section, but not the same: its variant, A'.
            # A variant has to be closer than two unrelated stretches of this song usually are.
            near = [j for j in range(i) if labels[j].startswith("Section") and sim[i, j] >= variant]
            if near:
                base = letter_of[groups[max(near, key=lambda j: sim[i, j])]]
                letter_of[g] = base + "'"
            else:
                letter_of[g] = "ABCDEFGHIJ"[min(used, 9)]
                used += 1
        labels[i] = f"Section {letter_of[g]}"
        twins = [j for j in range(i) if groups[j] == g]
        if twins:
            why[i] = f"same music as {_bars_text(bars, spans[twins[0]])}"
        elif letter_of[g].endswith("'"):
            why[i] = "like an earlier section, but changed"
        else:
            why[i] = ("new music; no verse/chorus pattern to name it by" if has_lyrics
                      else "new music; no words to tell a verse from a chorus")
    return _make(labels, spans, bars, why, end_beat)


def _from_named(named, tm: TempoMap, end_beat: float) -> list[Section]:
    labels, spans, numbers, why = [], [], [], []
    for k, (m, (label, number)) in enumerate(named):
        end = named[k + 1][0].beat if k + 1 < len(named) else end_beat
        if end > m.beat:
            labels.append(label)
            numbers.append(number)
            spans.append((m.beat, end))
            why.append(f"marked “{m.name.strip()}” in the score")
    return _make_beats(labels, spans, end_beat, numbers=numbers, why=why)


def _make(labels, spans, bars, why, end_beat) -> list[Section]:
    beat_spans = [(bars[a].start, bars[b - 1].end) for a, b in spans]
    # Neighbouring pieces of one intro (or outro) are one section.
    out_l, out_s, out_w = [], [], []
    for lab, sp, w in zip(labels, beat_spans, why):
        if out_l and lab == out_l[-1] and lab in ("Intro", "Outro"):
            out_s[-1] = (out_s[-1][0], sp[1])
        else:
            out_l.append(lab)
            out_s.append(sp)
            out_w.append(w)
    return _make_beats(out_l, out_s, end_beat, why=out_w)


def _make_beats(labels: list[str], spans: list[tuple[float, float]], end_beat: float,
                numbers: list[str] | None = None, why: list[str] | None = None) -> list[Section]:
    totals = {lab: labels.count(lab) for lab in set(labels)}
    seen: dict[str, int] = {}
    letters: dict[str, str] = {}
    out: list[Section] = []
    for k, (lab, (a, b)) in enumerate(zip(labels, spans)):
        seen[lab] = seen.get(lab, 0) + 1
        if lab.startswith("Section "):
            name = lab
            colour = letters.setdefault(lab.rstrip("'"), _LETTER_COLOURS[len(letters) % len(_LETTER_COLOURS)])
        else:
            number = (numbers[k] if numbers and numbers[k] else "") or (str(seen[lab]) if totals[lab] > 1 else "")
            name = f"{lab} {number}".strip()
            colour = COLOURS.get(lab, COLOURS["Section"])
        out.append(Section(id=new_id("sec"), name=name, start_beat=a, end_beat=b, color=colour,
                           why=why[k] if why else ""))
    if out:
        out[-1].end_beat = max(out[-1].end_beat, end_beat)
    return out
