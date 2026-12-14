"""The words of a MIDI song, on the notes of its tune.

Three places the words can come from, tried in order:

1. **The file's own lyrics.** A karaoke file carries a syllable per tune note, as lyric events or (Soft
   Karaoke ``.kar``) as text events. They are often on a track of their own, or on an instrument track,
   so they are read for the whole song (:func:`song_words`) and put on the *Lead* -- the row the import
   sings the tune with -- by start time.
2. **Another version of the same song** that has them: its tune, with its words on, is lined up note by
   note with this file's tune (:func:`borrow`) -- by pitch, in whatever key either is in -- and each word
   goes to the note it lined up with. A song sung more than once through (verse, chorus, verse) is lined
   up again for every pass.
3. **A carol in the built-in library** with the same title (public-domain words), the same way.

Syllables follow the score convention: a word sung over several notes has a hyphen on every syllable but
its last ("Si-", "lent").
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.model import Note

#: Karaoke header lines (@T title, @K, @L language, @I info, @V version).
_HEADER = re.compile(r"^@[A-Z]")
#: A chord symbol: some files spell the chords out as "lyrics" (Am, G, F#m7, C/E).
_CHORD = re.compile(r"^[A-G][#b]?(m|maj|min|dim|aug|sus|add|M)?\d*(sus\d|add\d|[#b]\d+)*(/[A-G][#b]?)?$")
#: A syllable lands on a tune note starting this close to it (beats).
NEAR = 0.35
#: Fewer syllables than this is a title or a credit, not the words of a song.
MIN_SYLLABLES = 20


@dataclass
class Token:
    beat: float
    text: str
    starts_word: bool
    ends_word: bool


def _tokens(events: list[tuple[float, str]], karaoke: bool) -> list[Token]:
    out: list[Token] = []
    for beat, raw in events:
        text = str(raw)
        if karaoke and _HEADER.match(text):
            continue
        start = bool(re.match(r"^[\s/\\]", text))
        end = bool(re.search(r"[\s/\\]$", text))
        core = text.strip(" \t\r\n/\\")
        if "\n" in core or "\r" in core:         # "6\nYou": a harmonica tab number, then the word
            core = re.split(r"[\r\n]+", core)[-1].strip()
        core = core.replace("/", " ").replace("\\", " ").strip()
        if not re.search(r"[^\W\d_]", core):     # no letters: a tab number, a dash, punctuation
            core = ""
        if not core:
            if out and (start or end):
                out[-1].ends_word = True
            continue
        out.append(Token(beat, core, start, end))
    return out


def _wordy(tokens: list[Token]) -> bool:
    if len(tokens) < MIN_SYLLABLES:
        return False
    words = sum(1 for t in tokens if re.search(r"[^\W\d_]", t.text) and not _CHORD.match(t.text))
    return words >= 0.7 * len(tokens)


def syllables(tokens: list[Token]) -> list[tuple[float, str]]:
    """(beat, syllable) with the score's hyphens: a syllable whose word goes on gets a trailing "-".

    A new word starts where the event has a space, slash or line break before it, or the event before
    has one after it. A file that marks no word edges at all sends one word per event."""
    spaced = sum(1 for t in tokens if t.starts_word or t.ends_word) >= 0.1 * len(tokens)
    out: list[tuple[float, str]] = []
    for i, t in enumerate(tokens):
        text = t.text.lstrip("-") or t.text     # "red", "-nosed": the hyphen goes on the first syllable
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if text.endswith("-"):
            out.append((t.beat, text))
            continue
        goes_on = (spaced and nxt is not None and not t.ends_word and not nxt.starts_word
                   and not re.search(r"[.,;:!?)\"]$", text))
        out.append((t.beat, text + "-" if goes_on else text))
    return out


def song_words(tracks_events: list[tuple[list[tuple[float, str]], list[tuple[float, str]]]]) -> list[tuple[float, str]]:
    """The song's syllables from each track's (lyric events, text events): the track with the most real
    words in lyric events, else in karaoke text events. Empty when the file has no words."""
    for kind in (0, 1):
        best: list[Token] = []
        for evs in tracks_events:
            toks = _tokens(evs[kind], karaoke=kind == 1)
            if _wordy(toks) and len(toks) > len(best):
                best = toks
        if best:
            return syllables(best)
    return []


# --------------------------------------------------------------------------------------------- on the tune
def attach(notes: list[Note], words: list[tuple[float, str]], near: float = NEAR) -> int:
    """Put each syllable on the tune note starting nearest it (one syllable a note). Returns how many
    landed. ``notes`` must be sorted by start."""
    starts = [n.start_beat for n in notes]
    taken = [False] * len(notes)
    landed = 0
    for beat, text in words:
        i = bisect.bisect_left(starts, beat - near)
        best = None
        while i < len(starts) and starts[i] <= beat + near:
            if not taken[i] and (best is None or abs(starts[i] - beat) < abs(starts[best] - beat)):
                best = i
            i += 1
        if best is not None:
            notes[best].lyric = text
            taken[best] = True
            landed += 1
    return landed


def _pc_profile(notes: list[Note]) -> np.ndarray:
    h = np.zeros(12)
    for n in notes:
        h[n.pitch % 12] += max(0.05, n.end_beat - n.start_beat)
    return h / (np.linalg.norm(h) or 1.0)


def _local_align(a: np.ndarray, b: np.ndarray, match: float = 2.0, miss: float = -1.5, gap: float = 1.0):
    """Smith-Waterman between two pitch-class sequences: (score, [(i, j)] aligned pairs). Row by row with
    numpy: the in-row gap run is a running max (prefix max of H + gap*j, minus gap*j)."""
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), dtype=np.float32)
    idx = np.arange(m + 1, dtype=np.float32) * gap
    for i in range(1, n + 1):
        s = np.where(b == a[i - 1], match, miss).astype(np.float32)
        row = np.zeros(m + 1, dtype=np.float32)
        row[1:] = np.maximum(H[i - 1, :-1] + s, H[i - 1, 1:] - gap)
        row = np.maximum(row, 0)
        row = np.maximum.accumulate(row + idx) - idx
        row[0] = 0
        H[i] = row
    i, j = np.unravel_index(int(np.argmax(H)), H.shape)
    score = float(H[i, j])
    pairs = []
    while i > 0 and j > 0 and H[i, j] > 0:
        s = match if a[i - 1] == b[j - 1] else miss
        if abs(H[i, j] - (H[i - 1, j - 1] + s)) < 1e-4:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif abs(H[i, j] - (H[i - 1, j] - gap)) < 1e-4:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return score, pairs


def borrow(target: list[Note], donor: list[Note], *, min_score: float = 24.0) -> int:
    """Copy the words on ``donor`` (another version's tune) onto ``target`` (this file's tune), lined up by
    pitch in whatever key each is in. Every pass of the tune through the target is lined up on its own.
    Returns how many syllables were placed. Only notes without a syllable are written."""
    if not target or not donor or not any(n.lyric for n in donor):
        return 0
    dp = np.array([n.pitch % 12 for n in donor])
    tp_raw = np.array([n.pitch for n in target])
    prof_t, prof_d = _pc_profile(target), _pc_profile(donor)
    shifts = sorted(range(12), key=lambda k: -float(np.dot(np.roll(prof_d, k), prof_t)))[:2]
    best_shift, best_score = shifts[0], -1.0
    for k in shifts:              # the key that lines up best over the whole song
        score, _ = _local_align((dp + k) % 12, tp_raw % 12)
        if score > best_score:
            best_shift, best_score = k, score
    a = (dp + best_shift) % 12
    tp = tp_raw % 12
    placed = 0
    first = None
    todo = [(0, len(target))]
    while todo:
        lo, hi = todo.pop()
        if hi - lo < 8:
            continue
        score, pairs = _local_align(a, tp[lo:hi])
        if score < max(min_score, 0.35 * (first or 0)) or not pairs:
            continue
        first = first or score
        for i, j in pairs:
            note = target[lo + j]
            if donor[i].lyric and not note.lyric:
                note.lyric = donor[i].lyric
                placed += 1
        j0, j1 = lo + pairs[0][1], lo + pairs[-1][1] + 1
        todo += [(lo, j0), (j1, hi)]
    return placed


# ------------------------------------------------------------------------------------------- donors
@lru_cache(maxsize=32)
def _donor_tune(path: str, mtime: float) -> tuple[Note, ...]:
    """A file's tune with its own words on: the Lead a band import sings, or a score's top part."""
    from . import band, grouping
    from .importer import load_midi
    from ..core.model import PartRole

    imported = load_midi(path)
    if not imported.words:
        return ()
    rows = grouping.propose(imported)
    lead = next((r for r in rows if r.role == PartRole.LEAD), None) or next(
        (r for r in rows if r.include), None)
    if lead is None:
        return ()
    notes = grouping.plan_notes(imported, lead).notes
    for n in notes:
        n.lyric = ""
    notes.sort(key=lambda n: n.start_beat)
    attach(notes, imported.words)
    return tuple(notes)


def donor_tune(path: str | Path) -> list[Note]:
    p = Path(path)
    try:
        return [Note(n.start_beat, n.end_beat, n.pitch, n.velocity, lyric=n.lyric)
                for n in _donor_tune(str(p), p.stat().st_mtime)]
    except Exception:  # noqa: BLE001 - an unreadable donor is just not a donor
        return []


def _key(s: str) -> str:
    return re.sub(r"[^a-z]+", "", (s or "").lower())


def donors_for(path: str | Path, limit: int = 3) -> list[Path]:
    """Files that could lend this one their words: other versions of the same song in the MIDI collection
    that have lyrics (best first), then a built-in library carol of the same name."""
    from ..core import library, midi_collection

    path = Path(path)
    out: list[Path] = []
    song = ""
    try:
        data = midi_collection.load_index()
        me = data["entries"].get(str(path))
        if me:
            song = me.get("song") or me.get("title", "")
            root = me.get("root", "")
            versions = [(k, e) for k, e in data["entries"].items()
                        if k != str(path) and e.get("root") == root and e.get("words", 0) >= MIN_SYLLABLES
                        and midi_collection.group_key(e.get("song") or e.get("title", "")) ==
                        midi_collection.group_key(song)]
            versions.sort(key=lambda kv: -kv[1].get("quality", 0))
            out += [Path(k) for k, _ in versions[:limit]]
    except Exception:  # noqa: BLE001
        pass
    song = song or path.parent.name
    want = _key(song)
    if want:
        try:
            for piece in library.load():
                key = _key(piece.title)
                if key and (key == want or (len(want) > 8 and (want in key or key in want))):
                    out.append(piece.midi_path)
                    break
        except Exception:  # noqa: BLE001
            pass
    return out


def fill_lead(imported, notes: list[Note]) -> str:
    """Put words on a band song's Lead ``notes`` (sorted). Returns where they came from ("" when none)."""
    if not notes:
        return ""
    if imported.words:
        for n in notes:
            n.lyric = ""
        if attach(notes, imported.words) >= 0.4 * len(imported.words):
            return "the file's lyrics"
        for n in notes:
            n.lyric = ""
    if not imported.path:
        return ""
    for donor in donors_for(imported.path):
        if Path(donor) == Path(imported.path):
            continue
        tune = donor_tune(donor)
        if borrow(notes, tune) >= max(MIN_SYLLABLES, 0.3 * sum(1 for n in tune if n.lyric)):
            return f"words from {Path(donor).stem}"
        for n in notes:
            n.lyric = ""
    return ""
