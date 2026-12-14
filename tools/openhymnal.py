"""Read an Open Hymnal Project hymn (openhymnal.org, ABC Plus) into a MIDI file with a track per voice, the
words of one verse on the voice they are printed under. Used by tools/build_library.py.

The hymnal's files are four voices on two staves (S1V1 S1V2 | S2V1 S2V2: soprano, alto, tenor, bass), written
line by line as "[V: S1V1] notes |..." with each verse's words on "w:" lines under the voice they belong to.
Only what the hymnal uses is read: notes, rests (z, x), lengths, ties, slurs, accidentals (to the end of the
bar), key and metre (also inline), tuplets, broken rhythm, chords inside one voice (the voice's own note is
kept: the top one in an upper voice, the bottom one in a lower voice, so every voice stays one sung line),
grace notes and decorations (skipped). A file with repeats or voice overlays ("&") is refused: the hymnal's
own MIDI is the check, and nothing is guessed.

Words follow ABC 2.1 section 5.1: syllables in order on the voice's notes (rests skipped), "-" between the
syllables of a word, "_" holds the syllable over another note, "*" skips a note, "~" joins words under one
note, "|" moves to the next bar. A note tied into from the one before takes a syllable like any other (the
hymnal writes "*" there). A syllable that continues its word ends in "-" (the app's convention).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction as F

import mido

BASE = {"C": 60, "D": 62, "E": 64, "F": 65, "G": 67, "A": 69, "B": 71}
SHARPS = "FCGDAEB"
#: Sharps (+) or flats (-) of each major key; modes are counted from their major relative.
MAJOR = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
         "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7}
MODE_SHIFT = {"maj": 0, "ion": 0, "min": -3, "m": -3, "aeo": -3, "dor": -2, "phr": -4, "lyd": 1,
              "mix": -1, "loc": -5}
#: Tuplet (p): p notes in the time of q.
TUPLET_Q = {2: 3, 3: 2, 4: 3, 5: 2, 6: 2, 7: 2, 8: 3, 9: 2}


class AbcError(ValueError):
    pass


def key_signature(spec: str) -> dict[str, int]:
    """K: field -> {letter: +1/-1} (e.g. "Bb" -> B and E flat)."""
    spec = spec.split("%")[0].strip()
    spec = re.split(r"\s+(clef|middle|transpose|octave)=", spec)[0].strip()
    if not spec or spec.lower() in ("none", "hp"):
        return {}
    m = re.match(r"([A-G])([#b]?)\s*([A-Za-z]*)", spec)
    if not m:
        raise AbcError(f"key {spec!r}")
    tonic = m.group(1) + m.group(2)
    mode = m.group(3).lower()[:3] or "maj"
    if mode.startswith("m") and mode not in ("maj", "mix"):
        mode = "min"
    if tonic not in MAJOR and mode == "maj":
        raise AbcError(f"key {spec!r}")
    # the tonic's position on the circle of fifths, shifted by the mode
    fifths = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7, "G#": 8, "D#": 9, "A#": 10,
              "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7, "Fb": -8}
    if tonic not in fifths:
        raise AbcError(f"key {spec!r}")
    n = fifths[tonic] + MODE_SHIFT.get(mode, 0)
    out: dict[str, int] = {}
    if n > 0:
        for letter in SHARPS[:n]:
            out[letter] = 1
    elif n < 0:
        for letter in reversed(SHARPS[n:] if n > -7 else SHARPS):
            out[letter] = -1
    return out


def time_signature(spec: str) -> tuple[int, int]:
    """M: field -> (numerator, denominator) as written ("C" = 4/4, "C|" = 2/2; free metre counts as 4/4)."""
    spec = spec.split("%")[0].strip()
    if spec == "C|":
        return 2, 2
    m = re.match(r"(\d+)\s*/\s*(\d+)", spec)
    return (int(m.group(1)), int(m.group(2))) if m else (4, 4)


def meter(spec: str) -> F:
    """A bar's length in whole notes."""
    num, den = time_signature(spec)
    return F(num, den)


@dataclass
class Note:
    start: F                  # in whole notes from the start
    dur: F
    pitch: int | None         # None: a rest
    bar: int
    line: int                 # the source line (of this voice) it is written on
    tie_in: bool = False      # continues the previous note (tied into)
    tie_out: bool = False
    chord: list[int] = field(default_factory=list)   # every pitch written (a chord within the voice)
    syllable: str = ""


@dataclass
class Hymn:
    title: str
    fields: dict
    meter: F
    unit: F
    tempo_qpm: float
    voices: dict[str, list[Note]]
    order: list[str]
    words: dict[str, dict[int, list[str]]]     # voice -> source line -> every verse's w: text on that line
    barlines: dict[str, set] = field(default_factory=dict)   # voice -> the times its bar lines fall at


_LEN = re.compile(r"(\d*)(/*)(\d*)")


def _length(text: str, i: int) -> tuple[F, int]:
    m = _LEN.match(text, i)
    num, slashes, den = m.group(1), m.group(2), m.group(3)
    n = F(int(num)) if num else F(1)
    if slashes:
        d = int(den) if den else 2 ** len(slashes)
        n /= d
    return n, m.end()


def parse(text: str) -> Hymn:
    fields: dict[str, list[str]] = {}
    lines = text.splitlines()
    body_start = None
    for i, line in enumerate(lines):
        m = re.match(r"^([A-Za-z]):\s?(.*)$", line)
        if m and not line.startswith("[") and m.group(1) not in "wW":
            fields.setdefault(m.group(1), []).append(m.group(2).strip())
            if m.group(1) == "K":
                body_start = i + 1
                break
    if body_start is None:
        raise AbcError("no K: field")
    if any("&" in re.sub(r'"[^"]*"', "", l) for l in lines[body_start:] if l.startswith("[V:")):
        raise AbcError("voice overlay (&)")
    unit = F(1, 8)
    if "L" in fields:
        a, b = fields["L"][0].split("%")[0].strip().split("/")
        unit = F(int(a), int(b))
    met = meter(fields.get("M", ["C"])[0])
    key = key_signature(fields["K"][-1])
    order = [re.split(r"\s", v.strip())[0] for v in fields.get("V", [])]
    voices: dict[str, list[Note]] = {v: [] for v in order}
    state = {v: dict(t=F(0), bar=0, key=dict(key), unit=unit, meter=met, line=0, barlines=set()) for v in order}
    words: dict[str, dict[int, list[str]]] = {v: {} for v in order}
    tempo = 100.0
    current = None
    for raw in lines[body_start:]:
        line = raw.split("%")[0] if not raw.startswith("w:") else raw
        if not line.strip():
            continue
        if line.startswith("w:"):
            if current is not None:
                words[current].setdefault(state[current]["line"] - 1, []).append(line[2:].strip())
            continue
        if re.match(r"^[A-Za-z]:", line) or line.startswith("%"):
            continue
        m = re.match(r"^\[V:\s*([^\]\s]+)\s*\]", line)
        if not m:
            continue
        current = m.group(1)
        if current not in voices:
            raise AbcError(f"undeclared voice {current}")
        music = line[m.end():]
        q = re.search(r"\[Q:\s*([^\]]*)\]", music)
        if q:
            tempo = _tempo(q.group(1)) or tempo
        _read_line(music, voices[current], state[current])
        state[current]["line"] += 1
    title = fields.get("T", ["Untitled"])[0]
    return Hymn(title, fields, met, unit, tempo, voices, order, words,
                {v: state[v]["barlines"] for v in order})


def _tempo(spec: str) -> float | None:
    spec = spec.strip().strip('"')
    m = re.search(r"(\d+)/(\d+)\s*=\s*(\d+)", spec)
    if m:
        return float(m.group(3)) * F(int(m.group(1)), int(m.group(2))) * 4
    m = re.match(r"(\d+)$", spec)
    return float(m.group(1)) if m else None


def _read_line(music: str, out: list[Note], st: dict) -> None:
    i, n = 0, len(music)
    bar_acc: dict[tuple[str, int], int] = {}
    tuplet_left, tuplet_ratio = 0, F(1)
    broken: F | None = None
    while i < n:
        c = music[i]
        if c in " \t`y).'":           # "'" here is a stray octave mark before a note: players ignore it
            i += 1
        elif c == '"':
            i = music.index('"', i + 1) + 1
        elif c in "!+":
            j = music.find(c, i + 1)
            if j < 0:
                raise AbcError("unclosed decoration")
            i = j + 1
        elif c == "{":
            i = music.index("}", i) + 1                   # grace notes: not sung
        elif c == "(":
            m = re.match(r"\((\d)(?::(\d*))?(?::(\d*))?", music[i:])
            if m:
                p = int(m.group(1))
                qn = int(m.group(2)) if m.group(2) else TUPLET_Q.get(p, 2)
                tuplet_left = int(m.group(3)) if m.group(3) else p
                tuplet_ratio = F(qn, p)
                i += m.end()
            else:
                i += 1                                     # a slur
        elif c == "[" and re.match(r"\[[A-Za-z]:", music[i:]):
            j = music.index("]", i)
            kind, val = music[i + 1], music[i + 3:j]
            if kind == "K":
                st["key"] = key_signature(val)
            elif kind == "M":
                st["meter"] = meter(val)
            elif kind == "L":
                a, b = val.strip().split("/")
                st["unit"] = F(int(a), int(b))
            i = j + 1
        elif c in "|:[" or (c == "]" and False):
            m = re.match(r"(:*\|+\]?|\[\||:+|\[\d|\|\d)", music[i:])
            if not m:
                if c == "[":
                    i = _chord(music, i, out, st, bar_acc, (tuplet_left, tuplet_ratio), broken)
                    if tuplet_left:
                        tuplet_left -= 1
                    broken = None
                    continue
                raise AbcError(f"bar line at {music[i:i + 8]!r}")
            tok = m.group(0)
            if ":" in tok or re.search(r"\d", tok):
                raise AbcError("repeats")
            i += m.end()
            bar_acc.clear()
            st["bar"] += 1
            st["barlines"].add(st["t"])
        elif c in "<>":
            m = re.match(r"[<>]+", music[i:])
            k = len(m.group(0))
            if not out:
                raise AbcError("broken rhythm at the start")
            prev = out[-1]
            factor = 1 - F(1, 2 ** k)
            change = prev.dur * factor
            if c == ">":
                prev.dur += change
                st["t"] += change
                broken = F(1, 2 ** k)
            else:
                prev.dur -= change
                st["t"] -= change
                broken = 2 - F(1, 2 ** k)
            i += k
        elif c == "-":
            if out:
                out[-1].tie_out = True
            i += 1
        elif c in "^_=ABCDEFGabcdefgzxZ":
            i = _note(music, i, out, st, bar_acc, (tuplet_left, tuplet_ratio), broken)
            if tuplet_left:
                tuplet_left -= 1
            broken = None
        elif c == "\\":
            i += 1
        else:
            raise AbcError(f"unexpected {c!r} in {music[max(0, i - 10):i + 10]!r}")


def _pitch(music: str, i: int, st: dict, bar_acc: dict) -> tuple[int, int]:
    m = re.match(r"(\^\^|\^|__|_|=)?([A-Ga-g])([,']*)", music[i:])
    if not m:
        raise AbcError(f"note at {music[i:i + 6]!r}")
    acc, letter, octs = m.groups()
    p = BASE[letter.upper()] + (12 if letter.islower() else 0) + 12 * octs.count("'") - 12 * octs.count(",")
    slot = (letter.upper(), p // 12)
    if acc:
        bar_acc[slot] = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}[acc]
    shift = bar_acc.get(slot, st["key"].get(letter.upper(), 0))
    return p + shift, i + m.end()


def _place(out: list[Note], st: dict, pitches: list[int] | None, length: F, tup, broken) -> None:
    left, ratio = tup
    dur = length * st["unit"]
    if left:
        dur *= ratio
    if broken is not None:
        dur *= broken
    tie_in = bool(out) and out[-1].tie_out and pitches is not None and out[-1].pitch in (pitches or [])
    note = Note(st["t"], dur, None if pitches is None else pitches[0], st["bar"], st["line"], tie_in=tie_in,
                chord=list(pitches or []))
    out.append(note)
    st["t"] += dur


def _note(music, i, out, st, bar_acc, tup, broken) -> int:
    c = music[i]
    if c in "zxZ":
        length, j = _length(music, i + 1)
        if c == "Z":
            _place(out, st, None, F(1), (0, F(1)), None)
            out[-1].dur = st["meter"] * length
            st["t"] = out[-1].start + out[-1].dur
            return j
        _place(out, st, None, length, tup, broken)
        return j
    p, j = _pitch(music, i, st, bar_acc)
    length, j = _length(music, j)
    _place(out, st, [p], length, tup, broken)
    return j


def _chord(music, i, out, st, bar_acc, tup, broken) -> int:
    j = music.index("]", i)
    inner = music[i + 1:j]
    pitches, k, first_len = [], 0, None
    while k < len(inner):
        if inner[k] in " \t":
            k += 1
            continue
        p, k2 = _pitch(inner, k, st, bar_acc)
        ln, k = _length(inner, k2)
        first_len = first_len or ln
        if k < len(inner) and inner[k] == "-":
            k += 1
        pitches.append(p)
    outer, j2 = _length(music, j + 1)
    _place(out, st, sorted(pitches, reverse=True), (first_len or F(1)) * outer, tup, broken)
    if j2 < len(music) and music[j2] == "-":
        out[-1].tie_out = True
        j2 += 1
    return j2


# ----------------------------------------------------------------------------------------------- the words
def syllables(text: str) -> list[tuple[str, str]]:
    """A w: line -> [(kind, text)]: kind "syl" (a syllable on the next note; text ends in "-" when the word
    goes on), "hold" (the last syllable held over the next note), "skip" (a note without words), "bar"."""
    text = text.replace("\\-", "\x00")
    out: list[tuple[str, str]] = []
    buf = ""
    i = 0

    def flush(cont: bool = False) -> None:
        nonlocal buf
        if buf:
            s = buf.replace("~", " ").replace("\x00", "-").strip()
            out.append(("syl", s + ("-" if cont else "")))
            buf = ""

    prev = " "
    while i < len(text):
        c = text[i]
        if c == " " or c == "\t":
            flush()
        elif c == "-":
            if buf:
                flush(cont=True)
            elif prev in " -":
                out.append(("skip", "-"))
        elif c == "_":
            flush()
            out.append(("hold", ""))
        elif c == "*":
            flush()
            out.append(("skip", ""))
        elif c == "|":
            flush()
            out.append(("bar", ""))
        else:
            buf += c
        prev = c
        i += 1
    flush()
    # "1. Si-": the verse number is not sung
    if out and out[0][0] == "syl":
        out[0] = ("syl", re.sub(r"^\d+\.\s*", "", out[0][1]))
        if not out[0][1]:
            out.pop(0)
    return out


def place_words(hymn: Hymn, verse: int = 0, skip_ties: bool = False) -> dict[str, int]:
    """Put verse ``verse``'s syllables on the notes of the voices they are printed under. Returns, per voice,
    how many syllables found no note (0 when the words fit)."""
    left: dict[str, int] = {}
    for v, by_line in hymn.words.items():
        notes = hymn.voices[v]
        left[v] = 0
        for line, verses in by_line.items():
            if verse >= len(verses):
                continue
            targets = [n for n in notes if n.line == line and n.pitch is not None and not (skip_ties and n.tie_in)]
            k = 0
            for kind, s in syllables(verses[verse]):
                if kind == "bar":
                    if 0 < k < len(targets):
                        b = targets[k - 1].bar
                        while k < len(targets) and targets[k].bar == b:
                            k += 1
                    continue
                if k >= len(targets):
                    left[v] += 1
                    continue
                if kind == "syl":
                    targets[k].syllable = s
                k += 1
    return left


def to_midi(hymn: Hymn, path, keep_chords: bool = False, upper: set[str] | None = None) -> None:
    """One track per voice (in the file's order), tied notes joined, each voice one line (a chord keeps the
    voice's own note: the top in an upper voice, the bottom otherwise) unless ``keep_chords``."""
    tpb = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    cond = mido.MidiTrack()
    num, den = time_signature(hymn.fields.get("M", ["C"])[0])
    cond.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, time=0))
    cond.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(hymn.tempo_qpm), time=0))
    mid.tracks.append(cond)
    upper = upper if upper is not None else {v for i, v in enumerate(hymn.order) if i % 2 == 0}
    for ch, v in enumerate(hymn.order):
        events = []
        notes = hymn.voices[v]
        k = 0
        while k < len(notes):
            n = notes[k]
            if n.pitch is None:
                k += 1
                continue
            end = n.start + n.dur
            j = k
            while notes[j].tie_out and j + 1 < len(notes) and notes[j + 1].tie_in:
                j += 1
                end = notes[j].start + notes[j].dur
            pitches = n.chord if keep_chords else [max(n.chord) if v in upper else min(n.chord)]
            a, b = round(n.start * 4 * tpb), round(end * 4 * tpb)
            for p in pitches:
                events.append((a, 2, mido.Message("note_on", channel=ch, note=p, velocity=80)))
                events.append((b, 0, mido.Message("note_off", channel=ch, note=p, velocity=0)))
            if n.syllable:
                events.append((a, 1, mido.MetaMessage("lyrics", text=n.syllable)))
            k = j + 1
        t = mido.MidiTrack()
        t.append(mido.MetaMessage("track_name", name=v, time=0))
        last = 0
        for tick, _o, msg in sorted(events, key=lambda e: (e[0], e[1])):
            t.append(msg.copy(time=tick - last))
            last = tick
        mid.tracks.append(t)
    mid.save(str(path))


def pickup_beats(hymn: Hymn) -> float:
    """The first bar's length in quarter-note beats when it is shorter than the metre (0 without a pickup)."""
    first = hymn.order[0]
    bar0 = [n for n in hymn.voices[first] if n.bar == 0]
    if not bar0:
        return 0.0
    length = sum((n.dur for n in bar0), F(0))
    return float(length * 4) if length < hymn.meter else 0.0


def onset_chords(path, per_voice: bool = False):
    """A MIDI file as the pitches starting together, in order (timing left out) -- or, ``per_voice``, a list
    of those for each track that has notes."""
    m = mido.MidiFile(str(path))
    lines = []
    for t in m.tracks:
        starts: dict[int, set[int]] = {}
        tick = 0
        for x in t:
            tick += x.time
            if x.type == "note_on" and x.velocity > 0:
                starts.setdefault(tick, set()).add(x.note)
        if starts:
            lines.append(starts)
    if per_voice:
        return [[tuple(sorted(s[k])) for k in sorted(s)] for s in lines]
    every: dict[int, set[int]] = {}
    for s in lines:
        for k, ps in s.items():
            every.setdefault(k, set()).update(ps)
    return [tuple(sorted(every[k])) for k in sorted(every)]


def voices_found_in(ours: list[list[tuple[int, ...]]], reference: list[list[tuple[int, ...]]]) -> float:
    """:func:`found_in` voice by voice (the hymnal's MIDI has a track per voice, and starts a voice a little
    late here and there, which would split a chord): the share of all our notes found, in order, in the same
    voice. With a different number of voices, the voices together."""
    if len(ours) != len(reference):
        merge = lambda lines: [c for line in lines for c in line]  # noqa: E731
        return found_in(merge(ours), merge(reference))
    total = sum(len(v) for v in ours)
    found = sum(found_in(o, r) * len(o) for o, r in zip(ours, reference))
    return found / total if total else 0.0


def found_in(ours: list[tuple[int, ...]], reference: list[tuple[int, ...]]) -> float:
    """The share of our chords (in order) that the reference plays in the same order. The hymnal's own MIDI
    plays an introduction and then every verse, and holds a fermata longer, so one verse is looked for in it
    by order, not by time (the rhythm is checked bar by bar instead: :func:`rhythm_problems`)."""
    import difflib
    if not ours:
        return 0.0
    best, n = 0, len(ours)
    for start in range(0, max(1, len(reference) - n + 1), max(1, n // 4)):
        sm = difflib.SequenceMatcher(None, ours, reference[start:start + 2 * n], autojunk=False)
        best = max(best, sum(b.size for b in sm.get_matching_blocks()))
    return best / n


def rhythm_problems(hymn: Hymn) -> list[str]:
    """The voices agree in time: they end together, and their bar lines fall at the same moments, though a
    voice may leave some out. (Chant-like hymns are barred freely, so a bar is not held to the metre; a
    misread length moves every later bar line of its voice, so both voices then have bar lines the other
    lacks.)"""
    out = []
    ends = {}
    for v in hymn.order:
        notes = hymn.voices[v]
        if not any(n.pitch is not None for n in notes):
            out.append(f"{v} is empty")
        ends[v] = (notes[-1].start + notes[-1].dur) if notes else F(0)
    if len(set(ends.values())) > 1:
        out.append("the voices end apart: " + ", ".join(f"{v} {float(e * 4):g}" for v, e in ends.items()))
    end = max(ends.values(), default=F(0))
    top = {t for t in hymn.barlines.get(hymn.order[0], set()) if t < end}
    for v in hymn.order[1:]:
        own = {t for t in hymn.barlines.get(v, set()) if t < end}
        if own - top and top - own:
            out.append(f"{v}'s bar lines fall elsewhere than {hymn.order[0]}'s")
    return out