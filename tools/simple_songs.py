"""Build library/ (File > Song library): a short list of very simple songs, each in plain four-part harmony
(Soprano, Alto, Tenor, Bass), to open and start singing harmony with.

    .venv\\Scripts\\python.exe tools\\simple_songs.py

Two kinds of piece:

* SONGS below: well-known public-domain tunes (Happy Birthday, Twinkle Twinkle, Jingle Bells, Deck the
  Halls...) arranged here. Each is written as its melody (the soprano; as note names or as ABC), its words
  and its chords; the alto, tenor and bass are
  worked out from the chords by a small voice-leading search (``voice``): every voice sings the same words at
  the same time as the tune, moves as little as it can, stays in its range, and avoids parallel fifths and
  octaves. "Row, Row, Row Your Boat" is a round instead: the four voices sing the same tune, two bars apart.
* KEEP: the classic carols and hymns already in the library, in plain four-part settings from the Open
  Hymnal Project and the Mutopia Project (public domain), verse 1 and refrain only. They stay as they are:
  their manifest entries are carried over from the current manifest.json (a piece of the old library is
  brought back with `git show 6e5c397:library/pieces/<id>/...` and its entry from that commit's manifest).

Everything else in library/pieces/ is not listed, and should be deleted (the script says which).
The arrangements made here are released into the public domain, like the tunes.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import mido

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "library"
TPB = 480
VOICES = ("Soprano", "Alto", "Tenor", "Bass")
#: Comfortable ranges (MIDI notes) and where each voice likes to sit.
RANGE = {"Alto": (55, 72), "Tenor": (48, 67), "Bass": (40, 62)}
CENTRE = {"Alto": 63, "Tenor": 56, "Bass": 48}
HOME = "https://github.com/bruhautomation/acapella-studio"

#: The carols and hymns kept from the old library, easiest first, with the level shown in the window.
KEEP = {
    "oh-silent-night-stille-nacht": "Easy",
    "oh-amazing-grace-new-britain": "Easy",
    "good-king-wenceslas": "Easy",
    "oh-o-come-all-ye-faithful-adeste-fideles-portugese-hymn": "Easy",
    "oh-the-first-noel-the-first-noel": "Easy",
    "oh-o-little-town-of-bethlehem-st-louis": "Easy",
    "oh-joy-to-the-world-antioch": "Medium",
    "oh-hark-the-herald-angels-sing-mendelssohn": "Medium",
    "oh-god-rest-ye-merry-gentlemen-god-rest-ye-merry-gentlemen": "Medium",
    "oh-what-child-is-this-greensleeves": "Medium",
    "oh-it-came-upon-a-midnight-clear-carol": "Medium",
    "oh-angels-we-have-heard-on-high-gloria": "Medium",
}

#: The metronome for the kept pieces, in quarter notes a minute (the app's beat), where the edition's own
#: tempo is too slow or too fast to sing along to. Written into their parts.mid.
KEEP_TEMPO = {
    "oh-silent-night-stille-nacht": 72,             # 3/4
    "oh-amazing-grace-new-britain": 84,             # 3/4
    "oh-o-come-all-ye-faithful-adeste-fideles-portugese-hymn": 104,
    "oh-joy-to-the-world-antioch": 100,             # 2/4
    "oh-god-rest-ye-merry-gentlemen-god-rest-ye-merry-gentlemen": 132,
    "oh-what-child-is-this-greensleeves": 96,       # 6/8: a dotted quarter at 64
    "oh-it-came-upon-a-midnight-clear-carol": 84,   # 6/8: a dotted quarter at 56
}


def set_tempo(path: Path, bpm: int) -> bool:
    """Make ``path`` play at one tempo, ``bpm`` quarter notes a minute. True if it changed."""
    midi = mido.MidiFile(str(path))
    want = mido.bpm2tempo(bpm)
    changed = False
    for track in midi.tracks:
        for i, msg in enumerate(track):
            if msg.type == "set_tempo" and msg.tempo != want:
                track[i] = msg.copy(tempo=want)
                changed = True
    if changed:
        midi.save(str(path))
    return changed



@dataclass
class Song:
    id: str
    title: str
    composer: str
    meter: tuple[int, int]
    tempo: int                    # quarter notes a minute
    pickup: float                 # beats before bar 1
    melody: str                   # "G4:0.75 G4:0.25 A4:1 ..." (written pitch; "r:1" a rest)
    words: str                    # one syllable a note: "Hap-py birth-day"; "_" holds the last one on
    chords: str = ""              # "C:1 G7:3 ..." in beats from the first note; "C/G" puts G in the bass
    transpose: int = 0            # semitones, to put the tune in a comfortable key
    style: str = "Carol"
    difficulty: str = "Easy"
    notes: str = ""
    round_every: float = 0.0      # a round: each voice comes in this many beats after the one above
    round_times: int = 2          # ...and sings the tune this many times
    round_octave: tuple[int, ...] = (0, 0, -12, -12)
    abc: str = ""                 # or the tune as ABC (L:1/8), chords in quotes; fills melody and chords
    key: str = "C"                # the ABC tune's key signature


#: Sharps and flats of the key signatures the ABC tunes use.
KEYS = {"C": {}, "G": {"F": 1}, "Em": {"F": 1}, "D": {"F": 1, "C": 1}, "A": {"F": 1, "C": 1, "G": 1},
        "F": {"B": -1}, "Dm": {"B": -1}, "Bb": {"B": -1, "E": -1}}


def from_abc(song: Song) -> None:
    """Read ``song.abc`` (one voice, L:1/8; no ties or tuplets) into ``melody`` and ``chords``."""
    tokens = re.findall(r"\"([^\"]+)\"|([_^=]?)([A-Ga-gz])([,']*)(\d*)(/?\d*)", song.abc)
    melody, changes, beat = [], [], 0.0
    for chord_name, acc, letter, octave, num, den in tokens:
        if chord_name:
            changes.append((beat, chord_name))
            continue
        length = 0.5 * (int(num) if num else 1)
        if den:
            length /= int(den[1:]) if den[1:] else 2
        if letter != "z":
            up = letter.upper()
            octv = 5 if letter.islower() else 4
            octv += octave.count("'") - octave.count(",")
            shift = {"^": 1, "_": -1, "=": 0}[acc] if acc else KEYS[song.key].get(up, 0)
            name = up + {1: "#", -1: "b", 0: ""}[shift] + str(octv)
            melody.append(f"{name}:{length:g}")
        else:
            melody.append(f"r:{length:g}")
        beat += length
    if not changes or changes[0][0] > 0:
        changes.insert(0, (0.0, changes[0][1] if changes else "C"))
    bounds = [b for b, _ in changes] + [beat]
    song.melody = " ".join(melody)
    song.chords = " ".join(f"{name}:{bounds[i + 1] - b:g}" for i, (b, name) in enumerate(changes)
                           if bounds[i + 1] > b)


NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def pitch(text: str) -> int:
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d)", text)
    if not m:
        raise ValueError(text)
    return 12 * (int(m.group(3)) + 1) + NAMES[m.group(1)] + {"#": 1, "b": -1, "": 0}[m.group(2)]


QUALITY = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "dim": (0, 3, 6),
           "6": (0, 4, 7, 9), "sus4": (0, 5, 7)}


def chord(symbol: str, transpose: int) -> tuple[int, list[int], int, int]:
    """"G7/B" -> (root pc, chord pcs, bass pc, third pc or -1)."""
    m = re.fullmatch(r"([A-G][#b]?)(m7|m|7|dim|6|sus4)?(?:/([A-G][#b]?))?", symbol)
    if not m:
        raise ValueError(symbol)
    root = (pitch(m.group(1) + "4") + transpose) % 12
    steps = QUALITY[m.group(2) or ""]
    pcs = [(root + s) % 12 for s in steps]
    bass = (pitch(m.group(3) + "4") + transpose) % 12 if m.group(3) else root
    third = pcs[1] if steps[1] in (3, 4) else -1
    return root, pcs, bass, third


def syllables(words: str) -> list[str]:
    out = []
    for word in words.split():
        parts = word.split("-")
        out += [p + "-" for p in parts[:-1]] + [parts[-1]]
    return out


@dataclass
class Note:
    start: float
    length: float
    pitch: int
    lyric: str = ""


@dataclass
class Segment:
    start: float
    end: float
    symbol: str
    root: int = 0
    pcs: list[int] = field(default_factory=list)
    bass: int = 0
    third: int = -1


def melody_notes(song: Song) -> list[Note]:
    if song.abc and not song.melody:
        from_abc(song)
    sylls = syllables(song.words)
    notes, beat, i = [], 0.0, 0
    for token in song.melody.split():
        name, length = token.split(":")
        length = float(length)
        if name != "r":
            if i >= len(sylls):
                raise ValueError(f"{song.id}: more notes than syllables at beat {beat}")
            lyric = sylls[i]
            i += 1
            notes.append(Note(beat, length, pitch(name) + song.transpose, "" if lyric == "_" else lyric))
        beat += length
    if i != len(sylls):
        raise ValueError(f"{song.id}: {len(sylls)} syllables for {i} notes")
    return notes


def segments(song: Song, end: float) -> list[Segment]:
    out, beat = [], 0.0
    for token in song.chords.split():
        symbol, length = token.split(":")
        seg = Segment(beat, beat + float(length), symbol)
        seg.root, seg.pcs, seg.bass, seg.third = chord(symbol, song.transpose)
        out.append(seg)
        beat += float(length)
    if abs(beat - end) > 1e-6:
        raise ValueError(f"{song.id}: chords last {beat} beats, the tune {end}")
    return out


def candidates(seg: Segment, top: int) -> list[tuple[int, int, int]]:
    """Every (alto, tenor, bass) of the chord under a soprano whose lowest note here is ``top``."""
    def tones(voice):
        lo, hi = RANGE[voice]
        return [p for p in range(lo, hi + 1) if p % 12 in seg.pcs]
    lo, hi = RANGE["Bass"]
    basses = [p for p in range(lo, hi + 1) if p % 12 == seg.bass]
    return [(a, t, b) for a, t, b in product(tones("Alto"), tones("Tenor"), basses)
            if b < t < a <= top and top - a <= 12 and a - t <= 12 and t - b <= 19]


def static_cost(seg: Segment, s: int, v: tuple[int, int, int]) -> float:
    a, t, b = v
    pcs = [s % 12, a % 12, t % 12, b % 12]
    cost = 0.0
    if seg.root not in pcs:
        cost += 40
    if seg.third >= 0 and seg.third not in pcs:
        cost += 40
    if len(seg.pcs) == 4 and seg.pcs[3] not in pcs:
        cost += 6
    if seg.third >= 0 and pcs.count(seg.third) > 1:
        cost += 8
    for voice, p in zip(("Alto", "Tenor", "Bass"), v):
        cost += 0.15 * abs(p - CENTRE[voice])
    return cost


def move_cost(prev: tuple[int, ...], cur: tuple[int, ...]) -> float:
    """prev/cur: (soprano, alto, tenor, bass) at the two chords."""
    cost = abs(cur[1] - prev[1]) + abs(cur[2] - prev[2]) + 0.4 * abs(cur[3] - prev[3])
    if abs(cur[3] - prev[3]) > 7:
        cost += 4
    for i in range(4):
        for j in range(i + 1, 4):
            before, after = (prev[i] - prev[j]) % 12, (cur[i] - cur[j]) % 12
            if before == after and after in (0, 7) and prev[i] != cur[i]:
                cost += 100                      # parallel octaves or fifths
    return cost


def voice(song: Song, melody: list[Note]) -> dict[str, list[Note]]:
    end = max(n.start + n.length for n in melody)
    segs = segments(song, end)
    sop_at = []
    for seg in segs:
        inside = [n for n in melody if n.start < seg.end - 1e-9 and n.start + n.length > seg.start + 1e-9]
        if not inside:
            raise ValueError(f"{song.id}: no tune under the chord at beat {seg.start}")
        sop_at.append((inside[0].pitch, min(n.pitch for n in inside)))
    # Viterbi over the chords
    layers = []
    for k, seg in enumerate(segs):
        s, top = sop_at[k]
        cands = candidates(seg, top)
        if not cands:
            raise ValueError(f"{song.id}: no voicing for {seg.symbol} at beat {seg.start}")
        layer = {}
        for v in cands:
            here = static_cost(seg, s, v)
            if not layers:
                layer[v] = (here, None)
                continue
            ps = sop_at[k - 1][0]
            best = min(((c + move_cost((ps, *pv), (s, *v)), pv) for pv, (c, _) in layers[-1].items()),
                       key=lambda e: e[0])
            layer[v] = (best[0] + here, best[1])
        layers.append(layer)
    v = min(layers[-1], key=lambda x: layers[-1][x][0])
    path = [v]
    for k in range(len(layers) - 1, 0, -1):
        v = layers[k][v][1]
        path.append(v)
    path.reverse()

    # Rhythm: the lower voices sing each syllable with the tune, hold through its melismas,
    # and change note where the chord changes.
    onsets = sorted({n.start for n in melody} | {s.start for s in segs})
    parts = {name: [] for name in VOICES[1:]}
    for i, beat in enumerate(onsets):
        nxt = onsets[i + 1] if i + 1 < len(onsets) else end
        note = next((n for n in melody if n.start <= beat + 1e-9 < n.start + n.length), None)
        if note is None:
            continue                                      # a rest in the tune: everyone rests
        stop = min(nxt, note.start + note.length)
        k = max(j for j, s in enumerate(segs) if s.start <= beat + 1e-9)
        lyric = note.lyric if abs(note.start - beat) < 1e-9 else ""
        for name, p in zip(VOICES[1:], path[k]):
            line = parts[name]
            if line and not lyric and line[-1].pitch == p and abs(line[-1].start + line[-1].length - beat) < 1e-9:
                line[-1].length += stop - beat           # same note held on through a melisma
            else:
                line.append(Note(beat, stop - beat, p, lyric))
    return {"Soprano": melody, **parts}


def round_parts(song: Song, melody: list[Note]) -> dict[str, list[Note]]:
    length = max(n.start + n.length for n in melody)
    parts = {}
    for i, name in enumerate(VOICES):
        line = []
        for time in range(song.round_times):
            offset = i * song.round_every + time * length
            line += [Note(n.start + offset, n.length, n.pitch + song.round_octave[i], n.lyric) for n in melody]
        parts[name] = line
    return parts


def write_midi(song: Song, parts: dict[str, list[Note]], dest: Path) -> None:
    bar = song.meter[0] * 4 / song.meter[1]
    pad = bar - song.pickup if song.pickup else 0.0
    out = mido.MidiFile(type=1, ticks_per_beat=TPB)
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("track_name", name="Conductor", time=0))
    conductor.append(mido.MetaMessage("time_signature", numerator=song.meter[0], denominator=song.meter[1],
                                      time=0))
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(song.tempo), time=0))
    out.tracks.append(conductor)
    for ch, name in enumerate(VOICES):
        events = []
        for n in parts[name]:
            on, off = round((n.start + pad) * TPB), round((n.start + n.length + pad) * TPB)
            if n.lyric:
                events.append((on, 1, mido.MetaMessage("lyrics", text=n.lyric)))
            events.append((on, 2, mido.Message("note_on", channel=ch, note=n.pitch, velocity=80)))
            events.append((off, 0, mido.Message("note_off", channel=ch, note=n.pitch, velocity=0)))
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=name, time=0))
        last = 0
        for tick, _order, msg in sorted(events, key=lambda e: (e[0], e[1])):
            track.append(msg.copy(time=tick - last))
            last = tick
        out.tracks.append(track)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(dest))


def check(song: Song, parts: dict[str, list[Note]]) -> list[str]:
    """Theory checks on the result: every voice sings in its range, one note at a time; the notes under each
    chord, on the beat, belong to it."""
    problems = []
    for name, line in parts.items():
        for a, b in zip(line, line[1:]):
            if b.start < a.start + a.length - 1e-9:
                problems.append(f"{name} overlaps at beat {b.start}")
    if not song.round_every:
        segs = segments(song, max(n.start + n.length for n in parts["Soprano"]))
        for n in parts["Soprano"]:
            seg = next(s for s in segs if s.start <= n.start + 1e-9 < s.end)
            if n.pitch % 12 not in seg.pcs and n.length >= 1 and abs(n.start % 1) < 1e-9:
                problems.append(f"tune {n.pitch} on {seg.symbol} at beat {n.start} (not a chord note)")
    return problems


SONGS = [
    Song("happy-birthday", "Happy Birthday to You", "Mildred J. Hill and Patty Hill (tune)", (3, 4), 120, 1,
         "G4:0.75 G4:0.25 "
         "A4:1 G4:1 C5:1  B4:2 G4:0.75 G4:0.25  A4:1 G4:1 D5:1  C5:2 G4:0.75 G4:0.25 "
         "G5:1 E5:1 C5:1  B4:1 A4:1 F5:0.75 F5:0.25  E5:1 C5:1 D5:1  C5:3",
         "Hap-py birth-day to you, Hap-py birth-day to you, Hap-py birth-day dear friend _ Hap-py "
         "birth-day to you!",
         "C:1  F/C:1 C:2  G7:3  Dm:1 G7:2  C:3  C:3  Em:1 F:2  C/G:2 G7:1  C:3",
         transpose=-2, style="Birthday",
         notes="The easiest place to start. Sing \"dear friend\" or put in a name."),
    Song("twinkle-twinkle", "Twinkle, Twinkle, Little Star", "Traditional (French tune, words Jane Taylor)",
         (4, 4), 100, 0,
         "C4:1 C4:1 G4:1 G4:1  A4:1 A4:1 G4:2  F4:1 F4:1 E4:1 E4:1  D4:1 D4:1 C4:2 "
         "G4:1 G4:1 F4:1 F4:1  E4:1 E4:1 D4:2  G4:1 G4:1 F4:1 F4:1  E4:1 E4:1 D4:2 "
         "C4:1 C4:1 G4:1 G4:1  A4:1 A4:1 G4:2  F4:1 F4:1 E4:1 E4:1  D4:1 D4:1 C4:2",
         "Twin-kle, twin-kle, lit-tle star, How I won-der what you are! Up a-bove the world so high, "
         "Like a dia-mond in the sky. Twin-kle, twin-kle, lit-tle star, How I won-der what you are!",
         "C:4  F:2 C:2  F:2 C:2  G7:2 C:2  C:2 G7:2  C:2 G:2  C:2 G7:2  C:2 G:2 "
         "C:4  F:2 C:2  F:2 C:2  G7:2 C:2",
         transpose=5, style="Nursery song",
         notes="Every voice moves with the tune, so everyone sings the words together."),
    Song("row-row-row-your-boat", "Row, Row, Row Your Boat (a round)", "Traditional", (6, 8), 100, 0,
         "C4:1.5 C4:1.5  C4:1 D4:0.5 E4:1.5  E4:1 D4:0.5 E4:1 F4:0.5  G4:3 "
         "C5:0.5 C5:0.5 C5:0.5 G4:0.5 G4:0.5 G4:0.5  E4:0.5 E4:0.5 E4:0.5 C4:0.5 C4:0.5 C4:0.5 "
         "G4:1 F4:0.5 E4:1 D4:0.5  C4:3",
         "Row, row, row your boat Gent-ly down the stream; Mer-ri-ly, mer-ri-ly, mer-ri-ly, mer-ri-ly, "
         "Life is but a dream.",
         style="Round", round_every=6.0, round_times=2,
         notes="A round: all four voices sing the same tune, each starting two bars after the one above "
               "(Soprano, then Alto, Tenor, Bass), twice through. Where they overlap, it is four-part harmony."),
    Song("jingle-bells", "Jingle Bells", "James Lord Pierpont", (4, 4), 120, 0,
         # verse
         "D4:1 B4:1 A4:1 G4:1  D4:3 D4:0.5 D4:0.5  D4:1 B4:1 A4:1 G4:1  E4:4 "
         "E4:1 C5:1 B4:1 A4:1  F#4:4  D5:1 D5:1 C5:1 A4:1  B4:4 "
         "D4:1 B4:1 A4:1 G4:1  D4:4  D4:1 B4:1 A4:1 G4:1  E4:3 E4:1 "
         "E4:1 C5:1 B4:1 A4:1  D5:1 D5:1 D5:1 D5:1  E5:1 D5:1 C5:1 A4:1  G4:4 "
         # chorus
         "B4:1 B4:1 B4:2  B4:1 B4:1 B4:2  B4:1 D5:1 G4:1.5 A4:0.5  B4:4 "
         "C5:1 C5:1 C5:1.5 C5:0.5  C5:1 B4:1 B4:1 B4:0.5 B4:0.5  B4:1 A4:1 A4:1 B4:1  A4:2 D5:2 "
         "B4:1 B4:1 B4:2  B4:1 B4:1 B4:2  B4:1 D5:1 G4:1.5 A4:0.5  B4:4 "
         "C5:1 C5:1 C5:1.5 C5:0.5  C5:1 B4:1 B4:1 B4:0.5 B4:0.5  D5:1 D5:1 C5:1 A4:1  G4:4",
         "Dash-ing through the snow In a one-horse o-pen sleigh, O'er the fields we go, Laugh-ing all the way; "
         "Bells on bob-tail ring, Mak-ing spir-its bright; What fun it is to ride and sing A sleigh-ing song "
         "to-night! "
         "Jin-gle bells, jin-gle bells, Jin-gle all the way! Oh, what fun it is to ride In a one-horse o-pen "
         "sleigh, hey! Jin-gle bells, jin-gle bells, Jin-gle all the way! Oh, what fun it is to ride In a "
         "one-horse o-pen sleigh!",
         "G:4 G:4 G:4 C:4  C:4 D:4 D7:4 G:4  G:4 G:4 G:4 C:4  C:4 D7:4 Am:2 D7:2 G:4 "
         "G:4 G:4 G:4 G:4  C:4 C:1 G:3 Am:4 D7:4  G:4 G:4 G:4 G:4  C:4 C:1 G:3 D7:4 G:4",
         notes="First verse and chorus."),
    Song("we-wish-you-a-merry-christmas", "We Wish You a Merry Christmas", "Traditional (English)",
         (3, 4), 132, 1,
         "D4:1  G4:1 G4:0.5 A4:0.5 G4:0.5 F#4:0.5  E4:1 E4:1 E4:1  A4:1 A4:0.5 B4:0.5 A4:0.5 G4:0.5 "
         "F#4:1 D4:1 D4:1  B4:1 B4:0.5 C5:0.5 B4:0.5 A4:0.5  G4:1 E4:1 D4:0.5 D4:0.5  E4:1 A4:1 F#4:1 "
         "G4:2 D4:1  G4:1 G4:1 G4:1  F#4:2 F#4:1  G4:1 F#4:1 E4:1  D4:2 A4:1  B4:1 A4:1 G4:1 "
         "D5:1 D4:1 D4:0.5 D4:0.5  E4:1 A4:1 F#4:1  G4:3",
         "We wish you a mer-ry Christ-mas, we wish you a mer-ry Christ-mas, we wish you a mer-ry Christ-mas "
         "and a hap-py New Year! Good tid-ings we bring to you and your kin; Good tid-ings for Christ-mas "
         "and a hap-py New Year!",
         "G:1  G:3  C:3  Am:3  D:3  Em:3  C:2 G:1  C:1 D:2  G:3  G:3  D:3  Em:3  D:3  G:3  G:2 D:1  C:1 D:2 "
         "G:3",
         notes="Verse and chorus (\"Good tidings\")."),

    # --- More Christmas songs: tunes from public-domain lead sheets (OpenEWLD and the Nottingham Music
    # Database, via github.com/adamborecki/duets; Jolly Old Saint Nicholas from "The Everyday Song Book",
    # 1927, transcribed by John Chambers), first verse (and chorus) only.
    Song("deck-the-halls", "Deck the Halls", "Traditional (Welsh tune, Nos Galan)", (4, 4), 112, 0, "",
         "Deck the halls with boughs of hol-ly, Fa la la la la, la la la la. 'Tis the sea-son to be jol-ly, "
         "Fa la la la la, la la la la. Don we now our gay ap-par-el, Fa la la, la la la, la la la. "
         "Troll the an-cient Yule-tide car-ol, Fa la la la la, la la la la.",
         abc='"F"c3 B A2 G2 | "F"F2 G2 A2 F2 | "Bb"G A B G "F"A3 "C"G | "F"F2 "C7"E2 "F"F4 | '
             '"F"c3 B A2 G2 | "F"F2 G2 A2 F2 | "Bb"G A B G "F"A3 "C"G | "F"F2 "C7"E2 "F"F4 | '
             '"C7"G3 A B2 G2 | "F"A3 B "C7"c2 G2 | "F"A B c2 "Bb"d e f2 | "C"e2 "G7"d2 "C"c4 | '
             '"F"c3 B A2 G2 | "F"F2 G2 A2 F2 | "Bb"G A B G "F"A3 "C"G | "F"F2 "C7"E2 "F"F4 |',
         key="F", transpose=-2, notes="Verse 1, fa-la-las and all."),
    Song("o-christmas-tree", "O Christmas Tree", "Traditional (German, O Tannenbaum)", (3, 4), 96, 1, "",
         "O Christ-mas tree, O Christ-mas tree, How love-ly are your branch-es! O Christ-mas tree, "
         "O Christ-mas tree, How love-ly are your branch-es! Not on-ly green when sum-mer's here, "
         "But al-so when it's cold and drear. O Christ-mas tree, O Christ-mas tree, How love-ly are your "
         "branch-es!",
         abc='"F"C2 | "F"F F F2 "C7"G2 | "F"A A A3 A | "Gm"G A "C7"B2 E2 | "C7"G2 "F"F2 C2 | '
             'F F F2 "C7"G2 | "F"A A A3 A | "Gm"G A "C7"B2 E2 | "C7"G2 "F"F3 c | c A "Bb"d3 c | '
             '"Gm"c B B3 B | "C7"B G c3 B | "F"B A A2 C2 | F F F2 "C7"G2 | "F"A A A3 A | '
             '"Gm"G A "C7"B2 E2 | "C7"G2 "F"F4 |',
         key="F", transpose=2, notes="Verse 1."),
    Song("up-on-the-housetop", "Up on the Housetop", "Benjamin Hanby", (4, 4), 120, 0, "",
         "Up on the house-top rein-deer pause, Out jumps good old San-ta Claus; Down through the chim-ney "
         "with lots of toys, All for the lit-tle ones' Christ-mas joys. Ho, ho, ho! Who would-n't go? "
         "Ho, ho, ho! Who would-n't go? Up on the house-top, click, click, click, Down through the chim-ney "
         "with good Saint Nick.",
         abc='"C"G2 G A G E3 | C2 E2 G4 | "F"A2 A2 "C"G2 E2 | "G7"D2 G2 G4 | "C"G2 G A G E C2 | C2 E2 G4 | '
             '"F"A2 A A "C"G2 E E | "G7"D2 G2 "C"C4 | "F"F2 F2 A4 | "C"G2 G G E4 | "G7"D2 D2 F4 | '
             '"C"E2 G G C4 | G2 G A G2 "C7"E2 | "F"F2 G2 A4 | "C"G2 G A G G E2 | "G7"D2 G2 "C"C4 |',
         transpose=5, notes="Verse 1 and chorus."),
    Song("jolly-old-saint-nicholas", "Jolly Old Saint Nicholas", "Traditional (American)", (2, 4), 100, 0, "",
         "Jol-ly old Saint Nich-o-las, Lean your ear this way! Don't you tell a sin-gle soul What I'm going "
         "to say: Christ-mas Eve is com-ing soon; Now, you dear old man, Whis-per what you'll bring to me; "
         "Tell me if you can.",
         abc='"A"c c c c | "E7"B B B2 | "F#m"A A A A | "C#m"c4 | "D"F F F F | "A"E E A2 | "E7"B A B c | '
             '"E"B4 | "A"c c c c | "E7"B B B2 | "F#m"A A A A | "C#m"c4 | "D"F F F F | "A"E E A2 | '
             '"E7"B A B c | "A"A4 |',
         key="A", notes="Verse 1."),
    Song("we-three-kings", "We Three Kings", "John Henry Hopkins Jr.", (6, 8), 108, 0, "",
         "We three kings of O-ri-ent are, Bear-ing gifts we trav-erse a-far, Field and foun-tain, moor and "
         "moun-tain, _ Fol-low-ing yon-der star. O _ star of won-der, star of night, Star with roy-al "
         "beau-ty bright, West-ward lead-ing, still pro-ceed-ing, Guide us to thy per-fect light.",
         abc='"Em"B2 A G2 E | "B7"F G F "Em"E3 | "Em"B2 A G2 E | "B7"F G F "Em"E3 | "Em"G2 G "D"A2 A | '
             '"G"B2 B d c B | "C"A B A "B7"G2 F | "Em"E3 "D7"F2 A | "G"G2 G G2 D | "C"G2 E "G"G3 | '
             '"G"G2 G G2 D | "C"G2 E "G"G3 | "Em"G2 G "D"A2 B | "C"c2 B "D"A2 B | "G"G2 G G2 D | '
             '"Em"G2 E "G"G3 |',
         key="Em", notes="Verse 1 and chorus (\"O star of wonder\")."),
    Song("go-tell-it-on-the-mountain", "Go Tell It on the Mountain", "African-American spiritual",
         (4, 4), 100, 0, "",
         "Go, tell it on the moun-tain, O-ver the hills and ev-'ry-where _ _; Go, tell it on the moun-tain "
         "That Je-sus Christ _ is born. While shep-herds kept their watch-ing O'er si-lent flocks by night, "
         "Be-hold through-out the heav-ens There shone a ho-ly light. Go, tell it on the moun-tain, O-ver "
         "the hills and ev-'ry-where _ _; Go, tell it on the moun-tain That Je-sus Christ _ is born.",
         abc='"C"e4 "F"e d c A | "C"G4 c4 | "G"d d2 d "F"c2 "G"d2 | "C"e d e d c4 | "C"e4 "F"e d c A | '
             '"C"G4 "Am"c2 c2 | "Dm"d2 d2 e c "G7"d2 | "C"c6 c2 | '
             '"C"e2 g2 g3 a | g2 e4 c2 | "G7"d2 d2 c2 d2 | "C"e6 c2 | e2 g2 g2 a2 | g2 e4 c2 | '
             '"D7"d2 d2 c2 A2 | "G"G6 z2 | '
             '"C"e4 "F"e d c A | "C"G4 c4 | "G"d d2 d "F"c2 "G"d2 | "C"e d e d c4 | "C"e4 "F"e d c A | '
             '"C"G4 "Am"c2 c2 | "Dm"d2 d2 e c "G7"d2 | "C"c8 |',
         transpose=-5, style="Spiritual", notes="Chorus, verse 1, chorus."),
    Song("the-holly-and-the-ivy", "The Holly and the Ivy", "Traditional (English)", (3, 4), 100, 1, "",
         "The hol-ly and the i-vy, When they are both full grown, Of all the trees that are in the wood, "
         "The hol-ly bears the crown _ _. The ris-ing of the sun And the run-ning of the deer, _ The "
         "play-ing of the mer-ry or-gan, Sweet sing-ing in the choir _.",
         abc='"F"F2 | "F"F F F2 "Bb/F"d2 | "F"c2 A3 F | F F F2 "Bb/F"d2 | "F"c4 "C"c B | "F"A G F2 "Bb"B B | '
             'D D "F"C2 F G | "F/C"A B A2 "C7"G2 | "F"F4 z F | "F"F F F2 "Bb/F"d2 | "F"c2 A2 F F | '
             'F F F2 "Bb/F"d2 | "F"c4 "C7"c B | "F"A G "Dm"F2 A2 | "Bb"D D "F"C2 F G | "F/C"A B c2 "C7"B2 | '
             '"F"F6 |',
         key="F", transpose=2, notes="Verse 1 and refrain."),
    Song("i-saw-three-ships", "I Saw Three Ships", "Traditional (English)", (6, 8), 132, 0.5, "",
         "I saw three ships come sail-ing in, On Christ-mas Day, on Christ-mas Day; I saw three ships come "
         "sail-ing in On Christ-mas Day in the morn-ing.",
         abc='"F"C | "F"F2 F "C"G2 A | "F"c2 A "C"G2 B | "F"A2 F F2 A | "C"G2 E C2 C | "F"F2 F "C"G2 A | '
             '"F"c2 A "C"G2 B | "F"A2 F F G A | "C"G3 "F"F3 |',
         key="F", transpose=2, notes="Verse 1."),
]


def build() -> int:
    manifest_path = LIBRARY / "manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"pieces": []}
    kept = {p["id"]: p for p in old["pieces"] if p["id"] in KEEP}
    missing = set(KEEP) - set(kept)
    if missing:
        print("Missing from manifest.json:", ", ".join(sorted(missing)))
        return 1
    entries, failed = [], False
    for song in SONGS:
        melody = melody_notes(song)
        parts = round_parts(song, melody) if song.round_every else voice(song, melody)
        for problem in check(song, parts):
            print(f"  {song.id}: {problem}")
        dest = LIBRARY / "pieces" / song.id / "parts.mid"
        write_midi(song, parts, dest)
        end = max(n.start + n.length for line in parts.values() for n in line)
        bar = song.meter[0] * 4 / song.meter[1]
        pad = bar - song.pickup if song.pickup else 0.0
        entries.append({
            "id": song.id, "title": song.title, "composer": song.composer,
            "arranger": "Acapella Studio", "editor": "Acapella Studio",
            "voicing": "SATB", "style": song.style, "difficulty": song.difficulty,
            "parts": 4, "part_names": list(VOICES), "language": "English",
            "bars": int(-(-(end + pad) // bar)) - (1 if song.pickup else 0),
            "bar_one_beat": bar if song.pickup else 0.0,
            "licence": "Public domain", "licence_file": "PUBLIC-DOMAIN.txt",
            "source_url": f"{HOME}/blob/main/tools/simple_songs.py",
            "midi": f"pieces/{song.id}/parts.mid",
            "notes": song.notes + (" Melody in the Soprano." if not song.round_every else ""),
            "made_by": "tools/simple_songs.py: the tune, its chords, and the lower voices worked out from them",
        })
        print(f"{song.id}: {end:g} beats")
    for pid, level in KEEP.items():
        entry = dict(kept[pid])
        if pid in KEEP_TEMPO and set_tempo(LIBRARY / entry["midi"], KEEP_TEMPO[pid]):
            print(f"{pid}: tempo {KEEP_TEMPO[pid]}")
        entry["difficulty"] = level
        entry["notes"] = entry["notes"].replace(" Verse 1 of the hymn; the score has every verse.",
                                                " Verse 1; the score has every verse.")
        entries.append(entry)
    manifest_path.write_text(json.dumps({
        "about": "Simple songs for File > Song library, each in four-part harmony (Soprano, Alto, Tenor, "
                 "Bass): public-domain tunes arranged for Acapella Studio by tools/simple_songs.py (the "
                 "arrangements are public domain too), and classic carols and hymns in public-domain "
                 "settings from the Open Hymnal Project (openhymnal.org) and the Mutopia Project "
                 "(mutopiaproject.org).",
        "pieces": entries}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    listed = {e["id"] for e in entries}
    stale = sorted(p.name for p in (LIBRARY / "pieces").iterdir() if p.is_dir() and p.name not in listed)
    if stale:
        print(f"{len(stale)} folders in library/pieces are no longer listed; delete them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(build())
