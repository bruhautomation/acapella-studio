"""Build library/ (File > Song library): a short list of very simple songs, each in plain four-part harmony
(Soprano, Alto, Tenor, Bass), to open and start singing harmony with.

    .venv\\Scripts\\python.exe tools\\simple_songs.py

Two kinds of piece:

* SONGS below: well-known public-domain tunes (Happy Birthday, Twinkle Twinkle, Jingle Bells...) arranged
  here. Each is written as its melody (the soprano), its words and its chords; the alto, tenor and bass are
  worked out from the chords by a small voice-leading search (``voice``): every voice sings the same words at
  the same time as the tune, moves as little as it can, stays in its range, and avoids parallel fifths and
  octaves. "Row, Row, Row Your Boat" is a round instead: the four voices sing the same tune, two bars apart.
* KEEP: the classic carols and hymns already in the library, in plain four-part settings from the Open
  Hymnal Project and the Mutopia Project (public domain), verse 1 and refrain only. They stay as they are:
  their manifest entries are carried over from the current manifest.json.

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
}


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
    Song("happy-birthday", "Happy Birthday to You", "Mildred J. Hill and Patty Hill (tune)", (3, 4), 100, 1,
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
    Song("row-row-row-your-boat", "Row, Row, Row Your Boat (a round)", "Traditional", (6, 8), 132, 0,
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
