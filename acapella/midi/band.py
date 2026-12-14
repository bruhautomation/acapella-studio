"""A band arrangement made singable: the melody, the bass and the backing lines, each moved into a voice.

Most MIDI files are not choir scores. A song from a MIDI collection is a band: drums on channel 10, a bass
guitar, a piano and a guitar strumming chords, strings holding pads, a flute or a synth playing the tune.
The choir import splits every chord track into "Soprano, Alto, Tenor, Bass" and calls the bass guitar a
soprano, so the tune ends up buried among ten made-up singers.

So a band song is read by *job* instead (:func:`analyse`):

* **melody** -- the one line the song is: monophonic, in the sung register, there most of the song, often
  named "Melody" / "Vocal", lined up with the lyrics when the file has them;
* **bass** -- a bass instrument (GM programs 32-39), else the bottom of the lowest part;
* **harmony** -- the best chord part (piano, guitar, strings, organ, pads), split into up to three backing
  voices, leaving out a voice that only doubles the melody or the bass;
* **countermelody** -- other single lines that run through the song (a flute answering the tune);
* **drums** -- channel 10, which goes to the Beat Box, not to a singer (see :mod:`acapella.midi.drum_patterns`).

Then each line is moved into a singer's range (:func:`propose`): whole octaves only, so the song stays in
its key, unless the melody cannot sit in a lead singer's range in any octave -- then the whole song moves by
the few semitones that fit it best. The rows are ordinary :class:`TrackPlan` rows, so the import screen
shows, merges, splits and renames them as it does a choir score.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..core.model import Note, PartRole, ROLE_RANGES
from .importer import MidiImport, RawTrack
from .parts import TrackPlan

#: A lead singer's range: F3 - F5, where most of a pop or carol tune sits for one voice or another.
LEAD_RANGE = (53, 77)

#: General MIDI instrument names, by program number.
GM_NAMES = (
    "Piano", "Bright piano", "Electric grand", "Honky-tonk piano", "Electric piano", "Electric piano 2",
    "Harpsichord", "Clavinet", "Celesta", "Glockenspiel", "Music box", "Vibraphone", "Marimba", "Xylophone",
    "Tubular bells", "Dulcimer", "Drawbar organ", "Percussive organ", "Rock organ", "Church organ",
    "Reed organ", "Accordion", "Harmonica", "Bandoneon", "Nylon guitar", "Steel guitar", "Jazz guitar",
    "Clean guitar", "Muted guitar", "Overdriven guitar", "Distortion guitar", "Guitar harmonics",
    "Acoustic bass", "Finger bass", "Pick bass", "Fretless bass", "Slap bass", "Slap bass 2", "Synth bass",
    "Synth bass 2", "Violin", "Viola", "Cello", "Contrabass", "Tremolo strings", "Pizzicato strings",
    "Harp", "Timpani", "Strings", "Strings 2", "Synth strings", "Synth strings 2", "Choir aahs",
    "Voice oohs", "Synth voice", "Orchestra hit", "Trumpet", "Trombone", "Tuba", "Muted trumpet",
    "French horn", "Brass", "Synth brass", "Synth brass 2", "Soprano sax", "Alto sax", "Tenor sax",
    "Baritone sax", "Oboe", "English horn", "Bassoon", "Clarinet", "Piccolo", "Flute", "Recorder",
    "Pan flute", "Blown bottle", "Shakuhachi", "Whistle", "Ocarina", "Square lead", "Saw lead",
    "Calliope lead", "Chiff lead", "Charang lead", "Voice lead", "Fifths lead", "Bass + lead",
    "New age pad", "Warm pad", "Polysynth pad", "Choir pad", "Bowed pad", "Metallic pad", "Halo pad",
    "Sweep pad", "Rain", "Soundtrack", "Crystal", "Atmosphere", "Brightness", "Goblins", "Echoes",
    "Sci-fi", "Sitar", "Banjo", "Shamisen", "Koto", "Kalimba", "Bagpipe", "Fiddle", "Shanai",
    "Tinkle bell", "Agogo", "Steel drums", "Woodblock", "Taiko drum", "Melodic tom", "Synth drum",
    "Reverse cymbal", "Guitar fret noise", "Breath noise", "Seashore", "Bird tweet", "Telephone",
    "Helicopter", "Applause", "Gunshot",
)

_MELODY_NAME = re.compile(r"melod|vocal|voice|\bvox\b|\bvoz\b|\blead\b|singer|\bsolo\b|\bcanto\b|\bmelodie", re.I)
_NOT_MELODY_NAME = re.compile(r"bass|drum|perc|\bpad\b|chord|rhythm|\bcomp\b|strum|backing|accomp|"
                              r"left\s*hand|\bl\.?\s*h\b|\(lo\)", re.I)
_CHOIR_NAME = re.compile(r"\bsop|\balto\b|\bten(or)?\b|\bbari", re.I)

#: Lead-like instruments (voice, solo strings, brass, reeds, pipes, synth leads) and accompanying ones
#: (piano, organ, guitar, ensemble strings, pads).
_LEADY = set(range(52, 55)) | {40, 41, 22, 23} | set(range(56, 61)) | set(range(64, 88))
_COMPING = set(range(0, 8)) | set(range(16, 21)) | set(range(24, 32)) | set(range(48, 52)) | set(range(88, 96))

TOGETHER = 0.06          # beats: notes starting this close start together
DOUBLING = 0.5           # share of a line's notes that double another before it counts as a doubling


def gm_name(program: int) -> str:
    return GM_NAMES[program] if 0 <= program < len(GM_NAMES) else "Drums"


@dataclass
class Part:
    """What one track of the file is for, and why."""

    raw: RawTrack
    job: str = "other"           # melody, bass, harmony, counter, drums, other
    score: float = 0.0
    median: float = 60.0
    coverage: float = 0.0        # share of the song it sounds in
    chord: float = 0.0           # share of its notes in chords
    voices: int = 1              # how many notes its chords start together
    why: str = ""

    @property
    def label(self) -> str:
        """The track's own name, or its instrument when the name says nothing."""
        name = (self.raw.name or "").strip()
        if " · ch " in name:             # one channel of a track named for the song, not for the part
            return f"{gm_name(self.raw.program)} (ch {name.rsplit(' ', 1)[-1]})"
        if not name or re.fullmatch(r"(track|untitled|new track|ch)\s*\d*|[-\s\x00]*", name, re.I):
            return gm_name(self.raw.program)
        return name


@dataclass
class BandPlan:
    rows: list[TrackPlan] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    #: Semitones the whole song moved so the melody fits a lead singer (0 = kept in its key).
    transpose: int = 0
    drums: list[RawTrack] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------- analysis
def is_band(imported: MidiImport) -> bool:
    """Is this a band arrangement rather than a choir score?

    Drums say band outright. Otherwise it takes several tracks playing instruments of different kinds;
    a file whose tracks are named for choir parts stays a choir score, piano or not.
    """
    tracks = imported.musical_tracks()
    melodic = [t for t in tracks if not t.is_drums]
    if not melodic:
        return False
    if sum(1 for t in melodic if _CHOIR_NAME.search(t.name or "")) >= 2:
        return False
    if any(t.is_drums for t in tracks):
        return True
    families = {t.program // 8 for t in melodic}
    if len(melodic) >= 3 and len(families) >= 2:
        return True
    # A piano solo: the tune on top of chords too wide or too thick for a choir to have written them. A
    # hymn played on the piano (four voices in about three octaves) is still a choir score.
    from .grouping import onset_voices

    for t in melodic:
        lo, hi = t.pitch_range()
        if hi - lo > 48 or (t.chord_fraction() > 0.25 and onset_voices(t.notes) >= 5):
            return True
    return False


def _covered(notes: list[Note]) -> float:
    """Beats in which at least one of these notes sounds."""
    total, end = 0.0, None
    for n in sorted(notes, key=lambda n: n.start_beat):
        if end is None or n.start_beat > end:
            total += n.end_beat - n.start_beat
            end = n.end_beat
        elif n.end_beat > end:
            total += n.end_beat - end
            end = n.end_beat
    return total


def _onsets(notes: list[Note]) -> list[float]:
    return sorted({round(n.start_beat / TOGETHER) * TOGETHER for n in notes})


def doubling(line: list[Note], other: list[Note], octaves: bool = True) -> float:
    """Share of ``line``'s notes that ``other`` also plays at that moment (the same note, or the same note
    in another octave)."""
    if not line or not other:
        return 0.0
    starts: dict[int, set[int]] = {}
    for n in other:
        starts.setdefault(int(round(n.start_beat / TOGETHER)), set()).add(n.pitch % 12 if octaves else n.pitch)
    hit = 0
    for n in line:
        key = int(round(n.start_beat / TOGETHER))
        want = n.pitch % 12 if octaves else n.pitch
        if any(want in starts.get(k, ()) for k in (key - 1, key, key + 1)):
            hit += 1
    return hit / len(line)


def _lyric_fit(raw: RawTrack, lyric_beats: list[float]) -> float:
    """How well this track's notes line up with the song's syllables: the share of syllables starting one of
    its notes, balanced (harmonic mean) against the share of its note onsets that have a syllable -- a busy
    accompaniment hits every syllable too, but most of its notes have none."""
    if not lyric_beats or not raw.notes:
        return 0.0
    import bisect

    starts = sorted(n.start_beat for n in raw.notes)
    hit = 0
    for b in lyric_beats:
        i = bisect.bisect_left(starts, b - 0.12)
        if i < len(starts) and starts[i] <= b + 0.12:
            hit += 1
    recall = hit / len(lyric_beats)
    onsets = len({round(s, 1) for s in starts})
    precision = min(1.0, hit / onsets)
    return 2 * recall * precision / (recall + precision) if hit else 0.0


def analyse(imported: MidiImport) -> list[Part]:
    """Each musical track with what it is for: one melody, one bass, one harmony, and the rest."""
    from .grouping import onset_voices

    tracks = imported.musical_tracks()
    song = max((n.end_beat for t in tracks for n in t.notes), default=0.0) - \
        min((n.start_beat for t in tracks for n in t.notes), default=0.0)
    song = max(song, 1.0)
    lyric_beats = sorted(b for b, _ in imported.words) or sorted(b for t in imported.tracks for b, _ in t.lyrics)
    parts: list[Part] = []
    for raw in tracks:
        p = sorted(n.pitch for n in raw.notes)
        part = Part(raw=raw, median=float(p[len(p) // 2]), coverage=min(1.0, _covered(raw.notes) / song))
        if raw.is_drums:
            part.job, part.why = "drums", "drums (MIDI channel 10): goes to the Beat Box"
            parts.append(part)
            continue
        part.chord = raw.chord_fraction()
        part.voices = onset_voices(raw.notes)
        part.score = _melody_score(part, _lyric_fit(raw, lyric_beats) if len(lyric_beats) > 20 else 0.0)
        parts.append(part)

    pitched = [p for p in parts if p.job != "drums"]
    usable = [p for p in pitched if len(p.raw.notes) >= 12 and p.coverage >= 0.06 and p.raw.program < 112]

    # Bass first: a bass instrument is a bass whatever its notes look like.
    basses = [p for p in usable if 32 <= p.raw.program <= 39]
    if not basses:
        basses = [p for p in usable if p.median < 52 and p.coverage >= 0.2 and not _MELODY_NAME.search(p.raw.name)]
    bass = max(basses, key=lambda p: (p.coverage, -p.median), default=None)
    if bass is not None:
        bass.job = "bass"
        bass.why = f"bass: {gm_name(bass.raw.program).lower() if 32 <= bass.raw.program <= 39 else 'the lowest part'}"

    candidates = [p for p in usable if p.job == "other" and p.score > -50]
    melody = max(candidates, key=lambda p: p.score, default=None)
    if melody is not None:
        melody.job = "melody"
        melody.why = "melody: " + _melody_reason(melody)

    rest = [p for p in usable if p.job == "other"]
    chordal = [p for p in rest if p.voices >= 2 and p.chord >= 0.25]
    harmony = max(chordal, key=_harmony_score, default=None)
    if harmony is not None:
        harmony.job = "harmony"
        harmony.why = f"harmony: {harmony.label} plays chords {harmony.coverage * 100:.0f}% of the song"

    mel_notes = melody.raw.notes if melody is not None else []
    for p in rest:
        if p.job != "other" or p.chord >= 0.25 or p.coverage < 0.15 or not 45 <= p.median <= 86:
            continue
        if mel_notes and doubling(p.raw.notes, mel_notes) > DOUBLING:
            p.why = "doubles the melody"
            continue
        p.job = "counter"
        p.why = f"countermelody: a single line through {p.coverage * 100:.0f}% of the song"
    return parts


def _melody_score(p: Part, lyric_fit: float) -> float:
    raw = p.raw
    if 32 <= raw.program <= 39 or raw.program >= 112:
        return -100.0
    name = raw.name or ""
    s = 3.0 * (1.0 - min(1.0, p.chord * 4.0))                 # one note at a time
    s += 1.5 * (1.0 - abs(p.median - 68.0) / 14.0)              # where melodies sit
    s += 1.5 * min(1.0, p.coverage * 1.5)                        # there most of the song
    s += 4.0 if _MELODY_NAME.search(name) and not _NOT_MELODY_NAME.search(name) else 0.0
    s -= 3.0 if _NOT_MELODY_NAME.search(name) else 0.0
    s += 1.0 if raw.program in _LEADY else 0.0
    s -= 1.5 if 88 <= raw.program <= 103 else 0.0
    s -= 0.5 if raw.program in _COMPING else 0.0
    s += 8.0 * lyric_fit
    lo, hi = raw.pitch_range()
    s -= 1.0 if hi - lo > 30 else 0.0
    durs = sorted(n.end_beat - n.start_beat for n in raw.notes)
    s -= 1.0 if durs and durs[len(durs) // 2] > 2.0 else 0.0  # held pads
    return s


def _melody_reason(p: Part) -> str:
    bits = []
    if _MELODY_NAME.search(p.raw.name or ""):
        bits.append(f"named \"{p.raw.name}\"")
    if p.chord < 0.1:
        bits.append("one note at a time")
    bits.append(f"{gm_name(p.raw.program).lower()} in the sung range")
    bits.append(f"{p.coverage * 100:.0f}% of the song")
    return ", ".join(bits)


def _harmony_score(p: Part) -> float:
    s = 2.0 * p.coverage
    s += 0.5 if p.raw.program in _COMPING else 0.0
    s -= abs(p.median - 62.0) / 24.0
    return s


# ---------------------------------------------------------------------------------------------- ranges
def _out_share(pitches: list[int], rng: tuple[int, int], shift: int) -> float:
    if not pitches:
        return 0.0
    lo, hi = rng
    return sum(1 for q in pitches if not lo <= q + shift <= hi) / len(pitches)


def best_octave(pitches: list[int], rng: tuple[int, int], base: int = 0) -> int:
    """The whole-octave move (added to ``base``) that puts most of these notes in ``rng``; the smaller move
    when two fit as well, and none when the notes already fit."""
    options = [12 * k for k in range(-3, 4)]
    return min(options, key=lambda o: (round(_out_share(pitches, rng, base + o), 3), abs(o)))


def fit_lead(pitches: list[int], rng: tuple[int, int] = LEAD_RANGE) -> tuple[int, int]:
    """(transpose, octave) for the melody: kept in its key unless no octave puts it in a lead's range, then
    the few semitones (-5..+6) that fit it best -- taken only when they help clearly."""
    octave = best_octave(pitches, rng)
    out = _out_share(pitches, rng, octave)
    if out <= 0.15:                      # a few high or low notes: a singer copes, and the key stays
        return 0, octave
    moves = []
    for t in range(-5, 7):
        if t:
            o = best_octave(pitches, rng, t)
            moves.append((round(_out_share(pitches, rng, t + o), 3), abs(t), t, o))
    share, _size, t, o = min(moves)              # the best fit, the smaller move when two fit as well
    return (t, o) if share < out - 0.1 else (0, octave)


# ---------------------------------------------------------------------------------------------- proposal
def _row(source: tuple, name: str, role: PartRole, shift: int, include: bool, note: str) -> TrackPlan:
    keep = "nearest"
    return TrackPlan(track_index=source[0], include=include, voice_count=1, name=name, role=role,
                     note=note, sources=[source], keep=keep, shift=shift)


def _notes_of(imported: MidiImport, source: tuple) -> list[Note]:
    from .grouping import piece_notes

    return piece_notes(imported, source)


_BACKING = [PartRole.SOPRANO, PartRole.ALTO, PartRole.TENOR]
#: Where an a cappella bass sits: C2 - Bb3. Lower than a choir bass, as a vocal bass sings, but a bass
#: guitar's E1 still comes up an octave.
BASS_RANGE = (36, 58)


def propose(imported: MidiImport) -> BandPlan:
    """The rows a band song imports as: Lead, up to three backing voices, Bass; countermelodies and the
    other instruments offered unticked. Drums are kept aside for the Beat Box."""
    parts = analyse(imported)
    plan = BandPlan(parts=parts, drums=[p.raw for p in parts if p.job == "drums"])
    by_job: dict[str, list[Part]] = {}
    for p in parts:
        by_job.setdefault(p.job, []).append(p)
    melody = (by_job.get("melody") or [None])[0]
    bass = (by_job.get("bass") or [None])[0]
    harmony = (by_job.get("harmony") or [None])[0]

    # The tune. Played in chords (a piano's right hand), it is the top of them, and the rest of the
    # chord is backing when the song has no other chord part.
    transpose = 0
    mel_notes: list[Note] = []
    lower: list[tuple[tuple, list[Note]]] = []
    if melody is not None:
        source = (melody.raw.index, 1, 0)
        if melody.chord >= 0.25 and melody.voices >= 2:
            count = min(4, melody.voices)
            source = (melody.raw.index, count, 0)
            lower = [((melody.raw.index, count, i), v) for i, v in enumerate(_split(imported, melody.raw, count))
                     if i > 0]
        mel_notes = _notes_of(imported, source)
        transpose, octave = fit_lead([n.pitch for n in mel_notes])
        plan.transpose = transpose
        moved = f"; moved {_octaves(octave)}" if octave else ""
        key = f"; the song moves {transpose:+d} semitones so the tune fits a lead singer" if transpose else ""
        top = "; the top of its chords" if source[1] > 1 else ""
        plan.rows.append(_row(source, "Lead", PartRole.LEAD, transpose + octave, True,
                              f"{melody.why} ({melody.label}){top}{moved}{key}"))

    # The bass line: a bass part, else the bottom of the melody's own chords (a piano solo's left hand).
    bass_source: tuple | None = None
    bass_why = ""
    if bass is not None:
        bass_source = (bass.raw.index, 1, 0)
        if bass.voices >= 2 and not 32 <= bass.raw.program <= 39:
            bass_source = (bass.raw.index, bass.voices, bass.voices - 1)    # the bottom of a left hand
        bass_why = bass.why
    elif harmony is None and len(lower) >= 2:
        bass_source, _v = lower.pop()
        bass_why = f"bass: the bottom of {melody.label}'s chords"
    elif harmony is not None and harmony.voices >= 3 and harmony.median < 60:
        count = min(4, harmony.voices)
        bass_source = (harmony.raw.index, count, count - 1)
        bass_why = f"bass: the bottom of {harmony.label}'s chords"
    bass_notes = _notes_of(imported, bass_source) if bass_source else []

    # Backing voices from the chord part: split top-down, leave out voices that only double the tune or
    # the bass, and keep the top three that are left. They move together (one octave choice for all), so
    # the chords stay voiced as written.
    pool: list[tuple[tuple, list[Note]]] = []
    what = ""
    if harmony is not None:
        count = min(4, harmony.voices)
        pool = [((harmony.raw.index, count, i), v) for i, v in enumerate(_split(imported, harmony.raw, count))]
        what = harmony.why
    elif lower:
        pool = lower
        what = f"harmony: the rest of {melody.label}'s chords"
    backing: list[tuple[tuple, list[Note]]] = []
    for source, v in pool:
        size = len(_notes_of(imported, (source[0], 1, 0)))
        if len(v) < max(8, 0.05 * size):
            continue
        if (mel_notes and doubling(v, mel_notes) > DOUBLING) or (bass_notes and doubling(v, bass_notes) > DOUBLING):
            continue
        backing.append((source, v))
    backing = backing[:3]

    counters = sorted(by_job.get("counter", []), key=lambda p: -p.coverage)
    # One backing voice or none from the chords: a countermelody sings too.
    sung_counters = counters[:max(0, 3 - len(backing))] if len(backing) < 2 else []

    if backing:
        roles = _BACKING[:len(backing)] if len(backing) >= 2 else [PartRole.ALTO]

        def out(o: int) -> float:
            return sum(_out_share([n.pitch for n in v], ROLE_RANGES[r], transpose + o) * len(v)
                       for (_s, v), r in zip(backing, roles))
        octave = min((12 * k for k in range(-3, 4)), key=lambda o: (round(out(o), 2), abs(o)))
        for (source, _v), role in zip(backing, roles):
            plan.rows.append(_row(source, role.value.title(), role, transpose + octave, True,
                                  f"{what}: voice {source[2] + 1} of {source[1]}"
                                  + (f"; moved {_octaves(octave)}" if octave else "")))

    for p in counters:
        sing = p in sung_counters
        pitches = [n.pitch for n in p.raw.notes]
        role = PartRole.ALTO if p.median >= 60 else PartRole.TENOR
        octave = best_octave(pitches, ROLE_RANGES[role], transpose)
        plan.rows.append(_row((p.raw.index, 1, 0), f"Countermelody ({p.label})", PartRole.HARMONY,
                              transpose + octave, sing, p.why + ("" if sing else " -- tick to sing it too")))

    if bass_source is not None:
        octave = best_octave([n.pitch for n in bass_notes], BASS_RANGE, transpose)
        plan.rows.append(_row(bass_source, "Bass", PartRole.BASS, transpose + octave, True,
                              bass_why + (f"; moved {_octaves(octave)}" if octave else "")))

    # Everything else that plays a real part of the song, offered but off: the guess may have missed a line.
    used = {s[0] for r in plan.rows for s in r.sources}
    for p in parts:
        if p.job == "drums" or p.raw.index in used or len(p.raw.notes) < 12 or p.coverage < 0.05:
            continue
        reason = p.why or (f"{p.label}: chords" if p.chord >= 0.25 else f"{p.label}: in {p.coverage * 100:.0f}% of the song")
        octave = best_octave([n.pitch for n in p.raw.notes], (48, 76), transpose)
        plan.rows.append(_row((p.raw.index, 1, 0), p.label, PartRole.HARMONY, transpose + octave, False,
                              f"{reason} -- left out; tick to sing it"))
    return plan


def _split(imported: MidiImport, raw: RawTrack, count: int) -> list[list[Note]]:
    from .grouping import _split as split

    return split(imported, raw.index, count)


def _octaves(shift: int) -> str:
    k = shift // 12
    if k == 0:
        return ""
    word = "up" if k > 0 else "down"
    return f"{word} {abs(k)} octave{'s' if abs(k) > 1 else ''}"


def key_shift(plans: list[TrackPlan]) -> int:
    """How far the imported song moved key, read off its rows: their shifts are whole octaves plus one
    transposition. 0 when nothing moved, or the rows disagree (a choir score's rows never move)."""
    moves = {((p.shift + 5) % 12) - 5 for p in plans if p.include and p.shift}
    if len(moves) != 1:
        return 0
    move = moves.pop()
    return move if all(((p.shift + 5) % 12) - 5 == move for p in plans if p.include) else 0
