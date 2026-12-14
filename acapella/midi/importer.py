"""Read a MIDI file into the app's score model.

Choral MIDI comes in two shapes and this handles both:

* one track per voice (Finale / MuseScore / Sibelius exports) -- used as-is;
* one track holding the whole chorus -- split into voices by
  :func:`acapella.midi.parts.split_voices`.
"""
from __future__ import annotations

import bisect
import heapq
import math
from dataclasses import dataclass, field
from pathlib import Path

import mido

from ..core.model import Marker, Note
from ..core.timebase import TempoEvent, TempoMap, TimeSignatureEvent

#: Notes closer together than this (in beats) count as one chord.
CHORD_EPSILON = 1.0 / 32.0

#: An overlap shorter than this, in beats, is legato rather than harmony.
LEGATO_BEATS = 0.125
#: ...and so is one shorter than this fraction of the shorter note involved.
LEGATO_FRACTION = 0.2


def sounding_groups(notes: list[Note]) -> list[list[Note]]:
    """Sets of notes that genuinely sound together as harmony.

    Counting every overlap would call a legato melody polyphonic: notes
    exported from notation software and DAWs routinely hang over the next one
    by a few ticks, and treating that as a chord tears a single sung line into
    two "voices". So an overlap only counts when it lasts long enough, both in
    absolute terms and relative to the notes involved, to be heard as two
    voices at once.

    Swept rather than rescanned. Asking "which notes cover this interval?" by
    walking every note per interval is ~2N^2 comparisons, and this is the
    primitive underneath `polyphony`, `chord_fraction` and `collapse_to_line`:
    an 8000-note accompaniment track froze the import dialog for 4.2 s before
    it appeared. A pointer for the starts and a heap for the ends give the same
    answer in one pass.
    """
    if not notes:
        return []
    edges = sorted({b for n in notes for b in (n.start_beat, n.end_beat)})
    # By start, but carrying each note's position in `notes` so a group can be
    # handed back in the caller's own order, as the rescan used to.
    by_start = sorted(range(len(notes)), key=lambda i: notes[i].start_beat)
    live: list[tuple[float, int]] = []        # heap of (end_beat, index)
    cursor = 0

    groups: list[list[Note]] = []
    for a, b in zip(edges, edges[1:]):
        span = b - a
        if span <= 1e-9:
            continue
        while cursor < len(by_start) and notes[by_start[cursor]].start_beat <= a + 1e-9:
            i = by_start[cursor]
            heapq.heappush(live, (notes[i].end_beat, i))
            cursor += 1
        # A note ending inside this interval does not cover it, and cannot cover
        # any later one either, so it leaves for good.
        while live and live[0][0] < b - 1e-9:
            heapq.heappop(live)
        if len(live) < 2:
            continue
        active = [notes[i] for _end, i in sorted(live, key=lambda item: item[1])]
        shortest = min(n.end_beat - n.start_beat for n in active)
        if span >= LEGATO_BEATS and span >= LEGATO_FRACTION * shortest:
            groups.append(active)
    return groups


#: MIDI's percussion channel, counting from zero.
DRUM_CHANNEL = 9


@dataclass
class RawTrack:
    """One MIDI track, flattened to absolute beats.

    One per *channel*: a single track carrying several channels is several
    instruments, and merging them made the voice splitter treat drums as
    another singer -- spreading kit notes through the lower parts.
    """

    index: int
    name: str = ""
    instrument: str = ""
    channels: set[int] = field(default_factory=set)
    notes: list[Note] = field(default_factory=list)
    lyrics: list[tuple[float, str]] = field(default_factory=list)
    is_drums: bool = False
    #: The General MIDI instrument (0-127) its channel plays: the first program change for it, 0 (piano)
    #: when the file sets none. -1 for drums. Says a bass guitar from a flute where the names say nothing.
    program: int = 0
    #: (fingerprint, groups) from the last sounding_groups() pass. See below.
    _groups: tuple[tuple[int, float, float], list[list[Note]]] | None = field(
        default=None, repr=False, compare=False
    )

    def _fingerprint(self) -> tuple[int, float, float]:
        """Cheap stand-in for "the notes have not moved since last time".

        `build_parts` trims note ends in place (`enforce_monophony`), so a cache
        held blindly across that would answer about the notes as they were. The
        count plus the summed edges catches any change of timing for a small
        fraction of what the pass itself costs.
        """
        return (
            len(self.notes),
            math.fsum(n.start_beat for n in self.notes),
            math.fsum(n.end_beat for n in self.notes),
        )

    def sounding_groups(self) -> list[list[Note]]:
        """Sets of notes in this track that genuinely sound together.

        Memoised: `plan_for` asks for this twice per track (`polyphony` and
        `chord_fraction`) and the dialog asks again on every Voices change.
        """
        token = self._fingerprint()
        if self._groups is not None and self._groups[0] == token:
            return self._groups[1]
        groups = sounding_groups(self.notes)
        self._groups = (token, groups)
        return groups

    @property
    def polyphony(self) -> int:
        """How many voices really sing at once."""
        return max((len(g) for g in self.sounding_groups()), default=1 if self.notes else 0)

    def chord_fraction(self) -> float:
        """How much of this track is harmony rather than a single line."""
        if not self.notes:
            return 0.0
        inside = {id(n) for group in self.sounding_groups() for n in group}
        return len(inside) / len(self.notes)

    def pitch_range(self) -> tuple[int, int]:
        if not self.notes:
            return (60, 60)
        p = [n.pitch for n in self.notes]
        return (min(p), max(p))


@dataclass
class MidiImport:
    """Everything read out of the file, before the user decides what to keep."""

    path: str = ""
    ticks_per_beat: int = 480
    tempo_map: TempoMap = field(default_factory=TempoMap)
    tracks: list[RawTrack] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    key_root: int = 0
    key_mode: str = "major"
    format: int = 1
    #: The song's words, (beat, syllable) with score hyphens ("Si-", "lent"), from whichever track carries
    #: them -- lyric events, or a karaoke file's text events. See :mod:`acapella.midi.words`.
    words: list[tuple[float, str]] = field(default_factory=list)

    def musical_tracks(self) -> list[RawTrack]:
        return [t for t in self.tracks if t.notes]

    def end_beat(self) -> float:
        return max(
            (n.end_beat for t in self.tracks for n in t.notes),
            default=0.0,
        )


_KEY_ROOTS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
    "Cb": 11, "Fb": 4,
}


def _parse_key(text: str) -> tuple[int, str]:
    text = (text or "C").strip()
    minor = text.endswith("m") or text.lower().endswith("min")
    root = text.rstrip("m").replace("min", "").strip() or "C"
    return _KEY_ROOTS.get(root, 0), "minor" if minor else "major"


def load_midi(path: str | Path) -> MidiImport:
    """Parse ``path`` into a :class:`MidiImport`. Does not mutate any project."""
    path = Path(path)
    try:
        mid = mido.MidiFile(str(path))
    except (EOFError, ValueError, KeyError, IndexError, TypeError) as exc:
        # A cut-short or non-MIDI file raised a bare EOFError, and the import box could only say "The
        # reason was not reported."
        why = ("it ends part-way through (a cut-short download?)" if isinstance(exc, EOFError)
               else f"its contents are not a standard MIDI file ({exc or exc.__class__.__name__})")
        raise ValueError(f"{path.name} could not be read: {why}.") from exc
    tpb = mid.ticks_per_beat or 480

    result = MidiImport(path=str(path), ticks_per_beat=tpb, format=mid.type)
    tempos: list[TempoEvent] = []
    sigs: list[TimeSignatureEvent] = []
    # (beat where the signature starts, numerator, denominator) -- bars are
    # resolved after all signatures are known.
    sig_beats: list[tuple[float, int, int]] = []

    #: channel -> the first program set for it anywhere in the file (a type-1 file can set them all
    #: in its first track), for tracks that set none of their own.
    programs: dict[int, int] = {}
    own_program: set[int] = set()
    next_index = len(mid.tracks)
    #: Per file track: (its lyric events, its text events), raw, for the song's words.
    word_events: list[tuple[list[tuple[float, str]], list[tuple[float, str]]]] = []
    for index, track in enumerate(mid.tracks):
        lyric_events: list[tuple[float, str]] = []
        text_events: list[tuple[float, str]] = []
        word_events.append((lyric_events, text_events))
        raw = RawTrack(index=index)
        #: The channel of each note in raw.notes, in the same order.
        note_channels: list[int] = []
        tick = 0
        # (channel, pitch) -> the starts still waiting for a note-off, oldest
        # first. A single slot per key lost notes wholesale: a pitch struck
        # again before its note-off overwrote the first start, and the first
        # note-off then closed the *second* note, leaving the rest unpaired.
        # Files that re-strike a pitch on the same tick lost every note in the
        # track that way.
        open_notes: dict[tuple[int, int], list[tuple[float, int]]] = {}
        #: channel -> the first program this track sets for it.
        local_programs: dict[int, int] = {}

        for msg in track:
            tick += msg.time
            beat = tick / tpb

            if msg.type == "set_tempo":
                tempos.append(TempoEvent(beat, mido.tempo2bpm(msg.tempo)))
            elif msg.type == "time_signature":
                sig_beats.append((beat, msg.numerator, msg.denominator))
            elif msg.type == "key_signature":
                result.key_root, result.key_mode = _parse_key(msg.key)
            elif msg.type == "marker":
                result.markers.append(Marker(beat, msg.text.strip()))
            elif msg.type == "track_name":
                raw.name = msg.name.strip()
            elif msg.type == "instrument_name":
                raw.instrument = msg.name.strip()
            elif msg.type == "text":
                text_events.append((beat, msg.text))
            elif msg.type == "lyrics":
                lyric_events.append((beat, msg.text))
                text = msg.text.strip()
                if text:
                    raw.lyrics.append((beat, text))
            elif msg.type == "program_change":
                local_programs.setdefault(msg.channel, msg.program)
                programs.setdefault(msg.channel, msg.program)
            elif msg.type == "note_on" and msg.velocity > 0:
                raw.channels.add(msg.channel)
                open_notes.setdefault((msg.channel, msg.note), []).append(
                    (beat, msg.velocity)
                )
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                pending = open_notes.get(key)
                if pending:
                    start, vel = pending.pop(0)      # the oldest note ends first
                    if not pending:
                        del open_notes[key]
                    if beat > start + 1e-9:
                        raw.notes.append(Note(start, beat, msg.note, vel))
                        note_channels.append(msg.channel)

        # Anything still held at end-of-track gets a nominal length.
        for (channel, pitch), pending in open_notes.items():
            for start, vel in pending:
                raw.notes.append(Note(start, start + 1.0, pitch, vel))
                note_channels.append(channel)

        if not raw.name:
            raw.name = raw.instrument or (f"Track {index}" if raw.notes else "(meta)")
        for piece in _split_by_channel(raw, note_channels, next_index):
            channel = min(piece.channels) if piece.channels else -1
            if channel in local_programs:
                piece.program = local_programs[channel]
                own_program.add(id(piece))
            piece.notes.sort(key=lambda n: (n.start_beat, -n.pitch))
            _attach_lyrics(piece)
            result.tracks.append(piece)
            next_index = max(next_index, piece.index + 1)

    for piece in result.tracks:
        if piece.is_drums:
            piece.program = -1
        elif id(piece) not in own_program and piece.channels:
            piece.program = programs.get(min(piece.channels), 0)

    result.tempo_map = TempoMap(
        events=sorted(tempos, key=lambda e: e.beat) or [TempoEvent(0.0, 120.0)],
        signatures=_signatures_to_bars(sig_beats),
    )
    result.tempo_map.bar_origin_beat = _bar_origin(result)
    from .words import song_words
    result.words = song_words(word_events)
    result.markers.sort(key=lambda m: m.beat)
    return result


def _bar_origin(result: MidiImport) -> float:
    """Where bar 1 should fall, given where the music actually starts.

    MIDI stores only ticks, so a song that begins part way through a bar --
    a pickup, or an export that simply starts late -- arrives as notes that do
    not begin on a bar line. Pinning bar 1 to tick 0 then puts every bar line,
    every section edge and every snap point out by that much, which is exactly
    what made sections impossible to draw where the music is.

    The *phase* is taken, not the first note's beat: a song whose first note is
    two and a half bars in still has bar 1 near the start, not at bar 3.
    """
    starts = [n.start_beat for t in result.tracks for n in t.notes]
    if not starts:
        return 0.0
    first = min(starts)
    span = result.tempo_map.beats_per_bar(0)
    if span <= 0:
        return 0.0
    phase = first - span * int(first / span)
    return 0.0 if abs(phase) < 1e-6 or abs(phase - span) < 1e-6 else float(phase)


def _split_by_channel(
    raw: RawTrack, note_channels: list[int], next_index: int
) -> list[RawTrack]:
    """One track per channel it carries. Most tracks carry only one."""
    channels = sorted(set(note_channels))
    if len(channels) <= 1:
        raw.channels = set(channels)
        raw.is_drums = channels == [DRUM_CHANNEL]
        return [raw]

    pieces: list[RawTrack] = []
    for i, channel in enumerate(channels):
        notes = [n for n, c in zip(raw.notes, note_channels) if c == channel]
        drums = channel == DRUM_CHANNEL
        label = "drums" if drums else f"ch {channel + 1}"
        pieces.append(RawTrack(
            index=raw.index if i == 0 else next_index + i - 1,
            name=f"{raw.name} · {label}" if raw.name else label.title(),
            instrument=raw.instrument,
            channels={channel},
            notes=notes,
            is_drums=drums,
        ))
    # The lyrics belong to the singing, so give them to the busiest channel
    # rather than repeating them across every instrument in the track.
    if raw.lyrics:
        max(pieces, key=lambda p: len(p.notes)).lyrics = list(raw.lyrics)
    return pieces


def _attach_lyrics(raw: RawTrack) -> None:
    """Give each note the lyric syllable that starts closest to it.

    Bisected over the note starts rather than a `min()` over every note per
    syllable: notation software exports one syllable per note, so that was a
    second quadratic pass -- 2.0 s inside `load_midi` for a 4000-note part.
    Called after the notes are sorted by start.
    """
    if not raw.lyrics or not raw.notes:
        return
    starts = [n.start_beat for n in raw.notes]
    for beat, text in raw.lyrics:
        i = bisect.bisect_left(starts, beat)
        # The nearest start is on one side of the insertion point or the other.
        # Each candidate is the *first* note carrying its start, which is what a
        # scan of the whole list picked when distances tied -- the notes are
        # sorted (start, -pitch), so that is the top note of a chord. Left
        # first, for the same reason.
        candidates: list[int] = []
        if i > 0:
            candidates.append(bisect.bisect_left(starts, starts[i - 1]))
        if i < len(starts):
            candidates.append(i)
        best = min((raw.notes[j] for j in candidates),
                   key=lambda n: abs(n.start_beat - beat))
        if abs(best.start_beat - beat) <= CHORD_EPSILON * 2 and not best.lyric:
            best.lyric = text


def _valid_signature(num, den) -> bool:
    """1..32 beats to the bar, of a note value from a whole to a 64th."""
    try:
        num, den = int(num), int(den)
    except (TypeError, ValueError):
        return False
    return 1 <= num <= 32 and den in (1, 2, 4, 8, 16, 32, 64)


def _signatures_to_bars(sig_beats: list[tuple[float, int, int]]) -> list[TimeSignatureEvent]:
    """Convert (beat, num, den) signature changes into bar-indexed events."""
    # A malformed file can say 0/4 (the bar walk below never advances: the app
    # froze) or n/0 (divides by zero). Such a signature is dropped, as if absent.
    sig_beats = [(beat, num, den) for beat, num, den in sig_beats if _valid_signature(num, den)]
    if not sig_beats:
        return [TimeSignatureEvent(0, 4, 4)]
    sig_beats = sorted(set(sig_beats), key=lambda s: s[0])
    if sig_beats[0][0] > 0:
        sig_beats.insert(0, (0.0, 4, 4))

    events: list[TimeSignatureEvent] = []
    bar = 0
    beat_cursor = 0.0
    for i, (beat, num, den) in enumerate(sig_beats):
        # Advance whole bars of the previous signature up to this change.
        if i > 0:
            prev_num, prev_den = sig_beats[i - 1][1], sig_beats[i - 1][2]
            span = prev_num * 4.0 / prev_den
            while beat_cursor + span <= beat + 1e-9:
                beat_cursor += span
                bar += 1
        events.append(TimeSignatureEvent(bar, num, den))
    return events
