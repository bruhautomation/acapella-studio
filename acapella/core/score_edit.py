"""Editing the written parts.

A sung part is one singer, so it is strictly monophonic: at most one note
sounding at any instant. Every edit here ends by restoring that invariant rather
than refusing the edit, which is what makes dragging notes around feel forgiving
-- overlaps are trimmed, and a note that gets completely buried is removed.

An instrument part or a melodic pattern is polyphonic (``part.polyphonic``):
chords are kept, and only two notes of the *same pitch* overlapping are trimmed,
since one key cannot be held down twice.
"""
from __future__ import annotations

from .model import Note, ScorePart

#: Notes shorter than this (in beats) are not worth keeping.
MIN_LENGTH = 1.0 / 64.0

LOWEST_PITCH = 12
HIGHEST_PITCH = 108


def is_polyphonic(part) -> bool:
    return bool(getattr(part, "polyphonic", False))


def _clashes(a: Note, b: Note, poly: bool) -> bool:
    """Do these two notes compete for the same voice (or key)?"""
    return (not poly) or a.pitch == b.pitch


def normalise(part: ScorePart) -> None:
    """Sort, trim overlaps and drop anything degenerate. Always safe to call."""
    poly = is_polyphonic(part)
    notes = sorted(part.notes, key=lambda n: (n.start_beat, n.pitch))
    for note in notes:
        note.start_beat = max(0.0, note.start_beat)
        note.pitch = int(min(max(note.pitch, LOWEST_PITCH), HIGHEST_PITCH))

    if poly:
        # Per key: the same pitch cannot sound twice at once.
        last: dict[int, Note] = {}
        for note in notes:
            earlier = last.get(note.pitch)
            if earlier is not None and earlier.end_beat > note.start_beat:
                earlier.end_beat = note.start_beat
            last[note.pitch] = note
    else:
        for earlier, later in zip(notes, notes[1:]):
            if earlier.end_beat > later.start_beat:
                earlier.end_beat = later.start_beat
    part.notes = [n for n in notes if n.end_beat - n.start_beat >= MIN_LENGTH]


def by_ids(part: ScorePart, note_ids: list[str]) -> list[Note]:
    wanted = set(note_ids)
    return [n for n in part.notes if n.id in wanted]


def add(part: ScorePart, start_beat: float, end_beat: float, pitch: int,
        lyric: str = "") -> Note | None:
    """Insert a note, making room by trimming whatever it lands on."""
    start_beat = max(0.0, start_beat)
    if end_beat - start_beat < MIN_LENGTH:
        return None

    note = Note(
        start_beat=start_beat,
        end_beat=end_beat,
        pitch=int(min(max(pitch, LOWEST_PITCH), HIGHEST_PITCH)),
        lyric=lyric,
    )
    # Anything wholly inside the new note is gone; the rest is trimmed by
    # normalise(), so the new note always wins its own span. In a polyphonic
    # part only the same key competes: a note added under a held chord joins it.
    poly = is_polyphonic(part)
    part.notes = [
        n for n in part.notes
        if not (_clashes(n, note, poly)
                and n.start_beat >= start_beat - 1e-9 and n.end_beat <= end_beat + 1e-9)
    ]
    for other in part.notes:
        if not _clashes(other, note, poly):
            continue
        if other.start_beat < end_beat and other.end_beat > start_beat:
            if other.start_beat < start_beat:
                other.end_beat = start_beat
            else:
                other.start_beat = end_beat
    part.notes.append(note)
    normalise(part)
    return note if note in part.notes else None


def remove(part: ScorePart, note_ids: list[str]) -> int:
    before = len(part.notes)
    wanted = set(note_ids)
    part.notes = [n for n in part.notes if n.id not in wanted]
    return before - len(part.notes)


def move(part: ScorePart, note_ids: list[str], delta_beats: float,
         delta_pitch: int) -> None:
    """Shift notes in time and pitch together."""
    moving = by_ids(part, note_ids)
    if not moving:
        return
    if delta_beats < 0:
        earliest = min(n.start_beat for n in moving)
        delta_beats = max(delta_beats, -earliest)

    for note in moving:
        length = note.end_beat - note.start_beat
        note.start_beat += delta_beats
        note.end_beat = note.start_beat + length
        note.pitch = int(min(max(note.pitch + delta_pitch, LOWEST_PITCH), HIGHEST_PITCH))

    _resolve_against_static(part, moving)
    normalise(part)


def resize(part: ScorePart, note_ids: list[str], delta_beats: float,
           edge: str = "end") -> None:
    """Drag one end of the selected notes."""
    changing = by_ids(part, note_ids)
    for note in changing:
        if edge == "start":
            note.start_beat = min(
                max(0.0, note.start_beat + delta_beats), note.end_beat - MIN_LENGTH
            )
        else:
            note.end_beat = max(note.end_beat + delta_beats, note.start_beat + MIN_LENGTH)
    _resolve_against_static(part, changing)
    normalise(part)


def set_pitch(part: ScorePart, note_ids: list[str], pitch: int) -> None:
    for note in by_ids(part, note_ids):
        note.pitch = int(min(max(pitch, LOWEST_PITCH), HIGHEST_PITCH))
    normalise(part)


def quantize(part: ScorePart, note_ids: list[str], step_beats: float,
             lengths_too: bool = False) -> None:
    """Snap note starts (and optionally lengths) to a grid."""
    if step_beats <= 0:
        return
    targets = by_ids(part, note_ids) if note_ids else list(part.notes)
    for note in targets:
        length = note.end_beat - note.start_beat
        note.start_beat = round(note.start_beat / step_beats) * step_beats
        if lengths_too:
            length = max(step_beats, round(length / step_beats) * step_beats)
        note.end_beat = note.start_beat + length
    if len(targets) < len(part.notes):
        # Like move() and resize(): the notes being edited win their overlaps.
        # normalise() alone has no notion of who was edited -- it sorts by
        # (start_beat, pitch) and clips the earlier note's end, so snapping a
        # note onto the start of a held neighbour *deleted* whichever of the two
        # sorts first by pitch, half the time the note the user had selected.
        _resolve_against_static(part, targets)
    normalise(part)


def transpose(part: ScorePart, semitones: int, note_ids: list[str] | None = None) -> None:
    targets = by_ids(part, note_ids) if note_ids else list(part.notes)
    for note in targets:
        note.pitch = int(
            min(max(note.pitch + semitones, LOWEST_PITCH), HIGHEST_PITCH)
        )


def _resolve_against_static(part: ScorePart, moving: list[Note]) -> None:
    """Let the notes being edited win any overlap with the ones that are not."""
    moved = {id(n) for n in moving}
    poly = is_polyphonic(part)
    static = [n for n in part.notes if id(n) not in moved]
    survivors = []
    for other in static:
        clipped = False
        for note in moving:
            if not _clashes(other, note, poly):
                continue
            if other.start_beat >= note.start_beat - 1e-9 and other.end_beat <= note.end_beat + 1e-9:
                clipped = True          # completely covered: it goes
                break
            if other.start_beat < note.end_beat and other.end_beat > note.start_beat:
                if other.start_beat < note.start_beat:
                    other.end_beat = note.start_beat
                else:
                    other.start_beat = note.end_beat
        if not clipped:
            survivors.append(other)
    part.notes = survivors + moving
