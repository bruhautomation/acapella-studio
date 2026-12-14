"""Which tracks an import makes: one monophonic track per singer, pieces of one voice kept together.

A MIDI file -- typed in, or written by the sheet-music reader -- does not always hold one singer per track:
one track can be four-part harmony (split it), and one voice can come in pieces (an Alto split into
"upper"/"lower" for a few divisi bars, or "Alto 1" and "Alto 2" that take turns). We sing, so every track
must be one note at a time; but a voice that only divides for a bar or two is still one singer.

So the proposal is:
  * every piece is a row: a whole track, or one voice of a chord track split top-down;
  * pieces of the same voice (same name apart from "upper"/"lower", a number or "I"/"II") that rarely sound
    at the same moment are one track: where they do, the note nearest the line is kept (and counted);
  * everything else stays apart.
The import screen shows each row with its notes across the song and lets the user merge, split and rename;
:func:`merge` and :func:`split` are what its buttons do. A row is a :class:`TrackPlan` with ``sources``, so
:func:`acapella.midi.parts.build_parts` imports it as it is shown.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from ..core.model import Note
from .importer import MidiImport, RawTrack
from .parts import (
    TrackPlan,
    enforce_monophony,
    guess_role,
    plan_for,
    roles_for_split,
    split_voices,
)

#: Notes starting this close (beats) start together.
TOGETHER = 0.02
#: An overlap shorter than this (beats) is legato, not two notes at once.
LEGATO = 0.05
#: Pieces of one voice are merged when they sound together at no more than this share of the notes
#: (and at least a couple of places are always allowed): a short divisi, not a second singer.
RARE = 0.08
#: A piece this small next to a row of its own family is not a singer of its own: it joins that row even where they clash, and the notes it loses are counted on the row.
TINY = 0.12


@dataclass
class PlanNotes:
    """What one proposed track imports as."""

    notes: list[Note]          # one note at a time, ready to import
    places: list[float]        # beats where two notes sounded at once before that was resolved
    dropped: int               # notes left out to keep one line

    @property
    def one_line(self) -> bool:
        return not self.places


def _track(imported: MidiImport, index: int) -> RawTrack:
    return next(t for t in imported.tracks if t.index == index)


def _split(imported: MidiImport, index: int, voices: int) -> list[list[Note]]:
    return split_voices(copy.deepcopy(list(_track(imported, index).notes)), voices)


def piece_notes(imported: MidiImport, source: tuple) -> list[Note]:
    """The notes of one piece, as copies (the imported file is never changed)."""
    index, voices, voice = source
    if voices > 1:
        vs = _split(imported, index, voices)
        return list(vs[voice]) if voice < len(vs) else []
    return copy.deepcopy(list(_track(imported, index).notes))


def overlap_places(notes: list[Note], piece_of: dict[int, int] | None = None) -> list[float]:
    """Beats where two notes sound at once: a note starting with another, or starting while a note of
    another piece still sounds (not counting a legato touch). A piece's own note held into its next one
    is only cut short -- one singer moves on -- so it is not a place. Without ``piece_of`` every note is
    its own piece."""
    def piece(n: Note) -> int:
        return piece_of.get(id(n), -1) if piece_of is not None else id(n)

    places: list[float] = []
    sounding: list[Note] = []
    for n in sorted(notes, key=lambda n: (n.start_beat, -n.pitch)):
        sounding = [m for m in sounding if m.end_beat > n.start_beat + LEGATO]
        clash = any(n.start_beat - m.start_beat < TOGETHER or piece(m) != piece(n) for m in sounding)
        if clash and (not places or n.start_beat - places[-1] > TOGETHER):
            places.append(n.start_beat)
        sounding.append(n)
    return places


def _pieces(imported: MidiImport, sources: list) -> tuple[list[Note], dict[int, int]]:
    every: list[Note] = []
    piece_of: dict[int, int] = {}
    for k, src in enumerate(sources):
        for n in piece_notes(imported, src):
            every.append(n)
            piece_of[id(n)] = k
    return every, piece_of


def one_line(notes: list[Note], keep: str = "nearest") -> list[Note]:
    """One note at a time: of notes starting together keep the top one ("top") or the one nearest the
    line so far ("nearest"); a note still sounding when the next starts is shortened."""
    ordered = sorted(notes, key=lambda n: (n.start_beat, -n.pitch))
    kept: list[Note] = []
    line: int | None = None
    i = 0
    while i < len(ordered):
        group = [ordered[i]]
        while i + len(group) < len(ordered) and ordered[i + len(group)].start_beat - group[0].start_beat < TOGETHER:
            group.append(ordered[i + len(group)])
        i += len(group)
        if len(group) == 1:
            pick = group[0]
        elif keep == "top" or line is None:
            pick = max(group, key=lambda n: n.pitch)
        else:
            pick = min(group, key=lambda n: (abs(n.pitch - line), -n.pitch))
        # a note held over from before that is lower than this one, under "keep top": this one wins anyway
        kept.append(pick)
        line = pick.pitch
    return enforce_monophony(kept)


def split_loss(imported: MidiImport, index: int, voices: int) -> int:
    """Notes a split into ``voices`` leaves out (chord notes beyond that many voices)."""
    if voices <= 1:
        return 0
    return len(_track(imported, index).notes) - sum(len(v) for v in _split(imported, index, voices))


def plan_notes(imported: MidiImport, plan: TrackPlan) -> PlanNotes:
    """What a row imports as: its pieces together, made one line. ``dropped`` counts every note of its
    pieces that is not sung: resolved overlaps, and chord notes a split had no voice for (counted on the
    split's top voice, so a track's loss is counted once)."""
    sources = plan.sources or [(plan.track_index, max(1, plan.voice_count), 0)]
    every, piece_of = _pieces(imported, sources)
    places = overlap_places(every, piece_of)
    notes = one_line(every, plan.keep)
    if plan.shift:                   # copies: the imported file is never changed
        for n in notes:
            n.pitch = max(0, min(127, n.pitch + plan.shift))
    lost = sum(split_loss(imported, i, v) for i, v, voice in sources if voice == 0)
    return PlanNotes(notes, places, len(every) - len(notes) + lost)


def bars_of(imported: MidiImport, beats: list[float]) -> list[int]:
    """Bar numbers (1 = the first bar) of these beats, each once."""
    out: list[int] = []
    for b in beats:
        bar = imported.tempo_map.beat_to_bar(b)[0] + 1
        if bar not in out:
            out.append(bar)
    return out


# ----------------------------------------------------------------------------------------- naming / families
#: Generic names whose number is the staff, not a piece: "Part 1 (lower)" belongs to "Part 1", not "Part".
_GENERIC = re.compile(r"^(part|voice|track|staff|instrument)\s+\d+$", re.I)
#: The voice a split gave a piece: "Part 1 (upper) - Alto" is a piece of "Part 1".
_SPLIT_VOICE = re.compile(r"\s+-\s+(soprano|alto|tenor|bass|baritone|voice \d+)$", re.I)
_PIECE = re.compile(r"\s*(\((upper|lower)\)|[-–]\s*(divisi|div\.?)|\b(divisi|div\.?)|\b\d+|\b(i{1,3}|iv))\s*$", re.I)


def family_name(name: str) -> str:
    """The voice a piece belongs to: "Alto 2" / "Alto (lower)" / "Bass II" -> "Alto" / "Alto" / "Bass"."""
    out = _SPLIT_VOICE.sub("", (name or "").strip())
    while not _GENERIC.match(out):
        new = _PIECE.sub("", out).strip()
        if new == out or not new:
            return out
        out = new
    return out


def _piece_name(imported: MidiImport, source: tuple) -> tuple[str, object]:
    index, voices, voice = source
    raw = _track(imported, index)
    if voices <= 1:
        return raw.name or f"Track {raw.index}", None
    vs = [v for v in _split(imported, index, voices)]
    live = [i for i, v in enumerate(vs) if v]
    roles = roles_for_split([(min(n.pitch for n in vs[i]), max(n.pitch for n in vs[i])) for i in live])
    role = roles[live.index(voice)] if voice in live else None
    word = role.value.replace("_", " ").title() if role is not None else f"Voice {voice + 1}"
    return (f"{raw.name} - {word}" if raw.name else word), role


def _row(imported: MidiImport, source: tuple, include: bool = True, name: str = "", role=None,
         note: str = "") -> TrackPlan:
    auto_name, auto_role = _piece_name(imported, source)
    return TrackPlan(track_index=source[0], include=include, voice_count=1, name=name or auto_name,
                     role=role if role is not None else auto_role, note=note, sources=[source])


# ------------------------------------------------------------------------------------------------- proposal
#: A chord size counts as a voice when at least this share of a track's onsets (and at least two) reach it.
CHORD_SHARE = 0.05


def onset_voices(notes: list[Note]) -> int:
    """How many singers a track needs: the chord size that notes *starting together* often reach. A note
    held over the next one (an export's overlapping tails) is not another singer."""
    ordered = sorted(notes, key=lambda n: n.start_beat)
    sizes: list[int] = []
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1].start_beat - ordered[i].start_beat < TOGETHER:
            j += 1
        sizes.append(j - i + 1)
        i = j + 1
    need = max(2.0, CHORD_SHARE * len(sizes))
    voices = 1
    for k in range(2, max(sizes, default=1) + 1):
        if sum(1 for size in sizes if size >= k) >= need:
            voices = k
    return voices


def _voices_for(imported: MidiImport, raw: RawTrack, asked: int) -> int:
    """The split for a chord track: no more voices than its chords reach, and no near-empty voice."""
    voices = min(asked, onset_voices(raw.notes))
    while voices > 1:
        smallest = min((len(v) for v in _split(imported, raw.index, voices) if v), default=0)
        if smallest >= max(2.0, RARE * len(raw.notes)):
            break
        voices -= 1
    return voices


def describe(imported: MidiImport, row: TrackPlan) -> TrackPlan:
    """Say on the row when what is sung is not every note in the file."""
    pn = plan_notes(imported, row)
    if pn.dropped and "left out" not in row.note:
        bars = bars_of(imported, pn.places)
        where = f" (bar {', '.join(map(str, bars[:8]))}{' ...' if len(bars) > 8 else ''})" if bars else ""
        row.note = (row.note + "; " if row.note else "") + \
            f"{pn.dropped} note(s) left out to keep one note at a time{where}"
    return row


def propose(imported: MidiImport) -> list[TrackPlan]:
    """The tracks an import makes, before the user changes anything: one per singer."""
    from . import band

    if band.is_band(imported):
        return [describe(imported, r) for r in band.propose(imported).rows]
    rows: list[TrackPlan] = []
    for plan in plan_for(imported):
        raw = _track(imported, plan.track_index)
        voices = _voices_for(imported, raw, plan.voice_count) if plan.voice_count > 1 else 1
        if voices > 1:
            note = f"{voices} voices, {raw.chord_fraction() * 100:.0f}% of notes in chords"
            for i, v in enumerate(_split(imported, raw.index, voices)):
                if v:
                    rows.append(_row(imported, (raw.index, voices, i), plan.include, note=note))
        else:
            note = plan.note
            if plan.voice_count > 1:
                note = "one line: its notes overlap, but rarely start together"
            rows.append(_row(imported, (raw.index, 1, 0), plan.include, name=plan.name, role=plan.role,
                             note=note))
    return [describe(imported, r) for r in auto_merge(imported, rows)]


def can_merge(imported: MidiImport, rows: list[TrackPlan]) -> tuple[bool, list[float]]:
    """Whether these rows are one singer: they sound at once rarely enough. (ok, where they overlap)"""
    merged = TrackPlan(track_index=rows[0].track_index, sources=[s for r in rows for s in r.sources])
    every, piece_of = _pieces(imported, merged.sources)
    places = overlap_places(every, piece_of)
    return len(places) <= max(2, RARE * len(every)), places


def auto_merge(imported: MidiImport, rows: list[TrackPlan]) -> list[TrackPlan]:
    """Pieces of the same voice that rarely overlap become one track: a piece joins the earlier row of its
    family that it can share one line with (the nearest in pitch, if there are several)."""
    out: list[TrackPlan] = []
    fam_of: dict[int, str] = {}

    def middle(r: TrackPlan) -> float:
        ps = sorted(n.pitch for src in r.sources for n in piece_notes(imported, src))
        return ps[len(ps) // 2] if ps else 60.0

    for row in rows:
        fam = family_name(row.name).lower()
        split_of = {(i, v) for i, v, _ in row.sources if v > 1}
        family = [h for h in out if fam and fam_of.get(id(h)) == fam and h.include == row.include
                  and not split_of & {(i, v) for i, v, _ in h.sources if v > 1}]   # a split's voices stay apart
        homes = [h for h in family if can_merge(imported, [h, row])[0]]
        if not homes:
            size = sum(len(piece_notes(imported, src)) for src in row.sources)
            homes = [h for h in family
                     if size < TINY * sum(len(piece_notes(imported, src)) for src in h.sources)]
        if homes:
            home = min(homes, key=lambda h: abs(middle(h) - middle(row)))
            merged = merge(imported, [home, row], keep="nearest")
            if _SPLIT_VOICE.search(home.name):
                merged.name = home.name             # a stray piece joins a split's voice: keep that name
            out[out.index(home)] = merged
            fam_of[id(merged)] = fam
            continue
        out.append(row)
        fam_of[id(row)] = fam
    return out


def merge(imported: MidiImport, rows: list[TrackPlan], keep: str = "top") -> TrackPlan:
    """One track from several rows. Where they sound at once, ``keep`` decides which note stays."""
    names = [r.name for r in rows]
    fams = {family_name(n) for n in names}
    name = fams.pop() if len(fams) == 1 and "" not in fams else names[0]
    first = rows[0]
    row = TrackPlan(track_index=first.track_index, include=any(r.include for r in rows), voice_count=1,
                    name=name, role=first.role, sources=[s for r in rows for s in r.sources], keep=keep,
                    shift=first.shift)
    pn = plan_notes(imported, row)
    if pn.places:
        how = "the top note kept" if keep == "top" else "the note nearest the line kept"
        row.note = (f"{' + '.join(names)} in one track; they sound together at {len(pn.places)} place(s) "
                    f"(bar {', '.join(map(str, bars_of(imported, pn.places)[:8]))}): {how}, "
                    f"{pn.dropped} note(s) left out")
    else:
        row.note = f"{' + '.join(names)} in one track: they never sound together"
    if row.role is None:
        lo = min((n.pitch for n in pn.notes), default=60)
        hi = max((n.pitch for n in pn.notes), default=60)
        row.role = guess_role(name, (lo, hi))
    return row


def split(imported: MidiImport, row: TrackPlan) -> list[TrackPlan]:
    """Undo a merge (one row per piece), or split a track that has chords into its voices."""
    out = _split_row(imported, row)
    for piece in out:
        piece.shift = row.shift                       # a line moved into a singer's range stays moved
    return out


def _split_row(imported: MidiImport, row: TrackPlan) -> list[TrackPlan]:
    if len(row.sources) > 1:
        return [_row(imported, src, row.include) for src in row.sources]
    index, voices, _voice = row.sources[0] if row.sources else (row.track_index, 1, 0)
    if voices > 1:
        return [row]                                  # already one voice of a split
    poly = _track(imported, index).polyphony
    if poly < 2:
        return [row]
    vs = _split(imported, index, poly)
    return [_row(imported, (index, poly, i), row.include) for i, v in enumerate(vs) if v]
