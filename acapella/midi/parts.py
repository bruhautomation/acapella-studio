"""Turn imported MIDI tracks into named, monophonic vocal parts.

The hard case is a single track holding four-part harmony. :func:`split_voices`
separates it top-down with a small dynamic program so that a voice keeps its
line through chords of different sizes instead of jumping around.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ..core.model import Marker, Note, PartRole, ROLE_COLORS, ROLE_RANGES, ScorePart, Section
from ..core.timebase import TempoMap
from ..util.ids import new_id
from .importer import CHORD_EPSILON, MidiImport, RawTrack, sounding_groups

_ROLE_PATTERNS: list[tuple[re.Pattern[str], PartRole]] = [
    (re.compile(r"\bsop|^s\b|^s[0-9]|descant", re.I), PartRole.SOPRANO),
    (re.compile(r"\balto|^a\b|^a[0-9]|mezzo|contralto", re.I), PartRole.ALTO),
    (re.compile(r"\bten|^t\b|^t[0-9]", re.I), PartRole.TENOR),
    (re.compile(r"\bbari", re.I), PartRole.BARITONE),
    (re.compile(r"\bvocal\s*bass|\bvb\b|sub\s*bass", re.I), PartRole.VOCAL_BASS),
    (re.compile(r"\bbass|^b\b|^b[0-9]", re.I), PartRole.BASS),
    (re.compile(r"\bvp\b|beatbox|percussion|drum", re.I), PartRole.VOCAL_PERCUSSION),
    # A bare "Vox 2" says nothing about tessitura, so only an explicit lead
    # marking claims the role; everything else falls through to range matching.
    (re.compile(r"\blead|\bmelody\b|\bsolo\b|\bmain\s*vo", re.I), PartRole.LEAD),
    (re.compile(r"\bharm", re.I), PartRole.HARMONY),
]

#: Voice order used when splitting a chord track, highest first.
_SATB_ORDER = [PartRole.SOPRANO, PartRole.ALTO, PartRole.TENOR, PartRole.BASS]

#: How much a conventional naming is preferred over a marginally better fit,
#: in semitones of centre distance.
_CONVENTION_BONUS = 6.0

#: The names a split of N voices is expected to carry, as ladder positions.
_CANONICAL_SPLIT = {
    2: [0, 1],              # soprano, alto
    3: [0, 1, 2],           # soprano, alto, tenor
    4: [0, 1, 2, 4],        # soprano, alto, tenor, bass
    5: [0, 1, 2, 3, 4],     # ...with a baritone between
}

#: The ladder a split chord is named against, top to bottom.
_VOICE_LADDER = [
    PartRole.SOPRANO, PartRole.ALTO, PartRole.TENOR,
    PartRole.BARITONE, PartRole.BASS,
]


def roles_for_split(ranges: list[tuple[int, int]]) -> list[PartRole]:
    """Name the voices of a split chord, highest first.

    Guessing each voice independently gives nonsense like "Soprano, Soprano 2,
    Alto, Baritone", because two neighbouring voices can easily sit in the same
    nominal range. Voices in a chord are strictly ordered, so the names must be
    too: this picks a strictly descending run through the ladder, choosing the
    run that best fits the actual pitches.
    """
    count = len(ranges)
    if count == 0:
        return []
    if count == 1:
        return [guess_role("", ranges[0])]

    centres = [(lo + hi) / 2.0 for lo, hi in ranges]
    ladder = _VOICE_LADDER
    rungs = len(ladder)
    if count > rungs:
        # More voices than names: label the ladder, then fall back to "other".
        head = roles_for_split(ranges[:rungs])
        return head + [PartRole.OTHER] * (count - rungs)

    canonical = _CANONICAL_SPLIT.get(count, [])

    def cost(voice: int, rung: int) -> float:
        lo, hi = ROLE_RANGES[ladder[rung]]
        distance = abs(centres[voice] - (lo + hi) / 2.0)
        # Convention first, tessitura second: a four-voice split is SATB unless
        # the pitches argue hard against it (a TTBB group still comes out low).
        if voice < len(canonical) and canonical[voice] == rung:
            distance -= _CONVENTION_BONUS
        return distance

    # dp[i][j] = best cost placing voice i on rung j, rungs strictly increasing.
    inf = math.inf
    dp = [[inf] * rungs for _ in range(count)]
    back = [[-1] * rungs for _ in range(count)]
    for j in range(rungs):
        dp[0][j] = cost(0, j)
    for i in range(1, count):
        best_prev, best_j = inf, -1
        for j in range(rungs):
            if j >= 1 and dp[i - 1][j - 1] < best_prev:
                best_prev, best_j = dp[i - 1][j - 1], j - 1
            if best_j >= 0:
                dp[i][j] = best_prev + cost(i, j)
                back[i][j] = best_j

    end = min(range(rungs), key=lambda j: dp[count - 1][j])
    chosen = [end]
    for i in range(count - 1, 0, -1):
        end = back[i][end]
        chosen.append(end)
    return [ladder[j] for j in reversed(chosen)]


# --------------------------------------------------------------------------
# Voice separation
# --------------------------------------------------------------------------
def _chord_groups(notes: list[Note]) -> list[list[Note]]:
    """Bucket notes whose onsets are within :data:`CHORD_EPSILON`."""
    groups: list[list[Note]] = []
    for note in sorted(notes, key=lambda n: (n.start_beat, -n.pitch)):
        if groups and abs(note.start_beat - groups[-1][0].start_beat) <= CHORD_EPSILON:
            groups[-1].append(note)
        else:
            groups.append([note])
    for g in groups:
        g.sort(key=lambda n: -n.pitch)   # highest voice first
    return groups


def split_voices(notes: list[Note], voice_count: int | None = None) -> list[list[Note]]:
    """Split polyphonic ``notes`` into ``voice_count`` monophonic lines.

    Voice 0 is the highest. When a chord has fewer notes than there are voices,
    the notes are assigned to the voices they are pitch-closest to, subject to
    voices never crossing -- which is exactly how choral parts behave.
    """
    groups = _chord_groups(notes)
    if not groups:
        return []
    n_voices = voice_count or max(len(g) for g in groups)
    n_voices = max(1, n_voices)

    voices: list[list[Note]] = [[] for _ in range(n_voices)]
    last_pitch: list[float | None] = [None] * n_voices
    last_end: list[float] = [-math.inf] * n_voices

    for group in groups:
        group = _thin(group, n_voices)
        k = len(group)
        if k == n_voices:
            assignment = list(range(n_voices))
        else:
            assignment = _best_assignment(group, last_pitch, last_end, n_voices)
        for note, voice in zip(group, assignment):
            voices[voice].append(note)
            last_pitch[voice] = note.pitch
            last_end[voice] = max(last_end[voice], note.end_beat)

    return [v for v in voices if v]


def _thin(group: list[Note], n: int) -> list[Note]:
    """At most ``n`` notes of a chord, keeping the outer voices.

    Taking the top ``n`` threw away the bass line whenever a chord had more
    notes than there are parts. A choir asked for two voices wants the top and
    the bottom, not the top two.
    """
    if len(group) <= n:
        return group
    if n <= 1:
        return [group[0]]
    step = (len(group) - 1) / (n - 1)
    return [group[int(round(i * step))] for i in range(n)]


#: What it costs to hand a note to a voice that is still singing. Higher than
#: any pitch distance, so a free voice always wins: a note starting under a
#: held one is a second singer, not the same one. Without this, an entrance
#: under a held note, a staggered entry or a rolled chord all piled into one
#: voice, and the held notes were then chopped back to nothing.
VOICE_BUSY_COST = 200.0
#: An overlap this short is legato, not a second voice.
VOICE_LEGATO_BEATS = 0.125


def _best_assignment(
    group: list[Note], last_pitch: list[float | None], last_end: list[float],
    n_voices: int,
) -> list[int]:
    """Choose strictly increasing voice indices for ``group`` (highest first).

    Cost is the pitch distance from each voice's previous note, plus a heavy
    penalty for a voice that has not finished its last note; a voice with no
    history costs its nominal range distance instead, so an empty inner voice
    is not free to grab a note it has no business singing.
    """
    k = len(group)
    inf = math.inf

    def cost(note: Note, voice: int) -> float:
        busy = last_end[voice] - note.start_beat > VOICE_LEGATO_BEATS
        penalty = VOICE_BUSY_COST if busy else 0.0
        prev = last_pitch[voice]
        if prev is not None:
            return abs(note.pitch - prev) + penalty
        role = _SATB_ORDER[voice] if voice < len(_SATB_ORDER) else PartRole.OTHER
        lo, hi = ROLE_RANGES.get(role, (0, 127))
        centre = (lo + hi) / 2.0
        # Deliberately expensive: a silent voice should not steal a note just
        # because the line happens to leap. A melody that jumps an octave is
        # still the same singer, and handing that note to another part is the
        # one thing that makes an import obviously wrong.
        return abs(note.pitch - centre) * 0.5 + 12.0 + penalty

    # dp[i][v] = cheapest way to place notes 0..i with note i on voice v.
    dp = [[inf] * n_voices for _ in range(k)]
    back = [[-1] * n_voices for _ in range(k)]
    for v in range(n_voices):
        dp[0][v] = cost(group[0], v)
    for i in range(1, k):
        best_prev, best_v = inf, -1
        for v in range(n_voices):
            # voices must increase, so note i can only sit below note i-1
            if v >= 1 and dp[i - 1][v - 1] < best_prev:
                best_prev, best_v = dp[i - 1][v - 1], v - 1
            if best_v >= 0:
                dp[i][v] = best_prev + cost(group[i], v)
                back[i][v] = best_v

    end = min(range(n_voices), key=lambda v: dp[k - 1][v])
    out = [end]
    for i in range(k - 1, 0, -1):
        end = back[i][end]
        out.append(end)
    return list(reversed(out))


def collapse_to_line(notes: list[Note]) -> list[Note]:
    """Reduce a track to the single line a person would sing.

    Where notes really do sound together, one of them is the line and the rest
    are harmony: keep the one nearest in pitch to what came before (the top
    note to begin with) and drop the others. Trimming them instead would leave
    the melody note crushed to nothing wherever a harmony note shared its
    onset. Legato overlaps are not chords and are left for
    :func:`enforce_monophony` to tidy.
    """
    if not notes:
        return []
    harmony = {id(n) for group in sounding_groups(notes) for n in group}
    if not harmony:
        return list(notes)

    kept: list[Note] = []
    line: float | None = None
    for group in _chord_groups(notes):                 # by onset, highest first
        real = [n for n in group if id(n) in harmony]
        if len(group) > 1 and len(real) > 1:
            note = min(
                real,
                key=lambda n: abs(n.pitch - line) if line is not None else -n.pitch,
            )
        else:
            note = group[0] if len(group) == 1 else max(group, key=lambda n: n.pitch)
        kept.append(note)
        # Notes grouped only because their onsets are close, yet not sounding
        # with the one kept, are not harmony at all: a grace note before the
        # beat, or a fast run. Dropping those lost real notes from the line.
        for other in group:
            if other is note or id(other) in harmony:
                continue
            if other.start_beat < note.end_beat and note.start_beat < other.end_beat:
                continue                              # genuinely on top of it
            kept.append(other)
        line = note.pitch
    return sorted(kept, key=lambda n: n.start_beat)


#: A note trimmed shorter than this is dropped rather than kept as a stub.
#: Matches what score_edit.normalise() deletes, so an import no longer reports
#: notes it is about to lose the first time the part is edited.
MIN_NOTE_BEATS = 1.0 / 64.0


def enforce_monophony(notes: list[Note], min_gap: float = 1e-4) -> list[Note]:
    """Trim overlaps so a part is strictly one note at a time.

    A note crushed to nothing by the one after it is removed. Leaving it as a
    0.0001-beat stub kept the import's note count looking right and then let
    the first edit to the part silently delete hundreds of them.
    """
    ordered = sorted(notes, key=lambda n: (n.start_beat, n.pitch))
    kept: list[Note] = []
    for note in ordered:
        while kept and kept[-1].end_beat > note.start_beat:
            previous = kept[-1]
            previous.end_beat = max(previous.start_beat + min_gap, note.start_beat)
            if previous.end_beat - previous.start_beat < MIN_NOTE_BEATS:
                kept.pop()
                continue
            break
        kept.append(note)
    return kept


# --------------------------------------------------------------------------
# Naming
# --------------------------------------------------------------------------
def guess_role(name: str, pitch_range: tuple[int, int]) -> PartRole:
    """Guess a part's role from its track name, falling back to its range."""
    for pattern, role in _ROLE_PATTERNS:
        if pattern.search(name or ""):
            return role

    lo, hi = pitch_range
    centre = (lo + hi) / 2.0
    best, best_cost = PartRole.OTHER, math.inf
    for role, (rlo, rhi) in ROLE_RANGES.items():
        if role in (PartRole.VOCAL_PERCUSSION, PartRole.VOCAL_BASS):
            continue
        rcentre = (rlo + rhi) / 2.0
        # Penalise both a distant centre and notes outside the role's range.
        cost = abs(centre - rcentre) + max(0, rlo - lo) + max(0, hi - rhi)
        if cost < best_cost:
            best, best_cost = role, cost
    return best


def _unique(name: str, used: set[str]) -> str:
    if name not in used:
        used.add(name)
        return name
    i = 2
    while f"{name} {i}" in used:
        i += 1
    used.add(f"{name} {i}")
    return f"{name} {i}"


# --------------------------------------------------------------------------
# Building parts
# --------------------------------------------------------------------------
@dataclass
class TrackPlan:
    """The user's decision about one imported MIDI track."""

    track_index: int
    include: bool = True
    voice_count: int = 1        # 1 = keep as-is; >1 = split into that many voices
    name: str = ""
    role: PartRole | None = None
    #: Why the suggested voice count is what it is, shown in the import dialog.
    note: str = ""
    #: One imported track made of several pieces (see :mod:`acapella.midi.grouping`): each piece is
    #: (track index, voices that track is split into, which of them -- 0 = top). Empty = the classic plan:
    #: ``track_index`` split into ``voice_count`` parts.
    sources: list = field(default_factory=list)
    #: Where the pieces sound at once: "top" keeps the highest note, "nearest" the one nearest the line.
    keep: str = "nearest"
    #: Semitones every note of the row moves by when imported: a band arrangement's line moved into a
    #: singer's range (whole octaves), plus the song's transposition when its melody would not fit.
    shift: int = 0


#: Below this share of notes in chords, a track is treated as a single line
#: that happens to have a few harmony notes in it.
MOSTLY_ONE_LINE = 0.25


def plan_for(imported: MidiImport) -> list[TrackPlan]:
    """Propose a sensible import plan the user can then adjust.

    A part is one singer, so the question for each track is "how many people
    sing this?" -- not "how many notes overlap anywhere in it".
    """
    plans: list[TrackPlan] = []
    for raw in imported.musical_tracks():
        if raw.is_drums:
            # A kit is not a part. Offered, but off, so it cannot be split into
            # "voices" and handed to the singers.
            plans.append(TrackPlan(
                track_index=raw.index, include=False, voice_count=1, name=raw.name,
                role=PartRole.VOCAL_PERCUSSION,
                note="drums (MIDI channel 10) -- off unless you want them",
            ))
            continue
        poly = raw.polyphony
        share = raw.chord_fraction()
        voices, note = 1, ""
        if poly > 1 and share < MOSTLY_ONE_LINE:
            # A melody with the odd harmony note is still a melody. Splitting
            # it would hand half the tune to a second part; the few overlaps
            # are trimmed instead.
            note = f"one line, {share * 100:.0f}% of notes in chords"
        elif poly > 1:
            voices = poly
            note = f"{poly} voices, {share * 100:.0f}% of notes in chords"
        plans.append(
            TrackPlan(
                track_index=raw.index,
                include=True,
                voice_count=voices,
                name=raw.name,
                role=guess_role(raw.name, raw.pitch_range()),
                note=note,
            )
        )
    return plans


def split_preview(raw: RawTrack, voice_count: int) -> list[tuple[str, int, int, int]]:
    """What a split would produce: (name, notes, lowest, highest) per voice.

    Works on copies, so the dialog can show the result of every setting the
    user tries without touching the imported score.
    """
    import copy

    notes = copy.deepcopy(list(raw.notes))
    if voice_count > 1:
        voices = [enforce_monophony(v) for v in split_voices(notes, voice_count)]
        names = [
            role.value.replace("_", " ").title()
            for role in roles_for_split(
                [(min(n.pitch for n in v), max(n.pitch for n in v)) for v in voices]
            )
        ]
    else:
        voices = [enforce_monophony(collapse_to_line(notes))]
        names = [raw.name or "Part"]
    return [
        (names[i], len(v), min(n.pitch for n in v), max(n.pitch for n in v))
        for i, v in enumerate(voices) if v
    ]


def build_parts(imported: MidiImport, plans: list[TrackPlan]) -> list[ScorePart]:
    """Apply ``plans`` to produce the project's monophonic score parts."""
    by_index: dict[int, RawTrack] = {t.index: t for t in imported.tracks}
    used_names: set[str] = set()
    parts: list[ScorePart] = []

    for plan in plans:
        if not plan.include:
            continue
        if plan.sources:
            from .grouping import plan_notes

            notes = plan_notes(imported, plan).notes
            raw = by_index.get(plan.sources[0][0])
            if not notes or raw is None:
                continue
            label = plan.name or raw.name or f"Track {raw.index}"
            role = plan.role or guess_role(label, (min(n.pitch for n in notes), max(n.pitch for n in notes)))
            parts.append(ScorePart(
                id=new_id("part"), name=_unique(label, used_names), role=role, notes=notes,
                channel=min(raw.channels) if raw.channels else 0, source_track=raw.index,
                voice_index=plan.sources[0][2], color=ROLE_COLORS.get(role, "#8B5CFF")))
            continue
        raw = by_index.get(plan.track_index)
        if raw is None or not raw.notes:
            continue

        import copy

        # Copies: splitting and monophony trim notes in place, and the imported
        # file must come out of this unchanged so it can be built again.
        source = copy.deepcopy(list(raw.notes))
        if plan.voice_count > 1:
            voices = split_voices(source, plan.voice_count)
        else:
            voices = [enforce_monophony(collapse_to_line(source))]
        voices = [enforce_monophony(v) for v in voices]
        if plan.shift:
            for v in voices:
                for n in v:
                    n.pitch = max(0, min(127, n.pitch + plan.shift))

        split_roles = (
            roles_for_split([
                (min(n.pitch for n in v), max(n.pitch for n in v)) for v in voices
            ])
            if len(voices) > 1 else []
        )

        for vi, notes in enumerate(voices):
            base = plan.name or raw.name or f"Track {raw.index}"
            if len(voices) > 1:
                role = split_roles[vi]
                label = f"{base} - {role.value.title()}" if base else role.value.title()
            else:
                role = plan.role or guess_role(base, raw.pitch_range())
                label = base

            parts.append(
                ScorePart(
                    id=new_id("part"),
                    name=_unique(label, used_names),
                    role=role,
                    notes=notes,
                    channel=min(raw.channels) if raw.channels else 0,
                    source_track=raw.index,
                    voice_index=vi,
                    color=ROLE_COLORS.get(role, "#8B5CFF"),
                )
            )

    return parts


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
_SECTION_PALETTE = [
    "#3c4557", "#4a3f5c", "#3f5c4a", "#5c503f", "#3f4f5c", "#5c3f4a", "#47543c",
]


def sections_from_markers(
    markers: list[Marker], tempo_map: TempoMap, song_end_beat: float
) -> list[Section]:
    """One section per marker, each running to the next marker."""
    marks = sorted(markers, key=lambda m: m.beat)
    out: list[Section] = []
    for i, m in enumerate(marks):
        end = marks[i + 1].beat if i + 1 < len(marks) else song_end_beat
        if end <= m.beat:
            continue
        out.append(
            Section(
                id=new_id("sec"),
                name=m.name or f"Section {i + 1}",
                start_beat=m.beat,
                end_beat=end,
                color=_SECTION_PALETTE[i % len(_SECTION_PALETTE)],
            )
        )
    return out


def sections_from_rests(
    parts: list[ScorePart],
    tempo_map: TempoMap,
    song_end_beat: float,
    min_rest_beats: float = 2.0,
    min_section_bars: int = 4,
) -> list[Section]:
    """Fall back to splitting where every part rests together for a while."""
    if not parts:
        return []
    events = sorted(
        (n.start_beat, n.end_beat) for p in parts for n in p.notes
    )
    if not events:
        return []

    boundaries: list[float] = [events[0][0]]
    cursor = events[0][1]
    for start, end in events[1:]:
        if start - cursor >= min_rest_beats:
            boundaries.append(start)
        cursor = max(cursor, end)
    boundaries.append(song_end_beat)

    # Merge anything shorter than the minimum length into its predecessor.
    min_beats = min_section_bars * tempo_map.beats_per_bar(0)
    merged = [boundaries[0]]
    for b in boundaries[1:-1]:
        if b - merged[-1] >= min_beats:
            merged.append(b)
    merged.append(boundaries[-1])

    out: list[Section] = []
    for i in range(len(merged) - 1):
        bar, _ = tempo_map.beat_to_bar(merged[i])
        out.append(
            Section(
                id=new_id("sec"),
                name=f"Section {i + 1} (bar {bar + 1})",
                start_beat=merged[i],
                end_beat=merged[i + 1],
                color=_SECTION_PALETTE[i % len(_SECTION_PALETTE)],
            )
        )
    return out


def auto_sections(
    imported: MidiImport, parts: list[ScorePart], tempo_map: TempoMap
) -> list[Section]:
    """Named sections: from section marks in the file, else from the music itself
    (core/form.py: phrases, repetition and lyrics -> Intro, Verse, Chorus, Bridge...),
    else markers as they are, else rests, else one section."""
    end = max(imported.end_beat(), max((p.end_beat() for p in parts), default=0.0))
    if end <= 0:
        return []
    try:
        from ..core import form

        named = form.detect(parts, tempo_map, end, list(imported.markers))
        if len(named) >= 2:
            return named
    except Exception:  # noqa: BLE001 - analysis is a nicety; the import must still work
        pass
    named_marks = [m for m in imported.markers if m.name.strip() not in ("", "|")]
    if named_marks:
        secs = sections_from_markers(named_marks, tempo_map, end)
        if secs:
            return secs
    secs = sections_from_rests(parts, tempo_map, end)
    if secs:
        return secs
    return [Section(id=new_id("sec"), name="Whole song", start_beat=0.0, end_beat=end)]
