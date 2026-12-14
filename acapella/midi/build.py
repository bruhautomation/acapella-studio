"""Turn a parsed MIDI import into a ready-to-record project."""
from __future__ import annotations

from ..core.model import (
    Bus,
    PartRole,
    Project,
    ROLE_COLORS,
    Score,
    Track,
)
from ..core.session import Session
from ..util.ids import new_id
from .band import key_shift
from .importer import MidiImport
from .parts import TrackPlan, auto_sections, build_parts, plan_for

#: Roles that belong on the blend bus rather than straight to master.
_CHOIR_ROLES = {
    PartRole.SOPRANO,
    PartRole.ALTO,
    PartRole.TENOR,
    PartRole.BARITONE,
    PartRole.BASS,
    PartRole.HARMONY,
}


def apply_import(
    session: Session,
    imported: MidiImport,
    plans: list[TrackPlan] | None = None,
    *,
    input_channels: int = 2,
    make_sections: bool = True,
    drums_to_beatbox: bool = False,
) -> Project:
    """Replace the session's score, tracks and sections from ``imported``.

    Existing takes and clips are left alone -- re-importing an updated score
    should not throw away recorded audio. ``drums_to_beatbox`` puts the file's
    drum part (MIDI channel 10) on a beat track as Beat Box patterns.
    """
    plans = plans if plans is not None else plan_for(imported)
    parts = build_parts(imported, plans)
    add_words(imported, parts)

    project = session.project
    session.begin("import MIDI")

    project.score = Score(
        tempo_map=imported.tempo_map,
        parts=parts,
        markers=list(imported.markers),
        key_root=(imported.key_root + key_shift(plans)) % 12,     # a band song moved to suit the lead
        key_mode=imported.key_mode,
        source_file=imported.path,
        ticks_per_beat=imported.ticks_per_beat,
    )

    choir_bus = next((b for b in project.buses if b.name == "Choir"), None)
    if choir_bus is None:
        choir_bus = Bus(id=new_id("bus"), name="Choir", color="#3f5c4a")
        project.buses.append(choir_bus)

    # Keep any track the user already recorded on, matched by part name.
    existing_by_name = {t.name: t for t in project.tracks}
    tracks: list[Track] = []
    for i, part in enumerate(parts):
        track = existing_by_name.get(part.name)
        if track is None:
            track = Track(
                id=new_id("trk"),
                name=part.name,
                role=part.role,
                color=ROLE_COLORS.get(part.role, "#8B5CFF"),
                input_channel=i % max(1, input_channels),
                output=choir_bus.id if part.role in _CHOIR_ROLES else "master",
            )
        else:
            track.role = part.role
            track.color = ROLE_COLORS.get(part.role, track.color)
        track.part_id = part.id
        tracks.append(track)

    # Anything that was recorded but has no matching part any more is kept,
    # unassigned, so audio is never silently dropped.
    for track in project.tracks:
        if track not in tracks:
            if any(c.track_id == track.id for c in project.clips) or \
                    any(c.track_id == track.id for c in project.pattern_clips):   # a beat track's patterns too
                track.part_id = ""
                tracks.append(track)
    project.tracks = tracks

    if drums_to_beatbox:
        add_drum_patterns(project, imported)

    if make_sections and not project.sections:
        project.sections = auto_sections(imported, parts, imported.tempo_map)

    if not project.name or project.name == "Untitled Song":
        from pathlib import Path

        project.name = Path(imported.path).stem or project.name

    # A pickup in the file: the song moves so the pickup ends a whole bar 1 (nothing comes before bar 1).
    from ..core.studio_common import bar_one_on_beat_zero

    bar_one_on_beat_zero(project)
    session.commit("import")
    return project


#: The beat track an import's drum part goes on. Importing again replaces what is on it.
DRUM_TRACK = "Beat Box (MIDI drums)"


def add_drum_patterns(project: Project, imported: MidiImport) -> int:
    """The file's drums as Beat Box patterns on their own beat track. Returns the patterns made (0 when
    the file has no drums)."""
    from .drum_patterns import drum_blocks
    from ..core.model import PatternClip

    drums = [t for t in imported.tracks if t.is_drums and t.notes]
    blocks = drum_blocks(drums, project.score.tempo_map) if drums else []
    if not blocks:
        return 0
    track = next((t for t in project.tracks if t.kind == "beat" and t.name == DRUM_TRACK), None)
    if track is None:
        track = Track(id=new_id("trk"), name=DRUM_TRACK, role=PartRole.VOCAL_PERCUSSION,
                      color=blocks[0].pattern.color, kind="beat")
        track.guide_enabled = False
        project.tracks.append(track)
    else:                                   # a re-import: its old drum patterns go, nothing else does
        old = {c.pattern_id for c in project.pattern_clips if c.track_id == track.id}
        project.pattern_clips = [c for c in project.pattern_clips if c.track_id != track.id]
        still = {c.pattern_id for c in project.pattern_clips}
        project.patterns = [p for p in project.patterns if p.id not in old or p.id in still]
    made = list({id(b.pattern): b.pattern for b in blocks}.values())
    project.patterns.extend(made)
    for b in blocks:
        project.pattern_clips.append(PatternClip(track_id=track.id, pattern_id=b.pattern.id,
                                                 start_beat=b.start, length_beats=b.length))
    return len(made)


def add_words(imported: MidiImport, parts) -> str:
    """A band song's words go on its Lead: the file's own lyrics, else another version's or a library
    carol's lined up with the tune (:mod:`acapella.midi.words`). The other rows lose any text the file's
    instrument tracks carried (chord names, karaoke syllables on a piano). Returns where the words came
    from, "" when the song has none."""
    from .band import is_band
    from .words import fill_lead

    lead = next((p for p in parts if p.role == PartRole.LEAD), None)
    if lead is None or not is_band(imported):
        return ""
    for part in parts:
        for note in part.notes:
            note.lyric = ""
    return fill_lead(imported, sorted(lead.notes, key=lambda n: n.start_beat))
