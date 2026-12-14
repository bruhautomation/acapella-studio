"""Editing the song's sections.

Sections are treated as a contiguous run of spans, the way a song's structure
actually behaves: dragging the line between the verse and the chorus moves the
end of one and the start of the other together, so the arrangement can never
end up with a hole in it or two sections claiming the same bar.
"""
from __future__ import annotations

from ..util.ids import new_id
from .model import Project, Section
from .timebase import TempoMap

#: A section may not be shortened past this, in beats. A quarter of a beat,
#: not a whole bar: a section that has to start on a bar line cannot be drawn
#: around a pickup, a lead-in or a half-bar turnaround.
MIN_LENGTH = 0.25

_PALETTE = [      # muted tints of the logo's layers, quiet enough to sit behind the parts
    "#3A3550", "#4A3344", "#4A3A33", "#33404F", "#3D334F", "#2F4446", "#45394A",
]


def next_colour(project: Project) -> str:
    return _PALETTE[len(project.sections) % len(_PALETTE)]


def snap_beat(tempo_map: TempoMap, beat: float, division: int = 0) -> float:
    """Snap to a bar line (``division`` 0) or to a note division within the bar."""
    beat = max(0.0, beat)
    bar, offset = tempo_map.beat_to_bar(beat)
    bar_start = tempo_map.bar_to_beat(bar)
    span = tempo_map.beats_per_bar(bar)
    if division <= 0:
        return bar_start if offset < span / 2 else tempo_map.bar_to_beat(bar + 1)
    step = 4.0 / division
    steps = round(offset / step)
    return min(bar_start + steps * step, tempo_map.bar_to_beat(bar + 1))


def ordered(project: Project) -> list[Section]:
    return sorted(project.sections, key=lambda s: s.start_beat)


def neighbours(project: Project, section: Section) -> tuple[Section | None, Section | None]:
    """(previous, next) in time order."""
    items = ordered(project)
    index = next((i for i, s in enumerate(items) if s.id == section.id), -1)
    if index < 0:
        return None, None
    before = items[index - 1] if index > 0 else None
    after = items[index + 1] if index + 1 < len(items) else None
    return before, after


def move_boundary(project: Project, section_id: str, edge: str, beat: float) -> bool:
    """Drag one edge of a section, carrying its neighbour with it.

    Returns True when something moved.
    """
    section = project.section_by_id(section_id)
    if section is None:
        return False
    before, after = neighbours(project, section)
    beat = max(0.0, beat)

    if edge == "start":
        upper = section.end_beat - MIN_LENGTH
        lower = (before.start_beat + MIN_LENGTH) if before else 0.0
        if before is not None and abs(before.end_beat - section.start_beat) >= 1e-6:
            lower = max(lower, min(before.end_beat, section.start_beat))   # not joined: stop at its end, never overlap it
        beat = min(max(beat, lower), upper)
        if abs(beat - section.start_beat) < 1e-9:
            return False
        if before is not None and abs(before.end_beat - section.start_beat) < 1e-6:
            before.end_beat = beat
        section.start_beat = beat
        return True

    lower = section.start_beat + MIN_LENGTH
    upper = (after.end_beat - MIN_LENGTH) if after else max(beat, lower)
    if after is not None and abs(after.start_beat - section.end_beat) >= 1e-6:
        upper = min(upper, max(after.start_beat, section.end_beat))      # not joined: stop at its start
    beat = min(max(beat, lower), upper)
    if abs(beat - section.end_beat) < 1e-9:
        return False
    if after is not None and abs(after.start_beat - section.end_beat) < 1e-6:
        after.start_beat = beat
    section.end_beat = beat
    return True


def split_point(tempo_map: TempoMap, section: Section, beat: float,
                division: int = 0) -> tuple[float | None, str]:
    """Where a split at ``beat`` should land, or None and why it cannot.

    Tries the requested grid first (a bar line, by default), then the beat grid,
    then the playhead itself: on a one-bar section the nearest bar line is
    always one of its own edges, which used to make Split silently do nothing.
    """
    lo, hi = section.start_beat + MIN_LENGTH, section.end_beat - MIN_LENGTH
    if not (section.start_beat < beat < section.end_beat):
        return None, f"the playhead is not inside '{section.name}'"
    if hi < lo:
        return None, f"'{section.name}' is too short to split"
    tries = [snap_beat(tempo_map, beat, division)]
    if division <= 0 or division > 4:
        tries.append(snap_beat(tempo_map, beat, 4))
    tries.append(beat)
    for candidate in tries:
        if lo - 1e-9 <= candidate <= hi + 1e-9:
            return candidate, ""
    return None, f"the playhead is at the edge of '{section.name}'"


def split(project: Project, section_id: str, beat: float, name: str = "") -> Section | None:
    """Cut a section in two at ``beat``. The second half is the new one."""
    section = project.section_by_id(section_id)
    if section is None:
        return None
    if not (section.start_beat + MIN_LENGTH <= beat <= section.end_beat - MIN_LENGTH):
        return None

    tail = Section(
        id=new_id("sec"),
        name=name or f"{section.name} (2)",
        start_beat=beat,
        end_beat=section.end_beat,
        color=next_colour(project),
    )
    section.end_beat = beat
    project.sections.append(tail)
    reassign_clips(project)
    return tail


def merge_with_next(project: Project, section_id: str) -> bool:
    """Absorb the following section into this one."""
    section = project.section_by_id(section_id)
    if section is None:
        return False
    _before, after = neighbours(project, section)
    if after is None:
        return False
    section.end_beat = max(section.end_beat, after.end_beat)
    _drop(project, after)
    reassign_clips(project)
    return True


def add_after(project: Project, section_id: str | None, tempo_map: TempoMap,
              bars: int = 4, name: str = "New section") -> Section | None:
    """Add a section after ``section_id`` (or at the end of the song).

    The music never moves, so the later sections must not either: pushing them
    back used to leave every label after the new one sitting over the wrong
    bars ("Chorus" over silence, the new section over the chorus). So:

    - after the last section, or into a gap, it takes ``bars`` bars (or the gap);
    - between two touching sections it takes the tail of the chosen one, at most
      half of it, cut on a bar line where one fits.

    Inserting empty time into the song is a different command.
    """
    items = ordered(project)
    anchor = project.section_by_id(section_id or "") or (items[-1] if items else None)
    start = anchor.end_beat if anchor else 0.0
    bar, _ = tempo_map.beat_to_bar(start)
    length = max(MIN_LENGTH, sum(
        tempo_map.beats_per_bar(bar + i) for i in range(max(1, bars))
    ))

    later = [s for s in items if s.start_beat >= start - 1e-9 and s is not anchor]
    gap = (later[0].start_beat - start) if later else length
    if gap >= MIN_LENGTH:
        end = start + min(gap, length)             # room already, or nothing after
    else:
        # Touching the next section: carve the new one out of the anchor's tail.
        half = anchor.start_beat + (anchor.end_beat - anchor.start_beat) / 2
        cut, _why = split_point(tempo_map, anchor, max(anchor.end_beat - length, half))
        if cut is None:
            return None
        return split(project, anchor.id, cut, name)

    section = Section(
        id=new_id("sec"), name=name, start_beat=start, end_beat=end,
        color=next_colour(project),
    )
    project.sections.append(section)
    reassign_clips(project)
    return section


def remove(project: Project, section_id: str) -> bool:
    """Delete a section, giving its span to the previous one so no gap is left."""
    section = project.section_by_id(section_id)
    if section is None:
        return False
    before, after = neighbours(project, section)
    if before is not None:
        before.end_beat = max(before.end_beat, section.end_beat)
    elif after is not None:
        after.start_beat = min(after.start_beat, section.start_beat)
    _drop(project, section)
    reassign_clips(project)
    return True


def _drop(project: Project, section: Section) -> None:
    project.sections = [s for s in project.sections if s.id != section.id]
    project.progress.pop(section.id, None)


def reassign_clips(project: Project) -> None:
    """File every clip under the section its first beat is in.

    By range, not by "mostly covers": a 16-18.4 chorus retake that ran into a
    long count-in got filed under the verse, because more of it sat there. A
    clip now starts where recording was meant to start (the count-in stays in
    the file as a handle), so its start is the honest answer. A clip whose take
    was recorded for a section it still overlaps keeps that section -- older
    clips still start in their count-in, and that is a fact about the recording.

    Takes keep the section they were recorded for while it still exists.
    """
    items = ordered(project)
    tm = project.score.tempo_map
    by_id = {s.id: s for s in items}
    for clip in project.clips:
        take = project.take_by_id(clip.take_id) if clip.take_id else None
        meant = by_id.get(take.section_id) if take is not None else None
        end = project.clip_end_beat(clip)
        if meant is not None and min(end, meant.end_beat) - max(clip.start_beat, meant.start_beat) > 1e-6:
            clip.section_id = meant.id
            continue
        here = project.section_at(clip.start_beat)
        clip.section_id = here.id if here is not None else _best_section(
            project, items, clip.start_beat, end)
    known = {s.id for s in items}
    for take in project.takes:
        if take.section_id in known:
            continue
        end = tm.time_to_beat(tm.beat_to_time(take.start_beat) + take.duration)
        take.section_id = _best_section(project, items, take.start_beat, end)


def _best_section(project: Project, items: list[Section], start: float,
                  end: float) -> str:
    best, overlap = None, 0.0
    for section in items:
        shared = min(end, section.end_beat) - max(start, section.start_beat)
        if shared > overlap:
            best, overlap = section, shared
    if best is None:
        found = project.section_at(start)
        return found.id if found else ""
    return best.id


def fit_to_song(project: Project, tempo_map: TempoMap) -> None:
    """Stretch the last section so the whole song is covered."""
    items = ordered(project)
    if not items:
        return
    end = max(project.score.end_beat(), items[-1].end_beat)
    if end > items[-1].end_beat:
        items[-1].end_beat = end
