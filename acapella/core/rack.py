"""The step sequencer's rack: rows of sounds by steps, FL's Channel Rack for a cappella.

A :class:`~acapella.core.model.Rack` is a named step pattern. Its rows are

* the built-in beatbox kit (kick, snare, hat, open hat),
* the pads of a sampler track (each pad a MIDI note -- the vocal sampler's slices),
* any instrument track (one row; each step can have its own pitch).

The steps are not stored twice. Every row writes ordinary notes into one ordinary
:class:`~acapella.core.model.Pattern` per track it plays (``rack.members``), so

* the piano roll opens those patterns and edits the very notes the grid shows,
* the renderer plays them as it plays any painted pattern, and on the real-time
  engine an instrument or pad row's edit is sent as live MIDI at once
  (``Studio.request_render`` -> ``SceneSync.sync_live``),
* dropping the rack into the song paints one pattern clip per member track.

Kit rows are notes too, at General MIDI drum pitches (``dsp.patterns.KIT_PITCH``),
in a pattern of kind ``"kit"`` that ``dsp.patterns.render_clip`` plays through the
kit's sounds on a beat track.

A step is a note that starts on the row's grid line. A row shorter than the
pattern (``row.steps``) repeats inside it: its notes are written out at every
repeat, and a cell reads as on when any repeat holds a note on that step. Velocity,
pitch and probability live on the notes; mute, solo and level live in the member
pattern's ``row_mix`` and are applied where the pattern is played, so muting a row
never touches its notes.

Every change here is one undo step.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from ..util.serial import to_jsonable
from .model import Note, Pattern, PatternClip, PartRole, Rack, RackRow, new_id

#: What the step count box offers (FL's channel rack goes from a few steps up).
MIN_STEPS, MAX_STEPS = 8, 64
DEFAULT_STEPS = 16
#: Step sizes a rack or a row can use, as notes to a whole note.
DIVISIONS = (4, 8, 16, 32)
#: The member key of the kit pattern: it is placed on a beat track chosen at drop time.
KIT = "kit"
#: The lanes a step carries besides on/off.
LANES = ("velocity", "pitch", "probability")
DEFAULT_VELOCITY = 100
#: Pads offered for a sampler track until its module says what it holds.
GENERIC_PADS = 16
PAD_BASE = 36

KIT_ROWS = (("kick", "Kick"), ("snare", "Snare"), ("hat", "Hi-hat"), ("open_hat", "Open hat"))


def kit_pitch(lane: str) -> int:
    from ..dsp.patterns import KIT_PITCH

    return KIT_PITCH[lane]


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def length_beats(rack: Rack) -> float:
    return rack.steps * 4.0 / max(1, int(rack.division))


def row_division(rack: Rack, row: RackRow) -> int:
    return int(row.division or rack.division)


def step_beats(rack: Rack, row: RackRow) -> float:
    return 4.0 / max(1, row_division(rack, row))


def row_steps(rack: Rack, row: RackRow) -> int:
    """How many cells the row shows: its own cycle, else the pattern's length in its steps."""
    if row.steps:
        return int(row.steps)
    return max(1, int(math.floor(length_beats(rack) / step_beats(rack, row) + 1e-6)))


def row_key(row: RackRow) -> str:
    return "*" if row.kind == "instrument" else str(int(row.pitch))


def member_key(row: RackRow) -> str:
    return KIT if row.kind == "kit" else row.track_id


# ----------------------------------------------------------------------------
# rows a rack can hold
# ----------------------------------------------------------------------------
@dataclass
class Candidate:
    kind: str
    track_id: str
    pitch: int
    name: str


def is_sampler(track) -> bool:
    return getattr(getattr(track, "instrument", None), "kind", "") == "sampler"


def sampler_pads(track) -> list[tuple[int, str]]:
    """(MIDI note, name) per pad of a sampler track.

    The vocal sampler (the engine session's ``acapella.dsp.sampler``) says what it
    holds; until it exists, or for a sampler it cannot read, 16 pads on notes
    36-51, the General MIDI drum convention every pad controller uses.
    """
    try:
        from ..dsp import sampler  # type: ignore[attr-defined]

        pads = [(int(n), str(name)) for n, name in sampler.pads(track)]
        if pads:
            return pads
    except Exception:  # noqa: BLE001 - not there yet, or not readable: generic pads
        pass
    return [(PAD_BASE + i, f"Pad {i + 1}") for i in range(GENERIC_PADS)]


def home_pitch(project, track) -> int:
    """Where an instrument row's steps start: the middle of what the track plays, else
    middle C (an octave lower for a bass)."""
    part = project.part_for_track(track)
    pitches = sorted(n.pitch for n in (part.notes if part is not None else []))
    if pitches:
        return int(pitches[len(pitches) // 2])
    return 48 if track.role in (PartRole.BASS,) else 60


def candidates(project) -> list[Candidate]:
    """Every row the project can offer: the kit, each sampler pad, each instrument."""
    out = [Candidate("kit", "", kit_pitch(lane), name) for lane, name in KIT_ROWS]
    for track in project.tracks:
        if getattr(track, "kind", "voice") != "instrument":
            continue
        if is_sampler(track):
            out += [Candidate("pad", track.id, n, f"{track.name}: {name}") for n, name in sampler_pads(track)]
        else:
            out.append(Candidate("instrument", track.id, home_pitch(project, track), track.name))
    return out


def default_rows(project) -> list[RackRow]:
    """A new rack's rows: the kit, the first four pads of each sampler (+ Row adds more),
    each instrument."""
    rows = []
    per_track: dict[str, int] = {}
    for c in candidates(project):
        if c.kind == "pad":
            per_track[c.track_id] = per_track.get(c.track_id, 0) + 1
            if per_track[c.track_id] > 4:
                continue
        rows.append(RackRow(kind=c.kind, track_id=c.track_id, pitch=c.pitch, name=c.name))
    return rows


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
def member(project, rack: Rack, row: RackRow) -> Pattern | None:
    pid = rack.members.get(member_key(row))
    return project.pattern_by_id(pid) if pid else None


def _row_notes(pattern: Pattern | None, row: RackRow) -> list[Note]:
    if pattern is None:
        return []
    if row.kind == "instrument":
        return list(pattern.notes)
    return [n for n in pattern.notes if int(n.pitch) == int(row.pitch)]


def _step_of(rack: Rack, row: RackRow, beat: float) -> int | None:
    """The row step a note starting at ``beat`` sits on (mod the row's cycle), or None if
    it is off the row's grid (a note moved by hand in the piano roll still plays)."""
    sb = step_beats(rack, row)
    index = beat / sb
    k = int(round(index))
    if abs(index - k) > 0.25:
        return None
    return k % row_steps(rack, row)


def cells(project, rack: Rack, row: RackRow) -> dict[int, Note]:
    """The row's steps that are on, each with the note that speaks for it (the first)."""
    out: dict[int, Note] = {}
    for note in sorted(_row_notes(member(project, rack, row), row), key=lambda n: n.start_beat):
        if note.start_beat >= length_beats(rack) - 1e-9:
            continue                                       # past the end: kept, not shown
        k = _step_of(rack, row, note.start_beat)
        if k is not None and k not in out:
            out[k] = note
    return out


def find(project, rack_id: str, row_id: str = "") -> tuple[Rack | None, RackRow | None]:
    rack = project.rack_by_id(rack_id)
    if rack is None:
        return None, None
    return rack, next((r for r in rack.rows if r.id == row_id), None)


def rack_for_pattern(project, pattern_id: str) -> Rack | None:
    return next((r for r in project.racks if pattern_id in r.members.values()), None)


# ----------------------------------------------------------------------------
# editing (each public function is one undo step)
# ----------------------------------------------------------------------------
def _edit(studio, label: str, run) -> bool:
    studio.session.begin(label)
    try:
        changed = bool(run())
    except Exception:
        studio.session.cancel()
        raise
    if not changed:
        studio.session.cancel()
        return False
    studio.session.commit("patterns")
    studio.emit("patterns")
    studio.request_render(label)
    return True


def _ensure_member(studio, rack: Rack, row: RackRow) -> Pattern:
    project = studio.project
    key = member_key(row)
    pattern = project.pattern_by_id(rack.members.get(key, ""))
    if pattern is None:
        if row.kind == "kit":
            name = f"{rack.name} · Beat"
        else:
            track = project.track_by_id(row.track_id)
            name = f"{rack.name} · {track.name if track else 'Notes'}"
        pattern = Pattern(name=name, kind="kit" if row.kind == "kit" else "notes", color=rack.color)
        project.patterns.append(pattern)
        rack.members[key] = pattern.id
    _shape(project, rack, pattern)
    return pattern


def _shape(project, rack: Rack, pattern: Pattern) -> None:
    """Keep a member pattern's length, grid and swing with its rack's."""
    beats = length_beats(rack)
    bpb = float(project.score.tempo_map.beats_per_bar(0)) or 4.0
    pattern.beats_per_bar = bpb
    pattern.bars = max(1, int(math.ceil(beats / bpb - 1e-9)))
    pattern.length = 0.0 if abs(pattern.bars * bpb - beats) < 1e-9 else beats
    pattern.grid_division = int(rack.division)
    pattern.swing = float(rack.swing)


def _sync_mix(project, rack: Rack) -> None:
    """Each member pattern's row_mix and solo_elsewhere from the rows."""
    any_solo = any(r.solo for r in rack.rows)
    for key, pid in rack.members.items():
        pattern = project.pattern_by_id(pid)
        if pattern is None:
            continue
        rows = [r for r in rack.rows if member_key(r) == key]
        mix = {}
        for r in rows:
            if r.mute or r.solo or abs(r.volume - 1.0) > 1e-9:
                mix[row_key(r)] = {"gain": round(float(r.volume), 4), "mute": bool(r.mute), "solo": bool(r.solo)}
        if any(r.solo for r in rows):
            # A soloed pattern plays only its soloed rows: everything else is listed so it sits out.
            for r in rows:
                mix.setdefault(row_key(r), {"gain": round(float(r.volume), 4), "mute": bool(r.mute), "solo": False})
        pattern.row_mix = mix
        pattern.solo_elsewhere = bool(any_solo and not any(r.solo for r in rows))


def _repeats(rack: Rack, row: RackRow, k: int) -> list[float]:
    """Every start (beats) at which step ``k`` of the row sounds inside the pattern."""
    sb = step_beats(rack, row)
    cycle = row_steps(rack, row) * sb
    total = length_beats(rack)
    out, t = [], k * sb
    while t < total - 1e-9:
        out.append(t)
        if not row.steps:
            break
        t += cycle
    return out


def _clear_step(pattern: Pattern, rack: Rack, row: RackRow, k: int) -> bool:
    gone = {n.id for n in _row_notes(pattern, row) if _step_of(rack, row, n.start_beat) == k
            and n.start_beat < length_beats(rack) - 1e-9}
    if gone:
        pattern.notes = [n for n in pattern.notes if n.id not in gone]
    return bool(gone)


def _write_step(pattern: Pattern, rack: Rack, row: RackRow, k: int, velocity: int, pitch: int,
                probability: float, gate: float = 1.0) -> None:
    sb = step_beats(rack, row)
    for t in _repeats(rack, row, k):
        pattern.notes.append(Note(start_beat=t, end_beat=t + sb * max(0.05, gate), pitch=int(pitch),
                                  velocity=int(np.clip(velocity, 1, 127)), probability=float(probability)))
    pattern.notes.sort(key=lambda n: (n.start_beat, n.pitch))


def set_steps(studio, rack_id: str, row_id: str, steps, on: bool) -> bool:
    """Turn a run of a row's steps on or off: a click, or a drag's paint, as one undo step."""
    project = studio.project
    rack, row = find(project, rack_id, row_id)
    if row is None:
        return False
    wanted = sorted({int(s) for s in steps if 0 <= int(s) < row_steps(rack, row)})
    if not wanted:
        return False

    def run() -> bool:
        pattern = _ensure_member(studio, rack, row)
        now = cells(project, rack, row)
        changed = False
        for k in wanted:
            if on and k not in now:
                _write_step(pattern, rack, row, k, DEFAULT_VELOCITY, row.pitch, 1.0)
                changed = True
            elif not on and k in now:
                changed |= _clear_step(pattern, rack, row, k)
        _sync_mix(project, rack)
        return changed

    return _edit(studio, "paint steps" if len(wanted) > 1 else "toggle step", run)


def set_step_value(studio, rack_id: str, row_id: str, step: int, lane: str, value) -> bool:
    """One step's velocity (1-127), pitch (MIDI note; instrument rows) or probability
    (0-1), at every repeat of the step. A step that is off is left off."""
    return set_step_values(studio, rack_id, row_id, lane, {int(step): value})


def _lane_value(lane: str, value):
    if lane == "velocity":
        return int(np.clip(int(round(float(value))), 1, 127))
    if lane == "pitch":
        return int(np.clip(int(round(float(value))), 0, 127))
    return float(np.clip(float(value), 0.0, 1.0))


def set_step_values(studio, rack_id: str, row_id: str, lane: str, values: dict) -> bool:
    """Several steps' values in one lane: a drag across the lane, one undo step."""
    project = studio.project
    rack, row = find(project, rack_id, row_id)
    if row is None or lane not in LANES or (lane == "pitch" and row.kind != "instrument"):
        return False
    pattern = member(project, rack, row)
    if pattern is None or not values:
        return False
    wanted = {int(k): _lane_value(lane, v) for k, v in values.items()}

    def run() -> bool:
        changed = False
        for note in _row_notes(pattern, row):
            k = _step_of(rack, row, note.start_beat)
            if k not in wanted:
                continue
            value = wanted[k]
            if lane == "velocity" and note.velocity != value:
                note.velocity = value
                changed = True
            elif lane == "pitch" and note.pitch != value:
                note.pitch = value
                changed = True
            elif lane == "probability" and abs(float(note.probability) - value) > 1e-9:
                note.probability = value
                changed = True
        return changed

    return _edit(studio, f"step {lane}", run)


def step_value(note: Note, lane: str):
    return {"velocity": note.velocity, "pitch": note.pitch, "probability": note.probability}[lane]


def _rewrite(project, rack: Rack, row: RackRow, before: Rack, before_row: RackRow) -> None:
    """A row's steps written again under new geometry (step size, row length), keeping
    each step's index, velocity, pitch and probability."""
    pattern = member(project, rack, row)
    if pattern is None:
        return
    old = cells(project, before, before_row)
    gone = {n.id for n in _row_notes(pattern, row)}
    pattern.notes = [n for n in pattern.notes if n.id not in gone]
    for k, note in old.items():
        if k < row_steps(rack, row):
            sb_old = step_beats(before, before_row)
            gate = (note.end_beat - note.start_beat) / sb_old if sb_old else 1.0
            _write_step(pattern, rack, row, k, note.velocity, note.pitch, note.probability, gate)


def set_row(studio, rack_id: str, row_id: str, **changes) -> bool:
    """Change a row: mute, solo, volume (0-1.5), division (step size), steps (its own
    length, 0 = the pattern's), pitch (pads/instruments: where new steps go), name."""
    project = studio.project
    rack, row = find(project, rack_id, row_id)
    if row is None:
        return False

    def run() -> bool:
        before = copy.deepcopy(rack)
        before_row = next(r for r in before.rows if r.id == row.id)
        changed = False
        for name in ("mute", "solo", "volume", "division", "steps", "name", "pitch"):
            if name not in changes:
                continue
            value = changes[name]
            if name in ("mute", "solo"):
                value = bool(value)
            elif name == "volume":
                value = float(np.clip(float(value), 0.0, 1.5))
            elif name == "division":
                value = int(value) if int(value) in DIVISIONS else 0
            elif name == "steps":
                value = 0 if not value else int(np.clip(int(value), 1, MAX_STEPS))
            elif name == "pitch":
                value = int(np.clip(int(value), 0, 127))
            if getattr(row, name) != value:
                setattr(row, name, value)
                changed = True
        if changed and (row.division != before_row.division or row.steps != before_row.steps):
            _rewrite(project, rack, row, before, before_row)
        if changed and row.kind == "pad" and row.pitch != before_row.pitch:
            pattern = member(project, rack, row)
            for note in _row_notes(pattern, before_row) if pattern is not None else []:
                note.pitch = row.pitch                   # the row's steps move to the new pad
        _sync_mix(project, rack)
        return changed

    return _edit(studio, "step row", run)


def set_rack(studio, rack_id: str, *, steps=None, division=None, swing=None, name=None) -> bool:
    """The pattern's length in steps (8-64), its step size, its swing (0-0.5 of a step), its name."""
    project = studio.project
    rack = project.rack_by_id(rack_id)
    if rack is None:
        return False

    def run() -> bool:
        before = copy.deepcopy(rack)
        changed = False
        if steps is not None:
            value = int(np.clip(int(steps), MIN_STEPS, MAX_STEPS))
            changed |= value != rack.steps
            rack.steps = value
        if division is not None and int(division) in DIVISIONS:
            changed |= int(division) != rack.division
            rack.division = int(division)
        if swing is not None:
            value = float(np.clip(float(swing), 0.0, 0.5))
            changed |= abs(value - rack.swing) > 1e-9
            rack.swing = value
        if name is not None and name.strip() and name.strip() != rack.name:
            old = rack.name
            rack.name = name.strip()
            for pid in rack.members.values():
                pattern = project.pattern_by_id(pid)
                if pattern is not None and pattern.name.startswith(old + " · "):
                    pattern.name = rack.name + pattern.name[len(old):]
            changed = True
        if not changed:
            return False
        for row in rack.rows:
            before_row = next(r for r in before.rows if r.id == row.id)
            regrid = division is not None and not row.division and before.division != rack.division
            if regrid or (row.steps and before.steps != rack.steps):
                _rewrite(project, rack, row, before, before_row)
        for pid in rack.members.values():
            pattern = project.pattern_by_id(pid)
            if pattern is not None:
                _shape(project, rack, pattern)
        return True

    return _edit(studio, "step pattern", run)


def bar_steps(project) -> int:
    """One bar of sixteenths in the song's meter: 16 in 4/4, 12 in 3/4, 24 in 6/4."""
    bpb = float(project.score.tempo_map.beats_per_bar(0)) or 4.0
    return int(np.clip(int(round(bpb * 4)), MIN_STEPS, MAX_STEPS))


def create(studio, name: str = "", rows: list[RackRow] | None = None) -> Rack:
    project = studio.project
    colours = getattr(studio, "PATTERN_COLOURS", ["#d98f4a"])
    index = len(project.racks)
    rack = Rack(name=name or f"Pattern {index + 1}", color=colours[(len(project.patterns) + index) % len(colours)],
                rows=rows if rows is not None else default_rows(project), steps=bar_steps(project))

    def run() -> bool:
        project.racks.append(rack)
        return True

    _edit(studio, "new step pattern", run)
    return rack


def duplicate(studio, rack_id: str) -> Rack | None:
    """A copy of the pattern, its rows and every note, to change on its own."""
    project = studio.project
    source = project.rack_by_id(rack_id)
    if source is None:
        return None
    twin = copy.deepcopy(source)
    twin.id = new_id("rack")
    twin.name = f"{source.name} copy"
    ids = {r.id: new_id("row") for r in twin.rows}
    for r in twin.rows:
        r.id = ids[r.id]

    def run() -> bool:
        twin.members = {}
        for key, pid in source.members.items():
            pattern = project.pattern_by_id(pid)
            if pattern is None:
                continue
            copied = copy.deepcopy(pattern)
            copied.id = new_id("pat")
            if copied.name.startswith(source.name):
                copied.name = twin.name + copied.name[len(source.name):]
            copied.notes = [Note(start_beat=n.start_beat, end_beat=n.end_beat, pitch=n.pitch, velocity=n.velocity,
                                 probability=n.probability) for n in pattern.notes]
            project.patterns.append(copied)
            twin.members[key] = copied.id
        project.racks.append(twin)
        return True

    _edit(studio, "duplicate step pattern", run)
    return twin


def rename(studio, rack_id: str, name: str) -> bool:
    return set_rack(studio, rack_id, name=name)


def delete(studio, rack_id: str) -> bool:
    """The rack, its member patterns and every placement of them."""
    project = studio.project
    rack = project.rack_by_id(rack_id)
    if rack is None:
        return False

    def run() -> bool:
        pids = set(rack.members.values())
        project.racks = [r for r in project.racks if r.id != rack_id]
        project.patterns = [p for p in project.patterns if p.id not in pids]
        project.pattern_clips = [c for c in project.pattern_clips if c.pattern_id not in pids]
        return True

    return _edit(studio, "delete step pattern", run)


def add_row(studio, rack_id: str, candidate: Candidate) -> RackRow | None:
    rack = studio.project.rack_by_id(rack_id)
    if rack is None:
        return None
    if candidate.kind == "instrument" and any(r.kind == "instrument" and r.track_id == candidate.track_id
                                               for r in rack.rows):
        return None                                   # one row per instrument: its pattern is the row
    row = RackRow(kind=candidate.kind, track_id=candidate.track_id, pitch=candidate.pitch, name=candidate.name)

    def run() -> bool:
        rack.rows.append(row)
        _sync_mix(studio.project, rack)
        return True

    _edit(studio, "add step row", run)
    return row


def remove_row(studio, rack_id: str, row_id: str) -> bool:
    """A row and its steps (its notes leave the member pattern)."""
    project = studio.project
    rack, row = find(project, rack_id, row_id)
    if row is None:
        return False

    def run() -> bool:
        pattern = member(project, rack, row)
        if pattern is not None:
            gone = {n.id for n in _row_notes(pattern, row)}
            pattern.notes = [n for n in pattern.notes if n.id not in gone]
        rack.rows = [r for r in rack.rows if r.id != row_id]
        _sync_mix(project, rack)
        return True

    return _edit(studio, "remove step row", run)


def beat_track(project):
    return next((t for t in project.tracks if getattr(t, "kind", "voice") == "beat"), None)


def place(studio, rack_id: str, start_beat: float, length: float | None = None) -> list[str]:
    """Drop the pattern into the song at ``start_beat``: one clip on each track it plays
    (the kit on the first beat track, made if there is none), one undo step. Returns
    the new clip ids."""
    project = studio.project
    rack = project.rack_by_id(rack_id)
    if rack is None:
        return []
    span = float(length) if length else length_beats(rack)
    made: list[str] = []
    with studio.session.group("add step pattern to song", "patterns"):
        for key, pid in rack.members.items():
            pattern = project.pattern_by_id(pid)
            if pattern is None or not pattern.notes:
                continue
            if key == KIT:
                track = beat_track(project)
                if track is None:
                    track = studio.add_beat_track()
                tid = track.id
            else:
                tid = key
                if project.track_by_id(tid) is None:
                    continue
            clip = PatternClip(track_id=tid, pattern_id=pid, start_beat=max(0.0, float(start_beat)),
                               length_beats=span)
            project.pattern_clips.append(clip)
            made.append(clip.id)
    if made:
        studio.emit("patterns")
        studio.request_render("step pattern placed")
    return made


def targets(project, rack: Rack) -> list:
    """The tracks dropping the pattern would paint on (the kit on the first beat track,
    None when there is none yet: one is made)."""
    out = []
    for key, pid in rack.members.items():
        pattern = project.pattern_by_id(pid)
        if pattern is None or not pattern.notes:
            continue
        out.append(beat_track(project) if key == KIT else project.track_by_id(key))
    return out


def _busy(project, track, a: float, b: float) -> list[tuple[float, float]]:
    """What already sits on ``track`` over [a, b): pattern blocks and recorded clips."""
    spans = [(c.start_beat, c.end_beat) for c in project.pattern_clips_on(track.id)]
    spans += [(c.start_beat, project.clip_end_beat(c)) for c in project.clips_on(track.id)]
    return [(x, y) for x, y in spans if y > a + 1e-6 and x < b - 1e-6]


def free_start(project, rack: Rack, beat: float) -> float:
    """The first bar line at or after ``beat`` where the pattern lands on no existing block on
    any track it plays -- so "Add to song" never stacks one block on another."""
    tm = project.score.tempo_map
    span = length_beats(rack)
    tracks = [t for t in targets(project, rack) if t is not None]
    bar, _b = tm.beat_to_bar(max(0.0, float(beat)))
    start = float(tm.bar_to_beat(bar))
    if start < float(beat) - 1e-6:
        start = float(tm.bar_to_beat(bar + 1))
    for _guard in range(4096):
        blocking = [y for t in tracks for _x, y in _busy(project, t, start, start + span)]
        if not blocking:
            return start
        after = max(blocking)
        bar, _b = tm.beat_to_bar(after - 1e-6)
        start = float(tm.bar_to_beat(bar + 1))
    return start


def where(project, clip_ids) -> str:
    """"Vocal percussion and Keys at bar 5": where the clips just made are."""
    clips = [c for c in project.pattern_clips if c.id in set(clip_ids)]
    if not clips:
        return ""
    names = []
    for c in clips:
        track = project.track_by_id(c.track_id)
        if track is not None and track.name not in names:
            names.append(track.name)
    tracks = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    bar, _b = project.score.tempo_map.beat_to_bar(min(c.start_beat for c in clips))
    return f"{tracks} at bar {bar + 1}"


# ----------------------------------------------------------------------------
# hearing it
# ----------------------------------------------------------------------------
def _digest(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class LoopAudio:
    """The rack as one loop, for the step sequencer's own playback.

    Each member pattern is rendered on its own and cached by its content, so a
    step edit re-renders only the track it touched -- the kit in a few
    milliseconds, an instrument row through its instrument -- and the loop is
    swapped under the playhead.
    """

    def __init__(self, studio) -> None:
        self.studio = studio
        self._cache: dict[str, tuple[str, np.ndarray]] = {}
        self.last_ms = 0.0

    def render(self, rack: Rack, passes: int = 1) -> tuple[np.ndarray, int, float]:
        """(mono float32, sample rate, seconds per pass)."""
        import time

        from ..dsp.patterns import note_positions, render_clip

        t0 = time.perf_counter()
        studio = self.studio
        project = studio.project
        tm = project.score.tempo_map
        sr = int(studio.renderer.sample_rate)
        beats = length_beats(rack)
        seconds = tm.beat_to_time(beats) - tm.beat_to_time(0.0)
        n = max(1, int(round(seconds * sr)))
        mix = np.zeros(n * passes, dtype=np.float32)
        for key, pid in rack.members.items():
            pattern = project.pattern_by_id(pid)
            if pattern is None or not pattern.notes or pattern.solo_elsewhere:
                continue
            body = [(x.start_beat, x.end_beat, x.pitch, x.velocity, x.probability, x.id) for x in pattern.notes]
            track = None if key == KIT else project.track_by_id(key)
            # The whole instrument (plug-in state, sampler sound) and the track's
            # effects, and the loop's length in seconds (the tempo): a change to
            # any of them must not reuse a loop rendered before it.
            inst = None if track is None else json.dumps(
                [to_jsonable(track.instrument), to_jsonable(track.fx), track.gain_db],
                sort_keys=True, default=str)
            digest = _digest(body, pattern.row_mix, pattern.swing, pattern.grid_division, beats, passes, sr,
                             inst, [s.__dict__ for s in pattern.sounds], round(seconds, 9))
            hit = self._cache.get(pid)
            if hit is not None and hit[0] == digest:
                audio = hit[1]
            else:
                if key == KIT:
                    voices = studio.renderer.pattern_voices(pattern)
                    clip = PatternClip(pattern_id=pid, length_beats=beats * passes)
                    audio = render_clip(pattern, clip, tm, sr, 0, n * passes, voices)
                else:
                    if track is None:
                        continue
                    notes = note_positions(pattern, beats * passes)
                    audio = np.asarray(studio.render_notes(track, notes, n * passes / sr), dtype=np.float32)
                    if track.gain_db:
                        audio = audio * float(10.0 ** (track.gain_db / 20.0))
                self._cache[pid] = (digest, audio)
            m = min(len(audio), len(mix))
            mix[:m] += audio[:m]
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 0.98:
            mix *= 0.98 / peak
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return mix, sr, seconds
