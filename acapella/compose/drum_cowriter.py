"""The co-writer for drum patterns: variants, fills, build-ups and the bar that
gets from one pattern to the next.

Everything here works on the singer's own kit. A pattern's rows are read for
what they *do* -- the kick, the backbeat (snare, clap or rim), the time-keeper
(hi-hat or click), an open hat, any other colour, a hummed bass -- and the new
pattern is written with the same rows and the same samples, so a variant of a
beatboxed groove still sounds like the singer.

Each function returns a new :class:`~acapella.core.model.Pattern` and leaves its
input alone; ``seed`` picks among the ways of doing it, so asking again gives
another idea. Positions are written exactly on grid lines; swing and the
pattern's quantize settings are applied when it plays, as for a painted hit.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..core.model import DrumHit, Pattern, new_id

#: What each kind of idea is called, for menus and pattern names.
KINDS = {
    "variant": "Variant",
    "busier": "Busier variant",
    "sparser": "Sparser variant",
    "halftime": "Half-time",
    "fill": "Fill",
    "buildup": "Build-up",
    "breakdown": "Break-down",
    "transition": "Transition",
}

#: Which kinds of sound do which job in a groove.
_ROLE_OF = {
    "kick": "kick",
    "snare": "back", "clap": "back", "rim": "back",
    "hat": "time", "click": "time",
    "open_hat": "open",
    "bass": "line", "tone": "line",
}
#: A hit at or under this velocity is a ghost note, not part of the groove's bones.
GHOST = 0.45


@dataclass
class Kit:
    """Which row of a pattern plays each job ("" where there is none)."""

    kick: str = ""
    back: str = ""
    time: str = ""
    open: str = ""
    colour: str = ""        # a second backbeat sound (a clap beside a snare) for accents
    line: str = ""


def kit_of(pattern: Pattern) -> Kit:
    """The rows that do each job: the busiest row of each kind wins."""
    counts: dict[str, int] = {lane: 0 for lane in pattern.lane_ids()}
    for hit in pattern.hits:
        if hit.lane in counts:
            counts[hit.lane] += 1
    by_role: dict[str, list[str]] = {}
    for lane in pattern.lane_ids():
        role = _ROLE_OF.get(pattern.lane_category(lane), "back")
        by_role.setdefault(role, []).append(lane)
    for lanes in by_role.values():
        lanes.sort(key=lambda lane: -counts[lane])
    kit = Kit()
    for role in ("kick", "back", "time", "open", "line"):
        if by_role.get(role):
            setattr(kit, role, by_role[role][0])
    if len(by_role.get("back", [])) > 1:
        kit.colour = by_role["back"][1]
    # A kit with no hat keeps time on whatever is left.
    if not kit.time:
        kit.time = kit.open or kit.back
    if not kit.back:
        kit.back = kit.colour or kit.kick
    if not kit.kick:
        kit.kick = kit.back
    return kit


# --------------------------------------------------------------------------
# Small tools
# --------------------------------------------------------------------------
def _per_bar(pattern: Pattern) -> int:
    return max(1, int(round(pattern.beats_per_bar)))


def root_name(name: str) -> str:
    """A pattern's name without what the co-writer added: "Verse · fill" is "Verse"."""
    return name.split(" · ")[0].split(" → ")[0].strip() or name


def _into_label(source: Pattern, into: Pattern) -> str:
    """What a transition's name calls the pattern it leads into.

    Its root name -- unless that is the source's too, as it is for every idea
    grown from one pattern: leading "Verse" into "Verse · half-time" was named
    "Verse → Verse". Then the part that tells them apart: "Verse → half-time".
    """
    root = root_name(into.name)
    if root != root_name(source.name):
        return root
    rest = into.name[len(root):].lstrip(" ·→").strip() if into.name.startswith(root) else ""
    return rest or into.name


def _copy(pattern: Pattern, name: str) -> Pattern:
    twin = copy.deepcopy(pattern)
    twin.id = new_id("pat")
    twin.name = name
    for hit in twin.hits:
        hit.id = new_id("hit")
    return twin


def _slot(beat: float) -> int:
    """The sixteenth a hit sits nearest."""
    return int(round(float(beat) * 4.0))


def _plain(pattern: Pattern, beat: float) -> bool:
    """Is this hit in a beat on the pattern's own grid (not a triplet or fill beat)?"""
    owner = int(np.floor(float(beat) + 0.125))
    return owner not in (pattern.beat_grids or {})


def _has(pattern: Pattern, lane: str, beat: float) -> bool:
    return any(h.lane == lane and abs(h.beat - beat) < 0.07 for h in pattern.hits)


def _add(pattern: Pattern, lane: str, beat: float, velocity: float, **extra) -> None:
    if lane and not _has(pattern, lane, beat):
        pattern.hits.append(DrumHit(beat=float(beat), lane=lane,
                                    velocity=float(np.clip(velocity, 0.05, 1.0)), **extra))


def _drums_in(pattern: Pattern, a: float, b: float, kit: Kit) -> list[DrumHit]:
    return [h for h in pattern.hits if a - 0.07 <= h.beat < b - 0.07 and h.lane != kit.line]


def _clear(pattern: Pattern, a: float, b: float, kit: Kit, keep=()) -> None:
    """Rub out the drums in [a, b): a fill takes the space over. Rows in ``keep`` stay."""
    pattern.hits = [h for h in pattern.hits
                    if not (a - 0.07 <= h.beat < b - 0.07) or h.lane == kit.line or h.lane in keep]
    pattern.beat_grids = {k: v for k, v in (pattern.beat_grids or {}).items()
                          if not a - 1e-9 <= k < b - 1e-9}


def _level(pattern: Pattern, kit: Kit, lane: str) -> float:
    """How hard this row is usually hit, so new hits match the performance."""
    levels = [h.velocity for h in pattern.hits if h.lane == lane and h.velocity > GHOST]
    return float(np.median(levels)) if levels else 0.85


def density(pattern: Pattern) -> float:
    """Drum hits per bar (a hummed line does not count)."""
    kit = kit_of(pattern)
    drums = [h for h in pattern.hits if h.lane != kit.line]
    return len(drums) / max(1, pattern.bars)


def bar_of(pattern: Pattern, index: int, name: str = "") -> Pattern:
    """One bar of a pattern as a one-bar pattern of its own."""
    per = _per_bar(pattern)
    index = int(index) % max(1, pattern.bars)
    twin = _copy(pattern, name or f"{pattern.name} bar {index + 1}")
    start = index * per
    twin.hits = [h for h in twin.hits if start - 0.125 < h.beat < start + per - 0.125]
    for hit in twin.hits:
        hit.beat -= start
    twin.beat_grids = {b - start: g for b, g in (pattern.beat_grids or {}).items()
                       if start <= b < start + per}
    twin.bars, twin.length = 1, 0.0
    return twin


# --------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------
def variant(pattern: Pattern, seed: int = 0, how: str = "variant") -> Pattern:
    """The same groove, varied. ``how``:

    * ``variant`` -- the bones kept (the downbeat kick, the backbeat), the
      details changed: a kick pushed a sixteenth, a ghost snare, an open hat
      on the last "and", a hat left out to breathe;
    * ``busier`` -- sixteenth hats where there were eighths, an extra kick,
      ghost notes around the backbeat;
    * ``sparser`` -- down to the bones: kicks on the strong beats, the
      backbeat, hats on the beat and the "and";
    * ``halftime`` -- the backbeat moved to beat three, the kick opened up.
    """
    rng = np.random.default_rng(int(seed) * 7919 + hash(how) % 1000)
    out = _copy(pattern, f"{root_name(pattern.name)} · {KINDS.get(how, 'Variant').lower()}")
    kit = kit_of(pattern)
    per = _per_bar(pattern)
    if how == "busier":
        _busier(out, kit, per, rng)
    elif how == "sparser":
        _sparser(out, kit, per)
    elif how == "halftime":
        _halftime(out, kit, per)
    else:
        _details(out, kit, per, rng)
    out.hits.sort(key=lambda h: h.beat)
    return out


def _details(out: Pattern, kit: Kit, per: int, rng) -> None:
    kick_level = _level(out, kit, kit.kick)
    back_level = _level(out, kit, kit.back)
    for bar in range(out.bars):
        b0 = bar * per
        moves = rng.permutation(5)[: 2 + int(rng.random() < 0.5)]
        for move in moves:
            if move == 0:
                # Push one kick that is not the downbeat a sixteenth later (or earlier).
                kicks = [h for h in out.hits if h.lane == kit.kick and b0 + 0.2 < h.beat < b0 + per - 0.1
                         and _plain(out, h.beat)]
                if kicks:
                    hit = kicks[int(rng.integers(len(kicks)))]
                    step = 0.25 if rng.random() < 0.6 else -0.25
                    if not _has(out, kit.kick, hit.beat + step) and b0 < hit.beat + step < b0 + per:
                        hit.beat = _slot(hit.beat + step) / 4.0
            elif move == 1:
                # A kick on the "a" of two: the classic push into the backbeat.
                at = b0 + min(per - 1, 2) - 0.25
                if _plain(out, at) and not _has(out, kit.back, at):
                    _add(out, kit.kick, at, 0.8 * kick_level)
            elif move == 2:
                # A ghost snare next to a backbeat.
                backs = [h.beat for h in out.hits if h.lane == kit.back and b0 <= h.beat < b0 + per
                         and h.velocity > GHOST]
                if backs:
                    at = backs[int(rng.integers(len(backs)))] + (0.75 if rng.random() < 0.5 else -0.25)
                    if b0 <= at < b0 + per and _plain(out, at):
                        _add(out, kit.back, at, 0.3 * back_level)
            elif move == 3:
                # Open the hat on the last "and" of the bar.
                at = b0 + per - 0.5
                if kit.open and _plain(out, at):
                    out.hits = [h for h in out.hits if not (h.lane == kit.time and abs(h.beat - at) < 0.07)]
                    _add(out, kit.open, at, 0.8)
            else:
                # Leave one off-beat hat out, to breathe.
                hats = [h for h in out.hits if h.lane == kit.time and b0 <= h.beat < b0 + per
                        and _slot(h.beat) % 2 == 1]
                if len(hats) > 2:
                    gone = hats[int(rng.integers(len(hats)))]
                    out.hits = [h for h in out.hits if h is not gone]


def _busier(out: Pattern, kit: Kit, per: int, rng) -> None:
    time_level = _level(out, kit, kit.time)
    kick_level = _level(out, kit, kit.kick)
    back_level = _level(out, kit, kit.back)
    for bar in range(out.bars):
        b0 = bar * per
        for beat in range(per):
            if not _plain(out, b0 + beat):
                continue
            # Sixteenth hats: the in-between ones lighter, so the eighths still lead.
            for k in range(4):
                at = b0 + beat + k / 4.0
                level = time_level * (1.0 if k % 2 == 0 else 0.55)
                if not _has(out, kit.back, at) or k:
                    _add(out, kit.time, at, level)
        _add(out, kit.kick, b0 + min(per - 1, 2) - 0.25, 0.8 * kick_level)
        if per >= 4 and rng.random() < 0.7:
            _add(out, kit.kick, b0 + 2.5, 0.75 * kick_level)
        for beat in (1, 3):
            if beat < per and _plain(out, b0 + beat):
                _add(out, kit.back, b0 + beat + 0.75, 0.3 * back_level)


def _sparser(out: Pattern, kit: Kit, per: int) -> None:
    strong = {0, 2} if per >= 4 else {0}
    keep = []
    for hit in out.hits:
        in_bar = hit.beat - per * np.floor((hit.beat + 0.125) / per)
        if hit.lane == kit.line or not _plain(out, hit.beat):
            keep.append(hit)
        elif hit.lane == kit.kick:
            if any(abs(in_bar - s) < 0.07 for s in strong):
                keep.append(hit)
        elif hit.lane == kit.back:
            if hit.velocity > GHOST and abs(in_bar - round(in_bar)) < 0.07:
                keep.append(hit)
        elif hit.lane in (kit.time, kit.open):
            if abs(in_bar * 2 - round(in_bar * 2)) < 0.14:       # on a beat or an "and"
                keep.append(hit)
    if len(keep) == len(out.hits):
        # Already down to the bones: the hats go to the beat.
        keep = [h for h in keep if h.lane not in (kit.time, kit.open)
                or not _plain(out, h.beat) or _slot(h.beat) % 4 == 0]
    out.hits = keep
    # The downbeat always has its kick.
    for bar in range(out.bars):
        _add(out, kit.kick, bar * per, _level(out, kit, kit.kick))


def _halftime(out: Pattern, kit: Kit, per: int) -> None:
    back_level = _level(out, kit, kit.back)
    kick_level = _level(out, kit, kit.kick)
    middle = per // 2
    for bar in range(out.bars):
        b0 = bar * per
        # The backbeat moves to the middle of the bar, and only there.
        out.hits = [h for h in out.hits if not (h.lane in (kit.back, kit.colour) and b0 - 0.07 <= h.beat
                                               < b0 + per - 0.07 and _plain(out, h.beat))]
        _add(out, kit.back, b0 + middle, back_level)
        # The kick on one and on the "and" of the second half.
        out.hits = [h for h in out.hits if not (h.lane == kit.kick and b0 - 0.07 <= h.beat
                                               < b0 + per - 0.07 and _plain(out, h.beat))]
        _add(out, kit.kick, b0, kick_level)
        if per >= 4:
            _add(out, kit.kick, b0 + middle + 1.5, 0.8 * kick_level)
        # Hats on eighths only.
        out.hits = [h for h in out.hits if not (h.lane == kit.time and b0 <= h.beat < b0 + per
                                               and _slot(h.beat) % 2 == 1)]


# --------------------------------------------------------------------------
# Fills
# --------------------------------------------------------------------------
#: The fill figures, by name: each says what plays in a span of ``beats`` beats
#: as (offset in beats, role, velocity 0-1 before the crescendo), and any beats
#: that need a grid of their own.
FIGURES = ("run", "kick-snare", "triplets", "roll", "syncopated")


def _figure(name: str, beats: int) -> tuple[list[tuple[float, str]], dict[int, int]]:
    hits: list[tuple[float, str]] = []
    grids: dict[int, int] = {}
    if name == "run":
        hits = [(k / 4.0, "back") for k in range(beats * 4)]
        hits.append((0.0, "kick"))
    elif name == "kick-snare":
        cell = ("kick", "back", "back")
        hits = [(k / 4.0, cell[k % 3]) for k in range(beats * 4)]
    elif name == "triplets":
        for beat in range(beats):
            per = 6 if beat == beats - 1 and beats > 1 else 3
            grids[beat] = per
            hits += [(beat + k / per, "back") for k in range(per)]
        hits.append((0.0, "kick"))
    elif name == "roll":
        for beat in range(beats):
            if beat == beats - 1:
                grids[beat] = 8
                hits += [(beat + k / 8.0, "back") for k in range(8)]
            else:
                hits += [(beat + k / 4.0, "back") for k in range(4)]
        hits.append((0.0, "kick"))
    else:                                   # syncopated: 3 + 3 + 2 sixteenths
        cycle = (0, 3, 6)
        for start in range(0, beats * 4, 8):
            for k in cycle:
                if start + k < beats * 4:
                    hits.append(((start + k) / 4.0, "back"))
                    hits.append(((start + k) / 4.0, "kick" if k == 0 else "colour"))
    return hits, grids


def fill(pattern: Pattern, beats: int = 1, seed: int = 0, figure: str = "") -> Pattern:
    """The pattern with its last ``beats`` beats turned into a fill.

    The fill takes over the drums in that span (a hummed bass keeps going), is
    played on the pattern's own backbeat and kick sounds, and grows louder
    towards the next downbeat. ``figure`` (one of :data:`FIGURES`) or ``seed``
    picks the shape.
    """
    out = _copy(pattern, f"{root_name(pattern.name)} · fill")
    _write_fill(out, kit_of(pattern), beats, seed, figure)
    return out


def _write_fill(out: Pattern, kit: Kit, beats: int, seed: int, figure: str = "",
               into: Pattern | None = None) -> str:
    beats = int(np.clip(int(beats), 1, int(out.length_beats)))
    name = figure if figure in FIGURES else FIGURES[int(seed) % len(FIGURES)]
    end = float(out.length_beats)
    start = end - beats
    back_level = max(_level(out, kit, kit.back), 0.85)
    _clear(out, start, end, kit)
    figure_hits, grids = _figure(name, beats)
    # Leading into another pattern: its backbeat sound takes the last hits, so
    # the fill introduces what comes next.
    lead_in = ""
    if into is not None:
        theirs = kit_of(into).back
        if theirs and theirs in out.lane_ids():
            lead_in = theirs
    last = max((o for o, _r in figure_hits), default=0.0)
    for offset, role in figure_hits:
        lane = {"back": kit.back, "kick": kit.kick, "colour": kit.colour or kit.back}[role]
        if lead_in and role == "back" and offset >= beats - 1:
            lane = lead_in
        rise = 0.55 + 0.45 * (offset / max(last, 1e-9))
        level = back_level * rise * (1.0 if role != "colour" else 0.8)
        _add(out, lane, start + offset, level)
    for beat, per in grids.items():
        out.beat_grids = {**(out.beat_grids or {}), int(start) + beat: per}
    out.hits.sort(key=lambda h: h.beat)
    return name


# --------------------------------------------------------------------------
# Build-ups, break-downs and the way from one pattern to the next
# --------------------------------------------------------------------------
def buildup(pattern: Pattern, bars: int = 2, seed: int = 0) -> Pattern:
    """A rise on the pattern's own sounds: the backbeat sound doubling up (quarters,
    eighths, sixteenths, 32nds), the kick on every beat, the hats busier, all of it
    getting louder -- and the last eighth left empty, for the drop."""
    kit = kit_of(pattern)
    per = _per_bar(pattern)
    out = _copy(pattern, f"{root_name(pattern.name)} · build-up")
    out.bars, out.length = max(1, int(bars)), 0.0
    out.hits, out.beat_grids = [], {}
    total = out.bars * per
    back_level = max(_level(pattern, kit, kit.back), 0.85)
    kick_level = _level(pattern, kit, kit.kick)
    time_level = _level(pattern, kit, kit.time)
    stages = (1, 2, 4, 8)
    for beat in range(total):
        share = beat / max(1, total)
        stage = stages[min(len(stages) - 1, int(share * len(stages)))]
        if stage == 8:
            out.beat_grids[beat] = 8
        rise = 0.45 + 0.55 * (beat + 1) / total
        for k in range(stage):
            at = beat + k / stage
            if at >= total - 0.5:
                break                        # the breath before the drop
            _add(out, kit.back, at, back_level * rise * (1.0 if k == 0 else 0.8))
        if beat < total - 1:
            _add(out, kit.kick, beat, kick_level * rise)
        hat_steps = 2 if share < 0.5 else 4
        for k in range(hat_steps):
            at = beat + k / hat_steps
            if at < total - 0.5 and kit.time != kit.back:
                _add(out, kit.time, at, time_level * (0.5 + 0.4 * rise))
    _keep_line(pattern, out, total)
    out.hits.sort(key=lambda h: h.beat)
    return out


def breakdown(pattern: Pattern, seed: int = 0) -> Pattern:
    """The groove taken down: a kick on one, the backbeat once in the middle of
    the bar, soft hats on the eighths, and a gap before the end."""
    kit = kit_of(pattern)
    per = _per_bar(pattern)
    out = _copy(pattern, f"{root_name(pattern.name)} · break-down")
    out.hits = [h for h in out.hits if h.lane == kit.line]
    out.beat_grids = {}
    kick_level = _level(pattern, kit, kit.kick)
    back_level = _level(pattern, kit, kit.back)
    time_level = _level(pattern, kit, kit.time)
    for bar in range(out.bars):
        b0 = bar * per
        _add(out, kit.kick, b0, kick_level)
        _add(out, kit.back, b0 + per // 2, 0.8 * back_level)
        for k in range(per * 2):
            at = b0 + k / 2.0
            if kit.time != kit.back and at < b0 + per - 1.0:
                _add(out, kit.time, at, 0.45 * time_level)
    out.hits.sort(key=lambda h: h.beat)
    return out


def _keep_line(source: Pattern, out: Pattern, total: float) -> None:
    """A hummed line goes on under a build-up: the first bar's notes, repeated."""
    kit = kit_of(source)
    if not kit.line:
        return
    per = _per_bar(source)
    notes = [h for h in source.hits if h.lane == kit.line and -0.125 < h.beat < per - 0.125]
    for bar in range(int(total // per)):
        for note in notes:
            out.hits.append(DrumHit(beat=note.beat + bar * per, lane=note.lane, velocity=note.velocity,
                                    pitch=note.pitch, length=note.length))


def transition(source: Pattern, into: Pattern | None, seed: int = 0, bars: int = 1,
               from_bar: int = -1) -> tuple[Pattern, str]:
    """What plays between ``source`` and ``into``: (the pattern, what it does).

    Read from how busy each is. Into something much busier, a build-up; into
    something much sparser, the groove thinning out to a gap; otherwise
    ``source``'s own bar (its last, or ``from_bar``) with a fill that hands
    over on the next pattern's backbeat sound.
    """
    bars = max(1, int(bars))
    mine = density(source)
    theirs = density(into) if into is not None else mine
    ratio = theirs / max(1e-9, mine)
    name = (f"{root_name(source.name)} → {_into_label(source, into)}" if into is not None
            else f"{root_name(source.name)} · transition")
    if into is not None and ratio > 1.35:
        out = buildup(source, bars=bars, seed=seed)
        out.name = name
        return out, "builds up into it"
    index = (source.bars - 1) if from_bar < 0 else from_bar
    base = bar_of(source, index, name)
    if bars > 1:
        one = base
        base = _copy(one, name)
        base.bars, base.length = bars, 0.0
        per = _per_bar(one)
        base.hits = [DrumHit(beat=h.beat + k * per, lane=h.lane, velocity=h.velocity, pitch=h.pitch,
                             length=h.length) for k in range(bars) for h in one.hits]
        base.beat_grids = {b + k * per: g for k in range(bars) for b, g in (one.beat_grids or {}).items()}
    kit = kit_of(source)
    if into is not None and ratio < 0.7:
        per = _per_bar(base)
        end = float(base.length_beats)
        # Thin out over the last bar: hats stop halfway, one accent, then space.
        half = end - per / 2.0
        base.hits = [h for h in base.hits if h.lane == kit.line or h.beat < half - 0.07]
        _add(base, kit.back, half, max(_level(source, kit, kit.back), 0.9))
        _add(base, kit.kick, half, _level(source, kit, kit.kick))
        if kit.colour:
            _add(base, kit.colour, half, 0.8)
        base.hits.sort(key=lambda h: h.beat)
        return base, "thins out into it"
    beats = 2 if bars > 1 or seed % 3 == 2 else 1
    _write_fill(base, kit, beats, seed, into=into)
    return base, "fills into it"


def make(pattern: Pattern, kind: str, seed: int = 0, *, into: Pattern | None = None,
         beats: int = 1, bars: int = 0) -> Pattern:
    """One idea of ``kind`` (see :data:`KINDS`) from ``pattern``."""
    if kind in ("variant", "busier", "sparser", "halftime"):
        return variant(pattern, seed, kind)
    if kind == "fill":
        return fill(pattern, beats=beats, seed=seed)
    if kind == "buildup":
        return buildup(pattern, bars=bars or min(2, max(1, pattern.bars)), seed=seed)
    if kind == "breakdown":
        return breakdown(pattern, seed=seed)
    if kind == "transition":
        return transition(pattern, into, seed=seed, bars=bars or 1)[0]
    raise ValueError(f"Unknown drum idea: {kind}")
