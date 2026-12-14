"""A MIDI file's drum part as Beat Box patterns: the kit on its own rows, the groove as a few patterns.

General MIDI puts every drum on channel 10, one key per drum (36 kick, 38 snare, 42 closed hat ...). A song's
drum part is mostly the same bar or two over and over with a fill at the end of a phrase, so it is cut into
bars and every bar that hits the same drums at the same places is one pattern: the song becomes "Groove 1"
for eight bars, "Fill 1", "Groove 2" ... -- the same thing a drummer's chart says, and what the Beat Box
edits, its co-writer varies and a beatboxer learns.

Hits keep their velocity and their exact place (the pattern's grid is applied when it plays, as for a
beatbox take). A beat with triplets or 32nds gets its own grid (``Pattern.beat_grids``).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..core.model import DrumHit, DrumLane, Pattern
from ..core.timebase import TempoMap
from .importer import RawTrack

#: GM drum key -> (lane name, the built-in sound it plays: kick, snare, hat, open_hat, clap, rim, click, tone).
GM_LANES: dict[int, tuple[str, str]] = {}
for _keys, _lane in (
    ((35, 36), ("Kick", "kick")),
    ((38, 40), ("Snare", "snare")),
    ((37,), ("Rim", "rim")),
    ((39,), ("Clap", "clap")),
    ((42, 44), ("Hi-hat", "hat")),
    ((46,), ("Open hat", "open_hat")),
    ((49, 52, 55, 57), ("Crash", "open_hat")),
    ((51, 53, 59), ("Ride", "hat")),
    ((54, 69, 70, 82), ("Shaker", "hat")),
    ((41, 43, 45, 47, 48, 50), ("Toms", "tone")),
    ((60, 61, 62, 63, 64, 65, 66, 67, 68), ("Hand drums", "tone")),
):
    for _k in _keys:
        GM_LANES[_k] = _lane
OTHER_LANE = ("Clicks", "click")         # cowbell, claves, woodblock, triangle, the odd sound effect

#: Rows top to bottom, as a beatboxer's kit reads.
LANE_ORDER = ("Kick", "Snare", "Rim", "Clap", "Hi-hat", "Open hat", "Ride", "Crash", "Shaker", "Toms",
              "Hand drums", "Clicks")

#: Toms and hand drums play the hummed "tone" sound, tuned by drum: a floor tom low, a high tom high.
_TOM_PITCH = {41: -7, 43: -5, 45: -3, 47: -1, 48: 1, 50: 3, 60: 5, 61: 3, 62: 0, 63: 2, 64: -2,
              65: 4, 66: 1, 67: 6, 68: 4}

PATTERN_COLOURS = ("#d98f4a", "#4ab0d9", "#9a6ad9", "#5fbf73", "#d95f7a", "#c9b14a")

#: Hits closer than this (beats) to a grid line are on it.
ON_GRID = 0.03


def lane_of(key: int) -> tuple[str, str]:
    return GM_LANES.get(key, OTHER_LANE)


def kit_lanes(keys) -> list[DrumLane]:
    """The rows for the drums these keys use. The first row of a kind has the kind's own id (``kick``),
    the next ``kick_2``... -- the convention the Beat Box uses, so code that knows the built-in drums by
    name still finds them."""
    names = sorted({lane_of(k)[0] for k in keys}, key=LANE_ORDER.index)
    lanes, used = [], {}
    for name in names:
        category = next(cat for n, cat in list(GM_LANES.values()) + [OTHER_LANE] if n == name)
        count = used.get(category, 0) + 1
        used[category] = count
        lane_id = category if count == 1 else f"{category}_{count}"
        lanes.append(DrumLane(id=lane_id, name=name, category=category, pitched=False))
    return lanes


@dataclass
class Block:
    """A pattern and where it plays: ``length`` beats from ``start``, repeating."""

    pattern: Pattern
    start: float
    length: float


def _beat_grids(offsets: list[float], beats: float) -> dict[int, int]:
    """Beats whose hits sit on triplets or 32nds rather than sixteenths."""
    grids: dict[int, int] = {}
    for b in range(int(round(beats))):
        inside = [o - b for o in offsets if b - 1e-6 <= o < b + 1 - 1e-6]
        if not inside:
            continue

        def err(per: int) -> float:
            return max(abs(x * per - round(x * per)) / per for x in inside)
        if err(4) <= ON_GRID:
            continue
        for per in (3, 6, 8):
            if err(per) <= ON_GRID:
                grids[b] = per
                break
    return grids


def drum_blocks(tracks: list[RawTrack], tempo_map: TempoMap, *, name: str = "Groove") -> list[Block]:
    """The drum ``tracks`` as patterns placed across the song. Bars that hit the same drums at the same
    places share one pattern; a run of them is one placement, repeating."""
    hits = sorted(((n.start_beat, n.pitch, n.velocity) for t in tracks for n in t.notes), key=lambda h: h[0])
    if not hits:
        return []
    lanes = kit_lanes({k for _b, k, _v in hits})
    lane_id = {lane.name: lane.id for lane in lanes}

    # Bars, from the bar of the first hit to the bar of the last.
    first_bar = tempo_map.beat_to_bar(hits[0][0])[0]
    last_bar = tempo_map.beat_to_bar(hits[-1][0])[0]
    bars: list[tuple[float, float, list]] = []        # (start, beats, hits in it)
    i = 0
    for bar in range(first_bar, last_bar + 1):
        start = float(tempo_map.bar_to_beat(bar))
        span = float(tempo_map.beats_per_bar(bar))
        inside = []
        while i < len(hits) and hits[i][0] < start + span - 1e-6:
            if hits[i][0] >= start - 1e-6:
                inside.append(hits[i])
            i += 1
        bars.append((start, span, inside))

    def make(unit: int) -> tuple[list[Block], dict[str, int], int]:
        """Segments of ``unit`` bars as patterns: (placements, uses per pattern, patterns made)."""
        segments = []
        for k in range(0, len(bars), unit):
            group = bars[k:k + unit]
            start = group[0][0]
            span = group[0][1]
            if any(abs(g[1] - span) > 1e-6 for g in group):       # a meter change: bar by bar there
                for g in group:
                    segments.append((g[0], g[1], 1, g[2]))
                continue
            segments.append((start, span, len(group), [h for g in group for h in g[2]]))

        made: list[tuple[tuple, set, Pattern]] = []           # (shape key, hit set, pattern)
        blocks: list[Block] = []
        uses: dict[str, int] = {}
        for start, span, count, inside in segments:
            if not inside:
                continue
            shape = (span, count)
            cells = {(round((b - start) * 12), lane_of(k)[0]) for b, k, _v in inside}
            # The same bar played again, give or take a hit (a crash on the one, a ghost note), is the
            # same groove: a beatboxer would not learn it twice.
            pattern = next((p for key, have, p in made if key == shape
                            and len(cells ^ have) <= max(1, int(0.1 * max(len(cells), len(have))))), None)
            if pattern is None:
                pattern = Pattern(
                    name=name, bars=count, beats_per_bar=span,
                    color=PATTERN_COLOURS[len(made) % len(PATTERN_COLOURS)],
                    lanes=[DrumLane(id=lane.id, name=lane.name, category=lane.category) for lane in lanes],
                )
                for b, k, v in inside:
                    pattern.hits.append(DrumHit(beat=b - start, lane=lane_id[lane_of(k)[0]],
                                                velocity=v / 127.0, pitch=float(_TOM_PITCH.get(k, 0))))
                pattern.beat_grids = _beat_grids([b - start for b, _k, _v in inside], span * count)
                made.append((shape, cells, pattern))
            uses[pattern.id] = uses.get(pattern.id, 0) + 1
            length = span * count
            last = blocks[-1] if blocks else None
            if last is not None and last.pattern is pattern and abs(last.start + last.length - start) < 1e-6:
                last.length += length
            else:
                blocks.append(Block(pattern, start, length))
        return blocks, uses, len(made)

    # A groove that repeats every two bars reads better as one two-bar pattern than as bars A, B, A, B.
    one = make(1)
    two = make(2)
    blocks, uses, count = two if len(two[0]) + two[2] < 0.8 * (len(one[0]) + one[2]) else one

    # A pattern heard once, between grooves, is a fill: named so, and numbered apart from the grooves.
    fills = 0
    grooves = 0
    for pattern in {id(b.pattern): b.pattern for b in blocks}.values():
        if uses[pattern.id] == 1 and count > 1:
            fills += 1
            pattern.name = f"Fill {fills}"
        else:
            grooves += 1
            pattern.name = f"{name} {grooves}"
    return blocks


def summary(blocks: list[Block]) -> str:
    """"3 patterns (2 grooves, 1 fill) over 40 bars", for the import screen."""
    pats = list({id(b.pattern): b.pattern for b in blocks}.values())
    fills = sum(1 for p in pats if p.name.startswith("Fill"))
    bars = sum(round(b.length / max(1e-6, b.pattern.beats_per_bar)) for b in blocks)
    kinds = f"{len(pats) - fills} groove{'s' if len(pats) - fills != 1 else ''}"
    if fills:
        kinds += f", {fills} fill{'s' if fills != 1 else ''}"
    return f"{len(pats)} pattern{'s' if len(pats) != 1 else ''} ({kinds}) over {bars} bars"
