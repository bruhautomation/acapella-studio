"""Read a born-digital sheet-music PDF into parts: notes with exact pitch, rhythm, ties, voices and lyrics.

Pipeline per page: staves (5 evenly spaced horizontal strokes) -> systems -> barlines/measures -> clefs, key
and time signatures -> noteheads + stems + beams/flags + dots -> events (notes/chords/rests) -> voices ->
onsets -> ties -> lyrics. Then systems are joined into parts across pages, matching staves to parts by their
printed names (exact text, so "S." / "Soprano" / "Bar." are read, not guessed) and by clef and range when a
system hides empty staves.

Two independent clocks keep the rhythm honest: the durations written on the notes, and the horizontal
positions (notes at the same x in a system sound together). Every bar is checked against its time
signature; a voice whose durations do not fill its bar is re-timed from the positions of the voices that
do, and the bar is reported in ``issues`` so the user knows where to look.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np

from .extract import Glyph, PageData, Seg, Shape, Word

STEP_SEMITONES = [0, 2, 4, 5, 7, 9, 11]          # C D E F G A B
SHARP_ORDER = [3, 0, 4, 1, 5, 2, 6]              # F C G D A E B (letter indexes)
FLAT_ORDER = [6, 2, 5, 1, 4, 0, 3]               # B E A D G C F
HEADS = {"noteheadBlack": 1.0, "noteheadHalf": 2.0, "noteheadWhole": 4.0, "noteheadDoubleWhole": 8.0,
         "noteheadXBlack": 1.0}
RESTS = {"restWhole": 4.0, "restHalf": 2.0, "restQuarter": 1.0, "rest8th": 0.5, "rest16th": 0.25,
         "rest32nd": 0.125, "rest64th": 0.0625}
FLAGS = {"flag8thUp": 1, "flag8thDown": 1, "flag16thUp": 2, "flag16thDown": 2, "flag32ndUp": 3, "flag32ndDown": 3}
ACCID = {"accidentalSharp": 1, "accidentalFlat": -1, "accidentalNatural": 0, "accidentalDoubleSharp": 2,
         "accidentalDoubleFlat": -2}
DIGITS = {f"timeSig{i}": i for i in range(10)}
TRACE: list | None = None     # set to [] to collect decisions for debugging
TUPLET_DIGITS = {**DIGITS, **{f"tuplet{i}": i for i in range(10)}}


def step_of(letter: int, octave: int) -> int:
    return octave * 7 + letter


# ===================================================================================================== layout
@dataclass
class Staff:
    page: int
    top: float           # y of the top line
    sp: float            # staff space
    x0: float
    x1: float
    system: int = -1
    label: str = ""
    clef_events: list = field(default_factory=list)   # (x, bottom_step)
    barlines: list = field(default_factory=list)

    @property
    def bottom(self) -> float:
        return self.top + 4 * self.sp

    @property
    def mid(self) -> float:
        return self.top + 2 * self.sp

    def pos(self, y: float) -> float:
        """Staff position: 0 = bottom line, 1 = first space, 8 = top line (half-spaces, y up)."""
        return (self.bottom - y) / (self.sp / 2)

    def y_of(self, pos: float) -> float:
        return self.bottom - pos * self.sp / 2


def _merge_horizontal(segs: list[Seg]) -> list[Seg]:
    """Join collinear horizontal pieces that touch or overlap. Some writers (MuseScore 1) draw every staff
    line bar by bar; read piecewise, each bar looked like a staff of its own."""
    rows: dict[float, list[Seg]] = defaultdict(list)
    for s in segs:
        if s.horizontal:
            rows[round((s.y0 + s.y1) / 2, 1)].append(s)
    out = []
    for y, row in rows.items():
        row.sort(key=lambda s: s.x0)
        cur = Seg(row[0].x0, y, row[0].x1, y, row[0].width)
        for s in row[1:]:
            if s.x0 <= cur.x1 + 1.0:
                cur.x1 = max(cur.x1, s.x1)
            else:
                out.append(cur)
                cur = Seg(s.x0, y, s.x1, y, s.width)
        out.append(cur)
    return out


def find_staves(page: PageData) -> list[Staff]:
    hs = [s for s in _merge_horizontal(page.segs) if s.x1 - s.x0 > 30]
    # group lines with the same horizontal extent
    rows: dict[tuple, list[float]] = defaultdict(list)
    for s in hs:
        rows[(round(s.x0 / 3), round(s.x1 / 3))].append(round((s.y0 + s.y1) / 2, 2))
    staves = []
    used = set()
    for (kx0, kx1), ys in rows.items():
        ys = sorted(set(ys))
        i = 0
        while i + 4 < len(ys):
            g = np.diff(ys[i:i + 5])
            if g.min() > 1.5 and (g.max() - g.min()) < 0.12 * g.mean():
                xs = [s for s in hs if abs(round((s.y0 + s.y1) / 2, 2) - ys[i]) < 0.05
                      and round(s.x0 / 3) == kx0 and round(s.x1 / 3) == kx1]
                key = (round(ys[i], 1), kx0)
                if key not in used:
                    used.add(key)
                    staves.append(Staff(page.index, ys[i], float(g.mean()), min(s.x0 for s in xs),
                                        max(s.x1 for s in xs)))
                i += 5
            else:
                i += 1
    # Five equal lines evenly spaced are not always a staff: the lyric extender lines ("peace,____") under
    # five singers' staves, the same length and 80 pt apart, read as a "staff" with 80 pt spaces, split
    # the system and, holding no barline, crashed the reader. A staff space is a few points; one far from
    # the page's usual size is not a staff.
    if staves:
        usual = float(np.median([s.sp for s in staves]))
        staves = [s for s in staves if s.sp <= 2.5 * usual and s.sp < 30.0]
    staves.sort(key=lambda s: (s.top, s.x0))
    # One staff drawn in pieces (GIA's engraving draws a stretch of a staff's lines again, so a 40 pt piece
    # was found on top of the full-width staff): staves at the same height whose extents overlap or touch
    # are one staff. Left apart, the piece split its system in two and, holding no barline, crashed the
    # reader -- the whole PDF fell back to picture recognition.
    merged: list[Staff] = []
    for st in staves:
        same = next((m for m in merged if abs(m.top - st.top) < 0.5 * min(m.sp, st.sp)
                     and st.x0 <= m.x1 + 2 * st.sp and st.x1 >= m.x0 - 2 * st.sp), None)
        if same is None:
            merged.append(st)
        else:
            same.x0, same.x1 = min(same.x0, st.x0), max(same.x1, st.x1)
    return merged


def group_systems(page: PageData, staves: list[Staff], first_index: int) -> list[list[Staff]]:
    """Staves joined by a vertical stroke at their left edge (system barline/bracket) form a system;
    otherwise staves that share an x-extent and are closer than ~11 spaces apart."""
    if not staves:
        return []
    vs = [s for s in page.segs if s.vertical]
    systems: list[list[Staff]] = [[staves[0]]]
    for st in staves[1:]:
        prev = systems[-1][-1]
        # the system line may be one stroke or one stroke per staff pair (MuseScore 4): either way
        # something at the left edge must bridge the gap between the two staves
        linked = any(abs(v.x0 - st.x0) < 1.2 * st.sp and v.y0 <= prev.bottom + 0.5 * st.sp
                     and v.y1 >= st.top - 0.3 * st.sp for v in vs)
        if not linked:
            linked = any(g.name in ("brace", "bracketTop", "bracketBottom") and g.x1 <= st.x0 + st.sp
                         and g.x1 >= st.x0 - 4 * st.sp and g.y0 <= prev.bottom and g.y1 >= st.top
                         for g in page.glyphs)
        if not linked:
            linked = any(sh.kind != "curve" or True for sh in page.shapes
                         if sh.x1 <= st.x0 + st.sp and sh.x1 >= st.x0 - 3 * st.sp
                         and sh.y0 <= prev.top + st.sp and sh.y1 >= st.bottom - st.sp)
        same_x = abs(prev.x0 - st.x0) < 2 * st.sp and abs(prev.x1 - st.x1) < 2 * st.sp
        if linked and same_x:
            systems[-1].append(st)
        else:
            systems.append([st])
    for k, sysm in enumerate(systems):
        for st in sysm:
            st.system = first_index + k
    return systems


def _ledger_owner(g: Glyph, st: Staff, staves: list[Staff], ledgers: list[Seg]) -> Staff | None:
    """A notehead between two staves belongs to the one its ledger lines lead to. (An alto's low F# with
    three ledgers can sit nearer the tenor staff than its own.)"""
    if st.top - 0.6 * st.sp <= g.cy <= st.bottom + 0.6 * st.sp:
        return None                                    # on its staff: nothing to decide

    def has_ledger_toward(o: Staff) -> bool:
        if g.cy > o.bottom + 0.6 * o.sp:
            y = o.bottom + o.sp                       # first ledger below the staff
        elif g.cy < o.top - 0.6 * o.sp:
            y = o.top - o.sp                          # first ledger above
        else:
            return False
        return any(abs(l.y0 - y) < 0.25 * o.sp and l.x0 - 0.3 * o.sp <= g.cx <= l.x1 + 0.3 * o.sp for l in ledgers)

    near = sorted((o for o in staves if o.x0 - 3 * o.sp <= g.cx <= o.x1 + o.sp
                   and o.top - 7 * o.sp <= g.cy <= o.bottom + 7 * o.sp), key=lambda o: abs(g.cy - o.mid))
    owners = [o for o in near if has_ledger_toward(o)]
    if owners and owners[0] is not st and not has_ledger_toward(st):
        return owners[0]
    return None


def staff_of(staves: list[Staff], y: float, x: float | None = None, reach: float = 6.0) -> Staff | None:
    best, bd = None, 9e9
    for st in staves:
        if x is not None and not (st.x0 - 3 * st.sp <= x <= st.x1 + st.sp):
            continue
        if st.top - reach * st.sp <= y <= st.bottom + reach * st.sp:
            d = abs(y - st.mid)
            if d < bd:
                best, bd = st, d
    return best


# ===================================================================================================== events
@dataclass
class Head:
    g: Glyph
    staff: Staff
    pos: int
    kind: float          # base duration in quarters from the head shape
    stem: "Stem | None" = None
    accidental: int | None = None
    tied_to_next: bool = False
    tied_from_prev: bool = False


@dataclass
class Stem:
    seg: Seg
    up: bool
    heads: list = field(default_factory=list)
    beams: int = 0
    flags: int = 0
    beam_ids: set = field(default_factory=set)


@dataclass
class Event:
    staff: Staff
    x: float
    heads: list           # [] for a rest
    base: float           # quarters before dots / tuplets
    dots: int = 0
    tuplet: float = 1.0
    voice: int = 1
    rest_pos: float = 0.0
    full_measure_rest: bool = False
    measure: int = -1
    onset: float = 0.0
    lyric: str = ""
    hyphen_after: bool = False
    verses: dict = field(default_factory=dict)      # (depth sp, line no., lines) -> syllable; see _align_line

    @property
    def is_rest(self) -> bool:
        return not self.heads

    @property
    def duration(self) -> float:
        d = self.base * (2.0 - 0.5 ** self.dots) * self.tuplet
        return d


@dataclass
class SystemRead:
    page: int
    staves: list[Staff]
    measures: list[tuple[float, float]]     # x ranges
    events: dict = field(default_factory=dict)  # staff id -> [Event]
    time_sigs: list = field(default_factory=list)   # (x, num, den)
    key_sigs: dict = field(default_factory=dict)    # staff id -> [(x, fifths)]
    issues: list = field(default_factory=list)
    repeat_start: set = field(default_factory=set)  # measures (indices in this system) a repeat starts at
    repeat_end: set = field(default_factory=set)    # measures a repeat ends after
    endings: dict = field(default_factory=dict)     # measure -> (1,) / (2,) ...: a 1st / 2nd-time bar
    multirest: dict = field(default_factory=dict)   # measure -> N: one printed bar standing for N rest bars
    jumps: list = field(default_factory=list)       # [(kind, measure)]: "segno", "coda", "to_coda", "fine",
                                                    # "dc", "ds" -- see _jumps
    mark_words: set = field(default_factory=set)    # id() of words that are navigation marks, not lyrics


def _bottom_step(name: str, center_pos: float, octave_shift: int = 0) -> int:
    if name.startswith("gClef"):
        base = step_of(2, 4)                       # E4 on the bottom line
        if name == "gClef8vb":
            base -= 7
    elif name.startswith("fClef"):
        base = step_of(4, 2)                       # G2
        if name == "fClef8vb":
            base -= 7
    elif name == "cClef":
        line = int(round(center_pos))              # the C clef's centre marks middle C
        base = step_of(0, 4) - line
    else:
        base = step_of(2, 4)
    return base + 7 * octave_shift


def read_system(page: PageData, staves: list[Staff], words: list[Word],
                page_staves: list[Staff] | None = None) -> SystemRead:
    sp = float(np.median([s.sp for s in staves]))
    glyphs = page.glyphs
    sysr = SystemRead(page.index, staves, [])
    sid = {id(s): s for s in staves}
    top, bottom = staves[0].top, staves[-1].bottom

    # --- barlines --------------------------------------------------------------------------------------
    vs = [v for v in page.segs if v.vertical and v.y1 - v.y0 > 2.5 * sp]
    head_boxes = [g for g in glyphs if g.name in HEADS]

    def is_stem(v: Seg) -> bool:
        """A stroke touching a notehead's side, within reach of its centre, is a stem -- however long.
        Long chord stems used to cross a whole staff and be taken for barlines, splitting a bar in two."""
        for g in head_boxes:
            if (abs(g.x1 - v.x0) < 0.35 * sp or abs(g.x0 - v.x0) < 0.35 * sp) and v.y0 - 0.7 * sp <= g.cy <= v.y1 + 0.7 * sp:
                return True
        return False

    xs = []
    for st in staves:
        for v in vs:
            if not (st.x0 + 0.5 * sp < v.x0 <= st.x1 + 0.5 * sp):
                continue
            spans_staff = v.y0 <= st.top + 0.15 * sp and v.y1 >= st.bottom - 0.15 * sp
            if spans_staff and not is_stem(v):
                xs.append(v.x0)
    xs.sort()
    bars: list[float] = []
    for x in xs:
        if bars and x - bars[-1] < 0.9 * sp:
            bars[-1] = max(bars[-1], x)    # double / final barline: the right-most stroke ends the bar
        else:
            bars.append(x)
    x_start = staves[0].x0
    bars = [b for b in bars if b - x_start > 1.0 * sp]
    edges = [x_start] + bars
    if staves[0].x1 - edges[-1] > 2 * sp:
        edges.append(staves[0].x1)
    sysr.measures = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

    def measure_at(x: float) -> int:
        for i, (a, b) in enumerate(sysr.measures):
            if a - 0.2 * sp <= x < b:
                return i
        return len(sysr.measures) - 1 if x >= sysr.measures[-1][1] else 0

    # --- glyphs to staves ------------------------------------------------------------------------------
    # Each glyph belongs to the nearest staff on the whole page: asking only this system's staves let a
    # system claim a sharp from the system above, which then read as a key change.
    everyone = page_staves or staves
    ledgers = [s for s in page.segs if s.horizontal and 0.8 * sp < s.x1 - s.x0 < 3.5 * sp]
    mine: dict[int, list[Glyph]] = defaultdict(list)
    for g in glyphs:
        if not g.name:
            continue
        if not (top - 8 * sp <= g.cy <= bottom + 8 * sp) or not (x_start - 4 * sp <= g.cx <= staves[0].x1 + sp):
            continue
        st = staff_of(everyone, g.cy, g.cx)
        if g.name in HEADS and st is not None:
            st = _ledger_owner(g, st, everyone, ledgers) or st
        if st is not None and id(st) in sid:
            mine[id(st)].append(g)

    # Grace notes are engraved at ~60-70% of the music font's size and take no time: counted as notes they
    # overfilled the bar and pushed everything after them late. Their heads, flags, accidentals and dots go
    # (a grace note's sharp must not change the main note); the rest -- time signature digits, tuplet
    # numbers -- stays whatever its size.
    for st in staves:
        gl = mine[id(st)]
        sizes = [g.size for g in gl if g.name in HEADS and g.font != "(outline)"]
        if len(sizes) < 3:
            continue
        normal = float(np.median(sizes))
        mine[id(st)] = [g for g in gl if not (
            g.size < 0.85 * normal and g.font != "(outline)"
            and (g.name in HEADS or g.name.startswith(("flag", "accidental")) or g.name == "augmentationDot"))]

    # --- clefs, key and time signatures ---------------------------------------------------------------
    for st in staves:
        gl = mine[id(st)]
        clefs = sorted([g for g in gl if g.name.endswith("Clef") or g.name.endswith("Clef8vb")], key=lambda g: g.cx)
        st.clef_events = []
        for c in clefs:
            name = c.name
            # a small "8" right under/over a G clef: tenor (treble 8vb) clef
            for d in gl:
                if d.name == "timeSig8" and c.x0 - 0.5 * sp <= d.cx <= c.x1 + 0.5 * sp and d.size < c.size * 0.8:
                    if d.cy > st.bottom:
                        name = name + "8vb" if not name.endswith("8vb") else name
            # ...or any small symbol hanging under a G clef's tail: fonts outside the SMuFL world draw that "8"
            # their own way (Musicnotes: its own tiny font, whose "8" reads closest to the "s" of a dynamic),
            # and nothing else is ever printed there -- missing it put the whole tenor part an octave high
            if name == "gClef":
                for d in gl:
                    if d is not c and d.name not in HEADS and d.name not in RESTS \
                            and c.x0 - 0.5 * sp <= d.cx <= c.x1 + 0.5 * sp \
                            and st.bottom < d.cy < st.bottom + 2.5 * sp \
                            and (d.y1 - d.y0) < 0.5 * (c.y1 - c.y0):
                        name = "gClef8vb"
                        break
                # ...or, in a PDF drawn as outlines, the "8" is a small filled shape there that reads as no symbol
                if name == "gClef" and c.font == "(outline)":
                    for shp in page.shapes:
                        cx, cy = (shp.x0 + shp.x1) / 2, (shp.y0 + shp.y1) / 2
                        if shp.kind == "curve" and c.x0 - 0.5 * sp <= cx <= c.x1 + 0.5 * sp \
                                and st.bottom < cy < st.bottom + 2.5 * sp and (shp.y1 - shp.y0) < 0.5 * (c.y1 - c.y0):
                            name = "gClef8vb"
                            break
            # ...or drawn as text (LilyPond sets the "8" in the text font)
            for w in words:
                if w.text == "8" and c.x0 - 0.5 * sp <= w.cx <= c.x1 + 0.5 * sp and c.y1 - 1.5 * sp <= w.cy <= c.y1 + 2 * sp \
                        and w.cy > st.bottom and not name.endswith("8vb"):
                    name += "8vb"
            st.clef_events.append((c.cx, _bottom_step(name, st.pos(c.cy))))
        if not st.clef_events:
            st.clef_events = [(st.x0, step_of(2, 4))]
    # time signatures: digits stacked on a staff, not tuplet numbers (those sit outside the staff)
    ts_found = []
    for st in staves:
        digs = [g for g in mine[id(st)] if (g.name in DIGITS or g.name in ("timeSigCommon", "timeSigCutCommon"))
                and st.top - 0.3 * sp <= g.cy <= st.bottom + 0.3 * sp and g.size >= 0.8 * max(1e-6, _staff_size(mine[id(st)]))]
        cols: list[list[Glyph]] = []
        for g in sorted(digs, key=lambda g: g.cx):
            if cols and g.cx - cols[-1][-1].cx < 1.6 * sp:
                cols[-1].append(g)
            else:
                cols.append([g])
        for col in cols:
            if any(g.name == "timeSigCommon" for g in col):
                ts_found.append((col[0].cx, 4, 4))
                continue
            if any(g.name == "timeSigCutCommon" for g in col):
                ts_found.append((col[0].cx, 2, 2))
                continue
            upper = sorted([g for g in col if g.cy < st.mid], key=lambda g: g.cx)
            lower = sorted([g for g in col if g.cy >= st.mid], key=lambda g: g.cx)
            if upper and lower:
                num = int("".join(str(DIGITS[g.name]) for g in upper))
                den = int("".join(str(DIGITS[g.name]) for g in lower))
                if den in (1, 2, 4, 8, 16, 32) and 0 < num <= 32:
                    ts_found.append(((upper[0].cx + lower[0].cx) / 2, num, den))
    ts_found.sort()
    for x, n, d in ts_found:
        if not sysr.time_sigs or abs(sysr.time_sigs[-1][0] - x) > 2 * sp:
            sysr.time_sigs.append((x, n, d))

    # --- stems, beams, flags ----------------------------------------------------------------------------
    heads: list[Head] = []
    for st in staves:
        for g in mine[id(st)]:
            if g.name in HEADS:
                p = st.pos(g.cy)
                heads.append(Head(g, st, int(round(p)), HEADS[g.name]))
    stem_segs = [v for v in page.segs if v.vertical and 1.5 * sp < v.y1 - v.y0 < 12 * sp
                 and top - 8 * sp < v.y0 < bottom + 8 * sp and v.width < 0.4 * sp]
    stems: list[Stem] = []
    for v in stem_segs:
        att = []
        for h in heads:
            if h.g.cy < v.y0 - 0.7 * sp or h.g.cy > v.y1 + 0.7 * sp:
                continue
            if abs(h.g.x1 - v.x0) < 0.35 * sp or abs(h.g.x0 - v.x0) < 0.35 * sp:
                att.append(h)
        if not att:
            continue
        mid = (v.y0 + v.y1) / 2
        lowest = max(att, key=lambda h: h.g.cy)
        up = lowest.g.cy > mid                     # heads at the bottom end: stem goes up
        # heads must sit at the attached end of the stem
        if up:
            att = [h for h in att if h.g.cy >= v.y1 - 0.8 * sp - (max(a.g.cy for a in att) - min(a.g.cy for a in att))]
        stem = Stem(v, up, att)
        for h in att:
            if h.stem is None or abs(h.stem.seg.x0 - h.g.cx) > abs(v.x0 - h.g.cx):
                h.stem = stem
        stems.append(stem)
    stems = [s for s in stems if any(h.stem is s for h in s.heads)]
    for s in stems:
        s.heads = [h for h in s.heads if h.stem is s]
    beams = [sh for sh in page.shapes if sh.kind == "poly" and sh.x1 - sh.x0 > 0.8 * sp
             and 0.25 * sp < _thickness(sh) < 0.9 * sp]
    for s in stems:
        far = s.seg.y0 if s.up else s.seg.y1
        hits = []
        for k, b in enumerate(beams):
            if b.x0 - 0.15 * sp <= s.seg.x0 <= b.x1 + 0.15 * sp:
                yb = _poly_y_at(b, s.seg.x0)
                if yb is not None and (abs(yb - far) < 3.2 * sp) and (
                        (s.up and yb < s.seg.y1 - sp) or (not s.up and yb > s.seg.y0 + sp)):
                    hits.append((k, yb))
        s.beam_ids = {k for k, _ in hits}
        s.beams = len(_distinct_levels([y for _, y in hits], 0.45 * sp))
    allg = [g for st in staves for g in mine[id(st)]]
    for g in allg:
        if g.name in FLAGS:
            best, bd = None, 9e9
            for s in stems:
                d = abs(g.x0 - s.seg.x0)
                far = s.seg.y0 if s.up else s.seg.y1
                if d < 0.6 * sp and (s.seg.y0 - sp <= g.cy <= s.seg.y1 + sp):
                    dd = d + abs(g.cy - far) / sp
                    if dd < bd:
                        best, bd = s, dd
            if best is not None:
                best.flags = max(best.flags, FLAGS[g.name])

    # --- accidentals (by note) and key signatures -------------------------------------------------------
    # An accidental with a notehead just to its right (same pitch) belongs to that note. The rest are
    # chained into runs (same kind, < 1.6 spaces apart); a run is a key signature when it starts the line
    # (before any note) or follows a barline. Naturals alone cancel to C major / A minor; naturals followed
    # by sharps or flats are a cancellation and the sharps/flats are the new key.
    first_x = {}
    for st in staves:
        xs_ev = [g.x0 for g in mine[id(st)] if g.name in HEADS or g.name in RESTS]
        first_x[id(st)] = min(xs_ev) if xs_ev else st.x1
    for st in staves:
        loose = []
        for g in sorted((g for g in mine[id(st)] if g.name in ACCID), key=lambda g: g.cx):
            pf = st.pos(g.cy if g.name != "accidentalFlat" else g.cy + 0.35 * st.sp)
            p = int(round(pf))
            target = None
            for h in heads:
                if h.staff is st and 0 < h.g.x0 - g.x1 < 2.2 * st.sp and abs(h.pos - p) <= 1:
                    if target is None or h.g.x0 < target.g.x0:
                        target = h
            if target is not None and target.accidental is None:
                target.accidental = ACCID[g.name]
            elif target is None and -1.5 <= pf <= 9.5:
                loose.append(g)               # key signatures sit on the staff
        runs: list[list[Glyph]] = []
        for g in loose:
            kind = (ACCID[g.name] > 0) - (ACCID[g.name] < 0)
            if runs and g.x0 - runs[-1][-1].x1 < 1.0 * st.sp and kind == (
                    (ACCID[runs[-1][-1].name] > 0) - (ACCID[runs[-1][-1].name] < 0)):
                runs[-1].append(g)
            else:
                runs.append([g])
        keys = []
        for k, run in enumerate(runs):
            g0 = run[0]
            at_start = g0.x1 < first_x[id(st)]
            after_bar = any(0 < g0.x0 - b < 3.5 * st.sp for b in bars)
            after_cancel = k > 0 and ACCID[runs[k - 1][0].name] == 0 and g0.x0 - runs[k - 1][-1].x1 < 1.6 * st.sp
            if not (at_start or after_bar or after_cancel):
                continue
            kind = ACCID[g0.name]
            if kind == 0:
                keys.append((g0.cx, 0))
            elif kind in (1, -1):
                if after_cancel and keys:
                    keys.pop()
                keys.append((g0.cx, len(run) * kind))
        sysr.key_sigs[id(st)] = keys

    # --- events ----------------------------------------------------------------------------------------
    events: dict[int, list[Event]] = defaultdict(list)
    for s in stems:
        st = s.heads[0].staff
        base = min(h.kind for h in s.heads)
        base = base / (2 ** max(s.beams, s.flags))
        events[id(st)].append(Event(st, s.seg.x0, sorted(s.heads, key=lambda h: h.pos), base))
    for h in heads:
        if h.stem is None:
            # stemless: whole notes (or a head whose stem was not found); stack heads at the same x as a chord
            evs = events[id(h.staff)]
            same = [e for e in evs if e.heads and e.heads[0].stem is None and abs(e.x - h.g.cx) < 0.5 * sp]
            if same:
                same[0].heads.append(h)
            else:
                evs.append(Event(h.staff, h.g.cx, [h], h.kind))
    for st in staves:
        for g in mine[id(st)]:
            if g.name in RESTS:
                base = RESTS[g.name]
                if g.name in ("restWhole", "restHalf") and g.x1 - g.x0 > 0.6 * st.sp:
                    # Same rectangle in many fonts: a whole rest hangs from a line (its top edge on it), a half
                    # rest sits on one (its bottom edge on it). Lines are the even staff positions; a space is
                    # an odd one, so "nearest whole number" could not tell the edges apart -- a whole rest's
                    # top on line 4 (6.04) and its bottom in the space below (4.98) both looked "on a line",
                    # and every whole-bar rest in a Musicnotes score read as a half rest.
                    top_pos, bot_pos = st.pos(g.y0), st.pos(g.y1)

                    def off_line(pos: float) -> float:
                        return abs(pos - 2 * round(pos / 2))

                    base = 4.0 if off_line(top_pos) < off_line(bot_pos) else 2.0
                events[id(st)].append(Event(st, g.cx, [], base, rest_pos=st.pos(g.cy)))
    # dots
    # An augmentation dot and a repeat-sign dot are the same round dot in many fonts; only a repeat dot sits
    # right beside a barline, so decide by place, not by which reference the shape matched.
    dots = [g for g in allg if g.name == "augmentationDot" or (
        g.name == "repeatDot" and not any(abs(g.cx - b) < 1.2 * sp for b in bars))]
    for st in staves:
        for e in events[id(st)]:
            ref_x1 = max((h.g.x1 for h in e.heads), default=None)
            ys = [h.g.cy for h in e.heads]
            if e.is_rest:
                rg = [g for g in mine[id(st)] if g.name in RESTS and abs(g.cx - e.x) < 0.1]
                if not rg:
                    continue
                ref_x1, ys = rg[0].x1, [rg[0].cy]
            else:
                # another voice's head printed right against this one (a second, or voices offset to keep
                # their stems apart): the dots go after both heads
                for o in events[id(st)]:
                    for h in o.heads:
                        if o is not e and -0.2 * st.sp < h.g.x0 - ref_x1 < 0.6 * st.sp and \
                                min(abs(h.g.cy - y) for y in ys) < 2.5 * st.sp:
                            ref_x1 = max(ref_x1, h.g.x1)
            # A chord prints one dot per head, one above the other: that is still one dot. Count the
            # columns of dots, not the dots (a double dot is two columns side by side).
            cols: list[float] = []
            for d in sorted(dots, key=lambda g: g.cx):
                if 0 < d.cx - ref_x1 < 1.4 * st.sp + len(cols) * 0.8 * st.sp and \
                        min(abs(d.cy - y) for y in ys) < 0.8 * st.sp:
                    if not cols or d.cx - cols[-1] > 0.35 * st.sp:
                        cols.append(d.cx)
            e.dots = min(len(cols), 2)
    # tuplets: a number outside the staff over/under a group -- a music-font glyph (MuseScore) or text
    # (LilyPond sets it in the text font). The group is what its bracket spans, else its beam group, else
    # the n nearest events. Rests inside the bracket count too.
    hsegs = [s for s in page.segs if s.horizontal and s.x1 - s.x0 > 0.3 * sp]
    #: beams (filled polygons) and bracket lines: what a tuplet number is printed against
    beam_like = [s for s in page.shapes if s.kind == "poly"] + hsegs
    for st in staves:
        marks = [(g.cx, g.cy, TUPLET_DIGITS[g.name]) for g in mine[id(st)]
                 if g.name in TUPLET_DIGITS and not (st.top - 0.3 * st.sp <= g.cy <= st.bottom + 0.3 * st.sp)]
        nxt = [o for o in staves if o.top > st.top]
        below_limit = min([o.top for o in nxt], default=st.bottom + 8 * st.sp)
        for w in words:
            # neighbouring tuplet numbers can merge into one "333" word: split it evenly
            # engravers set tuplet numbers small and italic; an upright number is a page / bar number --
            # unless it sits right by a beam or bracket, as Musicnotes prints its (upright) triplet 3s
            if not re.fullmatch(r"[3567]+", w.text) or not (st.x0 < w.cx < st.x1) or w.size > 2.6 * st.sp:
                continue
            # a text box runs from ascender to descender, so its centre sits low: test the digit's middle
            ymid = w.y0 + 0.4 * (w.y1 - w.y0)
            if not w.italic and not any(
                    b.x0 - 0.5 * st.sp <= w.cx <= b.x1 + 0.5 * st.sp and abs((b.y0 + b.y1) / 2 - ymid) < 2.0 * st.sp
                    for b in beam_like):
                continue
            if not (st.top - 5 * st.sp < ymid < st.top + 0.2 * st.sp
                    or st.bottom - 0.2 * st.sp < ymid < min(st.bottom + 5 * st.sp, below_limit - st.sp)):
                continue
            k = len(w.text)
            for i, ch in enumerate(w.text):
                cx = w.x0 + (i + 0.5) * (w.x1 - w.x0) / k
                if any(abs(cx - c.cx) < 2 * st.sp for c in mine[id(st)] if c.name.endswith(("Clef", "Clef8vb"))):
                    continue
                marks.append((cx, ymid, int(ch)))
        for mx, my, n in marks:
            if n not in (3, 5, 6, 7):
                continue
            ratio = {3: 2 / 3, 5: 4 / 5, 6: 4 / 6, 7: 4 / 7}[n]
            row = [s for s in hsegs if abs(s.y0 - my) < 1.2 * st.sp or abs(s.y1 - my) < 1.2 * st.sp]
            left = [s for s in row if s.x1 <= mx and mx - s.x1 < 2 * st.sp]
            right = [s for s in row if s.x0 >= mx and s.x0 - mx < 2 * st.sp]
            group: list = []
            if left and right:
                bx0 = min(s.x0 for s in left)
                bx1 = max(s.x1 for s in right)
                group = [e for e in events[id(st)] if bx0 - 0.6 * st.sp <= e.x <= bx1 + 0.6 * st.sp]
            if len(group) < 2:
                evs = sorted([e for e in events[id(st)] if not e.is_rest and abs(e.x - mx) < 4 * st.sp],
                             key=lambda e: abs(e.x - mx))
                beam_sets = [e.heads[0].stem.beam_ids for e in evs if e.heads[0].stem is not None]
                if beam_sets and beam_sets[0]:
                    common = beam_sets[0]
                    beamed = sorted([e for e in events[id(st)] if not e.is_rest and e.heads[0].stem is not None
                                     and e.heads[0].stem.beam_ids & common], key=lambda e: e.x)
                    # a beam can carry more than the tuplet (16th triplet + an eighth under one beam): take
                    # the run under the number that holds exactly n of its shortest value
                    best_w, best_d = None, 9e9
                    for a in range(len(beamed)):
                        for b in range(a + 1, len(beamed) + 1):
                            win = beamed[a:b]
                            unit = min(e.base for e in win)
                            tot = sum(e.base * (2.0 - 0.5 ** e.dots) for e in win)
                            if abs(tot - n * unit) < 1e-6:
                                centre = (win[0].x + win[-1].x) / 2
                                if abs(centre - mx) < best_d:
                                    best_w, best_d = win, abs(centre - mx)
                    group = best_w or beamed
                if len(group) < 2:
                    group = sorted(evs[:n], key=lambda e: e.x)
            for e in group:
                e.tuplet = ratio
            if TRACE is not None:
                TRACE.append(("tuplet", round(mx, 1), round(my, 1), n, bool(left and right),
                              [round(e.x, 1) for e in group]))

    # --- measures, voices, onsets ----------------------------------------------------------------------
    # a sliver between two strokes with nothing in it is part of a repeat sign (thin line, dots, thick
    # line), not a bar: merge it into its neighbour
    all_x = [e.x for st in staves for e in events[id(st)]]
    if len(sysr.measures) > 1:
        kept = []
        for a, b in sysr.measures:
            if b - a < 3 * sp and not any(a - 0.2 * sp <= x < b for x in all_x):
                if kept:
                    kept[-1] = (kept[-1][0], b)
                continue
            kept.append((a, b))
        sysr.measures = kept or sysr.measures
    for st in staves:
        for e in events[id(st)]:
            e.measure = measure_at(e.x)
    # an empty last stretch (a courtesy key / time signature, or the staff running on past an end-repeat)
    # is not a bar: a bar with nothing in it still shows a whole-bar rest
    while len(sysr.measures) > 1:
        last = len(sysr.measures) - 1
        if any(e.measure == last for st in staves for e in events[id(st)]):
            break
        sysr.measures.pop()
    _repeats(sysr, staves, mine, xs, words, page, sp)
    _jumps(sysr, staves, mine, words, sp)
    _multirests(sysr, staves, mine, words, events, sp)
    for st in staves:
        _assign_voices(events[id(st)], st)
    sysr.events = {id(st): sorted(events[id(st)], key=lambda e: (e.measure, e.voice, e.x)) for st in staves}
    _ties(page, staves, heads)
    # short horizontal strokes: a lyric hyphen drawn as a line (LilyPond, some MuseScore versions)
    dashes = [(sg.x0, sg.x1, (sg.y0 + sg.y1) / 2) for sg in page.segs
              if sg.horizontal and 0.1 * sp < sg.x1 - sg.x0 < 2.0 * sp]
    _lyrics(staves, [w for w in words if id(w) not in sysr.mark_words], sysr.events, sp, dashes)
    return sysr


ENDING_TEXT = re.compile(r"^(\d+)[.,]?((?:\s*[,&]?\s*\d+[.,]?)*)$")


# Navigation words, matched on the phrase lower-cased with spaces and dots taken out ("D.S. al Coda" ->
# "dsalcoda"). Order matters: the first match wins.
JUMP_TEXT = [
    # "al Fine" / "al Coda" may be cut short where the text runs off the page ("Da Capo a")
    ("dc", re.compile(r"^(dc|dacapo)(a(l(fine|coda|f\w*|c\w*)?)?)?$")),
    ("ds", re.compile(r"^(ds|dalsegno|segno)(a(l(fine|coda|f\w*|c\w*)?)?)?$")),
    ("to_coda", re.compile(r"^(to|al)coda$")),
    ("fine", re.compile(r"^fine$")),
    ("coda", re.compile(r"^coda$")),
]


def _jumps(sysr: SystemRead, staves: list[Staff], mine: dict, words: list, sp: float) -> None:
    """D.C., D.S., segno, To Coda, Coda and Fine on the top staff of a system -> sysr.jumps.

    Signs: the segno and coda glyphs mark the start of the bar they stand over. Words are joined into
    phrases along their line ("Da" "Capo" "al" "fine") and must be a whole phrase of their own, so a lyric
    that happens to be "fine" (in a line of other syllables) is not one. D.C., D.S., To Coda and Fine act at
    the end of a bar: engravers set them right-aligned to its closing barline, or -- placed at the bar's end
    in MusicXML -- just after that barline, at the start of the next bar; both mean the bar before. A coda
    sign beside "To Coda" belongs to it, not to the start of the coda."""
    st = staves[0]
    nm = len(sysr.measures)
    if not nm:
        return

    def measure_of(x: float) -> int:
        for i, (a, b) in enumerate(sysr.measures):
            if a - 0.2 * sp <= x < b:
                return i
        return nm - 1 if x >= sysr.measures[-1][1] else 0

    def ends_bar(x0: float, x1: float) -> int:
        for m, (a, b) in enumerate(sysr.measures):
            prev = sysr.measures[m - 1][0] if m else a
            if abs(x1 - b) < 1.0 * sp and x0 > prev - sp:
                return m                                    # right-aligned to the bar's closing barline
        for m, (_a, b) in enumerate(sysr.measures):
            if -0.5 * sp <= x0 - b < 2.5 * sp:
                return m                                    # set just after it, at the next bar's start
        return measure_of(x0)                               # set at a note inside the bar

    def starts_bar(x: float) -> int:
        for m, (_a, b) in enumerate(sysr.measures[:-1]):
            if abs(x - b) < 1.0 * sp:
                return m + 1                                # centred on the barline (LilyPond's marks)
        return measure_of(x)

    # phrases: words on one baseline near the top staff, joined while the gaps are word gaps
    near = [w for w in words if st.top - 7 * sp < w.cy < st.bottom + 6 * sp and st.x0 - 2 * sp < w.x0]
    rows: list[list] = []
    for w in sorted(near, key=lambda w: w.cy):
        if rows and abs(w.cy - rows[-1][0].cy) < 0.3 * w.size:
            rows[-1].append(w)
        else:
            rows.append([w])
    phrases = []
    for row in rows:
        row.sort(key=lambda w: w.x0)
        groups: list[list] = [[row[0]]]
        for w in row[1:]:
            if w.x0 - groups[-1][-1].x1 < 0.9 * w.size:
                groups[-1].append(w)
            else:
                groups.append([w])
        for g in groups:
            key = re.sub(r"[\s.]", "", " ".join(w.text for w in g).lower())
            for kind, pat in JUMP_TEXT:
                if pat.match(key):
                    phrases.append((kind, g))
                    break
    to_coda_spans = []
    for kind, g in phrases:
        x0, x1 = g[0].x0, g[-1].x1
        if kind == "coda":
            # "Coda" as a heading over the start of the coda; a lyric line does not hold it alone
            m = starts_bar(x0)
        else:
            m = ends_bar(x0, x1)
        if kind == "to_coda":
            to_coda_spans.append((x0, x1, (g[0].cy)))
        sysr.jumps.append((kind, m))
        sysr.mark_words |= {id(w) for w in g}
    for g in mine[id(st)]:
        if g.name == "segno":
            sysr.jumps.append(("segno", starts_bar(g.cx)))
        elif g.name == "coda":
            if any(x0 - 3 * sp < g.cx < x1 + 3 * sp and abs(g.cy - cy) < 3 * sp for x0, x1, cy in to_coda_spans):
                continue
            sysr.jumps.append(("coda", starts_bar(g.cx)))
        elif g.distance > 0.6 and g.cy < st.top - 0.5 * sp \
                and not any(x0 - 3 * sp < g.cx < x1 + 3 * sp and abs(g.cy - cy) < 3 * sp for x0, x1, cy in to_coda_spans):
            # A sign over the staff that matched nothing well: in a PDF re-saved through Ghostscript the music
            # font's codes are renumbered and a segno or coda can only be matched by shape, which may miss.
            # Kept as a candidate; score.py takes it for the segno / coda a D.S. or "To Coda" needs and lacks.
            sysr.jumps.append(("sign?", starts_bar(g.cx)))


def _repeats(sysr: SystemRead, staves: list[Staff], mine: dict, strokes: list[float], words: list, page,
             sp: float) -> None:
    """Repeat signs and 1st / 2nd endings, on the top staff.

    A repeat sign is a barline with two dots in the middle two spaces: dots to its left end a repeat, dots
    to its right start one. An ending is a bracket over the staff whose hook starts at a number ("1.",
    "2.", "1, 2.")."""
    st = staves[0]
    dots = [g for g in mine[id(st)] if g.name in ("repeatDot", "augmentationDot") and 2.2 < st.pos(g.cy) < 5.8]
    nm = len(sysr.measures)

    def measure_of(x: float) -> int:
        for i, (a, b) in enumerate(sysr.measures):
            if a - 0.2 * sp <= x < b:
                return i
        return nm - 1 if x >= sysr.measures[-1][1] else 0

    for d in dots:
        # the pair: another dot straight above or below it
        if not any(o is not d and abs(o.cx - d.cx) < 0.3 * sp and 1.5 * sp < abs(o.cy - d.cy) * 2 < 2.6 * sp
                   for o in dots):
            continue
        near = [x for x in strokes if abs(x - d.cx) < 1.6 * sp]
        if not near:
            continue
        bar = min(near, key=lambda x: abs(x - d.cx))
        if d.cx > bar:
            sysr.repeat_start.add(measure_of(d.cx + 0.3 * sp))
        else:
            sysr.repeat_end.add(measure_of(d.cx - 0.3 * sp))
    # endings: a number word above the top staff, under a horizontal line that runs to the right of it
    hsegs = [s for s in page.segs if s.horizontal and s.x1 - s.x0 > 2 * sp
             and st.top - 6 * sp < s.y0 < st.top - 0.5 * sp and st.x0 - 2 * sp <= s.x0 <= st.x1]
    for w in words:
        text = w.text.strip()
        m = ENDING_TEXT.match(text)
        # "1." / "2" / "1, 2." in upright type; a tuplet's bracketed "3" is italic
        if not m or w.italic or not (st.top - 6 * sp < w.cy < st.top) or not (st.x0 < w.x0 < st.x1):
            continue
        line = [s for s in hsegs if s.x0 - 1.5 * sp < w.x0 < s.x0 + 2 * sp and 0 < w.cy - s.y0 < 3 * sp]
        if not line:
            continue
        numbers = tuple(int(n) for n in re.findall(r"\d+", text))
        x1 = max(s.x1 for s in line)
        for i in range(measure_of(w.x0), measure_of(x1 - 0.5 * sp) + 1):
            sysr.endings[i] = numbers
    # LilyPond prints the number in the music font, just inside the bracket, as a bold digit that shape
    # matching may take for another sign ("2" for a sforzando "s"): a time-signature digit gives its number,
    # any other mark there is "the next ending" (0), numbered in score.py from the endings before it
    marks = [g for g in page.glyphs if g.name and g.name not in ("augmentationDot", "repeatDot")
             and st.top - 6 * sp < g.cy < st.top - 0.5 * sp and st.x0 - 2 * sp < g.cx < st.x1 + sp]
    for s in hsegs:
        mine_d = sorted((g for g in marks if s.x0 - 0.5 * sp < g.cx < s.x0 + 4 * sp and 0 < g.cy - s.y0 < 3 * sp),
                        key=lambda g: g.cx)
        if not mine_d or measure_of(s.x0 + 0.5 * sp) in sysr.endings:
            continue
        numbers = tuple(int(g.name[7:]) if g.name.startswith("timeSig") and g.name[7:].isdigit() else 0
                        for g in mine_d)
        for i in range(measure_of(s.x0 + 0.5 * sp), measure_of(s.x1 - 0.5 * sp) + 1):
            sysr.endings[i] = numbers


def _multirests(sysr: SystemRead, staves: list[Staff], mine: dict, words: list, events: dict,
                sp: float) -> None:
    """Multi-measure rests: one printed bar, with no notes in any staff and a number centred over it (an
    H-bar in MuseScore, rest blocks in LilyPond), standing for that many bars of rest. Read as one bar,
    every bar after it in that part came in early. The number must be centred on the bar: a bar number at
    the start of a line is not a count."""
    top = staves[0]
    for m, (mx0, mx1) in enumerate(sysr.measures):
        if any(e.measure == m and not e.is_rest for st in staves for e in events[id(st)]):
            continue
        mid, half = (mx0 + mx1) / 2, (mx1 - mx0) / 2
        n = 0
        for w in words:
            t = w.text.strip()
            if re.fullmatch(r"\d{1,3}", t) and abs(w.cx - mid) < 0.35 * half                     and top.top - 5 * sp < w.cy < top.top + 0.3 * sp:
                n = int(t)
                break
        if not n:
            ds = sorted([g for g in mine[id(top)] if g.name in DIGITS and abs(g.cx - mid) < 0.5 * half
                         and g.cy < top.top - 0.3 * sp], key=lambda g: g.cx)
            if ds:
                n = int("".join(str(DIGITS[g.name]) for g in ds))
        if n >= 2:
            sysr.multirest[m] = n
            for st in staves:
                events[id(st)] = [e for e in events[id(st)] if e.measure != m]


def _staff_size(gl: list[Glyph]) -> float:
    heads = [g.size for g in gl if g.name in HEADS]
    return float(np.median(heads)) if heads else 0.0


def _thickness(sh: Shape) -> float:
    """Vertical thickness of a beam parallelogram: height minus the slope's share."""
    pts = np.array(sh.points)
    if len(pts) < 4:
        return sh.y1 - sh.y0
    left = pts[pts[:, 0] <= pts[:, 0].min() + 0.2]
    if len(left) >= 2:
        return float(left[:, 1].max() - left[:, 1].min())
    return sh.y1 - sh.y0


def _poly_y_at(sh: Shape, x: float) -> float | None:
    """Centre line of a beam at x (beams are straight; interpolate between its end centres)."""
    pts = np.array(sh.points)
    lx, rx = pts[:, 0].min(), pts[:, 0].max()
    left = pts[pts[:, 0] <= lx + 0.3]
    right = pts[pts[:, 0] >= rx - 0.3]
    if not len(left) or not len(right) or rx - lx < 1e-6:
        return (sh.y0 + sh.y1) / 2
    yl, yr = left[:, 1].mean(), right[:, 1].mean()
    t = (x - lx) / (rx - lx)
    return float(yl + (yr - yl) * min(1.0, max(0.0, t)))


def _distinct_levels(ys: list[float], tol: float) -> list[float]:
    out: list[float] = []
    for y in sorted(ys):
        if not out or y - out[-1] > tol:
            out.append(y)
    return out


def _assign_voices(events: list[Event], st: Staff) -> None:
    """Two voices on one staff when stems point both ways at the same moment (closed-score SATB)."""
    by_measure: dict[int, list[Event]] = defaultdict(list)
    for e in events:
        by_measure[e.measure].append(e)
    # Voices printed side by side (heads a little apart, stems clear of each other) are read as two only on
    # a staff of chords: in a crowded melody, a note and the next one can sit just as close.
    notes = [e for e in events if e.heads]
    chordy = len(notes) >= 4 and sum(len(e.heads) > 1 for e in notes) >= 0.5 * len(notes)
    for m, evs in by_measure.items():
        stemmed = [e for e in evs if e.heads and e.heads[0].stem is not None]
        ups = [e for e in stemmed if e.heads[0].stem.up]
        downs = [e for e in stemmed if not e.heads[0].stem.up]
        def hx(e: Event) -> float:
            return float(np.mean([h.g.cx for h in e.heads]))

        def together(u: Event, d: Event) -> bool:
            # two voices sound at once: heads stacked or side by side (a second), and not one beam group --
            # a beamed run that crosses the middle line flips its stems but is still one voice
            su, sd = u.heads[0].stem, d.heads[0].stem
            if su.beam_ids and su.beam_ids & sd.beam_ids:
                return False
            if abs(hx(u) - hx(d)) < 1.3 * st.sp:
                return True
            # heads printed side by side, a little apart so the stems clear each other
            return chordy and any(-0.2 * st.sp < b.g.x0 - a.g.x1 < 0.6 * st.sp for a, b in
                       [(a, b) for a in u.heads for b in d.heads] + [(b, a) for a in u.heads for b in d.heads])

        two = bool(ups and downs and any(together(u, d) for u in ups for d in downs))
        if not two:
            for e in evs:
                e.voice = 1
            continue
        for e in evs:
            if e.heads and e.heads[0].stem is not None:
                e.voice = 1 if e.heads[0].stem.up else 2
            elif e.heads:   # stemless (whole) note in a two-voice bar: by height
                e.voice = 1 if e.heads[-1].pos >= 4 else 2
            else:
                e.voice = 1 if e.rest_pos >= 4 else 2
        _fill_short_voice(evs, events, st)
    if _chord_staff(events):
        _split_chords(events)


def _partnered(e: Event, others: list[Event], st: Staff) -> bool:
    cx = float(np.mean([h.g.cx for h in e.heads])) if e.heads else e.x
    return any(abs(cx - (float(np.mean([h.g.cx for h in o.heads])) if o.heads else o.x)) < 1.3 * st.sp
               for o in others)


def _fill_short_voice(evs: list[Event], events: list[Event], st: Staff) -> None:
    """Closed score where two voices share stems most of the time and split only for a few notes (a hymn
    printed from NoteWorthy, a choir octavo): the lower voice's notes that sound with the upper voice's are
    the bottom heads of the upper voice's chords, and a note both sing (a unison) is printed once with one
    stem. So when one voice of a two-voice bar falls short of the other, its missing notes are the other
    voice's chord heads (or unison heads) that have no note of its own beside them. Taken only when they make
    the two voices exactly the same length."""
    def total(v: int) -> float:
        return sum(e.duration for e in evs if e.voice == v and not e.full_measure_rest)

    t1, t2 = total(1), total(2)
    if abs(t1 - t2) < 1e-6 or min(t1, t2) <= 0:
        return
    full, short = (1, 2) if t1 > t2 else (2, 1)
    need = abs(t1 - t2)
    mine = [e for e in evs if e.voice == short]
    cand = [e for e in evs if e.voice == full and e.heads and not _partnered(e, mine, st)]
    chords = [e for e in cand if len(e.heads) > 1]
    singles = [e for e in cand if len(e.heads) == 1]
    for pick in (chords, singles, cand):
        if pick and abs(sum(e.duration for e in pick) - need) < 1e-6:
            break
    else:
        return
    for e in pick:
        hs = sorted(e.heads, key=lambda h: h.pos)          # bottom first
        if len(hs) > 1:
            give = hs[:1] if short == 2 else hs[-1:]
            e.heads = [h for h in e.heads if all(h is not g for g in give)]   # by identity: a unison's two heads are equal
        else:
            give = hs                                       # a unison: both voices sing it
        new = replace(e, heads=give, voice=short, verses={})
        evs.append(new)
        events.append(new)


def _chord_staff(events: list[Event]) -> bool:
    """A staff that prints two voices as chords on shared stems (soprano and alto on the treble of a hymn):
    most of its notes are chords."""
    notes = [e for e in events if e.heads and e.voice == 1]
    two_voice_bars = {e.measure for e in events if e.voice == 2}
    one = [e for e in notes if e.measure not in two_voice_bars]
    return len(one) >= 4 and sum(len(e.heads) > 1 for e in one) >= 0.6 * len(one)


def _split_chords(events: list[Event]) -> None:
    """One line per chord note, top down: in the bars where the staff is one voice of chords, the top head
    stays voice 1 and the heads below become voice 2; a single head (a unison) and a rest are both voices'."""
    two_voice_bars = {e.measure for e in events if e.voice == 2}
    for e in list(events):
        if e.voice != 1 or e.measure in two_voice_bars:
            continue
        if len(e.heads) > 1:
            hs = sorted(e.heads, key=lambda h: -h.pos)
            e.heads = hs[:1]
            events.append(replace(e, heads=hs[1:], voice=2, verses={}))
        else:
            events.append(replace(e, voice=2, verses={}))


def _ties(page: PageData, staves: list[Staff], heads: list[Head]) -> None:
    curves = [sh for sh in page.shapes if sh.kind == "curve"]
    for c in curves:
        sp = staves[0].sp
        if c.x1 - c.x0 < 0.8 * sp or c.y1 - c.y0 > 2.5 * sp:
            continue
        cy = (c.y0 + c.y1) / 2
        # a tie starts at or just past its first head's right edge and ends at or just before the second's left
        left = [h for h in heads if (abs(h.g.cx - c.x0) < 1.3 * sp or h.g.x0 < c.x0 < h.g.x1 + 0.8 * sp)
                and abs(h.g.cy - cy) < 1.6 * sp]
        right = [h for h in heads if (abs(h.g.cx - c.x1) < 1.3 * sp or h.g.x0 - 0.8 * sp < c.x1 < h.g.x1)
                 and abs(h.g.cy - cy) < 1.6 * sp]
        for a in left:
            for b in right:
                if a is not b and a.staff is b.staff and a.pos == b.pos and b.g.cx > a.g.cx:
                    a.tied_to_next = True
                    b.tied_from_prev = True
        if left and not right and c.x1 > left[0].staff.x1 - 2.5 * sp:
            for a in left:
                a.tied_to_next = True        # continues on the next system
        if right and not left and c.x0 < right[0].staff.x0 + 8 * sp:
            for b in right:
                b.tied_from_prev = True


HYPHENS = ("-", "‐", "‑", "–")      # hyphen / en dash between a word's syllables
EXTENDERS = ("_", "—")


def _lyrics(staves: list[Staff], words: list[Word], events: dict, sp: float, dashes: list | None = None) -> None:
    for k, st in enumerate(staves):
        nxt = staves[k + 1].top if k + 1 < len(staves) else st.bottom + 9 * sp
        cand = [w for w in words if st.bottom + 0.4 * sp < w.cy < nxt - 0.3 * sp and w.x0 > st.x0 - sp
                and w.x1 < st.x1 + 2 * sp and not w.italic and not re.fullmatch(r"\d+", w.text)
                and w.size < 3.2 * sp]
        if not cand:
            continue
        # lyrics share one type size; a copyright line or a footnote in smaller type below them is not a verse
        sizes = np.array([w.size for w in cand])
        common = float(np.median(sizes[np.abs(sizes - np.median(sizes)) < 0.15 * np.median(sizes)]))             if len(sizes) else 0.0
        cand = [w for w in cand if abs(w.size - common) < 0.15 * common]
        rows: list[list[Word]] = []
        for w in sorted(cand, key=lambda w: w.cy):
            if rows and abs(w.cy - rows[-1][0].cy) < 0.45 * w.size:
                rows[-1].append(w)
            else:
                rows.append([w])
        # one slot per moment: two voices singing at once share the syllable (it goes on the upper voice)
        notes = []
        for e in sorted([e for e in events[id(st)] if not e.is_rest],
                        key=lambda e: float(np.mean([h.g.cx for h in e.heads]))):
            cx = float(np.mean([h.g.cx for h in e.heads]))
            if notes and abs(cx - float(np.mean([h.g.cx for h in notes[-1].heads]))) < 0.8 * sp:
                if e.voice < notes[-1].voice:
                    notes[-1] = e
                continue
            notes.append(e)
        for number, row in enumerate(rows, 1):
            ordered = sorted(row, key=lambda w: w.x0)
            line = [w for w in ordered if w.text.strip() not in HYPHENS + EXTENDERS]
            _mark_continuing(line, ordered, dashes or [], sp)
            # a verse number printed at the start of its line ("2.") is not a syllable
            if line and re.fullmatch(r"\d+\.?", line[0].text.strip()) and len(line) > 1:
                line = line[1:]
            # Which verse a line is comes from its height below the staff, settled over the whole score
            # (score.py): a passage printing only verse 2 -- after a repeat, say -- has one line, at verse 2's
            # height. Keyed by that height, in staff spaces, until then.
            depth = round(float(np.median([w.cy for w in row]) - st.bottom) / sp, 2)
            _align_line(line, notes, (depth, number, len(rows)), sp, first=(number == 1))


def _mark_continuing(line: list, ordered: list, dashes: list, sp: float) -> None:
    """Syllables whose word goes on: a hyphen -- printed as a "-" word or drawn as a short stroke at the
    lyric's mid-height -- between them and the next syllable (or after the last one on a line: the word goes
    on over the line break). They are written "Ma-", "ry", the MIDI / karaoke convention the AI singer reads
    to pronounce "Mary" as one word instead of "mah" + "rye"."""
    # Height in the word's box (top 0 .. bottom 1): a hyphen sits at half the x-height, 0.5-0.6 (LilyPond's
    # drawn dash 0.59, a "-" character's box centre ~0.5); a melisma extender lies on the baseline, ~0.77.
    marks = [(w.x0, w.x1, w.cy) for w in ordered if w.text.strip() in HYPHENS] + list(dashes)

    def at_hyphen_height(w, y: float) -> bool:
        return 0.42 <= (y - w.y0) / max(w.y1 - w.y0, 1e-6) <= 0.68

    for k, w in enumerate(line):
        nxt = line[k + 1].x0 if k + 1 < len(line) else w.x1 + 8 * sp
        w.continues = w.text.strip().endswith("-") or any(
            w.x1 - 0.2 * sp <= (x0 + x1) / 2 <= nxt + 0.2 * sp and x1 - x0 < max(1.0, 1.2 * w.size)
            and at_hyphen_height(w, y) for x0, x1, y in marks)


def _align_line(line: list, notes: list, depth: tuple, sp: float, first: bool) -> None:
    """Give one printed line of lyrics to its notes, keyed by ``depth`` = (staff spaces below the staff, its
    place among this staff's lines, how many lines the staff has); the top line is also each note's
    ``lyric``. score.py turns the keys into verse numbers."""
    # Syllables follow their notes in order, so match the two sequences (monotone alignment) instead of
    # giving each syllable its nearest note: in tight spots a syllable is pushed off its note and the
    # nearest one belongs to its neighbour. Notes may go without (melismas, ties); a syllable is dropped
    # only when no note is anywhere near it.
    m, n = len(line), len(notes)
    if not m or not n:
        return
    hx = [float(np.mean([h.g.cx for h in e.heads])) for e in notes]

    def cost(i: int, j: int) -> float:
        w = line[i]
        # centred under the note (all engravers) or, for a melisma's first syllable, starting at it
        d = min(abs(hx[j] - w.cx), abs(hx[j] - (w.x0 + 0.5 * sp)) + 0.6 * sp) / sp
        return d if d < 3.5 else 9e9

    SKIP_WORD = 4.0
    INF = 9e18
    D = np.full((m + 1, n + 1), INF)
    D[0, :] = 0.0
    back = np.zeros((m + 1, n + 1), np.int8)    # 1 = match, 2 = skip word, 3 = skip note
    for i in range(1, m + 1):
        D[i, 0] = D[i - 1, 0] + SKIP_WORD
        back[i, 0] = 2
        for j in range(1, n + 1):
            best, how = D[i, j - 1], 3
            c = D[i - 1, j - 1] + cost(i - 1, j - 1)
            if c < best:
                best, how = c, 1
            c = D[i - 1, j] + SKIP_WORD
            if c < best:
                best, how = c, 2
            D[i, j], back[i, j] = best, how
    i, j = m, int(np.argmin(D[m]))
    while i > 0 and j >= 0:
        how = back[i, j]
        if how == 1:
            text = line[i - 1].text.strip().rstrip("-")
            # a syllable whose word goes on keeps a trailing "-" ("Ma-" "ry"): see _mark_continuing
            if getattr(line[i - 1], "continues", False):
                text += "-"
            e = notes[j - 1]
            if depth not in e.verses:
                e.verses[depth] = text
            if first and not e.lyric:
                e.lyric = text
                e.hyphen_after = text.endswith("-")
            i, j = i - 1, j - 1
        elif how == 2:
            i -= 1
        else:
            j -= 1


# ===================================================================================================== timing
@dataclass
class PartNotes:
    name: str
    notes: list = field(default_factory=list)   # [start_q, dur_q, midi, lyric]
    clef_bottom: int = 0


def measure_length(ts: tuple[int, int]) -> float:
    return ts[0] * 4.0 / ts[1]


def time_system(sysr: SystemRead, ts: tuple[int, int], first_measure_of_piece: bool) -> list[float]:
    """Onsets for every event, bar by bar. Returns the length (quarters) of each measure."""
    lengths = []
    sp0 = sysr.staves[0].sp
    for m, (mx0, mx1) in enumerate(sysr.measures):
        # a time signature inside this bar's span (at its start, after the barline) governs it onward
        for x, n, d in sysr.time_sigs:
            if x < mx1 - 2 * sp0 and (m == 0 or x >= mx0 - 0.5 * sp0):
                ts = (n, d)
        nominal = measure_length(ts)
        if m in sysr.multirest:
            lengths.append(sysr.multirest[m] * nominal)      # N bars of rest in one printed bar
            continue
        voices = []
        for st in sysr.staves:
            evs = [e for e in sysr.events[id(st)] if e.measure == m]
            for v in sorted({e.voice for e in evs}):
                ve = sorted([e for e in evs if e.voice == v], key=lambda e: e.x)
                voices.append((st, v, ve))
        # whole-bar rests fill the bar whatever their glyph says
        for st, v, ve in voices:
            if len(ve) == 1 and ve[0].is_rest and ve[0].base == 4.0:
                ve[0].full_measure_rest = True
        sums = [sum(e.duration for e in ve if not e.full_measure_rest) for _, _, ve in voices
                if not (len(ve) == 1 and ve[0].full_measure_rest)]
        length = nominal
        if sums:
            consensus = max(set(round(s, 4) for s in sums), key=lambda s: sum(abs(x - s) < 1e-3 for x in sums))
            agree = sum(abs(x - consensus) < 1e-3 for x in sums)
            if first_measure_of_piece and m == 0 and consensus < nominal - 1e-6:
                length = consensus                  # pickup bar
            elif 0 < consensus < nominal - 1e-6 and agree == len(sums) and (
                    len(sums) >= 2 or m == len(sysr.measures) - 1):
                # a short bar every voice agrees on: the end of a section before a repeat, or the last bar
                length = consensus
        lengths.append(length)
        # anchors: (x, onset) from voices that fill the bar exactly
        anchors: list[tuple[float, float]] = []
        for st, v, ve in voices:
            if ve and ve[0].full_measure_rest and len(ve) == 1:
                ve[0].onset = 0.0
                continue
            total = sum(e.duration for e in ve)
            if abs(total - length) < 1e-3:
                t = 0.0
                for e in ve:
                    e.onset = t
                    anchors.append((e.x, t))
                    t += e.duration
        anchors.sort()
        for st, v, ve in voices:
            if ve and ve[0].full_measure_rest and len(ve) == 1:
                continue
            total = sum(e.duration for e in ve)
            if abs(total - length) < 1e-3:
                continue
            # durations do not fill the bar: place each event by its x, using the voices that do
            if anchors:
                ax = np.array([a[0] for a in anchors])
                at = np.array([a[1] for a in anchors])
                for e in ve:
                    k = int(np.argmin(np.abs(ax - e.x)))
                    e.onset = float(at[k]) if abs(ax[k] - e.x) < 1.0 * st.sp else float(np.interp(e.x, ax, at))
                # "[m=N]": the bar's place on this line; score.py turns it into the printed bar number
                sysr.issues.append(f"page {sysr.page + 1}: a bar's rhythm did not add up on staff {st.label or '?'}; "
                                   f"timed from the other parts [m={m}] [s={sysr.staves.index(st)}]")
            else:
                t = 0.0
                for e in ve:
                    e.onset = t
                    t += e.duration
                if total > length + 1e-3:
                    sysr.issues.append(f"page {sysr.page + 1}: a bar on staff {st.label or '?'} holds "
                                       f"{total:g} beats in {length:g}")
    return lengths


# ===================================================================================================== pitch
def pitch_of(h: Head, key_fifths: int, bar_alters: dict, bottom_step: int) -> int:
    step = bottom_step + h.pos
    letter, octave = step % 7, step // 7
    if h.accidental is not None:
        bar_alters[step] = h.accidental
    if step in bar_alters:
        alter = bar_alters[step]
    else:
        alter = 0
        if key_fifths > 0 and letter in SHARP_ORDER[:key_fifths]:
            alter = 1
        elif key_fifths < 0 and letter in FLAT_ORDER[:-key_fifths]:
            alter = -1
    return 12 * (octave + 1) + STEP_SEMITONES[letter] + alter
