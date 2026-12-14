"""The feel of a style, applied to the whole song: meter, swing, pushed beats, tempo.

A style is not only its chords. Doo-wop is a 12/8 shuffle, jazz swings, pop pushes the beat, a carol or a
folk song lilts in 6/8 or turns in 3/4. Arranging a straight 4/4 melody in "jazz" and leaving the melody
straight gave a jazz chord chart under a nursery rhyme. So the song is rewritten into the feel first, the
melody included, and the backing is written on the rewritten song:

1. **Meter.** The melody is re-timed group by group (two beats of 4/4, a bar of 3/4 or 6/8) by a warp that
   keeps the notes and their order -- and so their words -- and only moves where they fall: two even
   quarters become long-short in 6/8 (``q q -> q e``) or in a waltz (``q q -> h q``); three quarters of 3/4
   become 3+3+2 in 4/4. The tempo moves with it, so a group lasts as long as it did.
2. **Pushes.** Pop, gospel and jazz anticipate: a note due on a strong beat comes an eighth early and is
   held over the beat. Done on beat 3 and on every other downbeat, never the last note.
3. **Swing.** Every voice's off-beat eighths fall late (2/3 of the beat is a triplet swing, the 12/8
   shuffle of doo-wop and gospel; 0.55-0.6 a lighter lift). Applied last, to the melody and the backing
   together, so they swing as one.

Nothing here is random: the same song and feel give the same result.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from ...core.model import Note
from ...core.timebase import TempoEvent, TempoMap, TimeSignatureEvent


@dataclass(frozen=True)
class Feel:
    key: str
    label: str
    meter: str = "keep"             # "keep", "duple" (4/4 if it is not), "6/8", "3/4"
    swing: float = 0.5              # where an off-beat eighth falls in its beat (0.5 straight, 2/3 triplet)
    pushes: float = 0.0             # 0 none, 0.5 every other downbeat, 1.0 that and beat 3
    dots: float = 0.0               # a repeated note in two even beats sung long-short: 0.5 on beat 1, 1.0 and 3
    tempo: tuple[float, float] | None = None     # bpm range the feel lives in (in quarter notes, 6/8 too)
    #: the backing's rhythms in this feel (styles.PAD_RHYTHMS / BASS_RHYTHMS names; () = the style's own)
    pads: tuple[str, ...] = ()
    bass: tuple[str, ...] = ()
    blurb: str = ""


FEELS: dict[str, Feel] = {f.key: f for f in (
    Feel("straight", "Straight", blurb="Even eighths, the melody as written."),
    Feel("swing", "Swing", meter="duple", swing=0.64, pushes=0.5, dots=1.0, tempo=(96, 170),
         pads=("charleston", "push", "comp"), bass=("walking", "two_feel"),
         blurb="Jazz swing: off-beat eighths late, the melody pushes into every other bar."),
    Feel("light_swing", "Light swing", meter="duple", swing=0.57, dots=0.5, tempo=(80, 150),
         blurb="A lift, not a shuffle: barbershop and close harmony."),
    Feel("shuffle", "Shuffle (12/8)", meter="duple", swing=2 / 3, pushes=0.5, dots=1.0, tempo=(60, 110),
         pads=("doo_wah", "shuffle", "charleston"), bass=("bom", "shuffle_bass"),
         blurb="Triplets under everything: doo-wop and gospel ballads."),
    Feel("pop", "Pop (pushed)", meter="duple", swing=0.53, pushes=1.0, tempo=(80, 130),
         pads=("three_three_two", "push", "syncopated"), bass=("pop", "pop2"),
         blurb="Straight-ish eighths, the melody anticipates beat 1 and beat 3 (3+3+2)."),
    Feel("halftime", "Half-time", meter="duple", swing=0.53, pushes=0.5, tempo=(66, 90),
         pads=("hold_push", "push", "whole"), bass=("pop2", "root_fifth"),
         blurb="Spacious and slow, the melody pushed into its phrases."),
    # (6/8 and 3/4 are arranged in 4/4 and then re-timed: these rhythms are in 4/4, chosen for how they come
    # out -- quarters become the lilt q e q e, "waltz_src" becomes oom-pah-pah)
    Feel("lilt", "6/8 lilt", meter="6/8", tempo=(90, 150), pads=("pulse", "halves", "whole"),
         bass=("root_fifth", "whole"),
         blurb="Two beats a bar, each split long-short: a carol, a lullaby, a jig."),
    Feel("waltz", "Waltz (3/4)", meter="3/4", tempo=(84, 150), pads=("waltz_src", "waltz_src2"),
         bass=("waltz_src", "root_fifth"),
         blurb="Three beats a bar: each pair of beats becomes long-short."),
)}

#: Each style's own feel (what "rewrite my song in this style" means for its rhythm)
STYLE_FEEL = {"choral": "straight", "madrigal": "straight", "carol": "lilt", "folk": "waltz",
              "barbershop": "light_swing", "closeharmony": "light_swing", "doowop": "shuffle",
              "collegiate": "pop", "pop": "pop", "contemporary": "halftime", "gospel": "shuffle", "jazz": "swing"}

#: The wizard's old feel names, still accepted
_ALIASES = {"Straight": "straight", "Swing": "swing", "Half-time": "halftime", "Upbeat": "pop",
            "Waltz": "waltz", "Ballad (rubato)": "straight"}


def feel_for(style: str, name: str = "") -> Feel:
    """The feel called ``name`` (a key, a label or an old wizard name), else the style's own."""
    for f in FEELS.values():
        if name in (f.key, f.label):
            return f
    if name in _ALIASES and name != "Straight":
        return FEELS[_ALIASES[name]]
    return FEELS[STYLE_FEEL.get(style, "straight")]


# --------------------------------------------------------------------------- meter
def _meter_of(tm) -> tuple[int, int]:
    sig = tm.signature_at_bar(0)
    return int(sig.numerator), int(sig.denominator)


def _kind(num: int, den: int) -> str:
    if den == 8 and num % 3 == 0:
        return "compound"
    if (num * 4 / den) % 3 == 0 and num % 2 == 1:
        return "triple"
    return "duple"


def _warp_plan(src: tuple[int, int], target: str):
    """(group length in beats, new group length, knots [(old, new)]), or None to keep the timing."""
    kind = _kind(*src)
    if target == "keep" or (target == "duple" and kind == "duple"):
        return None
    if target == "6/8":
        if kind == "duple":
            return 2.0, 1.5, [(0, 0), (1, 1), (2, 1.5)]           # q q -> q e
        if kind == "triple":
            return 3.0, 3.0, [(0, 0), (1, 1), (2, 1.5), (3, 3)]    # q q q -> q e q.
        return None
    if target == "3/4":
        if kind == "duple":
            return 2.0, 3.0, [(0, 0), (1, 2), (2, 3)]              # q q -> h q
        return None
    if target == "duple":
        if kind == "triple":
            return 3.0, 4.0, [(0, 0), (1, 1.5), (2, 3), (3, 4)]    # q q q -> 3+3+2
        if kind == "compound":
            return 3.0, 4.0, [(0, 0), (1, 1), (1.5, 2), (2.5, 3), (3, 4)]   # q e q e -> q q q q
    return None


def _target_signature(target: str, src: tuple[int, int]) -> tuple[int, int]:
    return {"6/8": (6, 8), "3/4": (3, 4), "duple": (4, 4)}.get(target, src)


def _piecewise(x: float, knots) -> float:
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x <= x1 + 1e-9:
            return y0 + (y1 - y0) * (x - x0) / max(1e-9, x1 - x0)
    return knots[-1][1]


class Warp:
    """Old beat -> new beat, group by group from a bar line before the music."""

    def __init__(self, anchor: float, length: float, new_length: float, knots):
        self.anchor, self.length, self.new_length, self.knots = anchor, length, new_length, knots

    def __call__(self, beat: float) -> float:
        g = math.floor((beat - self.anchor) / self.length + 1e-9)
        r = beat - self.anchor - g * self.length
        return self.anchor + g * self.new_length + _piecewise(r, self.knots)


def _q(x: float) -> float:
    return round(x * 48) / 48          # to a 1/48 beat: keeps 16ths and triplets exact


# --------------------------------------------------------------------------- the song
def restyle(song, feel: Feel):
    """``(song to arrange, song as heard, warp)`` for ``song`` (an arranger Song) in ``feel``.

    Into 4/4 (from 3/4 or 6/8) the melody is re-timed first and arranged in its new meter, and ``warp`` is
    None. Into 6/8 or 3/4 the song is arranged in its own 4/4 grid -- the engine's chords and rhythms live on
    quarter beats -- and ``warp`` then moves every voice, the melody's notes, the bar lines and the tempo
    into the new meter together (``song as heard``), so the chords change on the new meter's beats: a 4/4
    quarter pulse becomes the 6/8 lilt ``q e q e``, a pair of beats a waltz bar. Swing is applied last, to
    every voice (:func:`swing_notes`)."""
    tm = song.tempo_map
    src = _meter_of(tm)
    plan = _warp_plan(src, feel.meter) if len(tm.signatures) <= 1 else None
    melody = [copy.copy(n) for n in song.melody]
    if feel.dots > 0 and _kind(*src) == "duple":
        melody = dot(melody, tm, feel.dots)
    if feel.pushes > 0 and _kind(*src) == "duple":
        melody = push(melody, tm, feel.pushes)
    straight = replace(song, melody=melody)
    warp = None
    new_tm = copy.deepcopy(tm)
    sections = list(song.sections)
    heard_melody = melody
    if plan is not None:
        length, new_length, knots = plan
        first = min((n.start_beat for n in melody), default=0.0)
        anchor = tm.bar_to_beat(min(tm.beat_to_bar(first)[0], 0))
        warp = Warp(anchor, length, new_length, knots)
        heard_melody = []
        for n in melody:
            m = copy.copy(n)
            s, e = _q(warp(n.start_beat)), _q(warp(n.end_beat))
            m.start_beat, m.end_beat = s, max(e, s + 1 / 12)
            heard_melody.append(m)
        sections = [(name, _q(warp(a)), _q(warp(b))) for name, a, b in sections]
        num, den = _target_signature(feel.meter, src)
        new_tm.signatures = [TimeSignatureEvent(0, num, den)]
        new_tm.bar_origin_beat = _q(warp(tm.bar_origin_beat))
        # each group lasts as long as it did
        ratio = new_length / length
        new_tm.events = [TempoEvent(_q(warp(ev.beat)) if ev.beat > 0 else 0.0, ev.bpm * ratio) for ev in tm.events]
    if feel.tempo:
        lo, hi = feel.tempo
        new_tm.events = [TempoEvent(ev.beat, min(hi, max(lo, ev.bpm))) for ev in new_tm.events]
    heard = replace(song, melody=heard_melody, tempo_map=new_tm, sections=sections)
    if plan is not None and feel.meter == "duple":
        # into 4/4: the engine arranges the re-timed song itself (pushes and dots in the new meter)
        if feel.dots > 0:
            heard_melody = dot(heard_melody, new_tm, feel.dots)
        if feel.pushes > 0:
            heard_melody = push(heard_melody, new_tm, feel.pushes)
        heard = replace(heard, melody=heard_melody)
        return heard, heard, None
    if warp is None:
        return replace(straight, tempo_map=new_tm), replace(straight, tempo_map=new_tm), None
    return straight, heard, warp


def warp_notes(notes, warp: Warp):
    """Tuples (start, end, ...) moved by ``warp``."""
    out = []
    for n in notes:
        s, e = _q(warp(n[0])), _q(warp(n[1]))
        out.append((s, max(e, s + 1 / 12)) + tuple(n[2:]))
    return out


def dot(melody: list[Note], tm, amount: float) -> list[Note]:
    """Swing phrasing: two even beats on one repeated pitch ("twin-kle") sung long-short -- the first held to
    the off-beat, the second on it (and swung late with the rest). On beat 1 (``amount`` >= 0.5) and beat 3
    (``amount`` 1)."""
    out = [copy.copy(n) for n in melody]
    for k in range(len(out) - 1):
        n, nx = out[k], out[k + 1]
        if abs(n.end_beat - n.start_beat - 1.0) > 1e-6 or abs(nx.end_beat - nx.start_beat - 1.0) > 1e-6:
            continue
        if abs(nx.start_beat - n.end_beat) > 1e-6 or nx.pitch != n.pitch:
            continue
        bar, pos = tm.beat_to_bar(n.start_beat)
        if tm.beats_per_bar(bar) < 4 - 1e-6:
            continue
        if not (abs(pos) < 1e-6 or (abs(pos - 2.0) < 1e-6 and amount >= 1.0)):
            continue
        n.end_beat += 0.5
        nx.start_beat += 0.5
    return out


def push(melody: list[Note], tm, amount: float) -> list[Note]:
    """Anticipations: a note due on beat 3 (``amount`` 1) or on every other downbeat (``amount`` >= 0.5)
    comes an eighth early and is held over the beat -- when the note before it is at least a beat long, runs
    straight into it, and is another pitch. Never the first or the last note."""
    out = [copy.copy(n) for n in melody]
    for k in range(1, len(out) - 1):
        n, prev = out[k], out[k - 1]
        bar, pos = tm.beat_to_bar(n.start_beat)
        bpb = tm.beats_per_bar(bar)
        if bpb < 4 - 1e-6:
            continue
        on_one = abs(pos) < 1e-6 and bar % 2 == 1 and amount >= 0.5
        on_three = abs(pos - 2.0) < 1e-6 and amount >= 1.0
        if not (on_one or on_three):
            continue
        if prev.end_beat < n.start_beat - 1e-6 or prev.end_beat - prev.start_beat < 1.0 - 1e-6:
            continue
        if prev.pitch == n.pitch:
            continue
        prev.end_beat -= 0.5
        n.start_beat -= 0.5
    return out


def swing_beat(beat: float, ratio: float) -> float:
    """Where ``beat`` sounds with swing ``ratio``: within each quarter, the first half stretched to
    ``ratio`` and the second squeezed into the rest."""
    if abs(ratio - 0.5) < 1e-9:
        return beat
    base = math.floor(beat + 1e-9)
    f = beat - base
    if f <= 0.5:
        return base + f * ratio / 0.5
    return base + ratio + (f - 0.5) * (1 - ratio) / 0.5


def swing_notes(notes, ratio: float):
    """Tuples (start, end, ...) swung; a note keeps at least a 16th."""
    out = []
    for n in notes:
        s, e = swing_beat(n[0], ratio), swing_beat(n[1], ratio)
        out.append((round(s, 4), round(max(e, s + 0.125), 4)) + tuple(n[2:]))
    return out
