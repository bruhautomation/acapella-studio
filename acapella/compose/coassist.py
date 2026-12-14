"""The co-writer: one place to ask for musical ideas, which arrive as ghost notes you can hear before keeping.

A producer sitting next to you works like this: you point at some bars ("this bit"), say what you want
("harmony", "an answer to this phrase", "a bass line", "darker"), they play you two or three ideas *in the
song*, and only the one you like goes in -- where you said. This module is that, without Qt:

* :func:`request_for` -- what the ideas are for: the selected notes of a part, or else the section (or the
  four bars) at the playhead; and the span each intent writes into (Continue writes the bars *after* the
  selection, Variation the selection itself, Fill the gap before the next note...).
* :func:`suggest` -- about three :class:`Suggestion` s, best first, each different from the others. The notes
  are written by the theory engine (:mod:`.theory`): harmony and bass lines by the arranging engine
  (chords + voicing), melodic ideas by :mod:`.theory.phrases`, grooves from the arranger's patterns. Every
  candidate is scored with the evaluator -- voice leading (no parallels), range, consonance and chord tones
  on strong beats, singable leaps and tessitura -- and only the best, mutually different ones are shown.
  Words in the box ("darker", "more like barbershop", "fewer notes") become structured changes in code;
  Claude is only ever a director (:mod:`.theory.director`), never the note writer.
* :func:`describe_destination` / :func:`apply` -- exactly where a suggestion goes and what it does there:
  new track(s), replace the span on a track, or merge into it. Nothing touches the project before
  :func:`apply`, which is one undo step.
* :func:`preview_audio` -- the suggestion with the song around it (or solo), as audio for the playback
  model: built in a few milliseconds, so Play starts at once.
"""
from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field

import numpy as np

from ..core.model import ROLE_RANGES, Note, PartRole, new_id
from . import arranger as A
from .theory import chords as C
from .theory import engine as EN
from .theory import evaluate as E
from .theory import grid as G
from .theory import phrases as PH

#: (key, chip text, tooltip): the one-click intents, in the order the panel shows them.
INTENTS: tuple[tuple[str, str, str], ...] = (
    ("harmonize", "Harmonize", "Add harmony parts under (or around) these bars: about three ways to voice them."),
    ("continue", "Continue", "What could come next: two new bars after the selection, grown from your motif."),
    ("variation", "Variation", "The same bars, varied: ornamented, simplified, or new notes on your rhythm."),
    ("answer", "Answer", "A phrase that answers this one and comes home, in the bars after it."),
    ("reharmonize", "New chords", "Reharmonize: different chords under the same melody, voiced as new harmony "
                                  "parts (Harmonize keeps the chords the song already implies)."),
    ("bass", "Bassline", "A bass part under these bars: hymn-like, driving pop, walking, or a drone."),
    ("rhythm", "Beatbox groove", "A vocal percussion groove for these bars, on a beat track."),
    ("fill", "Fill / pickup", "A short run at the end of the selection that leads into the next note."),
    ("ending", "Ending", "Two closing bars after the selection that settle on the home note."),
)
INTENT_NAMES = {k: name for k, name, _tip in INTENTS}
#: Harmony styles the co-writer offers, with the one-line label shown on the card.
HARMONY_STYLES = {
    "choral": "Open, hymn-like", "closeharmony": "Close, jazzy", "pop": "Warm pop pads",
    "barbershop": "Barbershop, ringing", "gospel": "Gospel, rich", "folk": "Folk, thirds over a drone",
    "jazz": "Jazz, colour chords", "madrigal": "Madrigal, flowing", "doowop": "Doo-wop backing",
    "collegiate": "Collegiate a cappella", "carol": "Carol, warm", "contemporary": "Contemporary, spacious",
}
BASS_STYLES = {"choral": "Hymn bass (roots and inversions)", "pop": "Pop bass, driving", "jazz": "Walking bass",
               "folk": "Drone (tonic and fifth)", "doowop": "Doo-wop bom-bom bass"}
GROOVE_LABELS = {"pop": "Backbeat (pop)", "halftime": "Half-time, laid back", "shuffle": "Shuffle",
                 "swing": "Swing"}
DESTINATIONS = (("new", "New track"), ("replace", "Replace selection"), ("merge", "Merge"))


class CoassistError(RuntimeError):
    pass


@dataclass
class Request:
    intent: str
    part_id: str
    start: float                  # the span the ideas write into (song beats)
    end: float
    motif: list[tuple[float, float, int]]          # the notes the ideas grow from
    text: str = ""
    seed: int = 0
    style: str = ""               # "More like this": stay with this style / strategy
    strategy: str = ""


@dataclass
class Lane:
    name: str
    role: PartRole
    notes: list[tuple[float, float, int, int, str]]
    target_track_id: str = ""     # an existing track this lane belongs on (Replace / Merge), "" = none
    lo: int = 0                   # the voice's planned range (0: its role's range)
    hi: int = 0

    def range(self) -> tuple[int, int]:
        return (self.lo, self.hi) if self.hi else ROLE_RANGES.get(self.role, (36, 84))


@dataclass
class Suggestion:
    intent: str
    label: str
    why: str
    lanes: list[Lane]
    score: float = 0.0
    metrics: dict = field(default_factory=dict)
    drums: list[tuple[float, str, float]] = field(default_factory=list)   # (beat, lane, velocity)
    style: str = ""
    strategy: str = ""
    start: float = 0.0
    end: float = 0.0

    def all_notes(self) -> list[tuple[float, float, int, int]]:
        return [(s, e, p, v) for lane in self.lanes for s, e, p, v, _syl in lane.notes]


# --------------------------------------------------------------------------- what the ideas are for
def _bars(tm, beat: float) -> int:
    return tm.beat_to_bar(beat)[0]


def _bar_start(tm, beat: float) -> float:
    return tm.bar_to_beat(tm.beat_to_bar(beat + 1e-6)[0])


def _bar_end(tm, beat: float) -> float:
    return tm.bar_to_beat(tm.beat_to_bar(max(0.0, beat - 1e-6))[0] + 1)


def request_for(project, part_id: str, intent: str, note_ids=None, playhead: float = 0.0, text: str = "",
                seed: int = 0) -> Request:
    """The span and motif for ``intent`` on part ``part_id``: the selected notes, or the section (else the
    four bars) at the playhead."""
    part = project.score.part_by_id(part_id)
    if part is None:
        raise CoassistError("Pick a track with notes first.")
    tm = project.score.tempo_map
    notes = sorted(part.notes, key=lambda n: n.start_beat)
    chosen = [n for n in notes if note_ids and n.id in note_ids]
    if chosen:
        a, b = _bar_start(tm, chosen[0].start_beat), _bar_end(tm, max(n.end_beat for n in chosen))
    else:
        sec = project.section_at(playhead) if hasattr(project, "section_at") else None
        if sec is not None:
            a, b = sec.start_beat, sec.end_beat
        else:
            a = _bar_start(tm, playhead)
            b = tm.bar_to_beat(_bars(tm, a) + 4)
        chosen = [n for n in notes if a - 1e-6 <= n.start_beat < b - 1e-6]
    motif = [(n.start_beat, n.end_beat, n.pitch) for n in chosen]
    bar_len = tm.bar_to_beat(_bars(tm, a) + 1) - a
    if intent in ("continue", "answer", "ending"):
        if motif:                                   # the bars right after the motif
            a = _bar_end(tm, motif[-1][1])
        length = 2 if intent == "ending" else max(1, min(4, round((b - (motif[0][0] if motif else a)) / bar_len)))
        if intent == "answer" and motif:
            length = max(1, min(4, round((_bar_end(tm, motif[-1][1]) - _bar_start(tm, motif[0][0])) / bar_len)))
        b = tm.bar_to_beat(_bars(tm, a) + length)
    elif intent == "fill":
        if motif:
            nxt = next((n.start_beat for n in notes if n.start_beat >= motif[-1][1] - 1e-6), None)
            gap_end = nxt if nxt is not None else _bar_end(tm, motif[-1][1])
            b = gap_end
            a = max(motif[-1][1], b - 2.0) if gap_end - motif[-1][1] >= 0.5 else max(motif[-1][0], b - 1.0)
            if gap_end - motif[-1][1] < 0.5:            # no gap: the last beat of the selection becomes the run
                b = motif[-1][1]
                a = max(motif[-1][0], b - 1.0)
    a = max(0.0, a)                                # a pickup bar can start before beat 0
    if b - a < 0.5:
        raise CoassistError("Select a few notes (or put the playhead in a section) first.")
    return Request(intent, part_id, float(a), float(b), motif, text, seed)


# --------------------------------------------------------------------------- words -> changes
STYLE_WORDS = {"barbershop": "barbershop", "jazz": "jazz", "jazzy": "closeharmony", "hymn": "choral",
               "choral": "choral", "choir": "choral", "bach": "choral", "pop": "pop", "gospel": "gospel",
               "folk": "folk", "doo-wop": "doowop", "doowop": "doowop", "madrigal": "madrigal", "carol": "carol",
               "collegiate": "collegiate", "pentatonix": "contemporary", "contemporary": "contemporary"}


@dataclass
class Wish:
    style: str = ""
    register: int = 0             # semitones
    density: int = 0              # -1 fewer notes, +1 more
    darker: int = 0               # -1 brighter, +1 darker
    understood: list[str] = field(default_factory=list)
    unknown: str = ""


#: A verb that moves the line, then up to three words, before "up" / "down".
_MOVE = r"(?:move|sing|bring|take|shift|put|transpose)\w*\s+(?:\w+\s+){0,3}"


def read_text(text: str) -> Wish:
    """The box's words as changes the engine can make (no Claude): style, register, density, colour."""
    w = Wish()
    t = (text or "").lower()
    for word, style in STYLE_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", t):
            w.style = style
            w.understood.append(f"style: {HARMONY_STYLES.get(style, style)}")
            break
    if re.search(r"\b(darker|sadder|moodier|minor)\b", t):
        w.darker, w.register = 1, w.register - 3
        w.understood.append("darker")
    if re.search(r"\b(brighter|happier|lighter)\b", t):
        w.darker, w.register = -1, w.register + 3
        w.understood.append("brighter")
    if re.search(r"\b(fewer notes|simpler|sparser|less busy|calmer)\b", t):
        w.density = -1
        w.understood.append("fewer notes")
    if re.search(r"\b(more notes|busier|more movement|livelier)\b", t):
        w.density = 1
        w.understood.append("more movement")
    # A bare "up"/"down" ("build up", "calm down") is not a register move.
    if re.search(r"\b(higher|" + _MOVE + r"up)\b", t) and "brighter" not in w.understood:
        w.register += 5
        w.understood.append("higher")
    if re.search(r"\b(lower|deeper|" + _MOVE + r"down)\b", t):
        w.register -= 5
        w.understood.append("lower")
    if t.strip() and not w.understood:
        w.unknown = text.strip()
    return w


# --------------------------------------------------------------------------- suggestions
#: The song's key is trusted unless the selection clearly is not in it: at least
#: this many notes, with more than this share of them outside its scale.
KEY_DOUBT_NOTES = 8
KEY_DOUBT_SHARE = 0.25
_SCALE = {"major": {0, 2, 4, 5, 7, 9, 11}, "minor": {0, 2, 3, 5, 7, 8, 10, 11}}


def _key(project, melody) -> tuple[int, str]:
    """The song's key. A few bars that happen not to hold the tonic (D-E-F-G-A in C)
    are not a new key -- re-detecting from them wrote C major songs in D minor --
    so only a selection mostly outside the song's scale is re-detected."""
    score = project.score
    root, mode = score.key_root, score.key_mode
    if len(melody) >= KEY_DOUBT_NOTES:
        scale = _SCALE.get(mode, _SCALE["major"])
        outside = sum((p - root) % 12 not in scale for *_x, p in melody) / len(melody)
        if outside > KEY_DOUBT_SHARE:
            root, mode, _r = G.detect_key([p for *_x, p in melody], [e - s for s, e, _p in melody],
                                          melody[-1][2])
    return root, mode


def _melody_for_harmony(project, req: Request) -> list[Note]:
    part = project.score.part_by_id(req.part_id)
    return sorted((n for n in part.notes if req.start - 1e-6 <= n.start_beat < req.end - 1e-6),
                  key=lambda n: n.start_beat)


def _existing_track(project, lane_name: str, role: PartRole, exclude_part: str) -> str:
    low = lane_name.lower()
    for t in project.tracks:
        if t.part_id and t.part_id != exclude_part and t.name.strip().lower() == low:
            return t.id
    for t in project.tracks:
        part = project.score.part_by_id(t.part_id) if t.part_id else None
        if part is not None and t.part_id != exclude_part and getattr(part, "role", None) == role \
                and role not in (PartRole.OTHER,):
            return t.id
    return ""


def _evaluate_harmony(melody, lanes, num: int) -> tuple[float, dict]:
    """The evaluator's verdict on a harmony: higher is better."""
    parts = [("Melody", [(n.start_beat, n.end_beat, n.pitch) for n in melody])] + \
            [(lane.name, [(s, e, p) for s, e, p, *_x in lane.notes]) for lane in lanes]
    m = E.analyse(parts, "Melody", num)
    voices = [v for n, v in m["voices"].items() if n != "Melody"]
    steps = float(np.mean([v["step"] for v in voices])) if voices else 0.0
    leaps = float(np.mean([v["leap_gt7"] for v in voices])) if voices else 0.0
    out_of_range = 0
    for lane in lanes:
        lo, hi = lane.range()
        out_of_range += sum(not lo - 2 <= p <= hi + 2 for _s, _e, p, *_x in lane.notes)
    score = (2.5 * m["chord_tone_share"] - 1.2 * m["parallels_per_bar"] - 2.0 * m["dissonant_pair_share"]
             - 0.8 * m["melody_nonchord_on_beats"] + 1.0 * steps - 1.5 * leaps - 0.2 * out_of_range)
    metrics = {k: m[k] for k in ("chord_tone_share", "parallels_per_bar", "dissonant_pair_share",
                                 "melody_nonchord_on_beats", "chord_changes_per_bar")}
    metrics.update(inner_step_share=round(steps, 3), leaps_over_fifth=round(leaps, 3), out_of_range=out_of_range)
    return round(float(score), 3), metrics


def _song_spec(project, req: Request, style: str, wish: Wish):
    melody = _melody_for_harmony(project, req)
    if len(melody) < 2:
        raise CoassistError("There are no notes to harmonize in these bars: select some notes first.")
    tm = project.score.tempo_map
    root, mode = _key(project, [(n.start_beat, n.end_beat, n.pitch) for n in melody])
    song = A.Song(melody, tm, root, mode, [], project.name)
    spec = A.Spec.for_style(style)
    spec.voices, spec.perc = (4 if style != "folk" else 3), False
    spec.complexity = {-1: "simple", 0: "medium", 1: "rich"}[max(-1, min(1, wish.density))]
    spec.melody_from_top = A.default_melody_voice(spec, statistics.median(n.pitch for n in melody))
    return song, spec, melody


def _lanes(res) -> list[Lane]:
    return [Lane(v.plan.name, PartRole.BASS if v.plan.bass else v.plan.role, [tuple(n) for n in v.notes],
                 lo=v.plan.lo, hi=v.plan.hi) for v in res.arrangement.voices if not v.plan.melody]


def _arranged(project, req: Request, style: str, wish: Wish, version: int = 0, bass_only: bool = False,
              progression: int = 0):
    song, spec, melody = _song_spec(project, req, style, wish)
    knobs = EN.Knobs()
    if progression:
        knobs.progression = {name: progression for name, *_x in (song.spans() or [("Whole song",)])}
    res = EN.arrange(song, spec, knobs, version=version)
    return res, _lanes(res), melody                  # every harmony voice (a bass line is judged with them)


def _clip_lanes(lanes: list[Lane], start: float, end: float) -> list[Lane]:
    """Notes inside [start, end) only (the engine works in whole bars, a pickup bar included)."""
    for lane in lanes:
        lane.notes = [(max(start, a), min(end, b), p, v, syl) for a, b, p, v, syl in lane.notes
                      if a < end - 1e-6 and b > start + 1e-6 and min(end, b) - max(start, a) > 1e-3]
    return [lane for lane in lanes if lane.notes]


def _shift_register(lanes, semis: int):
    if not semis:
        return lanes
    for lane in lanes:
        lo, hi = lane.range()
        step = semis
        ps = [p for _s, _e, p, *_x in lane.notes]
        if ps and (min(ps) + step < lo - 2 or max(ps) + step > hi + 2):
            step = 0
        lane.notes = [(s, e, p + step, v, syl) for s, e, p, v, syl in lane.notes]
    return lanes


def _harmony_suggestions(project, req: Request, wish: Wish, bass_only: bool = False,
                         reharm: bool = False) -> list[Suggestion]:
    num = int(round(project.score.tempo_map.beats_per_bar(_bars(project.score.tempo_map, req.start))))
    table = BASS_STYLES if bass_only else HARMONY_STYLES
    style = wish.style or req.style
    # "More like this" raises the seed: each press asks the engine for other
    # versions (rhythm rotations and progressions) instead of the same cards again.
    seed = max(0, int(req.seed))
    if reharm:
        styles = [style or "choral"]
        jobs = [(styles[0], seed, k + 4 * seed) for k in (1, 2, 3, 4)]
    elif style:
        jobs = [(style, v, 0) for v in range(4 * seed, 4 * seed + 4)]
    elif bass_only:
        jobs = [(s, seed, 0) for s in BASS_STYLES]
    else:
        # no style named: the style of each family that best fits this tune's character (see style_fit)
        fit = style_fit(_melody_for_harmony(project, req), project.score.tempo_map,
                        _key(project, [(n.start_beat, n.end_beat, n.pitch)
                                       for n in _melody_for_harmony(project, req)]))
        jobs = [(s, seed, 0) for s in _family_picks(fit)]
    out: list[Suggestion] = []
    for st, version, prog in jobs:
        try:
            res, lanes, melody = _arranged(project, req, st, wish, version, bass_only, prog)
        except A.ArrangeError as exc:
            raise CoassistError(str(exc)) from exc
        lanes = _clip_lanes(lanes, req.start, req.end)
        if not lanes:
            continue
        _shift_register(lanes, wish.register)
        score, metrics = _evaluate_harmony(melody, lanes, num)
        if bass_only:                                  # judged with its harmony, offered alone
            lanes = [l for l in lanes if l.role == PartRole.BASS][:1]
            if not lanes:
                continue
            lanes[0].name = "Bass"
        for lane in lanes:
            lane.target_track_id = _existing_track(project, lane.name, lane.role, req.part_id)
        if wish.darker:
            minorish = sum(c.label.split(":")[1].startswith("m") for c in res.progression.chords)
            score += 0.05 * wish.darker * minorish
        chords = res.progression.summary(res.mode)
        chords = " ".join(chords.split()[:6]) + (" ..." if len(chords.split()) > 6 else "")
        if reharm:
            label = f"Chords: {chords}"
        elif style:
            label = f"{table.get(st, st)} ({'take ' + str(version + 1)})"
        else:
            label = table.get(st, st)
        why = (f"{len(lanes)} part{'s' if len(lanes) > 1 else ''} ({', '.join(l.name for l in lanes)}) over "
               f"{chords}. Chord tones {metrics['chord_tone_share']:.0%}, parallels/bar "
               f"{metrics['parallels_per_bar']}, inner voices move by step {metrics['inner_step_share']:.0%}.")
        if not (style or reharm or bass_only):
            # ranked by fit to the tune, plus how this style did on this tune against how it usually does: the
            # evaluator's raw score rewards the plainest harmony, so hymn style won every tune (the audit)
            norm_mean, norm_sd = STYLE_NORMS.get(st, (score, 0.15))
            quality = max(-1.5, min(1.5, (score - norm_mean) / max(0.1, norm_sd)))
            metrics = dict(metrics, raw_score=score, style_fit=round(fit[st], 3), quality_z=round(quality, 3))
            score = round(fit[st] + 0.15 * quality, 3)
        out.append(Suggestion(req.intent, label, why, lanes, score, metrics, style=st, start=req.start,
                              end=req.end))
    return _best_diverse(out)


# --------------------------------------------------------------------------- which style suits the tune
# Harmonize with no words typed offers one style from each of three families, the ones that best suit the tune.
FAMILIES = {"hymn": ("choral", "carol", "madrigal"), "close": ("barbershop", "closeharmony", "doowop", "collegiate"),
            "pop": ("pop", "contemporary"), "folk": ("folk",), "rich": ("gospel", "jazz")}
# What _evaluate_harmony gives each style on a typical tune (mean, sd over Twinkle, Ode to Joy, God Rest Ye,
# 10 held-out Bach chorales, Mary Did You Know, a pop hook and 6 Essen folk songs; tools/musicality_audit).
STYLE_NORMS = {
    "barbershop": (3.00, 0.09), "carol": (3.22, 0.09), "choral": (3.23, 0.08), "closeharmony": (2.65, 0.18),
    "collegiate": (2.70, 0.24), "contemporary": (2.57, 0.25), "doowop": (2.65, 0.19), "folk": (2.83, 0.24),
    "gospel": (2.81, 0.11), "jazz": (2.60, 0.11), "madrigal": (3.24, 0.10), "pop": (2.71, 0.28),
}
# style: (prior, {feature: weight}); features are 0..1 (melody_character)
STYLE_FIT = {
    "choral": (0.40, {"sync": -1.0, "rests": -0.4, "slow": 0.3, "chroma": -0.2, "even": 0.4}),
    "carol": (0.30, {"sync": -1.0, "rests": -0.3, "triple": 0.3, "minor": 0.1, "even": 0.2}),
    "madrigal": (0.10, {"sync": -0.6, "fast": 0.2, "busy": 0.3}),
    "barbershop": (0.30, {"sync": -0.3, "chroma": 0.5, "minor": -0.4}),
    "closeharmony": (0.20, {"chroma": 0.6, "sync": 0.2, "slow": 0.2}),
    "doowop": (0.10, {"fast": 0.4, "sync": 0.3, "minor": -0.3, "triple": 0.2}),
    "collegiate": (0.15, {"sync": 0.6, "rests": 0.3, "fast": 0.1}),
    "pop": (0.20, {"sync": 0.8, "rests": 0.5}),
    "contemporary": (0.15, {"sync": 0.5, "rests": 0.4, "slow": 0.3, "long": 0.2, "minor": 0.2}),
    "folk": (0.25, {"steps": 0.1, "triple": 0.3, "dotted": 0.4, "minor": 0.1, "sync": -0.3, "chroma": -0.4}),
    "gospel": (-0.10, {"chroma": 0.4, "slow": 0.3, "sync": 0.3, "blue": 0.5}),
    "jazz": (-0.20, {"chroma": 0.8, "sync": 0.3, "blue": 0.4}),
}


def melody_character(melody, tm, key) -> dict:
    """What a tune is like, each as 0..1: syncopation, rests, tempo, meter, chromatic and blue notes, steps,
    note length."""
    notes = sorted(((n.start_beat, n.end_beat, n.pitch) if hasattr(n, "pitch") else tuple(n) for n in melody))
    if len(notes) < 2:
        return {}
    root, mode = key
    span = notes[-1][1] - notes[0][0]
    # an off-beat note that is held over the next beat, or that comes after a rest: syncopation
    # (beats counted from the bar line, so a pickup does not make every note look off the beat)
    sync = 0
    for k, (s, e, _p) in enumerate(notes):
        in_bar = tm.beat_to_bar(s)[1]
        frac = in_bar - math.floor(in_bar + 1e-6)
        if 0.2 < frac < 0.8 and e - s > 1.0 - frac + 0.05:      # held over the beat
            sync += 1
        elif 0.2 < frac < 0.8 and k and s - notes[k - 1][1] > 0.2 and e - s > 0.6:   # pushed in after a rest
            sync += 0.5
    # (a breath at the end of each phrase is not a rest in this sense: hymns have those too)
    # (and a long silence is another voice's turn, not a rest in the tune: each counts for 2 beats at most)
    rests = sum(min(2.0, max(0.0, b[0] - a[1])) for a, b in zip(notes, notes[1:])) / max(1.0, span)
    bpm = tm.bpm_at(notes[0][0])
    num = tm.beats_per_bar(tm.beat_to_bar(notes[0][0])[0])
    sc = set(PH.scale(root, mode)) | ({(root + 9) % 12, (root + 11) % 12} if mode != "major" else set())
    chroma = sum(p % 12 not in sc for *_x, p in notes) / len(notes)
    blue = sum((p - root) % 12 in (3, 10) for *_x, p in notes) / len(notes) if mode == "major" else 0.0
    ivs = np.abs(np.diff([p for *_x, p in notes]))
    durs = [e - s for s, e, _p in notes]
    clip = lambda x: max(0.0, min(1.0, float(x)))
    common = max(set(round(d * 4) for d in durs), key=lambda q: sum(round(d * 4) == q for d in durs))
    even = sum(round(d * 4) == common for d in durs) / len(durs)
    dotted = sum(round(d * 4) in (3, 6) for d in durs) / len(durs)
    return {"sync": clip(sync / len(notes) / 0.25), "rests": clip((rests - 0.06) / 0.15),
            "fast": clip((bpm - 105) / 35), "even": clip((even - 0.5) / 0.35), "dotted": clip(dotted / 0.2),
            "slow": clip((90 - bpm) / 30), "triple": 1.0 if round(num) in (3, 6) else 0.0,
            "minor": 1.0 if mode != "major" else 0.0, "chroma": clip((chroma - 0.04) / 0.1), "blue": clip(blue / 0.08),
            "steps": clip((float(np.mean(ivs <= 2)) - 0.5) / 0.4), "long": clip((statistics.median(durs) - 0.9) / 1.1),
            "busy": clip((0.9 - statistics.median(durs)) / 0.5)}


def style_fit(melody, tm, key) -> dict[str, float]:
    ch = melody_character(melody, tm, key)
    return {st: prior + sum(w * ch.get(f, 0.0) for f, w in ws.items()) for st, (prior, ws) in STYLE_FIT.items()}


def _family_picks(fit: dict[str, float]) -> list[str]:
    """The best-fitting style of each family, best family first (jazz and gospel only when the tune leans
    that way: otherwise they are there when asked for by name)."""
    picks = [max(styles, key=lambda st: fit[st]) for styles in FAMILIES.values()]
    picks = [st for st in picks if not (st in FAMILIES["rich"] and fit[st] < 0.35)]
    return sorted(picks, key=lambda st: -fit[st])


def _best_diverse(pool: list[Suggestion], how_many: int = 3) -> list[Suggestion]:
    pool = sorted(pool, key=lambda s: -s.score)
    kept: list[Suggestion] = []
    for s in pool:
        notes = sorted((round(a * 4), p) for a, _b, p, _v in s.all_notes())
        if any(sorted((round(a * 4), p) for a, _b, p, _v in k.all_notes()) == notes for k in kept):
            continue
        kept.append(s)
        if len(kept) >= how_many:
            break
    return kept


def _phrase_context(project, req: Request, wish: Wish) -> PH.Context:
    part = project.score.part_by_id(req.part_id)
    tm = project.score.tempo_map
    notes = sorted(((n.start_beat, n.end_beat, n.pitch) for n in part.notes), key=lambda x: x[0])
    before = [n for n in notes if n[1] <= req.start + 1e-6]
    after = [n for n in notes if n[0] >= req.end - 1e-6]
    ps = [p for *_x, p in notes] or [60]
    role_lo, role_hi = ROLE_RANGES.get(getattr(part, "role", None), (min(ps) - 5, max(ps) + 5))
    lo = min(min(ps) - 2, role_lo) if len(ps) < 4 else min(ps) - 2
    hi = max(max(ps) + 2, role_hi) if len(ps) < 4 else max(ps) + 2
    lo, hi = lo + wish.register, hi + wish.register
    root, mode = _key(project, notes)
    if wish.darker > 0 and mode == "major":
        mode = mode                          # the key stays; "darker" moves the line lower (register)
    chord_at = None
    inside = [n for n in notes if req.start - 1e-6 <= n[0] < req.end - 1e-6]
    if req.intent in ("variation", "fill") and len(inside) >= 2:
        from .theory.styles import THEORY

        prog = C.solve(inside, tm, req.start, req.end, root, mode, THEORY["choral"], k=1)[0]

        def chord_at(beat, _p=prog, _t=root):
            c = _p.at(beat)
            return set(C.tones(c.label, _t)[1]) if c else set()
    bpb = int(round(tm.beats_per_bar(_bars(tm, req.start))))
    return PH.Context(root, mode, bpb, tm.beat_to_bar, int(lo), int(hi), list(req.motif), before, after,
                      req.start, req.end, chord_at)


def _melodic_suggestions(project, req: Request, wish: Wish) -> list[Suggestion]:
    ctx = _phrase_context(project, req, wish)
    if req.intent == "variation" and not ctx.motif:
        raise CoassistError("Select the notes to vary first.")
    lines = PH.ideas(req.intent, ctx, how_many=6 if req.strategy or wish.density else 3, seed=req.seed)
    if req.strategy:
        same = [l for l in lines if l.strategy == req.strategy]
        lines = (same + [l for l in lines if l.strategy != req.strategy])[:3]
    if wish.density:
        lines = sorted(lines, key=lambda l: (wish.density * -len(l.notes), -l.score))[:3]
    part = project.score.part_by_id(req.part_id)
    track = next((t for t in project.tracks if t.part_id == req.part_id), None)
    name = track.name if track else part.name
    out = []
    seen: dict[str, int] = {}
    for line in lines:
        ps = [p for *_x, p in line.notes]
        if seen.get(line.label):                       # two ideas from one move: say how they differ
            peak = int(np.argmax(ps)) / max(1, len(ps) - 1)
            shape = ("rising" if ps[-1] - ps[0] >= 3 else "falling" if ps[0] - ps[-1] >= 3 else
                     "arched" if 0.2 < peak < 0.8 and max(ps) - max(ps[0], ps[-1]) >= 2 else "level")
            line.label = f"{line.label}, {shape}"
            if seen.get(line.label):
                line.label = f"{line.label} ({chr(65 + seen[line.label])})"
        seen[line.label] = seen.get(line.label, 0) + 1
        lane = Lane(name, getattr(part, "role", PartRole.OTHER),
                    [(s, e, p, 96, "") for s, e, p in line.notes], track.id if track else "")
        m = line.metrics
        why = (f"{line.label}: {m.get('notes', 0)} notes, {m.get('step_share', 0):.0%} by step, chord tones on "
               f"{m.get('strong_chord_tones', 0):.0%} of strong beats"
               + (", ends home" if m.get("cadence") == 1.0 and req.intent in ("answer", "ending") else "") + ".")
        out.append(Suggestion(req.intent, line.label, why, [lane], line.score, m, strategy=line.strategy,
                              start=req.start, end=req.end))
    return out


def _rhythm_suggestions(project, req: Request, wish: Wish) -> list[Suggestion]:
    melody = _melody_for_harmony(project, req)
    busy = len(melody) / max(1.0, req.end - req.start)            # notes per beat
    order = ["pop", "halftime", "shuffle", "swing"] if busy < 1.2 else ["halftime", "pop", "swing", "shuffle"]
    if wish.density < 0:
        order = ["halftime"] + [g for g in order if g != "halftime"]
    tm = project.score.tempo_map
    out = []
    for k, name in enumerate(order[:3]):
        groove = A.GROOVES[name]
        hits = []
        bar = _bars(tm, req.start)
        while tm.bar_to_beat(bar) < req.end - 1e-6:
            b0 = tm.bar_to_beat(bar)
            bpb = tm.bar_to_beat(bar + 1) - b0
            hits += [(b0 + b, lane, vel) for b, lane, vel in A.groove_hits(groove, bpb)]
            bar += 1
        out.append(Suggestion(req.intent, GROOVE_LABELS[name], f"{GROOVE_LABELS[name]}: {len(hits)} hits over "
                              f"{bar - _bars(tm, req.start)} bars.", [], 1.0 - 0.1 * k, {"hits": len(hits)},
                              drums=hits, style=name, start=req.start, end=req.end))
    return out


def suggest(project, req: Request) -> list[Suggestion]:
    """About three ideas for ``req``, best first (each one different)."""
    from .theory.threads import one_thread

    with one_thread():
        return _suggest(project, req)


def _suggest(project, req: Request) -> list[Suggestion]:
    wish = read_text(req.text)
    if req.intent in ("harmonize", "reharmonize"):
        return _harmony_suggestions(project, req, wish, reharm=req.intent == "reharmonize")
    if req.intent == "bass":
        return _harmony_suggestions(project, req, wish, bass_only=True)
    if req.intent == "rhythm":
        return _rhythm_suggestions(project, req, wish)
    if req.intent in ("continue", "variation", "answer", "fill", "ending"):
        return _melodic_suggestions(project, req, wish)
    raise CoassistError(f"Unknown idea: {req.intent}")


def directed(project, req: Request, prefs, ask=None, cancel=None) -> Suggestion:
    """Words the code did not understand, for a harmony: Claude *directs* (energy, chord choices, which voices
    are simpler -- the director's small JSON) and the engine writes the notes. Blocking: run it off the GUI
    thread. ``ask`` is for tests (the fake Claude)."""
    from .theory import director as DIR

    wish = read_text(req.text)
    style = wish.style or req.style or "choral"
    song, spec, melody = _song_spec(project, req, style, wish)
    res = EN.arrange(song, spec)
    voices = [v.plan.name for v in res.arrangement.voices]
    asked = req.text.strip().replace('"', "'")

    def ask_with_words(prompt, prefs_, **kw):
        prompt = prompt + f'\n\nThe songwriter asked for: "{asked}". Direct the arrangement to do that.'
        if ask is not None:
            return ask(prompt, prefs_, **kw)
        from ..core import claude_tasks

        return claude_tasks.ask_stream(prompt, prefs_, cancel=kw.get("cancel"), timeout=120, effort=DIR.EFFORT,
                                       model=DIR.MODEL)
    try:
        knobs, why = DIR.direct(song, spec, res, prefs, voices, cancel=cancel, ask=ask_with_words)
    except A.ArrangeError as exc:
        raise CoassistError(str(exc)) from exc
    res2 = EN.arrange(song, spec, knobs)
    lanes = _clip_lanes(_lanes(res2), req.start, req.end)
    num = int(round(project.score.tempo_map.beats_per_bar(_bars(project.score.tempo_map, req.start))))
    score, metrics = _evaluate_harmony(melody, lanes, num)
    for lane in lanes:
        lane.target_track_id = _existing_track(project, lane.name, lane.role, req.part_id)
    return Suggestion(req.intent, "Claude's direction", why or "Directed by Claude; written by the engine.", lanes,
                      score, metrics, style=style, start=req.start, end=req.end)


def more_like(project, req: Request, s: Suggestion) -> Request:
    """The request for "More like this": the same style or strategy, other seeds and versions."""
    return Request(req.intent, req.part_id, req.start, req.end, req.motif, req.text, req.seed + 1,
                   style=s.style, strategy=s.strategy)


# --------------------------------------------------------------------------- where it goes
def destinations(s: Suggestion) -> list[tuple[str, str]]:
    if s.drums:
        return [("new", "New track")]
    return list(DESTINATIONS)


def _occupied(project, s: Suggestion) -> bool:
    """Does any lane's own track already have notes in the suggestion's bars?"""
    for lane in s.lanes:
        t = project.track_by_id(lane.target_track_id) if (project is not None and lane.target_track_id) else None
        part = project.score.part_by_id(t.part_id) if t is not None and t.part_id else None
        if part is not None and any(n.start_beat < s.end - 1e-6 and n.end_beat > s.start + 1e-6 for n in part.notes):
            return True
    return False


def default_destination(s: Suggestion, project=None) -> str:
    """Where an idea goes unless the user says otherwise -- never over notes that are already there, except for
    a variation or a fill, whose whole point is to replace the selected notes."""
    if s.drums:
        return "new"
    if s.intent == "variation" or s.intent == "fill":
        return "replace"
    if s.intent in ("continue", "answer", "ending"):
        return "new" if _occupied(project, s) else "merge"
    if s.intent == "reharmonize" and all(l.target_track_id for l in s.lanes):
        return "replace"
    return "new"


def _bar_span(project, a: float, b: float) -> str:
    tm = project.score.tempo_map
    first = tm.beat_to_bar(a + 1e-6)[0] + 1
    last = tm.beat_to_bar(max(a, b - 1e-6))[0] + 1
    return f"bar {first}" if first == last else f"bars {first}–{last}"


def _track_name(project, track_id: str) -> str:
    t = project.track_by_id(track_id) if track_id else None
    return t.name if t else "?"


def _new_name(project, s: Suggestion, lane: Lane) -> str:
    if s.intent in ("continue", "variation", "answer", "fill", "ending"):
        return A.unique_track_name(project, f"{lane.name} ({INTENT_NAMES[s.intent].lower()})")
    return A.unique_track_name(project, lane.name)


def describe_destination(project, s: Suggestion, dest: str) -> str:
    """Exactly where Accept puts the suggestion, in words."""
    if s.drums:
        return f"→ new track '{A.unique_track_name(project, 'Vocal percussion')}' ({_bar_span(project, s.start, s.end)})"
    bars = _bar_span(project, s.start, s.end)
    if dest == "new":
        names = [_new_name(project, s, l) for l in s.lanes]
        return f"→ new track '{names[0]}'" if len(names) == 1 else \
            "→ new tracks " + ", ".join(f"'{n}'" for n in names)
    pieces, fresh = [], []
    for lane in s.lanes:
        if lane.target_track_id:
            pieces.append(_track_name(project, lane.target_track_id))
        else:
            fresh.append(_new_name(project, s, lane))
    text = ""
    if pieces:
        text = (f"→ replaces {bars} on {', '.join(pieces)}" if dest == "replace"
                else f"→ merges into {', '.join(pieces)} ({bars})")
    if fresh:
        text += ("; " if text else "→ ") + ("new track " if len(fresh) == 1 else "new tracks ") + \
            ", ".join(f"'{n}'" for n in fresh)
    return text


def _outside_span(notes, start: float, end: float) -> list:
    """The notes with ``[start, end)`` cut out: a note held across an edge is trimmed
    to that edge (both sides of a note spanning the whole stretch are kept), not
    deleted whole -- a note tied over the barline into the replaced bar stayed."""
    import dataclasses

    keep = []
    for n in notes:
        if n.end_beat <= start + 1e-6 or n.start_beat >= end - 1e-6:
            keep.append(n)
            continue
        if n.start_beat < start - 1e-6:
            keep.append(dataclasses.replace(n, end_beat=start))
        if n.end_beat > end + 1e-6:
            right = dataclasses.replace(n, start_beat=end, lyric="", expression={})
            right.id = new_id("n")
            keep.append(right)
    return keep


def apply(studio, s: Suggestion, dest: str) -> list[str]:
    """Write the suggestion where ``dest`` says, in one undo step. Returns the tracks it wrote to."""
    project = studio.project
    touched: list[str] = []
    with studio.session.group(f"co-writer: {INTENT_NAMES.get(s.intent, s.intent).lower()}", reason="tracks"):
        if s.drums:
            from ..core.model import DrumHit

            tm = project.score.tempo_map
            pattern = studio.create_pattern("Co-writer groove", 1)
            studio.session.begin("co-writer: groove")
            bar0 = tm.beat_to_bar(s.start)[0]
            bpb = tm.bar_to_beat(bar0 + 1) - tm.bar_to_beat(bar0)
            first_bar = [(b - s.start, lane, v) for b, lane, v in s.drums if b < s.start + bpb - 1e-6]
            pattern.hits = [DrumHit(beat=b, lane=lane, velocity=v) for b, lane, v in first_bar]
            studio.session.commit("patterns")
            beat = studio.add_beat_track(A.unique_track_name(project, "Vocal percussion"))
            studio.paint_pattern(beat.id, pattern.id, s.start, s.end - s.start)
            touched.append(beat.id)
        else:
            for lane in s.lanes:
                target = project.track_by_id(lane.target_track_id) if lane.target_track_id else None
                new_notes = [Note(a, b, p, v, syl) for a, b, p, v, syl in lane.notes]
                if dest in ("replace", "merge") and target is not None and target.part_id:
                    part = project.score.part_by_id(target.part_id)
                    studio.session.begin("co-writer: notes")
                    if dest == "replace":
                        keep = _outside_span(part.notes, s.start, s.end)
                    else:                      # merge: the new notes win where they overlap old ones
                        keep = [n for n in part.notes
                                if all(n.end_beat <= x.start_beat + 1e-6 or n.start_beat >= x.end_beat - 1e-6
                                       for x in new_notes)]
                    part.notes = sorted(keep + new_notes, key=lambda n: n.start_beat)
                    studio.session.commit("score")
                    touched.append(target.id)
                    continue
                track = studio.add_track(_new_name(project, s, lane), lane.role)
                studio.session.begin("co-writer: notes")
                project.score.part_by_id(track.part_id).notes = new_notes
                studio.session.commit("score")
                touched.append(track.id)
    studio.emit("project")
    studio.request_render("co-writer")
    return touched


# --------------------------------------------------------------------------- hearing it
def _drum_hit(lane: str, n: int, sr: int, rng) -> np.ndarray:
    t = np.arange(n) / sr
    if lane == "kick":
        return (np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 30)) * t) * np.exp(-t * 18)).astype(np.float32)
    noise = rng.standard_normal(n).astype(np.float32)
    if lane == "snare":
        return (0.6 * noise * np.exp(-t * 25) + 0.4 * np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30)).astype(np.float32)
    return (0.35 * np.diff(noise, prepend=0) * np.exp(-t * 60)).astype(np.float32)


def suggestion_audio(s: Suggestion, tempo_map, sr: int, start: float, end: float) -> np.ndarray:
    """The suggestion alone through the guide synth (and a simple kit for grooves), mono float32."""
    from ..dsp.analysis import midi_to_hz
    from ..dsp.render import Renderer as _R

    t0 = tempo_map.beat_to_time(start)
    total = max(1, int((tempo_map.beat_to_time(end) - t0) * sr))
    out = np.zeros(total, dtype=np.float32)
    for a, b, p, _v in s.all_notes():
        if b <= start or a >= end:
            continue
        i = int((tempo_map.beat_to_time(max(a, start)) - t0) * sr)
        j = min(total, int((tempo_map.beat_to_time(min(b, end)) - t0) * sr))
        if j - i >= 8:
            out[i:j] += _R._guide_note(float(midi_to_hz(int(p))), j - i, sr, 0, j - i)
    rng = np.random.default_rng(0)
    for beat, lane, vel in s.drums:
        if not start <= beat < end:
            continue
        i = int((tempo_map.beat_to_time(beat) - t0) * sr)
        n = min(total - i, int(0.25 * sr))
        if n > 8:
            out[i:i + n] += float(vel) * _drum_hit(lane, n, sr, rng)
    return out


def preview_audio(s: Suggestion, tempo_map, sr: int, start: float, end: float, song_mix=None,
                  song_start_frame: int = 0, solo: bool = False) -> np.ndarray:
    """What Play sounds: the suggestion over the song's own mix for [start, end) (or alone when ``solo``).
    ``song_mix`` is the rendered song ((frames,) or (frames, channels), from frame ``song_start_frame``)."""
    ghost = suggestion_audio(s, tempo_map, sr, start, end)
    peak = float(np.max(np.abs(ghost))) or 1.0
    ghost *= 0.5 / peak
    if solo or song_mix is None or len(song_mix) == 0:
        return ghost
    mix = np.asarray(song_mix, dtype=np.float32)
    if mix.ndim == 2:
        mix = mix.mean(axis=1)
    seg = np.zeros_like(ghost)
    a = max(0, song_start_frame)
    piece = mix[a:a + len(ghost)]
    seg[:len(piece)] = piece
    out = 0.8 * seg + ghost
    peak = float(np.max(np.abs(out))) or 1.0
    return (out / max(1.0, peak / 0.95)).astype(np.float32)
