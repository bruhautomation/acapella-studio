"""The arranging engine: melody + style in, every voice's notes out, in milliseconds.

    result = arrange(song, spec)            # an arranger.Song and arranger.Spec
    result.arrangement                      # arranger.Arrangement: the voices, ready for apply_arrangement
    result.progression, result.alternatives # the chords chosen, and the other progressions per section

Steps: chords (HMM, :mod:`.chords`) -> harmonic events (homophonic styles: the melody's syllables; pad styles:
chords and bars) -> voicing (DP, :mod:`.voicing`) -> rhythm (:mod:`.rhythm`; pads and bass rotate templates by
section energy) -> syllables (:mod:`.syllables`). :class:`Knobs` are the structured edits the command box and
the director (Claude) make: they change the inputs and the engine solves again.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .. import arranger as A
from . import chords as C
from . import rhythm as R
from . import syllables as SY
from . import voicing as V
from .styles import theory_for

COMPLEXITY_RATE = {"simple": 0.7, "medium": 1.0, "rich": 1.35}


@dataclass
class Knobs:
    """Structured edits; everything optional."""
    energy: dict[str, float] = field(default_factory=dict)          # section -> 0..1
    progression: dict[str, int] = field(default_factory=dict)       # section -> alternative (0 = best)
    simpler: dict[str, set] = field(default_factory=dict)           # voice -> sections ("*" = all) to simplify
    busier: dict[str, set] = field(default_factory=dict)            # voice -> sections to make busier
    register: dict[str, int] = field(default_factory=dict)          # voice -> semitones to move its range
    harmonic_rhythm: float = 1.0                                     # x the style's chords per bar
    texture: str = ""                                                # "", "pads" or "homophonic"
    drone: bool = False                                              # the bass holds a pedal (tonic/fifth)
    log: list[str] = field(default_factory=list)                     # what was asked, in words

    def copy(self) -> "Knobs":
        return Knobs(dict(self.energy), dict(self.progression), {k: set(v) for k, v in self.simpler.items()},
                     {k: set(v) for k, v in self.busier.items()}, dict(self.register), self.harmonic_rhythm,
                     self.texture, self.drone, list(self.log))


@dataclass
class Result:
    arrangement: A.Arrangement
    progression: C.Progression
    alternatives: dict[str, list[str]]                # section -> roman-numeral summaries (0 = the one used)
    chosen: dict[str, int]
    ms: dict[str, float]
    mode: str
    tonic: int
    song: object = None                              # the song as arranged (rewritten into the feel, if asked)
    feel: str = ""                                   # theory/feel.py key, "" = the song's own timing

    def chord_names(self, flats: bool = False) -> list[tuple[float, float, str]]:
        return [(c.start, c.end, C.name(c.label, self.tonic, flats)) for c in self.progression.chords]


def _sections(song: A.Song) -> list[tuple[str, float, float]]:
    spans = song.spans()
    if len(spans) == 1 and spans[0][0] == "Whole song":
        tm = song.tempo_map
        b0, b1 = tm.beat_to_bar(song.start)[0], tm.beat_to_bar(song.end - 1e-6)[0] + 1
        if b1 - b0 >= 8:                       # no sections: halves, so energy can build
            mid = tm.bar_to_beat(b0 + (b1 - b0) // 2)
            return [("First half", song.start, mid), ("Second half", mid, song.end)]
    return spans


def _section_of(sections, beat):
    return next((n for n, a, b in sections if a - 1e-6 <= beat < b - 1e-6), sections[-1][0] if sections else "")


def _wants(table: dict[str, set], voice: str, section: str) -> bool:
    s = table.get(voice) or table.get("*") or set()
    return "*" in s or section in s


def arrange(song: A.Song, spec: A.Spec, knobs: Knobs | None = None, version: int = 0,
            plans: list[A.VoicePlan] | None = None, locked: dict[str, list] | None = None) -> Result:
    """Arrange ``song``'s melody in ``spec``'s style (see :func:`_arrange`), on one BLAS thread.

    With ``spec.restyle`` the whole song is first rewritten into the style's feel (theory/feel.py: meter,
    pushed beats, swing phrasing, tempo) and arranged in it; every voice, the melody included, is swung
    together at the end. ``Result.song`` is the song as arranged -- its melody and tempo map are what the app
    writes back."""
    from . import feel as FE
    from .threads import one_thread

    feel = FE.feel_for(spec.style, spec.feel) if getattr(spec, "restyle", False) else None
    heard, warp = song, None
    if feel is not None:
        song, heard, warp = FE.restyle(song, feel)
    with one_thread():
        res = _arrange(song, spec, knobs, version, plans, locked, feel)
    res.song = heard
    res.feel = feel.key if feel is not None else ""
    if warp is not None:
        for v in res.arrangement.voices:
            if v.plan.name not in set(locked or {}):
                v.notes = FE.warp_notes(v.notes, warp)
    if feel is not None and abs(feel.swing - 0.5) > 1e-6:
        keep = set(locked or {})
        for v in res.arrangement.voices:
            if v.plan.name not in keep:
                v.notes = FE.swing_notes(v.notes, feel.swing)
    return res


def _arrange(song: A.Song, spec: A.Spec, knobs: Knobs | None = None, version: int = 0,
            plans: list[A.VoicePlan] | None = None, locked: dict[str, list] | None = None, feel=None) -> Result:
    """Arrange ``song``'s melody in ``spec``'s style. ``version`` > 0 gives a different take (the next-best
    progressions, other rhythm rotations). ``locked``: voices to keep as they are {name: notes}."""
    t0 = time.perf_counter()
    knobs = knobs or Knobs()
    th = theory_for(spec.style)
    if feel is not None and feel.pads:
        from dataclasses import replace

        # the feel's own backing rhythms (a shuffle's "doo-wah"s, a waltz's oom-pah-pah)
        th = replace(th, pad_templates=feel.pads, bass_templates=feel.bass or th.bass_templates)
    if knobs.drone:
        from dataclasses import replace

        th = replace(th, bass_moves="pedal")
    mode = "minor" if str(song.key_mode).startswith("min") else "major"
    tonic = int(song.key_root) % 12
    tm = song.tempo_map
    melody = [(n.start_beat, n.end_beat, n.pitch) for n in song.melody]
    if not melody:
        raise A.ArrangeError("There is no melody to arrange.")
    sections = _sections(song)
    lo, hi = float(np.floor(melody[0][0] + 1e-6)), song.end      # from the melody's first note
    rate = th.changes_per_bar * COMPLEXITY_RATE.get(spec.complexity, 1.0) * knobs.harmonic_rhythm
    vocab = list(th.vocab_minor if mode == "minor" else th.vocab_major)
    if spec.complexity == "simple":
        vocab = [v for v in vocab if C.parse(v)[1] in ("", "m", "5", "7", "sus4")] or vocab
    progs = C.solve(melody, tm, lo, hi, tonic, mode, th, sections, k=12, per_bar=rate, vocab=vocab)
    t_chords = time.perf_counter()

    # per section: the distinct alternatives, and which one to use
    alts: dict[str, list[C.Progression]] = {}
    chosen: dict[str, int] = {}
    for name, a, b in sections:
        alts[name] = C.alternatives(progs, a, b, 4)
        pick = knobs.progression.get(name, version % max(1, len(alts[name])))
        chosen[name] = pick % max(1, len(alts[name]))          # "different chords" cycles through them
    chords: list[C.Chord] = []
    for beat in np.arange(np.floor(lo), hi - 1e-6, 1.0):
        sec = _section_of(sections, beat)
        c = alts[sec][chosen[sec]].at(beat) or progs[0].at(beat)
        if chords and chords[-1].label == c.label and abs(chords[-1].end - beat) < 1e-6:
            chords[-1].end = float(beat + 1)
        else:
            chords.append(C.Chord(float(beat), float(beat + 1), c.label))
    prog = C.Progression(chords, progs[0].score)
    summaries = {name: [p.summary(mode) for p in ps] for name, ps in alts.items()}

    # voices
    plans = plans or A.plan_voices(spec, min(p for *_x, p in melody), max(p for *_x, p in melody))
    if knobs.register:
        # A register move shifts the voice's plan itself, so the voicing, the bass
        # and pad clamps and A.check below all use the moved range: checked against
        # the old one, the moved notes were folded straight back an octave.
        from dataclasses import replace as _replace

        plans = [_replace(p, lo=max(A.HUMAN[0], p.lo + knobs.register.get(p.name, 0)),
                          hi=min(A.HUMAN[1], p.hi + knobs.register.get(p.name, 0)))
                 if not p.melody and knobs.register.get(p.name, 0) else p for p in plans]
    m_index = next(i for i, p in enumerate(plans) if p.melody)
    specs, harm_plans = [], []
    for i, p in enumerate(plans):
        if p.melody:
            continue
        side = "bass" if p.bass else ("above" if i < m_index else "below")
        specs.append(V.VoiceSpec(p.name, max(A.HUMAN[0], p.lo), min(A.HUMAN[1], p.hi), side))
        harm_plans.append(p)
    block = th.homophonic and not (feel is not None and feel.key in ("swing", "shuffle", "waltz"))   # comping pads, oom-pah-pah
    homophonic = (knobs.texture or ("homophonic" if block else "pads")) == "homophonic"

    # harmonic events
    bounds = {float(c.start) for c in chords} | {float(a) for _n, a, _b in sections} | {float(hi)}
    if homophonic:
        for s, e, p in melody:
            pos = tm.beat_to_bar(s)[1]
            if abs(pos - round(pos)) < 1e-6 or e - s >= 0.75 or spec.complexity == "rich":
                bounds.add(float(s))
    else:
        b = tm.beat_to_bar(lo)[0]
        while tm.bar_to_beat(b) < hi:
            bounds.add(float(tm.bar_to_beat(b)))
            b += 1
    edges = sorted(x for x in bounds if lo - 1e-6 <= x <= hi + 1e-6)
    events = []
    for a, b in zip(edges, edges[1:]):
        if b - a < 1e-6:
            continue
        under = [p for s, e, p in melody if e > a + 1e-6 and s < b - 1e-6]
        at = next((p for s, e, p in melody if s - 1e-6 <= a < e - 1e-6), None)
        lab = (prog.at(a) or chords[-1]).label
        # the melody an eighth before the boundary: an anticipation into the next chord still counts as motion
        t_end = max(a, b - 0.5)
        last = next((p for s, e, p in melody if s - 1e-6 <= t_end < e - 1e-6), None)
        if last is None:
            last = next((p for s, e, p in reversed(melody) if s < b - 1e-6 and e > a + 1e-6), None)
        events.append(V.Event(a, b, lab, min(under) if under else None, max(under) if under else None,
                              at if at is not None else (under[0] if under else None), last,
                              mel_all=tuple(sorted(set(under)))))
    # cadences: the last event of the song and of each section ends on the chord's root in the bass
    sec_ends = {float(b) for _n, _a, b in sections} | {float(hi)}
    for ev in events:
        if any(abs(ev.end - x) < 1e-6 for x in sec_ends):
            ev.final = True
    pitches = V.solve(events, specs, tonic, mode, th)
    t_voicing = time.perf_counter()

    # rhythm and syllables
    bars = []
    b = tm.beat_to_bar(lo)[0]
    while tm.bar_to_beat(b) < hi - 1e-6:
        a, e = tm.bar_to_beat(b), min(hi, tm.bar_to_beat(b + 1))
        sec = _section_of(sections, max(a, lo))
        last = any(abs(e - sb) < 1e-6 for _n, _sa, sb in sections)
        bars.append((b, a, e, R.energies(sections, knobs.energy).get(sec, 0.5), last))
        b += 1
    bpb = int(round(tm.beats_per_bar(bars[0][0]))) if bars else 4
    sig0 = tm.signature_at_bar(bars[0][0]) if bars else None
    if sig0 is not None and sig0.denominator == 8 and sig0.numerator == 6:
        bpb = "6/8"                     # two dotted beats, not three: the rhythm templates' compound set
    every = 4 if spec.complexity == "simple" else (1 if spec.complexity == "rich" else 2)

    ev_starts = [ev.start for ev in events]

    def pitch_at(vi, beat):
        import bisect
        k = max(0, bisect.bisect_right(ev_starts, beat + 1e-6) - 1)
        return int(pitches[min(k, len(events) - 1)][vi])

    voices_out: list[A.Voice] = []
    for p in plans:
        if p.melody:
            voices_out.append(A.Voice(p, [(n.start_beat, n.end_beat, n.pitch, n.velocity, n.lyric or "")
                                         for n in song.melody], locked=True))
            continue
        if locked and p.name in locked:
            voices_out.append(A.Voice(p, list(locked[p.name]), locked=True))
            continue
        vi = harm_plans.index(p)
        notes: list[tuple] = []
        if homophonic or (p.bass and th.bass_moves == "roots" and not th.bass_templates[1:]):
            for k, ev in enumerate(events):
                pitch = int(pitches[k][vi])
                sec = _section_of(sections, ev.start)
                hold = (spec.syllables != "words" or _wants(knobs.simpler, p.name, sec)) and notes \
                    and notes[-1][2] == pitch and abs(notes[-1][1] - ev.start) < 1e-6
                if hold:
                    s0, _e0, p0, v0, y0 = notes[-1]
                    notes[-1] = (s0, ev.end, p0, v0, y0)
                    continue
                notes.append((ev.start, ev.end, pitch, 88, SY.for_note(th, spec.syllables, "homophonic",
                                                                       ev.end - ev.start, len(notes))))
        elif p.bass:
            plan = R.bass_plan(bars, th.bass_templates or ("whole",), bpb, version, every)
            busy_bass = R.bass_plan([(x[0], x[1], x[2], 1.0, False) for x in bars], ("drive", "pop", "walking"),
                                    bpb, version, every)
            others = [k for k in range(len(harm_plans)) if k != vi]
            scale_pcs = {(tonic + d) % 12 for d in ((0, 2, 3, 5, 7, 8, 10) if mode == "minor" else (0, 2, 4, 5, 7, 9, 11))}
            final_bar = bars[-1][0] if bars else None
            prev_bass = None
            for bar, a, e, en, last in bars:
                sec = _section_of(sections, a)
                hits = plan[bar]
                if bar == final_bar:
                    # the song's last bar: the root, held -- a fill here ended songs on a 5th or an approach note
                    hits = [(0.0, e - a, "R")]
                elif _wants(knobs.simpler, p.name, sec):
                    hits = [(0.0, e - a, "R")]
                elif _wants(knobs.busier, p.name, sec):      # the busiest patterns, still rotating
                    hits = busy_bass[bar]
                # a hit held across a chord change is split there: the new chord gets its own root
                split = []
                for o, ln, member in hits:
                    cuts = [c.start - a for c in prog.chords if o + 1e-6 < c.start - a < o + ln - 1e-6]
                    edges = [o] + cuts + [o + ln]
                    for k2, (x, y) in enumerate(zip(edges, edges[1:])):
                        split.append((x, y - x, member if k2 == 0 else "R"))
                for o, ln, member in split:
                    s = a + o
                    if s >= hi - 1e-6:
                        continue
                    end = min(s + ln, hi)
                    chord = prog.at(s) or chords[-1]
                    croot, ctones = C.tones(chord.label, tonic)
                    # the lowest note any other voice (the melody included) sings while this one sounds: the
                    # bass stays under it, so a 5th, an octave or an approach never climbs over the harmony
                    floor_ = [pitch_at(k, s) for k in others]
                    floor_ += [mp for ms, me, mp in melody if ms < end - 1e-6 and me > s + 1e-6]
                    ceiling = min(min(floor_) - 1 if floor_ else p.hi, p.hi)
                    # the chord's real root (the voicing may have put a 5th in the bass), near the voiced note
                    voiced = pitch_at(vi, s)
                    root = voiced + ((croot - voiced) % 12)
                    if root - 12 >= p.lo and (root > ceiling or root - voiced > 6):
                        root -= 12
                    target = root
                    if member == "5":
                        fifth = next((t for t in ctones if (t - croot) % 12 in (6, 7, 8)), croot)
                        target = root + ((fifth - root) % 12)
                        if target > ceiling:
                            target -= 12                      # the 5th below the root
                    elif member == "8":
                        target = root + 12 if root + 12 <= ceiling else root
                    elif member == "3":
                        third = next((t for t in ctones if (t - croot) % 12 in (3, 4)), croot)
                        target = root + ((third - root) % 12)
                        if target > ceiling:
                            target -= 12
                    elif member == "A":
                        nxt = prog.at(min(hi - 1e-6, s + ln))
                        if nxt is not None:
                            nroot = C.tones(nxt.label, tonic)[0]
                            goal = root + ((nroot - root) % 12)
                            if goal - root > 6:
                                goal -= 12
                            # approach the next root by step: from the scale (a chromatic approach only in the
                            # walking styles, where it is the idiom)
                            step = 1 if goal > root else -1
                            cand = [goal - step * k for k in (1, 2)]
                            chromatic = th.bass_moves == "walking"

                            def fits(c):
                                if not (chromatic or c % 12 in scale_pcs or c % 12 in ctones):
                                    return False
                                # no half-step rub (a cross-relation) with a note the others are singing
                                return not any(abs(c - q) % 12 in (1, 11) for q in floor_)
                            cand.sort(key=lambda c: c % 12 not in ctones)        # a chord tone first
                            target = next((c for c in cand if fits(c)), root)
                            if goal == root:
                                target = root
                    while target > ceiling and target - 12 >= p.lo:
                        target -= 12
                    target = int(min(max(target, p.lo), p.hi))
                    if prev_bass is not None and abs(target - prev_bass) > 12:
                        target += 12 if target < prev_bass else -12
                        target = int(min(max(target, p.lo), min(p.hi, ceiling) if ceiling >= p.lo else p.hi))
                    prev_bass = target
                    notes.append((s, end, target, 96, SY.for_note(th, spec.syllables, "bass", end - s)))
        else:
            plan = R.pad_plan(bars, th.pad_templates or ("whole",), vi, bpb, version, every)
            busy_pad = R.pad_plan([(x[0], x[1], x[2], 1.0, False) for x in bars],
                                  ("syncopated", "offbeat", "pulse", "three_three_two"), vi, bpb, version, every)
            for bar, a, e, en, last in bars:
                sec = _section_of(sections, a)
                hits = plan[bar]
                if _wants(knobs.simpler, p.name, sec):
                    hits = [(0.0, e - a)]
                elif _wants(knobs.busier, p.name, sec):      # the busiest patterns, still rotating
                    hits = busy_pad[bar]
                for o, ln in hits:
                    s = a + o
                    if s >= hi - 1e-6:
                        continue
                    end = min(s + ln, hi, e)
                    # split at a chord change inside the hit, so the pad follows the harmony
                    cuts = [ev.start for ev in events if s + 1e-6 < ev.start < end - 1e-6
                            and pitch_at(vi, ev.start) != pitch_at(vi, s)]
                    for x, y in zip([s] + cuts, cuts + [end]):
                        q = pitch_at(vi, x)
                        # an open vowel ("oo", "ah") is not re-sung on the same note: the pad holds it
                        # (in a feel with a groove the restrikes are the groove: they stay)
                        if spec.syllables == "oo/ah" and not (feel is not None and feel.pads) and notes \
                                and notes[-1][2] == q and abs(notes[-1][1] - x) < 1e-6:
                            s0, _e0, p0, v0, _y0 = notes[-1]
                            notes[-1] = (s0, y, p0, v0, SY.for_note(th, spec.syllables, "pad", y - s0))
                            continue
                        notes.append((x, y, q, 80, SY.for_note(th, spec.syllables, "pad", y - x)))
        notes = [n for n in notes if n[1] - n[0] >= A.GRID - 1e-9]
        voices_out.append(A.Voice(p, sorted(notes)))
    # (not when the song is re-timed into 6/8 or 3/4 afterwards: an eighth on the off-beat of the second beat
    # becomes a sixteenth there)
    if homophonic and th.voicing == "satb" and spec.complexity != "simple" and \
            (feel is None or feel.meter in ("keep", "duple")):
        passing_tones(voices_out, tonic, mode)
    t_rhythm = time.perf_counter()

    arr = A.Arrangement(spec, voices_out)
    A.check(song, arr)                         # the same checks Claude's answers had to pass
    first = sections[0][0] if sections else ""
    arr.why = (f"{A.STYLE_BY_KEY.get(spec.style, A.STYLES[0]).name}: "
               f"{prog.summary(mode)[:120]}" + ("..." if len(prog.summary(mode)) > 120 else "")
               + f" ({'voices move with the melody' if homophonic else 'pads and a bass groove'}; "
               f"{len(prog.chords)} chords)")
    ms = {"chords": round(1000 * (t_chords - t0), 1), "voicing": round(1000 * (t_voicing - t_chords), 1),
          "rhythm": round(1000 * (t_rhythm - t_voicing), 1), "total": round(1000 * (time.perf_counter() - t0), 1)}
    return Result(arr, prog, summaries, chosen, ms, mode, tonic)


def _at(notes, t):
    for n in notes:
        if n[0] - 1e-6 <= t < n[1] - 1e-6:
            return n[2]
    return None


def _parallel(a0, a1, b0, b1) -> bool:
    if None in (a0, a1, b0, b1) or a0 == a1 or b0 == b1 or (a1 - a0) * (b1 - b0) <= 0:
        return False
    i0, i1 = abs(a0 - b0) % 12, abs(a1 - b1) % 12
    return i0 in (0, 7) and i0 == i1


def passing_tones(voices: list[A.Voice], tonic: int, mode: str) -> None:
    """Fill a third between two held notes of an inner voice or the bass with the scale step between them, as
    an eighth before the second note (a chorale's inner-voice motion) -- only where it makes no parallel fifth
    or octave with any other voice, the melody included, on either side of it."""
    scale = {(tonic + d) % 12 for d in ((0, 2, 3, 5, 7, 8, 10) if mode == "minor" else (0, 2, 4, 5, 7, 9, 11))}
    for v in voices:
        if v.plan.melody or v.locked:
            continue
        others = [o.notes for o in voices if o is not v]
        out = []
        for i, n in enumerate(v.notes):
            s, e, p, vel, y = n
            nxt = v.notes[i + 1] if i + 1 < len(v.notes) else None
            if nxt and abs(nxt[0] - e) < 1e-6 and e - s >= 1.0 - 1e-6 and abs(nxt[2] - p) in (3, 4):
                step = 1 if nxt[2] > p else -1
                mid = next((q for q in range(p + step, nxt[2], step) if q % 12 in scale), None)
                t = e - 0.5
                if mid is not None and not any(
                        _parallel(p, mid, _at(o, t - 0.5), _at(o, t)) or _parallel(mid, nxt[2], _at(o, t), _at(o, e))
                        for o in others):
                    out.append((s, t, p, vel, y))
                    out.append((t, e, mid, vel, y))
                    continue
            out.append(n)
        v.notes = out


def stream(song: A.Song, spec: A.Spec, knobs: Knobs | None = None, version: int = 0, plans=None, locked=None):
    """``arrange``, handed over a bar at a time: yields ("chords", result) first, then ("bar", (start, end,
    {voice: [notes starting in the bar]})) for each bar, so a view can drop the notes in as they come."""
    res = arrange(song, spec, knobs, version, plans, locked)
    yield "chords", res
    song = res.song or song
    tm = song.tempo_map
    b = tm.beat_to_bar(song.start)[0]
    while tm.bar_to_beat(b) < song.end - 1e-6:
        a, e = tm.bar_to_beat(b), tm.bar_to_beat(b + 1)
        yield "bar", (a, e, {v.plan.name: [n for n in v.notes if a - 1e-6 <= n[0] < e - 1e-6]
                             for v in res.arrangement.voices if not v.plan.melody})
        b += 1
