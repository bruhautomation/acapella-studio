"""Arrange my melody: one sung melody in, an a cappella arrangement out.

The wizard (acapella/ui/arrange_wizard.py) runs five stages; this module is everything in them that
is not Qt:

1. **Melody** -- :func:`transcribe` runs the ai/ engine's single-voice transcriber (ai/core/melody.py:
   RMVPE pitch, the ensemble note-maker, scoops folded away) on a take; :func:`melody_notes` turns its
   result into notes in beats, optionally moved onto the key's scale (an untrained voice drifts).
2. **Style** -- :data:`STYLES`: twelve a cappella styles, each with a description, a text picture of its
   texture and the rules its checks use (largest leap, how dissonant it may be, homophonic or not).
   :class:`Spec` adds the choices: voices, which carries the melody, bass, vocal percussion,
   complexity, feel and syllables. :func:`plan_voices` turns them into voices with names and ranges,
   placed around the melody where it was sung -- the singer's own take stays the melody.
3. **Arrange** -- the theory engine (compose/theory/engine.py) writes the voices from the
   :class:`Song` and :class:`Spec` here; Claude, when asked, only directs it (compose/theory/director.py,
   reading its JSON with :func:`_json_object`). :func:`check` then fixes what can be fixed in code and
   lists the rest: one note at a time, a singable range for the role, no big leaps unless the style uses
   them, consonant with the melody on its strong beats, nothing across a section boundary or past the
   song, and (at Medium or Rich) no static line -- see :func:`movement`.
4. **Apply** -- :func:`apply_arrangement` puts each voice on a new vocal track (one undo step) and a
   vocal percussion groove on a beat track; :func:`preview_audio` renders it with the guide synth.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..core.model import Note, PartRole
from .cowriter import name_of

#: Notes land on a grid this fine (beats): sixteenths and eighth-note triplets both fit.
GRID = 1.0 / 12.0
MAJOR = (0, 2, 4, 5, 7, 9, 11)
MINOR = (0, 2, 3, 5, 7, 8, 10)
#: The widest any voice is asked to sing, whatever the style (C2 .. C6).
HUMAN = (36, 84)
#: A melody whose middle is below this (E3) is a man's low melody: voices go above it as well as below.
LOW_MELODY = 52


class ArrangeError(RuntimeError):
    pass


# ============================================================================ styles
@dataclass(frozen=True)
class Style:
    key: str
    name: str
    blurb: str
    #: An audio-free picture of the texture: a few bars as text, top voice first.
    texture: str
    voices: int = 4                 # the usual number of voices
    melody_from_top: int = 0        # which voice carries the tune (0 = top)
    bass: bool = True
    perc: bool = False
    syllables: str = "oo/ah"        # "words", "doo/bah" or "oo/ah"
    #: Largest leap for an upper voice (semitones); the bass may always leap an octave.
    max_leap: int = 7
    #: Share of the melody's strong beats an upper voice may be dissonant with it before the check fails.
    dissonance: float = 0.2
    homophonic: bool = True         # voices move with the melody's rhythm
    #: Voice names top to bottom in the style's usual layout: the melody's voice at ``melody_from_top``, the
    #: bass last.
    names: tuple[str, ...] = ()
    groove: str = ""                # vocal percussion: "pop", "swing", "halftime", "shuffle"
    how: str = ""                   # the style, for Claude
    #: Voices written above the melody stay above it (a descant, a tenor over the lead, pads over a low tune).
    above: bool = True
    #: The backing is rhythmic (pads, comping): at Medium and Rich its one-bar rhythms must keep changing.
    rhythmic: bool = False


STYLES: tuple[Style, ...] = (
    Style("pop", "Modern pop a cappella",
          "Pentatonix-style: a vocal bass that moves like a bass guitar, beatbox, rhythmic 'jen/doo' "
          "pads under the lead, unisons and big stacked chords at the peaks.",
          "Lead  | Hold my hand, we'll | find a way...     |\n"
          "High  | oo - - - | ah - - -                  |\n"
          "Mid   | jen jen . jen | jen jen . jen         |\n"
          "Bass  | dm . dm dm | dm . . dm               |\n"
          "Perc  | K . S . | K K S .                    |",
          voices=5, bass=True, perc=True, syllables="doo/bah", max_leap=9, dissonance=0.3,
          homophonic=False, names=("Lead", "High harmony", "Mid harmony", "Low harmony", "Bass"), groove="pop",
          rhythmic=True,
          how="Contemporary pop a cappella (Pentatonix): rhythmic pads with consonant syllables (jen, doo, "
              "dn), a vocal bass playing roots and octaves with bass-guitar rhythm, add9/sus colours, "
              "unison or octave doubling for impact, builds into choruses."),
    Style("collegiate", "Collegiate pop",
          "The campus group sound: the lead on top, a wall of 'oo/ah' and 'doo' backing, a busy bass "
          "and simple beatbox. Big, warm and easy to learn.",
          "Lead  | Hold my hand... |\n"
          "Back  | doo doo doo doo | bah - - -  |\n"
          "Bass  | dm . dm . | dm dm . .      |",
          voices=5, bass=True, perc=True, syllables="doo/bah", max_leap=7, dissonance=0.25,
          homophonic=False, names=("Lead", "Soprano", "Alto", "Tenor", "Bass"), groove="pop",
          rhythmic=True,
          how="Collegiate pop a cappella: backing voices in close block chords on 'oo', 'ah', 'doo', "
              "'bah' doing the band's job (pads and rhythm guitar), a bass on roots, clear and singable."),
    Style("barbershop", "Barbershop",
          "Four men in close harmony: the melody in the second voice (the lead), tenor above it, "
          "baritone weaving around it, bass on roots and fifths. Lots of dominant 7th chords and "
          "'ringing' chords sung on the words.",
          "Tenor | (above the lead) |\n"
          "Lead  | the melody       |\n"
          "Bari  | fills the chord  |\n"
          "Bass  | roots and 5ths   |",
          voices=4, melody_from_top=1, bass=True, perc=False, syllables="words", max_leap=7,
          dissonance=0.2, homophonic=True, names=("Tenor", "Lead", "Baritone", "Bass"),
          how="Barbershop: four voices, homophonic (all sing the same words together), the lead carries "
              "the melody, the tenor harmonises above it, the bass sings roots and fifths, the baritone "
              "completes the chord. Major triads and barbershop (dominant) sevenths, circle-of-fifths "
              "secondary dominants, swipes on held notes, a tag at the end."),
    Style("jazz", "Jazz vocal",
          "Manhattan Transfer / New York Voices: extended chords (7ths, 9ths, 13ths), voices moving "
          "in parallel blocks under the melody, swing feel, scat syllables.",
          "Lead  | Fly me to the moon |\n"
          "2     | (block chord, close) |\n"
          "3     | (block chord, close) |\n"
          "Bass  | walk walk walk walk  |",
          voices=4, bass=True, perc=False, syllables="doo/bah", max_leap=9, dissonance=0.45,
          homophonic=True, names=("Lead", "Alto", "Tenor", "Baritone", "Bass"), groove="swing",
          how="Vocal jazz (Manhattan Transfer, New York Voices): four-way close voicings and drop-2 under "
              "the melody, extended chords (maj7, m9, 13, altered dominants), ii-V motion, chromatic "
              "approach chords, a walking bass, scat syllables (doo, bah, dat, dn)."),
    Style("gospel", "Gospel",
          "Church-choir power: three-part close harmony (soprano/alto/tenor) answering the lead, "
          "call and response, a strong bass, held chords that swell.",
          "Lead  | I've got a feeling... |\n"
          "S/A/T | (answer) oh yeah - |\n"
          "Bass  | roots, walk-ups      |",
          voices=5, bass=True, perc=False, syllables="oo/ah", max_leap=7, dissonance=0.3,
          homophonic=False, names=("Lead", "Soprano", "Alto", "Tenor", "Bass"),
          how="Gospel: tight three-part SAT voicing in close position, call and response with the lead, "
              "plagal (IV-I) and 2-5-1 motion, sus4 resolutions, 7ths and 9ths, a bass that walks up into "
              "chords, swells on held notes."),
    Style("doowop", "Doo-wop",
          "1950s street-corner: the lead over 'doo-wop', 'sha-na-na' backing, a bass singing "
          "'bom bom bom', the I-vi-IV-V progression.",
          "Lead  | Earth angel... |\n"
          "Back  | doo - wah - | doo - wah - |\n"
          "Bass  | bom . bom . | bom . bom . |",
          voices=4, bass=True, perc=False, syllables="doo/bah", max_leap=7, dissonance=0.2,
          homophonic=False, names=("Lead", "Tenor", "Baritone", "Bass"), groove="shuffle",
          rhythmic=True,
          how="1950s doo-wop: backing voices on 'doo', 'wah', 'sha', 'oo' in close triads, a rhythmic bass "
              "('bom') on roots, triplet-feel 12/8 rhythm in ballads, the I-vi-IV-V progression."),
    Style("choral", "Traditional choral SATB",
          "Hymn-style four-part writing: soprano melody, alto, tenor and bass moving together, smooth "
          "voice leading, no parallel fifths, all on the words.",
          "S | the melody |\n"
          "A | a 3rd-6th below, stepwise |\n"
          "T | inner voice, stepwise |\n"
          "B | roots, cadences |",
          voices=4, bass=True, perc=False, syllables="words", max_leap=5, dissonance=0.12,
          homophonic=True, names=("Soprano", "Alto", "Tenor", "Bass"),
          how="Traditional four-part SATB choral writing (common practice): homophonic, the soprano "
              "carries the melody, stepwise inner voices, no parallel fifths or octaves, a full triad on "
              "each strong beat, proper cadences (V-I, IV-I), the bass on roots and first inversions."),
    Style("contemporary", "Contemporary choral (clusters)",
          "Whitacre / Lauridsen sound: slow, shimmering chords with added seconds and clusters, "
          "voices divided, long held 'oo' and 'ah' under the melody.",
          "S   | melody - - - |\n"
          "A   | ah - - - (2nd against S) |\n"
          "T   | oo - - - |\n"
          "B   | low pedal - - - |",
          voices=5, bass=True, perc=False, syllables="oo/ah", max_leap=7, dissonance=0.55,
          homophonic=True, names=("Soprano", "Alto", "Tenor", "Baritone", "Bass"),
          how="Contemporary choral (Whitacre, Lauridsen, Gjeilo): sustained chords with added 2nds, 9ths "
              "and clusters, divisi, slow harmonic rhythm, pedal tones, voices entering one by one, soft "
              "dynamics swelling to a climax, dissonance that resolves slowly."),
    Style("closeharmony", "Close-harmony vocal group",
          "The Real Group / Latvian Voices: Scandinavian pop-jazz, crystal-clear close voicings, "
          "instrumental-style lines, clever rhythmic syllables, a light vocal bass.",
          "Lead  | the melody |\n"
          "2-4   | dn dn da - | close 2nds and 4ths |\n"
          "Bass  | dm . . dm |",
          voices=5, bass=True, perc=False, syllables="doo/bah", max_leap=9, dissonance=0.4,
          homophonic=False, names=("Lead", "Soprano", "Alto", "Tenor", "Bass"),
          rhythmic=True,
          how="Scandinavian close-harmony (The Real Group, Latvian Voices): very close voicings with 2nds "
              "and 4ths, quartal colours, instrumental-style comping lines on crisp syllables (dn, da, "
              "doo, bm), a melodic vocal bass, clarity and balance over volume."),
    Style("madrigal", "Renaissance madrigal",
          "16th-century polyphony: independent lines that imitate each other, modal harmony, "
          "suspensions at the cadences, sung on the words (or 'la').",
          "Cantus | the melody |\n"
          "Altus  | imitates a bar later |\n"
          "Tenor  | counter-line |\n"
          "Bassus | slower, cadences |",
          voices=4, bass=True, perc=False, syllables="words", max_leap=5, dissonance=0.15,
          homophonic=False, names=("Cantus", "Altus", "Tenor", "Bassus"),
          above=False,
          how="Renaissance madrigal (Morley, Weelkes, Monteverdi): independent lines with imitation, "
              "modal colour, stepwise motion with leaps of a 4th or 5th recovered by step, 4-3 and 7-6 "
              "suspensions at cadences, contrary motion, no parallel fifths or octaves, sung on 'la' when "
              "there are no words."),
    Style("folk", "Folk / Celtic",
          "Simple and open: drones, parallel thirds and sixths, open fifths, modal (Dorian, "
          "Mixolydian) colour, like a pub session or a Celtic women's choir.",
          "Lead   | the tune |\n"
          "Harm   | a 3rd below, mostly |\n"
          "Drone  | D - - - | D - - - |",
          voices=3, bass=True, perc=False, syllables="oo/ah", max_leap=7, dissonance=0.15,
          homophonic=True, names=("Melody", "Harmony", "Drone"),
          above=False,
          how="Folk / Celtic: a harmony mostly a 3rd or 6th from the tune, open fifths, a drone or pedal "
              "on the tonic and fifth in the low voice, modal (Dorian, Mixolydian, Aeolian) colour, "
              "simple and singable."),
    Style("carol", "Christmas carol",
          "Warm traditional carol harmony: hymn-like four parts, a descant soaring above in the last "
          "verse, bell-like 'ding/dong' or 'oo' figures.",
          "Descant | (above, last time) |\n"
          "S       | the melody |\n"
          "A/T     | hymn harmony |\n"
          "B       | roots |",
          voices=4, bass=True, perc=False, syllables="words", max_leap=7, dissonance=0.15,
          homophonic=True, names=("Soprano", "Alto", "Tenor", "Bass"),
          how="Traditional Christmas carol (Willcocks, King's College): hymn-style four parts, warm "
              "diatonic harmony with passing 7ths, a soaring descant where the music lifts, bell figures "
              "on 'ding', 'dong' or 'oo', clear cadences."),
)
STYLE_BY_KEY = {s.key: s for s in STYLES}

COMPLEXITY = {
    "simple": "Simple: mostly triads, the voices move together with the melody's rhythm, easy to learn.",
    "medium": "Medium: idiomatic colour (7ths, suspensions, passing notes) where it lifts the music; the "
              "backing has its own rhythm that changes with the phrases (not one bar pattern repeated), and the bass "
              "moves (roots, fifths, octaves, passing and approach notes into chord changes, a fill at phrase ends).",
    "rich": "Rich: extended chords, inner-voice movement, counter-lines and rhythmic interest, while every "
            "line stays singable.",
}
#: The wizard's feel choices (theory/feel.py: each one rewrites the song's rhythm, not only the backing's)
FEELS = ("Straight", "Swing", "Light swing", "Shuffle (12/8)", "Pop (pushed)", "Half-time", "6/8 lilt",
         "Waltz (3/4)")
SYLLABLES = {"words": "the melody's words (sung together with the melody)",
             "doo/bah": "rhythmic syllables (doo, bah, dn, jen, dm for the bass)",
             "oo/ah": "open vowels (oo, ah, mm, oh)"}


@dataclass
class Spec:
    style: str = "pop"
    voices: int = 4                 # sung tracks in all, the melody included
    melody_from_top: int = 0        # which of them carries the melody (0 = the top voice)
    bass: bool = True
    perc: bool = False
    complexity: str = "medium"
    feel: str = "Straight"
    syllables: str = "oo/ah"
    notes: str = ""                 # anything else, in the user's words
    #: Rewrite the whole song into the style's feel (meter, swing, pushes, tempo), the melody included --
    #: not only add parts under it (theory/feel.py). The wizard does; Harmonize cards on a selection do not.
    restyle: bool = False

    @classmethod
    def for_style(cls, key: str) -> "Spec":
        from .theory import feel as FE

        s = STYLE_BY_KEY[key]
        return cls(style=key, voices=s.voices, melody_from_top=s.melody_from_top, bass=s.bass, perc=s.perc,
                   syllables=s.syllables, feel=FE.feel_for(key).label)


# ============================================================================ the voices
@dataclass
class VoicePlan:
    name: str
    role: PartRole
    lo: int
    hi: int
    melody: bool = False
    bass: bool = False
    above: bool = False             # written above the melody


def default_melody_voice(spec: Spec, melody_median: float) -> int:
    """Where the melody sits by default: the style's own place, except that a low melody (a man's, sung
    where he sings it) goes in the middle so there is room for voices above it as well as below."""
    style = STYLE_BY_KEY.get(spec.style, STYLES[0])
    upper = max(1, int(spec.voices) - (1 if spec.bass else 0))
    if melody_median < LOW_MELODY and style.melody_from_top == 0:
        return min(upper - 1, max(1, upper // 2))
    return min(style.melody_from_top, upper - 1)


def _role_for(centre: float, bass: bool) -> PartRole:
    if bass:
        return PartRole.BASS
    for role, (lo, hi) in ((PartRole.SOPRANO, (60, 81)), (PartRole.ALTO, (55, 74)), (PartRole.TENOR, (48, 69)),
                           (PartRole.BARITONE, (45, 64))):
        if centre >= (lo + hi) / 2 - 3:
            return role
    return PartRole.BASS


def plan_voices(spec: Spec, melody_lo: int, melody_hi: int) -> list[VoicePlan]:
    """The voices top to bottom, with ranges placed around the melody as it was sung.

    The singer's own take is the melody, so everything is written around where it actually sits: a voice
    above it may go up to a 6th above the melody's top, a voice below down to a 5th under its bottom, and
    the bass sits an octave or more below. Every range stays inside what people sing (:data:`HUMAN`)."""
    style = STYLE_BY_KEY.get(spec.style, STYLES[0])
    n = max(3, min(6, int(spec.voices)))
    bass = bool(spec.bass)
    m_index = max(0, min(int(spec.melody_from_top), n - (2 if bass else 1)))
    above = m_index
    below = n - 1 - m_index - (1 if bass else 0)
    plans: list[VoicePlan] = []
    names = list(style.names)
    for j in range(above, 0, -1):                 # top first
        # above the melody: from a 3rd over its lowest note to a 6th (and more, further up) over its highest
        lo = max(HUMAN[0], melody_lo + 3 + 2 * (j - 1))
        hi = min(HUMAN[1], melody_hi + 5 + 3 * j)
        # At least 10 semitones wide, but never above what people sing: a high
        # melody widens the range downwards instead.
        hi = min(HUMAN[1], max(hi, lo + 10))
        lo = max(HUMAN[0], min(lo, hi - 10))
        plans.append(VoicePlan("", PartRole.HARMONY, lo, hi, above=True))
    plans.append(VoicePlan("Melody", PartRole.LEAD, melody_lo, melody_hi, melody=True))
    for j in range(1, below + 1):
        hi = max(HUMAN[0] + 10, melody_hi - 2 - 2 * (j - 1))
        lo = max(HUMAN[0], melody_lo - 5 - 3 * j)
        hi = min(HUMAN[1], max(hi, lo + 10))
        lo = max(HUMAN[0], min(lo, hi - 10))
        plans.append(VoicePlan("", PartRole.HARMONY, lo, hi))
    if bass:
        # under everything: its top a 4th below the tune's lowest note (and no higher than C4), its range an
        # octave and a 6th down from there. A bass allowed up to the tune's bottom shared one band with the
        # harmony voices and climbed over them (the audit: above another voice 30 % of the time in pop).
        hi = max(HUMAN[0] + 12, min(melody_lo - 5, melody_hi - 9, 60))
        lo = max(HUMAN[0], hi - 21)
        plans.append(VoicePlan("Bass", PartRole.BASS, lo, hi, bass=True))
    # names: the style's own, by position (its usual layout); a melody moved elsewhere is "Melody"
    upper = list(names[:-1]) if bass and len(names) > 1 else list(names)
    melody_named = bool(upper) and upper[min(style.melody_from_top, len(upper) - 1)] in ("Lead", "Melody")
    pool = [x for j, x in enumerate(upper) if j != style.melody_from_top]
    k = 0
    for i, p in enumerate(plans):
        if p.melody:
            p.name = names[i] if i == style.melody_from_top and i < len(upper) else "Melody"
        elif p.bass:
            p.name = names[-1] if names else "Bass"
        else:
            k += 1
            if melody_named:          # "Lead"/"Melody" + harmony names: the harmony names in order
                p.name = pool[k - 1] if k - 1 < len(pool) else f"Harmony {k}"
            else:                     # register names (Soprano, Alto...): by position
                p.name = upper[i] if i < len(upper) else f"Harmony {k}"
            p.role = _role_for((p.lo + p.hi) / 2, False)
    seen: dict[str, int] = {}
    for p in plans:                                # no two tracks with one name
        if p.name in seen:
            seen[p.name] += 1
            p.name = f"{p.name} {seen[p.name]}"
        else:
            seen[p.name] = 1
    return plans


# ============================================================================ the melody
def scale_of(root: int, mode: str) -> set[int]:
    return {(root + d) % 12 for d in (MINOR if str(mode).startswith("min") else MAJOR)}


def snap_pitch(sung: float, root: int, mode: str) -> int:
    """The scale tone nearest to the pitch actually sung (fractional semitones)."""
    scale = scale_of(root, mode)
    cands = [k for k in range(int(np.floor(sung)) - 2, int(np.ceil(sung)) + 3) if k % 12 in scale]
    return int(min(cands, key=lambda k: (abs(k - sung), k)))


def melody_notes(result: dict, tempo_map, offset_beat: float = 0.0, snap: bool = True,
                 root: int | None = None, mode: str | None = None, grid: float | None = None) -> list[Note]:
    """The engine's notes (seconds into the take) -> Notes in beats on the song's grid.

    ``offset_beat`` is where the take starts in the song. With ``snap`` each note goes to the scale
    tone nearest to what was sung (the key found, unless ``root``/``mode`` say otherwise); a note sung
    in tune is unchanged. Neighbours that end up on one pitch with no gap stay separate notes (each
    was a syllable). ``grid`` (beats) is what starts and ends snap to: the song's quantize grid for a take
    that was quantized, else a twelfth of a beat (sixteenths and triplets both land)."""
    step = float(grid) if grid and grid > 0 else GRID
    root = int(result.get("key_root", 0)) if root is None else int(root)
    mode = str(result.get("key_mode", "major")) if mode is None else str(mode)
    start_s = tempo_map.beat_to_time(offset_beat)
    out: list[Note] = []
    for row in result.get("notes", []):
        s, e, p = float(row[0]), float(row[1]), int(row[2])
        amp = float(row[3]) if len(row) > 3 else 0.7
        sung = float(row[4]) if len(row) > 4 else float(p)
        if snap:
            p = snap_pitch(sung, root, mode)
        a = _snap(tempo_map.time_to_beat(start_s + s), step)
        b = _snap(tempo_map.time_to_beat(start_s + e), step)
        if b - a < step:
            b = a + step
        out.append(Note(a, b, p, int(np.clip(40 + 87 * amp, 1, 127))))
    out.sort(key=lambda n: n.start_beat)
    for x, y in zip(out, out[1:]):                 # one line: a note ends where the next starts
        if x.end_beat > y.start_beat:
            x.end_beat = max(x.start_beat + step, y.start_beat)
    return [n for n in out if n.end_beat - n.start_beat >= step - 1e-9]


def heard_melody(renderer, project, clip) -> dict:
    """The take's notes as the pitch editor shows them and the song plays them: the notes the editor found
    (with its splits and joins), at the pitch they are corrected to (auto-tune and hand moves) and the time
    they are moved to (quantize and hand moves). Same shape as :func:`transcribe`'s result -- rows of
    (start s, end s, pitch, level 0-1, pitch heard) in seconds from where the clip starts in the song --
    so the song's own tempo, meter and grid place them (:func:`melody_notes`).

    Arranging a take that was already corrected used to send the *raw* recording to a second pitch
    tracker, which heard the singing before any correction or quantizing: other notes, other timing.
    This needs no AI engine and gives the editor's notes exactly."""
    from ..core.model import PitchMode, QuantizeMode
    from ..dsp import correct as co
    from ..dsp import quantize as qz

    an = renderer.analyse(clip)
    reference = renderer.reference_notes(clip)
    res = co.build_ratio_curve(an, renderer._correction_for(clip), reference, clip.note_edits)
    tmap = None
    if (clip.quantize.enabled and clip.quantize.mode is not QuantizeMode.OFF) or clip.has_time_edits():
        tmap = qz.build_time_map(an, clip.quantize, reference=reference, tempo_map=renderer.clip_tempo(clip),
                                 clip_start_beat=clip.start_beat, edits=clip.note_edits,
                                 align_anchors=clip.align_anchors, align_strength=clip.align_strength)
    warp = renderer.warp_points(clip)
    times, heard = np.asarray(res.times), np.asarray(res.corrected_midi, dtype=float)
    voiced = np.asarray(an.f0.voiced, dtype=bool) if np.size(an.f0.voiced) == times.size else np.ones(times.size, bool)
    level = np.asarray(an.level, dtype=float) if np.size(an.level) == times.size else None
    peak = float(np.max(level)) if level is not None and level.size and np.max(level) > 0 else 0.0
    rows = []
    for note in an.notes:
        edit = clip.note_edits.get(co.note_key_for(an, note))
        if edit is not None and getattr(edit, "mute", False):
            continue
        lo, hi = int(np.searchsorted(times, note.start)), int(np.searchsorted(times, note.end))
        if hi <= lo:
            continue
        frames = heard[lo:hi][voiced[lo:hi]] if voiced[lo:hi].any() else heard[lo:hi]
        frames = frames[np.isfinite(frames)]
        if frames.size == 0:
            continue
        pitch = float(np.median(frames))
        a, b = float(note.start), float(note.end)
        if tmap is not None:
            a, b = float(tmap.to_output(a)), float(tmap.to_output(b))
        if warp is not None:                            # a take following the tempo: stretched onto the song
            a, b = float(np.interp(a, warp[0], warp[1])), float(np.interp(b, warp[0], warp[1]))
        if b - a < 0.01:
            continue
        amp = 0.7
        if peak > 0 and level[lo:hi].size:                  # linear RMS: loudness relative to the loudest note
            amp = float(np.clip(np.sqrt(np.max(level[lo:hi]) / peak), 0.1, 1.0))
        rows.append([round(a, 4), round(b, 4), int(round(pitch)), round(amp, 3), round(pitch, 3)])
    rows.sort(key=lambda r: r[0])
    # A blip under 90 ms is not a note anyone sang: a scoop into the next note, or the fading tail of
    # the one before (the analyser splits a note's last 60 ms off as its level drops into a breath). It
    # joins the touching neighbour nearer to it in pitch -- a tail joined to the next note made every
    # note after a breath start a sixth of a beat early.
    kept: list[list] = []
    for i, r in enumerate(rows):
        if r[1] - r[0] < 0.09:
            nxt = next((x for x in rows[i + 1:] if x[1] - x[0] >= 0.09), None)
            prev = kept[-1] if kept else None
            nxt_ok = nxt is not None and nxt[0] - r[1] < 0.05
            prev_ok = prev is not None and r[0] - prev[1] < 0.05
            if nxt_ok and prev_ok:
                nxt_ok = abs(r[4] - nxt[4]) < abs(r[4] - prev[4])
                prev_ok = not nxt_ok
            if nxt_ok:
                nxt[0] = r[0]
            elif prev_ok:
                prev[1] = r[1]
            continue
        kept.append(r)
    rows = kept
    out = {"source": "pitch editor", "notes": rows, "tempo_found": False}
    if rows:
        from .theory import grid as G

        root, mode, _r = G.detect_key([r[2] for r in rows], [r[1] - r[0] for r in rows], rows[-1][2])
        out.update(key_root=int(root), key_mode=str(mode), key=f"{root} {mode}",
                   lowest=min(r[2] for r in rows), highest=max(r[2] for r in rows))
    return out


def transcribe(audio: Path, out_dir: Path, bpm: float = 0.0, first_beat_s: float = 0.0,
               on_progress: Callable[[float, str], None] | None = None,
               cancel: threading.Event | None = None) -> dict:
    """Run ai/core/melody.py on one take (blocking: call from a worker thread)."""
    from ..core.from_recording import AI_DIR, EngineError, engine_python, not_installed_message, run_ai

    if not engine_python().exists():
        raise EngineError(not_installed_message())
    if not (AI_DIR / "models" / "rmvpe" / "rmvpe.pt").exists():
        raise EngineError(f"The pitch model is missing: {AI_DIR / 'models' / 'rmvpe' / 'rmvpe.pt'}")
    after = ["--bpm", f"{bpm:g}", "--first-beat", f"{first_beat_s:g}"] if bpm > 0 else []
    return run_ai("core.melody", audio, out_dir, on_progress, cancel, after=after).result


def _snap(x: float, step: float = GRID) -> float:
    return round(x / step) * step


# ============================================================================ what Claude is told
@dataclass
class Voice:
    """One voice of the arrangement: its plan and its notes (start, end, pitch, velocity, syllable)."""
    plan: VoicePlan
    notes: list[tuple[float, float, int, int, str]] = field(default_factory=list)
    locked: bool = False


@dataclass
class Arrangement:
    spec: Spec
    voices: list[Voice]
    why: str = ""
    problems: list[str] = field(default_factory=list)   # what the checks found and could not fix
    fixed: list[str] = field(default_factory=list)      # what the checks fixed
    asked: int = 0                                      # how many times Claude was asked

    def voice(self, name: str) -> Voice | None:
        return next((v for v in self.voices if v.plan.name == name), None)

    def harmony_voices(self) -> list[Voice]:
        return [v for v in self.voices if not v.plan.melody]


@dataclass
class Song:
    """What the arranger needs to know about the song (Qt- and project-free, so tests are simple)."""
    melody: list[Note]
    tempo_map: object
    key_root: int = 0
    key_mode: str = "major"
    sections: list[tuple[str, float, float]] = field(default_factory=list)   # name, start, end beat
    title: str = ""

    @property
    def start(self) -> float:
        bar = self.tempo_map.beat_to_bar(self.melody[0].start_beat)[0] if self.melody else 0
        return self.tempo_map.bar_to_beat(bar)

    @property
    def end(self) -> float:
        if not self.melody:
            return 0.0
        last = self.melody[-1].end_beat
        bar = self.tempo_map.beat_to_bar(max(0.0, last - 1e-6))[0]
        return self.tempo_map.bar_to_beat(bar + 1)

    def spans(self) -> list[tuple[str, float, float]]:
        """The sections inside the melody's bars (one "Whole song" span when there are none)."""
        lo, hi = self.start, self.end
        out = [(n, max(lo, a), min(hi, b)) for n, a, b in self.sections if b > lo and a < hi]
        return out or [("Whole song", lo, hi)]


def _pos(tm, beat: float) -> tuple[int, float]:
    bar, off = tm.beat_to_bar(beat)
    return bar + 1, round(off + 1, 3)


def repeat_limit(complexity: str) -> int:
    """How many bars in a row one rhythm may repeat (0 = no limit): Simple may loop, Medium 4, Rich 2."""
    return {"medium": 4, "rich": 2}.get(complexity, 0)


def bar_rhythms(tm, notes, lo: float, hi: float) -> list[tuple]:
    """Each bar's rhythm, as its notes' (onset, length) in grid steps from the bar line; () for a silent bar."""
    first, last = tm.beat_to_bar(lo)[0], tm.beat_to_bar(max(lo, hi - 1e-6))[0]
    out = []
    for bar in range(first, last + 1):
        a, b = tm.bar_to_beat(bar), tm.bar_to_beat(bar + 1)
        out.append(tuple((round((s - a) / GRID), round((min(e, b) - s) / GRID))
                         for s, e, *_ in notes if a - 1e-6 <= s < b - 1e-6))
    return out


def longest_repeat(rhythms: list[tuple]) -> tuple[int, int]:
    """(longest run of consecutive bars with one and the same non-empty rhythm, the bar index it starts at)."""
    best, start, run, at = 0, 0, 0, 0
    for i, r in enumerate(rhythms):
        if r and i and r == rhythms[i - 1]:
            run += 1
        else:
            run, at = (1, i) if r else (0, i)
        if run > best:
            best, start = run, at
    return best, start


def movement(song: Song, style: Style, spec: Spec, plan: VoicePlan, notes, lo: float, hi: float) -> list[str]:
    """What makes a line static, as problems: a backing rhythm (rhythmic styles) or a bass rhythm repeated for
    more bars than the complexity allows, and a bass that stays on too few pitches."""
    limit = repeat_limit(spec.complexity)
    if not limit or not notes or (not plan.bass and not style.rhythmic) or (plan.bass and style.homophonic):
        return []
    tm = song.tempo_map
    problems = []
    rhythms = bar_rhythms(tm, notes, lo, hi)
    run, at = longest_repeat(rhythms)
    if run > limit:
        first = tm.beat_to_bar(lo)[0] + at + 1
        problems.append(f"{plan.name}: static -- the same one-bar rhythm {run} bars running (bars {first}-"
                        f"{first + run - 1}); vary it at least every {limit} bars")
    if plan.bass and len(rhythms) >= 4:
        need = min(4, max(2, len(rhythms) // 2))
        pcs = len({n[2] for n in notes})
        if pcs < need:
            problems.append(f"{plan.name}: static -- only {pcs} different pitch(es) in {len(rhythms)} bars; let "
                            "the bass move (fifths, octaves, passing and approach notes)")
    return problems


# ============================================================================ reading the answer
def _json_object(text: str) -> dict:
    """The JSON object in an answer: the whole text, a ```json fence, or the outermost {...}."""
    text = (text or "").strip()
    for candidate in (text, *re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        try:
            data = json.loads(text[a:b + 1])
            if isinstance(data, dict):
                return data
        except ValueError:
            pass
    raise ArrangeError("Claude's answer was not the JSON the app asked for.")


# ============================================================================ checking
def _sounding(notes, beat: float):
    for s, e, p, *_ in notes:
        if s - 1e-6 <= beat < e - 1e-6:
            return p
    return None


def strong_beats(song: Song, lo: float, hi: float) -> list[float]:
    """The melody's note onsets that fall on a beat (where harmony is heard against it)."""
    return [n.start_beat for n in song.melody
            if lo - 1e-6 <= n.start_beat < hi and abs(n.start_beat - round(n.start_beat)) < 1e-6]


DISSONANT = {1, 2, 6, 10, 11}        # 2nds, tritone, 7ths (the 4th counts as consonant between upper voices)


@dataclass
class CheckResult:
    notes: list
    fixed: list[str]
    problems: list[str]
    dissonance: float = 0.0


def check_voice(song: Song, style: Style, plan: VoicePlan, notes: list, lo: float, hi: float,
                spec: Spec | None = None) -> CheckResult:
    """The five checks on one voice, fixing what code can fix:

    1. one note at a time (overlaps trimmed; same onset: the first kept);
    2. inside the role's range (moved by an octave; dropped when an octave cannot place it);
    3. no leap bigger than the style allows (the bass: an octave), an octave move tried first;
    4. consonant with the melody on its strong beats (measured; too much is a problem, not fixed);
    5. inside the bars asked for and the song; a note crossing a section boundary is cut at it.

    Then, measured rather than fixed: a voice planned above the melody that sits under it, and (given
    ``spec``, at Medium or Rich) a static line -- see :func:`movement`."""
    fixed: list[str] = []
    problems: list[str] = []
    bounds = sorted({b for _n, a, b in song.spans()} | {a for _n, a, b in song.spans()})
    # 5. bars and sections
    kept, outside, cut = [], 0, 0
    for s, e, p, v, syl in sorted(notes):
        if s < lo - 1e-6 or s >= hi - 1e-6:
            outside += 1
            continue
        e = min(e, hi)
        nxt = next((b for b in bounds if s + 1e-6 < b < e - 1e-6), None)
        if nxt is not None:
            e = nxt
            cut += 1
        kept.append((s, e, p, v, syl))
    if outside:
        fixed.append(f"{outside} note(s) outside the bars asked for removed")
    if cut:
        fixed.append(f"{cut} note(s) cut at a section boundary")
    # 1. monophonic
    line: list = []
    overlaps = 0
    for s, e, p, v, syl in kept:
        if line and s < line[-1][1] - 1e-9:
            overlaps += 1
            ps, pe, pp, pv, psyl = line[-1]
            if s - ps < GRID - 1e-9:
                continue
            line[-1] = (ps, s, pp, pv, psyl)
        if e - s >= GRID - 1e-9:
            line.append((s, e, p, v, syl))
    if overlaps:
        fixed.append(f"{overlaps} overlapping note(s) made one line")
    # 2. range
    moved = dropped = 0
    ranged = []
    for s, e, p, v, syl in line:
        q = p
        while q < plan.lo and q + 12 <= plan.hi:
            q += 12
        while q > plan.hi and q - 12 >= plan.lo:
            q -= 12
        if q < plan.lo - 1 or q > plan.hi + 1:
            dropped += 1
            continue
        moved += q != p
        ranged.append((s, e, q, v, syl))
    if moved:
        fixed.append(f"{moved} note(s) moved an octave into the range")
    if dropped:
        problems.append(f"{dropped} note(s) out of the {plan.name}'s range ({name_of(plan.lo, False)}-"
                        f"{name_of(plan.hi, False)}) and could not be moved there")
    # 3. leaps
    limit = 12 if plan.bass else style.max_leap
    big = 0
    for i in range(1, len(ranged)):
        s, e, p, v, syl = ranged[i]
        prev = ranged[i - 1][2]
        if abs(p - prev) <= limit:
            continue
        alt = p - 12 if p > prev else p + 12
        if abs(alt - prev) <= limit and plan.lo <= alt <= plan.hi:
            ranged[i] = (s, e, alt, v, syl)
            fixed.append(f"a leap at bar {_pos(song.tempo_map, s)[0]} made smaller by an octave")
            continue
        if ranged[i][0] - ranged[i - 1][1] > 1.0:   # after a rest a leap is a new phrase
            continue
        big += 1
    if big:
        problems.append(f"{plan.name}: {big} leap(s) bigger than {limit} semitones")
    # 4. against the melody
    beats = strong_beats(song, lo, hi)
    clash = heard = 0
    for b in beats:
        mp = _sounding([(n.start_beat, n.end_beat, n.pitch) for n in song.melody], b)
        hp = _sounding(ranged, b)
        if mp is None or hp is None:
            continue
        heard += 1
        clash += abs(mp - hp) % 12 in DISSONANT
    rate = clash / heard if heard else 0.0
    if heard >= 4 and clash > max(1.0, style.dissonance * heard):   # one passing clash is always allowed
        problems.append(f"{plan.name}: dissonant with the melody on {rate:.0%} of its strong beats "
                        f"(the style allows about {style.dissonance:.0%})")
    if plan.above and style.above:
        under = heard_a = 0
        for b in beats:
            mp = _sounding([(n.start_beat, n.end_beat, n.pitch) for n in song.melody], b)
            hp = _sounding(ranged, b)
            if mp is None or hp is None:
                continue
            heard_a += 1
            under += hp < mp
        if heard_a >= 4 and under > 0.25 * heard_a:
            problems.append(f"{plan.name}: below the melody on {under / heard_a:.0%} of its strong beats -- it "
                            "should sit above the tune")
    if beats and not ranged:
        problems.append(f"{plan.name}: no notes")
    if spec is not None:
        problems += movement(song, style, spec, plan, ranged, lo, hi)
    return CheckResult(ranged, fixed, problems, rate)


def fill_syllables(song: Song, notes: list) -> list:
    """'=' (sing the melody's word) -> the melody's syllable at that note's start ('oo' if it has none)."""
    out = []
    for s, e, p, v, syl in notes:
        if syl == "=":
            m = next((n for n in song.melody if n.start_beat - 1e-6 <= s < n.end_beat), None)
            syl = (m.lyric if m is not None and m.lyric else "oo")
        out.append((s, e, p, v, syl or "oo"))
    return out


def check(song: Song, arr: Arrangement, lo: float | None = None, hi: float | None = None) -> Arrangement:
    """Run :func:`check_voice` on every harmony voice that is not locked; problems and fixes are noted."""
    style = STYLE_BY_KEY.get(arr.spec.style, STYLES[0])
    lo = song.start if lo is None else lo
    hi = song.end if hi is None else hi
    arr.fixed, arr.problems = [], [p for p in arr.problems if "unknown voice" in p or "unreadable" in p]
    for v in arr.harmony_voices():
        if v.locked:
            continue
        inside = [n for n in v.notes if lo - 1e-6 <= n[0] < hi - 1e-6]
        outside = [n for n in v.notes if not (lo - 1e-6 <= n[0] < hi - 1e-6)]
        r = check_voice(song, style, v.plan, inside, lo, hi, arr.spec)
        v.notes = sorted(outside + fill_syllables(song, r.notes))
        arr.fixed += [f"{v.plan.name}: {f}" for f in r.fixed]
        arr.problems += r.problems
    return arr


# ============================================================================ into the song
def song_from_project(project, melody_part) -> Song:
    tm = project.score.tempo_map
    secs = [(s.name, s.start_beat, s.end_beat) for s in project.ordered_sections()]
    notes = sorted(melody_part.notes, key=lambda n: n.start_beat)
    return Song(notes, tm, project.score.key_root, project.score.key_mode, secs, project.name)


def song_has_tempo(project, track_id: str = "") -> bool:
    """Whether the song already has music of its own (so its tempo stays): written notes in another
    part, or audio on another track."""
    if any(p.notes for p in project.score.parts
           if not any(t.part_id == p.id and t.id == track_id for t in project.tracks)):
        return True
    return any(c.track_id != track_id for c in project.clips)


def aligned_start(tempo_map, clip_start_beat: float, first_beat_s: float) -> float:
    """Where a take should start (beats) so its first detected beat lands on a beat of the grid: the
    take moves later by less than one beat."""
    t_clip = tempo_map.beat_to_time(clip_start_beat)
    beat = tempo_map.time_to_beat(t_clip + first_beat_s)
    target = float(np.ceil(beat - 1e-6))
    return tempo_map.time_to_beat(tempo_map.beat_to_time(target) - first_beat_s)


@dataclass
class Placement:
    """A sung melody placed on the song's grid: its notes, the tempo map that follows the singer, and where
    the take goes so the two line up (see :func:`place_on_grid`)."""
    notes: list[Note]
    tempo_map: object            # a TempoMap
    clip_start: float            # beats
    beats_per_bar: int
    bar_one: float               # beat where bar 1 starts (a pickup sits before it)


def place_on_grid(grid, qnotes, root: int, mode: str, snap: bool = True, clip_start_s: float = 0.0) -> Placement:
    """The song layout for a melody fitted by theory.grid: bar 1 on beat 0, then a tempo per beat that follows
    the singer, the meter and bar 1 found (or chosen), the notes on those beats and moved onto the key's scale
    (``snap``), and the take placed so its first beat lands on the grid's first beat."""
    from ..core.timebase import TempoEvent, TempoMap, TimeSignatureEvent

    compound = bool(getattr(grid, "compound", False))
    f = 1.5 if compound else 1.0                    # quarters per tracked beat (6/8: a dotted quarter)
    bpb = 3 if compound else int(grid.beats_per_bar)  # quarters per bar
    tempos = [(b * f, bpm * f) for b, bpm in grid.tempos()]
    bpm0 = tempos[0][1]
    # Bar 1 starts on beat 0 and nothing comes before it: the melody goes in so its downbeat lands on a
    # bar line (a pickup ends bar 1), a bar later if the take would otherwise start before the song.
    lead = float((-grid.downbeat * f) % bpb)
    t0 = float(grid.beats[0])
    while lead * 60.0 / bpm0 - t0 + clip_start_s < -1e-9:   # the take must not start before the song
        lead += bpb
    tm = TempoMap()
    tm.events = [TempoEvent(0.0, bpm0)] + [TempoEvent(lead + b, bpm) for b, bpm in tempos if b > 0]
    tm.signatures = [TimeSignatureEvent(0, 6, 8) if compound else TimeSignatureEvent(0, bpb, 4)]
    tm.bar_origin_beat = 0.0
    clip_start = (lead * 60.0 / bpm0 - t0 + clip_start_s) * bpm0 / 60.0
    out = []
    for n in qnotes:
        if n.end <= n.start:
            continue
        p = snap_pitch(n.sung, root, mode) if snap else int(n.pitch)
        out.append(Note(n.start * f + lead, n.end * f + lead, p, int(np.clip(40 + 87 * n.amp, 1, 127))))
    return Placement(out, tm, max(0.0, float(clip_start)), bpb, float(lead + grid.downbeat * f))


def set_melody(studio, track, notes: list[Note], key: tuple[int, str] | None = None,
               tempo: float | None = None, clip_id: str = "", clip_start: float | None = None,
               tempo_map=None) -> object:
    """The melody's notes on the take's own track (its part made, or its notes replaced), the key and --
    for a song with no music of its own yet -- the tempo found in the recording, with the take moved so
    its beats sit on the grid: one undo step."""
    from ..core.model import ScorePart

    project = studio.project
    with studio.session.group("arrange: melody notes", reason="score"):
        if tempo_map is not None:                     # the singer's own beats, meter and bar 1
            import copy

            studio.session.begin("arrange: melody notes")
            tm = project.score.tempo_map
            src = copy.deepcopy(tempo_map)
            tm.events, tm.signatures, tm.bar_origin_beat = src.events, src.signatures, src.bar_origin_beat
            studio.session.commit("song")
            if hasattr(studio, "refresh_click"):
                studio.refresh_click()
        elif tempo and tempo > 0:
            studio.set_tempo(float(tempo))
        if key is not None:
            studio.set_key(int(key[0]), str(key[1]))
        studio.session.begin("arrange: melody notes")
        clip = next((c for c in project.clips if c.id == clip_id), None)
        if clip is not None and clip_start is not None:
            clip.start_beat = max(0.0, float(clip_start))
        if clip is not None and tempo_map is not None:
            # The new tempo map is drawn from this take's own beats: the take must play exactly as sung.
            # Left following the tempo, it was stretched from its recorded 120 BPM onto the new map and
            # drifted off the notes found in it (Ben's "WARP" take, Dec 2026).
            clip.follow_tempo = False
            if hasattr(clip, "warp_markers"):
                clip.warp_markers = []
        part = project.score.part_by_id(track.part_id) if track.part_id else None
        if part is None:
            part = ScorePart(name=track.name, role=PartRole.LEAD, color=track.color)
            project.score.parts.append(part)
            track.part_id = part.id
        part.notes = [Note(n.start_beat, n.end_beat, n.pitch, n.velocity, n.lyric) for n in notes]
        project.settings.guide_tones_enabled = True
        studio.session.commit("score")
    studio.emit("score")
    studio.emit("project")
    studio.request_render("melody notes")
    return part


#: Simple vocal percussion grooves, one bar of 16 steps: (lane, step, velocity).
GROOVES = {
    "pop": [("kick", 0, 1.0), ("hat", 2, 0.5), ("snare", 4, 0.9), ("hat", 6, 0.5), ("kick", 8, 0.9),
            ("kick", 10, 0.7), ("snare", 12, 0.9), ("hat", 14, 0.5)],
    "swing": [("kick", 0, 0.8), ("hat", 4, 0.6), ("hat", 7, 0.4), ("hat", 8, 0.6), ("hat", 12, 0.6),
              ("hat", 15, 0.4), ("snare", 4, 0.5), ("snare", 12, 0.5)],
    "halftime": [("kick", 0, 1.0), ("hat", 4, 0.5), ("snare", 8, 1.0), ("hat", 12, 0.5), ("kick", 14, 0.6)],
    "shuffle": [("kick", 0, 0.9), ("hat", 3, 0.4), ("snare", 4, 0.8), ("hat", 7, 0.4), ("kick", 8, 0.9),
                ("hat", 11, 0.4), ("snare", 12, 0.8), ("hat", 15, 0.4)],
}


def groove_hits(groove, beats_per_bar: float) -> list[tuple[float, str, float]]:
    """One bar of a groove as (beat, lane, velocity). Steps are sixteenths (a quarter
    of a beat) whatever the meter: scaling the 16 steps to fit a 3/4 or 6/8 bar put
    the backbeat between beats, so a shorter bar simply drops the steps past its end
    (and a longer one starts the groove again)."""
    out = []
    for start in np.arange(0.0, max(0.0, beats_per_bar) - 1e-9, 4.0):
        out += [(float(start) + step * 0.25, lane, vel) for lane, step, vel in groove
                if start + step * 0.25 < beats_per_bar - 1e-9]
    return out


def unique_track_name(project, base: str) -> str:
    """``base``, or "<base> (arranged)", "<base> (arranged 2)"... -- never the name of a track already there."""
    taken = {t.name.strip().lower() for t in project.tracks}
    if base.strip().lower() not in taken:
        return base
    for k in range(1, 100):
        name = f"{base} (arranged)" if k == 1 else f"{base} (arranged {k})"
        if name.lower() not in taken:
            return name
    return f"{base} (arranged {len(taken)})"


_ROLE_WORDS = {PartRole.SOPRANO: "soprano", PartRole.ALTO: "alto", PartRole.TENOR: "tenor",
               PartRole.BARITONE: "baritone", PartRole.BASS: "bass"}


def existing_matches(project, arr: Arrangement, exclude: set[str]) -> dict[str, str]:
    """{voice name: id of a track already in the song for that voice} -- the same name first, else the same
    role (the song's Tenor for the arrangement's tenor line). The melody's track and ``exclude`` (tracks the
    wizard made) never count; each track matches one voice at most."""
    tracks = [t for t in project.tracks if t.id not in exclude and t.part_id
              and getattr(t, "kind", "voice") != "instrument"]
    out: dict[str, str] = {}
    used: set[str] = set()
    voices = arr.harmony_voices()
    for v in voices:
        t = next((t for t in tracks if t.id not in used and t.name.strip().lower() == v.plan.name.strip().lower()),
                 None)
        if t is not None:
            out[v.plan.name] = t.id
            used.add(t.id)
    for v in voices:
        if v.plan.name in out:
            continue
        word = _ROLE_WORDS.get(v.plan.role) if not v.plan.bass else "bass"
        if word is None:
            continue
        t = next((t for t in tracks if t.id not in used and (t.role == (PartRole.BASS if v.plan.bass else v.plan.role)
                                                            or word in t.name.lower())), None)
        if t is not None:
            out[v.plan.name] = t.id
            used.add(t.id)
    return out


def apply_arrangement(studio, arr: Arrangement, song: Song, replace: dict[str, str] | None = None,
                      melody_label: str = "") -> list[str]:
    """Each harmony voice on its own vocal track with its notes (and syllables), plus a vocal percussion
    groove if asked: one undo step. A voice in ``replace`` ({voice name: track id}) is written into that
    existing track's part instead (its recordings are left alone); the others get new tracks, named so they
    never repeat a track already in the song. Returns the *new* tracks' ids, top voice first."""
    from ..core.model import DrumHit

    project = studio.project
    made: list[str] = []
    replace = replace or {}
    # ``melody_label``: the song was rewritten into a feel (theory/feel.py), so the melody's own notes changed:
    # it goes on a new track too ("Lead (Swing)"), to be sung like the rest; the original take is left alone
    voices = [v for v in arr.voices if not v.plan.melody or melody_label]
    with studio.session.group("arrange: harmony tracks", reason="tracks"):
        for v in voices:
            if v.plan.melody:
                track = studio.add_track(unique_track_name(project, f"{v.plan.name} ({melody_label})"), v.plan.role)
                studio.session.begin("arrange: harmony tracks")
                project.score.part_by_id(track.part_id).notes = [Note(s, e, p, vel, syl)
                                                                 for s, e, p, vel, syl in v.notes]
                studio.session.commit("score")
                made.append(track.id)
                continue
            target = project.track_by_id(replace.get(v.plan.name, "")) if v.plan.name in replace else None
            if target is not None and target.part_id:
                studio.session.begin("arrange: harmony tracks")
                part = project.score.part_by_id(target.part_id)
                part.notes = [Note(s, e, p, vel, syl) for s, e, p, vel, syl in v.notes]
                studio.session.commit("score")
                continue
            track = studio.add_track(unique_track_name(project, v.plan.name), v.plan.role)
            studio.session.begin("arrange: harmony tracks")
            part = project.score.part_by_id(track.part_id)
            part.notes = [Note(s, e, p, vel, syl) for s, e, p, vel, syl in v.notes]
            studio.session.commit("score")
            made.append(track.id)
        style = STYLE_BY_KEY.get(arr.spec.style, STYLES[0])
        if arr.spec.perc:
            # The feel the user chose first (every style with percussion has a
            # groove of its own, so Half-time was never heard), then the style's.
            feel = arr.spec.feel or ""
            if feel.startswith("Swing") or feel.startswith("Shuffle"):
                name = "swing"
            elif "Half" in feel:
                name = "halftime"
            else:
                name = style.groove or "pop"
            groove = GROOVES.get(name, GROOVES["pop"])
            pattern = studio.create_pattern("Arrangement groove", 1)
            studio.session.begin("arrange: groove")
            bpb = pattern.beats_per_bar
            pattern.hits = [DrumHit(beat=b, lane=lane, velocity=vel) for b, lane, vel in groove_hits(groove, bpb)]
            studio.session.commit("patterns")
            beat = studio.add_beat_track(unique_track_name(project, "Vocal percussion"))
            studio.paint_pattern(beat.id, pattern.id, song.start, song.end - song.start)
            made.append(beat.id)
    studio.emit("project")
    studio.request_render("arrangement")
    return made


# ============================================================================ hearing it
def preview_audio(arr: Arrangement, tempo_map, sr: int = 44100, start: float = 0.0,
                  end: float | None = None) -> np.ndarray:
    """The arrangement with the guide synth (every voice, the melody included), mono float32."""
    from ..dsp.analysis import midi_to_hz
    from ..dsp.render import Renderer as _R

    notes = [(s, e, p) for v in arr.voices for s, e, p, *_ in v.notes]
    if not notes:
        return np.zeros(1, dtype=np.float32)
    end = max(e for _s, e, _p in notes) if end is None else end
    t0 = tempo_map.beat_to_time(start)
    total = int((tempo_map.beat_to_time(end) - t0 + 0.3) * sr)
    out = np.zeros(max(1, total), dtype=np.float32)
    for s, e, p in notes:
        if e <= start or s >= end:
            continue
        a = int((tempo_map.beat_to_time(max(s, start)) - t0) * sr)
        b = min(total, int((tempo_map.beat_to_time(min(e, end)) - t0) * sr))
        if b - a < 8:
            continue
        out[a:b] += _R._guide_note(float(midi_to_hz(int(p))), b - a, sr, 0, b - a)
    peak = float(np.max(np.abs(out))) or 1.0
    return (out * (0.6 / peak)).astype(np.float32)


def texture_summary(arr: Arrangement, song: Song) -> str:
    """One line per voice: notes, range, syllables -- what the wizard shows under the piano roll."""
    rows = []
    for v in arr.voices:
        if not v.notes:
            rows.append(f"{v.plan.name}: (silent)")
            continue
        ps = [n[2] for n in v.notes]
        syl = sorted({n[4] for n in v.notes if n[4]}, key=lambda s: -sum(1 for n in v.notes if n[4] == s))[:4]
        rows.append(f"{v.plan.name}: {len(v.notes)} notes, {name_of(min(ps), False)}-{name_of(max(ps), False)}"
                    + (f", sung on {', '.join(syl)}" if syl and not v.plan.melody else ""))
    return "\n".join(rows)


# ============================================================================ the voice
def voice_quality(sung_seconds: float, trained: bool = False) -> tuple[str, str]:
    """(level, what to expect) for a quick voice made from this much singing (the singer uses 15 s)."""
    if trained:
        return "best", ("A trained voice (made from a recording session): the most like you, across the range "
                        "you recorded.")
    s = float(sung_seconds)
    if s < 6:
        return "poor", (f"Only {s:.0f} s of singing: the voice will sound generic and may slur. Sing at least "
                        "10 seconds (the exercise below adds more).")
    if s < 10:
        return "fair", (f"{s:.0f} s of singing: usable, a recognisable but thin copy of your voice. 10-15 s "
                        "gives a fuller one.")
    return "good", (f"{min(s, 15.0):.0f} s of singing used (the singer takes up to 15 s): a good quick copy of "
                    "your voice, near the notes you sang. For a voice that sounds like you across your whole "
                    "range, record the training session (AI > Train an AI voice).")


def track_fit(pitches, voice_lo: int | None, voice_hi: int | None, voice_median: float | None) -> tuple[int, str]:
    """(octave to sing it in, what to expect) for one track against the range the voice was made from."""
    from ..core.ai_voice import fit_octave

    if not len(pitches) or voice_median is None:
        return 0, "unknown range: sung as written"
    k = fit_octave(pitches, voice_median)
    lo, hi = min(pitches) + 12 * k, max(pitches) + 12 * k
    out = max(0, (voice_lo or lo) - lo, hi - (voice_hi or hi))
    if k:
        how = (f"sung an octave {'up' if k > 0 else 'down'} (nearer your voice) and moved back to the written "
               "pitch: it keeps your sound but can sound slightly processed")
    else:
        how = "sung where it is written"
    if out == 0:
        return k, how + "; inside the range you sang -- the most like you"
    if out <= 4:
        return k, how + f"; up to {out} semitone(s) past what you sang -- close to you"
    return k, how + f"; {out} semitones past what you sang -- expect a thinner, less like-you sound"


def exercise_notes(arr: Arrangement, voice_lo: int, voice_hi: int) -> list[int]:
    """A short "sing this range" exercise: a scale (whole steps) over the notes the new tracks need that
    the voice was not made from, an octave fold included -- empty when nothing is missing."""
    from ..core.ai_voice import fit_octave

    median = (voice_lo + voice_hi) / 2
    need: list[int] = []
    for v in arr.harmony_voices():
        ps = [n[2] for n in v.notes]
        if ps:
            k = fit_octave(ps, median)
            need += [p + 12 * k for p in ps]
    if not need:
        return []
    lo, hi = min(need), max(need)
    if lo >= voice_lo and hi <= voice_hi:
        return []
    lo, hi = min(lo, voice_lo), max(hi, voice_hi)
    return list(range(lo, hi + 1, 2))


def sing_tracks(studio, voice: str, track_ids: list[str], steps: int,
                on_progress: Callable[[float, str], None] | None = None,
                cancel: threading.Event | None = None,
                on_done: Callable[[str, object], None] | None = None,
                octaves: dict[str, int] | None = None) -> list:
    """Sing each track in ``voice``, one engine run per track, so a stop keeps the tracks already sung.
    Blocking: call from a worker thread. Returns the finished runs (apply them with :func:`apply_sung`)."""
    from ..core import ai_voice as AV

    project = studio.project
    info = AV.voice_info(voice)
    median = info.get("median_pitch")
    runs = []
    todo = [project.track_by_id(t) for t in track_ids]
    todo = [t for t in todo if t is not None and t.part_id]
    for k, track in enumerate(todo):
        if cancel is not None and cancel.is_set():
            break
        part = project.score.part_by_id(track.part_id)
        if part is None or not part.notes:
            continue
        octave = (octaves or {}).get(track.id)
        if octave is None:
            octave = AV.fit_octave([n.pitch for n in part.notes], median)
        job = AV.make_job(studio, voice, [{"part_id": part.id, "words": "lyrics", "octave": int(octave),
                                           "restore": bool(octave)}], steps)

        def prog(f, m, k=k, name=track.name):
            if on_progress:
                on_progress((k + float(f)) / len(todo), f"{name}: {m}")

        run = AV.sing(studio, job, prog, cancel)
        runs.append(run)
        if on_done:
            on_done(track.id, run)
    return runs


def apply_sung(studio, runs: list) -> list[str]:
    """Every finished track's singing as a take on its track: one undo step."""
    from ..core import ai_voice as AV

    placed: list[str] = []
    if not runs:
        return placed
    with studio.session.group("arrange: sung takes", reason="tracks"):
        for run in runs:
            placed += AV.apply_sung(studio, run)
    return placed
