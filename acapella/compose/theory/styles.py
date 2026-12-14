"""What each a cappella style means to the engine: chords it uses, how fast they change, how it voices them,
its rhythms and its syllables. Data only; the solvers are in chords.py, voicing.py and rhythm.py.

Chord labels are key-relative: "<semitones above the tonic>:<quality>", so "7:7" is V7 in any key and
"9:m" is vi. Qualities are those of :data:`chords.QUALITIES`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- vocabularies
_CLASSICAL_MAJOR = ["0:", "2:m", "4:m", "5:", "7:", "9:m", "11:dim", "7:7", "2:m7", "11:m7b5", "2:7", "4:7",
                    "9:7", "5:maj7", "0:maj7", "9:m7", "4:m7", "7:sus4", "5:m"]
_CLASSICAL_MINOR = ["0:m", "2:dim", "3:", "5:m", "7:", "8:", "10:", "11:dim", "7:7", "2:m7b5", "11:dim7",
                    "5:m7", "0:m7", "3:maj7", "8:maj7", "10:7", "0:7", "7:sus4", "5:"]
#: Bach's colour beyond the textbook set (choral only): secondary leading-tone chords (vii°/V, vii°/ii,
#: vii°/IV, vii°/vi), the minor v and bVII of modal cadences, and in minor the major II (V of V) and #vi°.
#: Together these are 8% of the beats in the held-out chorales, which the style could not reach before.
_CHORALE_EXTRA_MAJOR = ["6:dim7", "1:dim7", "4:dim", "8:dim7", "7:m", "10:", "11:m", "2:"]
_CHORALE_EXTRA_MINOR = ["7:m", "9:dim", "2:7", "6:dim7", "4:dim7", "2:m", "7:dim", "5:dim"]
_POP_MAJOR = ["0:", "0:add9", "0:sus2", "2:m7", "2:m", "4:m", "4:m7", "5:", "5:add9", "5:maj7", "7:", "7:sus4",
              "7:7", "9:m", "9:m7", "10:", "5:m", "0:maj7", "2:7"]
_POP_MINOR = ["0:m", "0:m7", "0:madd9", "3:", "3:add9", "5:m", "5:m7", "7:m", "7:", "7:sus4", "8:", "8:maj7",
              "10:", "10:sus2", "2:m7b5"]
_JAZZ_MAJOR = ["0:maj7", "0:6", "2:m7", "2:m9", "4:m7", "5:maj7", "5:6", "7:7", "7:9", "7:7sus4", "9:m7",
               "9:7", "2:7", "4:7", "11:m7b5", "1:7", "5:m6", "3:dim7", "0:7", "8:7"]
_JAZZ_MINOR = ["0:m7", "0:m6", "2:m7b5", "7:7", "7:7sus4", "3:maj7", "5:m7", "8:maj7", "10:7", "8:7", "1:7",
               "5:7", "11:dim7"]
_BARBER_MAJOR = ["0:", "0:7", "5:", "7:7", "2:7", "9:7", "4:7", "11:7", "5:6", "2:m", "9:m", "3:dim7", "6:dim7",
                 "1:7", "8:7", "0:6", "5:m6"]
_BARBER_MINOR = ["0:m", "0:m6", "5:m", "7:7", "2:7", "8:7", "3:", "10:7", "1:7", "11:dim7", "5:m6"]
_GOSPEL_MAJOR = ["0:", "0:maj7", "0:7", "5:", "5:maj7", "5:6", "5:m6", "7:7", "7:9", "7:sus4", "2:m7", "2:7",
                 "4:m7", "4:7", "9:m7", "9:7", "11:m7b5", "3:dim7", "6:dim7", "0:add9"]
_DOOWOP_MAJOR = ["0:", "0:6", "9:m", "9:m7", "5:", "5:6", "7:", "7:7", "2:m7", "2:7", "4:7", "0:7"]
_CONTEMP_MAJOR = ["0:add9", "0:sus2", "0:maj7", "0:maj9", "2:m7", "2:m9", "4:m7", "5:add9", "5:maj7", "5:maj9",
                  "7:sus4", "7:add9", "9:m7", "9:m9", "9:madd9", "10:add9", "3:add9", "8:maj7"]
_CONTEMP_MINOR = ["0:m9", "0:madd9", "0:m7", "3:maj7", "3:add9", "5:m9", "5:m7", "7:sus4", "7:m7", "8:maj9",
                  "8:add9", "10:add9", "10:sus2"]
_FOLK_MAJOR = ["0:", "0:sus2", "5:", "7:", "9:m", "2:m", "10:", "7:sus4", "0:5", "4:m"]
_FOLK_MINOR = ["0:m", "0:5", "3:", "5:m", "7:m", "10:", "8:", "5:", "2:m"]


@dataclass(frozen=True)
class StyleTheory:
    key: str
    vocab_major: tuple[str, ...]
    vocab_minor: tuple[str, ...]
    #: Chord changes per bar the style aims for (harmonic rhythm), and where they may fall.
    changes_per_bar: float = 1.0
    #: Weight of the Bach transition table against the style's own prior (0..1).
    bach_weight: float = 0.3
    #: Extra log-weight for transitions the style loves: {(from, to): bonus}.
    favourites: tuple[tuple[str, str, float], ...] = ()
    #: Pitch classes (semitones above the chord root) the melody may hold over a chord without clashing:
    #: 9ths, 11ths, 13ths -- tensions the style hears as colour.
    tensions: tuple[int, ...] = ()
    # voicing
    voicing: str = "close"      # "satb" (open/close, doubling rules), "close", "barbershop", "drop2", "cluster", "open"
    parallels: float = 40.0     # cost of a parallel 5th/8ve between any two voices (pop tolerates them)
    max_leap: int = 7           # inner voices
    spacing: int = 12           # largest gap between neighbouring upper voices
    bass_moves: str = "roots"   # "roots", "roots_fifths", "walking", "pedal"
    homophonic: bool = True     # voices move with the melody's syllables (else: pads and a bass groove)
    # rhythm (pads and bass; ignored by homophonic voices)
    pad_templates: tuple[str, ...] = ("whole",)
    bass_templates: tuple[str, ...] = ("whole",)
    syllables: dict = field(default_factory=dict)
    #: How much this style's voices want to move by step (x the voicing's movement cost).
    stepwise: float = 1.0


POP_FAVOURITES = (("0:", "7:", 0.8), ("7:", "9:m", 0.9), ("9:m", "5:", 1.0), ("5:", "0:", 0.8),
                  ("0:", "5:", 0.7), ("5:", "7:", 0.6), ("2:m7", "7:", 0.6), ("0:", "9:m", 0.5),
                  ("9:m", "2:m7", 0.4), ("10:", "5:", 0.5), ("5:", "5:m", 0.4), ("5:m", "0:", 0.6),
                  ("7:sus4", "7:", 0.8), ("4:m", "5:", 0.5), ("0:m", "8:", 0.8), ("8:", "3:", 0.8),
                  ("3:", "10:", 0.8), ("10:", "0:m", 0.7))
JAZZ_FAVOURITES = (("2:m7", "7:7", 1.4), ("7:7", "0:maj7", 1.3), ("9:m7", "2:m7", 1.0), ("9:7", "2:m7", 1.1),
                   ("4:m7", "9:7", 0.8), ("1:7", "0:maj7", 1.0), ("2:7", "7:7", 1.0), ("11:m7b5", "4:7", 1.0),
                   ("4:7", "9:m7", 1.0), ("0:maj7", "9:7", 0.6), ("5:maj7", "5:m6", 0.6),
                   ("2:m7b5", "7:7", 1.4), ("7:7", "0:m7", 1.2), ("8:7", "7:7", 0.8))
BARBER_FAVOURITES = (("4:7", "9:7", 1.2), ("9:7", "2:7", 1.3), ("2:7", "7:7", 1.4), ("7:7", "0:", 1.4),
                     ("0:", "0:7", 0.8), ("0:7", "5:", 1.2), ("5:", "5:m6", 0.7), ("5:m6", "0:", 0.9),
                     ("11:7", "4:7", 1.0), ("3:dim7", "2:m", 0.6), ("8:7", "7:7", 0.8), ("1:7", "0:", 0.7))
GOSPEL_FAVOURITES = (("0:", "0:7", 0.9), ("0:7", "5:", 1.0), ("5:", "5:m6", 0.8), ("5:m6", "0:", 1.0),
                     ("2:m7", "7:7", 1.0), ("7:7", "0:", 1.0), ("4:7", "9:m7", 0.8), ("9:m7", "2:m7", 0.8),
                     ("6:dim7", "0:", 0.6), ("5:", "6:dim7", 0.6), ("9:7", "2:m7", 0.8))
DOOWOP_FAVOURITES = (("0:", "9:m", 1.5), ("9:m", "5:", 1.5), ("5:", "7:", 1.3), ("7:", "0:", 1.0),
                     ("7:7", "0:", 1.0), ("9:m", "2:m7", 0.8), ("2:m7", "7:7", 1.2), ("5:", "7:7", 1.0))
FOLK_FAVOURITES = (("0:", "10:", 0.8), ("10:", "0:", 0.8), ("0:", "5:", 0.7), ("5:", "0:", 0.7),
                   ("7:", "0:", 0.6), ("0:m", "10:", 0.8), ("10:", "0:m", 0.8), ("0:m", "3:", 0.6))

#: Pad rhythms, as onsets and lengths in beats over one bar of 4 (scaled to 3 for 3/4 where marked).
PAD_RHYTHMS = {
    "whole": {4: [(0, 4)], 3: [(0, 3)], "6/8": [(0, 3)]},
    "halves": {4: [(0, 2), (2, 2)], 3: [(0, 2), (2, 1)], "6/8": [(0, 1.5), (1.5, 1.5)]},
    "three_three_two": {4: [(0, 1.5), (1.5, 1.5), (3, 1)], 3: [(0, 1.5), (1.5, 1.5)], "6/8": [(0, 1), (1, 0.5), (1.5, 1), (2.5, 0.5)]},
    "push": {4: [(0, 2.5), (2.5, 1.5)], 3: [(0, 1), (1.5, 1.5)], "6/8": [(0, 1.5), (1.5, 1.5)]},
    "pulse": {4: [(0, 1), (1, 1), (2, 1), (3, 1)], 3: [(0, 1), (1, 1), (2, 1)], "6/8": [(0, 1), (1, 0.5), (1.5, 1), (2.5, 0.5)]},
    "offbeat": {4: [(0.5, 1), (1.5, 1), (2.5, 1), (3.5, 0.5)], 3: [(0.5, 1), (1.5, 1), (2.5, 0.5)], "6/8": [(0.5, 1), (2, 1)]},
    "syncopated": {4: [(0, 0.75), (0.75, 0.75), (1.5, 1), (3, 1)], 3: [(0, 0.75), (0.75, 1.25), (2, 1)], "6/8": [(0, 1), (1, 2)]},
    "hold_push": {4: [(0, 3.5), (3.5, 0.5)], 3: [(0, 2.5), (2.5, 0.5)], "6/8": [(0, 2.5), (2.5, 0.5)]},
    "waltz": {4: [(0, 1), (1, 1), (2, 2)], 3: [(1, 1), (2, 1)], "6/8": [(0, 1.5), (1.5, 1.5)]},
    "charleston": {4: [(0, 1.5), (1.5, 2.5)], 3: [(0, 1.5), (1.5, 1.5)], "6/8": [(0, 1), (1, 2)]},
    # for the swung feels (theory/feel.py): eighths here are sung long-short once swung
    "comp": {4: [(0.5, 1), (2, 0.5), (3.5, 0.5)], 3: [(0.5, 1), (2, 1)]},
    "doo_wah": {4: [(0, 0.5), (0.5, 1), (2, 0.5), (2.5, 1)], 3: [(0, 0.5), (0.5, 1), (2, 1)]},
    # (in 4/4, for the waltz feel: re-timed into 3/4 these are beats 2 and 3 of each bar)
    "waltz_src": {4: [(0.5, 0.5), (1, 1), (2.5, 0.5), (3, 1)], 3: [(1, 1), (2, 1)]},
    "waltz_src2": {4: [(0.5, 0.5), (1, 1), (2, 2)], 3: [(1, 2)]},
    "shuffle": {4: [(0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 0.5), (2, 0.5), (2.5, 0.5), (3, 0.5), (3.5, 0.5)],
                3: [(0, 0.5), (0.5, 0.5), (1, 0.5), (1.5, 0.5), (2, 0.5), (2.5, 0.5)]},
}
#: Bass rhythms: onset, length and which chord member ("R" root, "5", "8" octave, "A" approach to the next).
BASS_RHYTHMS = {
    "whole": {4: [(0, 4, "R")], 3: [(0, 3, "R")], "6/8": [(0, 3, "R")]},
    "root_fifth": {4: [(0, 2, "R"), (2, 2, "5")], 3: [(0, 2, "R"), (2, 1, "5")], "6/8": [(0, 1.5, "R"), (1.5, 1.5, "5")]},
    "pop": {4: [(0, 1.5, "R"), (1.5, 1, "R"), (2.5, 1, "8"), (3.5, 0.5, "A")],
            3: [(0, 1.5, "R"), (1.5, 1, "5"), (2.5, 0.5, "A")], "6/8": [(0, 1, "R"), (1, 0.5, "5"), (1.5, 1, "8"), (2.5, 0.5, "A")]},
    "pop2": {4: [(0, 1.5, "R"), (1.5, 1.5, "5"), (3, 1, "A")], 3: [(0, 2, "R"), (2, 1, "A")], "6/8": [(0, 1.5, "R"), (1.5, 1, "5"), (2.5, 0.5, "A")]},
    "drive": {4: [(0, 0.5, "R"), (0.5, 0.5, "R"), (1.5, 0.5, "R"), (2, 1, "5"), (3, 0.5, "8"), (3.5, 0.5, "A")],
              3: [(0, 1, "R"), (1, 0.5, "5"), (1.5, 1, "8"), (2.5, 0.5, "A")], "6/8": [(0, 1, "R"), (1, 0.5, "R"), (1.5, 1, "5"), (2.5, 0.5, "A")]},
    "walking": {4: [(0, 1, "R"), (1, 1, "3"), (2, 1, "5"), (3, 1, "A")], 3: [(0, 1, "R"), (1, 1, "5"), (2, 1, "A")], "6/8": [(0, 1.5, "R"), (1.5, 1.5, "A")]},
    "two_feel": {4: [(0, 2, "R"), (2, 2, "5")], 3: [(0, 2, "R"), (2, 1, "5")], "6/8": [(0, 1.5, "R"), (1.5, 1.5, "5")]},
    "bom": {4: [(0, 1, "R"), (2, 1, "5")], 3: [(0, 1, "R"), (2, 1, "5")], "6/8": [(0, 1, "R"), (1.5, 1, "5")]},
    "waltz": {4: [(0, 2, "R"), (2, 2, "5")], 3: [(0, 1, "R"), (1, 2, "5")], "6/8": [(0, 1.5, "R"), (1.5, 1.5, "5")]},
    "waltz_src": {4: [(0, 0.5, "R"), (2, 0.5, "5")], 3: [(0, 1, "R")]},
    "shuffle_bass": {4: [(0, 1.5, "R"), (1.5, 0.5, "R"), (2, 1.5, "5"), (3.5, 0.5, "A")],
                     3: [(0, 1.5, "R"), (1.5, 0.5, "R"), (2, 1, "5")]},
}

_POP_SYL = {"pad_short": "dn", "pad_long": "oo", "pad_pulse": "jen", "bass": "dm", "bass_long": "bm"}
_OO_SYL = {"pad_short": "doo", "pad_long": "oo", "pad_pulse": "doo", "bass": "dm", "bass_long": "oo"}
_JAZZ_SYL = {"pad_short": "dat", "pad_long": "doo", "pad_pulse": "ba", "bass": "dm", "bass_long": "doo"}
_DOOWOP_SYL = {"pad_short": "doo", "pad_long": "ooh", "pad_pulse": "wah", "bass": "bom", "bass_long": "bom"}

THEORY: dict[str, StyleTheory] = {
    "pop": StyleTheory("pop", tuple(_POP_MAJOR), tuple(_POP_MINOR), 2.0, 0.15, POP_FAVOURITES, (2, 5, 9),
                       "close", 4.0, 9, 12, "roots_fifths", False,
                       ("three_three_two", "push", "syncopated", "hold_push", "offbeat", "whole"),
                       ("pop", "pop2", "drive", "root_fifth"), _POP_SYL),
    "collegiate": StyleTheory("collegiate", tuple(_POP_MAJOR), tuple(_POP_MINOR), 2.0, 0.25, POP_FAVOURITES,
                              (2, 9), "close", 8.0, 7, 12, "roots_fifths", False,
                              ("halves", "three_three_two", "pulse", "push", "whole"),
                              ("pop2", "root_fifth", "pop"), _OO_SYL),
    "barbershop": StyleTheory("barbershop", tuple(_BARBER_MAJOR), tuple(_BARBER_MINOR), 4.6, 0.25,
                              BARBER_FAVOURITES, (), "barbershop", 400.0, 7, 12, "roots_fifths", True),
    "jazz": StyleTheory("jazz", tuple(_JAZZ_MAJOR), tuple(_JAZZ_MINOR), 3.8, 0.15, JAZZ_FAVOURITES,
                        (2, 5, 9, 1, 3, 6, 8), "drop2", 6.0, 9, 12, "walking", True,
                        ("charleston", "halves", "push"), ("walking", "two_feel"), _JAZZ_SYL),
    "gospel": StyleTheory("gospel", tuple(_GOSPEL_MAJOR), tuple(_CLASSICAL_MINOR), 3.8, 0.3, GOSPEL_FAVOURITES,
                          (2, 9), "close", 12.0, 7, 12, "walking", True,
                          ("halves", "push", "whole"), ("walking", "root_fifth"), _OO_SYL),
    "doowop": StyleTheory("doowop", tuple(_DOOWOP_MAJOR), tuple(_CLASSICAL_MINOR), 2.6, 0.2, DOOWOP_FAVOURITES,
                          (9,), "close", 8.0, 7, 12, "roots_fifths", False,
                          ("pulse", "halves", "three_three_two", "whole"), ("bom", "root_fifth", "pop2"),
                          _DOOWOP_SYL),
    "choral": StyleTheory("choral", tuple(_CLASSICAL_MAJOR + _CHORALE_EXTRA_MAJOR),
                          tuple(_CLASSICAL_MINOR + _CHORALE_EXTRA_MINOR), 4.5, 0.9, (), (),
                          "satb", 400.0, 5, 12, "roots", True),
    "contemporary": StyleTheory("contemporary", tuple(_CONTEMP_MAJOR), tuple(_CONTEMP_MINOR), 1.4, 0.15, POP_FAVOURITES,
                                (2, 5, 9, 11), "cluster", 10.0, 5, 12, "roots", False,
                                ("whole", "hold_push", "halves"), ("whole", "two_feel"), _OO_SYL),
    "closeharmony": StyleTheory("closeharmony", tuple(_JAZZ_MAJOR[:12] + _POP_MAJOR[:6]),
                                tuple(_JAZZ_MINOR[:8] + _POP_MINOR[:5]), 1.8, 0.15, JAZZ_FAVOURITES + POP_FAVOURITES,
                                (2, 5, 9), "close", 6.0, 7, 10, "walking", False,
                                ("syncopated", "three_three_two", "offbeat", "push", "charleston"),
                                ("pop2", "walking", "drive"), _JAZZ_SYL),
    "madrigal": StyleTheory("madrigal", tuple(_CLASSICAL_MAJOR[:12]), tuple(_CLASSICAL_MINOR[:12]), 3.5, 0.8, (), (),
                            "satb", 400.0, 5, 12, "roots", True),
    # the bass moves (roots and fifths) by default; a drone is asked for ("drone" in the command box)
    "folk": StyleTheory("folk", tuple(_FOLK_MAJOR), tuple(_FOLK_MINOR), 1.2, 0.4, FOLK_FAVOURITES, (2,),
                        "open", 40.0, 7, 12, "roots_fifths", True),
    "carol": StyleTheory("carol", tuple(_CLASSICAL_MAJOR), tuple(_CLASSICAL_MINOR), 3.5, 0.85, (), (),
                         "satb", 400.0, 5, 12, "roots", True),
}


# gospel and jazz inner voices move by step through the colour chords
from dataclasses import replace as _replace  # noqa: E402

THEORY["gospel"] = _replace(THEORY["gospel"], stepwise=1.7)
THEORY["jazz"] = _replace(THEORY["jazz"], stepwise=1.4)


def theory_for(style_key: str) -> StyleTheory:
    return THEORY.get(style_key, THEORY["pop"])
