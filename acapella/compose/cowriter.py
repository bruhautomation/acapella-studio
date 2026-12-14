"""Pitch names and the co-writer's first request shapes.

What is left of the first, Claude-written piano-roll co-writer: the co-writer panel now works from
the theory engine (compose/coassist.py, acapella/ui/cowriter_panel.py), and its prompt, answer
checking and streaming were removed once nothing used them. What remains is used elsewhere:

* :func:`pitch_from_name` / :func:`name_of` -- "F#4" <-> MIDI 66, for the arranger and the
  arrange wizard;
* :class:`Request` / :class:`Option` -- the old request and idea shapes, still built by the
  developer script engine/cowriter_visual_check.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import harmony

NOTE_RE = re.compile(r"^\s*([A-Ga-g])\s*([#b♯♭]{0,2})\s*(-?\d)\s*$")


@dataclass
class Request:
    mode: str
    part_id: str
    start_beat: float
    end_beat: float
    brief: str = ""
    #: Extra direction for this request: "gospel", "more syncopated", "Pentatonix-ish"...
    style: str = ""
    #: 0 = safe and diatonic, 1 = bold (borrowed chords, chromatic approach, rhythmic surprise).
    adventure: float = 0.4
    options: int = 3
    #: The melody a harmony is written against.
    reference_part_id: str = ""
    cursor_beat: float | None = None


@dataclass
class Option:
    label: str
    why: str
    notes: list[tuple[float, float, int, int]]        # start, end, pitch, velocity
    warnings: list[str] = field(default_factory=list)


# ============================================================================ pitch spelling
def pitch_from_name(name: str) -> int | None:
    """"F#4" / "Bb3" / "C5" -> MIDI (C4 = 60). None for anything else."""
    m = NOTE_RE.match(str(name))
    if not m:
        return None
    letter, accidentals, octave = m.group(1).upper(), m.group(2), int(m.group(3))
    pc = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[letter]
    pc += accidentals.count("#") + accidentals.count("♯") - accidentals.count("b") - accidentals.count("♭")
    return (octave + 1) * 12 + pc


def name_of(pitch: int, flats: bool) -> str:
    return f"{harmony.pc_name(pitch, flats)}{pitch // 12 - 1}"
