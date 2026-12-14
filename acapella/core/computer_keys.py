"""The computer keyboard as a MIDI keyboard (the layout most DAWs use).

    W E   T Y U   O P              black keys
   A S D F G H J K L ; '           white keys, C to F an octave up
   Z / X  octave down / up         C / V  velocity down / up

Pure bookkeeping: which key plays which pitch, what is held, the octave and the
velocity. The UI turns key presses into calls here and sends the notes on
(:meth:`Studio.keyboard_note`)."""
from __future__ import annotations

#: Semitones above the current octave's C, by key (as typed, upper case).
NOTE_KEYS = {
    "A": 0, "W": 1, "S": 2, "E": 3, "D": 4, "F": 5, "T": 6, "G": 7, "Y": 8, "H": 9,
    "U": 10, "J": 11, "K": 12, "O": 13, "L": 14, "P": 15, ";": 16, "'": 17,
}
OCTAVE_DOWN, OCTAVE_UP = "Z", "X"
VELOCITY_DOWN, VELOCITY_UP = "C", "V"
CONTROL_KEYS = (OCTAVE_DOWN, OCTAVE_UP, VELOCITY_DOWN, VELOCITY_UP)
#: Every key the keyboard takes over while it is on.
ALL_KEYS = frozenset(NOTE_KEYS) | frozenset(CONTROL_KEYS)

VELOCITIES = (20, 40, 60, 80, 100, 127)
LOWEST_C, HIGHEST_C = 24, 96                # C1 .. C7


def note_name(pitch: int) -> str:
    names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return f"{names[pitch % 12]}{pitch // 12 - 1}"


class ComputerKeyboard:
    def __init__(self, base: int = 60, velocity: int = 100) -> None:
        self.base = base                     # the pitch A plays: middle C to start
        self.velocity = velocity
        self.held: dict[str, int] = {}       # key -> the pitch it started (an octave change keeps it)

    def press(self, key: str):
        """A key went down. ("on", pitch, velocity) | ("octave", base) | ("velocity", v) | None
        (None: already held, or not one of its keys)."""
        key = key.upper()
        if key in NOTE_KEYS:
            if key in self.held:
                return None
            pitch = self.base + NOTE_KEYS[key]
            if not 0 <= pitch <= 127:
                return None
            self.held[key] = pitch
            return ("on", pitch, self.velocity)
        if key in (OCTAVE_DOWN, OCTAVE_UP):
            step = -12 if key == OCTAVE_DOWN else 12
            self.base = max(LOWEST_C, min(HIGHEST_C, self.base + step))
            return ("octave", self.base)
        if key in (VELOCITY_DOWN, VELOCITY_UP):
            lower = [v for v in VELOCITIES if v < self.velocity]
            higher = [v for v in VELOCITIES if v > self.velocity]
            if key == VELOCITY_DOWN and lower:
                self.velocity = lower[-1]
            elif key == VELOCITY_UP and higher:
                self.velocity = higher[0]
            return ("velocity", self.velocity)
        return None

    def release(self, key: str) -> int | None:
        """A key came up: the pitch to stop, or None."""
        return self.held.pop(key.upper(), None)

    def release_all(self) -> list[int]:
        pitches = sorted(set(self.held.values()))
        self.held.clear()
        return pitches

    def describe(self) -> str:
        return f"octave {note_name(self.base)}, velocity {self.velocity}"
