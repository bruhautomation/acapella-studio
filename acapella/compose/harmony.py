"""Reading the harmony a song implies, so Claude can be told it in words.

The parts of an a cappella arrangement are single lines; the chords are what they
add up to. :func:`chord_map` weighs every sounding pitch class by how long it
sounds in each half bar (more on the beat, more in the bass) and names the chord
that best explains it. It is a summary for a co-writer, not an analysis to
publish: it is right about the common chords and says "?" rather than guess
wildly when the texture is thin.
"""
from __future__ import annotations

from dataclasses import dataclass

NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

#: quality -> (intervals that define it, symbol). Larger chords first among equals.
QUALITIES: list[tuple[str, tuple[int, ...]]] = [
    ("maj7", (0, 4, 7, 11)), ("7", (0, 4, 7, 10)), ("m7", (0, 3, 7, 10)),
    ("m7b5", (0, 3, 6, 10)), ("dim7", (0, 3, 6, 9)), ("mMaj7", (0, 3, 7, 11)),
    ("6", (0, 4, 7, 9)), ("m6", (0, 3, 7, 9)), ("add9", (0, 2, 4, 7)), ("madd9", (0, 2, 3, 7)),
    ("9", (0, 2, 4, 7, 10)), ("m9", (0, 2, 3, 7, 10)), ("maj9", (0, 2, 4, 7, 11)),
    ("", (0, 4, 7)), ("m", (0, 3, 7)), ("dim", (0, 3, 6)), ("aug", (0, 4, 8)),
    ("sus4", (0, 5, 7)), ("sus2", (0, 2, 7)), ("7sus4", (0, 5, 7, 10)),
    ("5", (0, 7)),
]


def pc_name(pc: int, flats: bool = False) -> str:
    return (NAMES_FLAT if flats else NAMES_SHARP)[pc % 12]


@dataclass
class Chord:
    start_beat: float
    end_beat: float
    name: str            # "F#m7", "D/F#", or "?" (too little sounding to tell), "-" (silence)
    root: int = -1       # pitch class, -1 when unknown
    bass: int = -1


def name_chord(weights: list[float], bass_pc: int, flats: bool = False) -> tuple[str, int]:
    """Best chord for 12 pitch-class weights, with the bass note's pitch class."""
    total = sum(weights)
    if total <= 1e-9:
        return "-", -1
    present = [w / total for w in weights]
    best = ("?", -1, -1e9)
    for root in range(12):
        for symbol, shape in QUALITIES:
            tones = {(root + i) % 12 for i in shape}
            inside = sum(present[pc] for pc in tones)
            outside = 1.0 - inside
            missing = sum(1 for pc in tones if present[pc] < 0.03)
            score = inside - 1.3 * outside - 0.22 * missing - 0.02 * len(shape)
            if root == bass_pc:
                score += 0.12                    # root position is the likelier reading
            if present[root] < 0.03:
                score -= 0.25
            if score > best[2]:
                best = (symbol, root, score)
    symbol, root, score = best
    if score < 0.15:
        return "?", -1
    name = pc_name(root, flats) + symbol
    if bass_pc >= 0 and bass_pc != root:
        name += "/" + pc_name(bass_pc, flats)
    return name, root


def chord_map(parts, tm, start_beat: float, end_beat: float, flats: bool = False,
              exclude: set[str] | None = None, step: str = "half") -> list[Chord]:
    """The implied chord every half bar (or bar) from ``start_beat`` to ``end_beat``.

    ``parts`` are ScoreParts; ``exclude`` names part ids to leave out (the part
    being written, so its old notes do not decide the harmony it is written over).
    """
    exclude = exclude or set()
    notes = [n for p in parts if p.id not in exclude for n in p.notes
             if n.end_beat > start_beat and n.start_beat < end_beat]
    windows: list[tuple[float, float]] = []
    bar, _ = tm.beat_to_bar(start_beat)
    while True:
        b0 = tm.bar_to_beat(bar)
        span = tm.beats_per_bar(bar)
        if b0 >= end_beat:
            break
        if step == "half" and span >= 4:
            windows += [(b0, b0 + span / 2), (b0 + span / 2, b0 + span)]
        else:
            windows.append((b0, b0 + span))
        bar += 1
        if bar > 20000:
            break
    out: list[Chord] = []
    for w0, w1 in windows:
        if w1 <= start_beat:
            continue
        weights = [0.0] * 12
        lowest = None
        for n in notes:
            a, b = max(w0, n.start_beat), min(w1, n.end_beat)
            if b <= a:
                continue
            weight = (b - a) * (1.5 if abs(n.start_beat - w0) < 1e-6 else 1.0)
            weights[n.pitch % 12] += weight
            if lowest is None or n.pitch < lowest:
                lowest = n.pitch
        if lowest is not None:
            weights[lowest % 12] += 0.5 * (w1 - w0)      # the bass counts for more
        name, root = name_chord(weights, lowest % 12 if lowest is not None else -1, flats)
        if out and out[-1].name == name:
            out[-1].end_beat = w1                          # one chord for as long as it lasts
        else:
            out.append(Chord(w0, w1, name, root, lowest % 12 if lowest is not None else -1))
    return out
