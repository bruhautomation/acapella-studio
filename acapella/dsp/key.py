"""Working out what key a song is in, from the notes that were actually sung.

Deliberately not part of :mod:`analysis`, which is about measuring one
monophonic take. This is music theory over a whole arrangement, and it works on
notes the analyser has already found rather than on audio -- for a cappella
material that is both cheaper and better, because the pitch track is already the
thing a key is made of.

The answer matters more than it looks: the score's key is what scale-based
tuning aims at when a part has no written notes, so a confidently wrong key
retunes every note in the song. Everything here would rather say "don't know".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: How much each scale degree gets used, from Krumhansl and Kessler's probe-tone
#: work: index 0 is the tonic, 1 the flat second, and so on up the chromatic
#: scale. The shape is what identifies a key -- a tonic and dominant that stand
#: well clear of the rest, and in minor a prominent flat third.
MAJOR_PROFILE = (
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
)
MINOR_PROFILE = (
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
)

#: Only these two, because they are the only modes the score can store. There is
#: a far richer table in :mod:`correct`, but reporting dorian into a field that
#: holds "major" or "minor" would just be a lie with extra steps.
PROFILES = {"major": MAJOR_PROFILE, "minor": MINOR_PROFILE}

#: Total weight, in seconds of confident singing, below which there is simply
#: nothing to judge. A handful of notes will correlate with *something*.
MIN_WEIGHT = 4.0

#: How many distinct pitch classes have to carry real weight before this is a
#: key rather than a fragment. Duration alone is not enough and a test caught
#: it: a held C and a held G, three seconds each, clear MIN_WEIGHT easily and
#: correlate with C major at 0.81 -- but a tonic and a dominant are the most
#: ordinary thing to find in any scrap of singing, and they are equally the
#: first two notes of several other keys. A key is a claim about seven degrees,
#: so at least this many of them have to actually be there.
MIN_CLASSES = 5

#: A pitch class counts towards that only if it holds this share of the average
#: weight -- otherwise one stray frame of a neighbouring semitone would do.
CLASS_SHARE = 0.2

#: A correlation at or under this is not a key, it is a coincidence.
MIN_CORRELATION = 0.3


@dataclass(frozen=True)
class Key:
    """A detected key. ``confidence`` is how well the singing matched it."""

    root: int                    # 0 = C
    mode: str                    # "major" or "minor"
    confidence: float            # 0..1

    def __str__(self) -> str:
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        return f"{names[self.root % 12]} {self.mode}"


def weights_from_notes(notes, start: float = 0.0, end: float | None = None):
    """Pitch-class weights for a run of detected notes.

    Each note counts for as long as it actually sounds *inside the span*, times
    how sure the detector was. The span matters: ``slice_analysis`` keeps a note
    that straddles a clip's edge at its true start and end, so weighting by the
    note's own duration would let a note almost entirely trimmed out of the song
    vote at full strength.
    """
    out = np.zeros(12, dtype=float)
    for note in notes:
        low = max(float(note.start), start)
        high = float(note.end) if end is None else min(float(note.end), end)
        seconds = high - low
        if seconds <= 0.0:
            continue
        confidence = min(1.0, max(0.0, float(getattr(note, "confidence", 1.0))))
        out[int(round(float(note.midi))) % 12] += seconds * confidence
    return out


def detect_key(weights) -> Key | None:
    """The key those pitch-class weights best fit, or ``None`` if unclear.

    ``None`` is a real answer and has to stay one: an empty or perfectly even
    histogram correlates with every key equally, and picking the first would
    report a confident C major from silence.
    """
    observed = np.asarray(weights, dtype=float)
    if observed.size != 12 or not np.all(np.isfinite(observed)):
        return None
    total = float(observed.sum())
    if total < MIN_WEIGHT:
        return None
    # Enough of the scale has to be present, not just enough singing.
    carried = int(np.count_nonzero(observed >= (total / 12.0) * CLASS_SHARE))
    if carried < MIN_CLASSES:
        return None

    centred = observed - observed.mean()
    spread = float(np.sqrt(np.sum(np.square(centred))))
    if spread <= 1e-9:                      # every pitch class used equally
        return None

    best: tuple[float, int, str] | None = None
    for mode, profile in PROFILES.items():
        base = np.asarray(profile, dtype=float)
        for root in range(12):
            # Rolling by the root puts the profile's tonic on that pitch class.
            expected = np.roll(base, root)
            other = expected - expected.mean()
            denominator = spread * float(np.sqrt(np.sum(np.square(other))))
            if denominator <= 1e-9:
                continue
            score = float(np.dot(centred, other) / denominator)
            if best is None or score > best[0]:
                best = (score, root, mode)

    if best is None or best[0] <= MIN_CORRELATION:
        return None
    score, root, mode = best
    return Key(root=root, mode=mode, confidence=min(1.0, score))


def detect_from_spans(spans) -> Key | None:
    """Detect over several spans of notes: ``(notes, start, end)`` each.

    Takes spans rather than audio or clips so that nothing here needs to know
    what a project is -- the caller decides which material is allowed to vote.
    """
    total = np.zeros(12, dtype=float)
    for notes, start, end in spans:
        total += weights_from_notes(notes, start, end)
    return detect_key(total)
