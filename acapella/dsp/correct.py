"""Turn "sing it in tune" into a pitch-ratio curve for PSOLA.

The design principle is that a corrector should move the *line* that was sung
and leave the singing of it alone. So the pitch track is split into exactly two
parts: the line with its vibrato taken out, and the vibrato riding on top of
it. Only the line is pulled towards the target, and the vibrato is added back
at whatever strength the user asked for. That is why the result can be fully in
tune without sounding like a robot -- and why turning vibrato retention down is
what makes it sound like one, on purpose.

Two parts, and exactly two: any split that leaves a third remainder unaccounted
for ends up adding that remainder back on top of the target, which pushes
corrected notes off the very pitch they were aimed at.

Hand edits are different in kind from that automatic correction, and are treated
as instructions rather than suggestions. Dragging a note in the editor moves it
*exactly* that far: the move is not scaled by Strength, not clipped by the
"Max move" guard, needs no written note under it, and works whether or not
automatic correction is switched on. Anything else makes the editor feel broken,
because the note does not land where it was dropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.model import CorrectionSettings, NoteEdit, PitchMode
from .analysis import ClipAnalysis, DetectedNote, fill_gaps, hz_to_midi

SCALES: dict[str, tuple[int, ...]] = {
    "chromatic": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
}

#: Hand moves are smoothed only this much at the note edges -- just enough to
#: stop a step in the curve clicking, without dragging the note off its target.
HAND_TRANSITION_MS = 40.0

#: Singing vibrato runs at roughly 5-6 Hz, so telling it apart from the note it
#: decorates takes a window of about one cycle. The retune window is shorter
#: than that on purpose -- it shapes how fast a correction arrives -- and using
#: it for this left most of the wobble in the "centre", so asking for a note's
#: vibrato to be flattened barely did anything.
VIBRATO_WINDOW_MS = 200.0


@dataclass
class RefNote:
    """A written note, already converted to clip-local seconds."""

    start: float
    end: float
    midi: int
    lyric: str = ""

    def overlap(self, other_start: float, other_end: float) -> float:
        return max(0.0, min(self.end, other_end) - max(self.start, other_start))


def nearest_scale_pitch(midi: float, root: int, scale: str) -> float:
    degrees = SCALES.get(scale, SCALES["chromatic"])
    candidates = []
    base = int(np.floor(midi)) - 14
    for octave in range(0, 4):
        for d in degrees:
            candidates.append(((base // 12 + octave) * 12) + root % 12 + d)
    arr = np.asarray(candidates, dtype=float)
    return float(arr[int(np.argmin(np.abs(arr - midi)))])


def match_notes(
    detected: list[DetectedNote], reference: list[RefNote], shared: bool = False
) -> list[tuple[DetectedNote, RefNote | None]]:
    """Pair each sung note with the written note it most overlaps.

    For timing (the default) a written note is used at most once: its start is
    where one sung note is pulled to, and two pulled onto the same start would
    pile up. For pitch (``shared``) several sung pieces of one written note all
    aim at it. Used once there, the first piece took it -- a 60 ms scoop the
    analyser split off the front of a note won the target, and the note itself
    was left untuned, or tuned to a neighbour it barely touched.
    """
    pairs: list[tuple[DetectedNote, RefNote | None]] = []
    if not reference:
        return [(d, None) for d in detected]

    used: set[int] = set()
    for note in detected:
        best_i, best_score = -1, 0.0
        for i, ref in enumerate(reference):
            if i in used and not shared:
                continue
            overlap = ref.overlap(note.start, note.end)
            if overlap <= 0:
                continue
            # Prefer overlap, but break ties towards the closer pitch.
            score = overlap - abs(ref.midi - note.midi) * 0.002
            if score > best_score:
                best_i, best_score = i, score
        if best_i >= 0:
            used.add(best_i)
            pairs.append((note, reference[best_i]))
        else:
            pairs.append((note, None))
    return pairs


def _smooth(curve: np.ndarray, hop_seconds: float, ms: float) -> np.ndarray:
    """Zero-phase moving average; ``ms`` is the full window length."""
    if ms <= 0 or curve.size < 3:
        return curve.copy()
    width = max(1, int(round((ms / 1000.0) / max(hop_seconds, 1e-6))))
    if width <= 1:
        return curve.copy()
    kernel = np.hanning(width + 2)[1:-1]
    kernel /= kernel.sum()
    padded = np.pad(curve, (width, width), mode="edge")
    return np.convolve(padded, kernel, mode="same")[width:-width]


def sung_line(track) -> np.ndarray:
    """The pitch line as sung with its vibrato taken out (MIDI, per frame): what a note's centre
    and its drift are measured on."""
    original = np.asarray(hz_to_midi(fill_gaps(track.f0)), dtype=float)
    return _smooth(original, track.hop_seconds, VIBRATO_WINDOW_MS)


def note_centre(clip: ClipAnalysis, note, singing: np.ndarray | None = None) -> float:
    """A note's pitch centre as sung (MIDI): the median of its vibrato-free line over its voiced
    frames. The Pitch centre edit pulls exactly this onto the semitone, and the drift is
    measured from it; the Pitch editor's cents readout shows it. ``singing`` is
    :func:`sung_line` of the clip, when the caller already has it."""
    track = clip.f0
    times = track.times
    lo = int(np.searchsorted(times, note.start))
    hi = int(np.searchsorted(times, note.end))
    if hi <= lo:
        return float(note.midi)
    line = sung_line(track) if singing is None else singing
    voiced = np.asarray(track.voiced[lo:hi], dtype=bool)
    sung = line[lo:hi][voiced] if voiced.any() else line[lo:hi]
    sung = sung[np.isfinite(sung)]
    return float(np.median(sung)) if sung.size else float(note.midi)


def note_key(start_seconds: float) -> str:
    """Stable identifier for a detected note, used by per-note edits."""
    return f"{start_seconds:.3f}"


def sibilant_key_for(analysis, start_seconds: float) -> str:
    """Identity for a sibilant span, in take time.

    Prefixed, so it can never collide with a note that happens to begin on the
    same millisecond: an "s" and a note are different things and must not end
    up sharing one edit.
    """
    origin = float(getattr(analysis, "origin", 0.0))
    return "s" + note_key(origin + float(start_seconds))


def note_key_for(analysis, note) -> str:
    """A note's identity in *take* time, so clip edits cannot orphan it."""
    return note_key(float(getattr(analysis, "origin", 0.0)) + float(note.start))


@dataclass
class CorrectionResult:
    times: np.ndarray            # analysis time axis, seconds (clip-local)
    ratio: np.ndarray            # target_f0 / original_f0
    target_midi: np.ndarray      # what the corrector aimed at, for the editor
    original_midi: np.ndarray
    corrected_midi: np.ndarray
    skipped_notes: int = 0       # notes the *automatic* pass left alone
    moved_notes: int = 0         # notes moved by hand


def build_ratio_curve(
    clip: ClipAnalysis,
    settings: CorrectionSettings,
    reference: list[RefNote] | None = None,
    edits: dict[str, NoteEdit] | None = None,
) -> CorrectionResult:
    """Compute the per-frame pitch ratio that PSOLA should apply.

    ``edits`` are the user's per-note decisions, which win over everything the
    automatic pass would do to those notes.
    """
    track = clip.f0
    times = track.times
    original = np.asarray(hz_to_midi(fill_gaps(track.f0)), dtype=float)
    n = times.size
    ones = np.ones(n, dtype=float)

    edits = edits or {}
    by_hand = any(e.moves_pitch() for e in edits.values())
    auto_on = settings.enabled and settings.mode is not PitchMode.OFF
    if n == 0 or (not auto_on and not by_hand):
        return CorrectionResult(times, ones, original.copy(), original, original.copy())

    hop = track.hop_seconds
    # Two exact parts: the line as sung, with the vibrato taken out of it, and
    # the vibrato itself. Correction moves the line and re-adds the vibrato, so
    # a corrected note lands exactly on its target. Splitting it any other way
    # leaves a remainder that pushes the note off the pitch it was aimed at.
    singing = _smooth(original, hop, VIBRATO_WINDOW_MS)
    expression = original - singing

    reference = reference or []
    # "Target: written part" on a take with nothing written for it (a new song, an imported vocal)
    # tunes to the nearest note of the key instead. It used to do nothing at all, so every Auto-tune
    # preset -- they all target the written part -- was silently a no-op on a singer's first take.
    use_reference = auto_on and settings.mode is PitchMode.MIDI and bool(reference)
    pairs = (
        match_notes(clip.notes, reference, shared=True) if use_reference
        else [(note, None) for note in clip.notes]
    )

    target = singing.copy()
    hand = np.zeros(n, dtype=float)
    active = np.zeros(n, dtype=bool)
    keep_by_hand = np.full(n, np.nan, dtype=float)
    skipped = 0
    moved = 0

    for note, ref in pairs:
        lo = int(np.searchsorted(times, note.start))
        hi = int(np.searchsorted(times, note.end))
        if hi <= lo:
            continue
        key = note_key_for(clip, note)
        edit = edits.get(key)

        # The hand edits first, and unconditionally: they are what the user
        # actually asked for, so nothing below is allowed to veto them.
        if edit is not None:
            if abs(edit.pitch) > 1e-9:
                hand[lo:hi] = edit.pitch
                moved += 1
            if edit.vibrato is not None:
                # Melodyne's modulation tool: how much of this note's own
                # wobble survives, whatever the clip-wide setting says.
                keep_by_hand[lo:hi] = float(np.clip(edit.vibrato, 0.0, 2.0))

        drift_by_hand = edit.drift if (edit is not None and edit.drift is not None) else None
        centre_by_hand = (float(np.clip(edit.centre, 0.0, 1.0))
                          if (edit is not None and edit.centre is not None) else 0.0)
        if drift_by_hand:
            # The note's own Drift slider: flatten its slow drift without moving
            # its centre (or, below zero, exaggerate it). A hand edit like the
            # rest, so exactly as set -- it used to be done only on notes the
            # automatic pass left alone, or folded into that pass: scaled by
            # Strength there, and dropped on a note with nothing written under
            # it, a note moved fine with Alt, or one past Max move.
            local = singing[lo:hi] - float(np.median(singing[lo:hi]))
            hand[lo:hi] -= local * float(np.clip(drift_by_hand, -1.0, 1.0))

        if not auto_on or (edit is not None and edit.bypass) or centre_by_hand > 0.0:
            if centre_by_hand > 0.0:
                # Pitch centre: the note's average, where it was put, pulled
                # onto the nearest semitone. A hand instruction like the rest,
                # so the automatic pass does not also work on this note.
                centre = note_centre(clip, note, singing) + (edit.pitch if edit is not None else 0.0)
                hand[lo:hi] += (round(centre) - centre) * centre_by_hand
                moved += 0 if abs(edit.pitch) > 1e-9 else 1
            continue

        semis = edit.pitch if edit is not None else 0.0
        if abs(semis) > 1e-9:
            # A note moved by hand is corrected where it was *put*, not where it
            # was sung. Before this the automatic pass pulled the sung note onto
            # its target and the hand move was added on top: a note sung two
            # semitones flat and dragged up two onto its written note was heard
            # two semitones *sharp* of it, while its blob sat in the box.
            if abs(semis - round(semis)) > 1e-6:
                continue                      # an Alt-drag to the cent: exactly as dropped
            # A drag snaps whole semitones, so the semitone it landed on is the
            # choice; the automatic pass only takes out what is left in cents.
            # ``wanted`` is in the sung note's frame: ``hand`` adds the move back.
            wanted = float(round(note.midi + semis)) - semis
        elif use_reference:
            if ref is None:
                continue                      # nothing written here: leave it alone
            wanted = float(ref.midi)
        else:
            wanted = nearest_scale_pitch(
                note.midi, settings.scale_root, settings.scale_type
            )

        if abs(wanted - note.midi) > settings.max_shift_semitones:
            skipped += 1
            continue                          # a genuinely different note, not a flat one

        # A note with its own Drift setting has it in ``hand`` already: the automatic pass
        # moves only its centre and leaves its drift as sung.
        pull = settings.drift_correction if drift_by_hand is None else 0.0
        drift = singing[lo:hi] - float(np.median(singing[lo:hi]))
        target[lo:hi] = wanted + drift * (1.0 - float(np.clip(pull, -1.0, 1.0)))
        active[lo:hi] = True

    delta = np.where(active, target - singing, 0.0)
    delta = np.clip(delta, -settings.max_shift_semitones, settings.max_shift_semitones)
    delta *= float(np.clip(settings.strength, 0.0, 1.0))
    # Two smoothings with different jobs: retune speed shapes how fast the
    # correction arrives, transition time softens the seam between notes.
    delta = _smooth(delta, hop, settings.retune_ms)
    delta = _smooth(delta, hop, settings.transition_ms)

    # A hand move gets only a short taper at its edges. Running it through the
    # retune smoothing would pull the note back off the pitch it was dropped on.
    hand_curve = _smooth(hand, hop, min(settings.transition_ms, HAND_TRANSITION_MS))

    keep = float(np.clip(settings.vibrato_retain, 0.0, 1.0))
    # Vibrato is only reshaped where the corrector is actually working. A note
    # that is bypassed, unmatched or too far off keeps its own singing, and so
    # does a note that was only moved by hand.
    keep_curve = np.where(active, keep, 1.0)
    keep_curve = np.where(np.isfinite(keep_by_hand), keep_by_hand, keep_curve)
    keep_curve = _smooth(keep_curve, hop, settings.transition_ms)

    corrected = singing + delta + hand_curve + expression * keep_curve

    if settings.protect_unvoiced:
        corrected = np.where(track.voiced, corrected, original)

    ratio = np.power(2.0, (corrected - original) / 12.0)
    ratio = np.where(np.isfinite(ratio), ratio, 1.0)
    ratio = np.clip(ratio, 0.25, 4.0)

    shown = np.where(active, target, singing) + hand     # ``target`` is in the sung frame
    return CorrectionResult(
        times=times,
        ratio=ratio,
        target_midi=np.where(active | (hand != 0.0), shown, np.nan),
        original_midi=original,
        corrected_midi=corrected,
        skipped_notes=skipped,
        moved_notes=moved,
    )
