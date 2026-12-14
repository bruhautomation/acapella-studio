"""Timing correction: build the PSOLA time map that moves sung onsets.

Nothing is snapped hard. Each sung note is nudged a fraction of the way to
where it was written (or to the nearest grid line), the nudge is capped, and
the resulting map is smoothed into a monotonic warp so that the audio between
onsets stretches gently instead of jumping.
"""
from __future__ import annotations

import numpy as np

from ..core.model import NoteEdit, QuantizeMode, QuantizeSettings
from ..core.timebase import TempoMap
from .analysis import ClipAnalysis
from .correct import RefNote, match_notes, note_key_for
from .psola import TimeMap

#: Never stretch or squash by more than this locally -- beyond it, PSOLA
#: artefacts get audible and the take probably needs re-singing anyway.
MAX_LOCAL_RATIO = 1.8

#: Shortest run-in the map is seeded with, in seconds. Only has to exceed the
#: 1e-4 s the anchor loop uses to reject a duplicate, so the anchor it runs in
#: to survives.
SEED_SECONDS = 1e-3


def _seed(head: tuple[float, float], by_hand: bool) -> tuple[list[float], list[float]]:
    """Where the time map starts, as ([input], [output]) one-element lists.

    Normally (0, 0): the clip's first sample stays its first sample, and the
    stretch from there up to the first anchor is what absorbs an automatic
    shift -- capped, like every other span, by :data:`MAX_LOCAL_RATIO`.

    A hand move is an instruction rather than a suggestion, so it has to arrive
    intact even when there is no room in front of the note to absorb it: the
    first note of a clip starts at time zero, or before it when the clip was
    trimmed into the note. There the map is allowed to begin ahead of the clip,
    but only by as much as it must -- the head still stretches by at most
    MAX_LOCAL_RATIO and what is left of the shift becomes a translation, which
    is the difference between the note moving and the note growing.
    """
    head_in, head_out = head
    if not by_hand:
        return [0.0], [0.0]
    if head_out <= SEED_SECONDS:
        # Slid earlier, or a clip trimmed into the note: the anchor already sits
        # at or before output zero, so a short ratio-1 run-in is all it needs.
        return [head_in - SEED_SECONDS], [head_out - SEED_SECONDS]
    return [min(0.0, head_in - head_out / MAX_LOCAL_RATIO)], [0.0]


def grid_times(
    tempo_map: TempoMap,
    clip_start_beat: float,
    duration: float,
    division: int,
    swing: float = 0.0,
) -> np.ndarray:
    """Grid line positions in clip-local seconds.

    The lines are the *song's* own, counted from ``bar_origin_beat`` exactly as
    ``dsp.beatbox.Grid.line`` counts them from beat 0 and as
    ``Renderer.beat_moves`` rebases them -- which is what makes "16ths, swing
    0.2" one thing everywhere in the app. Counting steps from the clip's own
    start beat instead phase-locked the grid to wherever the clip happened to
    sit: a clip starting at beat 4.25 (every split produces one, and so does any
    section edge snapped to a sixteenth) put its lines on 4.25/4.75/5.25, so
    notes sung dead on the song's eighths were dragged 0.25 beats off the grid
    they were already on, and a clip starting half a beat in swung the on-beats
    instead of the offs.
    """
    if division <= 0 or duration <= 0:
        return np.zeros(0)
    step = 4.0 / division                       # in quarter notes
    origin = float(tempo_map.bar_origin_beat)
    clip_start_time = tempo_map.beat_to_time(clip_start_beat)

    def line_time(index: int) -> float:
        """Grid line ``index``, counted from the song's origin, clip-local."""
        t = tempo_map.beat_to_time(origin + index * step) - clip_start_time
        if swing and index % 2 == 1:
            nxt = tempo_map.beat_to_time(origin + (index + 1) * step) - clip_start_time
            t += (nxt - t) * float(np.clip(swing, -0.5, 0.5))
        return t

    # The first line at or after the clip's start, by absolute index, so that
    # which lines get swung does not depend on where the clip begins.
    first = int(np.ceil((clip_start_beat - origin) / step - 1e-9))
    out: list[float] = []
    for k in range(first, first + 100_001):
        t = line_time(k)
        if t > duration:
            break
        # A negative swing can pull this line just before the clip's own start;
        # the note nearest it then snaps to the next line, which is the right
        # answer -- the song's line really is outside the clip.
        if t >= 0.0:
            out.append(t)
    return np.asarray(out, dtype=float)


def build_time_map(
    clip: ClipAnalysis,
    settings: QuantizeSettings,
    *,
    reference: list[RefNote] | None = None,
    tempo_map: TempoMap | None = None,
    clip_start_beat: float = 0.0,
    edits: dict[str, NoteEdit] | None = None,
    align_anchors: list | None = None,
    align_strength: float = 1.0,
) -> TimeMap:
    """Return the output->input time map for one clip.

    ``align_anchors`` ([[take time, target time]], dsp/align) pull the clip onto
    another take, ``align_strength`` of the way; they take the automatic timing
    correction's place (hand-moved notes still win)."""
    duration = clip.duration
    identity = TimeMap.identity(duration)
    # (shift, length change) per hand-timed note: slid, stretched, or both.
    manual = {
        key: (float(edit.time), float(getattr(edit, "length", 0.0)))
        for key, edit in (edits or {}).items()
        if abs(edit.time) > 1e-9 or abs(getattr(edit, "length", 0.0)) > 1e-9
    }
    automatic = settings.enabled and settings.mode is not QuantizeMode.OFF
    aligned = [(float(a), float(t)) for a, t in (align_anchors or [])]
    if aligned:
        automatic = False                     # aligned to a take, not to the grid or the score
    if duration <= 0 or not (aligned or (clip.notes and (automatic or manual))):
        return identity

    strength = float(np.clip(settings.strength, 0.0, 1.0))
    window = settings.window_ms / 1000.0
    max_shift = settings.max_shift_ms / 1000.0

    # Anchors per note, so a hand-placed note can replace whatever the
    # automatic pass decided for it rather than fighting it.
    per_note: dict[int, list[tuple[float, float]]] = {}

    if automatic and settings.mode is QuantizeMode.MIDI:
        for index, (note, ref) in enumerate(match_notes(clip.notes, reference or [])):
            if ref is None or abs(ref.start - note.start) > window:
                continue
            shift = float(np.clip((ref.start - note.start) * strength, -max_shift, max_shift))
            anchors_here = [(note.start, note.start + shift)]
            if settings.align_note_ends and note.end > note.start:
                end_shift = float(
                    np.clip((ref.end - note.end) * strength, -max_shift, max_shift)
                )
                anchors_here.append((note.end, note.end + end_shift))
            per_note[index] = anchors_here
    elif automatic:
        if tempo_map is not None:
            lines = grid_times(
                tempo_map, clip_start_beat, duration, settings.grid_division, settings.swing
            )
            if lines.size:
                for index, note in enumerate(clip.notes):
                    i = int(np.argmin(np.abs(lines - note.start)))
                    if abs(lines[i] - note.start) > window:
                        continue
                    shift = float(
                        np.clip((lines[i] - note.start) * strength, -max_shift, max_shift)
                    )
                    per_note[index] = [(note.start, note.start + shift)]

    if aligned:
        k = float(np.clip(align_strength, 0.0, 1.0))
        per_note[-2] = [(a, a + (t - a) * k) for a, t in aligned]

    # Notes slid by hand in the pitch editor: the whole note moves, start and
    # end together, so it is shifted rather than stretched -- unless its length
    # was changed too (the Time tool's edge drag), when its end goes further.
    moved_by_hand: list[int] = []
    for index, note in enumerate(clip.notes):
        hand = manual.get(note_key_for(clip, note))
        if hand is None:
            continue
        offset, longer = hand
        longer = max(longer, 0.03 - (note.end - note.start))     # never inside out
        per_note[index] = [
            (note.start, note.start + offset),
            (note.end, note.end + offset + longer),
        ]
        moved_by_hand.append(index)

    # ...and only that note. Without anchors holding the music around it where
    # it was sung, the shift carried on through every later note to the end of
    # the clip: nudging one word 150 ms late delayed the rest of the phrase by
    # 150 ms and pulled the part out of time with everyone else.
    #
    # The hold is placed far enough from the moved note to absorb the shift
    # without an extreme local stretch. Legato singing leaves almost no gap
    # between notes, and holding the neighbour's edge right there would clamp
    # the move itself away. So it walks outward over neighbouring note edges
    # until one is far enough off, and stops at any note that is anchored
    # already -- that note holds the time there on its own.
    holds: list[tuple[float, float]] = []
    for index in moved_by_hand:
        note = clip.notes[index]
        offset, longer = manual[note_key_for(clip, note)]
        reach = max(abs(offset), abs(offset + longer)) * 2.5 + 0.01
        j = index - 1
        while j >= 0 and j not in per_note:
            edge = next((t for t in (clip.notes[j].end, clip.notes[j].start)
                         if note.start - t >= reach), None)
            if edge is not None:
                holds.append((edge, edge))
                break
            j -= 1
        j = index + 1
        while j < len(clip.notes) and j not in per_note:
            edge = next((t for t in (clip.notes[j].start, clip.notes[j].end)
                         if t - note.end >= reach), None)
            if edge is not None:
                holds.append((edge, edge))
                break
            j += 1
    if holds:
        per_note[-1] = holds

    # Which anchors came from a hand move, so the seeding below can tell an
    # instruction from a suggestion.
    by_hand_anchors = {a for index in moved_by_hand for a in per_note[index]}
    if aligned:
        # An alignment is an instruction too: the take's first onset lands where the
        # reference's is even with no room before it (the map begins with a shift).
        by_hand_anchors |= set(per_note[-2])

    # Anchors at or before time zero are kept. Discarding them threw away the
    # START anchor of the first note -- its input time is zero, and negative for
    # a clip trimmed into the note, because `slice_analysis` deliberately keeps a
    # note straddling the edge at its true start. Only the note's END anchor
    # survived, so a 120 ms hand slide stretched the note by 110 ms, left its
    # start exactly where it was, and displaced the untouched note after it.
    anchors = [
        a for group in per_note.values() for a in group
        if a[0] < duration
    ]
    if not anchors:
        return identity

    anchors.sort(key=lambda a: a[0])
    in_times, out_times = _seed(anchors[0], anchors[0] in by_hand_anchors)
    for in_t, out_t in anchors:
        if in_t <= in_times[-1] + 1e-4 or out_t <= out_times[-1] + 1e-4:
            continue
        # Keep the local stretch sane on both sides of the anchor.
        span_in = in_t - in_times[-1]
        span_out = out_t - out_times[-1]
        ratio = span_out / max(span_in, 1e-6)
        if ratio > MAX_LOCAL_RATIO or ratio < 1.0 / MAX_LOCAL_RATIO:
            span_out = span_in * float(np.clip(ratio, 1 / MAX_LOCAL_RATIO, MAX_LOCAL_RATIO))
            out_t = out_times[-1] + span_out
        in_times.append(in_t)
        out_times.append(out_t)

    tail_in = duration
    tail_out = out_times[-1] + max(1e-3, duration - in_times[-1])
    in_times.append(tail_in)
    out_times.append(tail_out)

    return TimeMap(
        output_times=np.asarray(out_times, dtype=float),
        input_times=np.asarray(in_times, dtype=float),
    ).sanitise()


def timing_report(
    clip: ClipAnalysis, reference: list[RefNote] | None
) -> list[tuple[float, float]]:
    """(sung onset, error in seconds) per note -- what the UI shows as a bar chart."""
    out: list[tuple[float, float]] = []
    for note, ref in match_notes(clip.notes, reference or []):
        if ref is not None:
            out.append((note.start, note.start - ref.start))
    return out
