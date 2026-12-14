"""Audio that follows the tempo: each clip's beat map, and its warp markers.

A clip with ``follow_tempo`` on is pinned to *beats*, not seconds. Its beat
map, ``f``, says which beat every moment of the take falls on, counted from the
take's second 0:

* with no markers, ``f(s) = s * source_bpm / 60`` -- the tempo it was recorded at;
* each warp marker ``[take seconds, beat]`` pins one moment of the audio to a
  beat; between markers ``f`` is a straight line, and before the first / after
  the last it runs on at ``source_bpm``.

Where a clip sounds in the song is then ``start_beat + f(s) - f(source_start)``
turned into seconds by the song's tempo map. Change the tempo and that moment
moves with its beat, and the renderer stretches the audio between those points
(Rubber Band, pitch kept: acapella/dsp/stretch.py). Dragging a marker moves one
beat's worth of audio without touching the rest.

Everything here is geometry -- no audio -- so the model, the editors and the
renderer agree on where a warped clip is.
"""
from __future__ import annotations

import bisect

import numpy as np

from .model import Clip, Project
from .timebase import TempoEvent, TempoMap

#: Below this (seconds, anywhere in the clip) a warp is treated as no warp at all:
#: the audio plays as recorded and nothing is stretched.
IDENTITY_TOLERANCE = 0.0005
#: Markers closer than this (seconds of audio) are one marker.
MIN_MARKER_GAP = 0.02
#: Shortest take that "follows tempo" by default: anything shorter is a one-shot.
ONE_SHOT_SECONDS = 2.0


# --------------------------------------------------------------------------
# The beat map
# --------------------------------------------------------------------------
def markers(clip: Clip) -> list[tuple[float, float]]:
    """The clip's warp markers, sorted and strictly increasing in both axes."""
    out: list[tuple[float, float]] = []
    for item in sorted((tuple(map(float, m[:2])) for m in (clip.warp_markers or [])),
                       key=lambda m: m[0]):
        if out and (item[0] - out[-1][0] < MIN_MARKER_GAP or item[1] <= out[-1][1] + 1e-6):
            continue
        out.append(item)
    return out


def bpm(clip: Clip) -> float:
    return float(clip.source_bpm) if clip.source_bpm and clip.source_bpm > 0 else 120.0


def beat_of(clip: Clip, take_seconds, pins=None):
    """f(s): the beat (from the take's second 0) that this moment of the take is on."""
    pins = markers(clip) if pins is None else pins
    slope = bpm(clip) / 60.0
    s = np.asarray(take_seconds, dtype=np.float64)
    if not pins:
        return s * slope
    xs = np.array([p[0] for p in pins])
    ys = np.array([p[1] for p in pins])
    out = np.interp(s, xs, ys)
    out = np.where(s < xs[0], ys[0] + (s - xs[0]) * slope, out)
    out = np.where(s > xs[-1], ys[-1] + (s - xs[-1]) * slope, out)
    return out if out.ndim else float(out)


def seconds_of(clip: Clip, beat, pins=None):
    """The inverse of :func:`beat_of`: which moment of the take sits on ``beat``."""
    pins = markers(clip) if pins is None else pins
    slope = bpm(clip) / 60.0
    b = np.asarray(beat, dtype=np.float64)
    if not pins:
        out = b / slope
        return out if out.ndim else float(out)
    xs = np.array([p[0] for p in pins])
    ys = np.array([p[1] for p in pins])
    out = np.interp(b, ys, xs)
    out = np.where(b < ys[0], xs[0] + (b - ys[0]) / slope, out)
    out = np.where(b > ys[-1], xs[-1] + (b - ys[-1]) / slope, out)
    return out if out.ndim else float(out)


def warped(clip: Clip) -> bool:
    return bool(getattr(clip, "follow_tempo", False))


def song_beat(clip: Clip, take_seconds):
    """Where in the song (beats) this moment of the take sounds."""
    pins = markers(clip)
    return clip.start_beat + np.asarray(beat_of(clip, take_seconds, pins)) - beat_of(clip, clip.source_start, pins)


def take_seconds_at(clip: Clip, beat: float) -> float:
    """Which moment of the take sounds at song beat ``beat`` (a warped clip)."""
    pins = markers(clip)
    return float(seconds_of(clip, beat - clip.start_beat + beat_of(clip, clip.source_start, pins), pins))


def end_beat(clip: Clip, source_end: float) -> float:
    return float(song_beat(clip, source_end))


# --------------------------------------------------------------------------
# Clip-local time maps (what the renderer needs)
# --------------------------------------------------------------------------
def time_points(clip: Clip, tm: TempoMap, length: float):
    """(input seconds, output seconds), clip-local, at every point the mapping bends.

    Input is the clip's own audio from ``source_start``; output is where it
    sounds after ``tm.beat_to_time(start_beat)``. Linear in between.
    """
    pins = markers(clip)
    lo, hi = clip.source_start, clip.source_start + max(0.0, length)
    pts = {lo, hi}
    pts.update(p[0] for p in pins if lo < p[0] < hi)
    # Each tempo change of the song inside the clip bends the mapping too.
    b_lo, b_hi = float(song_beat(clip, lo)), float(song_beat(clip, hi))
    for ev in tm.events:
        if b_lo < ev.beat < b_hi:
            pts.add(take_seconds_at(clip, ev.beat))
    take = np.array(sorted(pts))
    beats = np.asarray(song_beat(clip, take), dtype=np.float64)
    origin = tm.beat_to_time(clip.start_beat)
    out = np.array([tm.beat_to_time(float(b)) for b in beats]) - origin
    return take - lo, out


def is_identity(inputs, outputs) -> bool:
    return bool(np.max(np.abs(np.asarray(outputs) - np.asarray(inputs)), initial=0.0) < IDENTITY_TOLERANCE)


def source_tempo(clip: Clip, song: TempoMap) -> TempoMap:
    """A tempo map in which the clip's beats fall where they were *recorded*.

    Quantize and the written-part reference read positions through a tempo map;
    for a clip that follows tempo they are handed this one, so their work is done
    in the audio's own time and the warp then carries it -- grid lines included --
    to the song's tempo, instead of both moving the same note.
    """
    pins = markers(clip)
    base = bpm(clip)
    origin = beat_of(clip, clip.source_start, pins)
    events = [TempoEvent(0.0, base)]
    for (s0, b0), (s1, b1) in zip(pins, pins[1:]):
        at = clip.start_beat + b0 - origin
        rate = 60.0 * (b1 - b0) / max(1e-9, s1 - s0)
        if at <= 0:
            events[0] = TempoEvent(0.0, rate)
        else:
            events.append(TempoEvent(at, rate))
    if pins:
        at = clip.start_beat + pins[-1][1] - origin
        if at > 0:
            events.append(TempoEvent(at, base))
    return TempoMap(events=events, signatures=list(song.signatures),
                    bar_origin_beat=song.bar_origin_beat)


# --------------------------------------------------------------------------
# Edits
# --------------------------------------------------------------------------
def follow(project: Project, clip: Clip, on: bool = True) -> None:
    """Turn "Follow tempo" on or off for a clip, keeping it where it sounds now.

    Turning it on pins the clip to the beats it currently sits on (a marker at
    every tempo change it spans, so a recording made over a tempo change stays
    exactly as recorded). Turning it off keeps the markers for next time.
    """
    if on == warped(clip):
        return
    tm = project.score.tempo_map
    if on:
        clip.source_bpm = float(tm.bpm_at(clip.start_beat))
        clip.warp_markers = []
        take = project.take_by_id(clip.take_id)
        length = take.duration if take else 0.0
        changes = [ev for ev in tm.events if ev.beat > clip.start_beat + 1e-6]
        if changes and take is not None:
            start_t = tm.beat_to_time(clip.start_beat)
            pins = []
            # The last pin is the take's end, measured from where the clip starts
            # reading it, so the tail after the last tempo change is pinned too.
            for t in ([0.0] + [tm.beat_to_time(ev.beat) - start_t for ev in changes]
                      + [length - clip.source_start]):
                s = clip.source_start + t
                if 0.0 <= s <= length + 1e-9:
                    pins.append([round(s, 6), round(tm.time_to_beat(start_t + t) - clip.start_beat
                                                    + clip.source_start * clip.source_bpm / 60.0, 6)])
            clip.warp_markers = pins
    clip.follow_tempo = bool(on)


def default_follow(duration: float, kind: str = "take") -> bool:
    """On for recordings, off for one-shots (short imports and samples)."""
    return kind == "take" and duration >= ONE_SHOT_SECONDS


def add_marker(clip: Clip, take_seconds: float, take_length: float = 0.0) -> list[float]:
    """Pin this moment of the take to the beat it is on now (nothing moves yet).

    The first marker also pins both ends of the take (``take_length``), so that
    dragging it stretches the audio either side instead of sliding all of it.
    """
    s = float(take_seconds)
    pins = markers(clip)
    if any(abs(p[0] - s) < MIN_MARKER_GAP for p in pins):
        return []
    beat = float(beat_of(clip, s, pins))
    new = [list(p) for p in pins] + [[round(s, 6), round(beat, 6)]]
    if not pins and take_length > 0:
        for edge in (0.0, float(take_length)):
            if abs(edge - s) >= MIN_MARKER_GAP:
                new.append([round(edge, 6), round(float(beat_of(clip, edge, [])), 6)])
    clip.warp_markers = sorted(new, key=lambda m: m[0])
    return [s, beat]


def user_markers(clip: Clip, take_length: float) -> list[int]:
    """Indexes of the markers to show: not the two that pin the take's ends."""
    pins = markers(clip)
    return [i for i, (s, _b) in enumerate(pins)
            if not ((i == 0 and s <= 1e-6) or (i == len(pins) - 1 and abs(s - take_length) <= 1e-6))]


def move_marker(clip: Clip, index: int, song_beat_target: float) -> bool:
    """Drag marker ``index`` so its audio lands on ``song_beat_target``.

    It may not cross its neighbours (the audio would have to play backwards).
    """
    pins = markers(clip)
    if not 0 <= index < len(pins):
        return False
    origin = float(beat_of(clip, clip.source_start, pins))
    beat = song_beat_target - clip.start_beat + origin
    lo = pins[index - 1][1] + 0.01 if index > 0 else -1e9
    hi = pins[index + 1][1] - 0.01 if index + 1 < len(pins) else 1e9
    beat = min(max(beat, lo), hi)
    if abs(beat - pins[index][1]) < 1e-9:
        return False
    pins[index] = (pins[index][0], beat)
    # Audio whose beat did not change stays where it is: if the clip's own start
    # moved along the map, the clip moves by the same amount the other way.
    clip.start_beat += float(beat_of(clip, clip.source_start, pins)) - origin
    clip.warp_markers = [[round(s, 6), round(b, 6)] for s, b in pins]
    return True


def remove_marker(clip: Clip, index: int) -> bool:
    pins = markers(clip)
    if not 0 <= index < len(pins):
        return False
    del pins[index]
    clip.warp_markers = [list(p) for p in pins]
    return True


def markers_on_onsets(clip: Clip, onsets, source_end: float, take_length: float = 0.0) -> int:
    """Add a marker at each detected onset inside the clip (each pinned where it is)."""
    added = 0
    for t in sorted(float(o) for o in onsets):
        if clip.source_start + MIN_MARKER_GAP < t < source_end - MIN_MARKER_GAP                 and add_marker(clip, t, take_length):
            added += 1
    return added


def nearest_marker(clip: Clip, take_seconds: float, within: float) -> int:
    pins = markers(clip)
    if not pins:
        return -1
    xs = [p[0] for p in pins]
    i = bisect.bisect_left(xs, take_seconds)
    best = min((j for j in (i - 1, i) if 0 <= j < len(xs)), key=lambda j: abs(xs[j] - take_seconds))
    return best if abs(xs[best] - take_seconds) <= within else -1
