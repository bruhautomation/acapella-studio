"""Editing clips: move, trim, split, duplicate, fade, and comp between takes.

Everything here is non-destructive in the same way as the rest of the model:
a clip is a window onto a take, so trimming only moves that window and
splitting makes two windows onto the same audio. The take on disk is never
touched, which is why every edit can be undone and nothing is ever lost.

Two kinds of seam are made, and they need different crossfades:

* a **split** joins a take to itself, so the two sides are the same signal and
  a *linear* crossfade sums back to exactly the original;
* a **comp** joins two different performances, which are uncorrelated, so an
  *equal-power* crossfade is what keeps the level from dipping at the seam.
"""
from __future__ import annotations

import copy

from ..util.ids import new_id
from .model import Clip, Project

#: No clip is allowed to become shorter than this, in seconds.
MIN_CLIP_SECONDS = 0.02
#: Overlap left at a split, so each side can be processed on its own and the
#: seam still joins cleanly.
SPLIT_CROSSFADE = 0.004
#: Default crossfade at a comp boundary, in seconds.
COMP_CROSSFADE = 0.03

LINEAR = "linear"
POWER = "power"


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def take_length(project: Project, clip: Clip) -> float:
    take = project.take_by_id(clip.take_id)
    return float(take.duration) if take else 0.0


def source_end(project: Project, clip: Clip) -> float:
    """Where the clip stops in its take, with the "0 means the end" shorthand resolved."""
    length = take_length(project, clip)
    end = clip.source_end if clip.source_end > 0 else length
    return min(end, length) if length > 0 else end


def length_seconds(project: Project, clip: Clip) -> float:
    return max(0.0, source_end(project, clip) - clip.source_start)


def span_seconds(project: Project, clip: Clip) -> tuple[float, float]:
    tm = project.score.tempo_map
    start = tm.beat_to_time(clip.start_beat)
    if getattr(clip, "follow_tempo", False):
        return start, tm.beat_to_time(project.clip_end_beat(clip))
    return start, start + length_seconds(project, clip)


def _shift_clip_time(clip: Clip, delta: float, targets: bool = True) -> None:
    """Re-key what is stored in clip time after ``source_start`` moved by ``delta``.

    Breath edits and alignment anchors are seconds from the clip's start in the
    take (not take time, like note edits), so without this a trim, split or slip
    leaves them pointing at different audio. ``targets``: the anchors' target
    times move too (the clip moved in the song with its audio); a slip keeps the
    clip in place, so only the take side moves.
    """
    if abs(delta) < 1e-12:
        return
    edits = getattr(clip, "breath_edits", None)
    if edits:
        moved = {}
        for e in edits.values():
            a = float(e.get("start", 0.0)) - delta
            b = float(e.get("end", 0.0)) - delta
            if b <= 0.0:
                continue                            # now before the clip: gone
            a = max(0.0, a)
            moved[f"{a:.3f}"] = dict(e, start=a, end=b)
        clip.breath_edits = moved
    anchors = getattr(clip, "align_anchors", None)
    if anchors:
        shift_t = delta if targets else 0.0
        clip.align_anchors = [[float(a) - delta, float(t) - shift_t]
                              for a, t in anchors if float(a) - delta >= 0.0]


def _clamp_fades(project: Project, clip: Clip) -> None:
    half = length_seconds(project, clip) / 2.0
    clip.fade_in = max(0.0, min(clip.fade_in, half))
    clip.fade_out = max(0.0, min(clip.fade_out, half))


# --------------------------------------------------------------------------
# Single-clip edits
# --------------------------------------------------------------------------
def move(project: Project, clip_ids: list[str], delta_beats: float,
         to_track_id: str | None = None) -> list[Clip]:
    """Shift clips in time, and optionally onto another part."""
    moving = [c for c in project.clips if c.id in set(clip_ids)]
    if not moving:
        return []
    earliest = min(c.start_beat for c in moving)
    delta_beats = max(delta_beats, -earliest)          # never before bar one
    for clip in moving:
        clip.start_beat += delta_beats
        if to_track_id:
            clip.track_id = to_track_id
    return moving


def trim(project: Project, clip_id: str, edge: str, beat: float) -> bool:
    """Drag one edge of a clip to ``beat``. Returns True if anything changed.

    Trimming the start moves both where the clip sits and where it begins in
    the take, so the audio under the rest of the clip does not slide.
    """
    clip = project.clip_by_id(clip_id)
    if clip is None:
        return False
    if getattr(clip, "follow_tempo", False):
        return _trim_warped(project, clip, edge, beat)
    tm = project.score.tempo_map
    start_t = tm.beat_to_time(clip.start_beat)
    end_src = source_end(project, clip)
    total = take_length(project, clip)

    if edge == "start":
        shift = tm.beat_to_time(max(0.0, beat)) - start_t
        new_start = min(max(0.0, clip.source_start + shift), end_src - MIN_CLIP_SECONDS)
        shift = new_start - clip.source_start
        if abs(shift) < 1e-9:
            return False
        _shift_clip_time(clip, shift)
        clip.source_start = new_start
        clip.source_end = end_src
        clip.start_beat = tm.time_to_beat(start_t + shift)
    else:
        new_end = clip.source_start + (tm.beat_to_time(beat) - start_t)
        upper = total if total > 0 else new_end
        new_end = min(max(new_end, clip.source_start + MIN_CLIP_SECONDS), upper)
        if abs(new_end - end_src) < 1e-9:
            return False
        clip.source_end = new_end
    _clamp_fades(project, clip)
    return True


def _trim_warped(project: Project, clip: Clip, edge: str, beat: float) -> bool:
    """Trim a clip that follows tempo: its edges move along its beat map."""
    from . import warp

    end_src = source_end(project, clip)
    total = take_length(project, clip)
    s = warp.take_seconds_at(clip, max(0.0, beat))
    if edge == "start":
        new_start = min(max(0.0, s), end_src - MIN_CLIP_SECONDS)
        if abs(new_start - clip.source_start) < 1e-9:
            return False
        new_beat = float(warp.song_beat(clip, new_start))
        _shift_clip_time(clip, new_start - clip.source_start)
        clip.source_start, clip.source_end, clip.start_beat = new_start, end_src, new_beat
    else:
        upper = total if total > 0 else s
        new_end = min(max(s, clip.source_start + MIN_CLIP_SECONDS), upper)
        if abs(new_end - end_src) < 1e-9:
            return False
        clip.source_end = new_end
    _clamp_fades(project, clip)
    return True


def split(project: Project, clip_id: str, beat: float,
          crossfade: float = SPLIT_CROSSFADE) -> Clip | None:
    """Cut a clip in two at ``beat``. Returns the new right-hand clip.

    Both halves keep the clip's tuning and timing settings. Because note edits
    are keyed by time into the take, each edit simply ends up in whichever
    half its note falls in.
    """
    clip = project.clip_by_id(clip_id)
    if clip is None:
        return None
    tm = project.score.tempo_map
    start_t = tm.beat_to_time(clip.start_beat)
    end_src = source_end(project, clip)
    offset = tm.beat_to_time(beat) - start_t
    if getattr(clip, "follow_tempo", False):
        from . import warp

        offset = warp.take_seconds_at(clip, beat) - clip.source_start
    if offset < MIN_CLIP_SECONDS or offset > (end_src - clip.source_start) - MIN_CLIP_SECONDS:
        return None

    half = max(0.0, crossfade) / 2.0
    cut = clip.source_start + offset
    right = copy.deepcopy(clip)
    right.id = new_id("clip")
    right.source_start = max(clip.source_start, cut - half)
    _shift_clip_time(right, right.source_start - clip.source_start)
    right.source_end = end_src
    right.start_beat = tm.time_to_beat(start_t + (right.source_start - clip.source_start))
    if getattr(clip, "follow_tempo", False):
        from . import warp

        right.start_beat = float(warp.song_beat(clip, right.source_start))
    right.fade_in = cut - right.source_start + half if half else 0.0
    right.fade_in_shape = LINEAR
    right.fade_out = clip.fade_out
    right.fade_out_shape = clip.fade_out_shape

    clip.source_end = min(end_src, cut + half)
    clip.fade_out = (clip.source_end - cut) + half if half else 0.0
    clip.fade_out_shape = LINEAR

    for piece in (clip, right):
        _clamp_fades(project, piece)
    project.clips.append(right)
    return right


#: Fade curves a clip end can use (render._ramp draws them): linear, equal power,
#: exponential (slow start), logarithmic (fast start) and S-curve.
FADE_SHAPES = ("linear", "power", "exp", "log", "scurve")
#: Overlaps longer than this are a deliberate layer, not a seam to crossfade.
MAX_AUTO_CROSSFADE = 2.0


def auto_crossfade(project: Project, clip_ids) -> int:
    """Crossfade each of these clips with any audible neighbour it overlaps on its
    track: the overlap becomes an equal-power fade on both. Returns how many seams."""
    done = 0
    for clip in [c for c in project.clips if c.id in set(clip_ids) and not c.mute]:
        c0, c1 = span_seconds(project, clip)
        for other in project.clips_on(clip.track_id):
            if other.id == clip.id or other.mute:
                continue
            o0, o1 = span_seconds(project, other)
            overlap = min(c1, o1) - max(c0, o0)
            if not (0.0 < overlap <= MAX_AUTO_CROSSFADE):
                continue
            if c0 <= o0 and c1 < o1:              # clip, then other
                first, second = clip, other
            elif o0 <= c0 and o1 < c1:            # other, then clip
                first, second = other, clip
            else:
                continue                          # one inside the other: a layer
            first.fade_out, first.fade_out_shape = overlap, POWER
            second.fade_in, second.fade_in_shape = overlap, POWER
            _clamp_fades(project, first)
            _clamp_fades(project, second)
            done += 1
    return done


def slip(project: Project, clip_id: str, delta_seconds: float) -> bool:
    """Move the audio inside a clip; the clip itself stays where it is.

    The window into the take slides by ``delta_seconds`` (positive: later audio
    shows in the same place), clamped so it never runs off either end of the
    take. Hand edits are keyed by take time, so they stay with their notes.
    """
    clip = project.clip_by_id(clip_id)
    if clip is None:
        return False
    length = take_length(project, clip)
    start, end = clip.source_start, source_end(project, clip)
    width = end - start
    if length <= 0 or width <= 0:
        return False
    new_start = min(max(0.0, start + float(delta_seconds)), max(0.0, length - width))
    if abs(new_start - start) < 1e-6:
        return False
    _shift_clip_time(clip, new_start - start, targets=False)
    clip.source_start = new_start
    clip.source_end = new_start + width
    return True


def silence_under(project: Project, track_id: str, a_t: float, b_t: float,
                  keep: set[str] | None = None, section_id: str = "",
                  remove: bool = False) -> int:
    """Silence ``[a_t, b_t)`` (song seconds) of whatever else sounds on a part.

    For a new take landing on a clip that is not one of its section's takes --
    a whole-song clip with no section, or a clip from another section reaching
    into this one -- so the old singing is not heard underneath the new. Only
    the covered stretch goes quiet: the clip is split at the edges (with the
    usual short split crossfade) and the middle piece muted, so the rest of it
    keeps playing. Clips of ``section_id`` itself are left to the caller (they
    are muted whole, as take lanes). ``remove``: delete the covered pieces
    instead of muting them (recording in Replace mode). Returns how many pieces
    were muted or removed.
    """
    keep = keep or set()
    tm = project.score.tempo_map
    muted = 0
    for clip in list(project.clips_on(track_id)):
        if clip.mute or clip.id in keep or (section_id and clip.section_id == section_id):
            continue
        c0, c1 = span_seconds(project, clip)
        if c1 <= a_t + 1e-9 or c0 >= b_t - 1e-9:
            continue
        if c0 >= a_t - 1e-9 and c1 <= b_t + 1e-9:
            clip.mute = True                                  # wholly covered
            if remove:
                project.clips.remove(clip)
            muted += 1
            continue
        target = clip
        if c0 < a_t:
            right = split(project, clip.id, tm.time_to_beat(a_t))
            if right is None:
                continue
            target = right
        if c1 > b_t:
            tail = split(project, target.id, tm.time_to_beat(b_t))
            if tail is None and target is clip:
                continue
        target.mute = True
        if remove and target in project.clips:
            project.clips.remove(target)
        muted += 1
    return muted


def duplicate(project: Project, clip_ids: list[str],
              at_beat: float | None = None) -> list[Clip]:
    """Copy clips. With no position, each copy lands straight after the group."""
    originals = sorted(
        (c for c in project.clips if c.id in set(clip_ids)), key=lambda c: c.start_beat
    )
    if not originals:
        return []
    first = originals[0].start_beat
    last_end = max(project.clip_end_beat(c) for c in originals)
    anchor = last_end if at_beat is None else max(0.0, at_beat)

    copies = []
    for clip in originals:
        twin = copy.deepcopy(clip)
        twin.id = new_id("clip")
        twin.start_beat = anchor + (clip.start_beat - first)
        project.clips.append(twin)
        copies.append(twin)
    return copies


def delete(project: Project, clip_ids: list[str]) -> int:
    wanted = set(clip_ids)
    before = len(project.clips)
    project.clips = [c for c in project.clips if c.id not in wanted]
    return before - len(project.clips)


def set_fades(project: Project, clip_id: str, fade_in: float | None = None,
              fade_out: float | None = None) -> bool:
    clip = project.clip_by_id(clip_id)
    if clip is None:
        return False
    if fade_in is not None:
        clip.fade_in = float(fade_in)
    if fade_out is not None:
        clip.fade_out = float(fade_out)
    _clamp_fades(project, clip)
    return True


# --------------------------------------------------------------------------
# Comping
# --------------------------------------------------------------------------
def take_span_seconds(project: Project, take_id: str) -> tuple[float, float]:
    """Where a take's usable audio sits in song time (latency already removed)."""
    take = project.take_by_id(take_id)
    if take is None:
        return (0.0, 0.0)
    tm = project.score.tempo_map
    latency = take.latency_samples / float(take.sample_rate or 1)
    origin = tm.beat_to_time(take.start_beat)
    preroll = max(0.0, float(getattr(take, "preroll", 0.0) or 0.0))
    return origin + preroll, origin + max(preroll, take.duration - latency)


def comp(project: Project, track_id: str, take_id: str, start_beat: float,
         end_beat: float, crossfade: float = COMP_CROSSFADE) -> Clip | None:
    """Use ``take`` for ``[start_beat, end_beat)`` on a part, crossfading at the seams.

    Whatever was sounding there is carved away -- trimmed back, split round
    the hole, or removed if it lay wholly inside -- and a new clip from the
    chosen take fills the gap. The seams overlap by ``crossfade`` with
    equal-power curves. Tuning settings carry over from the clip that was
    there, so a comp does not silently undo the pitch work.
    """
    take = project.take_by_id(take_id)
    if take is None or end_beat <= start_beat:
        return None
    tm = project.score.tempo_map
    half = max(0.0, crossfade) / 2.0
    a_t = tm.beat_to_time(start_beat)
    b_t = tm.beat_to_time(end_beat)

    take_lo, take_hi = take_span_seconds(project, take_id)
    lo_t = max(a_t - half, take_lo)
    hi_t = min(b_t + half, take_hi)
    if hi_t - lo_t < MIN_CLIP_SECONDS:
        return None
    latency = take.latency_samples / float(take.sample_rate or 1)

    preroll = max(0.0, float(getattr(take, "preroll", 0.0) or 0.0))

    def take_time(song_t: float) -> float:
        return latency + preroll + (song_t - take_lo)

    from . import warp

    # The take's beat map, read before the carving below can delete the clip it
    # is on (comping a take over the stretch it already covers).
    same_take = [c for c in project.clips if c.take_id == take_id and warp.warped(c)]
    same_take.sort(key=lambda c: c.track_id != track_id)

    template: Clip | None = None
    for clip in list(project.clips_on(track_id)):
        if clip.mute:
            continue
        c0, c1 = span_seconds(project, clip)
        if c1 <= a_t or c0 >= b_t:
            continue
        template = template or clip

        if c0 >= a_t - 1e-9 and c1 <= b_t + 1e-9:
            delete(project, [clip.id])                   # wholly covered
            continue

        if c0 < a_t and c1 > b_t:                         # the hole is inside it
            right = split(project, clip.id, tm.time_to_beat(b_t), crossfade=0.0)
            if right is not None:
                _seat_start(project, right, b_t - half, crossfade)
            _seat_end(project, clip, a_t + half, crossfade)
        elif c0 < a_t:                                    # overlaps the start
            _seat_end(project, clip, a_t + half, crossfade)
        else:                                             # overlaps the end
            _seat_start(project, clip, b_t - half, crossfade)

    new = Clip(
        id=new_id("clip"),
        track_id=track_id,
        take_id=take_id,
        start_beat=tm.time_to_beat(lo_t),
        source_start=take_time(lo_t),
        source_end=take_time(hi_t),
        fade_in=crossfade if lo_t > take_lo + 1e-6 else 0.005,
        fade_out=crossfade if hi_t < take_hi - 1e-6 else 0.010,
        name=take.name,
    )
    new.fade_in_shape = POWER
    new.fade_out_shape = POWER
    # Follow tempo like the take's other clips: a comped piece that stayed in
    # seconds would play unstretched beside stretched neighbours after a tempo
    # change, and a linear song-to-take mapping reads the wrong stretch of a
    # take recorded before the tempo changed.
    if same_take:
        ref = same_take[0]
        new.follow_tempo = True
        new.source_bpm = ref.source_bpm
        new.warp_markers = copy.deepcopy(ref.warp_markers)
        a_s = warp.take_seconds_at(ref, new.start_beat)
        b_s = warp.take_seconds_at(ref, tm.time_to_beat(hi_t))
        total = float(take.duration or 0.0)
        a_s = max(0.0, a_s)
        b_s = min(b_s, total) if total > 0 else b_s
        if b_s - a_s >= MIN_CLIP_SECONDS:
            # start_beat from the same map, so the pair names one moment
            new.start_beat = float(warp.song_beat(ref, a_s))
            new.source_start, new.source_end = a_s, b_s
    elif warp.default_follow(float(take.duration or 0.0)):
        warp.follow(project, new, True)
    if template is not None:
        new.correction = copy.deepcopy(template.correction)
        new.quantize = copy.deepcopy(template.quantize)
        new.gain_db = template.gain_db
        if template.take_id == take_id:
            # Same performance, so the hand edits still name the same sung
            # notes: they are keyed by time into the take, and the renderer
            # ignores keys the new window does not contain. Comping a take over
            # a stretch it already covered -- "use this take for the section" --
            # otherwise dropped every tuned note, harmony voice, per-note gain
            # and mute on it, silently.
            new.note_edits = copy.deepcopy(template.note_edits)
            new.beat_edits = copy.deepcopy(template.beat_edits)
            new.beat_quantize = template.beat_quantize
            new.beat_division = template.beat_division
            new.beat_swing = template.beat_swing
        # A different take is a different performance: its note keys would name
        # notes that were never sung here, so the new clip starts with none.
    _clamp_fades(project, new)
    project.clips.append(new)
    linear_same_take_seams(project, new)
    return new


def _take_seconds_at(project: Project, clip: Clip, song_t: float) -> float:
    """Where in its take a clip is playing at song time ``song_t``."""
    if getattr(clip, "follow_tempo", False):
        from . import warp

        return float(warp.take_seconds_at(clip, project.score.tempo_map.time_to_beat(song_t)))
    start, _end = span_seconds(project, clip)
    return clip.source_start + (song_t - start)


def linear_same_take_seams(project: Project, clip: Clip) -> int:
    """Make any seam between ``clip`` and a neighbour cut from the same stretch of
    the same take a *linear* crossfade over exactly their overlap.

    Comping puts equal-power curves on its seams, which is right between two
    different performances but adds 3 dB where a take meets itself -- which is
    what promoting or cycling to the take already playing next door makes (Take 2
    over 20..24 beside Take 2 over 24..32 swelled at beat 24). Linear curves over
    the same span sum back to exactly the take. Returns how many seams it set.
    """
    if clip.mute or not clip.take_id:
        return 0
    c0, c1 = span_seconds(project, clip)
    done = 0
    for other in project.clips_on(clip.track_id):
        if other is clip or other.mute or other.take_id != clip.take_id:
            continue
        o0, o1 = span_seconds(project, other)
        if o0 < c0 < o1 <= c1:                       # other, then clip
            left, right, a, b = other, clip, c0, o1
        elif c0 < o0 < c1 <= o1:                     # clip, then other
            left, right, a, b = clip, other, o0, c1
        else:
            continue
        overlap = b - a
        if not (0.0 < overlap <= MAX_AUTO_CROSSFADE):
            continue
        mid = (a + b) / 2.0
        if abs(_take_seconds_at(project, left, mid) - _take_seconds_at(project, right, mid)) > 1e-3:
            continue                                 # the same take, but not the same moment of it
        left.fade_out, left.fade_out_shape = overlap, LINEAR
        right.fade_in, right.fade_in_shape = overlap, LINEAR
        done += 1
    return done


def _seat_end(project: Project, clip: Clip, song_t: float, crossfade: float) -> None:
    tm = project.score.tempo_map
    trim(project, clip.id, "end", tm.time_to_beat(song_t))
    clip.fade_out = crossfade
    clip.fade_out_shape = POWER
    _clamp_fades(project, clip)


def _seat_start(project: Project, clip: Clip, song_t: float, crossfade: float) -> None:
    tm = project.score.tempo_map
    trim(project, clip.id, "start", tm.time_to_beat(song_t))
    clip.fade_in = crossfade
    clip.fade_in_shape = POWER
    _clamp_fades(project, clip)


def used_spans(project: Project, track_id: str, take_id: str) -> list[tuple[float, float]]:
    """Beat ranges where a take is currently audible on a part -- for drawing."""
    out = []
    for clip in project.clips_on(track_id):
        if clip.take_id == take_id and not clip.mute:
            out.append((clip.start_beat, project.clip_end_beat(clip)))
    return out
