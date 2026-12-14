"""Comping: picking which take plays where, a stretch at a time.

The track's own lane is the comp: the audible clips, each cut from some take. The
take lanes under it show every take whole. These are the gestures on top of
``clip_edit.comp`` (which does the carving and the crossfades):

* **promote** -- click a take lane: that take now plays over the comp segment
  under the click (the stretch one audible clip covers), as far as it was sung.
* **cycle** -- Ctrl+Up / Ctrl+Down: the segment under the playhead switches to the
  previous / next take that covers it, so you can audition takes in place.
* **whole** -- double-click a take lane: the whole take plays, wherever it reaches.
* **seam** -- Alt-drag where two comp segments meet: a longer or shorter crossfade.

All of them change clips only; the takes on disk are never touched. Studio wraps
each as one undo step.
"""
from __future__ import annotations

from . import clip_edit
from .model import Clip, Project

#: A seam is two audible clips meeting within this many seconds.
SEAM_TOLERANCE = 0.25
#: Crossfades a seam drag can set, seconds.
MIN_XFADE, MAX_XFADE = 0.005, 1.0


def segments(project: Project, track_id: str) -> list[tuple[float, float, Clip]]:
    """The comp: (start beat, end beat, clip) of every audible clip, in order."""
    out = []
    for clip in project.clips_on(track_id):
        if clip.mute:
            continue
        out.append((clip.start_beat, project.clip_end_beat(clip), clip))
    out.sort(key=lambda s: (s[0], s[1]))
    return out


def segment_at(project: Project, track_id: str, beat: float):
    """The comp segment playing at ``beat`` (the later one where two overlap), or None."""
    hit = None
    for a, b, clip in segments(project, track_id):
        if a - 1e-9 <= beat < b:
            hit = (a, b, clip)
    return hit


def take_span_beats(project: Project, take_id: str) -> tuple[float, float]:
    tm = project.score.tempo_map
    lo, hi = clip_edit.take_span_seconds(project, take_id)
    return tm.time_to_beat(lo), tm.time_to_beat(hi)


def candidates(project: Project, track_id: str, a: float, b: float) -> list:
    """The track's takes that were sung over any of [a, b), oldest first."""
    out = []
    for take in project.takes_for(track_id):
        lo, hi = take_span_beats(project, take.id)
        if min(hi, b) - max(lo, a) > 1e-3:
            out.append(take)
    return out


def _span_for(project: Project, track_id: str, take_id: str, beat: float):
    """What promoting ``take`` at ``beat`` covers: the comp segment there, else the
    gap between the neighbouring segments -- either way only as far as the take."""
    lo, hi = take_span_beats(project, take_id)
    seg = segment_at(project, track_id, beat)
    if seg is not None:
        a, b = seg[0], seg[1]
    else:
        a, b = lo, hi
        for s_a, s_b, _clip in segments(project, track_id):
            if s_b <= beat:
                a = max(a, s_b)
            elif s_a > beat:
                b = min(b, s_a)
    a, b = max(a, lo), min(b, hi)
    return (a, b) if b - a > 1e-3 else None


def promote(project: Project, track_id: str, take_id: str, beat: float) -> Clip | None:
    """Click a take lane at ``beat``: that take plays over the segment there."""
    span = _span_for(project, track_id, take_id, beat)
    if span is None:
        return None
    return clip_edit.comp(project, track_id, take_id, span[0], span[1])


def whole(project: Project, track_id: str, take_id: str) -> Clip | None:
    """Double-click a take lane: the whole take plays."""
    lo, hi = take_span_beats(project, take_id)
    if hi - lo <= 1e-3:
        return None
    return clip_edit.comp(project, track_id, take_id, lo, hi)


def cycle(project: Project, track_id: str, beat: float, step: int = 1) -> Clip | None:
    """Ctrl+Up / Ctrl+Down: the segment at ``beat`` switches to the next take over it."""
    seg = segment_at(project, track_id, beat)
    if seg is None:
        return None
    a, b, clip = seg
    takes = candidates(project, track_id, a, b)
    if len(takes) < 2:
        return None
    ids = [t.id for t in takes]
    index = ids.index(clip.take_id) if clip.take_id in ids else -1
    nxt = takes[(index + (1 if step >= 0 else -1)) % len(takes)]
    lo, hi = take_span_beats(project, nxt.id)
    a2, b2 = max(a, lo), min(b, hi)
    if b2 - a2 <= 1e-3:
        return None
    return clip_edit.comp(project, track_id, nxt.id, a2, b2)


def seam_at(project: Project, track_id: str, beat: float, tolerance_beats: float = 0.5):
    """The two comp segments meeting nearest ``beat``: (left clip, right clip, seam
    seconds), or None."""
    tm = project.score.tempo_map
    segs = segments(project, track_id)
    best = None
    for (a0, b0, left), (a1, b1, right) in zip(segs, segs[1:]):
        l_end = tm.beat_to_time(b0)
        r_start = tm.beat_to_time(a1)
        if r_start - l_end > SEAM_TOLERANCE:
            continue                                     # a gap, not a seam
        seam = (l_end + r_start) / 2.0
        distance = abs(tm.time_to_beat(seam) - beat)
        if distance <= tolerance_beats and (best is None or distance < best[0]):
            best = (distance, left, right, seam)
    return None if best is None else best[1:]


def set_seam_crossfade(project: Project, track_id: str, beat: float, seconds: float) -> bool:
    """Alt-drag a seam: crossfade the two segments over ``seconds`` round it."""
    found = seam_at(project, track_id, beat)
    if found is None:
        return False
    left, right, seam = found
    xf = min(MAX_XFADE, max(MIN_XFADE, float(seconds)))
    half = xf / 2.0
    clip_edit._seat_end(project, left, seam + half, xf)
    clip_edit._seat_start(project, right, seam - half, xf)
    clip_edit.linear_same_take_seams(project, right)     # a take meeting itself sums linearly
    return True


def seam_crossfade(project: Project, track_id: str, beat: float) -> float | None:
    """The crossfade at the seam nearest ``beat``, seconds."""
    found = seam_at(project, track_id, beat)
    if found is None:
        return None
    left, right, _seam = found
    return max(left.fade_out, right.fade_in)


#: Lightness steps for a track's takes, around its own colour: lighter and darker in turn, the
#: biggest differences first, so takes 1-4 are easy to tell apart and all still read as the track's.
_SHADE_STEPS = (0.0, 0.16, -0.14, 0.28, -0.24, 0.08, -0.07, 0.22, -0.19, 0.34)


def track_shades(colour: str, count: int) -> list[str]:
    """``count`` shades of one colour: the same hue, lighter and darker, with a little saturation change
    so neighbours stay distinct. Shade 0 is the colour itself."""
    import colorsys

    text = (colour or "#8B5CFF").lstrip("#")
    try:
        r, g, b = (int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        r, g, b = 0.55, 0.36, 1.0
    h, light, sat = colorsys.rgb_to_hls(r, g, b)
    out = []
    for i in range(count):
        step = _SHADE_STEPS[i % len(_SHADE_STEPS)] + 0.03 * (i // len(_SHADE_STEPS))
        lit = min(0.86, max(0.22, light + step))
        sat2 = min(1.0, max(0.25, sat * (0.85 if step > 0.2 else 1.0)))
        rr, gg, bb = colorsys.hls_to_rgb(h, lit, sat2)
        out.append("#%02x%02x%02x" % (round(rr * 255), round(gg * 255), round(bb * 255)))
    return out


def source_colours(project: Project, track_id: str) -> dict[str, str]:
    """A colour per take on a track, so the comp row shows where each bit came from: shades of the
    track's own colour (an orange track's takes are lighter and darker oranges), so every take clearly
    belongs to its track. A colour picked for a take by hand still wins."""
    track = project.track_by_id(track_id)
    takes = project.takes_for(track_id)
    shades = track_shades(getattr(track, "color", "") or "#8B5CFF", len(takes))
    return {take.id: (getattr(take, "colour", "") or shades[i]) for i, take in enumerate(takes)}


def passes_filter(take, take_filter: str) -> bool:
    """Is this take shown under a track's take filter ("all", "flagged", "3")?"""
    if not take_filter or take_filter == "all":
        return True
    if take_filter == "flagged":
        return bool(getattr(take, "flagged", False))
    try:
        return int(getattr(take, "rating", 0) or 0) >= int(take_filter)
    except ValueError:
        return True
