"""Constants, small value types and helpers shared by the Studio and its parts."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from ..dsp.render import RenderResult

Listener = Callable[[str], None]

#: Seconds of silence played past the end of the song before the transport stops
#: itself. Matches ``RenderRequest.tail_seconds``, which is what the mix actually
#: has after the last note, so a reverb is heard out rather than cut.
PLAY_TAIL_SECONDS = 2.0
#: Play from at or past the end of the song runs on this many bars (writing new material).
PLAY_PAST_END_BARS = 16

#: Wait for this much quiet before rendering. Dragging a fader emits a change
#: per pixel; without this each one queues a full pass over the song.
RENDER_DEBOUNCE = 0.18

#: Only bother with a focused pass when the song is long enough for the full
#: one to be noticeable.
FOCUS_MIN_SONG_BEATS = 64.0

#: How far a beatbox hit may be slid by hand, either way, in seconds.
MAX_HIT_SLIDE = 0.5

#: Write the project out this long after the last edit. Tuning decisions are
#: the work; losing an hour of them to a crash is not acceptable.
AUTOSAVE_SECONDS = 6.0

#: How long a freshly opened stream needs before its latency figures mean
#: anything. Anything measured inside this window is settling, not real.
WARMUP_SECONDS = 1.2


@dataclass
class AudioStatus:
    ready: bool = False
    message: str = "audio not started"
    warning: str = ""
    sample_rate: int = 48000
    block_size: int = 256
    input_name: str = ""
    output_name: str = ""
    exclusive: bool = True
    #: ASIO reports true latency by specification; the Windows APIs estimate it.
    trustworthy: bool = False


@dataclass
class RenderState:
    running: bool = False
    progress: float = 0.0
    message: str = ""
    generation: int = 0
    last_result: RenderResult | None = None
    warnings: list[str] = field(default_factory=list)




def _as_enum(current, value):
    """``value`` as the enum the field holds.

    A Qt combo box hands a str-Enum item back as a plain ``str``. It compares
    equal, but the DSP tests modes with ``is``, so stored as it came "Off" still
    quantized and "Written part" fell through to the grid.
    """
    if isinstance(current, Enum) and not isinstance(value, type(current)):
        try:
            return type(current)(value)
        except ValueError:
            return value
    return value


MIDI_NEEDS_REALTIME = ("Playing and recording a MIDI keyboard needs the real-time engine "
                       "(Audio > Audio settings > Engine)")


def _upgrade_project(project) -> None:
    """Bring a song saved by an older Acapella Studio up to date, in place (nothing is lost).

    Instrument parts from before polyphony existed play chords too.
    """
    for track in project.tracks:
        inst = getattr(track, "instrument", None)
        if inst is not None and not getattr(inst, "id", ""):
            inst.id = f"inst-{track.id}"           # stable: the same id every time it loads
        if getattr(track, "kind", "voice") == "instrument":
            part = project.part_for_track(track)
            if part is not None and not getattr(part, "polyphonic", False):
                part.polyphonic = True


class _RealtimeDone(Exception):
    """The real-time engine handled this pass; skip the classic mix render."""


def _allow_foreground() -> None:
    """Let the audio server bring the plug-in window it is about to open to the front
    (Windows lets only the foreground process do that, or one it allows)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.user32.AllowSetForegroundWindow(-1)        # ASFW_ANY
    except Exception:  # noqa: BLE001
        pass


def _short_fades(audio, sample_rate, ms: float = 6.0):
    """Taper both ends so an audition never clicks. Mono or stereo."""
    audio = np.array(audio, dtype=np.float32, copy=True)
    n = len(audio)
    edge = min(n // 2, max(1, int(sample_rate * ms / 1000.0)))
    if edge <= 1:
        return audio
    ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
    if audio.ndim > 1:
        ramp = ramp[:, None]                 # broadcast across channels
    audio[:edge] *= ramp
    audio[-edge:] *= ramp[::-1]
    return audio


def _clip_cache_state(clip) -> tuple:
    """What a clip edit can change that the clip's cached audio is keyed on.

    Written out here rather than asked of the renderer, because the question is
    not "what is this clip's key" but "can the entry this clip had still be
    asked for": move, trim, split, duplicate, comp and fades touch exactly these
    fields, and if none of them moved there is nothing to drop.
    """
    return (
        clip.take_id, clip.track_id,
        round(float(clip.source_start), 9), round(float(clip.source_end), 9),
        round(float(clip.start_beat), 9), round(float(clip.gain_db), 6),
        round(float(clip.fade_in), 9), round(float(clip.fade_out), 9),
        clip.fade_in_shape, clip.fade_out_shape,
    )


def _safe(name: str) -> str:
    cleaned = "".join(c for c in name if c.isalnum() or c in " -_").strip()
    return cleaned.replace(" ", "_") or "part"


# --------------------------------------------------------------------------
# Moving the song: what to do with the things that fall off the front
#
# All three of these used to be clamped with ``max(0.0, beat + shift)``, which
# keeps a marker or a point that the shift put *before* the song and seats it on
# beat 0 -- where it is not merely in the wrong place but overrides whatever was
# genuinely there. See Studio._shift_song.
# --------------------------------------------------------------------------
def _shifted_markers(markers, beats: float):
    """Markers moved by ``beats``; ones pushed before the song start are gone."""
    kept = []
    for marker in markers:
        marker.beat += beats
        if marker.beat > -1e-9:
            marker.beat = max(0.0, marker.beat)
            kept.append(marker)
    return kept


def _shifted_tempo(events, beats: float):
    """Tempo events moved by ``beats``, with the tempo at the new origin kept.

    The event on beat 0 stays on beat 0 whichever way the song moves: with
    silence added in front, the opening tempo is the one that silence is
    counted in. Moving the song back, the event that was last in force at the
    new origin becomes that beat-0 event, instead of every earlier one piling
    up on beat 0 for ``TempoMap._segments`` to resolve by taking whichever
    sorted last.
    """
    at_origin = None
    kept = []
    for event in sorted(events, key=lambda e: e.beat):
        moved = event.beat if event.beat <= 1e-9 else event.beat + beats
        if moved <= 1e-9:
            at_origin = event
            continue
        event.beat = moved
        kept.append(event)
    if at_origin is None:
        return kept
    at_origin.beat = 0.0
    return [at_origin] + kept


def _shifted_automation(points, beats: float):
    """Automation points moved by ``beats``, with the value at the new origin kept.

    A point pushed off the front is dropped, and the value the lane was *at*
    there is re-seated on beat 0 -- interpolated, not copied from the last point
    before it, so a ride that was halfway through its fade still starts halfway
    through it.
    """
    ordered = sorted(points, key=lambda p: p.beat)
    before = [p for p in ordered if p.beat + beats <= 1e-9]
    after = [p for p in ordered if p.beat + beats > 1e-9]
    seat = before[-1] if before else None
    if seat is not None:
        # The old beat that the new beat 0 corresponds to.
        seat.value = _lane_value(seat, after[0] if after else None, -beats)
    for point in after:
        point.beat = max(0.0, point.beat + beats)
    if seat is None:
        return after
    seat.beat = 0.0
    return [seat] + after


def first_music_beat(project) -> float:
    """Where the song's material begins: the first written note or unmuted recording or pattern."""
    starts = [n.start_beat for p in project.score.parts for n in p.notes]
    starts += [c.start_beat for c in project.clips if not c.mute]
    starts += [c.start_beat for c in project.pattern_clips if not c.mute]
    return max(0.0, min(starts)) if starts else 0.0


def shift_song(project, beats: float) -> None:
    """Move everything in the song by ``beats``, keeping it all together (see Studio._shift_song)."""
    tm = project.score.tempo_map
    for part in project.score.parts:
        for note in part.notes:
            note.start_beat += beats
            note.end_beat += beats
    project.score.markers = _shifted_markers(project.score.markers, beats)
    tm.events = _shifted_tempo(tm.events, beats)
    for clip in project.clips:
        clip.start_beat += beats
    for take in project.takes:
        take.start_beat += beats
    for placement in project.pattern_clips:
        placement.start_beat = max(0.0, placement.start_beat + beats)
    # A section that would end before bar 1 has nothing left in the song. Squeezed into the
    # first quarter beat instead, it overlapped the section that really starts there.
    gone = {s.id for s in project.sections if s.end_beat + beats <= 1e-6}
    if gone and len(gone) < len(project.sections):
        project.sections = [s for s in project.sections if s.id not in gone]
        for section_id in gone:
            project.progress.pop(section_id, None)
    for section in project.sections:
        section.start_beat = max(0.0, section.start_beat + beats)
        section.end_beat = max(section.start_beat + 0.25, section.end_beat + beats)
    items = sorted(project.sections, key=lambda sec: sec.start_beat)
    if items and beats > 0:
        items[0].start_beat = 0.0          # the silence belongs to the first section
    for track in project.tracks:
        for param, points in list((track.automation or {}).items()):
            track.automation[param] = _shifted_automation(points, beats)
    if gone:
        from . import sections

        sections.reassign_clips(project)
    settings = project.settings
    settings.loop_start_beat = max(0.0, settings.loop_start_beat + beats)
    settings.loop_end_beat = max(0.0, settings.loop_end_beat + beats)


def bar_one_on_beat_zero(project) -> float:
    """Bar 1 starts on beat 0, and nothing in the song comes before it. Returns how far the song moved.

    The ruler, the piano roll and every editor start at bar 1, so a bar grid whose bar 1 sat later than
    beat 0 (``TempoMap.bar_origin_beat`` > 0: a MIDI pickup, a count-in, the old Arrange wizard's lead-in
    bar) left music in a "bar 0" in front of the song. Instead the song moves -- notes, takes, tempo,
    sections, automation together -- so the old bar 1 lands on a bar line and anything that was before it
    (a pickup) becomes the end of a whole bar 1: "1 2 [3 4] | 1 2 3 4". Musically nothing changes.
    """
    import math

    tm = project.score.tempo_map
    origin = float(getattr(tm, "bar_origin_beat", 0.0))
    if abs(origin) < 1e-9:
        tm.bar_origin_beat = 0.0
        return 0.0
    span = tm.beats_per_bar(0)
    first = min(first_music_beat(project), origin)
    bars_before = max(0, math.ceil((origin - first) / span - 1e-9))   # whole bars the pickup needs
    shift = bars_before * span - origin
    tm.bar_origin_beat = 0.0
    if bars_before:
        for sig in tm.signatures:                  # a meter change counted from the old bar 1
            if sig.bar > 0:
                sig.bar += bars_before
    if abs(shift) > 1e-9:
        shift_song(project, shift)
    return shift


def _lane_value(low, high, beat: float) -> float:
    """The value of the line from ``low`` to ``high`` at ``beat``."""
    if high is None or high.beat - low.beat <= 1e-9 or beat <= low.beat:
        return float(low.value)
    if beat >= high.beat:
        return float(high.value)
    fraction = (beat - low.beat) / (high.beat - low.beat)
    return float(low.value) + (float(high.value) - float(low.value)) * fraction
