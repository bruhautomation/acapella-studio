"""Turning a pattern and where it has been painted into audio.

One rule matters more than the rest, and it was learned elsewhere in this
renderer three times over: a windowed render has to produce exactly what the
same stretch of a full render would. So a hit that starts just before the window
and rings on into it is still rendered. Skipping hits by their start time would
drop the tail of every open hat that began a moment before you pressed play.

Quantizing happens here, at playback, and is never written back into the hits.
That is what lets the grid, the swing and the strength change after the take.
"""
from __future__ import annotations

import zlib

import numpy as np

from ..core.model import DrumHit, Pattern, PatternClip
from ..core.timebase import TempoMap
from . import drums
from .beatbox import Grid


#: The beatbox kit as notes (General MIDI drum pitches), for "kit" patterns: the
#: step sequencer's kit rows, which the piano roll shows and edits as notes.
KIT_PITCH = {"kick": 36, "snare": 38, "hat": 42, "open_hat": 46}
PITCH_KIT = {p: lane for lane, p in KIT_PITCH.items()}


def plays(item_id: str, repeat: int, probability: float) -> bool:
    """Does an item with this probability sound on this pass of the loop?

    Decided by a hash of the item and the pass rather than a random draw, so a
    windowed render and a full one agree, a re-render of an unchanged pattern is
    identical (and cached), and two passes still differ.
    """
    p = float(probability)
    if p >= 1.0 - 1e-9:
        return True
    if p <= 1e-9:
        return False
    roll = zlib.crc32(f"{item_id}:{int(repeat)}".encode()) / 4294967296.0
    return roll < p


def row_gain(pattern: Pattern, key: str) -> float:
    """The step sequencer's level for one row of ``pattern`` (key: a pitch as
    text, or a drum lane), 0 when muted or soloed out. Rows not in the mix play
    at full level, as every pattern made outside the sequencer does."""
    if getattr(pattern, "solo_elsewhere", False):
        return 0.0
    mix = getattr(pattern, "row_mix", None) or {}
    if not mix:
        return 1.0
    soloed = any(m.get("solo") for m in mix.values())
    row = mix.get(key) or mix.get("*")
    if row is None:
        return 0.0 if soloed else 1.0
    if row.get("mute") or (soloed and not row.get("solo")):
        return 0.0
    return float(np.clip(float(row.get("gain", 1.0)), 0.0, 2.0))


def swung(pattern: Pattern, beat: float) -> float:
    """A note written on an odd step of the pattern's grid, pushed by its swing.
    Notes off the grid, and every note of an unswung pattern, are left alone."""
    amount = float(getattr(pattern, "swing", 0.0) or 0.0)
    if abs(amount) < 1e-9:
        return beat
    step = 4.0 / max(1, int(pattern.grid_division))
    index = beat / step
    k = int(round(index))
    if abs(index - k) > 1e-6 or k % 2 == 0:
        return beat
    return beat + step * float(np.clip(amount, -0.5, 0.5))


def grid_for(pattern: Pattern) -> Grid:
    return Grid(
        division=int(pattern.grid_division),
        strength=float(pattern.strength),
        swing=float(pattern.swing),
    )


def step_count(pattern: Pattern) -> int:
    """How many grid steps one pass of the pattern holds."""
    grid = grid_for(pattern)
    return max(1, int(round(pattern.length_beats / grid.step)))


def in_span(pattern: Pattern, beat: float) -> bool:
    """Is this performed beat part of one pass of the pattern?

    From just under half a step before the downbeat -- a hit sung a hair early
    belongs to beat one -- to the end. Anything outside is kept but not played,
    which is what makes resizing safe: shortening a two-bar pattern to one hides
    bar two rather than folding it onto bar one, and lengthening it again brings
    bar two back exactly as it was.

    Strictly inside at both ends. A hit exactly half a step early is equally
    near two lines, and the grid would settle that tie toward the earlier one.
    """
    half = grid_for(pattern).step / 2.0
    return -half < beat < pattern.length_beats


def beat_owner(beat: float) -> int:
    """The beat a performed position belongs to for per-beat grids: a hit up to
    a 32nd early is the next beat's downbeat."""
    return int(np.floor(float(beat) + 0.125))


def target(pattern: Pattern, beat: float) -> float:
    """Where a performed hit sounds, before wrapping into the loop.

    Its beat's own grid when the beat has one (``pattern.beat_grids``: a triplet
    or a 32nd-note fill), the pattern's grid otherwise; pulled toward the line
    by the pattern's strength either way.
    """
    grids = getattr(pattern, "beat_grids", None) or {}
    if grids:
        owner = beat_owner(beat)
        per = grids.get(owner)
        if per:
            line = owner + round((float(beat) - owner) * int(per)) / float(int(per))
            strength = float(np.clip(pattern.strength, 0.0, 1.0))
            return float(beat) + (line - float(beat)) * strength
    return grid_for(pattern).quantize(float(beat))


def cells(pattern: Pattern) -> list[tuple[float, float]]:
    """The editor's columns for one pass: (start, end) in beats.

    The pattern's grid, except in beats that have their own (``beat_grids``),
    which are cut into that many columns instead -- three for a triplet beat.
    """
    length = pattern.length_beats
    grid = grid_for(pattern)
    grids = getattr(pattern, "beat_grids", None) or {}
    out: list[tuple[float, float]] = []
    if not grids:
        steps = step_count(pattern)
        return [(k * grid.step, min(length, (k + 1) * grid.step)) for k in range(steps)]
    beat = 0
    while beat < length - 1e-9:
        per = grids.get(beat)
        if per:
            width = 1.0 / int(per)
            out.extend((beat + i * width, beat + (i + 1) * width) for i in range(int(per)))
        else:
            k = int(round(beat / grid.step))
            while k * grid.step < min(beat + 1.0, length) - 1e-9:
                out.append((k * grid.step, min(length, (k + 1) * grid.step)))
                k += 1
        beat += 1
    return out


def cell_of(pattern: Pattern, beat: float, columns: list[tuple[float, float]] | None = None) -> int:
    """The column a performed hit is drawn in: the one holding its grid line."""
    columns = columns if columns is not None else cells(pattern)
    if not columns:
        return 0
    length = pattern.length_beats
    grids = getattr(pattern, "beat_grids", None) or {}
    owner = beat_owner(beat)
    per = grids.get(owner) if grids else None
    if per:
        line = owner + round((float(beat) - owner) * int(per)) / float(int(per))
    else:
        grid = grid_for(pattern)
        line = grid.nearest(float(beat)) * grid.step
    line = line % length if length > 0 else line
    starts = [a for a, _b in columns]
    index = int(np.searchsorted(starts, line + 1e-6) - 1)
    return max(0, min(len(columns) - 1, index))


def cell_line(pattern: Pattern, index: int,
              columns: list[tuple[float, float]] | None = None) -> float:
    """Where a hit painted into one editor column is performed.

    The column's own start in a beat with a grid of its own (a triplet), the
    pattern's grid line otherwise -- which is the *swung* line when it swings.
    """
    columns = columns if columns is not None else cells(pattern)
    start = columns[max(0, min(len(columns) - 1, int(index)))][0]
    grids = getattr(pattern, "beat_grids", None) or {}
    if grids.get(int(np.floor(start + 1e-9))):
        return float(start)
    grid = grid_for(pattern)
    return float(grid.line(int(round(start / grid.step))))


def loop_position(pattern: Pattern, beat: float) -> float:
    """Where a performed hit sounds within one pass of the loop, in beats.

    A hit belongs to its nearest grid line, and it is that *line* which is
    wrapped into the loop, not the raw beat. So a "b" performed a hair before
    the downbeat plays on the downbeat, where wrapping the beat itself would
    send it to the very end of the pattern.
    """
    grid = grid_for(pattern)
    length = pattern.length_beats
    grids = getattr(pattern, "beat_grids", None) or {}
    if grids and grids.get(beat_owner(beat)):
        owner = beat_owner(beat)
        per = int(grids[owner])
        line = owner + round((float(beat) - owner) * per) / float(per)
        residual = target(pattern, beat) - line
        wrapped = (line % length if length > 0 else line) + residual
        return float(min(max(wrapped, 0.0), length - 1e-9))
    line = grid.nearest(beat)
    residual = grid.quantize(beat) - grid.line(line)
    wrapped = grid.line(line % step_count(pattern)) + residual
    return float(min(max(wrapped, 0.0), length - 1e-9))


def positions(pattern: Pattern, clip_length_beats: float) -> list[tuple[float, str, float]]:
    """Every hit a placement plays: (beats from the clip's start, lane, velocity).

    The pattern repeats for as long as the placement runs; a placement shorter
    than the pattern stops triggering hits at its end.
    """
    return [(b, lane, v) for b, lane, v, _p, _l in events(pattern, clip_length_beats)]


def events(pattern: Pattern, clip_length_beats: float) -> list[tuple[float, str, float, float, float]]:
    """:func:`positions`, with each hit's pitch (semitones) and length (beats, 0 = natural)."""
    length = pattern.length_beats
    kit = getattr(pattern, "kind", "drums") == "kit"
    notes = (getattr(pattern, "notes", None) or []) if kit else []
    if length <= 0 or clip_length_beats <= 0 or not (pattern.hits or notes):
        return []
    # (position, lane, velocity, id, probability, pitch, length)
    lanes = set(pattern.lane_ids()) if hasattr(pattern, "lane_ids") else set(drums.LANES)
    once = [
        (loop_position(pattern, hit.beat), hit.lane,
         float(np.clip(hit.velocity, 0.0, 1.0)) * row_gain(pattern, hit.lane),
         hit.id, float(getattr(hit, "probability", 1.0)),
         float(getattr(hit, "pitch", 0.0) or 0.0), float(getattr(hit, "length", 0.0) or 0.0))
        for hit in pattern.hits
        if hit.lane in lanes and in_span(pattern, hit.beat)
    ]
    for note in notes:
        lane = PITCH_KIT.get(int(note.pitch))
        if lane is None or not (0.0 <= note.start_beat < length - 1e-9):
            continue
        level = float(np.clip((getattr(note, "velocity", 96) or 96) / 127.0, 0.0, 1.0))
        once.append((min(swung(pattern, float(note.start_beat)), length - 1e-9), lane,
                     level * row_gain(pattern, str(int(note.pitch))), note.id,
                     float(getattr(note, "probability", 1.0)), 0.0, 0.0))
    out: list[tuple[float, str, float, float, float]] = []
    for n in range(int(np.ceil(clip_length_beats / length))):
        for position, lane, velocity, item, chance, pitch, held in once:
            beat = n * length + position
            if velocity <= 0.0 or not plays(item, n, chance):
                continue
            if beat < clip_length_beats - 1e-9:
                out.append((beat, lane, velocity, pitch, held))
    out.sort(key=lambda e: (e[0], e[1]))
    return out


def retune(sound: np.ndarray, semitones: float) -> np.ndarray:
    """A sound played faster or slower to move its pitch, as a sampler does.

    Length changes with it -- a bass hummed a fifth higher is a third shorter --
    which is how a beatboxer's own sound behaves on a sampler and keeps the
    attack's grain intact rather than smearing it with a time-stretch.
    """
    if abs(semitones) < 1e-3 or sound.size < 2:
        return sound
    ratio = float(2.0 ** (float(semitones) / 12.0))
    n = max(2, int(sound.size / ratio))
    positions = np.arange(n) * ratio
    return np.interp(positions, np.arange(sound.size), sound).astype(np.float32)


def held(sound: np.ndarray, frames: int, sample_rate: int) -> np.ndarray:
    """``sound`` made exactly ``frames`` long: cut with a short fade, or -- for a
    held note longer than its sample -- its middle looped with crossfades."""
    frames = max(1, int(frames))
    fade = max(1, min(int(0.012 * sample_rate), frames // 3))
    blend = max(1, int(0.03 * sample_rate))
    if sound.size >= frames:
        out = np.array(sound[:frames], dtype=np.float32, copy=True)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return out
    # Loop the steady middle: from a quarter in to a twentieth from the end.
    a, b = int(sound.size * 0.25), int(sound.size * 0.95)
    if b - a < 4 * blend:
        out = np.zeros(frames, dtype=np.float32)
        out[:sound.size] = sound
        out[max(0, sound.size - fade):sound.size] *= np.linspace(1.0, 0.0, min(fade, sound.size), dtype=np.float32)
        return out
    out = np.zeros(frames, dtype=np.float32)
    out[:b] = sound[:b]
    at = b
    loop = sound[a:b]
    # Equal-power crossfade, so the seam neither dips nor bumps.
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, blend, dtype=np.float32))
    back = np.cos(np.linspace(0.0, np.pi / 2.0, blend, dtype=np.float32))
    while at < frames:
        start = at - blend
        piece = loop[: min(loop.size, frames - start)]
        cross = min(blend, piece.size)
        out[start:start + cross] = out[start:start + cross] * back[:cross] + piece[:cross] * ramp[:cross]
        out[start + cross:start + piece.size] = piece[cross:]
        at = start + piece.size
    out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out


def note_positions(pattern: Pattern, clip_length_beats: float) -> list[tuple[float, float, int, int]]:
    """Every note a "notes" placement plays: (start, end, pitch, velocity) in beats
    from the clip's start. Repeats like the drum hits do; a note is cut at the end
    of the placement (and never runs into its own next repeat)."""
    length = pattern.length_beats
    notes = getattr(pattern, "notes", None) or []
    if length <= 0 or clip_length_beats <= 0 or not notes:
        return []
    out: list[tuple[float, float, int, int]] = []
    for n in range(int(np.ceil(clip_length_beats / length))):
        base = n * length
        for note in notes:
            if note.start_beat >= length - 1e-9 or note.end_beat <= note.start_beat:
                continue
            if not plays(note.id, n, getattr(note, "probability", 1.0)):
                continue
            gain = row_gain(pattern, str(int(note.pitch)))
            if gain <= 0.0:
                continue
            start = swung(pattern, max(0.0, note.start_beat))
            a = base + start
            b = base + min(note.end_beat + (start - max(0.0, note.start_beat)), length)
            if a >= clip_length_beats - 1e-9 or b <= a:
                continue
            velocity = int(getattr(note, "velocity", 96) or 96)
            if gain != 1.0:
                velocity = int(np.clip(round(velocity * gain), 1, 127))
            out.append((a, min(b, clip_length_beats), int(note.pitch), velocity))
    out.sort()
    return out


def render_clip(
    pattern: Pattern,
    clip: PatternClip,
    tempo_map: TempoMap,
    sample_rate: int,
    start_frame: int,
    length: int,
    voices: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """One placement's drums over ``[start_frame, start_frame + length)``, mono.

    Frames are counted from the song's start, so a windowed render and a full
    one compute every hit at the same integer frame and differ only by the
    offset -- sample for sample.

    ``voices`` holds the singer's own sounds by drum; a drum missing from it
    plays the synthesised hit.
    """
    out = np.zeros(max(0, int(length)), dtype=np.float32)
    if out.size == 0 or clip.mute:
        return out
    voices = voices or {}
    shaped: dict[tuple, np.ndarray] = {}
    played = events(pattern, clip.length_beats)
    # A pitched lane is one voice: a held note stops where the next one starts.
    pitched = {lane.id for lane in (getattr(pattern, "lanes", None) or []) if lane.pitched}
    following: dict[int, float] = {}
    last: dict[str, int] = {}
    for index, event in enumerate(played):
        if event[1] in pitched:
            if event[1] in last:
                following[last[event[1]]] = event[0]
            last[event[1]] = index
    for index, (beat, lane, velocity, pitch, length_beats) in enumerate(played):
        if index in following and following[index] > beat:
            length_beats = min(length_beats, following[index] - beat) if length_beats > 0 else following[index] - beat
        at = int(round(tempo_map.beat_to_time(clip.start_beat + beat) * sample_rate))
        frame = at - int(start_frame)
        sound = voices.get(lane)
        if sound is None or sound.size == 0:
            category = pattern.lane_category(lane) if hasattr(pattern, "lane_category") else lane
            sound = drums.voice(drums.fallback(category), sample_rate)
        if abs(pitch) > 1e-3 or length_beats > 0:
            frames = 0
            if length_beats > 0:
                end = tempo_map.beat_to_time(clip.start_beat + beat + length_beats)
                frames = max(1, int(round(end * sample_rate)) - at)
            key = (lane, round(pitch, 3), frames, id(sound))
            made = shaped.get(key)
            if made is None:
                made = retune(sound, pitch)
                if frames:
                    made = held(made, frames, sample_rate)
                shaped[key] = made
            sound = made
        # Anything still ringing into the window counts, not just what starts in it.
        if frame >= out.size or frame + sound.size <= 0:
            continue
        lo, hi = max(0, frame), min(out.size, frame + sound.size)
        out[lo:hi] += sound[lo - frame:hi - frame] * velocity
    return out


def hits_to_pattern(
    hits,
    tempo_map: TempoMap,
    audio_start_beat: float,
    pattern_start_beat: float,
    bars: int,
    beats_per_bar: float = 4.0,
    *,
    division: int = 16,
    name: str = "Beat",
) -> Pattern:
    """A pattern from detected hits, keeping each one exactly as it was played.

    ``audio_start_beat`` is the song beat that the analysed audio's first sample
    sits at -- negative when a count-in ran before the song -- and each hit's
    time is seconds into that audio, latency already removed. Hits are turned
    into beats *through the tempo map*, never by dividing by a tempo, so a take
    that crosses a tempo change still lands where it was played.

    Only hits inside the pattern's span are kept (see :func:`in_span`).
    """
    pattern = Pattern(
        name=name, bars=max(1, int(bars)),
        beats_per_bar=float(beats_per_bar), grid_division=int(division),
    )
    origin = tempo_map.beat_to_time(audio_start_beat)
    for hit in hits:
        local = tempo_map.time_to_beat(origin + float(hit.time)) - pattern_start_beat
        if not in_span(pattern, local):
            continue
        pattern.hits.append(
            DrumHit(beat=float(local), lane=hit.lane, velocity=float(hit.velocity))
        )
    return pattern
