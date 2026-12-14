"""The offline renderer.

Turns the project description into audio: clips are analysed, retuned and
re-timed, summed onto tracks, run through track FX, mixed into buses and then
the master chain. The realtime engine never does any of this -- it just plays
the array this module produces.

Everything expensive is cached by content hash, so moving a fader re-runs the
mixer but not pitch correction, and re-opening a project re-runs nothing.
"""
from __future__ import annotations

import base64
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..core.model import (
    Bus,
    Clip,
    CorrectionSettings,
    PitchMode,
    Project,
    QuantizeMode,
    Track,
)
from ..core.session import Session
from ..core import warp
from ..fx.chain import ChainRuntime
from ..fx.meter import Levels, measure, normalise
from ..util.cache import DiskCache, digest, file_identity
from . import analysis as an
from . import correct as co
from . import offload
from . import psola
from . import quantize as qz

ProgressFn = Callable[[float, str], None]

#: How much rendered track audio to keep in memory, in bytes. A four minute
#: mono track at 192 kHz is about 180 MB, so this is deliberately generous --
#: it is the difference between a fader move costing milliseconds or seconds.
TRACK_CACHE_BYTES = 768 * 1024 * 1024

#: How much bus and master audio to keep, in bytes. These buffers are *stereo*
#: and song-length -- 368 MB for four minutes at 192 kHz -- so this holds a
#: choir bus plus the master and no more. That is the shape of a real mix, and
#: it is what buys back the 3.1 s a fader move used to cost with the shipped
#: presets installed. A song with several busy buses will evict and fall back to
#: re-running the chain, which is only what always happened.
STAGE_CACHE_BYTES = 768 * 1024 * 1024

#: How much *source* audio -- take audio at the project rate, and prepared drum
#: slices -- to keep, in bytes. Held separately from the rendered buffers so
#: that browsing take lanes cannot evict the mix, and bounded because comping is
#: exactly the workflow that touches many takes: measured at 0.6 MB per 3 s take
#: at 48 kHz, so 138 MB for a three-minute one at 192 kHz, and ten of those
#: auditioned in the take lanes used to hold 1.4 GB that nothing could reclaim.
SOURCE_CACHE_BYTES = 512 * 1024 * 1024


class _BufferCache:
    """Least-recently-used store of rendered audio, bounded by total size."""

    def __init__(self, budget: int = TRACK_CACHE_BYTES) -> None:
        self.budget = budget
        self._items: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        #: Keys stored while a render pass is being watched (see
        #: Renderer.begin_pass), so they can be taken back out if the song
        #: changed under that pass. None when nobody is watching.
        self.journal: list[str] | None = None

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            value = self._items.get(key)
            if value is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return value

    def holds(self, key: str) -> bool:
        """Is this key present? Without counting a hit or touching the order.

        For deciding what a render *would* find, which is part of building a
        cache key -- asking through :meth:`get` would make the hit and miss
        counters report the questions as well as the answers.
        """
        with self._lock:
            return key in self._items

    def __contains__(self, key: str) -> bool:
        return self.holds(key)

    def __iter__(self):
        with self._lock:
            return iter(list(self._items))   # a snapshot: safe while others put

    def put(self, key: str, value: np.ndarray) -> None:
        size = int(value.nbytes)
        if size > self.budget:
            return                       # one buffer bigger than the whole budget
        with self._lock:
            if key in self._items:
                self._bytes -= self._items[key].nbytes
            self._items[key] = value
            self._items.move_to_end(key)
            self._bytes += size
            if self.journal is not None:
                self.journal.append(key)
            while self._bytes > self.budget and len(self._items) > 1:
                _old_key, old = self._items.popitem(last=False)
                self._bytes -= old.nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def forget(self, prefix: str) -> None:
        with self._lock:
            for key in [k for k in self._items if k.startswith(prefix)]:
                self._bytes -= self._items.pop(key).nbytes

    def drop(self, keys) -> None:
        """Remove exactly these keys (those still held)."""
        with self._lock:
            for key in set(keys):
                value = self._items.pop(key, None)
                if value is not None:
                    self._bytes -= value.nbytes

    @property
    def megabytes(self) -> float:
        return self._bytes / (1024 * 1024)

#: Part of every analysis and clip cache key. Raised when audio already
#: written to the disk cache can no longer be trusted: version 2 retired
#: entries rendered from take audio left resampled for an earlier sample rate.
RENDER_CACHE_VERSION = 2

#: Grains carry phase across their boundaries, so a windowed pass takes this
#: much extra audio either side and trims it off again.
WINDOW_MARGIN_SECONDS = 0.25
#: Processed clips are rendered in segments cut at quiet points between notes,
#: chosen from the analysis alone, so an edit never moves them. Each segment is
#: rendered on its own (with WINDOW_MARGIN_SECONDS of run-in either side) and the
#: pieces are crossfaded over SEGMENT_XFADE_SECONDS either side of each cut. The
#: whole clip and any window of it are assembled from the same pieces, so what an
#: edit sounds like in a quick preview is exactly what the final render plays --
#: and an edit re-renders only the segments its notes are in.
SEGMENT_TARGET_SECONDS = 3.0
SEGMENT_MIN_SECONDS = 1.0
SEGMENT_MAX_SECONDS = 6.0
SEGMENT_XFADE_SECONDS = 0.01
#: Memory for rendered segments (float32), across all clips.
SEGMENT_CACHE_BYTES = 256 * 1024 * 1024
#: Part of every clip key: bump when the processing itself changes, so audio
#: cached on disk by an older renderer is never served as this one's.
RENDER_VERSION = "seg1"

#: Only bother processing a window when the clip is at least this much longer
#: than it; below that the margins cost more than the saving.
WINDOW_WORTH_IT = 2.0

#: Meter envelope resolution, in frames per second.
ENVELOPE_HZ = 100.0


@dataclass
class RenderRequest:
    start_beat: float = 0.0
    end_beat: float | None = None      # None = to the end of the song
    include_guide: bool = False        # synthesised reference tones, never exported
    for_export: bool = False           # apply mastering loudness normalisation
    track_ids: list[str] | None = None  # None = the whole mix
    tail_seconds: float = 2.0          # let reverbs ring out


@dataclass
class RenderResult:
    audio: np.ndarray                  # (n, 2) float32
    start_frame: int                   # song position of audio[0]
    sample_rate: int
    levels: Levels = field(default_factory=Levels)
    warnings: list[str] = field(default_factory=list)
    stems: dict[str, np.ndarray] = field(default_factory=dict)
    #: What each stem is: "track" (straight to the master), "bus" (a bus or return's
    #: output: everything routed or sent into it, processed), or "inside" (a track
    #: routed into a bus -- already inside that bus's stem, kept for reference).
    stem_groups: dict[str, str] = field(default_factory=dict)
    #: The track or bus id each stem came from. Stems are named for people (a part named like a
    #: bus, or two buses of the same name, get "Name (2)"), so the name alone cannot find one.
    stem_owners: dict[str, str] = field(default_factory=dict)
    #: Peak per 10 ms frame for each track/bus id (plus "master"), so the mixer
    #: can show real per-channel meters that follow the playhead.
    envelopes: dict[str, np.ndarray] = field(default_factory=dict)
    envelope_rate: float = ENVELOPE_HZ
    #: Where an export actually landed, once the extension has been settled.
    path: Path | None = None

    @property
    def duration(self) -> float:
        return len(self.audio) / float(self.sample_rate or 1)

    def level_at(self, key: str, frame: int) -> float:
        env = self.envelopes.get(key)
        if env is None or env.size == 0:
            return 0.0
        index = int((frame - self.start_frame) / self.sample_rate * self.envelope_rate)
        if index < 0 or index >= env.size:
            return 0.0
        return float(env[index])


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power pan, -1 hard left to +1 hard right. For mono sources."""
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * 0.25 * np.pi
    return float(np.cos(angle)), float(np.sin(angle))


def _balance_gains(pan: float) -> tuple[float, float]:
    """Balance for a signal that is already stereo: unity at centre.

    A bus carries parts that were panned on the way in. Panning that stereo
    signal again with the constant-power law took 3 dB off every part routed
    through a bus, compared with the same part going straight to master.
    """
    p = float(np.clip(pan, -1.0, 1.0))
    return min(1.0, 1.0 - p), min(1.0, 1.0 + p)


def _fade_window(window: np.ndarray, sample_rate: int, first: int, total: int,
                 fade_in: float, fade_out: float,
                 in_shape: str = "linear", out_shape: str = "linear") -> np.ndarray:
    """Apply a clip's fades to a stretch of it, exactly as :func:`_fade` would.

    ``first`` is where the stretch starts in the clip's output, ``total`` how
    long that output is. The preview render used to skip fades altogether, so
    a comp crossfade clicked and doubled until the full render replaced it.
    """
    n = window.shape[0]
    if n == 0 or total <= 0:
        return window
    n_in = min(total // 2, int(fade_in * sample_rate))
    n_out = min(total // 2, int(fade_out * sample_rate))
    if n_in > 1 and first < n_in:
        ramp = _ramp(n_in, in_shape, True)
        lo, hi = first, min(n_in, first + n)
        window[lo - first:hi - first] *= ramp[lo:hi]
    if n_out > 1 and first + n > total - n_out:
        ramp = _ramp(n_out, out_shape, False)
        start = total - n_out
        lo, hi = max(first, start), min(first + n, total)
        if hi > lo:
            window[lo - first:hi - first] *= ramp[lo - start:hi - start]
    return window


def _db_to_gain(db_value: float) -> float:
    return float(10.0 ** (db_value / 20.0))


def beat_key(clip: Clip, clip_seconds: float) -> str:
    """A hit's identity: its time in the *take*, like a note's.

    Keyed off the take rather than the clip so that trimming or comping the
    clip keeps every edit attached to the hit it was made on.
    """
    return f"{float(clip.source_start) + float(clip_seconds):.3f}"


def crossfade(blend: float) -> tuple[float, float]:
    """Equal-power gains for (recording, written part) at a given blend.

    Equal power rather than linear so that sliding between the two keeps a
    constant perceived loudness instead of dipping through the middle.
    """
    b = float(np.clip(blend, 0.0, 1.0))
    return float(np.sqrt(b)), float(np.sqrt(1.0 - b))


def envelope(audio: np.ndarray, sample_rate: int, rate: float = ENVELOPE_HZ) -> np.ndarray:
    """Peak per short frame, for meters that follow the playhead.

    Written to avoid materialising abs() over the whole song: at six tracks and
    a few minutes that alone cost more than the mixing did. Reducing max and
    -min over a reshaped view gives the same answer with no big temporary.
    """
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    block = audio if audio.ndim > 1 else audio[:, None]
    hop = max(1, int(sample_rate / max(1.0, rate)))
    frames = block.shape[0] // hop
    if frames == 0:
        return np.asarray([float(np.max(np.abs(block)))], dtype=np.float32)

    view = block[: frames * hop].reshape(frames, hop, block.shape[1])
    highs = view.max(axis=(1, 2))
    lows = view.min(axis=(1, 2))
    return np.maximum(highs, -lows).astype(np.float32)


#: What the export dialog can offer, as (label -> soundfile settings).
AUDIO_FORMATS = {
    "PCM_16": (".wav", "WAV", "PCM_16"),
    "PCM_24": (".wav", "WAV", "PCM_24"),
    "FLOAT": (".wav", "WAV", "FLOAT"),
    "flac": (".flac", "FLAC", "PCM_24"),
    "mp3": (".mp3", "MP3", "MPEG_LAYER_III"),
}

#: MPEG Layer III tops out at 48 kHz; anything higher is resampled on the way.
MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


def write_audio(path, audio: np.ndarray, sample_rate: int, subtype: str = "PCM_24") -> Path:
    """Write a bounce, matching the file extension to the chosen format.

    FLAC is a container rather than a sample format, so handing "flac" to
    soundfile as a subtype raises -- the extension and the real subtype have to
    be set together. Returns the path actually written.
    """
    extension, container, real_subtype = AUDIO_FORMATS.get(
        subtype, (".wav", "WAV", subtype)
    )
    path = Path(path)
    if path.suffix.lower() != extension:
        path = path.with_suffix(extension)
    path.parent.mkdir(parents=True, exist_ok=True)

    extra = {}
    if container == "MP3":
        if sample_rate not in MP3_RATES:
            import librosa

            data = np.asarray(audio, dtype=np.float32)
            data = data.T if data.ndim > 1 else data
            data = librosa.resample(data, orig_sr=sample_rate, target_sr=48000,
                                    res_type="soxr_hq")
            audio = data.T if data.ndim > 1 else data
            sample_rate = 48000
        # libsndfile's default MP3 is ~40 kbps; this is constant ~320 kbps.
        extra = {"compression_level": 0.0, "bitrate_mode": "CONSTANT"}
    if real_subtype == "PCM_16" and container != "MP3":
        _write_dithered_16(path, audio, sample_rate, container)
        return path
    sf.write(str(path), audio, sample_rate, format=container, subtype=real_subtype,
             **extra)
    return path


#: Frames per block when dithering a 16-bit bounce. About 8 MB of float32 per
#: stereo block: small enough to stay well clear of the mix's own footprint,
#: large enough that the loop itself costs nothing.
DITHER_BLOCK_FRAMES = 1 << 20


def _write_dithered_16(path: Path, audio: np.ndarray, sample_rate: int,
                       container: str) -> None:
    """Write a 16-bit file with TPDF dither, a block at a time.

    Truncating to 16 bits without dither turns quiet reverb tails and fades into
    gritty distortion; TPDF noise of one step decorrelates the error. Seeded, so
    the same mix bounces to the same file.

    Done in float32 blocks rather than over the whole mix, because the whole-mix
    version promoted to float64 and drew two full-length random arrays,
    subtracted, scaled, added, clipped and cast back: six song-length float64
    temporaries where the mix itself is float32. A four-minute 192 kHz bounce
    drew 2949 MB of transient allocation for a 369 MB mix and took 2.1 s against
    0.8 s for the same mix at 24-bit -- and it happened while the renderer still
    held its cached track buffers and every take it had loaded, which on a 16 GB
    machine is a MemoryError on the last step of an export.
    """
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 1:
        data = data[:, None]
    rng = np.random.default_rng(0)
    step = np.float32(1.0 / 32768.0)
    floor, ceiling = np.float32(-1.0), np.float32(1.0 - 1.0 / 32768.0)
    with sf.SoundFile(str(path), mode="w", samplerate=int(sample_rate),
                      channels=int(data.shape[1]), format=container,
                      subtype="PCM_16") as handle:
        for lo in range(0, data.shape[0], DITHER_BLOCK_FRAMES):
            block = np.array(data[lo:lo + DITHER_BLOCK_FRAMES], dtype=np.float32)
            block += (
                rng.random(block.shape, dtype=np.float32)
                - rng.random(block.shape, dtype=np.float32)
            ) * step
            np.clip(block, floor, ceiling, out=block)
            handle.write(block)


def _ramp(n: int, shape: str, rising: bool) -> np.ndarray:
    """A fade curve. Linear pairs sum to 1 (same signal both sides); equal
    power pairs keep constant loudness between two *different* signals."""
    x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if shape == "power":
        curve = np.sin(0.5 * np.pi * x) if rising else np.cos(0.5 * np.pi * x)
    elif shape == "exp":                    # slow start, fast finish
        curve = x ** 2 if rising else (1.0 - x) ** 2
    elif shape == "log":                    # fast start, slow finish
        curve = 1.0 - (1.0 - x) ** 2 if rising else 1.0 - x ** 2
    elif shape == "scurve":                 # gentle at both ends
        s_x = 0.5 - 0.5 * np.cos(np.pi * x)
        curve = s_x if rising else 1.0 - s_x
    else:
        curve = x if rising else 1.0 - x
    return curve.astype(np.float32)


def _fade(buffer: np.ndarray, sample_rate: int, fade_in: float, fade_out: float,
          in_shape: str = "linear", out_shape: str = "linear") -> np.ndarray:
    n = buffer.shape[0]
    if n == 0:
        return buffer
    n_in = min(n // 2, int(fade_in * sample_rate))
    n_out = min(n // 2, int(fade_out * sample_rate))
    if n_in > 1:
        buffer[:n_in] *= _ramp(n_in, in_shape, True)
    if n_out > 1:
        buffer[-n_out:] *= _ramp(n_out, out_shape, False)
    return buffer


def note_formant_curve(analysis, edits: dict, step: float = 0.005):
    """Formant shift in semitones over the clip, as (times, values).

    A step per note rather than a ramp between them: the setting belongs to a
    note, and sliding it across the gap would colour whatever consonant sits
    there. The edges are tapered over a few milliseconds so that the change
    between neighbouring grains is not abrupt enough to click.
    """
    duration = max(float(getattr(analysis, "duration", 0.0)), step)
    times = np.arange(0.0, duration + step, step)
    values = np.zeros(times.size, dtype=float)
    touched = False
    for note in analysis.notes:
        edit = edits.get(co.note_key_for(analysis, note))
        if edit is None or abs(edit.formant) < 1e-9:
            continue
        lo = max(0, int(note.start / step))
        hi = min(times.size, int(note.end / step))
        if hi > lo:
            values[lo:hi] = float(edit.formant)
            touched = True
    if not touched:
        return None, None
    width = max(1, int(round(0.015 / step)))
    kernel = np.ones(width, dtype=float) / width
    padded = np.pad(values, (width, width), mode="edge")
    values = np.convolve(padded, kernel, mode="same")[width:-width]
    return times, values


def apply_note_gain(audio: np.ndarray, sample_rate: int, analysis,
                    edits: dict) -> np.ndarray:
    """Per-note level and mute -- Melodyne's amplitude tool.

    Applied to the source audio, before any pitch or time work: the levels are
    a property of the notes as sung, and doing it here means the note times
    still line up with the analysis whatever the time map goes on to do.
    """
    out = np.array(audio, dtype=np.float32, copy=True)
    edge = max(1, int(0.005 * sample_rate))

    def apply(start: float, end: float, edit) -> None:
        gain = 0.0 if edit.mute else float(10.0 ** (edit.gain_db / 20.0))
        lo = max(0, int(start * sample_rate))
        hi = min(out.shape[0], int(end * sample_rate))
        if hi <= lo:
            return
        window = np.full(hi - lo, gain, dtype=np.float32)
        ramp = min(edge, (hi - lo) // 2)
        if ramp > 1:
            window[:ramp] = np.linspace(1.0, gain, ramp, dtype=np.float32)
            window[-ramp:] = np.linspace(gain, 1.0, ramp, dtype=np.float32)
        out[lo:hi] *= window

    for note in analysis.notes:
        edit = edits.get(co.note_key_for(analysis, note))
        if edit is not None and edit.changes_level():
            apply(note.start, note.end, edit)

    # Sibilants are not notes and are keyed separately, so they need their own
    # pass: without it a de-ess is stored perfectly and does nothing at all.
    for start, end in getattr(analysis, "sibilants", []):
        edit = edits.get(co.sibilant_key_for(analysis, start))
        if edit is not None and edit.changes_level():
            apply(start, end, edit)
    return out


#: Ramp in and out at the edge of a harmonised note. Long enough not to click,
#: short enough that the extra voice starts with the note rather than after it.
HARMONY_EDGE_SECONDS = 0.012


def harmony_spans(analysis, edits: dict, semitones: float) -> list[tuple[float, float]]:
    """Which notes asked for this interval, as (start, end) in analysis time."""
    wanted = round(float(semitones), 3)
    spans: list[tuple[float, float]] = []
    for note in analysis.notes:
        edit = edits.get(co.note_key_for(analysis, note))
        if edit is None:
            continue
        if any(round(float(s), 3) == wanted for s in edit.harmonies):
            spans.append((note.start, note.end))
    return spans


def _span_gate(length: int, sample_rate: int, spans, time_map, origin: float):
    """1 inside each span, 0 outside, tapered at the edges.

    The spans are note times, which are *input* time; the voice being gated is
    in output time, and those are different the moment anything is retimed. So
    each edge goes through the time map rather than being assumed -- placing a
    windowed buffer by assumption is a mistake this renderer has made before,
    and it is silent: plausible level, wrong audio.
    """
    gate = np.zeros(max(0, length), dtype=np.float32)
    edge = max(1, int(HARMONY_EDGE_SECONDS * sample_rate))
    for start, end in spans:
        low, high = start - origin, end - origin
        if time_map is not None:
            low = float(time_map.to_output(low))
            high = float(time_map.to_output(high))
        lo = max(0, int(round(low * sample_rate)))
        hi = min(length, int(round(high * sample_rate)))
        if hi <= lo:
            continue
        gate[lo:hi] = 1.0
        ramp = min(edge, (hi - lo) // 2)
        if ramp > 1:
            gate[lo:lo + ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            gate[hi - ramp:hi] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
    return gate


def harmony_voices(
    source: np.ndarray, sample_rate: int, analysis, edits: dict, intervals,
    *, ratio_times=None, ratio=None, time_map=None,
    formant_semitones: float = 0.0, output_duration: float | None = None,
    origin: float = 0.0,
):
    """Extra voices for harmonised notes, summed, in output time.

    One pass per *distinct* interval rather than one per note: a third added to
    twenty notes is one extra pass over the clip, and the gate decides which
    notes hear it. Each voice rides the same ratio curve as the real one
    multiplied by its interval, so a note that gets retuned takes its harmony
    with it instead of drifting away from itself.

    Returns ``None`` when nothing is harmonised, so the ordinary path pays
    nothing for the feature existing.
    """
    total = None
    for semitones in intervals:
        spans = harmony_spans(analysis, edits, semitones)
        if not spans:
            continue
        factor = float(2.0 ** (float(semitones) / 12.0))

        if ratio is not None and ratio_times is not None:
            voice_times = np.asarray(ratio_times, dtype=float)
            voice_ratio = np.asarray(ratio, dtype=float) * factor
        else:
            # No correction on this clip: a flat curve at the interval.
            voice_times = np.asarray([0.0, max(1e-6, len(source) / sample_rate)])
            voice_ratio = np.asarray([factor, factor])

        voice = psola.process(
            source, sample_rate,
            np.asarray(analysis.f0.times, dtype=float) - origin,
            analysis.f0.f0, analysis.f0.voiced,
            time_map=time_map,
            pitch_ratio_times=voice_times,
            pitch_ratio=voice_ratio,
            formant_semitones=formant_semitones,
            output_duration=output_duration,
        )
        gated = voice * _span_gate(
            len(voice), sample_rate, spans, time_map, origin
        )
        total = gated if total is None else total + gated
    return total


def automation_segments(points, start_frame: int, length: int, tempo_map,
                        sample_rate: int):
    """Yield (a, b, v0, v1): the value ramps linearly from v0 to v1 over [a, b).

    Walking the envelope segment by segment means the gain is never built as
    one song-length array per track, which at 192 kHz would be hundreds of MB.
    Before the first point and after the last, the end values hold.
    """
    pts = sorted(points, key=lambda p: p.beat)
    if not pts or length <= 0:
        return
    xs = [int(round(tempo_map.beat_to_time(p.beat) * sample_rate)) - start_frame
          for p in pts]
    vs = [float(p.value) for p in pts]
    if xs[0] > 0:
        yield 0, min(length, xs[0]), vs[0], vs[0]
    for i in range(len(pts) - 1):
        x0, x1 = xs[i], xs[i + 1]
        a, b = max(0, x0), min(length, x1)
        if b <= a:
            continue
        span = float(max(1, x1 - x0))
        v_a = vs[i] + (vs[i + 1] - vs[i]) * (a - x0) / span
        v_b = vs[i] + (vs[i + 1] - vs[i]) * (b - x0) / span
        yield a, b, v_a, v_b
    last = max(0, xs[-1])
    if last < length:
        yield last, length, vs[-1], vs[-1]


@dataclass
class _ClipContext:
    """What rendering one processed clip needs, built once per render."""
    clip: Clip
    source: np.ndarray
    analysis: "an.ClipAnalysis"
    reference: list
    time_map: object | None
    out_total: float
    needs_pitch: bool
    needs_time: bool
    needs_formant: bool
    needs_level: bool
    needs_harmony: bool
    ratio_times: np.ndarray | None = None
    ratio: np.ndarray | None = None
    formant_times: np.ndarray | None = None
    formant_curve: np.ndarray | None = None
    formant_shift: float = 0.0


_KEYING = threading.local()


@dataclass
class _Contribution:
    """One part's stereo contribution to whatever it feeds.

    ``desc`` describes those samples exactly and costs nothing to build -- no
    audio is touched -- which is what lets a bus or the master be keyed on a
    description of its input instead of on the input itself.
    """

    track: Track
    destination: str            # a bus id, or "master"
    gain: float                 # fader x source blend x rehearsal level
    desc: tuple
    #: (bus id, linear level, pre-fader) per live send. See :class:`Send`.
    sends: tuple = ()

    def send_descs(self, bus_id: str) -> list:
        """What this part sends into ``bus_id``, described for that bus's key."""
        return [(self.desc, "send", level, pre) for target, level, pre in self.sends
                if target == bus_id]



def mpe_for(track) -> bool:
    """A track's instrument sends MPE: its own switch, else the track's default."""
    inst = getattr(track, "instrument", None)
    own = getattr(inst, "mpe", None) if inst is not None else None
    return bool(own) if own is not None else bool(getattr(track, "mpe", False))


#: Breath gain changes ramp in and out over this long, so they never click.
BREATH_RAMP_SECONDS = 0.012


def _apply_breaths(audio: np.ndarray, clip, time_map, sr: int, start_frame: int = 0) -> np.ndarray:
    """A clip's breath edits (turned down, removed) on its output audio, which starts at
    ``start_frame`` of the clip's output. Breath times are in the take's clip time, so
    they go through the clip's time map (alignment, timing) to land on the breath."""
    edits = getattr(clip, "breath_edits", None)
    if not edits or audio.size == 0:
        return audio
    n = len(audio)
    env = np.ones(n, dtype=np.float32)
    ramp = max(1, int(BREATH_RAMP_SECONDS * sr))
    for e in edits.values():
        a, b = float(e.get("start", 0.0)), float(e.get("end", 0.0))
        if b <= a:
            continue
        if time_map is not None:
            a, b = float(time_map.to_output(a)), float(time_map.to_output(b))
        db = float(e.get("gain_db", 0.0))
        g = 0.0 if db <= -90.0 else float(10.0 ** (db / 20.0))
        fa, fb = int(round(a * sr)) - start_frame, int(round(b * sr)) - start_frame
        if fb <= 0 or fa >= n:
            continue
        idx = np.arange(max(0, fa - ramp), min(n, fb + ramp))
        # 1 outside, g inside, linear ramps either side.
        up = np.clip((idx - (fa - ramp)) / ramp, 0.0, 1.0)
        down = np.clip(((fb + ramp) - idx) / ramp, 0.0, 1.0)
        shape = np.minimum(up, down)
        env[idx] = np.minimum(env[idx], (1.0 - shape * (1.0 - g)).astype(np.float32))
    return (np.asarray(audio, dtype=np.float32) * env).astype(np.float32)

class Renderer:
    """Owns the audio, analysis and chain caches for one session."""

    #: Set by the Studio while the real-time engine plays the mix: ``(start_frame,
    #: length) -> (length, 2) float32`` at :attr:`sample_rate`, and the same per
    #: track id. Exports then come from the engine, so they match playback.
    external_mix = None
    external_stem = None

    def __init__(self, session: Session) -> None:
        self.session = session
        #: Take audio at the project rate, and drum sounds sliced out of it.
        #: One budgeted store for both: they are the same kind of thing, they
        #: are both keyed "<take id>:...", and so one prefix drops everything a
        #: deleted take owns. See take_audio() and drum_sound().
        self._sources = _BufferCache(SOURCE_CACHE_BYTES)
        self._analysis: dict[str, an.ClipAnalysis] = {}
        #: Processed and warped clip audio. Budgeted: every tempo or key change
        #: re-keys every clip, and the old full-length buffers used to stay.
        self._clips = _BufferCache()
        self._chains: dict[str, ChainRuntime] = {}
        self._tracks_rendered = _BufferCache()
        #: Bus and master audio, keyed on a description of what was summed into
        #: them. Kept apart from the track buffers so that "did a fader move
        #: re-render a part" stays an answerable question.
        self._stages = _BufferCache(STAGE_CACHE_BYTES)
        #: Rendered clip segments, keyed "<clip id>:seg:<content digest>".
        self._segments = _BufferCache(SEGMENT_CACHE_BYTES)
        self._segment_plans: dict[str, list[tuple[float, float]]] = {}
        #: How many segments the last clip render had to compute, for tests and timing.
        self.segments_rendered = 0
        self._lock = threading.RLock()
        self._disk: DiskCache | None = None
        self.warnings: list[str] = []
        #: Returns a function that plays a VST3 instrument through the audio server
        #: (the host it plays in live), or None when there is none. Some instruments
        #: (LABS) are silent in the offline host and only sound there.
        self.instrument_host: Callable[[], Callable | None] | None = None

    # ------------------------------------------------------------------
    @property
    def project(self) -> Project:
        return self.session.project

    # -- a background pass over a song that may be edited meanwhile ---------
    def begin_pass(self) -> None:
        """Start watching what a background render stores for whole tracks and stages.

        The pass reads the live song while the window may be editing it. A
        track or stage key is worked out from the song as it stood at one
        moment and its audio from the song a little later; if an edit landed in
        between, the audio was stored under a key that describes something
        else, and putting the song back to that earlier state by hand played
        the wrong audio from the cache. Per-clip and analysis stores are not
        watched: they are keyed and made from one clip at a time, and they are
        the expensive ones to lose.
        """
        for cache in (self._tracks_rendered, self._stages):
            cache.journal = []

    def end_pass(self, consistent: bool) -> None:
        """Stop watching. If the song changed during the pass, forget what it stored."""
        for cache in (self._tracks_rendered, self._stages):
            keys, cache.journal = cache.journal or [], None
            if not consistent:
                cache.drop(keys)

    @property
    def sample_rate(self) -> int:
        return self.project.settings.sample_rate

    def _disk_cache(self) -> DiskCache | None:
        if self._disk is None and self.session.folder is not None:
            self._disk = DiskCache(self.session.render_dir, ".cache")
        return self._disk

    def invalidate(self, clip_id: str | None = None) -> None:
        """Drop cached audio. ``None`` drops everything.

        Dropping a single clip deliberately leaves the part buffers alone: they
        are keyed by the content of their clips, so the edited part re-renders
        by itself and every other part is still a cache hit. Clearing them here
        made one note edit re-run the effects on every part in the song, which
        was most of the wait between an edit and hearing it.
        """
        if clip_id is None:
            self._tracks_rendered.clear()
            self._stages.clear()
            self._segments.clear()
            self._segment_plans.clear()
        # A single clip's segments are kept: their keys are their content, so the
        # edit that called this re-renders only the segments it changed.
        with self._lock:
            if clip_id is None:
                self._clips.clear()
                self._analysis.clear()
            else:
                self._clips.forget(clip_id)
                for key in [k for k in self._analysis if k.startswith(clip_id)]:
                    self._analysis.pop(key, None)

    def forget_take(self, take_id: str) -> None:
        """Drop everything held for one take: its audio and any drum slices.

        Both kinds live under a ``"<take id>:"`` prefix in one store, whose own
        lock covers the walk. This used to iterate a bare dict that the render
        thread inserted into without any lock, and a GIL switch inside the
        comprehension raised "dictionary changed size during iteration" -- which
        landed either in the render worker's except, leaving the playing mix
        silently not updated, or unhandled out of delete_take on the GUI thread.
        """
        self._sources.forget(f"{take_id}:")

    # ------------------------------------------------------------------
    # Source audio
    # ------------------------------------------------------------------
    def take_audio(self, take_id: str) -> tuple[np.ndarray, int]:
        """Mono float32 for a take, resampled to the project rate.

        Cached by take *and rate*. Keyed by take alone, a change of sample rate
        kept serving audio resampled for the old rate while every key built on
        top of it named the new one: the song played at the wrong speed, and
        that audio was written to the disk cache under keys that looked right.

        Held in a budgeted store, because every path that draws a waveform goes
        through here -- the arrangement, the take lanes, the Beats view -- so
        browsing comps and rejected takes used to load every one of them and
        keep it for the life of the session.
        """
        cache_key = f"{take_id}:{int(self.sample_rate)}"
        cached = self._sources.get(cache_key)
        if cached is not None:
            return cached, self.sample_rate

        take = self.project.take_by_id(take_id)
        if take is None or self.session.folder is None:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        path = self.session.audio_dir / take.file
        if not path.exists():
            message = f"missing audio for take '{take.name}' ({take.file})"
            if message not in self.warnings:
                self.warnings.append(message)
            return np.zeros(0, dtype=np.float32), self.sample_rate

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        if sr != self.sample_rate:
            import librosa

            mono = librosa.resample(
                mono, orig_sr=sr, target_sr=self.sample_rate, res_type="soxr_hq"
            ).astype(np.float32)
        self._sources.put(cache_key, mono)
        return mono, self.sample_rate

    def drum_sound(self, sound) -> np.ndarray:
        """One of the singer's drum sounds, sliced from its take and made ready.

        Cached by what the slice *is*, so re-cutting a sound is a miss and
        every hit of an unchanged one shares a single array.
        """
        from .kit import prepare

        polished = bool(getattr(sound, "polish", False))
        gain_db = float(getattr(sound, "gain_db", 0.0) or 0.0)
        key = (
            f"{sound.take_id}:drum:{float(sound.start):.5f}:"
            f"{float(sound.end):.5f}:{self.sample_rate}:{int(polished)}:{gain_db:.2f}"
        )
        cached = self._sources.get(key)
        if cached is not None:
            return cached
        audio, sr = self.take_audio(sound.take_id)
        lo = int(max(0.0, sound.start) * sr)
        hi = int(min(audio.size, max(lo, int(sound.end * sr))))
        prepared = prepare(audio[lo:hi], sr, polished=polished, gain_db=gain_db)
        if prepared.size:
            self._sources.put(key, prepared)
        return prepared

    def beat_hits(self, clip: Clip) -> list:
        """The hits heard in a beatbox clip, cached like its analysis.

        Detection runs on the clip's own audio, which already has latency and
        trims removed -- the same footing the Beats view draws on.
        """
        from . import beatbox

        key = f"{clip.id}:hits:" + digest(
            self._analysis_key(clip), beatbox.RISE_DB, beatbox.FLOOR_DB
        )
        with self._lock:
            hit = self._analysis.get(key)
        if hit is not None:
            return hit
        source = self.clip_source(clip)
        # A clip cut mid-recording starts mid-sound; only one that starts where
        # the take does may count its opening rise as a hit.
        found = beatbox.detect_hits(
            source, self.sample_rate, at_take_start=clip.source_start <= 0
        ) if source.size else []
        with self._lock:
            self._analysis[key] = found
        return found

    def beat_moves(self, clip: Clip) -> list:
        """Where every hit of a beatbox clip should end up, after tightening."""
        from .beatbox import Grid
        from .tighten import Move, slices

        hits = self.beat_hits(clip)
        if not hits:
            return []
        sr = self.sample_rate
        duration = self.clip_source(clip).size / float(sr)
        tm = self.clip_tempo(clip)
        origin_beat = tm.bar_to_beat(0)                 # where bar 1 starts
        clip_origin = tm.beat_to_time(clip.start_beat)
        grid = Grid(
            division=int(clip.beat_division),
            strength=float(np.clip(clip.beat_quantize, 0.0, 1.0)),
            swing=float(np.clip(clip.beat_swing, -0.5, 0.5)),
        )

        moves = []
        for (start, end), hit in zip(slices([h.time for h in hits], duration), hits):
            edit = clip.beat_edits.get(beat_key(clip, hit.time))
            # Quantizing is done in beats, against the song's own bar grid, so
            # it lands on the same lines the ruler draws.
            beat = tm.time_to_beat(clip_origin + hit.time) - origin_beat
            target = tm.beat_to_time(origin_beat + grid.quantize(beat)) - clip_origin
            if edit is not None:
                target += float(edit.time)
            moves.append(Move(
                start=start, end=end, target=max(0.0, target),
                gain=_db_to_gain(edit.gain_db) if edit is not None else 1.0,
                mute=bool(edit.mute) if edit is not None else False,
            ))
        return moves

    def pattern_voices(self, pattern) -> dict[str, np.ndarray]:
        """The sounds a pattern plays with, by drum. Missing drums are synthesised."""
        out = {}
        for sound in getattr(pattern, "sounds", ()) or ():
            audio = self.drum_sound(sound)
            if audio.size:
                out[sound.lane] = audio
        return out

    def clip_source(self, clip: Clip) -> np.ndarray:
        """The raw slice of the take this clip refers to."""
        audio, sr = self.take_audio(clip.take_id)
        if audio.size == 0:
            return audio
        take = self.project.take_by_id(clip.take_id)
        duration = take.duration if take else audio.size / sr
        start = int(max(0.0, clip.source_start) * sr)
        end_sec = clip.source_end if clip.source_end > 0 else duration
        end = int(min(audio.size, max(start, int(end_sec * sr))))
        return audio[start:end]

    # ------------------------------------------------------------------
    # Analysis and correction
    # ------------------------------------------------------------------
    def _raw_take_key(self, take_id: str) -> str:
        """Keys the expensive pitch pass: the audio, and nothing else."""
        take = self.project.take_by_id(take_id)
        identity = (
            file_identity(self.session.audio_dir / take.file)
            if take and self.session.folder
            else take_id
        )
        return f"take:{take_id}:" + digest(
            identity, self.sample_rate, an.ANALYSIS_VERSION, RENDER_CACHE_VERSION
        )

    def _take_analysis_key(self, take_id: str) -> str:
        """Keys the notes, which the user's own separations change.

        Deliberately built on top of the raw key rather than replacing it:
        moving a note boundary must not re-run pitch detection over the take.
        """
        take = self.project.take_by_id(take_id)
        if take is None or not take.has_separations():
            return self._raw_take_key(take_id)
        return self._raw_take_key(take_id) + ":sep:" + digest(
            take.note_splits, take.note_joins
        )

    def _analysis_key(self, clip: Clip) -> str:
        return f"{clip.id}:an:" + digest(
            self._take_analysis_key(clip.take_id),
            clip.source_start, clip.source_end, self.sample_rate,
        )

    def analyse_take(self, take_id: str) -> an.ClipAnalysis:
        """Pitch, onsets and notes for a whole take, computed once and cached.

        Every clip cut from the take is a slice of this, which is what lets a
        take be split and comped freely without re-running pitch detection --
        and without a note's identity changing under the edits made to it.
        """
        key = self._take_analysis_key(take_id)
        with self._lock:
            hit = self._analysis.get(key)
        if hit is not None:
            return hit

        raw_key = self._raw_take_key(take_id)
        disk = self._disk_cache()
        with self._lock:
            raw = self._analysis.get(raw_key)
        if raw is None and disk is not None:
            raw = disk.get(raw_key)

        if raw is None:
            audio, _sr = self.take_audio(take_id)
            # In a worker process when the app is running (see dsp/offload.py): pYIN holds the
            # interpreter lock for its whole run, which starved playback and froze the window.
            raw = (
                offload.call(an.analyze, audio, self.sample_rate)
                if audio.size else an.empty_analysis(self.sample_rate)
            )
            with self._lock:
                self._analysis[raw_key] = raw
            if disk is not None:
                disk.put(raw_key, raw)

        take = self.project.take_by_id(take_id)
        result = raw
        if take is not None and take.has_separations():
            result = an.resegment(raw, take.note_splits, take.note_joins)
        with self._lock:
            self._analysis[key] = result
        return result

    @staticmethod
    def needs_analysis(clip: Clip) -> bool:
        """Whether rendering this clip needs its take's pitch analysis (the same tests clip_audio makes)."""
        return bool(
            clip.has_pitch_edits()
            or (clip.correction.enabled and clip.correction.mode is not PitchMode.OFF)
            or (clip.quantize.enabled and clip.quantize.mode is not QuantizeMode.OFF)
            or clip.has_time_edits()
            or abs(clip.correction.formant_shift) > 1e-3 or clip.has_formant_edits()
            or clip.has_level_edits() or clip.has_harmonies()
        )

    def prefetch_analyses(self, progress=None) -> int:
        """Analyse every take that an audible clip needs and that is not cached yet -- all at once, in
        the worker processes. Turning correction on for five parts used to analyse them one after another,
        each holding the interpreter lock (stuttering playback, frozen window) for tens of seconds.
        Returns how many takes were analysed."""
        if not offload.enabled():
            return 0
        disk = self._disk_cache()
        wanted: dict[str, str] = {}
        for clip in self.project.clips:
            if clip.mute or not self.needs_analysis(clip) or clip.take_id in wanted:
                continue
            raw_key = self._raw_take_key(clip.take_id)
            with self._lock:
                cached = raw_key in self._analysis
            if cached or (disk is not None and disk.get(raw_key) is not None):
                continue
            wanted[clip.take_id] = raw_key
        if not wanted:
            return 0
        futures = {}
        for take_id, raw_key in wanted.items():
            audio, _sr = self.take_audio(take_id)
            if audio.size:
                futures[take_id] = (raw_key, offload.submit(an.analyze, audio, self.sample_rate))
        done = 0
        for take_id, (raw_key, fut) in futures.items():
            if progress:
                progress(done / max(1, len(futures)), f"Analysing pitch ({done + 1} of {len(futures)})")
            try:
                raw = fut.result()
            except Exception:  # noqa: BLE001 - analyse_take will try again in this process
                continue
            with self._lock:
                self._analysis[raw_key] = raw
            if disk is not None:
                disk.put(raw_key, raw)
            done += 1
        return done

    def analyse(self, clip: Clip) -> an.ClipAnalysis:
        """The clip's share of its take's analysis, in clip-local time."""
        key = self._analysis_key(clip)
        with self._lock:
            hit = self._analysis.get(key)
        if hit is not None:
            return hit

        source = self.clip_source(clip)
        if source.size == 0:
            return an.empty_analysis(self.sample_rate)
        whole = self.analyse_take(clip.take_id)
        start = max(0.0, clip.source_start)
        result = an.slice_analysis(whole, start, start + source.size / self.sample_rate)
        with self._lock:
            self._analysis[key] = result
        return result

    def reference_notes(self, clip: Clip) -> list[co.RefNote]:
        """The written part for this clip, in clip-local seconds."""
        track = self.project.track_by_id(clip.track_id)
        part = self.project.part_for_track(track) if track else None
        if part is None:
            return []
        tm = self.clip_tempo(clip)
        origin = tm.beat_to_time(clip.start_beat)
        take = self.project.take_by_id(clip.take_id)
        duration = clip.source_duration(take.duration) if take else 0.0

        out: list[co.RefNote] = []
        for note in part.notes:
            start = tm.beat_to_time(note.start_beat) - origin
            end = tm.beat_to_time(note.end_beat) - origin
            if end < -0.5 or start > duration + 0.5:
                continue
            out.append(co.RefNote(start, end, int(note.pitch), note.lyric))
        return out

    def _correction_for(self, clip: Clip) -> CorrectionSettings:
        """The clip's correction with its scale resolved against the song's key.

        The corrector reads ``scale_root``/``scale_type`` straight off the
        settings it is handed, so the song key is resolved once, here, where the
        corrector is fed -- rather than in the corrector, which has no project to
        ask. Before this, ``Score.key_root``/``key_mode`` were read in exactly
        one place in the whole app (``auto_tune_section``), so Song settings →
        Key and Detect key changed no audio at all and a clip in Scale mode
        snapped to C major whatever key the song was in.
        """
        settings = clip.correction
        root, kind = settings.resolved_scale(
            self.project.score.key_root, self.project.score.key_mode
        )
        if (root, kind) == (settings.scale_root, settings.scale_type):
            return settings
        return replace(settings, scale_root=root, scale_type=kind)

    def clip_tempo(self, clip: Clip):
        """The tempo map a clip's own processing (quantize, the written-part
        reference, beat tightening) reads: the song's, or -- for a clip that
        follows tempo -- the tempo it was recorded at (core/warp.py), since the
        warp then carries the result to the song's tempo."""
        tm = self.project.score.tempo_map
        if getattr(clip, "follow_tempo", False):
            return warp.source_tempo(clip, tm)
        return tm

    def warp_points(self, clip: Clip):
        """(input s, output s) where a clip that follows tempo is stretched, or
        None when it plays as recorded (not following, or the tempo is unchanged)."""
        if not getattr(clip, "follow_tempo", False):
            return None
        take = self.project.take_by_id(clip.take_id)
        if take is None:
            return None
        ins, outs = warp.time_points(clip, self.project.score.tempo_map,
                                     clip.source_duration(take.duration))
        if len(ins) < 2 or warp.is_identity(ins, outs):
            return None
        return ins, outs

    def _warp_key(self, clip: Clip):
        points = self.warp_points(clip)
        if points is None:
            return None
        return digest(np.round(points[0], 6).tobytes(), np.round(points[1], 6).tobytes())

    def warped_clip_audio(self, clip: Clip) -> np.ndarray:
        """clip_audio, stretched (pitch kept) onto the song's tempo when it follows it."""
        audio = self.clip_audio(clip)
        points = self.warp_points(clip)
        if points is None or audio.size == 0:
            return audio
        key = self._clip_key(clip) + ":warp:" + self._warp_key(clip)
        with self._lock:
            hit = self._clips.get(key)
        if hit is not None:
            return hit
        disk = self._disk_cache()
        stored = disk.get(key) if disk is not None else None
        if stored is None:
            from .stretch import stretch

            ins, outs = points
            ins = np.minimum(ins, audio.size / float(self.sample_rate))
            stored = stretch(audio, self.sample_rate, ins, outs)
            if disk is not None:
                disk.put(key, stored)
        with self._lock:
            self._clips.put(key, stored)
        return stored

    def _clip_key(self, clip: Clip) -> str:
        tm = self.clip_tempo(clip)
        correction = clip.correction
        return f"{clip.id}:au:" + digest(
            RENDER_VERSION,   # segmented rendering: older cached audio is not this
            RENDER_CACHE_VERSION,
            self._analysis_key(clip), correction, clip.quantize,
            clip.gain_db, clip.fade_in, clip.fade_out,
            clip.fade_in_shape, clip.fade_out_shape, clip.start_beat,
            clip.note_edits,
            clip.beat_edits, clip.beat_quantize, clip.beat_division, clip.beat_swing,
            getattr(clip, "align_anchors", None), getattr(clip, "align_strength", 1.0),
            getattr(clip, "breath_edits", None),
            [(r.start, r.end, r.midi) for r in self.reference_notes(clip)],
            # The scale the corrector will actually be handed, so that changing
            # the song's key is a cache miss for the clips that follow it -- and,
            # because only Scale mode reads a scale, for no others.
            correction.resolved_scale(
                self.project.score.key_root, self.project.score.key_mode
            ) if correction.scale_matters() else None,
            # Grid quantize reads the tempo map even when no written notes do.
            # Field by field rather than the map whole: bar_origin_beat moves the
            # bar grid alone and only beat work reads it (beat_moves quantizes
            # against tm.bar_to_beat(0)). Digesting the object wholesale made
            # moving bar 1 invalidate every clip's audio in the song -- 0.301 s
            # against 0.008 s on a four-part test, and four full-length pickles
            # rewritten to <project>/render/ -- for what the model documents as
            # moving "the bar grid alone".
            tm.events, tm.signatures,
            tm.bar_origin_beat if clip.has_beat_work() else None,
        )

    def clip_audio_window(
        self, clip: Clip, out_lo: float, out_hi: float
    ) -> np.ndarray | None:
        """The clip's processed audio between two moments in its own output.

        Returns ``None`` when the window is not worth taking -- no processing to
        do, or the clip is barely longer than the window -- and the caller
        should fall back to the whole clip.

        Never cached under the clip's key: the edges are approximate, because
        the effects and the grain train both start cold at the margin. The full
        render that follows produces the authoritative audio.
        """
        key = self._clip_key(clip)
        with self._lock:
            if key in self._clips:
                return None                  # the real thing is already here

        source = self.clip_source(clip)
        if source.size == 0:
            return None
        sr = self.sample_rate
        total = source.size / sr               # the *input* duration
        out_lo = max(0.0, out_lo)

        needs_pitch = clip.has_pitch_edits() or (
            clip.correction.enabled and clip.correction.mode is not PitchMode.OFF
        )
        needs_time = (
            (clip.quantize.enabled and clip.quantize.mode is not QuantizeMode.OFF)
            or clip.has_time_edits()
        )
        needs_formant = (
            abs(clip.correction.formant_shift) > 1e-3 or clip.has_formant_edits()
        )
        needs_level = clip.has_level_edits()
        needs_harmony = clip.has_harmonies()
        if clip.has_beat_work():
            # Tightening moves audio across the whole take, so a window of it
            # cannot be computed from a window of the source. The full render
            # is authoritative here.
            return None
        if not (needs_pitch or needs_time or needs_formant or needs_level
                or needs_harmony):
            return None                      # slicing the source is free anyway

        clip_an = self.analyse(clip)
        reference = self.reference_notes(clip)

        time_map = None
        if needs_time:
            time_map = qz.build_time_map(
                clip_an, clip.quantize,
                reference=reference,
                tempo_map=self.clip_tempo(clip),
                clip_start_beat=clip.start_beat,
                edits=clip.note_edits, align_anchors=clip.align_anchors, align_strength=clip.align_strength,
            )

        # Both bounds asked of this function are in the clip's *output* time, so
        # both are clamped against the output duration. Clamping against `total`
        # -- the input duration -- was right only until a time map existed, and
        # then every window reaching past the recording's length came back short
        # with `_render_track_uncached` writing silence for the rest: with every
        # note slid +250 ms, a 0.6 s window ending just past a 4.5 s clip
        # returned 0.1 s instead of 0.35 s, and 200 ms of singing was simply
        # absent from the preview until the full render landed behind it.
        out_total = float(time_map.output_duration) if time_map is not None else total
        out_hi = min(out_total, out_hi) if out_hi > 0 else out_total
        if out_hi <= out_lo:
            return None
        if out_total < (out_hi - out_lo) * WINDOW_WORTH_IT:
            return None

        # Where in the recording this window comes from. With a time map that
        # is not the same stretch of time, which is the whole reason to ask the
        # map rather than assume.
        ctx = _ClipContext(clip=clip, source=source, analysis=clip_an, reference=reference,
                           time_map=time_map, out_total=out_total,
                           needs_pitch=needs_pitch, needs_time=needs_time,
                           needs_formant=needs_formant, needs_level=needs_level,
                           needs_harmony=needs_harmony)
        self._fill_curves(ctx)
        window = self._assemble(ctx, out_lo, out_hi)
        window = (window * _db_to_gain(clip.gain_db)).astype(np.float32)
        window = _apply_breaths(window, clip, time_map, sr, int(round(out_lo * sr)))
        return _fade_window(
            window, sr, int(round(out_lo * sr)), int(round(out_total * sr)),
            clip.fade_in, clip.fade_out, clip.fade_in_shape, clip.fade_out_shape,
        )

    def render_clip_span(self, clip: Clip, in_lo: float, in_hi: float) -> np.ndarray | None:
        """The clip's final audio for one stretch of its *input* (e.g. one sung
        note), exactly as the full render will have it -- the same segments, the
        same crossfades, clip gain and fades -- or None if the clip needs no
        processing (the caller can play the source as it is).

        This is what auditioning a note while dragging it plays: the drag is
        applied to a copy of the clip, so what you hear is what you will get,
        and the segments it renders are already cached when the edit lands.
        """
        source = self.clip_source(clip)
        if source.size == 0 or clip.has_beat_work():
            return None
        needs_pitch = clip.has_pitch_edits() or (
            clip.correction.enabled and clip.correction.mode is not PitchMode.OFF)
        needs_time = ((clip.quantize.enabled and clip.quantize.mode is not QuantizeMode.OFF)
                      or clip.has_time_edits())
        needs_formant = abs(clip.correction.formant_shift) > 1e-3 or clip.has_formant_edits()
        needs_level, needs_harmony = clip.has_level_edits(), clip.has_harmonies()
        if not (needs_pitch or needs_time or needs_formant or needs_level or needs_harmony):
            return None
        sr = self.sample_rate
        clip_an = self.analyse(clip)
        reference = self.reference_notes(clip)
        time_map = None
        if needs_time:
            time_map = qz.build_time_map(
                clip_an, clip.quantize, reference=reference,
                tempo_map=self.clip_tempo(clip),
                clip_start_beat=clip.start_beat, edits=clip.note_edits, align_anchors=clip.align_anchors, align_strength=clip.align_strength,
            )
        out_total = float(time_map.output_duration) if time_map is not None else source.size / sr
        ctx = _ClipContext(clip=clip, source=source, analysis=clip_an, reference=reference,
                           time_map=time_map, out_total=out_total,
                           needs_pitch=needs_pitch, needs_time=needs_time,
                           needs_formant=needs_formant, needs_level=needs_level,
                           needs_harmony=needs_harmony)
        self._fill_curves(ctx)
        to_out = (lambda t: float(time_map.to_output(t))) if time_map is not None else (lambda t: t)
        out_lo, out_hi = max(0.0, to_out(in_lo)), min(out_total, to_out(in_hi))
        if out_hi <= out_lo:
            return None
        window = self._assemble(ctx, out_lo, out_hi)
        window = (window * _db_to_gain(clip.gain_db)).astype(np.float32)
        window = _apply_breaths(window, clip, time_map, sr, int(round(out_lo * sr)))
        return _fade_window(
            window, sr, int(round(out_lo * sr)), int(round(out_total * sr)),
            clip.fade_in, clip.fade_out, clip.fade_in_shape, clip.fade_out_shape,
        )

    # ------------------------------------------------------------------
    # Segments
    # ------------------------------------------------------------------
    def _fill_curves(self, ctx: "_ClipContext") -> None:
        clip, clip_an = ctx.clip, ctx.analysis
        if ctx.needs_pitch:
            result = co.build_ratio_curve(
                clip_an, self._correction_for(clip), ctx.reference, clip.note_edits
            )
            ctx.ratio_times, ctx.ratio = result.times, result.ratio
        if clip.has_formant_edits():
            ctx.formant_times, ctx.formant_curve = note_formant_curve(clip_an, clip.note_edits)
        ctx.formant_shift = (
            clip.correction.formant_shift if clip.correction.preserve_formants else 0.0
        )

    def _segment_plan(self, ctx: "_ClipContext") -> list[tuple[float, float]]:
        """Cut points in *input* time, from the analysis alone (never from edits).

        Each cut is the middle of a gap between notes near SEGMENT_TARGET_SECONDS
        from the last; with no gap in reach, the quietest 10 ms in the allowed
        range. Deterministic, so the same clip always has the same segments.
        """
        total = ctx.source.size / float(self.sample_rate)
        key = f"{self._analysis_key(ctx.clip)}:{total:.4f}"
        with self._lock:
            plan = self._segment_plans.get(key)
        if plan is not None:
            return plan
        notes = sorted(ctx.analysis.notes, key=lambda n: n.start)
        gaps = [0.5 * (a.end + b.start) for a, b in zip(notes, notes[1:]) if b.start - a.end >= 0.03]
        sr = self.sample_rate
        hop = max(1, int(0.01 * sr))
        frames = ctx.source[: (ctx.source.size // hop) * hop].reshape(-1, hop) if ctx.source.size >= hop else None
        energy = (np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) if frames is not None
                  else np.zeros(0))
        cuts = []
        pos = 0.0
        while total - pos > SEGMENT_MAX_SECONDS:
            lo, hi = pos + SEGMENT_MIN_SECONDS, pos + SEGMENT_MAX_SECONDS
            in_reach = [g for g in gaps if lo <= g <= hi]
            if in_reach:
                cut = min(in_reach, key=lambda g: abs(g - (pos + SEGMENT_TARGET_SECONDS)))
            else:
                a, b = int(lo / 0.01), int(hi / 0.01)
                if b > a and b <= energy.size:
                    cut = (a + int(np.argmin(energy[a:b]))) * 0.01 + 0.005
                else:
                    cut = pos + SEGMENT_TARGET_SECONDS
            cuts.append(cut)
            pos = cut
        bounds = [0.0, *cuts, total]
        plan = list(zip(bounds[:-1], bounds[1:]))
        with self._lock:
            self._segment_plans[key] = plan
        return plan

    def _segment_key(self, ctx: "_ClipContext", in_lo: float, in_hi: float) -> str:
        """Everything that decides one segment's samples -- and nothing else, so an
        edit to a note elsewhere in the clip leaves this segment's key alone."""
        clip, clip_an = ctx.clip, ctx.analysis
        reach = WINDOW_MARGIN_SECONDS + SEGMENT_XFADE_SECONDS + 0.05
        lo, hi = in_lo - reach, in_hi + reach

        def curve(times, values):
            if times is None or values is None:
                return None
            t = np.asarray(times, dtype=np.float64)
            m = (t >= lo) & (t <= hi)
            return (np.round(t[m], 6).tobytes(), np.round(np.asarray(values)[m], 7).tobytes())

        tmap = None
        if ctx.time_map is not None and not self._locally_untimed(ctx, lo, hi):
            it = np.asarray(ctx.time_map.input_times, dtype=np.float64)
            ot = np.asarray(ctx.time_map.output_times, dtype=np.float64)
            m = (it >= lo - 1.0) & (it <= hi + 1.0)
            origin = float(ctx.time_map.to_output(in_lo))
            tmap = (np.round(it[m] - in_lo, 6).tobytes(), np.round(ot[m] - origin, 6).tobytes())
        edits = {}
        for note in clip_an.notes:
            if note.end >= lo and note.start <= hi:
                k = co.note_key_for(clip_an, note)
                e = clip.note_edits.get(k)
                if e is not None:
                    edits[k] = e
        return f"{clip.id}:seg:" + digest(
            self._analysis_key(clip), round(in_lo, 6), round(in_hi, 6),
            curve(ctx.ratio_times, ctx.ratio), curve(ctx.formant_times, ctx.formant_curve),
            tmap, edits, ctx.formant_shift, ctx.needs_level, ctx.needs_harmony,
            bool(ctx.needs_pitch or ctx.needs_formant or tmap is not None),
            clip.harmony_intervals() if ctx.needs_harmony else None, self.sample_rate,
        )

    @staticmethod
    def _locally_untimed(ctx: "_ClipContext", lo: float, hi: float) -> bool:
        """Does the clip's time map leave [lo, hi] (input time) exactly as it was --
        a pure shift, no stretch? Then that stretch renders as if it had no map:
        an edit that moves one note does not touch the rest of the clip."""
        tm = ctx.time_map
        if tm is None:
            return True
        it = np.asarray(tm.input_times, dtype=np.float64)
        if np.any((it > lo) & (it < hi)):
            return False
        shift_lo = float(tm.to_output(lo)) - lo
        shift_hi = float(tm.to_output(hi)) - hi
        return abs(shift_lo - shift_hi) < 1e-9

    def _assemble(self, ctx: "_ClipContext", out_lo: float, out_hi: float) -> np.ndarray:
        """Processed audio for [out_lo, out_hi) of the clip's output, from segments."""
        sr = self.sample_rate
        xf = SEGMENT_XFADE_SECONDS
        n_out = max(0, int(round((out_hi - out_lo) * sr)))
        out = np.zeros(n_out, dtype=np.float32)
        plan = self._segment_plan(ctx)
        to_out = (lambda t: float(ctx.time_map.to_output(t))) if ctx.time_map is not None else (lambda t: t)
        self.segments_rendered = 0
        for i, (a, b) in enumerate(plan):
            oa = 0.0 if i == 0 else to_out(a)
            ob = ctx.out_total if i == len(plan) - 1 else to_out(b)
            ext_lo = oa - (xf if i > 0 else 0.0)
            ext_hi = ob + (xf if i < len(plan) - 1 else 0.0)
            if ext_hi <= out_lo or ext_lo >= out_hi:
                continue
            key = self._segment_key(ctx, a, b)
            piece = self._segments.get(key)
            if piece is None:
                piece = self._span(ctx, ext_lo, ext_hi)
                self._segments.put(key, piece)
                self.segments_rendered += 1
            # Crossfade weights: linear, complementary across each internal cut.
            n = piece.size
            w = np.ones(n, dtype=np.float32)
            if i > 0:
                k = min(n, int(round(2 * xf * sr)))
                w[:k] = np.linspace(0.0, 1.0, k, endpoint=False, dtype=np.float32)
            if i < len(plan) - 1:
                k = min(n, int(round(2 * xf * sr)))
                w[n - k:] *= np.linspace(1.0, 0.0, k, endpoint=False, dtype=np.float32)
            start = int(round(ext_lo * sr)) - int(round(out_lo * sr))
            lo_i, hi_i = max(0, start), min(n_out, start + n)
            if hi_i > lo_i:
                out[lo_i:hi_i] += piece[lo_i - start:hi_i - start] * w[lo_i - start:hi_i - start]
        return out

    def _span(self, ctx: "_ClipContext", out_lo: float, out_hi: float) -> np.ndarray:
        """Processed (pre-gain, pre-fade) audio for one stretch of output time."""
        clip, clip_an = ctx.clip, ctx.analysis
        sr = self.sample_rate
        source = ctx.source
        total = source.size / sr
        time_map = ctx.time_map
        out_lo = max(0.0, out_lo)
        out_hi = min(ctx.out_total, out_hi)
        want = int(round((out_hi - out_lo) * sr))
        if want <= 0:
            return np.zeros(0, dtype=np.float32)
        if time_map is not None:
            in_lo = float(time_map.to_input(out_lo))
            in_hi = float(time_map.to_input(out_hi))
        else:
            in_lo, in_hi = out_lo, out_hi

        margin = WINDOW_MARGIN_SECONDS
        take_lo = max(0.0, in_lo - margin)
        take_hi = min(total, in_hi + margin)
        # A degenerate time map can land the window outside the recording; the
        # caller caches and measures what comes back, so that is silence.
        if take_hi <= take_lo:
            return np.zeros(want, dtype=np.float32)

        lo_frame = int(round(take_lo * sr))
        hi_frame = int(round(take_hi * sr))
        audio = source[lo_frame:hi_frame].copy()
        if audio.size == 0:
            return np.zeros(want, dtype=np.float32)

        if ctx.needs_level:
            shifted = an.slice_analysis(clip_an, take_lo, take_hi)
            audio = apply_note_gain(audio, sr, shifted, clip.note_edits)

        ratio_times = ratio = None
        if ctx.needs_pitch and ctx.ratio_times is not None:
            ratio_times, ratio = ctx.ratio_times - take_lo, ctx.ratio

        formant_times = formant_curve = None
        if ctx.formant_times is not None:
            formant_times, formant_curve = ctx.formant_times - take_lo, ctx.formant_curve

        # Two axes, two origins. The slice starts at take_lo in the recording,
        # which lands at a *different* moment in the output once anything has
        # been warped -- so each array is rebased by its own origin. Rebasing
        # both by take_lo silently drags the window off the audio it named.
        out_origin = take_lo
        local_map = None
        if time_map is not None:
            out_origin = float(time_map.to_output(take_lo))
            local_map = psola.TimeMap(
                output_times=np.asarray(time_map.output_times, dtype=float) - out_origin,
                input_times=np.asarray(time_map.input_times, dtype=float) - take_lo,
            ).sanitise()

        # Say how much output is wanted rather than letting the rebased map
        # decide: its last anchor stops short of the margin, and the tail would
        # come back as silence that the trim below then counts as audio.
        wanted_out = (out_hi - out_lo) + 2.0 * margin

        formant_shift = ctx.formant_shift

        # Same extra voices as the full render, on the same axis.
        harmony = None
        if ctx.needs_harmony:
            harmony = harmony_voices(
                audio, sr, clip_an, clip.note_edits, clip.harmony_intervals(),
                ratio_times=ratio_times, ratio=ratio, time_map=local_map,
                formant_semitones=formant_shift,
                output_duration=wanted_out,
                origin=take_lo,
            )

        # Resynthesised only when the full render would be. A clip with just a
        # level or harmony edit is plain source audio there, and running it
        # through PSOLA here made the preview a different sound from the song.
        resynth = ctx.needs_pitch or ctx.needs_formant or (
            ctx.needs_time and not self._locally_untimed(ctx, take_lo, take_hi))
        if resynth:
            processed = psola.process(
                audio, sr,
                clip_an.f0.times - take_lo, clip_an.f0.f0, clip_an.f0.voiced,
                time_map=local_map,
                pitch_ratio_times=ratio_times,
                pitch_ratio=ratio,
                formant_semitones=formant_shift,
                formant_curve_times=formant_times,
                formant_curve_semitones=formant_curve,
                output_duration=wanted_out,
            )
        else:
            processed = audio

        if harmony is not None:
            shared = min(len(processed), len(harmony))
            processed = np.asarray(processed, dtype=np.float32).copy()
            processed[:shared] += harmony[:shared].astype(np.float32)

        # Trim the margins off in *output* time, measured from where the slice
        # begins on that axis.
        head = int(round((out_lo - out_origin) * sr))
        if head < 0:
            # Output before the first input sample (a note slid later at the very
            # start): nothing was sung there, so it is silence, not a wrapped slice.
            processed = np.concatenate([np.zeros(-head, dtype=np.float32),
                                        np.asarray(processed, dtype=np.float32)])
            head = 0
        window = processed[head:head + want]
        if window.size < want:
            window = np.pad(window, (0, want - window.size))
        return np.asarray(window, dtype=np.float32)

    def clip_audio(self, clip: Clip) -> np.ndarray:
        """Processed mono audio for one clip: trimmed, retimed, retuned, faded."""
        key = self._clip_key(clip)
        with self._lock:
            hit = self._clips.get(key)
        if hit is not None:
            return hit

        disk = self._disk_cache()
        if disk is not None:
            stored = disk.get(key)
            if stored is not None:
                with self._lock:
                    self._clips.put(key, stored)
                return stored

        audio = self.clip_source(clip).copy()
        if audio.size == 0:
            return audio

        # Beatboxing kept as audio: move, silence and level the hits in the
        # recording itself, before anything else looks at it.
        if clip.has_beat_work():
            from .tighten import apply as tighten

            audio = tighten(audio, self.sample_rate, self.beat_moves(clip))

        # Hand edits are applied even when automatic correction is off, so
        # moving one note never means switching the whole clip on.
        needs_pitch = clip.has_pitch_edits() or (
            clip.correction.enabled and clip.correction.mode is not PitchMode.OFF
        )
        needs_time = (
            (clip.quantize.enabled and clip.quantize.mode is not QuantizeMode.OFF)
            or clip.has_time_edits()
        )
        needs_formant = (
            abs(clip.correction.formant_shift) > 1e-3 or clip.has_formant_edits()
        )
        needs_level = clip.has_level_edits()
        needs_harmony = clip.has_harmonies()

        harmony = None
        time_map = None                      # (breath edits follow it, in every path below)
        if (needs_pitch or needs_time or needs_formant or needs_level or needs_harmony) \
                and not clip.has_beat_work():
            # Segmented: the same pieces a windowed preview is made of.
            clip_an = self.analyse(clip)
            reference = self.reference_notes(clip)
            time_map = None
            if needs_time:
                time_map = qz.build_time_map(
                    clip_an, clip.quantize, reference=reference,
                    tempo_map=self.clip_tempo(clip),
                    clip_start_beat=clip.start_beat, edits=clip.note_edits, align_anchors=clip.align_anchors, align_strength=clip.align_strength,
                )
            out_total = float(time_map.output_duration) if time_map is not None \
                else audio.size / float(self.sample_rate)
            ctx = _ClipContext(clip=clip, source=audio, analysis=clip_an, reference=reference,
                               time_map=time_map, out_total=out_total,
                               needs_pitch=needs_pitch, needs_time=needs_time,
                               needs_formant=needs_formant, needs_level=needs_level,
                               needs_harmony=needs_harmony)
            self._fill_curves(ctx)
            audio = self._assemble(ctx, 0.0, out_total)
            audio = audio * _db_to_gain(clip.gain_db)
            audio = _apply_breaths(audio, clip, time_map, self.sample_rate)
            audio = _fade(
                audio, self.sample_rate, clip.fade_in, clip.fade_out,
                clip.fade_in_shape, clip.fade_out_shape,
            ).astype(np.float32)
            with self._lock:
                self._clips.put(key, audio)
            if disk is not None:
                disk.put(key, audio)
            return audio

        if needs_pitch or needs_time or needs_formant or needs_level or needs_harmony:
            clip_an = self.analyse(clip)
            reference = self.reference_notes(clip)

            if needs_level:
                audio = apply_note_gain(audio, self.sample_rate, clip_an, clip.note_edits)

            ratio_times = ratio = None
            if needs_pitch:
                result = co.build_ratio_curve(
                    clip_an, self._correction_for(clip), reference, clip.note_edits
                )
                ratio_times, ratio = result.times, result.ratio

            formant_times = formant_curve = None
            if clip.has_formant_edits():
                formant_times, formant_curve = note_formant_curve(
                    clip_an, clip.note_edits
                )

            time_map = None
            if needs_time:
                time_map = qz.build_time_map(
                    clip_an, clip.quantize,
                    reference=reference,
                    tempo_map=self.clip_tempo(clip),
                    clip_start_beat=clip.start_beat,
                    edits=clip.note_edits, align_anchors=clip.align_anchors, align_strength=clip.align_strength,
                )

            # Built from the audio as sung, before the real voice is retuned:
            # a harmony is a copy of the note, not a copy of the correction.
            if needs_harmony:
                harmony = harmony_voices(
                    audio, self.sample_rate, clip_an, clip.note_edits,
                    clip.harmony_intervals(),
                    ratio_times=ratio_times, ratio=ratio, time_map=time_map,
                    formant_semitones=(
                        clip.correction.formant_shift
                        if clip.correction.preserve_formants else 0.0
                    ),
                )

        if needs_pitch or needs_time or needs_formant:
            audio = psola.process(
                audio, self.sample_rate,
                clip_an.f0.times, clip_an.f0.f0, clip_an.f0.voiced,
                time_map=time_map,
                pitch_ratio_times=ratio_times,
                pitch_ratio=ratio,
                formant_semitones=(
                    clip.correction.formant_shift if clip.correction.preserve_formants else 0.0
                ),
                formant_curve_times=formant_times,
                formant_curve_semitones=formant_curve,
            )

        if harmony is not None:
            # Summed before the clip gain and the fades, so the extra voices
            # get both -- and so they are part of what gets cached.
            shared = min(len(audio), len(harmony))
            audio = np.asarray(audio, dtype=np.float32).copy()
            audio[:shared] += harmony[:shared].astype(np.float32)

        audio = audio * _db_to_gain(clip.gain_db)
        audio = _apply_breaths(audio, clip, time_map, self.sample_rate)
        audio = _fade(
            audio, self.sample_rate, clip.fade_in, clip.fade_out,
            clip.fade_in_shape, clip.fade_out_shape,
        )
        audio = audio.astype(np.float32)

        with self._lock:
            self._clips.put(key, audio)
        if disk is not None:
            disk.put(key, audio)
        return audio

    # ------------------------------------------------------------------
    # Chains
    # ------------------------------------------------------------------
    def _chain_for(self, owner_id: str, chain) -> ChainRuntime:
        with self._lock:
            runtime = self._chains.get(owner_id)
            runtime = runtime.refresh(chain) if runtime else ChainRuntime.build(chain)
            self._chains[owner_id] = runtime
        for error in runtime.errors:
            if error not in self.warnings:
                self.warnings.append(error)
        return runtime

    # ------------------------------------------------------------------
    # Mixing
    # ------------------------------------------------------------------
    #: Tail allowed for at the end of the cached full-song track buffers.
    FULL_TAIL_SECONDS = 4.0

    def full_length(self) -> int:
        """Frames in the cached whole-song track buffers.

        Deliberately independent of any request: it is part of the cache key,
        so it must not change just because a different range was asked for.
        """
        tm = self.project.score.tempo_map
        end_beat = max(4.0, self.project.end_beat())
        seconds = tm.beat_to_time(end_beat) + self.FULL_TAIL_SECONDS
        return max(1, int(round(seconds * self.sample_rate)))

    @staticmethod
    def _slice(buffer: np.ndarray, start: int, length: int) -> np.ndarray:
        """Take [start, start+length) from ``buffer``, zero-padded at the edges."""
        channels = buffer.shape[1] if buffer.ndim > 1 else 1
        out = np.zeros((length, channels), dtype=np.float32)
        lo = max(0, start)
        hi = min(len(buffer), start + length)
        if hi > lo:
            out[lo - start:hi - start] = buffer[lo:hi]
        return out

    def _window_of(self, buffer: np.ndarray, start: int, length: int | None) -> np.ndarray:
        """The requested stretch of a whole-song buffer, copying only if it must.

        A request counts as "the whole song" once it covers half of it, so it
        can still be shorter than the buffer -- a short tail is enough. Handing
        the buffer back uncut crashed the mix for any part routed straight to
        master; parts on the choir bus survived only because bus sums are sized
        from whatever arrives. It surfaced with beat tracks, which go to master,
        but a lead vocal would have done the same.

        A view costs nothing, which matters here: this runs for every part on
        every render. Only a window running past the end of the buffer needs
        the zero-padded copy -- and that case used to come back *short*.
        """
        if length is None:
            return buffer
        if start >= 0 and start + length <= len(buffer):
            return buffer[start:start + length]
        return self._slice(buffer, start, length)

    def _frame_window(self, request: RenderRequest) -> tuple[int, int]:
        tm = self.project.score.tempo_map
        sr = self.sample_rate
        start = int(round(tm.beat_to_time(max(0.0, request.start_beat)) * sr))
        end_beat = request.end_beat
        if end_beat is None:
            end_beat = max(self.project.end_beat(), request.start_beat + 1.0)
        end = int(round(tm.beat_to_time(end_beat) * sr))
        # A section bounce stops where the section does. Its "tail" was simply
        # the next two seconds of the song, next verse and all, hard-cut.
        if not (request.for_export and request.end_beat is not None):
            end += int(request.tail_seconds * sr)
        return start, max(start + sr // 10, end)

    def track_key(self, track: Track) -> str:
        """Everything that changes a track's rendered audio -- and nothing else.

        Level, pan and the MIDI/audio blend are applied *after* this stage, so
        they are deliberately absent: moving a fader must not invalidate the
        effects that were already computed.
        """
        clips = [
            (self._clip_key(c), c.start_beat, c.mute, self._warp_key(c))
            for c in self.project.clips_on(track.id)
        ]
        # A placement *and* the pattern it plays. Digesting only the placement
        # would make editing a step invisible here: the model changes and the
        # old drums keep playing -- the de-esser's failure shape exactly, stored
        # perfectly and heard nowhere.
        placed = [
            (c, self.project.pattern_by_id(c.pattern_id))
            for c in self.project.pattern_clips_on(track.id)
        ]
        instrument = self._instrument_desc(track)
        moving ={k: v for k, v in (track.automation or {}).items() if k.startswith(("fx:", "plugin:"))}
        return f"{track.id}:" + digest(
            clips, placed, track.fx, self.full_length(), self.sample_rate, instrument,
            self._key_desc(track.fx, track.id), getattr(track, "frozen_file", ""),
            moving or None,
        )

    # ------------------------------------------------------------------
    # Sidechain keys
    # ------------------------------------------------------------------
    def key_source(self, chain, owner_id: str = "") -> str:
        """The part a chain's compressor or gate listens to, or "".

        A slot names its key part in its ``sidechain`` param. One key per chain
        (the real-time engine routes one sidechain input to each stage): the
        first live slot that names an existing part, other than the owner, wins.
        """
        if chain is None or chain.bypassed:
            return ""
        for slot in chain.slots:
            source = str((slot.params or {}).get("sidechain") or "")
            if (slot.enabled and slot.kind == "builtin" and source and source != owner_id
                    and self.project.track_by_id(source) is not None):
                return source
        return ""

    @staticmethod
    def _keying() -> set:
        """Parts whose key is being worked out on this thread, to stop two parts
        keying each other from recursing forever. Such a loop keys nothing (and
        says so)."""
        keying = getattr(_KEYING, "ids", None)
        if keying is None:
            keying = _KEYING.ids = set()
        return keying

    def _key_desc(self, chain, owner_id: str):
        """What a chain's key is made of, for that owner's cache key."""
        source = self.key_source(chain, owner_id)
        if not source:
            return None
        keying = self._keying()
        if owner_id in keying or source in keying:
            return ("loop", source)
        track = self.project.track_by_id(source)
        if not self.project.audible(track):
            return (source, "silent")
        keying.add(owner_id)
        try:
            return (source, self.track_key(track))
        finally:
            keying.discard(owner_id)

    def _key_for(self, source: str, start_frame: int, length: int | None,
                 whole: bool = False) -> np.ndarray:
        """The key signal: the source part after its effects and before its fader,
        mono, over the same frames as the signal it controls.

        A muted (or soloed-out) source keys nothing -- the real-time engine
        silences the part's key send along with the part. A loop of parts keying
        each other keys nothing either.
        """
        n = self.full_length() if length is None else length
        silent = np.zeros((n, 1), dtype=np.float32)
        track = self.project.track_by_id(source)
        if track is None or not self.project.audible(track):
            return silent
        keying = self._keying()
        if source in keying:
            message = f"{track.name}: sidechain loop -- parts keying each other key nothing"
            if message not in self.warnings:
                self.warnings.append(message)
            return silent
        keying.add(source)
        try:
            audio = self.render_track(track, start_frame, length, whole=whole)
        finally:
            keying.discard(source)
        if audio is None:
            return silent
        out = np.asarray(audio[:, :1], dtype=np.float32)
        if len(out) < n:
            out = np.vstack([out, np.zeros((n - len(out), 1), dtype=np.float32)])
        return out[:n]

    #: A request narrower than this much of the song gets its own render
    #: instead of building the whole-song buffer first. Anything wider is
    #: treated as "the song", because building it once and slicing is what
    #: keeps moving around a finished mix free.
    WINDOW_FRACTION = 0.5

    def _is_whole_song(self, start_frame: int, length: int | None) -> bool:
        """Should this request build (or reuse) the whole-song buffer?

        Deliberately not "does it reach full_length()": that includes a two
        second tail no request ever asks for, so such a test is never true and
        the whole-song buffer would never be built at all -- which quietly
        turns a fader move back into a re-render.
        """
        if length is None:
            return True
        if start_frame > 0:
            return False
        return length >= self.full_length() * self.WINDOW_FRACTION

    def render_track(
        self, track: Track, start_frame: int = 0, length: int | None = None,
        whole: bool = False,
    ) -> np.ndarray | None:
        """Track audio after its own FX, for the requested window.

        A cached whole-song buffer is sliced, which is what makes moving around
        a finished song free. But when there is no such buffer -- the moment
        after an edit -- building one costs a pass over the entire song before
        the few bars being listened to can be mixed. So a windowed request
        renders just its window instead.

        The part's effects start cold at the window's edge, so a reverb tail
        reaching into it is missing until the full render lands behind this and
        replaces it. That is the same trade the focused preview already makes,
        and it is the difference between hearing an edit now or in a few
        seconds.
        """
        if whole:
            # Exports: always the authoritative whole-song buffer, sliced. The
            # windowed path is an approximation for hearing an edit quickly --
            # effects and pitch work start cold at its edge -- and an exported
            # chorus must sound exactly as it does in the song.
            full = self.render_track_full(track)
            return None if full is None else self._window_of(full, start_frame, length)
        key = self.track_key(track)
        cached = self._tracks_rendered.get(key)
        if cached is not None:
            if cached.size == 0:
                return None
            if self._is_whole_song(start_frame, length):
                return self._window_of(cached, start_frame, length)
            return self._slice(cached, start_frame, length)

        if self._is_whole_song(start_frame, length):
            full = self.render_track_full(track)
            return None if full is None else self._window_of(full, start_frame, length)

        span_key = f"{key}:span:{start_frame}:{length}"
        hit = self._tracks_rendered.get(span_key)
        if hit is not None:
            return None if hit.size == 0 else hit

        result = self._render_track_uncached(track, start_frame, length)
        self._tracks_rendered.put(
            span_key, result if result is not None else np.zeros((0, 1), dtype=np.float32)
        )
        return result

    def render_track_full(self, track: Track) -> np.ndarray | None:
        key = self.track_key(track)
        cached = self._tracks_rendered.get(key)
        if cached is not None:
            return None if cached.size == 0 else cached

        result = self._render_track_uncached(track, 0, self.full_length())
        if self.track_key(track) != key:
            # The part was edited while it rendered (the render worker reads the live
            # project): this audio may be half old, half new, so it is not filed under
            # either. Seen with automation drawn during a render: the new lane's audio
            # was cached under the key of the part without it, and stayed when the lane
            # was deleted.
            return result
        self._tracks_rendered.put(
            key, result if result is not None else np.zeros((0, 1), dtype=np.float32)
        )
        return result

    def dry_key(self, track: Track) -> str:
        """Everything that changes a track's audio *before* its effects.

        :meth:`track_key` minus the chain: what the real-time engine needs to
        know to decide whether a part's stem file must be written again. An
        effect edit leaves this alone, because the engine runs the chain itself.
        """
        clips = [
            (self._clip_key(c), c.start_beat, c.mute, self._warp_key(c))
            for c in self.project.clips_on(track.id)
        ]
        placed = [
            (c, self.project.pattern_by_id(c.pattern_id))
            for c in self.project.pattern_clips_on(track.id)
        ]
        instrument = self._instrument_desc(track)
        return f"{track.id}:dry:" + digest(clips, placed, self.full_length(), self.sample_rate, instrument)

    def _instrument_desc(self, track: Track):
        """What decides an instrument part's dry audio, for track_key and dry_key.

        Carries the same MPE flag and sampler file identity as _instrument_dry's
        own key: without them, toggling MPE or replacing the sampler's file kept
        serving the cached part.
        """
        if getattr(track, "kind", "voice") != "instrument":
            return None
        part = self.project.part_for_track(track)
        inst = track.instrument
        return (inst,
                [(n.start_beat, n.end_beat, n.pitch, getattr(n, "velocity", 96),
                  getattr(n, "release_velocity", 64), sorted((getattr(n, "expression", None) or {}).items()))
                 for n in (part.notes if part else [])],
                self.project.score.tempo_map, mpe_for(track),
                self._sampler_ident(inst) if getattr(inst, "kind", "") == "sampler" else None)

    def _instrument_dry(self, track: Track, start_frame: int, length: int) -> np.ndarray | None:
        """An instrument part: its notes through its instrument, mono like every part
        (the track chain and the mixer work on mono parts)."""
        part = self.project.part_for_track(track)
        notes = self.instrument_notes(track)
        if not notes:
            return None
        sr = self.sample_rate
        tm = self.project.score.tempo_map
        inst = track.instrument
        host = None
        if inst.kind == "vst3" and inst.plugin_path and self.instrument_host is not None:
            try:
                host = self.instrument_host()
            except Exception:  # noqa: BLE001
                host = None
        key = f"{track.id}:inst:" + digest(
            [(n.start_beat, n.end_beat, n.pitch, getattr(n, "velocity", 96),
                           getattr(n, "release_velocity", 64), sorted((getattr(n, "expression", None) or {}).items())) for n in notes],
            inst, self.full_length(), sr, tm, host is not None, mpe_for(track),
            self._sampler_ident(inst) if inst.kind == "sampler" else None,
        )
        cached = self._tracks_rendered.get(key)
        if cached is None:
            total = self.full_length()
            if inst.kind == "vst3" and inst.plugin_path:
                cached = None
                if host is not None:
                    cached = self._hosted_instrument(host, inst, notes, total, mpe=mpe_for(track))
                if cached is None:
                    cached = self._vst3_instrument(inst, notes, total)
                if cached is not None and not np.any(cached):
                    name = inst.plugin_name or Path(inst.plugin_path).stem
                    self.warnings.append(
                        f"{track.name}: {name} made no sound -- pick a sound in its window "
                        f"(press ⚙ Plugin ▸ on the track to open its window)")
            elif inst.kind == "sampler":
                from . import sampler, synth

                km = self.sampler_keymap(inst)
                cached = sampler.render(km, synth.notes_for(notes, tm, sr), total, sr) \
                    if km is not None else None
            else:
                from . import synth

                cached = synth.render(synth.notes_for(notes, tm, sr), total, sr, inst.preset)
            if cached is None:
                cached = np.zeros(0, dtype=np.float32)
            self._tracks_rendered.put(key, cached)
        if cached.size == 0 or not np.any(cached):
            return None
        out = np.zeros(length, dtype=np.float32)
        lo = max(0, start_frame)
        hi = min(len(cached), start_frame + length)
        if hi > lo:
            out[lo - start_frame:hi - start_frame] = cached[lo:hi]
        return out

    # -- the built-in sampler (dsp/sampler.py) -----------------------------------
    def sampler_sound(self, settings) -> np.ndarray:
        """The sampler's sound, mono at the project rate (empty if it has none)."""
        if not settings.file or self.session.folder is None:
            return np.zeros(0, dtype=np.float32)
        path = self.session.audio_dir / settings.file
        if not path.exists():
            return np.zeros(0, dtype=np.float32)
        key = f"sampler:{settings.file}:{file_identity(path)}:{int(self.sample_rate)}"
        cached = self._sources.get(key)
        if cached is not None:
            return cached
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        if sr != self.sample_rate:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=self.sample_rate,
                                    res_type="soxr_hq").astype(np.float32)
        self._sources.put(key, mono)
        return mono

    def _sampler_ident(self, inst) -> str:
        settings = inst.sampler
        if not settings.file or self.session.folder is None:
            return ""
        path = self.session.audio_dir / settings.file
        return file_identity(path) if path.exists() else ""

    def sampler_keymap(self, inst):
        """The zones and buffers a sampler instrument plays (cached by what decides them)."""
        from . import sampler

        settings = inst.sampler
        key = sampler.keymap_digest(settings, self._sampler_ident(inst), self.sample_rate)
        with self._lock:
            store = self.__dict__.setdefault("_keymaps", OrderedDict())
            km = store.get(key)
            if km is not None:
                store.move_to_end(key)
                return km
        audio = self.sampler_sound(settings)
        if audio.size < 2:
            return None
        km = sampler.build_keymap(settings, audio, self.sample_rate)
        with self._lock:
            store[key] = km
            while len(store) > 6:
                store.popitem(last=False)
        return km

    def sampler_server_keymap(self, inst) -> dict | None:
        """The keymap as files + JSON, for the audio server's sampler (live playing)."""
        from . import sampler

        km = self.sampler_keymap(inst)
        if km is None or self.session.folder is None:
            return None
        key = sampler.keymap_digest(inst.sampler, self._sampler_ident(inst), self.sample_rate)
        return sampler.write_keymap(km, self.session.render_dir / "sampler", key, self.sample_rate)

    def instrument_notes(self, track: Track) -> list:
        """Everything an instrument part plays: its own written notes, plus the notes
        of every melodic pattern painted on its lane (looped or cut as placed)."""
        from ..core.model import Note
        from .patterns import note_positions

        part = self.project.part_for_track(track)
        notes = list(part.notes) if part is not None else []
        for clip in self.project.pattern_clips_on(track.id):
            pattern = self.project.pattern_by_id(clip.pattern_id)
            if clip.mute or pattern is None or getattr(pattern, "kind", "drums") != "notes":
                continue
            for a, b, pitch, vel in note_positions(pattern, clip.length_beats):
                notes.append(Note(start_beat=clip.start_beat + a, end_beat=clip.start_beat + b,
                                  pitch=pitch, velocity=vel, id="pn"))
        notes.sort(key=lambda n: (n.start_beat, n.pitch))
        return notes

    def _hosted_instrument(self, host, inst, notes, total: int, mpe: bool | None = None) -> np.ndarray | None:
        """The instrument rendered by the audio server, summed to mono; None if it failed."""
        sr = self.sample_rate
        tm = self.project.score.tempo_map
        events = [[int(n.pitch), float(tm.beat_to_time(n.start_beat)), float(tm.beat_to_time(n.end_beat)),
                   max(1, min(127, int(getattr(n, "velocity", 96) or 96)))] for n in notes]
        timed = None
        use_mpe = bool(getattr(inst, "mpe", False)) if mpe is None else bool(mpe)
        expressive = any(getattr(n, "expression", None) for n in notes)
        lifted = any(getattr(n, "release_velocity", 64) != 64 for n in notes)
        if use_mpe or expressive or lifted:
            timed = self.midi_events(inst, notes, use_mpe)
        try:
            if timed is not None:
                audio = host(inst, events, total / float(sr), sr, events=timed)
            else:
                audio = host(inst, events, total / float(sr), sr)
        except Exception as exc:  # noqa: BLE001 - fall back to the offline host
            self.warnings.append(f"instrument (audio server): {exc}")
            return None
        if audio is None:
            return None
        audio = np.asarray(audio, dtype=np.float32)
        mono = audio.mean(axis=0) if audio.ndim == 2 else audio
        out = np.zeros(total, dtype=np.float32)
        out[: min(total, len(mono))] = mono[:total]
        return out

    def midi_events(self, inst, notes, use_mpe: bool | None = None) -> list:
        """Notes (with their expression) as exact timed MIDI, [[seconds, b0, b1(, b2)]...]:
        MPE when the track's MPE switch is on (each note its own channel, its own bend,
        slide and press); otherwise one channel, the newest note's bend merged in."""
        from ..midi import mpe

        tm = self.project.score.tempo_map
        as_dicts = []
        for n in notes:
            start = float(tm.beat_to_time(n.start_beat))
            curves = {}
            for name, curve in (getattr(n, "expression", None) or {}).items():
                curves[name] = [(float(tm.beat_to_time(n.start_beat + float(off))) - start, float(v))
                                for off, v in curve]
            as_dicts.append({"pitch": int(n.pitch), "start": start, "end": float(tm.beat_to_time(n.end_beat)),
                             "velocity": max(1, min(127, int(getattr(n, "velocity", 96) or 96))),
                             "release_velocity": int(getattr(n, "release_velocity", 64)),
                             "expression": curves})
        mode = "mpe" if (bool(getattr(inst, "mpe", False)) if use_mpe is None else use_mpe) else "single"
        # Plain MIDI: the usual +/-2 semitone wheel most instruments assume.
        encoder = mpe.MpeEncoder(mode, mpe.MEMBER_BEND_DEFAULT if mode == "mpe" else mpe.MASTER_BEND_DEFAULT)
        return [[round(t, 6), *list(m)] for t, m in encoder.setup() + encoder.encode(as_dicts)]

    def _vst3_instrument(self, inst, notes, total: int) -> np.ndarray | None:
        """A VST3 instrument played offline (pedalboard), summed to mono."""
        from ..fx.plugins import VST3_LOCK, load_vst3, on_plugin_thread

        def run():
            with VST3_LOCK:
                return self._vst3_instrument_locked(inst, notes, total, load_vst3)
        # Loaded, set up, played and dropped on the one plug-in thread, under the
        # plug-in lock (fx/plugins: never on a thread that ends, never two at once).
        return on_plugin_thread(run)

    def _vst3_instrument_locked(self, inst, notes, total: int, load_vst3) -> np.ndarray | None:
        plugin, error = load_vst3(inst.plugin_path, inst.plugin_name or None)
        if plugin is None:
            self.warnings.append(f"instrument: {error}")
            return None
        if inst.plugin_state:
            try:
                from ..fx.plugins import set_raw_state
                set_raw_state(plugin, base64.b64decode(inst.plugin_state))
            except Exception as exc:  # noqa: BLE001
                self.warnings.append(f"instrument state was rejected: {exc}")
        sr = self.sample_rate
        tm = self.project.score.tempo_map
        events = []
        for n in notes:
            a, b = tm.beat_to_time(n.start_beat), tm.beat_to_time(n.end_beat)
            vel = max(1, min(127, int(getattr(n, "velocity", 96) or 96)))
            events.append((bytes([0x90, int(n.pitch) & 0x7F, vel]), float(a)))
            events.append((bytes([0x80, int(n.pitch) & 0x7F, 0]), float(b)))
        events.sort(key=lambda e: e[1])
        try:
            # reset=False: renders run on a worker thread, and some instruments (LABS)
            # refuse a reset off the main thread. The instance is fresh anyway.
            audio = plugin(events, duration=total / float(sr), sample_rate=sr, num_channels=2, reset=False)
        except Exception as exc:  # noqa: BLE001 - never let a plugin kill a render
            self.warnings.append(f"instrument failed: {exc}")
            return None
        audio = np.asarray(audio, dtype=np.float32)
        mono = audio.mean(axis=0) if audio.ndim == 2 else audio
        out = np.zeros(total, dtype=np.float32)
        out[: min(total, len(mono))] = mono[:total]
        return out

    def track_dry(self, track: Track) -> np.ndarray | None:
        """The part before its effects, whole song, mono float32 -- or None if silent.

        Exactly the buffer :meth:`render_track_full` puts through the chain, so
        an engine that applies the same chain hears the same thing.
        """
        return self._track_dry(track, 0, self.full_length())

    def _frozen(self, track: Track, start_frame: int, length: int) -> np.ndarray | None:
        """A frozen track's audio for the window, from its file; None if not frozen."""
        name = getattr(track, "frozen_file", "")
        if not name or self.session.folder is None:
            return None
        path = self.session.audio_dir / name
        if not path.exists():
            self.warnings.append(f"{track.name}: its frozen audio is missing, so it plays live")
            return None
        cache_key = f"frozen:{name}:{int(self.sample_rate)}"
        data = self._sources.get(cache_key)
        if data is None:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            if sr != self.sample_rate:
                import librosa

                data = librosa.resample(data.T, orig_sr=sr, target_sr=self.sample_rate,
                                        res_type="soxr_hq").T.astype(np.float32)
            self._sources.put(cache_key, data)
        out = np.zeros((length, data.shape[1]), dtype=np.float32)
        lo, hi = max(0, start_frame), min(len(data), start_frame + length)
        if hi > lo:
            out[lo - start_frame:hi - start_frame] = data[lo:hi]
        return out

    def _render_track_uncached(
        self, track: Track, start_frame: int, length: int
    ) -> np.ndarray | None:
        frozen = self._frozen(track, start_frame, length)
        if frozen is not None:
            return frozen                     # no instrument, no effects: that is the point
        buffer = self._track_dry(track, start_frame, length)
        if buffer is None:
            return None
        runtime = self._chain_for(track.id, track.fx)
        source = self.key_source(track.fx, track.id)
        moving = self.fx_automation(track)
        # One call either way: a sidechain key must not cost the track its automation.
        key = self._key_for(source, start_frame, length) if source else None
        processed = runtime.process(buffer[:, None], self.sample_rate, sidechain=key,
                                    automation=moving or None,
                                    start_seconds=start_frame / float(self.sample_rate))
        return np.asarray(processed, dtype=np.float32)

    def fx_automation(self, track: Track) -> dict:
        """The track's automated effect parameters: {slot id: {param: (times s, values)}}.

        A built-in effect's parameter is keyed by its name; a VST3 effect's
        (``plugin:<slot id>:<index>``, normalised 0..1) by ``"#<index>"``, the
        plug-in's own parameter number -- the same one the real-time engine moves."""
        out: dict = {}
        tm = self.project.score.tempo_map
        vst_slots = {s.id for s in track.fx.slots if s.kind == "vst3"}
        for key, points in (track.automation or {}).items():
            if not points:
                continue
            if key.startswith("fx:") and key.count(":") == 3:
                _fx, slot_id, _effect, param = key.split(":")
            elif key.startswith("plugin:") and key.count(":") == 2:
                _p, slot_id, index = key.split(":")
                if slot_id not in vst_slots or not index.lstrip("-").isdigit():
                    continue                      # the instrument's, or a stale lane
                param = f"#{int(index)}"
            else:
                continue
            pts = sorted(points, key=lambda p: p.beat)
            out.setdefault(slot_id, {})[param] = (
                np.array([tm.beat_to_time(p.beat) for p in pts], dtype=float),
                np.array([float(p.value) for p in pts], dtype=float))
        return out

    def _track_dry(
        self, track: Track, start_frame: int, length: int
    ) -> np.ndarray | None:
        if getattr(track, "kind", "voice") == "instrument":
            return self._instrument_dry(track, start_frame, length)
        tm = self.project.score.tempo_map
        sr = self.sample_rate
        buffer = np.zeros(length, dtype=np.float32)
        wrote = False
        windowed = not self._is_whole_song(start_frame, length)

        for clip in self.project.clips_on(track.id):
            if clip.mute:
                continue
            at = int(round(tm.beat_to_time(clip.start_beat) * sr)) - start_frame
            stretched = self.warp_points(clip) is not None

            if windowed and not stretched:
                # A clip that cannot reach the window contributes nothing, and
                # asking for its slice fell back to processing all of it -- a
                # second of pitch correction to preview one bar elsewhere.
                if at >= length:
                    continue
                take = self.project.take_by_id(clip.take_id)
                longest = (clip.source_duration(take.duration) if take else 0.0) + 2.0
                if at + int(longest * sr) <= 0:
                    continue
                # Only the stretch of this clip that lands in the window, so a
                # two-bar preview does not pitch-shift a minute of singing.
                # Asked for in the clip's own output time, clamped at its
                # start: a clip that begins inside the window has nothing to
                # give before then.
                part = self.clip_audio_window(
                    clip, max(0.0, (0 - at) / sr), (length - at) / sr
                )
                if part is not None:
                    # The window's audio begins wherever the clip does within
                    # it -- at the window's start for a take that was already
                    # running, and at `at` for one that comes in part way
                    # through. Getting this wrong keeps the level plausible
                    # while sliding the singing to the wrong moment.
                    lo = max(0, at)
                    hi = min(length, lo + part.size)
                    if hi > lo:
                        buffer[lo:hi] += part[: hi - lo]
                        wrote = True
                    continue

            audio = self.warped_clip_audio(clip) if stretched else self.clip_audio(clip)
            if audio.size == 0:
                continue
            lo = max(0, at)
            hi = min(length, at + audio.size)
            if hi <= lo:
                continue
            buffer[lo:hi] += audio[lo - at:hi - at]
            wrote = True

        # Painted drum patterns. No windowed branch of their own: render_clip
        # is handed the window directly and counts every hit's frame from the
        # song's start, so a window is sample-identical to the same stretch of
        # the full render, hits still ringing in from before it included.
        #
        # Deliberately not gated on the track being a beat track. The editor
        # only paints patterns there, but a renderer that ignored them anywhere
        # else would drop drums in silence whenever the two disagreed.
        placements = self.project.pattern_clips_on(track.id)
        if placements:
            from .patterns import render_clip

            for placement in placements:
                source = self.project.pattern_by_id(placement.pattern_id)
                if placement.mute or source is None:
                    continue
                buffer += render_clip(
                    source, placement, tm, sr, start_frame, length,
                    voices=self.pattern_voices(source),
                )
                wrote = True

        if not wrote:
            return None
        return buffer

    # ------------------------------------------------------------------
    # Summing stages
    # ------------------------------------------------------------------
    def _track_pass(self, track: Track, start_frame: int, length: int,
                    whole: bool, key: str | None = None) -> str:
        """Which pass :meth:`render_track` will take here: full or windowed.

        Part of every summing stage's key, because the two do not produce the
        same samples: a windowed pass starts the part's effects cold at the
        window's edge, and is replaced by a slice of the whole-song buffer as
        soon as that buffer exists. A bus keyed on the track key alone would
        serve the preview's approximate audio as the full render's -- a plausible
        mix at a plausible level with the audio slightly wrong, which is this
        renderer's own failure shape.
        """
        if whole or self._is_whole_song(start_frame, length):
            return "full"
        key = self.track_key(track) if key is None else key
        return "full" if self._tracks_rendered.holds(key) else "span"

    def _contribution(self, track: Track, request: RenderRequest,
                      start_frame: int, length: int,
                      any_armed: bool, others: float) -> "_Contribution":
        """What one part will put into whatever it feeds, described first.

        Nothing here touches audio, which is the point: the bus and master keys
        are made of these descriptions, so both stages can be looked up before a
        single sample has been mixed.
        """
        part = self.project.part_for_track(track)
        # The recording half of the MIDI<->sung crossfade, but only when the
        # other half will actually sound. `_guide_tones` is skipped entirely
        # unless the transport's MIDI GUIDE switch is on, and within it per part
        # unless that part's guide is on and it has written notes -- so with the
        # guide off the SOURCE slider was not a crossfade at all but pure
        # attenuation, and at its MIDI end the mix was digital silence with
        # nothing taking the recordings' place (rms 0.25251 -> 0.00000).
        guide_will_sound = bool(
            request.include_guide and not request.for_export
            and track.guide_enabled and part is not None and part.notes
        )
        audio_gain = crossfade(track.source_blend)[0] if guide_will_sound else 1.0
        gain = _db_to_gain(track.gain_db) * audio_gain
        # Rehearsing: the parts you are not recording, as loud as asked.
        # Never in a bounce.
        if not request.for_export and any_armed and not track.armed:
            gain *= others
        destination = (
            track.output if self.project.bus_by_id(track.output) else "master"
        )
        # One track_key per part per render: it digests every clip key on the
        # track, which digests that clip's reference notes in turn.
        key = self.track_key(track)
        sends = tuple(
            (send.target, _db_to_gain(send.level_db), bool(send.pre_fader))
            for send in getattr(track, "sends", None) or []
            if send.enabled and self.project.bus_by_id(send.target) is not None
        )
        return _Contribution(
            track=track,
            destination=destination,
            gain=gain,
            desc=(
                track.id, key,
                self._track_pass(track, start_frame, length, request.for_export, key),
                gain, track.pan, track.automation or {},
            ),
            sends=sends,
        )

    def bus_routes(self) -> tuple[dict[str, str], list[list[str]]]:
        """Where each bus's output goes (a bus id or "master"), and any loops.

        Read the way the real-time engine reads it: an output that names no
        bus, or the bus itself, is the master. A loop (A into B into A) has no
        order to sum in, so every bus on it goes to the master instead and the
        loop is returned for a warning. A bus that merely feeds into a loop keeps
        its route, which with the loop broken now ends at the master.
        """
        project = self.project
        dest = {
            bus.id: bus.output if project.bus_by_id(bus.output) else "master"
            for bus in project.buses
        }
        loops: list[list[str]] = []
        for bus in project.buses:
            path: list[str] = []
            node = bus.id
            while node != "master" and node not in path:
                path.append(node)
                node = dest[node]
            if node != "master":
                loop = path[path.index(node):]
                for member in loop:
                    dest[member] = "master"
                loops.append(loop)
        return dest, loops

    def _stage_key(self, label: str, parts, fingerprint: str,
                   start_frame: int, length: int) -> str:
        """Key a summing stage on a description of its input, not its samples.

        Track FX are cached, but the bus and master chains used to be processed
        from scratch over the full-length stereo buffer on every single render,
        with no key and nothing reused -- and because gain, pan, source blend,
        automation and ``others_level`` are all deliberately applied *after* the
        cached track stage, every one of those changes forced both chains end to
        end.

        Measured at 192 kHz, four parts, 60 s takes, with clean vocal on every
        part, the "Choir blend" bus and the "Transparent" master, one notch of a
        fader drag with every part buffer already cached:

            render again, nothing changed        3166 ms ->   23 ms
            master fader                         3096 ms ->   42 ms
            fader on a part straight to master   2906 ms -> 1014 ms
            fader on a part feeding the bus      3015 ms -> 2941 ms

        The last one is unchanged on purpose: that bus's input really did change.
        With every chain cleared -- which is what the fixture behind
        `test_performance` does, and why no budget there could see any of this --
        the same fader move was 349 ms before and after.
        """
        return f"{label}:sum:" + digest(
            RENDER_CACHE_VERSION, parts, fingerprint,
            start_frame, length, self.sample_rate,
            # Automation points are placed in beats, so the tempo decides where
            # a ramp lands. bar_origin_beat is left out: it moves the bar grid,
            # which no summing stage reads.
            self.project.score.tempo_map.events,
        )

    @staticmethod
    def _written_notes(part) -> str:
        """The three things a guide tone is made of, per note, as one string.

        Handing ``digest`` the ``Note`` dataclasses instead walks every field of
        every note through ``to_jsonable``: 26 ms for a 3600-note arrangement
        against 2.6 ms for this, on a render that otherwise costs 40 ms. The
        guide reads the pitch and both edges and nothing else.
        """
        if part is None:
            return ""
        return "|".join(
            f"{n.start_beat:g},{n.end_beat:g},{n.pitch}" for n in part.notes
        )

    def _guide_key(self, tracks: list[Track], start_frame: int, length: int) -> str:
        """Everything :meth:`_guide_tones` reads, so the master stage can be keyed."""
        settings = self.project.settings
        described = []
        for track in self.guide_tracks(tracks):
            described.append((
                track.id, track.pan, track.guide_gain_db, track.source_blend,
                self._written_notes(self.project.part_for_track(track)),
                self.recorded_spans(track.id),
            ))
        return "guide:" + digest(
            settings.guide_gain_db, settings.guide_mode, described,
            start_frame, length, self.sample_rate,
            self.project.score.tempo_map.events,
        )

    @staticmethod
    def _as_stereo(audio: np.ndarray, length: int) -> np.ndarray:
        """A chain's output as an (n, 2) float32 buffer of at most ``length``."""
        out = np.asarray(audio, dtype=np.float32)
        if out.ndim == 1:
            out = np.column_stack([out, out])
        if out.shape[1] == 1:
            out = np.repeat(out, 2, axis=1)
        return out[:length]

    def render(self, request: RenderRequest | None = None,
               progress: ProgressFn | None = None) -> RenderResult:
        """Render the mix (or a subset of tracks) for the requested range."""
        request = request or RenderRequest()
        self.warnings = []
        project = self.project
        sr = self.sample_rate
        start_frame, end_frame = self._frame_window(request)
        length = end_frame - start_frame

        wanted = request.track_ids
        tracks = [
            t for t in project.tracks
            if (wanted is None or t.id in wanted) and (wanted is not None or project.audible(t))
        ]

        stems: dict[str, np.ndarray] = {}
        stem_groups: dict[str, str] = {}
        stem_owners: dict[str, str] = {}
        envelopes: dict[str, np.ndarray] = {}

        any_armed = any(t.armed for t in project.tracks)
        others = float(np.clip(getattr(project.settings, "others_level", 1.0), 0.0, 1.0))

        plans = [
            self._contribution(t, request, start_frame, length, any_armed, others)
            for t in tracks
        ]
        routed: dict[str, list[_Contribution]] = {}
        sending: dict[str, list[_Contribution]] = {}
        for plan in plans:
            routed.setdefault(plan.destination, []).append(plan)
            for target, _level, _pre in plan.sends:
                if plan not in sending.setdefault(target, []):
                    sending[target].append(plan)

        # A bus can feed another bus, so they are summed in order: every bus
        # before the one it feeds. Counting the hops to the master gives that
        # order, since a bus is always one hop further out than its target.
        bus_dest, loops = self.bus_routes()
        if loops:
            names = ", ".join(
                (project.bus_by_id(b).name if project.bus_by_id(b) else b)
                for loop in loops for b in loop
            )
            self.warnings.append(
                f"buses routed in a loop ({names}) play straight to the master -- "
                f"change one of their outputs"
            )

        def hops(bus_id: str) -> int:
            n = 0
            while bus_dest.get(bus_id, "master") != "master":
                bus_id, n = bus_dest[bus_id], n + 1
            return n

        ordered = sorted(project.buses, key=lambda b: -hops(b.id))

        # Each bus, keyed on what feeds it plus its own compiled chain. A muted
        # bus is simply absent, which is how the next stage's key hears the mute.
        # `_chain_for` is called for its fingerprint, and reports plugin errors
        # on the way through whether the stage turns out to be a hit or not.
        bus_stages: list[tuple[Bus, str, ChainRuntime]] = []
        #: (bus id, stage key, gain, pan) of each live bus, by the stage it feeds.
        bus_feeds: dict[str, list[tuple]] = {}
        for bus in ordered:
            feeding = routed.get(bus.id) or []
            sent = sending.get(bus.id) or []
            from_buses = bus_feeds.get(bus.id) or []
            if (not feeding and not sent and not from_buses) or bus.mute:
                continue
            runtime = self._chain_for(bus.id, bus.fx)
            described = [p.desc for p in feeding]
            for p in sent:
                described.extend(p.send_descs(bus.id))
            # The buses feeding this one, by their own keys, so a change anywhere
            # upstream reaches this stage; and where this one goes, so a new
            # route is never served an old stage.
            described.append(("buses", from_buses, bus_dest[bus.id]))
            key = self._key_desc(bus.fx, bus.id)
            if key is not None:
                described.append(("key", key,
                                  self._track_pass(self.project.track_by_id(key[0]), start_frame,
                                                   length, request.for_export)
                                  if self.project.track_by_id(key[0]) else ""))
            stage_key = self._stage_key(bus.id, described,
                                        runtime.fingerprint, start_frame, length)
            bus_stages.append((bus, stage_key, runtime))
            bus_feeds.setdefault(bus_dest[bus.id], []).append(
                (bus.id, stage_key, bus.gain_db, bus.pan))

        # Guide tones are a practice aid, never part of a bounce.
        guide = (
            self._guide_key(tracks, start_frame, length)
            if request.include_guide and not request.for_export else None
        )
        master_runtime = self._chain_for("master", project.master.fx)
        master_key = self._stage_key(
            "master",
            (
                [p.desc for p in routed.get("master", [])],
                bus_feeds.get("master", []),
                guide,
            ),
            master_runtime.fingerprint, start_frame, length,
        )

        # Resolve every stage now and hold what is already cached, rather than
        # asking twice: a stage that read as a hit while the parts feeding it
        # were being skipped and as a miss when its samples were wanted would
        # drop a whole bus in silence.
        stage_keys = {"master": master_key}
        for bus, key, _rt in bus_stages:
            stage_keys[bus.id] = key
        held: dict[str, np.ndarray] = {}
        for key in stage_keys.values():
            buffer = self._stages.get(key)
            if buffer is not None:
                held[key] = buffer
        needs_sum = {dest for dest, key in stage_keys.items() if key not in held}

        bus_sums: dict[str, np.ndarray] = {}
        master = (
            np.zeros((length, 2), dtype=np.float32)
            if "master" in needs_sum else None
        )

        for i, plan in enumerate(plans):
            track = plan.track
            if progress:
                progress(i / max(1, len(plans)) * 0.8, f"rendering {track.name}")
            summing = plan.destination in needs_sum or any(
                target in needs_sum for target, _level, _pre in plan.sends)
            env_key = f"{track.id}:env:" + digest(plan.desc)
            if not summing and not request.for_export:
                known = self._stages.get(env_key)
                if known is not None:
                    # Nothing downstream wants these samples and the mixer's
                    # meter for them is already known, so the part is not mixed
                    # at all. This is what makes a change on a part that feeds no
                    # changed stage free rather than merely cheap.
                    envelopes[track.id] = known
                    continue

            audio = self.render_track(track, start_frame, length, whole=request.for_export)
            if audio is None:
                continue

            mono = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
            stereo = self._mix_down(track, mono, plan.gain, start_frame, length)

            meter = envelope(stereo, sr)
            self._stages.put(env_key, meter)
            envelopes[track.id] = meter
            if request.for_export:
                # Two parts with the same name were one stem, the second
                # silently replacing the first.
                name, n = track.name, 2
                while name in stems:
                    name, n = f"{track.name} ({n})", n + 1
                stems[name] = stereo.copy()
                stem_groups[name] = "track" if plan.destination == "master" else "inside"
                stem_owners[name] = track.id

            if not summing:
                continue
            if plan.destination == "master":
                # The master can be held while a send target's bus is not, so
                # this part is summed for the bus alone.
                if master is not None:
                    master += stereo
            elif plan.destination in needs_sum:
                acc = bus_sums.get(plan.destination)
                bus_sums[plan.destination] = stereo if acc is None else acc + stereo
            for target, level, pre in plan.sends:
                if target not in needs_sum:
                    continue
                if pre:
                    # After the effects, before the fader, centred: the mono part
                    # at the send's level on both sides.
                    copy = np.empty((len(mono), 2), dtype=np.float32)
                    np.multiply(mono, np.float32(level), out=copy[:, 0])
                    copy[:, 1] = copy[:, 0]
                else:
                    copy = stereo * np.float32(level)
                moving = (track.automation or {}).get(f"send:{target}")
                if moving:
                    # The send's level follows its automation (dB), not the fixed level.
                    env = np.empty(len(copy), dtype=np.float32)
                    for a, b, v0, v1 in automation_segments(moving, start_frame, len(copy),
                                                            project.score.tempo_map, sr):
                        env[a:b] = np.power(10.0, np.linspace(v0, v1, b - a, endpoint=False) / 20.0)
                    base = stereo if not pre else copy / max(np.float32(level), np.float32(1e-9))
                    copy = base * env[:, None]
                acc = bus_sums.get(target)
                if acc is None:
                    bus_sums[target] = copy
                else:
                    n = min(len(acc), len(copy))
                    acc[:n] += copy[:n]

        if progress:
            progress(0.82, "buses")
        for bus, key, runtime in bus_stages:
            target = bus_dest[bus.id]
            wanted = master is not None if target == "master" else target in needs_sum
            env_key = f"{bus.id}:env:" + digest(key, bus.gain_db, bus.pan)
            known = self._stages.get(env_key)
            if known is not None and not wanted and not request.for_export:
                # What this bus feeds is a hit, so nothing wants its samples;
                # its meter was all that was left, and that is known too.
                envelopes[bus.id] = known
                continue
            stage = held.get(key)
            if stage is None:
                audio = bus_sums.get(bus.id)
                if audio is None:
                    continue
                source = self.key_source(bus.fx, bus.id)
                if source:
                    sidechain = self._key_for(source, start_frame, length, whole=request.for_export)
                    stage = self._as_stereo(runtime.process(audio, sr, sidechain=sidechain[:len(audio)]), length)
                else:
                    stage = self._as_stereo(runtime.process(audio, sr), length)
                self._stages.put(key, stage)
            left_gain, right_gain = _balance_gains(bus.pan)
            gain = _db_to_gain(bus.gain_db)
            processed = stage * np.array(
                [left_gain * gain, right_gain * gain], dtype=np.float32
            )
            if known is None:
                known = envelope(processed, sr)
                self._stages.put(env_key, known)
            envelopes[bus.id] = known
            if request.for_export:
                # A stem per bus and return: what it adds to the master (the reverb
                # return's wet sound, a choir bus with its tracks), so the stems sum.
                name, n = bus.name, 2
                while name in stems:
                    name, n = f"{bus.name} ({n})", n + 1
                stems[name] = self._as_stereo(np.asarray(processed, dtype=np.float32), length).copy()
                # A bus feeding another bus is already in that bus's stem.
                stem_groups[name] = "bus" if target == "master" else "inside"
                stem_owners[name] = bus.id
            if target == "master":
                if master is not None:
                    master[: len(processed)] += processed
            elif target in needs_sum:
                acc = bus_sums.get(target)
                if acc is None:
                    bus_sums[target] = np.array(processed, dtype=np.float32, copy=True)
                else:
                    n = min(len(acc), len(processed))
                    acc[:n] += processed[:n]

        if progress:
            progress(0.9, "master")
        stage = held.get(master_key)
        pre_key = "master:pre:" + master_key
        if stage is None:
            if guide is not None:
                master += self._guide_tones(start_frame, length, tracks)
            # The master's input, before its chain: a gain-reduction meter reads post / pre.
            self._stages.put(pre_key, envelope(master, sr))
            stage = self._as_stereo(master_runtime.process(master, sr), length)
            self._stages.put(master_key, stage)
        pre = self._stages.get(pre_key)
        if pre is not None:
            envelopes["master:pre"] = pre
        out = stage * _db_to_gain(project.master.gain_db)

        out, measured = self._export_tail(out, request, sr)

        master_env_key = "master:env:" + digest(master_key, project.master.gain_db)
        if request.for_export:
            envelopes["master"] = envelope(out, sr)
        else:
            known = self._stages.get(master_env_key)
            if known is None:
                known = envelope(out, sr)
                self._stages.put(master_env_key, known)
            envelopes["master"] = known

        # True peak means oversampling the whole mix, which is worth it when
        # writing a file and pure waste on the way to the speakers. The plain
        # peak is not free either -- measured at 48 ms over a 46-second mix at
        # 192 kHz -- and the only thing that ever reads these numbers is the
        # export dialog's summary, so on the way to the speakers the whole
        # measurement is skipped rather than merely trimmed.
        if measured is not None:
            levels = measured
        elif request.for_export:
            levels = measure(out, sr, loudness=True, true_peak=True)
        else:
            levels = Levels()
        if progress:
            progress(1.0, "done")

        return RenderResult(
            audio=np.ascontiguousarray(out, dtype=np.float32),
            start_frame=start_frame,
            sample_rate=sr,
            levels=levels,
            warnings=list(self.warnings),
            stems=stems,
            stem_groups=stem_groups,
            stem_owners=stem_owners,
            envelopes=envelopes,
        )

    def _export_tail(self, out: np.ndarray, request: RenderRequest,
                     sr: int) -> tuple[np.ndarray, Levels | None]:
        """Loudness normalisation and the end fade of an export.

        Shared by the Python mix and the real-time engine's offline render
        (:meth:`export` with :attr:`external_mix`), so both exports finish the
        same way.
        """
        project = self.project
        measured: Levels | None = None
        #: The same finishing for the stems (export_stems): gain in dB, fade samples.
        self._tail_gain_db, self._tail_fade = 0.0, 0
        if request.for_export and project.master.normalise_on_export:
            scaled = normalise(
                out, sr, project.master.target_lufs, project.master.ceiling_dbtp
            )
            out, applied = scaled.audio, scaled.gain_db
            self._tail_gain_db = float(applied)
            # Every figure in a `Levels` is scale-linear, so the measurement
            # normalisation has just made, shifted by the gain it applied, *is*
            # the measurement of the scaled mix. Measuring again meant a second
            # integrated-LUFS pass and a second 4x oversampled true peak, which
            # allocates a resampled copy four times the length: about 8.9 s of a
            # four-minute 192 kHz export, all of it for numbers already in hand.
            # Taken before the export fade below, which touches at most the last
            # half second of the tail.
            measured = scaled.levels.shifted(applied)
            if abs(applied) > 0.05:
                self.warnings.append(f"master gain {applied:+.1f} dB for loudness target")

        if request.for_export and len(out):
            # End on silence, not mid-waveform: a short fade at a section's
            # edge, and over the end of the song's reverb tail.
            if request.end_beat is not None:
                fade = int(0.02 * sr)
            else:
                fade = int(min(0.5, max(0.0, request.tail_seconds)) * sr)
            fade = min(fade, len(out) // 4)
            self._tail_fade = int(fade)
            if fade > 1:
                out = np.array(out, dtype=np.float32, copy=True)
                out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
            peak = float(np.max(np.abs(out)))
            if peak > 1.0:
                self.warnings.append(
                    f"the mix peaks at {20.0 * np.log10(peak):+.1f} dBFS and will clip -- "
                    f"lower the master, or turn on loudness normalisation"
                )

        return out, measured

    def _mix_down(self, track: Track, mono: np.ndarray, gain: float,
                  start_frame: int, length: int) -> np.ndarray:
        """Mono track audio to stereo, through the fader, pan and automation.

        All of this happens after the cached post-effects buffer, which is why
        drawing automation never costs a pass through the effects.
        """
        volume = (track.automation or {}).get("volume") or []
        pan = (track.automation or {}).get("pan") or []
        if not volume and not pan:
            left_gain, right_gain = _pan_gains(track.pan)
            # Written straight into the output. `column_stack` of two products
            # allocates a song-length temporary per channel, a third for the
            # stack and a fourth for the cast -- four ~35 MB allocations per
            # track at 192 kHz, on every edit. Measured as the single largest
            # cost of a re-render, well ahead of the effects.
            source = np.asarray(mono, dtype=np.float32)
            stereo = np.empty((len(source), 2), dtype=np.float32)
            np.multiply(source, np.float32(left_gain * gain), out=stereo[:, 0])
            np.multiply(source, np.float32(right_gain * gain), out=stereo[:, 1])
            return stereo

        tm = self.project.score.tempo_map
        sr = self.sample_rate
        signal = np.asarray(mono, dtype=np.float32) * np.float32(gain)
        for a, b, v0, v1 in automation_segments(volume, start_frame, length, tm, sr):
            if abs(v1 - v0) < 1e-9:
                signal[a:b] *= np.float32(10.0 ** (v0 / 20.0))
            else:
                ramp = np.linspace(v0, v1, b - a, endpoint=False, dtype=np.float32)
                signal[a:b] *= np.power(np.float32(10.0), ramp / np.float32(20.0))

        stereo = np.empty((len(signal), 2), dtype=np.float32)
        if not pan:
            left_gain, right_gain = _pan_gains(track.pan)
            stereo[:, 0] = signal * left_gain
            stereo[:, 1] = signal * right_gain
            return stereo
        for a, b, v0, v1 in automation_segments(pan, start_frame, length, tm, sr):
            if abs(v1 - v0) < 1e-9:
                left_gain, right_gain = _pan_gains(v0)
                stereo[a:b, 0] = signal[a:b] * left_gain
                stereo[a:b, 1] = signal[a:b] * right_gain
            else:
                position = np.linspace(v0, v1, b - a, endpoint=False, dtype=np.float32)
                angle = (np.clip(position, -1.0, 1.0) + 1.0) * np.float32(0.25 * np.pi)
                stereo[a:b, 0] = signal[a:b] * np.cos(angle)
                stereo[a:b, 1] = signal[a:b] * np.sin(angle)
        return stereo

    # ------------------------------------------------------------------
    # Guide tones
    # ------------------------------------------------------------------
    def recorded_spans(self, track_id: str) -> list[tuple[float, float]]:
        """Beat ranges on a track that already have audible audio."""
        spans = []
        for clip in self.project.clips_on(track_id):
            if clip.mute:
                continue
            spans.append((clip.start_beat, self.project.clip_end_beat(clip)))
        return spans

    @staticmethod
    def _mostly_covered(start: float, end: float, spans: list[tuple[float, float]]) -> bool:
        """True when more than half of a note already has audio over it."""
        length = max(1e-9, end - start)
        covered = sum(
            max(0.0, min(end, b) - max(start, a)) for a, b in spans
        )
        return covered / length > 0.5

    def guide_tracks(self, tracks: list[Track]) -> list[Track]:
        return [
            t for t in tracks
            if t.guide_enabled and self.project.part_for_track(t) is not None
        ]

    def guide_note_list(self, tracks: list[Track]) -> list[list[float]]:
        """The guide tones as notes -- [pitch, start s, end s, left gain, right gain] --
        exactly what _guide_tones sounds (the same recorded-span hand-over, crossfade,
        levels and pan), for the real-time engine to play live (StrataGuidePlugin)."""
        project = self.project
        tm = project.score.tempo_map
        master_gain = _db_to_gain(project.settings.guide_gain_db)
        replace = project.settings.guide_mode != "always"
        out: list[list[float]] = []
        for track in self.guide_tracks(tracks):
            part = project.part_for_track(track)
            spans = self.recorded_spans(track.id) if replace else []
            left_pan, right_pan = _pan_gains(track.pan)
            gain = master_gain * _db_to_gain(track.guide_gain_db)
            _audio_gain, covered_gain = crossfade(track.source_blend)
            for note in part.notes:
                note_gain = gain
                if spans and self._mostly_covered(note.start_beat, note.end_beat, spans):
                    if covered_gain <= 1e-4:
                        continue
                    note_gain = gain * covered_gain
                out.append([int(note.pitch), round(float(tm.beat_to_time(note.start_beat)), 9),
                            round(float(tm.beat_to_time(note.end_beat)), 9),
                            float(note_gain * left_pan), float(note_gain * right_pan)])
        return out

    def _guide_tones(self, start_frame: int, length: int, tracks: list[Track]) -> np.ndarray:
        """Sing-along reference for the written parts. Monitoring only.

        In "auto" mode a part's guide stops wherever that part has been
        recorded, so the MIDI hands over to the real voice one section at a
        time instead of doubling it.
        """
        project = self.project
        tm = project.score.tempo_map
        sr = self.sample_rate
        out = np.zeros((length, 2), dtype=np.float32)
        master_gain = _db_to_gain(project.settings.guide_gain_db)
        replace = project.settings.guide_mode != "always"

        for track in self.guide_tracks(tracks):
            part = project.part_for_track(track)
            spans = self.recorded_spans(track.id) if replace else []
            left_pan, right_pan = _pan_gains(track.pan)
            gain = master_gain * _db_to_gain(track.guide_gain_db)
            _audio_gain, covered_gain = crossfade(track.source_blend)

            for note in part.notes:
                note_gain = gain
                if spans and self._mostly_covered(note.start_beat, note.end_beat, spans):
                    # There is a recording here: how much of the written part
                    # still sounds is exactly the crossfade position.
                    if covered_gain <= 1e-4:
                        continue
                    note_gain = gain * covered_gain
                begin = int(round(tm.beat_to_time(note.start_beat) * sr)) - start_frame
                stop = int(round(tm.beat_to_time(note.end_beat) * sr)) - start_frame
                lo, hi = max(0, begin), min(length, stop)
                if hi <= lo:
                    continue
                tone = self._guide_note(
                    float(an.midi_to_hz(note.pitch)), hi - lo, sr, offset=lo - begin,
                    total=max(1, stop - begin),
                )
                out[lo:hi, 0] += tone * (note_gain * left_pan)
                out[lo:hi, 1] += tone * (note_gain * right_pan)
        return out

    @staticmethod
    def _guide_note(freq: float, n: int, sr: int, offset: int = 0, total: int = 0) -> np.ndarray:
        """One reference note: clear enough to pitch against, soft enough to sing over.

        A pure sine is hard to tune to and a bright sawtooth fights the voice,
        so this is a fundamental with two quiet harmonics and a gentle bell-like
        decay -- close to a practice keyboard.
        """
        total = max(total, n)
        t = (np.arange(offset, offset + n, dtype=np.float32)) / sr
        phase = 2.0 * np.pi * freq * t
        tone = np.sin(phase, dtype=np.float32)
        tone += 0.28 * np.sin(2.0 * phase, dtype=np.float32)
        tone += 0.10 * np.sin(3.0 * phase, dtype=np.float32)

        whole = np.arange(offset, offset + n, dtype=np.float32) / max(1, total)
        env = np.ones(n, dtype=np.float32)
        attack = max(1, int(sr * 0.012))
        release = max(1, int(sr * 0.05))
        rise = np.arange(offset, offset + n, dtype=np.float32) / attack
        env *= np.clip(rise, 0.0, 1.0)
        fall = (total - np.arange(offset, offset + n, dtype=np.float32)) / release
        env *= np.clip(fall, 0.0, 1.0)
        env *= (1.0 - 0.25 * np.clip(whole, 0.0, 1.0))     # slight natural decay
        return (tone * env * 0.22).astype(np.float32)

    # ------------------------------------------------------------------
    def export(
        self,
        path: str | Path,
        request: RenderRequest | None = None,
        subtype: str = "PCM_24",
        progress: ProgressFn | None = None,
    ) -> RenderResult:
        request = request or RenderRequest(for_export=True)
        request.for_export = True
        if self.external_mix is not None and request.track_ids is None:
            result = self._render_external(request, progress)
        else:
            result = self.render(request, progress)
        result.path = write_audio(path, result.audio, result.sample_rate, subtype)
        return result

    def _render_external(self, request: RenderRequest, progress: ProgressFn | None = None,
                         stems: bool = False) -> RenderResult:
        """An export taken from the real-time engine instead of the Python mix.

        Playback and export then come out of the same graph and the same
        effects. The engine's audio is finished here exactly as :meth:`render`
        finishes its own (normalisation, fade, measurement).
        """
        self.warnings = []
        sr = self.sample_rate
        start_frame, end_frame = self._frame_window(request)
        length = end_frame - start_frame
        if progress:
            progress(0.05, "rendering in the engine")
        out = np.asarray(self.external_mix(start_frame, length), dtype=np.float32)
        if out.ndim == 1:
            out = np.repeat(out[:, None], 2, axis=1)
        out = self._as_stereo(out, length)
        stem_audio: dict[str, np.ndarray] = {}
        stem_groups: dict[str, str] = {}
        if stems and self.external_stem is not None:
            project = self.project
            audible = [t for t in project.tracks if project.audible(t)]
            solo: dict[str, np.ndarray] = {}

            def keep(name: str, audio, group: str) -> None:
                unique, n = name, 2
                while unique in stem_audio:
                    unique, n = f"{name} ({n})", n + 1
                stem_audio[unique] = self._as_stereo(np.asarray(audio, dtype=np.float32), length)
                stem_groups[unique] = group

            for i, track in enumerate(audible):
                if progress:
                    progress(0.1 + 0.6 * i / max(1, len(audible)), f"rendering {track.name}")
                audio = self.external_stem(track.id, start_frame, length)
                if audio is None:
                    continue
                solo[track.id] = self._as_stereo(np.asarray(audio, dtype=np.float32), length)
                if not np.any(audio):
                    continue
                keep(track.name, audio, "track" if getattr(track, "output", "master") == "master" else "inside")
            # A stem per bus and return: the bus rendered with what feeds it, less
            # the feeders' own sound on the way to the master.
            for j, bus in enumerate(project.buses):
                feeders = [t for t in audible
                           if getattr(t, "output", "master") == bus.id
                           or any(getattr(x, "bus_id", getattr(x, "target", "")) == bus.id and getattr(x, "enabled", True)
                                  for x in getattr(t, "sends", []) or [])]
                if not feeders:
                    continue
                if progress:
                    progress(0.7 + 0.2 * j / max(1, len(project.buses)), f"rendering {bus.name}")
                both = self.external_stem([bus.id] + [t.id for t in feeders], start_frame, length)
                if both is None:
                    continue
                stem = self._as_stereo(np.asarray(both, dtype=np.float32), length)
                for t in feeders:
                    if getattr(t, "output", "master") == "master" and t.id in solo:
                        stem = stem - solo[t.id]
                if np.any(stem):
                    keep(bus.name, stem, "bus")
        out, measured = self._export_tail(out, request, sr)
        levels = measured if measured is not None else measure(out, sr, loudness=True, true_peak=True)
        if progress:
            progress(1.0, "done")
        return RenderResult(
            audio=np.ascontiguousarray(out, dtype=np.float32),
            start_frame=start_frame, sample_rate=sr, levels=levels,
            warnings=list(self.warnings), stems=stem_audio, stem_groups=stem_groups,
            envelopes={"master": envelope(out, sr)},
        )

    #: The difference stem is written only when it is louder than this, against the mix's peak.
    STEM_REMAINDER_DB = -60.0

    def export_stems(
        self, folder: str | Path, subtype: str = "PCM_24",
        progress: ProgressFn | None = None,
    ) -> list[Path]:
        """One file per track that goes straight to the master, and one per bus and
        return (its whole output: the reverb return's wet sound, a choir bus with its
        tracks). These sum to the exported mix. Tracks routed into a bus are written
        to "Inside buses" for reference: they are already in their bus's stem. If the
        master effects change the sound (a compressor, a limiter), "Master effects"
        holds the difference, so the sum is still the mix."""
        request = RenderRequest(for_export=True)
        if self.external_mix is not None:
            # The real-time engine's per-track renders come back as the whole mix (its
            # "owner" renders do not isolate a track), so the stems are separated by
            # the Python mixer -- exactly, buses and returns included -- and checked
            # against the engine's mix; any difference goes in "Master effects".
            separated = self.render(request, progress)
            result = self._render_external(request, progress, stems=False)
            result.stems, result.stem_groups = separated.stems, separated.stem_groups
        else:
            result = self.render(request, progress)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        mix = np.asarray(result.audio, dtype=np.float32)
        length = len(mix)
        # The stems are before the master chain: give them the master fader, the
        # export's loudness gain and its end fade, exactly as the mix had them.
        gain = _db_to_gain(self.project.master.gain_db) * _db_to_gain(getattr(self, "_tail_gain_db", 0.0))
        fade = int(getattr(self, "_tail_fade", 0))
        ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None] if fade > 1 else None

        def finish(audio: np.ndarray) -> np.ndarray:
            out = self._as_stereo(np.asarray(audio, dtype=np.float32), length) * np.float32(gain)
            if ramp is not None and len(out) >= fade:
                out[-fade:] *= ramp
            return out

        written: list[Path] = []
        used: set[str] = set()

        def write(name: str, audio: np.ndarray, sub: str = "") -> None:
            safe = "".join(c for c in name if c.isalnum() or c in " -_").strip() or "track"
            # Names that differ only in punctuation clean up to the same file.
            unique, n = safe, 2
            while (sub + unique).lower() in used:
                unique, n = f"{safe} {n}", n + 1
            used.add((sub + unique).lower())
            target = folder / sub if sub else folder
            target.mkdir(parents=True, exist_ok=True)
            written.append(write_audio(target / unique, audio, result.sample_rate, subtype))

        groups = result.stem_groups or {}
        total = np.zeros((length, 2), dtype=np.float32)
        for name, audio in result.stems.items():
            group = groups.get(name, "track")
            if group != "inside" and not np.any(audio):
                continue                               # a track that makes no sound
            stem = finish(audio)
            if group == "inside":
                write(name, stem, "Inside buses")
                continue
            total += stem
            write(name, stem)
        remainder = mix - total
        peak = float(np.max(np.abs(mix))) if length else 0.0
        rest = float(np.max(np.abs(remainder))) if length else 0.0
        if peak > 0 and rest > peak * 10.0 ** (self.STEM_REMAINDER_DB / 20.0):
            write("Master effects", remainder)
        return written
