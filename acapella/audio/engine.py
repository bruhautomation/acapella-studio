"""The realtime transport.

Deliberately dumb, because it runs in the audio callback: it slices an already
rendered stereo buffer, adds metronome clicks, mixes the input for monitoring,
and hands recorded blocks to a writer thread. All the expensive work -- pitch
correction, effects, mixing -- happens offline in :mod:`acapella.dsp.render`
and arrives here as a finished array.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from ..core.timebase import TempoMap
from . import click as click_mod
from .devices import DeviceInfo, extra_settings

SILENCE = np.zeros((0, 2), dtype=np.float32)

#: Callbacks to ignore before believing the driver's latency timestamps, how
#: many to take the median over afterwards, and how tight that window has to be
#: (in seconds) before the estimate counts as settled.
LATENCY_WARMUP = 48
LATENCY_WINDOW = 192
LATENCY_STABLE_SPREAD = 0.0015
#: How often the callback recomputes the median and spread. It has to be a hard
#: cap, not "unless it has settled": a driver whose jitter sits at or above
#: LATENCY_STABLE_SPREAD never settles, and the statistics cost 0.133 ms a call
#: -- 10% of the whole 1.333 ms block budget at 192 kHz / 256 frames, every
#: block, for the whole session. On such a driver the median callback measured
#: 0.197 ms before this cap and 0.048 ms after, worst case 0.584 -> 0.190 ms.
#: The appends stay every block, so the estimate still fills as fast as the
#: driver can report -- faster than before, which only appended every 4th.
LATENCY_STATS_EVERY = 4

#: How fast a meter peak falls, in dB per second. It has to be a time constant:
#: a per-block coefficient (0.85) made the hold depend on the block rate, so one
#: clipped block survived 75 ms at 48 kHz but only 19 ms at 192 kHz -- long gone
#: before the next 33 ms GUI read, which then showed -26 dBFS. 20 dB/s is the
#: broadcast peak-meter fallback rate; over one GUI frame a peak loses 0.66 dB
#: whatever the rate.
METER_FALL_DB_PER_SECOND = 20.0
#: What the engine and the UI's LevelMeter both call clipping. A peak this high
#: is *latched* as well as held, because no decay rate can guarantee that a
#: single clipped block is still visible when the GUI next looks.
CLIP_LEVEL = 0.999

#: Columns in the live summary of the take being recorded. The callback folds
#: each block's peak into the current column and halves the resolution when they
#: run out, so drawing a take costs the same after eight minutes as after eight
#: seconds. The unbounded one-per-block list this replaces reached 360k entries
#: in an eight-minute take at 192 kHz and cost 17.5 ms of every 33 ms GUI frame
#: to read and draw -- holding the GIL that the audio callback needs every
#: 1.33 ms. Measured: 17.46 ms -> 0.12 ms a frame, flat in take length, for
#: 0.31 us more per block in the callback (0.03% of its budget).
REC_PEAK_COLUMNS = 2048


class TransportState(str, Enum):
    STOPPED = "stopped"
    PLAYING = "playing"
    RECORDING = "recording"


@dataclass
class RecordResult:
    path: Path
    start_frame: int          # song position where capture began
    frames: int
    sample_rate: int
    channels: int
    latency_samples: int      # how late the audio is; trim this to align
    input_name: str = ""
    #: Something went wrong but audio was still captured -- a partial take is
    #: handed back with this said about it rather than thrown away.
    warning: str = ""
    #: Notes played on a MIDI keyboard during the take (real-time engine):
    #: [pitch, start seconds, end seconds, velocity], on the song's timeline.
    midi_notes: list = field(default_factory=list)
    #: The engine began capturing later than asked (``start_frame`` says where):
    #: the real-time engine plays a count-in before 0 s itself and starts at 0.
    started_late: bool = False

    @property
    def duration(self) -> float:
        return self.frames / float(self.sample_rate or 1)


class EngineError(RuntimeError):
    pass


class _Voice:
    """A one-shot being played, and how far into it the callback has got.

    One object per audition, published by a single rebind. Keeping the buffer
    and its position as two separate attributes let a callback land between the
    two writes: the old note replayed from its start, or the new one began part
    way in with its fade-in skipped -- a click, about twelve times a second
    while a note was dragged. Only the callback advances ``pos``.
    """

    __slots__ = ("buffer", "pos")

    def __init__(self, buffer: np.ndarray) -> None:
        self.buffer = buffer
        self.pos = 0

    @property
    def finished(self) -> bool:
        return self.pos >= len(self.buffer)


class AudioEngine:
    """Owns the PortAudio stream and the play/record position."""

    def __init__(self, sample_rate: int = 48000, block_size: int = 256) -> None:
        self.sample_rate = sample_rate
        self.block_size = block_size

        self._stream: sd.Stream | sd.OutputStream | None = None
        self._input_device: DeviceInfo | None = None
        self._output_device: DeviceInfo | None = None
        self._exclusive = True
        self._in_channels = 2
        self._out_channels = 2

        # -- material the callback reads (swapped atomically by rebinding) --
        self._mix: np.ndarray = SILENCE
        #: (positions, accents) as one object, published by a single rebind --
        #: the same rule as _Voice and _xfade. As two attributes, a callback
        #: landing between the two writes saw the new positions with the old
        #: accents, and indexed past the end of the shorter array: an IndexError
        #: inside the audio callback, which PortAudio answers with paAbort. The
        #: window is reachable from the GUI thread while playing -- undo/redo,
        #: the Click toggle and start_recording all refresh the click track.
        self._click: tuple[np.ndarray, np.ndarray] = (
            np.zeros(0, np.int64), np.zeros(0, bool),
        )
        #: The count-in part of the click (positions, accents), kept apart so an
        #: engine that cannot play before frame 0 can sound it another way.
        self.count_in_clicks: tuple[np.ndarray, np.ndarray] = (
            np.zeros(0, np.int64), np.zeros(0, bool),
        )
        self._accent_wave, self._beat_wave = click_mod.make_click_samples(sample_rate)
        self._click_len = max(len(self._accent_wave), len(self._beat_wave))
        #: What the click track was last built from (set_click_from_tempo's
        #: arguments), so keep_click_ahead() can lay more of it as the playhead
        #: goes on; and the time, in seconds, the song's clicks must reach at least.
        self._click_args: dict | None = None
        self._click_horizon_s = 0.0

        # -- transport state ------------------------------------------------
        self._state = TransportState.STOPPED
        self._pos = 0                      # frames from song start; may be < 0
        self._stop_at: int | None = None
        self.loop_enabled = False
        self.loop_start = 0
        self.loop_end = 0
        #: Loop recording: the playback wraps at the loop end while the input keeps
        #: being written straight on, one pass after another (Studio splits them).
        self.loop_record = False

        # -- levels ----------------------------------------------------------
        self.click_gain = 0.5
        self.monitor_gain = 0.0
        #: Whether anything is armed: monitoring only sounds then (or while recording). Set by Studio.
        self.monitor_active = False
        self.monitor_channel = 0
        self.monitor_pan = 0.0
        #: Somebody listening to the input (the Claude panel's microphone button): a list that each block's
        #: chosen channel is appended to, or None. Appending is all the audio thread does for it.
        self.input_tap: list | None = None
        #: The song frame the newest tapped input sample lines up with, as a recording would place it
        #: (before the latency trim), or None. Practice dates each live pitch from it -- the playhead
        #: when the GUI gets round to reading the tap is later than that, by up to a block or two.
        self.tap_frame: int | None = None
        self.output_gain = 1.0
        self.latency_samples = 0

        # -- latency, straight from the driver's own timestamps -------------
        #: PortAudio's advertised latency is a conservative guess and on WASAPI
        #: it overstates reality by 3-4x. The callback's time_info carries the
        #: driver's actual ADC and DAC timestamps, and their difference is the
        #: true round trip -- measured continuously, with no loopback cable.
        self.round_trip_seconds = 0.0
        self.latency_spread_seconds = 0.0
        self.latency_settled = False
        self._round_trip_samples: list[float] = []

        # -- meters (read by the UI, written by the callback) ---------------
        self.input_peak = 0.0
        self.output_peak = np.zeros(2, dtype=np.float32)
        #: Latched: set by the callback the moment a block reaches CLIP_LEVEL and
        #: cleared only by :meth:`clear_clip`. The decaying peaks above cannot
        #: report a clip on their own -- whatever the decay rate, a single
        #: clipped block is a coin toss against a 33 ms poll -- and a take
        #: recorded into the converter's ceiling was committed with nothing on
        #: screen having said so.
        self.input_clipped = False
        self.output_clipped = False
        self.xruns = 0
        self.last_status = ""

        # -- one-shot audition (a note tapped in the score editor) ----------
        self._voice: _Voice | None = None
        #: What is left of a preview that got replaced, ramping down so the
        #: swap cannot click. Long enough to be inaudible, short enough that
        #: two auditions never sound like a chord.
        self._tail_voice: _Voice | None = None
        self._preview_tail_frames = 0
        #: Crossfade at the edges of a partial re-render spliced into the mix.
        self._patch_fade_frames = 0

        # -- click-free changes ------------------------------------------------
        #: Material that was playing before a new mix or patch landed, as
        #: (old audio, song frame of its first sample, the mix it was replaced
        #: by). The callback crossfades out of it over one block.
        self._xfade: tuple[np.ndarray, int, np.ndarray] | None = None
        #: Fade length for starting, stopping, seeking and the loop seam.
        self._declick_frames = 0
        #: Per-block meter decay, from METER_FALL_DB_PER_SECOND, and the block
        #: length it was computed for.
        self._meter_decay = 0.0
        self._meter_decay_frames = 0
        self._last_state = TransportState.STOPPED
        self._expected_pos = 0
        self._scratch = np.zeros((0, 2), dtype=np.float32)
        self._ramps: dict[int, np.ndarray] = {}
        self._callbacks = 0

        # -- recording -------------------------------------------------------
        self._rec_queue: queue.Queue[np.ndarray | None] | None = None
        self._rec_thread: threading.Thread | None = None
        self._rec_path: Path | None = None
        self._rec_start_frame = 0
        self._rec_frames = 0
        self._rec_error: str = ""
        #: Frames the writer could not keep up with, owed to the file as silence
        #: so that everything after a drop-out stays where it was sung.
        self._rec_gap = 0
        self._rec_dropped = 0
        self._rec_latency = 0
        #: Live drawing summary of the take: a fixed REC_PEAK_COLUMNS of block
        #: peaks. Allocated once, here, so start_record never allocates and a
        #: finished take leaves nothing resident.
        self._rec_peak_columns = np.zeros(REC_PEAK_COLUMNS, dtype=np.float32)
        self._rec_peak_scratch = np.zeros(REC_PEAK_COLUMNS // 2, dtype=np.float32)
        self._rec_peak_at = 0          # column being filled
        self._rec_peak_blocks = 1      # blocks folded into each column
        self._rec_peak_fill = 0        # blocks folded into the current one

        #: Set when the stream stops without being asked to -- the interface
        #: was unplugged, or the driver gave up.
        self.stream_lost = False
        self._closing = False

        self._lock = threading.RLock()
        self.on_stop: Callable[[], None] | None = None
        self._recompute_rate_dependent()

    # ------------------------------------------------------------------
    def _recompute_rate_dependent(self) -> None:
        """Everything measured in *time* but stored in frames.

        Called from __init__ and from configure() when the rate changes. It has
        to be both: Studio builds ``AudioEngine()`` at the default 48 kHz and the
        real rate only arrives later, through the single configure() in
        _try_open. These were computed once in __init__, so at the user's
        192 kHz every declick, loop seam and patch seam was 192 frames -- 1 ms
        instead of the 4 ms the code asks for, a fifth of a cycle of a 200 Hz
        note, so the step each fade exists to hide was largely still there.
        """
        rate = max(1, int(self.sample_rate))
        #: 4 ms: long enough to hide a step at the bottom of the singing range.
        self._declick_frames = max(32, int(rate * 0.004))
        self._patch_fade_frames = max(32, int(rate * 0.004))
        #: 5 ms: inaudible, but short enough that two auditions never chord.
        self._preview_tail_frames = max(32, int(rate * 0.005))
        # Seeded from the block size we asked for, so a meter read before the
        # first callback is sensible; the callback then recomputes it against the
        # block it actually gets, which is what matters -- on ASIO the driver
        # chooses the buffer and negotiate() reports 0 for it, so self.block_size
        # stays at whatever it was and is only a guess.
        self._meter_decay_frames = 0
        self._meter_decay_for(max(1, int(self.block_size)))

    def _meter_decay_for(self, frames: int) -> float:
        """The peak-hold coefficient for a block of ``frames``.

        Cached on the block length, so in the steady state this is one integer
        comparison per block rather than a pow.
        """
        if frames != self._meter_decay_frames:
            self._meter_decay_frames = frames
            self._meter_decay = float(10.0 ** (
                -METER_FALL_DB_PER_SECOND * frames
                / (20.0 * max(1, int(self.sample_rate)))
            ))
        return self._meter_decay

    # -- the click track, as the rest of the app and the tests read it ------
    @property
    def _click_pos(self) -> np.ndarray:
        return self._click[0]

    @property
    def _click_acc(self) -> np.ndarray:
        return self._click[1]

    # -- previews, as the rest of the app and the tests read them ----------
    @property
    def _preview(self) -> np.ndarray | None:
        voice = self._voice
        return None if voice is None or voice.finished else voice.buffer

    @property
    def _preview_tail(self) -> np.ndarray | None:
        voice = self._tail_voice
        return None if voice is None or voice.finished else voice.buffer

    # ------------------------------------------------------------------
    # Device configuration
    # ------------------------------------------------------------------
    def configure(
        self,
        input_device: DeviceInfo | None,
        output_device: DeviceInfo | None,
        *,
        sample_rate: int | None = None,
        block_size: int | None = None,
        exclusive: bool = True,
        in_channels: int = 2,
    ) -> None:
        """Set the devices. Restarts the stream if it was already running."""
        was_open = self.is_open
        if was_open:
            self.close()

        if sample_rate:
            if sample_rate != self.sample_rate:
                self._accent_wave, self._beat_wave = click_mod.make_click_samples(sample_rate)
                self._click_len = max(len(self._accent_wave), len(self._beat_wave))
            self.sample_rate = sample_rate
        if block_size:
            self.block_size = block_size
        # The fades and the meter decay are lengths in *time*; both of the above
        # change what that is in frames. Safe here because configure() closed the
        # stream above, so no callback can see a half-updated set.
        self._recompute_rate_dependent()

        self._input_device = input_device
        self._output_device = output_device
        self._exclusive = exclusive
        self._in_channels = (
            min(in_channels, input_device.max_input_channels) if input_device else 0
        )
        self._out_channels = (
            min(2, output_device.max_output_channels) if output_device else 2
        )
        if was_open:
            self.open()

    @property
    def is_open(self) -> bool:
        return self._stream is not None and self._stream.active

    def open(self, attempts: int = 4, backoff: float = 0.3) -> None:
        """Open the stream. Raises :class:`EngineError` with a readable reason.

        Retries briefly: Windows does not hand exclusive ownership of a device
        back the instant a stream closes, so an open that immediately follows a
        probe can fail with a spurious host error.
        """
        last = ""
        for attempt in range(max(1, attempts)):
            try:
                self._open_once()
                return
            except EngineError as exc:
                last = str(exc)
                if attempt + 1 < attempts:
                    time.sleep(backoff * (attempt + 1))
        raise EngineError(last or "the device refused to open")

    def _open_once(self) -> None:
        if self._stream is not None:
            self.close()
        if self._output_device is None:
            raise EngineError("no output device selected")

        common = dict(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            dtype="float32",
            latency="low",
            callback=self._callback,
            finished_callback=self._stream_finished,
        )
        self.stream_lost = False
        self._closing = False
        # The render thread is pure Python for long stretches. At the default
        # 5 ms switch interval it can hold the GIL for most of an audio block.
        import sys

        sys.setswitchinterval(0.001)
        try:
            if self._input_device is not None and self._in_channels > 0:
                self._stream = sd.Stream(
                    device=(self._input_device.index, self._output_device.index),
                    channels=(self._in_channels, self._out_channels),
                    extra_settings=(
                        extra_settings(self._input_device, self._exclusive),
                        extra_settings(self._output_device, self._exclusive),
                    ),
                    **common,
                )
            else:
                self._stream = sd.OutputStream(
                    device=self._output_device.index,
                    channels=self._out_channels,
                    extra_settings=extra_settings(self._output_device, self._exclusive),
                    **common,
                )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 - reported to the user
            self._stream = None
            # PortAudio's generic "unanticipated host error" text can name a
            # host API we are not even using, so say what was actually tried.
            where = (
                f"{self._output_device.name} via {self._output_device.host_api}"
                f"{' (exclusive)' if self._exclusive else ''} at "
                f"{self.sample_rate} Hz / {self.block_size} frames"
            )
            raise EngineError(f"{exc}  [{where}]") from exc

    def close(self) -> None:
        self._closing = True
        self.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None

    def _stream_finished(self) -> None:
        """PortAudio's word that the stream has ended. Unasked, that is a loss."""
        if not self._closing:
            self.stream_lost = True

    @property
    def stream_latency(self) -> tuple[float, float]:
        """(input, output) latency in seconds as PortAudio reports it."""
        if self._stream is None:
            return (0.0, 0.0)
        lat = self._stream.latency
        if isinstance(lat, (tuple, list)):
            return (float(lat[0]), float(lat[1]))
        return (0.0, float(lat))

    # ------------------------------------------------------------------
    # Material
    # ------------------------------------------------------------------
    def set_mix(self, mix: np.ndarray | None) -> None:
        """Install the rendered stereo playback buffer (float32, shape (n, 2))."""
        if mix is None or len(mix) == 0:
            new = SILENCE
        else:
            new = np.ascontiguousarray(mix, dtype=np.float32)
            if new.ndim == 1:
                new = np.column_stack([new, new])
            # One NaN from a plugin would otherwise go straight to the
            # speakers, and np.clip lets NaN through.
            np.nan_to_num(new, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        old = self._mix
        # Published *before* the swap and tagged with the mix it hands over
        # to, so a callback that runs between the two lines leaves it alone.
        if len(old):
            self._xfade = (old, 0, new)
        self._mix = new                       # atomic rebind; callback sees old or new

    def patch_mix(self, start_frame: int, block: np.ndarray) -> None:
        """Replace a region of the mix in place, for fast partial re-renders.

        Crossfaded at both seams. The callback reads this buffer without a lock
        -- as it must, since an audio thread cannot wait on one -- so a patch
        lands underneath a read that is already in progress. Swapping samples
        abruptly there is a step in the waveform, which is a click, and the
        focused re-render that calls this fires on every edit while playing.
        The fade also covers the real seam: a partial render starts with a cold
        master chain, so its first samples do not match what was there.
        """
        if len(block) == 0:
            return
        with self._lock:
            mix = self._mix
            if len(mix) == 0:
                return
            start = max(0, int(start_frame))
            end = min(len(mix), start + len(block))
            if end <= start:
                return
            patch = np.array(block[: end - start], dtype=np.float32, copy=True)
            np.nan_to_num(patch, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            if patch.ndim == 1:
                patch = np.column_stack([patch, patch])
            # The seam fades below cover the patch's edges. The playhead is
            # usually *inside* the patch -- it is the bit being edited -- so
            # keep what was about to play there, for the callback to fade out of.
            here = int(self._pos)
            span = max(256, int(self.block_size))
            lo, hi = max(start, here - 2 * span), min(end, here + 16 * span)
            saved = mix[lo:hi].copy() if hi > lo else None

            edge = min(self._patch_fade_frames, len(patch) // 2)
            if edge > 1:
                ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
                width = min(patch.shape[1], mix.shape[1])
                # Fade the new material in over the old at the leading seam...
                head_old = mix[start:start + edge, :width]
                patch[:edge, :width] = (
                    patch[:edge, :width] * ramp + head_old * (1.0 - ramp)
                )
                # ...and back out to it at the trailing one.
                tail_old = mix[end - edge:end, :width]
                patch[-edge:, :width] = (
                    patch[-edge:, :width] * (1.0 - ramp) + tail_old * ramp
                )
            mix[start:end] = patch
            if saved is not None:
                self._xfade = (saved, lo, mix)

    @property
    def mix_frames(self) -> int:
        return len(self._mix)

    def set_click_from_tempo(
        self, tempo_map: TempoMap, end_beat: float, count_in_bars: int = 0,
        count_in_from_beat: float = 0.0, song_clicks: bool = True,
    ) -> None:
        """Build the click track. ``song_clicks=False`` keeps only the count-in:
        with the metronome switched off you still get counted in, then silence.

        ``end_beat`` is only where the clicks have to reach *at least*: the track
        also runs on to the horizon keep_click_ahead() has pushed out, so a
        refresh in the middle of a long take does not cut it back."""
        self._click_args = {
            "tempo_map": tempo_map, "end_beat": float(end_beat),
            "count_in_bars": count_in_bars, "count_in_from_beat": count_in_from_beat,
            "song_clicks": song_clicks,
        }
        if self._click_horizon_s > 0.0:
            end_beat = max(float(end_beat), tempo_map.time_to_beat(self._click_horizon_s))
        pos, acc = click_mod.beat_positions(tempo_map, 0.0, max(1.0, end_beat), self.sample_rate)
        if not song_clicks:
            pos, acc = pos[:0], acc[:0]
        if count_in_bars > 0:
            cpos, cacc, _n = click_mod.count_in_positions(
                tempo_map, count_in_from_beat, count_in_bars, self.sample_rate
            )
            offset = int(round(tempo_map.beat_to_time(count_in_from_beat) * self.sample_rate))
            if cpos.size:
                # The song's own click already covers the count-in bars of any
                # section after the first. Both together played every count-in
                # beat twice, clipping. The count-in wins inside its own span.
                first = int(cpos[0]) + offset
                keep = (pos < first) | (pos >= offset)
                pos, acc = pos[keep], acc[keep]
            pos = np.concatenate([cpos + offset, pos])
            acc = np.concatenate([cacc, acc])
            self.count_in_clicks = (cpos + offset, cacc)
        else:
            self.count_in_clicks = (np.zeros(0, np.int64), np.zeros(0, bool))
        order = np.argsort(pos, kind="stable")
        # One rebind, so the callback sees the whole old track or the whole new
        # one. Two separate stores let it index the new positions into the old
        # accents; past the end of a shorter array that was an IndexError in the
        # audio callback, which PortAudio answers by aborting the stream.
        self._click = (pos[order], acc[order])

    #: The click track is laid this far past the playhead...
    CLICK_AHEAD_S = 180.0
    #: ...and laid further once the playhead comes within this of its end.
    CLICK_MARGIN_S = 60.0

    def keep_click_ahead(self, frame: int) -> None:
        """Make sure the metronome keeps going past ``frame``.

        The Studio builds the click to the end of the song and a couple of bars
        on, which on a new song -- nothing recorded yet, so the song ends at beat
        0 -- was two bars: the metronome stopped after the count-in and the first
        bars of the very first take. The transport calls this as it plays and
        records, and the track is extended as the playhead nears its end.
        """
        args = self._click_args
        if args is None or not args["song_clicks"]:
            return
        at = max(0.0, float(frame) / float(self.sample_rate))
        if at + self.CLICK_MARGIN_S <= self._click_horizon_s:
            return
        self._click_horizon_s = at + self.CLICK_AHEAD_S
        self.set_click_from_tempo(**args)

    def preview(self, samples) -> None:
        """Play a short one-shot immediately, regardless of the transport.

        Used to sound a note as it is clicked or dragged in the score editor.
        A new preview replaces any previous one, so scrubbing up a scale does
        not pile a chord on top of itself -- but the one being replaced is
        *faded out* rather than dropped. Dragging a note auditions about twelve
        times a second, and a dropped buffer is cut off at whatever amplitude it
        had reached, which is a click every single time. The audition's own 6 ms
        taper only helps if the buffer is allowed to reach its end, and it never
        is.
        """
        self._begin_preview_tail()
        if samples is None or len(samples) == 0:
            self._voice = None
            return
        buffer = np.ascontiguousarray(samples, dtype=np.float32)
        if buffer.ndim == 1:
            buffer = np.column_stack([buffer, buffer])
        self._voice = _Voice(buffer)    # one rebind: the callback sees one or the other

    def _begin_preview_tail(self) -> None:
        """Take what is left of the playing preview and ramp it down.

        Built here, off the audio thread, so the callback only ever mixes a
        buffer that is already shaped.
        """
        voice = self._voice
        if voice is None:
            return
        buffer, start = voice.buffer, voice.pos        # read once: the callback moves it
        if start <= 0:
            # Nothing of it has been heard yet, so there is no discontinuity to
            # smooth. Fading out a buffer that never sounded would *invent* one
            # -- a phantom voice layered under the new preview, which is the
            # very thing replacing rather than layering is there to prevent.
            return
        remaining = len(buffer) - start
        if remaining <= 1:
            return
        length = min(remaining, self._preview_tail_frames)
        tail = np.array(buffer[start:start + length], dtype=np.float32, copy=True)
        ramp = np.linspace(1.0, 0.0, len(tail), dtype=np.float32)[:, None]
        self._tail_voice = _Voice(tail * ramp)

    def stop_preview(self) -> None:
        self._begin_preview_tail()
        self._voice = None

    def _mix_preview(self, outdata, frames: int) -> None:
        self._mix_voice(outdata, self._tail_voice, frames)
        self._mix_voice(outdata, self._voice, frames)

    @staticmethod
    def _mix_voice(outdata, voice: _Voice | None, frames: int) -> None:
        if voice is None:
            return
        buffer, start = voice.buffer, voice.pos
        if start >= len(buffer):
            return
        chunk = buffer[start:start + frames]
        width = min(outdata.shape[1], chunk.shape[1])
        outdata[:len(chunk), :width] += chunk[:, :width]
        voice.pos = start + frames

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------
    @property
    def state(self) -> TransportState:
        return self._state

    @property
    def position(self) -> int:
        return self._pos

    def seek(self, frame: int) -> None:
        # Never under a take: the take would keep recording continuously while
        # the backing jumped, so everything sung afterwards would be misplaced.
        if self._state is TransportState.RECORDING:
            return
        self._pos = int(frame)

    def play(self, from_frame: int | None = None, stop_at: int | None = None) -> None:
        # Nor would Play: it silently stopped capturing while the take stayed
        # open, and the next Record then overwrote it.
        if self._state is TransportState.RECORDING or self._rec_path is not None:
            return
        if from_frame is not None:
            self._pos = int(from_frame)
        self.keep_click_ahead(self._pos)
        self._stop_at = stop_at
        self._state = TransportState.PLAYING

    def stop(self) -> None:
        if self._state is TransportState.RECORDING:
            self._finish_record_stream()
        self._state = TransportState.STOPPED
        self._stop_at = None
        self.input_peak = 0.0
        self.output_peak[:] = 0.0
        # input_clipped/output_clipped are *not* cleared: a take that clipped has
        # to still say so after it has stopped, which is when the user looks.

    def clear_clip(self) -> None:
        """Acknowledge the clip indication -- the UI's click on the meter."""
        self.input_clipped = False
        self.output_clipped = False

    def set_loop(self, start_frame: int, end_frame: int, enabled: bool = True) -> None:
        self.loop_start = int(start_frame)
        self.loop_end = int(end_frame)
        self.loop_enabled = enabled and end_frame > start_frame

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def start_record(
        self,
        path: str | Path,
        from_frame: int,
        *,
        channels: int | None = None,
        input_name: str = "",
        stop_at: int | None = None,
    ) -> None:
        if self._input_device is None or self._in_channels <= 0:
            raise EngineError("no input device is configured, so nothing can be recorded")
        if self._state is TransportState.RECORDING or self._rec_path is not None:
            raise EngineError("already recording")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._rec_path = path
        self._rec_start_frame = int(from_frame)
        self._rec_frames = 0
        self._reset_rec_peaks()
        # A fresh take gets a fresh clip indication: the latch is about *this*
        # performance. It deliberately survives stop_record, so the red mark is
        # still there to be seen once the take has ended.
        self.input_clipped = False
        self._rec_error = ""
        self._rec_gap = 0
        self._rec_dropped = 0
        # Read now: the figure the take was recorded with, not whatever the
        # estimate has wandered to by the time it stops.
        self._rec_latency = int(self.latency_samples)
        self._rec_input_name = input_name
        # Capture every configured input channel: several parts can be armed at
        # once, and splitting the file afterwards is cheaper than opening two
        # streams.
        n_ch = channels or self._in_channels or 1
        self._rec_channels = n_ch

        # About 20 seconds of blocks at 256 frames: a writer stalled by a slow
        # disk or a virus scan has room to catch up before anything is lost.
        rec_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=4096)
        self._rec_queue = rec_queue
        self._rec_thread = threading.Thread(
            target=self._writer_loop,
            args=(path, n_ch, rec_queue),
            name="acapella-recorder",
            daemon=True,
        )
        self._rec_thread.start()

        self._pos = int(from_frame)
        self.keep_click_ahead(self._pos)
        self._stop_at = stop_at
        self._state = TransportState.RECORDING

    # -- the take, as the arrangement draws it while it records -------------
    def _reset_rec_peaks(self) -> None:
        self._rec_peak_columns[:] = 0.0
        self._rec_peak_at = 0
        self._rec_peak_blocks = 1
        self._rec_peak_fill = 0

    def _fold_rec_peak(self, peak: float) -> None:
        """Add one block's peak to the drawing summary, in constant time.

        This runs in the audio callback, so the cost has to be flat: no append
        to a list that the GUI thread then copies whole (360k Python floats
        eight minutes into a take at 192 kHz, 13.9 ms of every 33 ms frame to
        walk, all of it holding the GIL the callback needs every 1.33 ms).

        When the columns run out the resolution halves -- neighbouring pairs are
        folded together and each column covers twice as many blocks from then on.
        That pass touches REC_PEAK_COLUMNS floats and happens on the 2048th
        block, then the 4096th, the 8192nd: amortised, under one comparison per
        block. Peaks are folded with max, so a transient is never averaged away.
        """
        columns = self._rec_peak_columns
        if self._rec_peak_fill >= self._rec_peak_blocks:
            at = self._rec_peak_at + 1
            if at >= columns.size:
                # Out of columns: fold neighbouring pairs into the first half and
                # take twice as many blocks per column from here on. Into a
                # preallocated half rather than back over the inputs, so nothing
                # in the callback allocates.
                half = columns.size // 2
                np.fmax(columns[0:2 * half:2], columns[1:2 * half:2],
                        out=self._rec_peak_scratch)
                columns[:half] = self._rec_peak_scratch
                columns[half:] = 0.0
                at = half
                self._rec_peak_blocks *= 2
            columns[at] = 0.0
            self._rec_peak_at = at
            self._rec_peak_fill = 0
        at = self._rec_peak_at
        if peak > columns[at]:
            columns[at] = peak
        self._rec_peak_fill += 1

    def recording_peaks(self) -> np.ndarray:
        """Block peaks of the take so far, one per column, newest last.

        A copy, because the callback keeps folding into the live array and
        halving rearranges it -- a view would change shape mid-repaint. At most
        REC_PEAK_COLUMNS float32, so this costs the same at any take length.
        """
        if self._rec_peak_at == 0 and self._rec_peak_fill == 0:
            return np.zeros(0, dtype=np.float32)      # no blocks yet
        return self._rec_peak_columns[: self._rec_peak_at + 1].copy()

    def _writer_loop(self, path: Path, channels: int, rec_queue: queue.Queue) -> None:
        """Write blocks to disk until told to stop -- and keep draining after an error.

        A writer that died used to leave the queue to fill, after which the
        end-of-take marker could never be delivered and Stop hung the app.
        """
        handle = None
        try:
            handle = sf.SoundFile(
                str(path), mode="w", samplerate=self.sample_rate,
                channels=channels, subtype="FLOAT",
            )
        except Exception as exc:  # noqa: BLE001 - surfaced when the take ends
            self._rec_error = str(exc)
        try:
            while True:
                block = rec_queue.get()
                if block is None:
                    break
                if handle is None:
                    continue
                try:
                    handle.write(block)
                except Exception as exc:  # noqa: BLE001 - disk full, and so on
                    self._rec_error = str(exc)
                    try:
                        handle.close()
                    finally:
                        handle = None
        finally:
            if handle is not None:
                handle.close()

    def _finish_record_stream(self) -> None:
        rec_queue = self._rec_queue
        if rec_queue is not None:
            # A block the callback had already started is let through first.
            if self.is_open:
                time.sleep(min(0.05, 2.0 * self.block_size / float(self.sample_rate)))
            channels = getattr(self, "_rec_channels", 1)
            try:
                if self._rec_gap > 0:
                    rec_queue.put(np.zeros((self._rec_gap, channels), np.float32), timeout=2.0)
                    self._rec_gap = 0
                rec_queue.put(None, timeout=5.0)
            except queue.Full:
                self._rec_error = self._rec_error or "the recording could not be finished"
        if self._rec_thread is not None:
            self._rec_thread.join(timeout=10.0)
        self._rec_queue = None
        self._rec_thread = None

    def stop_record(self) -> RecordResult | None:
        """Stop capture and return the finished take, or ``None`` if empty.

        Keyed off whether a capture is open rather than the transport state:
        punching out at the end of a section stops the transport from inside
        the audio callback, and the take still has to be handed back.

        A failure part way through still hands back whatever reached the disk,
        with a warning. Throwing a take away because its last second failed to
        write loses the four minutes before it.
        """
        path = self._rec_path
        if path is None:
            return None
        self._state = TransportState.STOPPED
        self._finish_record_stream()
        self._rec_path = None

        warnings = []
        frames = self._rec_frames
        if self._rec_error:
            try:
                frames = int(sf.info(str(path)).frames)
            except Exception:  # noqa: BLE001 - nothing usable was written
                frames = 0
            if frames <= 0:
                raise EngineError(f"recording failed: {self._rec_error}")
            warnings.append(f"the recording stopped early ({self._rec_error}); "
                            f"what was captured before that was kept")
        if self._rec_dropped:
            ms = 1000.0 * self._rec_dropped / float(self.sample_rate)
            warnings.append(f"{ms:.0f} ms of the take were lost because the disk could "
                            f"not keep up; silence was put in their place")
        if frames <= 0:
            return None

        return RecordResult(
            path=path,
            start_frame=self._rec_start_frame,
            frames=frames,
            sample_rate=self.sample_rate,
            channels=getattr(self, "_rec_channels", 1),
            latency_samples=self._rec_latency,
            input_name=getattr(self, "_rec_input_name", ""),
            warning="; ".join(warnings),
        )

    # ------------------------------------------------------------------
    # The audio callback
    # ------------------------------------------------------------------
    def _callback(self, *args) -> None:  # noqa: D401 - PortAudio signature varies
        if len(args) == 5:
            indata, outdata, frames, time_info, status = args
        else:
            outdata, frames, time_info, status = args
            indata = None

        self._callbacks += 1
        # The append is one float; the median and percentiles are the costly
        # part, and the driver's figure does not change from one block to the
        # next. So collect every block and summarise on a hard cap -- "unless it
        # has settled" meant a driver whose jitter sits above
        # LATENCY_STABLE_SPREAD (WASAPI shared mode) paid 0.133 ms of statistics
        # in every single callback, 10% of the block budget, for the session.
        if indata is not None:
            self._note_latency(time_info)
            if self._callbacks % LATENCY_STATS_EVERY == 0:
                self._update_latency_stats()

        if status:
            self.last_status = str(status)
            if getattr(status, "input_overflow", False) or getattr(status, "output_underflow", False):
                self.xruns += 1

        outdata[:] = 0.0
        state = self._state
        pos = self._pos
        last = self._last_state
        playing = state is not TransportState.STOPPED
        was_playing = last is not TransportState.STOPPED

        segments, new_pos = self._segments(pos, frames, state)
        if playing:
            for dst, src, count in segments:
                self._mix_playback(outdata[dst:dst + count], src, count)
            if len(segments) == 2:
                self._smooth_loop_seam(outdata, segments)
            self._declick(outdata, pos, frames, playing, was_playing)
            if self.click_gain > 0.0:
                for dst, src, count in segments:
                    self._mix_click(outdata[dst:dst + count], src, count)
        elif was_playing:
            # Stopped since the last block: finish with a short fade of what
            # would have played, rather than cutting it off mid-waveform.
            self._fade_out_from(outdata, self._expected_pos, frames)

        self._mix_preview(outdata, frames)

        if indata is not None:
            mono = indata[:, min(self.monitor_channel, indata.shape[1] - 1)]
            tap = self.input_tap
            if tap is not None:
                tap.append(mono.copy())
                # The input block just captured lines up with the output block just made, as a take's
                # first sample lines up with its record frame (the latency is trimmed afterwards).
                self.tap_frame = int(new_pos if playing else pos)
            peak = float(np.max(np.abs(mono))) if frames else 0.0
            self.input_peak = max(
                peak, self.input_peak * self._meter_decay_for(max(1, frames))
            )
            if peak >= CLIP_LEVEL:
                self.input_clipped = True

            if self.monitor_gain > 0.0 and (self.monitor_active or state is TransportState.RECORDING):
                pan = float(np.clip(self.monitor_pan, -1.0, 1.0))
                left = self.monitor_gain * np.sqrt(0.5 * (1.0 - pan))
                right = self.monitor_gain * np.sqrt(0.5 * (1.0 + pan))
                outdata[:, 0] += mono * left
                if outdata.shape[1] > 1:
                    outdata[:, 1] += mono * right

            rec_queue = self._rec_queue          # read once: stop may clear it
            if state is TransportState.RECORDING and rec_queue is not None:
                want = getattr(self, "_rec_channels", 1)
                block = indata[:, :want] if indata.shape[1] >= want else indata
                # A single float per block, for drawing the take as it records.
                peak = float(np.max(np.abs(block))) if block.size else 0.0
                try:
                    if self._rec_gap:
                        # Pay back a drop-out as silence first, so the rest of
                        # the take stays in time with the song.
                        rec_queue.put_nowait(np.zeros((self._rec_gap, block.shape[1]), np.float32))
                        self._rec_gap = 0
                    # Must copy: PortAudio reuses this buffer for the next block.
                    rec_queue.put_nowait(np.array(block, dtype=np.float32, copy=True))
                except queue.Full:
                    self._rec_gap += frames
                    self._rec_dropped += frames
                    self.xruns += 1
                    peak = 0.0
                self._rec_frames += frames
                self._fold_rec_peak(peak)

        if self.output_gain != 1.0:
            outdata *= self.output_gain
        np.nan_to_num(outdata, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(outdata, -1.0, 1.0, out=outdata)
        if frames:
            block_peak = np.max(np.abs(outdata[:, : self.output_peak.size]), axis=0)
            self.output_peak[:] = np.fmax(
                block_peak, self.output_peak * self._meter_decay_for(frames)
            )
            if float(np.max(block_peak)) >= CLIP_LEVEL:
                self.output_clipped = True

        self._last_state = state
        if playing:
            # Only if nobody sought while this block was being made: writing
            # the old position back would undo the seek.
            if self._pos == pos:
                self._pos = new_pos
            self._expected_pos = new_pos
            if self._stop_at is not None and new_pos >= self._stop_at:
                self._state = TransportState.STOPPED
                cb = self.on_stop
                if cb is not None:
                    threading.Thread(target=cb, daemon=True).start()
        else:
            self._expected_pos = pos

    # -- click-free transport ----------------------------------------------
    def _segments(self, pos: int, frames: int, state) -> tuple[list[tuple[int, int, int]], int]:
        """Where this block reads from: ``[(offset in block, song frame, frames)]``.

        The loop is split exactly at its end. Wrapping after the whole block
        played up to a block past the loop end and then skipped the same amount
        at its start. Only a playhead *crossing* the end wraps; one that was
        sought past it plays on rather than being yanked back block by block.
        """
        looping = state is TransportState.PLAYING or (
            state is TransportState.RECORDING and self.loop_record)
        if (
            self.loop_enabled and looping
            and self.loop_end > self.loop_start and pos < self.loop_end <= pos + frames
        ):
            first = self.loop_end - pos
            rest = frames - first
            parts = [(0, pos, first)]
            if rest > 0:
                parts.append((first, self.loop_start, rest))
            return parts, self.loop_start + rest
        return [(0, pos, frames)], pos + frames

    def _ramp(self, n: int) -> np.ndarray:
        ramp = self._ramps.get(n)
        if ramp is None:
            ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
            self._ramps[n] = ramp
        return ramp

    def _scratch_for(self, frames: int, width: int) -> np.ndarray:
        if self._scratch.shape != (frames, width):
            self._scratch = np.zeros((frames, width), dtype=np.float32)
        scratch = self._scratch
        scratch[:] = 0.0
        return scratch

    def _smooth_loop_seam(self, outdata, segments) -> None:
        """Crossfade the loop start in over what would have followed the loop end."""
        first, _src, rest = segments[1]
        n = min(self._declick_frames, rest)
        if n <= 1:
            return
        carry = self._scratch_for(n, outdata.shape[1])
        self._mix_playback(carry, self.loop_end, n)
        ramp = self._ramp(n)
        outdata[first:first + n] = outdata[first:first + n] * ramp + carry * (1.0 - ramp)

    def _declick(self, outdata, pos: int, frames: int, playing: bool, was_playing: bool) -> None:
        """Smooth a start, a seek, or new material landing under the playhead."""
        n = min(self._declick_frames, frames)
        if n <= 1:
            return
        width = outdata.shape[1]
        if not was_playing:
            outdata[:n] *= self._ramp(n)             # starting: fade in
            self._xfade = None
            return
        if pos != self._expected_pos:
            # A seek while playing: fade out of where it was going.
            old = self._scratch_for(n, width)
            self._mix_playback(old, self._expected_pos, n)
            ramp = self._ramp(n)
            outdata[:n] = outdata[:n] * ramp + old * (1.0 - ramp)
            self._xfade = None
            return
        xfade = self._xfade
        if xfade is None:
            return
        material, origin, target = xfade
        if target is not self._mix:
            return                                    # published, not yet swapped
        self._xfade = None
        at = pos - origin
        if at < 0 or at + frames > len(material):
            return
        old = self._scratch_for(frames, width)
        self._mix_from(old, material, at, frames)
        ramp = self._ramp(frames)
        outdata[:] = outdata * ramp + old * (1.0 - ramp)

    def _fade_out_from(self, outdata, pos: int, frames: int) -> None:
        n = min(self._declick_frames, frames)
        if n <= 1:
            return
        self._mix_playback(outdata[:n], pos, n)
        outdata[:n] *= 1.0 - self._ramp(n)

    @staticmethod
    def _mix_from(outdata: np.ndarray, material: np.ndarray, at: int, frames: int) -> None:
        seg = material[at:at + frames]
        width = min(outdata.shape[1], seg.shape[1])
        outdata[:len(seg), :width] += seg[:, :width]

    def _observe_latency(self, time_info) -> None:
        """Record one observation and summarise: the whole job, for callers
        outside the audio thread. The callback splits the two, because only the
        append is cheap enough to run every block."""
        self._note_latency(time_info)
        self._update_latency_stats()

    def _note_latency(self, time_info) -> None:
        """Keep one of the driver's real input-to-output deltas. Allocation-free."""
        try:
            delta = float(time_info.outputBufferDacTime) - float(time_info.inputBufferAdcTime)
        except (AttributeError, TypeError):
            return
        if not (0.0 < delta < 1.0):
            return
        samples = self._round_trip_samples
        samples.append(delta)
        if len(samples) > 1024:
            del samples[:-512]

    def _update_latency_stats(self) -> None:
        """Summarise the collected deltas. The costly half: 0.133 ms a call."""
        samples = self._round_trip_samples
        # PortAudio's timeline is not settled for the first callbacks after a
        # stream starts -- they report a near-zero delta. Discard those, then
        # take a median so one scheduling hiccup cannot skew the result.
        if len(samples) < LATENCY_WARMUP + LATENCY_WINDOW:
            return
        window = np.asarray(samples[-LATENCY_WINDOW:], dtype=float)
        # One call, so the window is sorted once rather than three times: a
        # median plus two percentiles separately cost 0.133 ms against 0.059 ms
        # for this, measured over a 192-sample window.
        low, middle, high = np.percentile(window, (15.0, 50.0, 85.0))
        self.round_trip_seconds = float(middle)
        # The driver's figure wanders for a while; only call it settled once
        # the middle of the distribution has stopped moving.
        spread = float(high) - float(low)
        self.latency_spread_seconds = spread
        self.latency_settled = spread <= LATENCY_STABLE_SPREAD

    @property
    def round_trip_frames(self) -> int:
        return int(round(self.round_trip_seconds * self.sample_rate))

    def reset_latency_estimate(self) -> None:
        self._round_trip_samples.clear()
        self.round_trip_seconds = 0.0
        self.latency_spread_seconds = 0.0
        self.latency_settled = False

    def _mix_playback(self, outdata: np.ndarray, pos: int, frames: int) -> None:
        mix = self._mix
        n = len(mix)
        if n == 0 or pos + frames <= 0 or pos >= n:
            return
        src_start = max(0, pos)
        src_end = min(n, pos + frames)
        if src_end <= src_start:
            return
        dst_start = src_start - pos
        seg = mix[src_start:src_end]
        width = min(outdata.shape[1], seg.shape[1])
        outdata[dst_start:dst_start + len(seg), :width] += seg[:, :width]

    def _mix_click(self, outdata: np.ndarray, pos: int, frames: int) -> None:
        # Read once: positions and accents must be the *same* published pair for
        # the whole of this block, however often the GUI thread refreshes them.
        positions, accents = self._click
        if positions.size == 0:
            return
        lo = int(np.searchsorted(positions, pos - self._click_len))
        hi = int(np.searchsorted(positions, pos + frames))
        gain = self.click_gain
        for i in range(lo, hi):
            wave = self._accent_wave if accents[i] else self._beat_wave
            offset = int(positions[i]) - pos
            ws = max(0, -offset)
            we = min(len(wave), frames - offset)
            if we <= ws:
                continue
            chunk = wave[ws:we] * gain
            a = offset + ws
            outdata[a:a + len(chunk), 0] += chunk
            if outdata.shape[1] > 1:
                outdata[a:a + len(chunk), 1] += chunk

    # ------------------------------------------------------------------
    def __enter__(self) -> "AudioEngine":
        self.open()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def wait_until_stopped(self, timeout: float = 60.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._state is TransportState.STOPPED:
                return True
            time.sleep(0.02)
        return False
