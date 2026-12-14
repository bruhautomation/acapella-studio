"""One playback model for every view: where the playhead is, play / loop / stop, scrub,
audition notes on their own instrument, and temporary sources (a dialog's own audio).

Every view talks to ``studio.playback`` instead of the engine, so they all behave the
same: Space plays from the playhead, a scrub always ends, a preview can always be
stopped and shows where it is, and the views follow one position.

Views that do not count in song beats use a :class:`Timebase` adapter:
:class:`SongBeats` (the arrangement), :class:`ClipSeconds` (the pitch editor: seconds
from a clip's start), :class:`PatternBeats` (a pattern open in the Notes tab: its own
beats, looping on itself), or a :class:`Source` (a dialog's own buffer, in seconds).

Thread model: everything here runs on the GUI thread; :meth:`tick` is called by the
window's timer (about 30 Hz) and tells subscribers ("position", "loop", "transport").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..audio.engine import TransportState

#: How often a stopped-transport scrub sounds a grain (the realtime engine loops its own).
SCRUB_INTERVAL_REALTIME = 0.03
SCRUB_INTERVAL_CLASSIC = 0.06
#: How long Play waits for an edit's render before it starts anyway.
FLUSH_TIMEOUT = 2.0
#: An auditioned note sounds this long unless told otherwise.
AUDITION_SECONDS = 0.45
#: A looping source is handed to the engine at least this many seconds at a time
#: (previews play a buffer once), and handed more this close to the end of it.
LOOP_QUEUE_SECONDS = 16.0
LOOP_REQUEUE_MARGIN = 0.25


# ---------------------------------------------------------------- time bases
class Timebase:
    """A view's own time axis <-> song beats."""

    def to_song(self, t: float) -> float:          # view units -> song beats
        return t

    def from_song(self, beat: float) -> float:     # song beats -> view units
        return beat


class SongBeats(Timebase):
    pass


@dataclass
class ClipSeconds(Timebase):
    """Seconds from a clip's start (the pitch editor)."""
    origin_seconds: float
    tempo_map: object

    def to_song(self, t: float) -> float:
        return self.tempo_map.time_to_beat(max(0.0, self.origin_seconds + max(0.0, t)))

    def from_song(self, beat: float) -> float:
        return self.tempo_map.beat_to_time(beat) - self.origin_seconds


@dataclass
class Source:
    """Audio a dialog plays on its own (an imported file, a take, a co-writer idea, a
    pattern): it has its own playhead, can be scrubbed, played from anywhere and stopped."""
    name: str
    audio: np.ndarray                 # mono or (frames, channels), float32
    sample_rate: int
    loop: bool = False
    #: Seconds into the audio, while stopped (where play starts).
    position: float = 0.0
    playing: bool = False
    _started_at: float = 0.0          # time.monotonic() when play started
    _started_from: float = 0.0
    #: A looping source: how far (seconds from _started_from, unwrapped) the audio
    #: handed to the engine reaches, so tick can hand it more before it runs out.
    _queued: float = 0.0
    #: Set when it played to its end by itself; tick reports it once.
    _ended: bool = False
    #: View units per second (a pattern shows beats: beats per second); 1 = seconds.
    units_per_second: float = 1.0
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.audio) / float(self.sample_rate) if self.sample_rate else 0.0

    def now(self) -> float:
        """Where the source is, in seconds (moving while it plays)."""
        if not self.playing:
            return self.position
        t = self._started_from + (time.monotonic() - self._started_at)
        if self.loop and self.duration > 0:
            return t % self.duration
        if t >= self.duration:
            self.playing = False
            self._ended = True
            self.position = self.duration
            return self.duration
        return t


@dataclass
class PatternBeats(Timebase):
    """A pattern's own beats (the Notes tab with a pattern open): plays and loops on its own."""
    length_beats: float
    seconds_per_beat: float

    def to_song(self, t: float) -> float:          # pattern beats have no song position
        return t

    def from_song(self, beat: float) -> float:
        return beat


# ---------------------------------------------------------------- the model
class Playback:
    def __init__(self, studio) -> None:
        self.studio = studio
        self._listeners: list[Callable[[str], None]] = []
        #: The views scroll to keep the playhead in sight (a user setting).
        self.follow = True
        #: (start, end) song beats of an arbitrary loop range, or None (sections loop as before).
        self.loop_range: tuple[float, float] | None = None
        self._scrub_owner = None
        self._last_scrub = 0.0
        self.source: Source | None = None
        self._last_position = None
        self._note_offs: list[tuple[float, Callable[[], None]]] = []

    # -- listeners -------------------------------------------------------------
    def subscribe(self, fn: Callable[[str], None]) -> None:
        if fn not in self._listeners:
            self._listeners.append(fn)

    def unsubscribe(self, fn) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def _tell(self, kind: str) -> None:
        for fn in list(self._listeners):
            try:
                fn(kind)
            except RuntimeError:                 # a view that has been deleted
                self.unsubscribe(fn)

    # -- where ---------------------------------------------------------------------
    @property
    def playing(self) -> bool:
        if self.source is not None and self.source.playing:
            return True
        return self.studio.engine.state is not TransportState.STOPPED

    @property
    def position(self) -> float:
        """The song playhead in beats (a loaded source's own position: see source_position)."""
        return float(self.studio.position_beat)

    def source_position(self) -> float:
        """The loaded source's playhead, in its view units."""
        if self.source is None:
            return 0.0
        return self.source.now() * self.source.units_per_second

    def locate(self, beat: float) -> None:
        """Move the playhead (playing on from there if the transport is running)."""
        self.studio.seek_beat(max(0.0, float(beat)))
        self._tell("position")

    # -- play / loop / stop -------------------------------------------------------
    def play(self, from_beat: float | None = None, mode: str | None = None) -> None:
        """Play from ``from_beat`` (default: the playhead) -- in Loop mode too: from the
        playhead when it is inside the loop, else from the loop's start. An edit made
        just before is rendered first (around the playhead), so what plays is current."""
        studio = self.studio
        self.end_scrub()
        self._stop_source()
        if mode is not None:
            studio.set_play_mode(mode)
        beat = float(studio.position_beat if from_beat is None else from_beat)
        if studio.project.settings.play_mode == "loop":
            span = self.active_loop()
            if span is not None:
                a, b = span
                if not (a <= beat < b):
                    beat = a
        self.flush_edits(beat)
        studio.play(beat)
        self._tell("transport")

    def toggle(self, from_beat: float | None = None) -> None:
        if self.playing:
            self.stop()
        else:
            self.play(from_beat)

    def active_loop(self) -> tuple[float, float] | None:
        """What Loop mode repeats: the arbitrary range if set, else the engine's (a section)."""
        if self.loop_range is not None:
            return self.loop_range
        eng = self.studio.engine
        if eng.loop_end > eng.loop_start:
            return (self.studio.frame_to_beat(eng.loop_start), self.studio.frame_to_beat(eng.loop_end))
        return None

    def loop(self, start_beat: float, end_beat: float, play: bool = False) -> None:
        """Loop any range (a selection, the ruler's brace): Loop mode repeats it."""
        a, b = sorted((max(0.0, float(start_beat)), max(0.0, float(end_beat))))
        if b - a < 1e-3:
            return
        studio = self.studio
        self.loop_range = (a, b)
        studio.engine.set_loop(studio.beat_to_frame(a), studio.beat_to_frame(b), True)
        studio.set_play_mode("loop")
        studio.project.settings.loop_enabled = True
        studio.engine.loop_enabled = True
        studio.set_focus_range(a, b)
        self._tell("loop")
        if play:
            self.play()

    def clear_loop(self) -> None:
        had = self.loop_range is not None
        self.loop_range = None
        if had:
            # The engine still held the brace, so active_loop() kept returning it.
            try:
                self.studio.engine.set_loop(0, 0, False)
            except Exception:  # noqa: BLE001
                pass
        self._tell("loop")

    def reset(self) -> None:
        """Forget everything that belonged to the song that was open: its loop brace,
        a dialog's source, a scrub and pending note-offs (sent now, so none hang)."""
        self.end_scrub()
        self.unload_source()
        self._release_notes()
        if self.loop_range is not None:
            self.clear_loop()
        self._last_position = None

    def stop(self) -> None:
        """Stop everything that sounds: the transport, a scrub, a preview, a source, notes."""
        self.end_scrub()
        self._stop_source()
        self._release_notes()
        try:
            self.studio.engine.stop_preview()
        except Exception:  # noqa: BLE001
            pass
        if self.studio.engine.state is not TransportState.STOPPED or self.studio._recording_context is not None:
            self.studio.stop()
        self._tell("transport")

    # -- edits heard before play ---------------------------------------------------
    def flush_edits(self, beat: float) -> float:
        """A render waiting out its debounce (an edit made a moment ago) runs now, the
        window around ``beat`` first; Play waits for that part (at most FLUSH_TIMEOUT).
        Returns the seconds waited."""
        studio = self.studio
        thread = getattr(studio, "_render_thread", None)
        if thread is None or not thread.is_alive():
            return 0.0
        t0 = time.monotonic()
        tm = studio.project.score.tempo_map
        bar = tm.beats_per_bar(0)
        if studio.focus_range is None or not (studio.focus_range[0] <= beat < studio.focus_range[1]):
            studio.set_focus_range(max(0.0, beat - bar), beat + 4 * bar)
        with studio._render_lock:
            studio._render_deadline = 0.0            # no more debounce: render now
        seen = {"partial": False}

        def on(kind: str) -> None:
            if kind == "render-partial":
                seen["partial"] = True
        studio.subscribe(on)
        try:
            while time.monotonic() - t0 < FLUSH_TIMEOUT:
                thread = studio._render_thread
                if thread is None or not thread.is_alive() or seen["partial"]:
                    break
                time.sleep(0.01)
        finally:
            if on in studio._listeners:
                studio._listeners.remove(on)
        return time.monotonic() - t0

    # -- scrub -----------------------------------------------------------------------
    def scrub_begin(self, owner) -> None:
        """A drag starts: ``owner`` (a view) owns the scrub until scrub_end; a new owner
        ends the old one's first."""
        if self._scrub_owner is not None and self._scrub_owner is not owner:
            self.end_scrub()
        self._scrub_owner = owner
        self._last_scrub = 0.0

    def scrub_to(self, beat: float, owner=None, listen: bool = True) -> None:
        """Move the playhead there and sound it: while playing, play on from there (you
        hear it); while stopped, a short grain (the realtime engine loops ~80 ms)."""
        beat = max(0.0, float(beat))
        studio = self.studio
        if owner is not None and owner is not self._scrub_owner:
            self.scrub_begin(owner)
        if studio.engine.state is not TransportState.STOPPED:
            self.locate(beat)
            return
        studio.seek_beat(beat)
        self._tell("position")
        if not listen:
            return
        now = time.monotonic()
        gap = SCRUB_INTERVAL_REALTIME if getattr(studio, "realtime", False) else SCRUB_INTERVAL_CLASSIC
        if now - self._last_scrub < gap:
            return
        self._last_scrub = now
        studio.scrub(beat)

    def scrub_end(self, owner=None) -> None:
        if owner is not None and self._scrub_owner is not None and owner is not self._scrub_owner:
            return
        self.end_scrub()

    def end_scrub(self) -> None:
        """Always ends the server's drag (it otherwise loops its grain for ever)."""
        was = self._scrub_owner
        self._scrub_owner = None
        if was is not None or getattr(self.studio, "_scrubbing_live", False):
            try:
                self.studio.stop_audition()
            except Exception:  # noqa: BLE001
                pass

    @property
    def scrubbing(self) -> bool:
        return self._scrub_owner is not None

    # -- hearing notes -------------------------------------------------------------
    def audition(self, pitches, track_id: str | None = None, part_id: str | None = None,
                 velocity: int = 96, seconds: float = AUDITION_SECONDS) -> str:
        """Sound notes as their part plays them: an instrument track through its own
        instrument (live on the realtime engine; a rendered slice otherwise), a sung part
        through the guide tone. Returns how: "live", "rendered", "guide" or ""."""
        if isinstance(pitches, int):
            pitches = [pitches]
        pitches = [int(p) for p in pitches][:8]
        if not pitches:
            return ""
        return self.studio.audition_notes(pitches, track_id=track_id, part_id=part_id,
                                          velocity=velocity, seconds=seconds, playback=self)

    def after(self, seconds: float, fn: Callable[[], None]) -> None:
        """Run ``fn`` on a later tick (a note-off)."""
        self._note_offs.append((time.monotonic() + seconds, fn))

    def _release_notes(self) -> None:
        offs, self._note_offs = self._note_offs, []
        for _when, fn in offs:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    # -- sources (a dialog's own audio) ------------------------------------------------
    def load_source(self, name: str, audio, sample_rate: int, loop: bool = False,
                    units_per_second: float = 1.0, **meta) -> Source:
        """Hand the playback model a temporary sound (a dialog's file, a take, an idea):
        play / scrub / stop then act on it, with its own playhead."""
        self.unload_source()
        audio = np.asarray(audio, dtype=np.float32)
        self.source = Source(name, audio, int(sample_rate), loop=loop,
                             units_per_second=units_per_second, meta=meta)
        self._tell("source")
        return self.source

    def unload_source(self) -> None:
        if self.source is not None:
            self._stop_source()
            self.source = None
            self._tell("source")

    def play_take(self, take_id: str, from_seconds: float | None = None) -> bool:
        """A take on its own (the Takes list): loaded as a source, so it has a playhead
        (source_position, seconds into the file), can be scrubbed, played from anywhere
        and stopped. By default it starts after the latency and the count-in (preroll)."""
        take = self.studio.project.take_by_id(take_id) if hasattr(self.studio.project, "take_by_id") else \
            next((t for t in self.studio.project.takes if t.id == take_id), None)
        if take is None:
            return False
        src = self.source
        if src is None or src.meta.get("take_id") != take_id:
            try:
                audio, sr = self.studio.renderer.take_audio(take_id)
            except Exception:  # noqa: BLE001 - a missing file
                return False
            self.load_source(getattr(take, "name", "") or "Take", audio, sr, take_id=take_id)
        if from_seconds is None:
            sr = self.source.sample_rate or 1
            from_seconds = (int(getattr(take, "latency_samples", 0) or 0) / float(sr)
                            + float(getattr(take, "preroll", 0.0) or 0.0))
        self.play_source(from_seconds)
        return True

    def play_source(self, from_units: float | None = None) -> None:
        src = self.source
        if src is None:
            return
        if self.studio.engine.state is not TransportState.STOPPED:
            self.studio.stop()
        start = src.position if from_units is None else max(0.0, from_units / src.units_per_second)
        if start >= src.duration:
            start = 0.0
        if not self._queue_source(src, start):
            return
        self._tell("transport")

    def _queue_source(self, src: Source, start: float) -> bool:
        """Hand the engine ``src`` from ``start`` seconds; a looping source gets whole
        passes after that, and :meth:`tick` hands it more before they run out."""
        frame = int(start * src.sample_rate)
        chunk = src.audio[frame:]
        if src.loop and len(src.audio):
            # One pass from here, then from the top: previews play a buffer once.
            passes = max(1, int(np.ceil(LOOP_QUEUE_SECONDS / max(1e-6, src.duration))))
            chunk = np.concatenate([chunk, src.audio[:frame]] + [src.audio] * passes)
        if len(chunk) == 0:
            return False
        self.studio.engine.preview(np.array(chunk, copy=True))
        src.playing = True
        src._started_at = time.monotonic()
        src._started_from = start
        src._queued = len(chunk) / float(src.sample_rate or 1)
        return True

    def seek_source(self, units: float) -> None:
        src = self.source
        if src is None:
            return
        playing = src.playing
        src.position = max(0.0, min(src.duration, units / src.units_per_second))
        if playing:
            self.play_source()
        self._tell("position")

    def scrub_source(self, units: float, seconds: float = 0.08) -> None:
        src = self.source
        if src is None:
            return
        src.position = max(0.0, min(src.duration, units / src.units_per_second))
        now = time.monotonic()
        if now - self._last_scrub >= SCRUB_INTERVAL_CLASSIC:
            self._last_scrub = now
            frame = int(src.position * src.sample_rate)
            grain = src.audio[frame:frame + max(64, int(src.sample_rate * seconds))]
            if len(grain):
                from .studio import _short_fades

                self.studio.engine.preview(_short_fades(np.array(grain, copy=True), src.sample_rate))
        self._tell("position")

    def _stop_source(self) -> None:
        src = self.source
        if src is not None and src.playing:
            src.position = src.now()
            src.playing = False
            try:
                self.studio.engine.stop_preview()
            except Exception:  # noqa: BLE001
                pass

    def stop_source(self) -> None:
        self._stop_source()
        self._tell("transport")

    # -- the clock -----------------------------------------------------------------------
    def tick(self) -> None:
        """About 30 Hz, from the window's timer: note-offs that are due, and "position"
        when the playhead (song or source) has moved."""
        if self._note_offs:
            now = time.monotonic()
            due = [x for x in self._note_offs if x[0] <= now]
            if due:
                self._note_offs = [x for x in self._note_offs if x[0] > now]
                for _when, fn in due:
                    try:
                        fn()
                    except Exception:  # noqa: BLE001
                        pass
        src = self.source
        if src is not None and src.playing:
            elapsed = time.monotonic() - src._started_at
            if src.loop and src.duration > 0 and elapsed >= src._queued - LOOP_REQUEUE_MARGIN:
                # The engine is about to run out of the passes it was given.
                self._queue_source(src, src.now())
            elif not src.loop:
                src.now()                        # flips playing off at the end
        if src is not None and src._ended:
            # It ran to its end by itself: the views' Play/Stop must hear of it.
            src._ended = False
            self._tell("transport")
        engine = self.studio.engine
        if engine.state is not TransportState.STOPPED:
            # The metronome is laid a few minutes ahead of the playhead and
            # extended as it goes, so it never stops partway through a long take.
            try:
                engine.keep_click_ahead(engine.position)
            except Exception:  # noqa: BLE001 - a click hiccup must not stop the clock
                pass
        pos = (round(self.position, 4), round(self.source.now(), 4) if self.source is not None else None)
        if pos != self._last_position:
            self._last_position = pos
            self._tell("position")
