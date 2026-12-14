"""Recording: arming, counting in, capturing, and turning what was captured into takes.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

import datetime as dt
import threading
import time

import numpy as np
import soundfile as sf

from . import clip_edit, score_edit
from ..audio.engine import EngineError, RecordResult
from ..fx import presets
from ..util.ids import new_id
from .model import Clip, Note, Section, Take, Track, WorkStatus
from .studio_common import MIDI_NEEDS_REALTIME, _safe


class RecordingMixin:
    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def armed_tracks(self) -> list[Track]:
        return [t for t in self.project.tracks if t.armed]

    #: A take shorter than this after the point it was meant to start -- the
    #: count-in stopped early -- is not a take, and must not mute the good one.
    MIN_TAKE_SECONDS = 0.5
    #: Guards finishing a take, which a punch-out and a Stop can ask for at once.
    _record_lock = threading.RLock()
    #: Set by a punch-out on the audio thread; the take is finished from the
    #: GUI thread in service(), never from the audio thread's helper.
    _punch_out_due = False
    #: Whether a GUI is calling service(). Without one, a punch-out finishes
    #: the take itself, as scripts expect.
    _serviced = False
    _latency_waited = False

    @property
    def recording(self) -> bool:
        return self._recording_context is not None

    def count_in_bars_now(self) -> int:
        """Bars Record counts in: the METRONOME group's bars, or 0 with Count-in off."""
        settings = self.project.settings
        if not getattr(settings, "count_in_enabled", True):
            return 0
        return max(0, int(settings.count_in_bars))

    # -- loop-recording an instrument into a pattern -------------------------
    #: The pattern the PATTERNS bar has chosen (its brush); a loop take on an
    #: instrument track records into it when it is a melodic pattern.
    record_pattern_id = ""
    #: The open pattern take: {"t0", "events": [(seconds, event)]}, or None.
    _pattern_take = None
    #: Average wait of a MIDI event in the server's 30 Hz status pump, seconds.
    MIDI_PUMP_DELAY = 1.0 / 60.0

    def pattern_record_plan(self, section: Section | None = None) -> dict | None:
        """What Record would do in Loop mode with an instrument track armed, or None.

        {"pattern_id" ("" = a new one), "name", "new", "bars", "beats", "overdub",
        "quantize", "track_id", "too_long", "text"} -- "text" is the banner's sentence.
        """
        from . import loop_record

        settings = self.project.settings
        if settings.play_mode != "loop":
            return None
        armed = [t for t in self.armed_tracks() if getattr(t, "kind", "voice") == "instrument"]
        if not armed:
            return None
        if self._recording_context and self._recording_context.get("pattern"):
            return self._recording_context["plan"]
        section = section or self.project.section_at(self.position_beat)
        if section is None or section.end_beat <= section.start_beat:
            return None
        tm = self.project.score.tempo_map
        beats = section.end_beat - section.start_beat
        per_bar = tm.beats_per_bar(tm.beat_to_bar(section.start_beat)[0])
        bars = max(1, int(round(beats / per_bar)))
        pattern = self.project.pattern_by_id(self.record_pattern_id) if self.record_pattern_id else None
        if pattern is not None and getattr(pattern, "kind", "drums") != "notes":
            pattern = None
        if pattern is not None:
            name, new = pattern.name, False
        else:
            count = sum(1 for p in self.project.patterns if getattr(p, "kind", "drums") == "notes")
            name, new = f"{armed[0].name} loop {count + 1}", True
        overdub = self.record_mode() == "overdub"
        quantize = int(getattr(settings, "pattern_record_quantize", 0) or 0)
        return {
            "pattern_id": pattern.id if pattern is not None else "", "name": name, "new": new,
            "bars": bars, "beats": beats, "overdub": overdub, "quantize": quantize,
            "track_id": armed[0].id, "section_id": section.id,
            "too_long": bars > self.MAX_PATTERN_BARS,
            "text": loop_record.describe(name, bars, overdub, quantize, new=new),
        }

    def _start_pattern_recording(self, section: Section | None, track: Track) -> None:
        from . import loop_record

        if not self.realtime:
            raise EngineError(MIDI_NEEDS_REALTIME)
        section = section or self.project.section_at(self.position_beat)
        if section is None or section.end_beat <= section.start_beat:
            raise EngineError("loop recording needs a section to repeat")
        plan = self.pattern_record_plan(section)
        if plan is None:
            raise EngineError("turn Loop on to record into a pattern")
        if plan["too_long"]:
            raise EngineError(f"the loop is {plan['bars']} bars; a pattern holds at most "
                              f"{self.MAX_PATTERN_BARS} -- pick a shorter section")
        tm = self.project.score.tempo_map
        start_beat = float(section.start_beat)
        bars = self.count_in_bars_now()
        record_beat = start_beat - bars * tm.beats_per_bar(tm.beat_to_bar(start_beat)[0])
        settings = self.project.settings
        if bars > 0:
            self.engine.set_click_from_tempo(
                tm, max(8.0, self.project.end_beat() + 8.0), count_in_bars=bars,
                count_in_from_beat=start_beat, song_clicks=bool(settings.click_enabled))
            if not settings.click_enabled:
                self.engine.click_gain = 10.0 ** (settings.click_gain_db / 20.0)
        previous = (self.engine.loop_start, self.engine.loop_end, self.engine.loop_enabled)
        self.engine.set_loop(self.beat_to_frame(start_beat), self.beat_to_frame(section.end_beat), True)
        recorder = loop_record.PatternLoopRecorder(
            tm, loop_record.LoopTarget(start_beat, float(section.end_beat), record_beat))
        self._recording_context = {
            "pattern": True, "plan": plan, "section_id": section.id, "tracks": [],
            "midi_tracks": [track.id], "record_beat": record_beat, "start_beat": start_beat,
            "loop": (start_beat, float(section.end_beat)), "previous_loop": previous,
            "recorder": recorder,
        }
        self._hook_midi()                      # the keyboard's notes reach _on_midi
        self._pattern_take = {"t0": time.monotonic(), "events": []}
        self.engine.play(self.beat_to_frame(record_beat), None)
        self._pattern_take["t0"] = time.monotonic()
        # The engine sounds the count-in itself (the real-time one holds the
        # transport until it ends when it falls before 0 s).
        self.emit("transport")

    def _finish_pattern_recording(self):
        """Stop a pattern take and write it into the pattern: one undo step."""
        from . import loop_record
        from .model import Note, Pattern, PatternClip

        context, take = self._recording_context, self._pattern_take
        self._recording_context = None
        self._pattern_take = None
        stopped = time.monotonic() - (take or {}).get("t0", time.monotonic())
        self.engine.stop()
        self._restore_loop(context)
        self.refresh_click()
        recorder = context["recorder"]
        timed = []
        for at, event in (take or {}).get("events", []):
            if "song_sec" in event:
                at = recorder.unwrap_song_seconds(float(event["song_sec"]), at)
            timed.append((at, event))
        for at, event in sorted(timed, key=lambda e: e[0]):
            recorder.feed(at, event)
        recorder.close(stopped)
        plan = context["plan"]
        settings = self.project.settings
        overdub = self.record_mode() == "overdub"
        quantize = int(getattr(settings, "pattern_record_quantize", 0) or 0)
        passes = recorder.passes(quantize)
        if not passes:
            self.note_message("nothing was played, so the pattern is unchanged")
            self.emit("transport")
            return None
        tm = self.project.score.tempo_map
        self.session.begin("record into pattern")
        pattern = self.project.pattern_by_id(plan["pattern_id"]) if plan["pattern_id"] else None
        if pattern is None:
            index = len(self.project.patterns)
            pattern = Pattern(
                name=plan["name"], kind="notes", bars=plan["bars"],
                beats_per_bar=float(tm.beats_per_bar(tm.beat_to_bar(context["start_beat"])[0])),
                color=self.PATTERN_COLOURS[index % len(self.PATTERN_COLOURS)],
            )
            self.project.patterns.append(pattern)
        pattern.bars = max(1, min(int(plan["bars"]), self.MAX_PATTERN_BARS))
        existing = [(n.start_beat, n.end_beat, n.pitch, n.velocity) for n in pattern.notes]
        notes = loop_record.fold(existing, recorder, overdub=overdub, quantize=quantize)
        pattern.notes = [Note(start_beat=s, end_beat=e, pitch=int(p), velocity=int(v))
                         for s, e, p, v in notes]
        # Heard where it was played: placed on the armed track over the loop,
        # unless a copy of it already starts there.
        track_id = context["midi_tracks"][0]
        start = context["start_beat"]
        if not any(c.pattern_id == pattern.id and c.track_id == track_id
                   and abs(c.start_beat - start) < 1e-6 for c in self.project.pattern_clips):
            self.project.pattern_clips.append(PatternClip(
                track_id=track_id, pattern_id=pattern.id, start_beat=max(0.0, start),
                length_beats=plan["beats"]))
        self.session.commit("patterns")
        self.record_pattern_id = pattern.id
        self.note_message(f"{len(notes)} note(s) in pattern '{pattern.name}' after "
                          f"{len(passes)} pass{'es' if len(passes) != 1 else ''}")
        self.emit("patterns")
        self.emit("transport")
        self.request_render("pattern recorded")
        return pattern

    def assign_pattern_to_track(self, pattern_id: str, track_id: str,
                                start_beat: float | None = None):
        """"Assign to track": place a pattern on an instrument track over the
        current section (or one pass at ``start_beat``). One undo step."""
        pattern = self.project.pattern_by_id(pattern_id)
        if pattern is None:
            return None
        length = pattern.length_beats
        if start_beat is None:
            section = self.project.section_at(self.position_beat)
            start_beat = section.start_beat if section else 0.0
            if section is not None:
                length = max(length, section.end_beat - section.start_beat)
        return self.paint_pattern(track_id, pattern_id, start_beat, length)

    def count_in_state(self) -> dict | None:
        """Where a take is in its count-in, for the countdown overlay; None once past it.

        ``{"bar": n, "bars": total, "beat": b, "beats": per_bar, "remaining": beats
        left}`` with ``bar`` counting *down* (2, 1) and ``beat`` up (1..per bar).
        """
        ctx = self._recording_context
        if not ctx:
            return None
        start = float(ctx.get("start_beat", 0.0))
        first = float(ctx.get("record_beat", start))
        if start - first <= 1e-6:
            return None
        now = self.position_beat
        if now >= start - 1e-3:
            return None
        tm = self.project.score.tempo_map
        bar, _ = tm.beat_to_bar(start)
        per_bar = max(1, int(round(tm.beats_per_bar(bar))))
        elapsed = max(0.0, now - first)
        total = int(round(start - first))
        index = min(total - 1, int(elapsed))
        bars = max(1, total // per_bar)
        remaining = total - index
        return {
            "bar": bars - index // per_bar,
            "bars": bars,
            "beat": index % per_bar + 1,
            "beats": per_bar,
            "remaining": remaining,
            # What the overlay shouts: the beat's number, and GO on the last one
            # ("1 2 3 4 | 1 2 3 GO"); ``phase`` (0..1 through the beat) pulses it.
            "label": "GO" if remaining == 1 else str(index % per_bar + 1),
            "phase": max(0.0, min(1.0, elapsed - index)),
        }

    #: Where the last take began (its downbeat, after the count-in): Stop leaves
    #: the playhead where you stopped, and a second Stop comes back here.
    record_return_beat: float | None = None

    # -- the punch range -------------------------------------------------------
    def punch_range(self) -> tuple[float, float] | None:
        """(in, out) in beats when punch recording is on, else None."""
        st = self.project.settings
        a, b = float(getattr(st, "punch_in_beat", 0.0)), float(getattr(st, "punch_out_beat", 0.0))
        if not getattr(st, "punch_enabled", False) or b - a < 1e-3:
            return None
        return a, b

    #: What the last start_recording() had to explain (a punch range that did
    #: not fit the loop), for the window's status bar; "" when nothing.
    record_notice = ""

    def loop_punch_span(self, loop: tuple[float, float],
                        punch: tuple[float, float]) -> tuple[tuple[float, float] | None, str]:
        """The punch range a loop recording keeps, and what to say about it.

        Inside the loop: the punch range, nothing said. Overlapping one end: only
        the part inside the loop (a pass cannot hold what the loop never plays),
        and that is said. Wholly outside: None -- every pass records the whole
        loop, as with Punch off -- and that is said, rather than refusing a take
        the singer has already counted in for.
        """
        tm = self.project.score.tempo_map
        la, lb = sorted(float(x) for x in loop)
        pa, pb = sorted(float(x) for x in punch)
        where = lambda a, b: f"{tm.format_position(a)} to {tm.format_position(b)}"  # noqa: E731
        a, b = max(la, pa), min(lb, pb)
        if b - a < 1e-3:
            return None, (f"The punch range ({where(pa, pb)}) is outside the loop ({where(la, lb)}), "
                          "so each pass records the whole loop. Move the red punch markers "
                          "inside the loop to punch in on every pass.")
        if a > pa + 1e-6 or b < pb - 1e-6:
            return (a, b), (f"Only the part of the punch range inside the loop is recorded on "
                            f"each pass: {where(a, b)}")
        return (pa, pb), ""

    def set_punch_range(self, start_beat: float, end_beat: float, enabled: bool = True) -> None:
        """Set the punch-in and -out points (the ruler's red markers). Like the loop,
        a working setting rather than an edit: saved, not on the undo stack."""
        a, b = sorted((max(0.0, float(start_beat)), max(0.0, float(end_beat))))
        st = self.project.settings
        st.punch_in_beat, st.punch_out_beat = a, b
        st.punch_enabled = bool(enabled) and b - a >= 1e-3
        self._mark_dirty("settings")
        self.emit("transport")

    def set_punch_enabled(self, enabled: bool, default: tuple[float, float] | None = None) -> bool:
        """Punch on or off. Turned on with no range yet, it takes ``default`` (the
        loop, a selection, or the section under the playhead). Returns the state."""
        st = self.project.settings
        if enabled and float(st.punch_out_beat) - float(st.punch_in_beat) < 1e-3:
            if default is None:
                here = self.project.section_at(self.position_beat)
                default = (here.start_beat, here.end_beat) if here else None
            if default is None:
                return False
            self.set_punch_range(*default, enabled=True)
            return True
        st.punch_enabled = bool(enabled)
        self._mark_dirty("settings")
        self.emit("transport")
        return st.punch_enabled

    def start_recording(self, section: Section | None = None, punch_out: bool = False,
                        loop: bool = False, at_beat: float | None = None,
                        loop_range: tuple[float, float] | None = None,
                        punch: tuple[float, float] | None = None) -> None:
        """Record the armed parts.

        ``at_beat``: start there -- the playhead, what Record does in Song mode --
        after the count-in, whatever section that is in. Without it, recording
        starts at ``section``'s start (the workflow board's "record this cell").
        ``loop``: repeat the section (or ``loop_range``, in beats) until stopped;
        every pass becomes its own take in the take lanes (the newest complete
        pass is the one heard).
        ``punch`` with ``loop``: playback still loops the whole loop range (the
        count-in before the loop's start), but each pass keeps only punch-in to
        punch-out -- one take of just that phrase per pass, as in Logic or
        Reaper. A punch range outside the loop is said and ignored (see
        :meth:`loop_punch_span`).
        """
        self.record_notice = ""
        self._loop_request = bool(loop)
        self._at_beat_request = None if loop or at_beat is None else max(0.0, float(at_beat))
        self._punch_request = None
        if punch is not None:
            a, b = sorted(float(x) for x in punch)
            self._punch_request = (max(0.0, a), b)
            if not loop:
                # Punch: the take is only punch-in..punch-out, after the count-in's
                # pre-roll, and the transport stops itself just after punch-out.
                # (With Loop on it is narrowed to the loop in _start_recording.)
                self._at_beat_request = max(0.0, a)
        if loop and loop_range is not None:
            # Any range -- the ruler's loop, a selection -- not just a section: the
            # take belongs to the section the loop starts in.
            import dataclasses

            a, b = sorted(float(x) for x in loop_range)
            home = self.project.section_at(a)
            if home is None or b - a < 1e-3:
                raise EngineError("loop recording needs a loop inside the song")
            section = dataclasses.replace(home, start_beat=max(0.0, a), end_beat=b)
        try:
            self._start_recording(section, punch_out)
        finally:
            self._loop_request = False
            self._at_beat_request = None
            self._punch_request = None

    def _start_recording(self, section: Section | None = None, punch_out: bool = False) -> None:
        # ``punch_out`` stops the take by itself a beat after the section ends.
        # Recording one section from the workflow board wants that. Pressing
        # Record does not: "hit record and it tracks it" means it keeps going
        # until you stop it. Punching out every time is what cut beatbox takes
        # off part-way through a phrase.
        if self._recording_context is not None:
            # Replacing the open take's context would finish *it* as whatever
            # this recording turns out to be -- and delete its audio.
            raise EngineError("already recording -- stop the current take first")
        if not self.audio.ready:
            raise EngineError("audio is not running -- open Audio Settings first")
        armed = self.armed_tracks()
        if not armed:
            raise EngineError("arm at least one part before recording")
        tracks = [t for t in armed if getattr(t, "kind", "voice") != "instrument"]
        midi_tracks = [t for t in armed if getattr(t, "kind", "voice") == "instrument"]
        if midi_tracks and getattr(self, "_loop_request", False):
            # Loop + an armed instrument: record the keyboard into a pattern.
            if tracks:
                raise EngineError("loop recording into a pattern takes instrument tracks only "
                                  "-- disarm the vocal tracks, or turn Loop off")
            self._start_pattern_recording(section, midi_tracks[0])
            return
        if midi_tracks and not self.realtime:
            if not tracks:
                raise EngineError(MIDI_NEEDS_REALTIME)
            self.note_message(MIDI_NEEDS_REALTIME + "; recording the sung parts only")
            midi_tracks = []
        if self.session.folder is None:
            raise EngineError("save the project once before recording")

        # Overdub: record onto a track of its own under each armed one, so the
        # original keeps playing and both are mixed separately afterwards.
        arms_before = None
        if tracks and self.record_mode() == "overdub" and not getattr(self, "_loop_request", False):
            arms_before = {t.id: t.armed for t in self.project.tracks}
            tracks = [self._overdub_track_for(t) for t in tracks]
            for t in self.project.tracks:
                if t.armed and getattr(t, "kind", "voice") != "instrument":
                    t.armed = False
            for t in tracks:
                t.armed = True                       # its header shows it is the one recording

        settings = self.project.settings
        tm = self.project.score.tempo_map
        at_beat = getattr(self, "_at_beat_request", None)
        if at_beat is not None:
            # Record from the playhead: the take begins exactly here, and belongs
            # to whichever section that is in -- not the one the dropdown shows.
            start_beat = at_beat
            section = self.project.section_at(start_beat)
        else:
            section = section or self.project.section_at(self.position_beat)
            start_beat = section.start_beat if section else self.position_beat

        bar, _ = tm.beat_to_bar(start_beat)
        bars = self.count_in_bars_now()
        preroll = bars * tm.beats_per_bar(bar)
        # Deliberately *not* clamped at zero. Recording the first section used
        # to begin exactly on the downbeat with no bars to breathe, because the
        # pre-roll was clamped away -- and the engine has always allowed a
        # negative position ("frames from song start; may be < 0"), while the
        # renderer places a clip by its start beat and skips into the audio
        # when that is negative. So the count-in has somewhere to live.
        record_beat = start_beat - preroll

        # And give it a click. count_in_positions() has always returned the
        # negative offsets for this, but nothing ever asked for them: the only
        # caller of set_click_from_tempo left count_in_bars at its default of
        # zero, so the pre-roll was silent everywhere -- which on later
        # sections looks worse than it is, since you get the waiting time
        # without anything to count you in.
        if bars > 0:
            # With the metronome off the count-in still sounds -- it is a
            # separate choice (the Count-in box) -- and then the song is silent.
            # Leaving it at the click's gain of zero is why switching Click off
            # also took the count-in away.
            self.engine.set_click_from_tempo(
                tm, max(8.0, self.project.end_beat() + 8.0),
                count_in_bars=bars,
                count_in_from_beat=start_beat,
                song_clicks=bool(settings.click_enabled),
            )
            if not settings.click_enabled:
                self.engine.click_gain = 10.0 ** (settings.click_gain_db / 20.0)
        stop_at = None
        loop_span = None
        if getattr(self, "_loop_request", False):
            if section is None or section.end_beat <= section.start_beat:
                self.refresh_click()        # take the count-in's clicks back off the click track
                raise EngineError("loop recording needs a section to repeat")
            loop_span = (float(section.start_beat), float(section.end_beat))
            punch_out = False
        punch_span = getattr(self, "_punch_request", None)
        if loop_span is not None and punch_span is not None:
            # Loop + punch: the transport keeps looping and never stops by
            # itself; each pass is cut to the punch range afterwards.
            punch_span, notice = self.loop_punch_span(loop_span, punch_span)
            if notice:
                self.record_notice = notice
                self.note_message(notice)
        elif punch_span is not None:
            stop_at = self.beat_to_frame(punch_span[1] + 0.5)     # a little tail as a handle
        elif punch_out:
            end_beat = (section.end_beat if section else self.project.end_beat()) + 1.0
            stop_at = self.beat_to_frame(end_beat)

        # The driver needs a handful of callbacks before it can report a round
        # trip. Recording before that lands every overdub late, so wait briefly
        # for it -- only ever on the first take after opening the device.
        # Only once: a driver whose jitter never settles would otherwise hold
        # the GUI for three and a half seconds before every single take.
        if (settings.latency_mode != "manual" and self.engine.is_open
                and not self._latency_waited):
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline and not self.engine.latency_settled:
                time.sleep(0.02)
            self._latency_waited = True
        self.engine.latency_samples = self.effective_latency_samples

        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        # Unique, not just per second: two takes in the same second shared a
        # capture file.
        raw_path = self.session.audio_dir / f"raw-{stamp}-{new_id('rec')}.wav"

        context = {
            "tracks": [t.id for t in tracks],
            "midi_tracks": [t.id for t in midi_tracks],
            "section_id": section.id if section else "",
            "record_beat": record_beat,
            # Where the take was *meant* to begin, as distinct from where the
            # capture began: with a count-in those differ by bars, and without
            # a section there is nowhere else to find it -- a beatbox pattern
            # needs its downbeat, not the first click of the count-in.
            "start_beat": start_beat,
            "loop": loop_span,
            "punch": punch_span,
            "previous_loop": (self.engine.loop_start, self.engine.loop_end, self.engine.loop_enabled),
            "raw_path": raw_path,
            "stamp": stamp,
            "arms_before": arms_before,
            # "Recording" is shown on the board while the take runs, but it is
            # not an edit: it is put back before the take is committed, so undo
            # returns to what the board said before, never to "Recording".
            "previous_status": {
                (section.id, t.id): self.project.status_of(section.id, t.id).status
                for t in tracks
            } if section else {},
        }
        if loop_span is not None:
            self.engine.set_loop(self.beat_to_frame(loop_span[0]), self.beat_to_frame(loop_span[1]), True)
            self.engine.loop_record = True
        # The live pitch shows while recording too (the input tap is set before the
        # take starts, so the engine streams the microphone from the first sample).
        if tracks and self._listening is None:
            self._start_listening(tracks[0], practice=False)
        # Replace: the old part goes quiet from the record point the moment the
        # take starts -- not when it is finished -- so the singer does not hear
        # it under them. A temporary edit outside the undo history, put back when
        # the take ends; the replace itself is then applied to exactly the range
        # recorded, as part of the take's one undo step (discard brings it back).
        if tracks and self.record_mode() == "replace" and loop_span is None:
            context["replace_snapshot"] = self._blank_for_replace(tracks, start_beat, punch_span)
            if self.beat_to_frame(record_beat) >= self.beat_to_frame(start_beat) - 1:
                # No count-in: nothing of the track plays before the record point,
                # so mute it in the mixer now -- instant, no render to wait for --
                # and the take is silent from its first sample. Put back after.
                muted = [t for t in tracks if not t.mute]
                for t in muted:
                    t.mute = True
                context["replace_muted"] = [t.id for t in muted]
                if self._bridge is not None:
                    self._bridge.sync_mix()
        elif tracks and self.record_mode() == "replace" and punch_span is not None:
            # Loop + punch in Replace: the old part plays round the loop as usual
            # and goes quiet only between the punch markers, where you sing.
            context["replace_snapshot"] = self._blank_for_replace(tracks, punch_span[0], punch_span)
        record_kw = {}
        if midi_tracks:
            record_kw["midi"] = True
            if not tracks:
                record_kw["channels"] = 0            # MIDI only
        try:
            self.engine.start_record(
                raw_path, self.beat_to_frame(record_beat),
                input_name=self.audio.input_name,
                stop_at=stop_at, **record_kw,
            )
        except Exception:
            # The count-in's clicks are installed above, and installing them
            # *deletes* the song's own clicks across their span so the two cannot
            # double up. A Record the engine refuses -- no input device, for one,
            # which happens whenever the stream opened output-only -- would
            # otherwise leave the metronome clicking off the beat grid for the
            # rest of the session, because only finish_recording() puts it back
            # and it is never reached. Restored here rather than by installing the
            # click after start_record: the first count-in beat falls on the very
            # first captured frame, so a click installed afterwards misses it.
            self.refresh_click()
            if self._listening is not None and not self._listening.get("practice"):
                self._listening = None
                self.engine.input_tap = None
            self._restore_after_take(context)
            raise
        self._recording_context = context
        for track in tracks:
            if section:
                self.project.set_status(section.id, track.id, WorkStatus.RECORDING)
        self.emit("transport")

    def _on_transport_stopped(self) -> None:
        """Called from the engine's helper thread when a punch-out is reached.

        With a GUI running, the take is only *marked* as due: finishing it
        writes takes, clips and statuses into the project, and doing that from
        this thread raced the GUI reading and editing the same objects.
        """
        if self._recording_context is None:
            return
        if self._serviced:
            self._punch_out_due = True
        else:
            self.finish_recording()

    def recording_view(self) -> dict | None:
        """The take being captured right now, for drawing -- or None.

        The arrangement draws this as a waveform that grows while you record, so
        a take can be watched going down instead of appearing only once it ends.

        The peaks are the engine's bounded summary -- at most REC_PEAK_COLUMNS of
        them however long the take runs, each covering ``frames_per_peak`` frames.
        It used to be one Python float per audio block, copied whole here on every
        33 ms GUI frame: 750 a second at 192 kHz, so eight minutes in this call
        and the repaint behind it took 17 ms of a 33 ms frame and held the GIL
        that the audio callback needs every 1.33 ms. The cost is now flat in take
        length. Still handed over as a list, because that is what the drawing code
        expects; ``engine.recording_peaks()`` is the float32 array behind it.
        """
        context = self._recording_context
        if context is None:
            return None
        peaks = self.engine.recording_peaks().tolist()
        frames = int(getattr(self.engine, "_rec_frames", 0))
        return {
            "tracks": list(context["tracks"]),
            "start_beat": float(context["record_beat"]),
            "peaks": peaks,
            "frames_per_peak": (frames / len(peaks)) if peaks else 0.0,
            "sample_rate": int(self.engine.sample_rate),
        }

    def finish_recording(self) -> list[Take]:
        if self._recording_context is not None and self._recording_context.get("pattern"):
            self._finish_pattern_recording()
            return []
        with self._record_lock:
            context = self._recording_context
            self._recording_context = None
            if context is not None:
                for (section_id, track_id), status in context.get("previous_status", {}).items():
                    if self.project.track_by_id(track_id) is not None:
                        self.project.set_status(section_id, track_id, status)
            try:
                result = self.engine.stop_record()
            except EngineError:
                self.engine.stop()
                self._restore_loop(context)
                self._restore_after_take(context)
                self.refresh_click()
                self.emit("project")
                raise
            self.engine.stop()
            self._restore_loop(context)
            self._restore_after_take(context)
            # The count-in's clicks were layered onto the click track for this
            # take only; playback afterwards gets the song's own click back.
            self.refresh_click()
            if result is None or context is None:
                self.emit("project" if context is not None else "transport")
                return []
            if self._listening is not None and not self._listening.get("practice"):
                self._stop_listening("take")
            top_before = self._history_top()
            said_before = list(self.render_state.warnings)
            audible_before = [c.id for c in self.project.clips if not c.mute]
            try:
                takes = self._takes_from_recording(result, context)
            except Exception as exc:  # noqa: BLE001 - a full disk, an unreadable file
                # Splitting the recording into takes failed part-way. Close the
                # edit it left open, so it cannot fold into the next unrelated
                # undo step, and say where the audio is: the raw file is kept.
                self.session.cancel()
                where = getattr(result, "path", None)
                kept = f" The recording itself is safe: {where}" if where else ""
                reason = (str(exc).strip().splitlines() or ["unknown error"])[0]
                self.note_message(
                    f"The take could not be added to the song ({reason}).{kept}")
                self.emit("project")
                return []
            self._keep_take_messages(said_before)
            is_dub = bool(context.get("dub"))
            # The playhead stays where you stopped. Where the take began is kept,
            # so a second Stop (or Return) goes back there to hear it.
            if not is_dub:
                self.record_return_beat = max(0.0, float(context.get("start_beat", context["record_beat"])))
            self.last_take = {
                "take_ids": [t.id for t in takes],
                "start_beat": float(context.get("start_beat", 0.0)),
                "loop": context.get("loop") is not None,
                # A punch take's range and a loop take's, so "Discard & go again" records
                # the same stretch (a ruler loop is not always its whole section).
                "punch": context.get("punch"),
                "loop_range": context.get("loop"),
                "section_id": context.get("section_id", ""),
                "undo_depth": len(self.session._undo),
                # The step itself, not how deep the stack is. At the 200-step
                # limit the depth cannot grow, so "the depth went up" was always
                # False there and every discard took the fallback path; and a
                # later edit leaves the depth alone too, so the *same* test said
                # the record step was still on top when it was not.
                "top": self._history_top(),
                "made_step": self._history_top() is not top_before,
                # Enough to put things back without the undo stack: the takes
                # this one muted, and what the board said before it.
                "muted": [
                    clip_id for clip_id in audible_before
                    if (clip := self.project.clip_by_id(clip_id)) is not None and clip.mute
                ],
                "statuses": [
                    (section_id, track_id, status)
                    for (section_id, track_id), status
                    in context.get("previous_status", {}).items()
                ],
            } if takes and not is_dub else None
            self.emit("project")
            self.request_render("take recorded")
            if self.last_take is not None:
                self.emit("take-finished")
            return takes

    #: A loop pass shorter than this (stopped just after the loop wrapped) is dropped.
    MIN_LOOP_PASS_FRACTION = 0.25

    def _loop_takes(self, data, sr, result: RecordResult, context: dict, preroll: int) -> list[Take]:
        """One take per pass of a loop recording, for every armed part.

        The capture runs straight on while playback wraps, so after the count-in it
        is pass 1, pass 2, ... each exactly one loop long. Every pass becomes a take
        placed at the loop's start; the newest complete pass is the clip that
        plays, the earlier ones wait in the take lanes for comping. One undo step.
        """
        project = self.project
        tm = project.score.tempo_map
        start_beat, end_beat = context["loop"]
        loop_len = int(round((tm.beat_to_time(end_beat) - tm.beat_to_time(start_beat)) * sr))
        latency = result.latency_samples
        section_id = context["section_id"]
        body = len(data) - preroll - latency
        # Loop + punch: each pass keeps only punch-in..punch-out, ``offset``
        # frames into the pass and ``keep`` long; the take starts at punch-in.
        punch = context.get("punch")
        if punch is not None:
            offset = max(0, int(round((tm.beat_to_time(punch[0]) - tm.beat_to_time(start_beat)) * sr)))
            keep = min(loop_len - offset,
                       int(round((tm.beat_to_time(punch[1]) - tm.beat_to_time(punch[0])) * sr)))
            take_beat = float(punch[0])
        else:
            offset, keep, take_beat = 0, loop_len, start_beat
        least = max(min(self.MIN_TAKE_SECONDS * sr, keep), self.MIN_LOOP_PASS_FRACTION * keep)
        passes = []
        k = 0
        while body - k * loop_len > 0:
            have = min(keep, body - k * loop_len - offset)     # of the kept stretch
            if keep > 0 and have >= least:
                passes.append((k, have))
            k += 1
        if not passes:
            self.render_state.warnings = list(self.render_state.warnings) + [
                "The loop take was stopped before a pass reached the punch range, so nothing was kept"
                if punch is not None else
                "The loop take was stopped before a pass was really sung, so nothing was kept"]
            try:
                result.path.unlink(missing_ok=True)
            except OSError:
                pass
            return []
        complete = [k for k, have in passes if have >= keep]
        heard = complete[-1] if complete else passes[-1][0]
        created: list[Take] = []
        self.session.begin("loop record")
        for track_id in context["tracks"]:
            track = project.track_by_id(track_id)
            if track is None:
                continue
            channel = min(self.input_channel_for(track), data.shape[1] - 1)
            mono = data[:, channel].astype(np.float32)
            for k, have in passes:
                lo = preroll + k * loop_len + offset        # the pass, plus the latency after it
                piece = mono[lo:lo + have + latency]
                take_id = new_id("take")
                index = self._next_take_number(track_id)
                filename = self._unique_audio_name(
                    f"{_safe(track.name)}-{context['stamp']}-pass{k + 1}")
                sf.write(str(self.session.audio_dir / filename), piece, sr, subtype="FLOAT")
                take = Take(
                    id=take_id, track_id=track_id, section_id=section_id, file=filename,
                    start_beat=take_beat, duration=len(piece) / float(sr), sample_rate=sr,
                    channels=1, recorded_at=dt.datetime.now().isoformat(timespec="seconds"),
                    input_name=result.input_name, name=f"Take {index} (pass {k + 1})",
                    latency_samples=latency, folder=f"loop-{context['stamp']}",
                )
                project.takes.append(take)
                created.append(take)
                pass_clip = Clip(
                    id=new_id("clip"), track_id=track_id, take_id=take_id,
                    section_id=section_id, start_beat=take_beat,
                    source_start=latency / float(sr), source_end=0.0,
                    name=take.name, mute=(k != heard),
                )
                project.clips.append(pass_clip)
                from . import warp as _warp

                _warp.follow(project, pass_clip, _warp.default_follow(take.duration))
                if k == heard:
                    heard_clip = pass_clip
            self._quiet_beneath(heard_clip, mode=self.record_mode())
            for k_clip in project.clips:               # the other passes wait in the lanes
                if k_clip.take_id in {t.id for t in created} and k_clip is not heard_clip:
                    k_clip.mute = True
            if section_id:
                project.set_status(section_id, track_id, WorkStatus.RECORDED)
            track.show_takes = True            # the passes are there to be comped: show the lanes
        if created:
            self.session.commit("loop record")
            if punch is not None:
                self.note_message(
                    f"Loop recording, punched {tm.format_position(punch[0])} to "
                    f"{tm.format_position(punch[1])}: {len(passes)} pass(es) kept as takes; "
                    f"pass {heard + 1} is playing. Comp the best bits in the take lanes.")
            else:
                self.note_message(f"Loop recording: {len(passes)} pass(es) kept as takes; "
                                  f"pass {heard + 1} is playing. Comp the best bits in the take lanes.")
        else:
            self.session.cancel()
        try:
            result.path.unlink(missing_ok=True)
        except OSError:
            pass
        return created

    def _restore_loop(self, context: dict | None) -> None:
        self.engine.loop_record = False
        if context and context.get("loop") is not None:
            start, end, enabled = context.get("previous_loop", (0, 0, False))
            self.engine.set_loop(int(start), int(end), bool(enabled))

    def _keep_take_messages(self, before: list[str]) -> None:
        """Move what the recording path just reported where a render cannot wipe it.

        _takes_from_recording says what went wrong with a take -- the input the
        device did not have, a take stopped inside the count-in, a part removed
        mid-take, the engine's own report of a partial capture -- by appending to
        ``render_state.warnings``. finish_recording then always queues a render,
        and the render replaces that list, so none of those warnings was ever on
        screen: the label is only repainted on render-started (where the progress
        message wins) and render-finished (by which time the list is the
        renderer's own, empty one).
        """
        said = self.render_state.warnings
        if said[:len(before)] != before:
            return            # a render landed mid-take; the list is all its own
        for text in said[len(before):]:
            self.note_message(text)

    #: The take that was just recorded, for the "keep it?" question.
    last_take: dict | None = None

    def discard_last_take(self) -> bool:
        """Throw away the take that was just recorded, as if it never happened.

        Undoing the recording step puts back exactly what it changed: the take,
        its clip, the older take it muted, and the board's status. The audio
        file is moved to audio/discarded rather than deleted, so a mistake can
        still be rescued from disk.

        When the record step is no longer on top of the stack -- an edit landed
        after it, or a full 200-step history meant it could not be pushed at all
        -- the take is removed directly instead. That branch used to *only*
        remove it, leaving the good take it had muted still muted: the part went
        silent in that section while the board still read "Recorded", with
        nothing said. So it puts the mutes and the statuses back by hand.
        """
        info = self.last_take
        self.last_take = None
        if not info or not info["take_ids"] or self._recording_context is not None:
            return False
        files = [(t.id, t.file) for t in self.project.takes if t.id in info["take_ids"]]
        if not files:
            return False
        dub_tracks = {t.track_id for t in self.project.takes if t.id in info["take_ids"]
                      and getattr(self.project.track_by_id(t.track_id), "overdub_of", "")}
        if info["made_step"] and self._history_top() is info.get("top"):
            self.session.undo()
            self.session._redo.clear()         # a discarded take is not redone
            # An Overdub take made its own track first (a step of its own). Discarding the
            # first take on it left an empty "<part> overdub" track behind; as if it never
            # happened means that goes too.
            names = self.session.history()[0]
            if (dub_tracks and names and names[-1] == "overdub track"
                    and all(not self.project.clips_on(tid) and not self.project.takes_for(tid)
                            for tid in dub_tracks if self.project.track_by_id(tid) is not None)):
                self.session.undo()
                self.session._redo.clear()
        else:
            self.session.begin("discard take")
            doomed = set(info["take_ids"])
            self.project.clips = [c for c in self.project.clips if c.take_id not in doomed]
            self.project.takes = [t for t in self.project.takes if t.id not in doomed]
            for clip_id in info.get("muted", ()):
                clip = self.project.clip_by_id(clip_id)
                if clip is not None:
                    clip.mute = False          # the take this one replaced
            for section_id, track_id, status in info.get("statuses", ()):
                if self.project.track_by_id(track_id) is not None:
                    self.project.set_status(section_id, track_id, status)
            self.session.commit("takes")
        folder = self.session.audio_dir
        for take_id, name in files:
            self.renderer.forget_take(take_id)
            source = folder / name
            if source.exists():
                bin_folder = folder / "discarded"
                bin_folder.mkdir(exist_ok=True)
                try:
                    source.replace(bin_folder / name)
                except OSError:
                    pass
        self.renderer.invalidate()
        self.engine.seek(self.beat_to_frame(max(0.0, info["start_beat"])))
        self.request_render("take discarded")
        self.emit("project")
        return True

    def _next_take_number(self, track_id: str) -> int:
        """One past the highest "Take N" on the part -- never a number in use."""
        import re

        numbers = [
            int(match.group(1))
            for take in self.project.takes
            if take.track_id == track_id and (match := re.fullmatch(r"Take (\d+)", take.name))
        ]
        return max(numbers, default=0) + 1

    def _unique_audio_name(self, stem: str) -> str:
        """A file name in audio/ that no take uses and nothing on disk has.

        Takes used to be named by part name and a per-part count. Two parts
        whose names clean up to the same string, or a take recorded after one
        was deleted, got the same name -- and the second recording overwrote
        the first on disk.
        """
        folder = self.session.audio_dir
        used = {t.file for t in self.project.takes}
        name, n = f"{stem}.wav", 2
        while name in used or (folder / name).exists():
            name, n = f"{stem}-{n}.wav", n + 1
        return name

    def _clear_midi_range(self, part, notes) -> int:
        """Unless the REC MODE is Overdub, remove the part's notes in the stretch a
        MIDI take played over (first note-on to last note-off) -- the same rule as
        loop recording into a pattern. A note ringing into it is cut where it
        starts. Returns how many were removed. Part of the caller's undo step."""
        if self.record_mode() == "overdub":
            return 0
        tm = self.project.score.tempo_map
        played = [(tm.time_to_beat(float(t0)), tm.time_to_beat(float(t1)))
                  for _p, t0, t1, _v in notes if t1 > t0]
        if not played:
            return 0
        lo = min(a for a, _b in played)
        hi = max(b for _a, b in played)
        kept = []
        for n in part.notes:
            if lo - 1e-9 <= n.start_beat < hi:
                continue
            if n.start_beat < lo < n.end_beat:
                n.end_beat = lo
            kept.append(n)
        removed = len(part.notes) - len(kept)
        part.notes[:] = kept
        return removed

    def _notes_from_midi(self, result: RecordResult, context: dict) -> int:
        """Notes played on a MIDI keyboard during a take, into the armed instrument part
        (added to what is there: an overdub). One undo step. Returns how many."""
        notes = getattr(result, "midi_notes", None) or []
        ids = context.get("midi_tracks") or []
        if not notes or not ids:
            return 0
        track = self.project.track_by_id(ids[0])
        part = self.project.part_for_track(track) if track is not None else None
        if part is None:
            return 0
        tm = self.project.score.tempo_map
        added = 0
        self.session.begin("record MIDI")
        self._clear_midi_range(part, notes)        # Replace / New take: the range played
        for pitch, t0, t1, vel in notes:
            if t1 <= t0:
                continue
            note = Note(start_beat=tm.time_to_beat(float(t0)), end_beat=tm.time_to_beat(float(t1)),
                        pitch=int(pitch), velocity=int(vel))
            try:
                self._attach_expression(note, pitch, t0, t1)     # MPE: its own glide, slide, press
            except Exception:  # noqa: BLE001 - expression is never a reason to lose a note
                pass
            part.notes.append(note)
            added += 1
        score_edit.normalise(part)                 # chords kept; one key held twice trimmed
        self.session.commit("score")
        self.note_message(f"{added} note(s) recorded into {track.name}")
        self.emit("score")
        return added

    def _takes_from_recording(self, result: RecordResult, context: dict) -> list[Take]:
        """Split the captured file into one mono take per armed track."""
        self._notes_from_midi(result, context)
        if not context.get("tracks") or result.frames <= 0:
            return []
        data, sr = sf.read(str(result.path), dtype="float32", always_2d=True)
        if context.get("dub"):
            try:
                return self._dub_from_recording(data, sr, result, context)
            finally:
                try:
                    result.path.unlink(missing_ok=True)
                except OSError:
                    pass
        session = self.session
        project = self.project
        actual = getattr(result, "start_frame", None)
        if getattr(result, "started_late", False) and actual is not None                 and int(actual) > self.beat_to_frame(float(context["record_beat"])) + 1:
            # The engine began capturing later than asked -- the real-time engine
            # plays a count-in before 0 s itself and starts at 0 -- so the file
            # starts there, and that is where the take goes.
            context = dict(context, record_beat=self.frame_to_beat(int(actual)))
        record_beat = float(context["record_beat"])
        section_id = context["section_id"]
        latency = result.latency_samples
        created: list[Take] = []
        tm = project.score.tempo_map
        if result.warning:
            self.render_state.warnings = list(self.render_state.warnings) + [result.warning]

        # How much of the capture is count-in. A take that never got past it
        # was stopped early: turning it into a clip muted the good take under
        # it and marked the section recorded. The clip starts after it, on the
        # downbeat recording was meant to start at; the count-in stays in the
        # file as a handle, so the clip's front can still be dragged out over it.
        meant = float(context.get("start_beat", record_beat))
        preroll = max(0, int(round((tm.beat_to_time(meant) - tm.beat_to_time(record_beat)) * sr)))
        usable = len(data) - latency - preroll
        if usable < self.MIN_TAKE_SECONDS * sr:
            self.render_state.warnings = list(self.render_state.warnings) + [
                "The take was stopped before it really began, so nothing was kept"
            ]
            try:
                result.path.unlink(missing_ok=True)
            except OSError:
                pass
            return []

        if context.get("loop") is not None:
            return self._loop_takes(data, sr, result, context, preroll)

        missing = False
        self.session.begin("record")
        for track_id in context["tracks"]:
            track = project.track_by_id(track_id)
            if track is None:
                missing = True
                continue
            # A track set to an input the interface does not have used to be
            # clamped silently to the last channel, which records a whole take
            # from the wrong microphone and says nothing about it. Clamping is
            # still the only thing that can be done with the audio in hand --
            # but it is now something you are told about.
            wanted = self.input_channel_for(track)
            channel = wanted
            if channel > data.shape[1] - 1:
                channel = data.shape[1] - 1
                self.render_state.warnings = list(self.render_state.warnings) + [
                    f"{track.name}: input {wanted + 1} was not "
                    f"available, so this take came from input {channel + 1}"
                ]
            mono = data[:, channel].astype(np.float32)

            take_id = new_id("take")
            index = self._next_take_number(track_id)
            filename = self._unique_audio_name(f"{_safe(track.name)}-{context['stamp']}-{index}")
            sf.write(str(session.audio_dir / filename), mono, sr, subtype="FLOAT")

            take = Take(
                id=take_id, track_id=track_id, section_id=section_id, file=filename,
                start_beat=record_beat, duration=len(mono) / float(sr), sample_rate=sr,
                channels=1, recorded_at=dt.datetime.now().isoformat(timespec="seconds"),
                input_name=result.input_name, name=f"Take {index}",
                latency_samples=latency, preroll=preroll / float(sr),
            )
            project.takes.append(take)
            created.append(take)

            # Every take becomes a clip you can see and hear, beat tracks
            # included. Turning a beatbox take straight into drums hid its
            # waveform completely and cut the pattern off at the section's end;
            # converting is now something you ask for, on a clip you have heard.
            clip = Clip(
                id=new_id("clip"), track_id=track_id, take_id=take_id,
                section_id=section_id, start_beat=meant,
                source_start=(latency + preroll) / float(sr), source_end=0.0,
                name=take.name,
            )
            if context.get("punch"):
                # Only punch-in..punch-out is heard; the rest stays as handles.
                a, b = context["punch"]
                clip.source_end = min(len(mono) / float(sr),
                                      clip.source_start + tm.beat_to_time(b) - tm.beat_to_time(a))
            # Recordings follow the tempo (core/warp.py); one-shots do not.
            from . import warp as _warp

            _warp.follow(project, clip, _warp.default_follow(len(mono) / float(sr)))
            # The new take silences exactly the stretch it covers, whichever
            # sections that crosses; older takes keep playing either side of it
            # and stay in the lanes. (It used to mute every take of the section,
            # so a short retake silenced the rest of the chorus -- and nothing
            # past the section's end, so a take running on played doubled.)
            project.clips.append(clip)
            self._quiet_beneath(clip, mode=self.record_mode())

            if section_id:
                project.set_status(section_id, track_id, WorkStatus.RECORDED)

        if not created:
            self.session.cancel()
        else:
            self.session.commit("record")
        if missing and len(created) < len(context["tracks"]):
            # A part went away while it was recording. Its singing is still in
            # the capture file, so that file is kept rather than deleted.
            self.render_state.warnings = list(self.render_state.warnings) + [
                f"A part was removed while recording; the raw recording was kept "
                f"as {result.path.name} in the project's audio folder"
            ]
            return created
        try:
            result.path.unlink(missing_ok=True)
        except OSError:
            pass
        return created

    RECORD_MODES = (("new", "New take"), ("replace", "Replace"), ("overdub", "Overdub"))

    def _overdub_track_for(self, source):
        """The track an overdub of ``source`` records onto: the one already made for
        it, else a new one directly under it -- same kind, role, input and output.
        Making it is its own undo step (the take is another)."""
        existing = next((t for t in self.project.tracks if getattr(t, "overdub_of", "") == source.id), None)
        if existing is not None:
            return existing
        self.session.begin("overdub track")
        track = Track(id=new_id("trk"), name=f"{source.name} overdub", role=source.role,
                      color=source.color, fx=presets.for_role(source.role))
        track.kind = getattr(source, "kind", "voice")
        track.input_channel = source.input_channel
        track.use_default_input = getattr(source, "use_default_input", True)
        track.output = source.output
        track.overdub_of = source.id
        index = self.project.tracks.index(source) + 1
        self.project.tracks.insert(index, track)
        self.session.commit("tracks")
        self.note_message(f"Overdub: recording onto a new track, {track.name}, under {source.name}")
        self.emit("project")
        return track

    def _blank_for_replace(self, tracks, start_beat: float, punch=None) -> dict:
        """Mute what the tracks play from ``start_beat`` on (to punch-out, or the end
        of the song), now. Returns what to put back: {track id: its clips as they were}."""
        import copy as _copy

        tm = self.project.score.tempo_map
        snapshot = {}
        # Cut early by the split's de-click fade, so the old part has faded out *at*
        # the record point rather than over the first milliseconds of the take.
        a_t = max(0.0, tm.beat_to_time(float(start_beat)) - clip_edit.SPLIT_CROSSFADE)
        b_t = tm.beat_to_time(float(punch[1])) if punch else tm.beat_to_time(self.project.end_beat() + 64.0)
        for track in tracks:
            snapshot[track.id] = [_copy.deepcopy(c) for c in self.project.clips_on(track.id)]
            clip_edit.silence_under(self.project, track.id, a_t, b_t)
        self.set_focus_range(float(start_beat), float(start_beat) + 8.0)
        self.request_render("replace: the old part goes quiet")
        self.emit("clips")
        return snapshot

    def _restore_after_take(self, context: dict | None) -> None:
        """Undo the take's temporary changes: the Replace blanking, the Overdub arms."""
        if not context:
            return
        snapshot = context.pop("replace_snapshot", None)
        if snapshot:
            keep = [c for c in self.project.clips if c.track_id not in snapshot]
            for clips in snapshot.values():
                keep.extend(clips)
            self.project.clips = keep
            self.request_render("replace finished")
        for track_id in context.pop("replace_muted", []) or []:
            track = self.project.track_by_id(track_id)
            if track is not None:
                track.mute = False
        if self._bridge is not None:
            self._bridge.sync_mix()
        arms = context.pop("arms_before", None)
        if arms:
            for track in self.project.tracks:
                if track.id in arms:
                    track.armed = arms[track.id]
                elif getattr(track, "overdub_of", ""):
                    track.armed = False

    def record_mode(self) -> str:
        """"new", "replace" or "overdub" (see ProjectSettings.record_mode)."""
        mode = getattr(self.project.settings, "record_mode", "new")
        return mode if mode in ("new", "replace", "overdub") else "new"

    def _quiet_beneath(self, clip, _section_id: str = "", mode: str = "new") -> int:
        """Silence exactly the stretch of the part that a new take covers.

        The overwrite rule: whatever else sounds on the track from the take's
        first recorded beat to its last goes quiet there -- split at the edges,
        the middle muted -- and keeps playing either side. Never the whole
        section, never past the take, and across section boundaries alike. Part
        of the caller's undo step.
        """
        project = self.project
        tm = project.score.tempo_map
        take = project.take_by_id(clip.take_id)
        if take is None:
            return 0
        a_t = tm.beat_to_time(clip.start_beat)
        b_t = a_t + clip_edit.length_seconds(project, clip)
        if b_t - a_t <= 0.05 or mode == "overdub":
            return 0                                   # overdub: both play
        return clip_edit.silence_under(project, clip.track_id, a_t, b_t, keep={clip.id},
                                       remove=mode == "replace")

    def choose_take(self, clip_id: str, status: WorkStatus | None = None) -> bool:
        """Make one take's clip the audible one for its track and section.

        ``status`` moves the board in the *same* undo step. Picking a take from
        the Takes list does both, and as two steps the first Ctrl+Z only put the
        label back and left the new take audible -- visibly nothing changed.
        Emits ``"clips"``, which is also what brings the board along.
        """
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return False
        self.session.begin("choose take")
        for other in self.project.clips:
            if other.track_id == clip.track_id and other.section_id == clip.section_id:
                other.mute = other.id != clip.id
        if status is not None and clip.section_id and clip.track_id:
            self.project.set_status(clip.section_id, clip.track_id, status)
        self.session.commit("take")
        self.request_render("take chosen")
        self.emit("clips")
        return True
