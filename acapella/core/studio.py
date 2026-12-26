"""The application controller.

Everything the UI can do goes through here: open a project, import a score,
choose devices, play, record a section, retune a clip, export. Keeping it out
of the widgets means the whole app is scriptable and testable without Qt.
"""
from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..audio import devices as dv
from ..audio import realtime as rt
from ..audio.engine import EngineError, TransportState
from ..dsp.render import RenderRequest, RenderResult, Renderer
from ..fx import presets
from .model import Project, Section
from .prefs import Preferences
from .session import RecoveredProjectError, Session
from .studio_audio import AudioSetupMixin
from .studio_beats import BeatsMixin
from .studio_clips import ClipsMixin
from .studio_editing import EditingMixin
from .studio_midi import MidiPluginMixin
from .studio_recording import RecordingMixin
from .studio_song import SongMixin
from .studio_common import (  # noqa: F401  (re-exported: other modules and the tests import them from here)
    AUTOSAVE_SECONDS,
    AudioStatus,
    FOCUS_MIN_SONG_BEATS,
    Listener,
    MAX_HIT_SLIDE,
    MIDI_NEEDS_REALTIME,
    PLAY_PAST_END_BARS,
    PLAY_TAIL_SECONDS,
    RENDER_DEBOUNCE,
    RenderState,
    WARMUP_SECONDS,
    _RealtimeDone,
    _allow_foreground,
    _as_enum,
    _clip_cache_state,
    _lane_value,
    _safe,
    _shifted_automation,
    _shifted_markers,
    bar_one_on_beat_zero,
    first_music_beat,
    shift_song,
    _shifted_tempo,
    _short_fades,
    _upgrade_project,
)


class Studio(AudioSetupMixin, RecordingMixin, MidiPluginMixin, EditingMixin, ClipsMixin, SongMixin,
             BeatsMixin):
    """Session + engine + renderer, wired together."""

    def __init__(self, session: Session | None = None,
                 prefs: Preferences | None = None) -> None:
        self.session = session or Session.new()
        self.prefs = prefs if prefs is not None else Preferences.load()
        #: Set when the engine is the real-time server (acapella/audio/realtime.py).
        self._bridge: rt.RealtimeBridge | None = None
        #: Controller messages waiting for the GUI thread (MIDI learn).
        self._midi_queue: list[dict] = []
        self._midi_learning: str | None = None
        self.engine = self._make_engine()
        _upgrade_project(self.session.project)
        bar_one_on_beat_zero(self.session.project)   # nothing before bar 1, in songs saved with a lead-in
        self.renderer = Renderer(self.session)
        self.renderer.instrument_host = self._instrument_host
        from .playback import Playback

        #: The one playback model every view uses (play, loop, scrub, audition, sources).
        self.playback = Playback(self)
        self.audio = AudioStatus()
        self.render_state = RenderState()
        #: Things the user should be told that the *renderer* did not produce:
        #: a take off an input the device does not have, a take stopped inside
        #: the count-in, a part removed mid-take, a failed autosave. They used
        #: to be appended to ``render_state.warnings``, which _render_worker
        #: replaces wholesale -- and finishing a take always queues a render,
        #: so every one of them was gone 0.2 s later without being shown once.
        #: :meth:`take_messages` hands them over and forgets them.
        self.messages: list[str] = []

        self._listeners: list[Listener] = []
        self._render_thread: threading.Thread | None = None
        self._render_lock = threading.Lock()
        self._render_pending = False
        #: Set by shutdown: render threads stop at their next step and are joined.
        self._render_closed = False
        self._render_generation = 0
        self._render_deadline = 0.0
        #: The span the user is working on, rendered first so an edit is heard
        #: where they are listening rather than after the whole song is redone.
        self.focus_range: tuple[float, float] | None = None
        self._recording_context: dict | None = None
        self._told_recovered = False
        #: Work handed over by other threads (the engine's socket reader, its
        #: reconnect thread, a plug-in window's worker), run by the GUI thread
        #: in service(). Those threads used to call straight into the Studio,
        #: which walked and changed the song while the window was editing it.
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._gui_thread = threading.get_ident()
        self._awaiting_engine = False
        self._stop_watch: threading.Thread | None = None
        self._open_error = ""

        #: When the project is next due to be written out, or None.
        self._autosave_due: float | None = None
        self._autosave_error = ""
        self.session.subscribe(self._on_session_change)

        self.engine.on_stop = self._on_transport_stopped
        # The device belongs to the machine, so it wins over whatever the song
        # happened to be saved with.
        self.prefs.apply_to(self.project.settings, audio_only=True)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------
    def subscribe(self, fn: Listener) -> None:
        self._listeners.append(fn)

    def unsubscribe(self, fn: Listener) -> None:
        """Stop calling ``fn``. A window that closes must do this, or its dead
        closure is called on every event for the rest of the session."""
        try:
            self._listeners.remove(fn)
        except ValueError:
            pass

    def emit(self, event: str) -> None:
        # Live input monitoring only while something is armed or recording. It used to run whenever the
        # audio was open, so the microphone went to the output all the time -- with speakers instead of
        # headphones that is a feedback loop (howling, "clipping"), and with a Yeti's own headphone jack
        # you heard yourself twice. Every arm/disarm/record change ends in an emit, so it is checked here.
        if self._bridge is not None:
            try:
                self._bridge.update_midi()
            except Exception:  # noqa: BLE001 - never let this stop an emit
                pass
        try:
            engine = self.engine
            live = any(getattr(t, "armed", False) for t in self.project.tracks) or \
                getattr(self, "_recording_context", None) is not None
            engine.monitor_active = bool(live)
        except Exception:  # noqa: BLE001 - never let this stop an emit
            pass
        for fn in list(self._listeners):
            try:
                fn(event)
            except Exception:  # noqa: BLE001 - a broken view must not stop the app
                continue

    @property
    def project(self) -> Project:
        return self.session.project

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------
    def _history_top(self):
        """The snapshot on top of the undo stack, as an object to compare by identity.

        ``len(session._undo)`` cannot answer either "did that commit push a
        step?" or "is my step still on top?": the stack stops growing at
        UNDO_LIMIT, and a later edit that replaces the top leaves the length
        alone. Each pushed step is a distinct string object, so identity does
        answer both.
        """
        undo = self.session._undo
        return undo[-1] if undo else None

    @contextmanager
    def one_undo_step(self, label: str = ""):
        """Run several Studio edits as a single undo step.

        One gesture is one undo step everywhere else in the app; the panels that
        call two or three Studio methods for one click -- a tuning preset, a take
        chosen from the list, the Song settings dialog -- could not hold to that
        without this. The grouping itself belongs to Session, which owns every
        other rule about the undo stack (what merges, what counts as a change,
        what clears redo), so this is a thin spelling of ``session.group`` for
        callers that have a Studio and not a Session. The value yielded is the
        group, whose ``pushed`` says afterwards whether the block became a step.
        """
        with self.session.group(label) as step:
            yield step

    # ------------------------------------------------------------------
    # Telling the user something the renderer did not say
    # ------------------------------------------------------------------
    def post(self, fn, *args) -> None:
        """Run ``fn(*args)`` on the GUI thread: now if this is it, else at the next service().

        For any thread that is not the GUI's. The song, the listeners and the
        engine's request/reply calls all belong to the GUI thread; a reader
        thread that called in directly could even wait on a reply that only it
        could deliver.
        """
        if threading.get_ident() == getattr(self, "_gui_thread", None):
            fn(*args)
        else:
            self._inbox.put((fn, args))

    def _drain_inbox(self) -> None:
        """Run what other threads posted. GUI thread only."""
        inbox = getattr(self, "_inbox", None)
        if inbox is None or threading.get_ident() != self._gui_thread:
            return
        while True:
            try:
                fn, args = inbox.get_nowait()
            except queue.Empty:
                return
            try:
                fn(*args)
            except Exception:  # noqa: BLE001 - one bad hand-over must not block the rest
                import logging

                logging.getLogger("strata").exception("a posted call failed")

    def note_message(self, text: str) -> None:
        """Tell the user something the render did not produce.

        Kept in :attr:`messages` as well as in the render's own warning list,
        because _render_worker replaces that list on every pass: it merges
        these back in so the status label still shows them, and ``"warning"``
        is emitted so a window can show it at once rather than waiting for the
        next render to finish.
        """
        text = str(text).strip()
        if not text:
            return
        if threading.get_ident() != getattr(self, "_gui_thread", threading.get_ident()):
            self._inbox.put((self.note_message, (text,)))      # from a worker: say it on the GUI thread
            return
        if text not in self.messages:
            self.messages.append(text)
            del self.messages[:-20]        # a long session must not hoard them
        if text not in self.render_state.warnings:
            self.render_state.warnings = list(self.render_state.warnings) + [text]
        self.emit("warning")

    def take_messages(self) -> list[str]:
        """Everything not yet shown, and forget it -- for a status bar or a box."""
        self._drain_inbox()
        said, self.messages = list(self.messages), []
        if said:
            shown = set(said)
            self.render_state.warnings = [
                w for w in self.render_state.warnings if w not in shown
            ]
        return said

    # ------------------------------------------------------------------
    # Project lifecycle
    # ------------------------------------------------------------------
    def _adopt(self, session: Session) -> None:
        self.stop()
        playback = getattr(self, "playback", None)
        if playback is not None:
            playback.reset()               # the loop brace and sources of the song being closed
        self.session = session
        self._autosave_due = None
        self._autosave_error = ""
        self.last_take = None              # Discard must not reach for the old song's take
        session.subscribe(self._on_session_change)
        self.renderer = Renderer(session)
        self.renderer.instrument_host = self._instrument_host
        self.render_state = RenderState()
        if self._bridge is not None:
            self._bridge.forget()
        self.messages = []                 # they belonged to the song just closed
        _upgrade_project(self.project)
        bar_one_on_beat_zero(self.project)   # nothing before bar 1, in songs saved with a lead-in
        self.prefs.apply_to(self.project.settings, audio_only=True)
        self.prefs.note_project(session.folder)
        self.prefs.save()
        if self.recovery is not None:
            self.recovery.note(self.project, session.folder)
        self.emit("project")
        # Opening a song should not seize the interface if audio was not
        # already running -- but if it was, the new rate has to be applied.
        if self.engine.is_open or self.audio.ready:
            self.apply_audio_settings()
        self.request_render("project opened")

    def new_project(self, name: str = "Untitled Song") -> None:
        session = Session.new(name)
        self.prefs.apply_to(session.project.settings)
        self._adopt(session)

    def detect_sections(self) -> list:
        """Replace the song's sections with ones found in its music (core/form.py):
        Intro, Verse 1, Chorus, Bridge... One undo step. Recordings are filed under
        the new sections (by where they mostly sit); nothing is moved or deleted."""
        from . import form
        from . import sections as sections_mod

        project = self.project
        end = max(project.end_beat(), 4.0)
        found = form.detect(project.score.parts, project.score.tempo_map, end, project.score.markers)
        if not found:
            return []
        self.session.begin("detect sections")
        project.sections = found
        known = {s.id for s in found}
        project.progress = {k: v for k, v in project.progress.items() if k in known}
        sections_mod.reassign_clips(project)
        self.session.commit("sections")
        self.emit("project")
        return found

    def new_from_template(self, template: str, name: str = "Untitled Song") -> None:
        """A new, unsaved song laid out by a template (see core/templates.py)."""
        from . import templates

        session = Session(templates.build(template, self.prefs, name))
        self.prefs.apply_to(session.project.settings)
        self._adopt(session)

    def save_as_template(self, name: str) -> Path:
        """Keep this song's layout (parts, buses, sends, effects) as a template."""
        from . import templates

        return templates.save(self.project, name, self.prefs)

    def open_project(self, folder: str | Path) -> None:
        self._adopt(Session.open(folder))

    def save_project(self, folder: str | Path | None = None) -> Path:
        try:
            self._collect_open_plugin_states()
        except Exception:  # noqa: BLE001 - never stop a save over a plug-in
            pass
        path = self.session.save(folder)
        self.prefs.note_project(self.session.folder)
        self.prefs.remember_from(self.project.settings)
        self.prefs.save()
        self.emit("saved")
        return path

    def import_midi(self, path: str | Path, plans=None, apply_presets: bool = True,
                    make_sections: bool = True, drums_to_beatbox: bool = False) -> None:
        """Bring a score in. ``make_sections`` cuts sections from the file's markers.

        The import dialog has offered that choice since it was written, but had
        nowhere to send it: a re-import wiped a section layout the user had laid
        out by hand even with the box unticked.
        """
        from ..midi.build import apply_import
        from ..midi.importer import load_midi

        imported = load_midi(path)
        apply_import(self.session, imported, plans, make_sections=make_sections,
                     drums_to_beatbox=drums_to_beatbox)
        if apply_presets:
            for track in self.project.tracks:
                if not track.fx.slots:
                    track.fx = presets.for_role(track.role)
            for bus in self.project.buses:
                if bus.name == "Choir" and not bus.fx.slots:
                    bus.fx = presets.choir_bus()
            if not self.project.master.fx.slots:
                self.project.master.fx = presets.master_transparent()
        self.emit("project")
        if drums_to_beatbox:
            self.emit("patterns")
        self.request_render("midi imported")

    # ------------------------------------------------------------------
    # Timebase helpers
    # ------------------------------------------------------------------
    def beat_to_frame(self, beat: float) -> int:
        tm = self.project.score.tempo_map
        return int(round(tm.beat_to_time(beat) * self.project.settings.sample_rate))

    def frame_to_beat(self, frame: int) -> float:
        tm = self.project.score.tempo_map
        return tm.time_to_beat(frame / float(self.project.settings.sample_rate))

    @property
    def position_beat(self) -> float:
        return self.frame_to_beat(self.engine.position)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Autosave
    # ------------------------------------------------------------------
    #: Crash recovery (core/recovery.Guard), set by the app's window; tests and
    #: scripts leave it None. Keeps a never-saved song's state where the next
    #: launch can offer it back, on the autosave schedule.
    recovery = None

    def _on_session_change(self, reason: str) -> None:
        """Note that the project has changed, so it gets written out shortly."""
        if reason == "saved":
            self._autosave_due = None
            if self.recovery is not None:
                self.recovery.note(self.project, self.session.folder)
            return
        if self.session.folder is None and self.recovery is None:
            self._autosave_due = None
            return
        self._autosave_due = time.monotonic() + AUTOSAVE_SECONDS

    def autosave_if_due(self, force: bool = False) -> bool:
        """Write the project once editing has paused. Call from the GUI thread.

        Saving happens here rather than on a background thread because writing
        the project means walking the whole model, and the GUI thread is the
        one allowed to change it.
        """
        due = self._autosave_due
        if due is None:
            return False
        if not force and time.monotonic() < due:
            return False
        if not force and self._recording_context is not None:
            # A take in progress holds temporary state (the Replace blanking,
            # muted and armed tracks). Written to disk now, a crash or a take
            # stopped inside the count-in would leave the saved song with the
            # old part silent. The save stays due and runs when the take ends.
            return False
        self._autosave_due = None
        if not self.session.dirty:
            return False
        if self.session.folder is None:
            # Never saved: no folder to write into, but a crash must not take it.
            if self.recovery is not None:
                try:
                    self.recovery.snapshot_unsaved(self.project)
                except OSError as exc:
                    self._autosave_failed(f"could not keep a recovery copy: {exc}")
                else:
                    self._autosave_error = ""
            return False
        try:
            self.session.save(automatic=True)
        except RecoveredProjectError:
            # Opened from a backup because song.acap could not be read. Writing
            # that older state over the file has to be the user's decision, so
            # autosave stands back and says so once.
            if not self._told_recovered:
                self._told_recovered = True
                self.note_message(
                    "This song was opened from a backup, so autosave is paused. "
                    "Choose File > Save to keep this version.")
            return False
        except Exception as exc:  # noqa: BLE001 - surfaced in the status bar
            # Not straight into render_state.warnings: the next render replaces
            # that list, and losing the news that the song is not being saved is
            # the worst possible thing to lose.
            self._autosave_failed(f"autosave failed: {exc}")
            return False
        self._autosave_error = ""
        self.emit("autosaved")
        return True

    #: How long after a save that failed (the disk was busy, a cloud folder had the file) to try again.
    AUTOSAVE_RETRY_SECONDS = 15.0

    def _autosave_failed(self, message: str) -> None:
        """Say it once, and try again shortly: it used to wait for the next edit, so work done
        just before a break stayed unsaved."""
        self._autosave_due = time.monotonic() + self.AUTOSAVE_RETRY_SECONDS
        if message != self._autosave_error:
            self._autosave_error = message
            self.note_message(message)

    def request_render(self, reason: str = "") -> None:
        """Queue a background render; coalesces rapid edits into one pass.

        On the real-time engine a mixer edit is sent to the server right here,
        with no debounce and no render; the queued pass only re-renders the dry
        stems of parts whose clips changed.
        """
        if getattr(self, "_render_closed", False):
            return                                   # closed: nothing renders any more
        if self._bridge is not None:
            self._bridge.sync_edit()
        with self._render_lock:
            self._render_generation += 1
            generation = self._render_generation
            self._render_deadline = time.monotonic() + RENDER_DEBOUNCE
            if self._render_thread is not None and self._render_thread.is_alive():
                self._render_pending = True
                return
            self._render_thread = threading.Thread(
                target=self._render_worker, args=(generation, reason),
                name="acapella-render", daemon=True,
            )
            self._render_thread.start()

    def _render_worker(self, generation: int, reason: str) -> None:
        while True:
            # Let a burst of edits settle before doing the expensive part.
            while True:
                if self._render_closed:
                    with self._render_lock:
                        self._render_thread = None
                    return
                remaining = self._render_deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 0.05))
            self.render_state.running = True
            self.render_state.message = reason or "rendering"
            self.emit("render-started")

            def progress(fraction: float, message: str) -> None:
                self.render_state.progress = fraction
                self.render_state.message = message

            try:
                if self._bridge is not None and self._bridge.active:
                    report = self._bridge.sync_stems(progress)
                    self.render_state.last_result = self.engine.levels
                    self.render_state.warnings = list(self.messages) + list(
                        dict.fromkeys(report.warnings if report else []))
                    raise _RealtimeDone()
                # New pitch analyses first, all at once in worker processes (dsp/offload.py).
                renderer = self.renderer
                seen = self._render_generation
                renderer.begin_pass()
                try:
                    renderer.prefetch_analyses(progress)
                    self._render_focus_first(progress)
                    result = renderer.render(
                        RenderRequest(include_guide=self.project.settings.guide_tones_enabled),
                        progress,
                    )
                finally:
                    # Every audible change ends in request_render, so a request
                    # that arrived during the pass (or an edit still open) means
                    # the song moved under it. The pass that request queued makes
                    # the mix right; this keeps the cache right as well.
                    renderer.end_pass(seen == self._render_generation
                                      and not self.session._pending)
                if renderer is not self.renderer:
                    # Another song was opened while this pass ran: its mix must
                    # not be played under the new song.
                    raise _RealtimeDone()
                self.render_state.last_result = result
                # Merged with the app's own messages, not replacing them. A
                # plain assignment emptied the list ~0.2 s after every take,
                # which is exactly when the recording path had just written
                # "this take came from input 1" into it.
                self.render_state.warnings = list(self.messages) + result.warnings
                self.engine.set_mix(result.audio)
            except _RealtimeDone:
                pass
            except Exception as exc:  # noqa: BLE001 - shown in the status bar
                if isinstance(exc, RuntimeError) and "during iteration" in str(exc):
                    # The song was edited while this pass was reading it. That
                    # is not a failure to report: the edit queued its own pass,
                    # and this makes sure one runs.
                    with self._render_lock:
                        self._render_pending = True
                else:
                    self.render_state.warnings = list(self.messages) + [f"render failed: {exc}"]
            finally:
                self.render_state.running = False
                self.render_state.progress = 1.0
                self.render_state.generation = generation
                self.emit("render-finished")

            with self._render_lock:
                if not self._render_pending or self._render_closed:
                    self._render_thread = None
                    return
                self._render_pending = False
                generation = self._render_generation

    def set_focus_range(self, start_beat: float | None, end_beat: float | None) -> None:
        if start_beat is None or end_beat is None or end_beat <= start_beat:
            self.focus_range = None
        else:
            self.focus_range = (float(start_beat), float(end_beat))

    def _render_focus_first(self, progress) -> bool:
        """Render just the focused span and splice it into what is playing.

        The seam where it meets the surrounding mix is momentarily wrong,
        because the master chain starts cold -- but the full render lands a
        second later and replaces it, and in the meantime the edit is audible.
        """
        span = self.focus_range
        if span is None or self.project.end_beat() < FOCUS_MIN_SONG_BEATS:
            return False
        start, end = span
        if end - start >= self.project.end_beat() * 0.8:
            return False                     # the focus is most of the song
        if self.engine.mix_frames <= 0:
            # Nothing to splice into, so the pass below could only be thrown
            # away. This is the *first* render of every session, and the window
            # sets a focus range from the selected section before "project
            # opened" queues that render -- so opening a saved song paid for a
            # full windowed pass (measured 2.5 s on a 96-beat, four-part,
            # pitch-corrected song at 44.1 kHz; the useful whole-song render
            # behind it was a 0.09 s cache hit) before it became playable.
            return False
        try:
            result = self.renderer.render(
                RenderRequest(
                    start_beat=start, end_beat=end, tail_seconds=0.25,
                    include_guide=self.project.settings.guide_tones_enabled,
                ),
                progress,
            )
        except Exception:  # noqa: BLE001 - the full render will report it
            return False
        self.engine.patch_mix(result.start_frame, result.audio)
        self.emit("render-partial")
        return True

    def wait_for_render(self, timeout: float = 120.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            thread = self._render_thread
            if thread is None or not thread.is_alive():
                self._drain_inbox()            # what the pass had to say
                return True
            time.sleep(0.02)
        return False

    #: Renderer cache keys are ``{clip id}:{kind}:{digest}`` and
    #: ``Renderer.invalidate`` drops every key starting with what it is given,
    #: so naming a kind drops only that family. ``au`` is the clip's processed
    #: audio; ``an`` and ``hits`` are what was *measured* from the recording,
    #: which only a change to the recording itself or to the clip's trim can
    #: make stale -- and both are keyed on exactly that.
    _CLIP_AUDIO_KEYS = ":au"

    def invalidate_clip(self, clip_id: str, *, audio_only: bool = False) -> None:
        """Drop a clip's cached audio and re-render.

        ``audio_only`` keeps the pitch analysis and the detected beatbox hits,
        for an edit that changes how the clip is *assembled* rather than which
        audio it is made from. Tightening is the one that matters: a notch of
        the Tighten slider dropped the clip's ``hits`` entry as well, so the
        onset detection re-ran over the whole take on the GUI thread for a
        change that cannot move a single onset.
        """
        self.renderer.invalidate(
            f"{clip_id}{self._CLIP_AUDIO_KEYS}" if audio_only else clip_id
        )
        self.request_render("clip changed")

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------
    def song_end_frame(self) -> int:
        """Where playback runs out of song, in frames, including the tail.

        Taken from the score plus the renderer's tail rather than from
        ``engine.mix_frames`` alone: pressing Space while the first render is
        still running would otherwise stop the transport before the music it is
        about to produce. A mix that reaches further than the score still wins,
        so nothing already rendered is cut off.
        """
        end = self.beat_to_frame(self.project.end_beat())
        end += int(PLAY_TAIL_SECONDS * max(1, self.project.settings.sample_rate))
        return max(end, int(self.engine.mix_frames))

    def play(self, from_beat: float | None = None, to_beat: float | None = None) -> None:
        # Not during a take: Play used to stop the capture silently while the
        # take stayed open, and the next Record overwrote it.
        if not self.audio.ready or self._recording_context is not None:
            return
        start = self.beat_to_frame(from_beat) if from_beat is not None else self.engine.position
        stop = self.beat_to_frame(to_beat) if to_beat is not None else None
        if stop is None and self.project.settings.click_enabled and not self.engine.loop_enabled:
            # With the metronome on, Play keeps going until Stop, as in any DAW. Stopping at the end
            # of the song meant a new song (nothing in it yet) clicked for three bars and went quiet,
            # which looked like a broken metronome; so did any song once its last note had passed.
            pass
        elif stop is None and not self.engine.loop_enabled:
            # Song mode promises "play from the playhead to the end of the song"
            # (the transport's own tooltip) but passed no end, and the callback
            # only ever leaves PLAYING through _stop_at -- so the transport ran on
            # through silence indefinitely and the arrangement scrolled the song
            # off screen. Loop mode is left alone: it bounds itself at the seam,
            # and an end would stop the repeat.
            stop = self.song_end_frame()
            if start >= stop - self.beat_to_frame(1.0):
                # The playhead is at or past the end -- always, in a new song with a
                # couple of notes in it. Play used to start and stop in the same
                # instant, which looked like a dead transport (and on the real-time
                # engine, like a playhead twitching on the spot). Play on through
                # empty bars instead, as far as you might write next.
                here = self.frame_to_beat(start)
                bars = PLAY_PAST_END_BARS * self.project.score.tempo_map.beats_per_bar(0)
                stop = self.beat_to_frame(here + bars)
        self.engine.play(start, stop)
        self.emit("transport")

    def play_section(self, section: Section, loop: bool = False) -> None:
        if self._recording_context is not None:
            return
        self.engine.set_loop(
            self.beat_to_frame(section.start_beat),
            self.beat_to_frame(section.end_beat),
            loop,
        )
        self.play(section.start_beat, None if loop else section.end_beat + 1.0)

    def stop(self) -> None:
        if self.practicing:
            self.stop_practice()
            return
        # Check for an open take rather than the transport state: a punch-out
        # has already stopped the transport but the take is still unfinished.
        if self._recording_context is not None:
            self.finish_recording()
        else:
            self.engine.stop()
        self.emit("transport")

    def seek_beat(self, beat: float) -> None:
        self.engine.seek(self.beat_to_frame(max(0.0, beat)))
        self.emit("transport")

    # -- inputs ------------------------------------------------------------
    def input_channel_for(self, track) -> int:
        """The input a part records from: its own, or the song's default."""
        if getattr(track, "use_default_input", True):
            return max(0, int(self.project.settings.default_input_channel))
        return max(0, int(track.input_channel))

    def input_choices(self, every: bool = False) -> int:
        """How many inputs a track can choose between on the microphone or interface in use: 1 for a
        single microphone or none open. ``every`` counts its raw channels instead."""
        device = getattr(self.engine, "_input_device", None)
        if device is None:
            return 1
        return max(1, int(device.max_input_channels)) if every else dv.separate_inputs(device)

    def set_default_input(self, channel: int) -> None:
        """The input every part records from unless broken out to its own.

        Remembered for new songs too: the microphone is plugged into the same
        socket from one song to the next.
        """
        channel = max(0, int(channel))
        settings = self.project.settings
        if settings.default_input_channel == channel:
            return
        self.session.begin("default input")
        settings.default_input_channel = channel
        self.session.commit("tracks")
        self.prefs.default_input_channel = channel
        self.prefs.save()
        self._reopen_for_input(channel)
        self.emit("project")

    def set_track_input(self, track_id: str, channel: int | None) -> bool:
        """Break a part out to its own input, or ``None`` to use the default."""
        track = self.project.track_by_id(track_id)
        if track is None:
            return False
        before = (track.use_default_input, track.input_channel)
        self.session.begin("part input")
        if channel is None:
            track.use_default_input = True
        else:
            track.use_default_input = False
            track.input_channel = max(0, int(channel))
        if (track.use_default_input, track.input_channel) == before:
            self.session.cancel()
            return False
        self.session.commit("tracks")
        self._reopen_for_input(self.input_channel_for(track))
        return True

    def _reopen_for_input(self, channel: int) -> None:
        """Reopen the stream if it does not carry ``channel``.

        ``apply_audio_settings`` sizes the input side of the stream from the
        parts as they stand when it runs, and after a MIDI import every part
        follows the default -- so a two-input interface opened exactly *one*
        channel. Breaking a part out to In 2 afterwards changed nothing about
        the stream: the take came off In 1, monitoring stayed on In 1, and the
        one thing that noticed (the clamp in _takes_from_recording) only wrote
        a warning. Nothing to do if audio was never started -- opening a song
        must not seize the interface.
        """
        if self._recording_context is not None:
            return                # reopening the stream would destroy the take
        if not self.engine.is_open and not self.audio.ready:
            return
        if int(channel) < int(getattr(self.engine, "_in_channels", 0)):
            return
        self.apply_audio_settings()

    # -- rehearsing ---------------------------------------------------------
    def set_others_level(self, level: float) -> None:
        """How loud the parts you are not recording are, 0..1. Monitoring only."""
        level = float(np.clip(float(level), 0.0, 1.0))
        settings = self.project.settings
        if abs(settings.others_level - level) < 1e-6:
            return
        settings.others_level = level
        self.request_render("others level")

    def rehearse(self, section_id: str, track_id: str) -> bool:
        """Get ready to sing one part in one section: the workflow board's click.

        Arms that part and nothing else, loops the section, and puts the
        playhead at its start -- so Space rehearses it and R records it.
        """
        section = self.project.section_by_id(section_id)
        track = self.project.track_by_id(track_id)
        if section is None or track is None or self._recording_context is not None:
            return False
        if any(t.armed != (t.id == track_id) for t in self.project.tracks):
            self.session.begin("arm")
            for other in self.project.tracks:
                other.armed = other.id == track_id
            self.session.commit("tracks")
        self.engine.set_loop(
            self.beat_to_frame(section.start_beat), self.beat_to_frame(section.end_beat),
            True,
        )
        self.set_focus_range(section.start_beat, section.end_beat)
        self.set_play_mode("loop")
        self.engine.loop_enabled = True
        self.seek_beat(section.start_beat)
        self.request_render("rehearse")
        return True

    # -- where the song starts ------------------------------------------------
    def first_music_beat(self) -> float:
        """Where the song's material begins: the first written note or recording."""
        return first_music_beat(self.project)

    def set_song_start(self, pickup_beats: float, *, add_silence: bool) -> bool:
        """Make the count line up when a song starts with lead-in beats.

        ``pickup_beats`` is how many beats come before the first downbeat.
        With ``add_silence`` the whole song is moved so that those beats become
        the end of a complete bar 1 -- "1 2 [3 4] | 1 2 3 4". Without it the
        song stays put and bar 1 starts at the downbeat, the lead-in counting as
        the bar before it.
        """
        tm = self.project.score.tempo_map
        pickup = max(0.0, float(pickup_beats))
        first = self.first_music_beat()
        span = tm.beats_per_bar(0)
        if not add_silence:
            return self.set_bar_origin(first + pickup)

        pad = (span - (pickup % span)) % span
        shift = pad - first
        if abs(shift) < 1e-9 and abs(tm.bar_origin_beat) < 1e-9:
            return False
        self.session.begin("song start")
        self._shift_song(shift)
        tm.bar_origin_beat = 0.0
        self.session.commit("song")
        self.renderer.invalidate()
        self.refresh_click()
        self.request_render("song start")
        self.emit("project")
        return True

    def _shift_song(self, beats: float) -> None:
        """Move everything in the song by ``beats``, keeping it all together."""
        # Moving the song *back* is the ordinary case -- the Song start dialog's
        # default shift is ``pad - first``, negative whenever the music starts
        # later than the padding needs -- and it pushes some of these before the
        # new beat 0. Clamping them there changed the mix rather than the count:
        # three markers landed on top of each other, the tempo map ended up with
        # a pile of events on beat 0 (TempoMap takes the last of a tie), and an
        # automation point pinned to 0 made the song open at the value the ride
        # was moving *away* from -- measured, a first note that had been at
        # -8 dB started at -24 dB. So drop what falls off the front, and carry
        # the state that was in force at the new origin there instead.
        shift_song(self.project, beats)

    def set_play_mode(self, mode: str) -> None:
        """"song" plays on to the end; "loop" repeats the section being worked on.

        A view setting rather than an edit: it changes what Play does, not the
        song, so it is not on the undo stack.
        """
        mode = "loop" if mode == "loop" else "song"
        settings = self.project.settings
        if settings.play_mode == mode:
            return
        settings.play_mode = mode
        settings.loop_enabled = mode == "loop"
        self.engine.loop_enabled = (
            settings.loop_enabled and self.engine.loop_end > self.engine.loop_start
        )
        self.emit("transport")

    def toggle_loop(self, enabled: bool) -> None:
        self.project.settings.loop_enabled = enabled
        self.engine.loop_enabled = enabled and self.engine.loop_end > self.engine.loop_start
        self.emit("transport")

    # -- how you hear yourself while working ---------------------------------
    #: What the transport's own controls change: the click, the count-in, input
    #: monitoring, the guide tones. Those in ``Preferences.SESSION_KEYS`` carry
    #: to the next song as well; ``guide_mode`` belongs to the song alone.
    SESSION_SETTINGS = Preferences.SESSION_KEYS + ("guide_mode", "pattern_record_overdub", "record_mode",
                                                    "practice_level",
                                                    "pattern_record_quantize")

    def set_session_setting(self, key: str, value) -> bool:
        """Change one monitoring or practice setting. Returns False if unchanged.

        The transport's controls used to assign straight onto
        ``project.settings``, which reached neither the autosave (the session was
        never marked dirty, so nothing was written) nor the preferences (only a
        save copies those across) -- so switching the click off, or setting the
        count-in to one bar, lasted until the app closed and no longer.

        Not an undo step: like the play mode, this changes what you hear while
        working rather than the song. The side effect each setting needs -- a
        rebuilt click, the engine's monitor gain, a re-render for the guide --
        is done here so no caller has to remember it.
        """
        if key not in self.SESSION_SETTINGS:
            raise ValueError(f"{key} is not a session setting")
        settings = self.project.settings
        current = getattr(settings, key)
        # Coerced to what the setting already is: a slider hands over an int
        # where a dB figure is a float, and a stored "2.0" for count_in_bars
        # would then reach a range that counts bars.
        if isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, int):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        if current == value and type(current) is type(value):
            return False
        setattr(settings, key, value)
        self._mark_dirty("settings")
        if key in Preferences.SESSION_KEYS:
            setattr(self.prefs, key, value)
            self.prefs.save()
        if key in ("click_enabled", "click_gain_db"):
            self.refresh_click()
        elif key in ("monitor_enabled", "monitor_gain_db"):
            self.engine.monitor_gain = (
                10.0 ** (settings.monitor_gain_db / 20.0) if settings.monitor_enabled else 0.0
            )
        elif key in ("guide_tones_enabled", "guide_gain_db", "guide_mode"):
            self.request_render(f"guide {key}")
        self.emit("transport")
        return True

    def _mark_dirty(self, reason: str) -> None:
        """Note a change that is not an undo step but must still be saved.

        ``Session.commit`` with nothing begun does exactly that: it marks the
        session dirty and notifies, and only a matching ``begin`` can push a
        step. The autosave then picks it up like any other edit. Inside somebody
        else's open edit it would close *theirs*, so there it only notifies --
        their commit marks the session dirty anyway.
        """
        if self.session._pending:
            self.session.notify(reason)
            return
        self.session.commit(reason)

    #: The device problem last reported, so each is said once (see service()).
    _device_problem_shown = ""

    def service(self) -> list[str]:
        """GUI-thread housekeeping, called from the window's timer.

        Finishes a take that punched out, and notices an interface that has
        stopped responding -- keeping whatever was recorded up to that point.
        Returns anything the user should be told.
        """
        self._serviced = True
        self._drain_inbox()
        self._service_practice()
        if self._midi_queue:
            self._apply_midi()
        if self._bridge is not None and getattr(self._bridge, "midi_waiting", False):
            self._bridge.update_midi()
        messages: list[str] = []
        if self._plugin_open_results:
            messages += self._finish_plugin_opens()
        if self._plugin_states:
            messages += self._apply_plugin_states()
        if self._plugin_windows:
            try:
                import time as _time

                self._poll_plugin_windows(_time.monotonic())
            except Exception:  # noqa: BLE001 - a plug-in never stops the app
                pass
        now_k = time.monotonic()
        if now_k >= getattr(self, "_plugin_map_at", 0.0):
            # Learned knobs follow loads, undo and deleted plug-ins (about once a second).
            self._plugin_map_at = now_k + 1.0
            try:
                self._rebuild_plugin_cc_map()
            except Exception:  # noqa: BLE001
                pass
        if self._plugin_learn is not None or self._plugin_cc_queue:
            try:
                self._service_plugin_knobs(now_k)
            except Exception:  # noqa: BLE001
                pass
        # Monitor the input that is about to be recorded: the armed part's, or
        # the default. It used to be input 1 whatever the part was set to.
        armed = self.armed_tracks()
        self.engine.monitor_channel = (
            self.input_channel_for(armed[0]) if armed
            else self.project.settings.default_input_channel
        )
        # MIC IN always shows the level, monitoring on or off. The real-time engine
        # only measures an input it has bound, and it bound one only to monitor it
        # (or for the setup wizard, which unbinds it again on closing) -- so turning
        # Monitor off emptied the meter. Keep the input metered while the device runs.
        meter = getattr(self.engine, "meter_input", None)
        if meter is not None and getattr(self.engine, "is_open", False):
            channel = int(self.engine.monitor_channel)
            if (not getattr(self.engine, "_meter_input", False)
                    or getattr(self, "_metered_channel", None) != channel):
                self._metered_channel = channel
                meter(True, channel)
        if self._punch_out_due:
            self._punch_out_due = False
            if self._recording_context is not None:
                try:
                    self.finish_recording()
                except EngineError as exc:
                    messages.append(str(exc))
        problem = getattr(self.engine, "device_problem", "")
        if problem != self._device_problem_shown:
            self._device_problem_shown = problem
            if problem:
                # Never a moving playhead over a stopped device: stop, and say why.
                if self._recording_context is None and self.engine.state is not TransportState.STOPPED:
                    self.engine.stop()
                messages.append(f"Audio device stopped: {problem}.")
                self.note_message(f"Audio device stopped: {problem}")
            else:
                messages.append("The audio device is running again.")
            self.emit("audio")
        if self.engine.stream_lost:
            self.engine.stream_lost = False
            if self._recording_context is not None:
                try:
                    self.finish_recording()
                except EngineError as exc:
                    messages.append(str(exc))
            else:
                self.engine.stop()
            self.audio.ready = False
            self._awaiting_engine = self._bridge is not None
            messages.append(
                "The audio interface stopped responding. Anything recorded up to "
                "then was kept. Check it is connected, then open Audio Settings."
            )
            self.emit("audio")
        elif self._awaiting_engine and not self.audio.ready and self.engine.is_open:
            # The real-time engine restarted itself and has the device open
            # again. Without this the transport stayed dead until somebody
            # reopened Audio Settings, although the engine said it was back.
            self._awaiting_engine = False
            self.audio.ready = True
            messages.append("The audio engine is running again.")
            self.emit("audio")
        return messages

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_mix(self, path: str | Path, section: Section | None = None,
                   subtype: str = "PCM_24", progress=None) -> RenderResult:
        request = RenderRequest(
            start_beat=section.start_beat if section else 0.0,
            end_beat=section.end_beat if section else None,
            for_export=True,
        )
        with self._engine_export():
            return self.renderer.export(path, request, subtype, progress)

    def export_stems(self, folder: str | Path, subtype: str = "PCM_24", progress=None):
        with self._engine_export():
            return self.renderer.export_stems(folder, subtype, progress)

    @contextmanager
    def _engine_export(self):
        """On the real-time engine, export what it plays: its offline render of the
        same graph and effects. The classic engine exports the Python mix as before."""
        if not self.realtime:
            yield
            return
        self.wait_for_render(120)           # the stems it holds must be the current ones
        undo = self._bridge.export_hooks()
        try:
            yield
        finally:
            undo()

    # ------------------------------------------------------------------
    # -- vocal tools: align, double, breaths (core/vocal_tools) ----------------------
    def align_clips(self, clip_ids, reference_clip_id: str, strength: float = 1.0) -> int:
        """Align clips to another take's timing (VocAlign-style). One undo step."""
        from . import vocal_tools

        done = vocal_tools.align_clips(self, list(clip_ids), reference_clip_id, strength)
        if done:
            self.note_message(f"aligned {done} clip(s) to the reference take")
        return done

    def set_align_strength(self, clip_id: str, strength: float) -> bool:
        from . import vocal_tools

        return vocal_tools.set_align_strength(self, clip_id, strength)

    def clear_alignment(self, clip_id: str) -> bool:
        from . import vocal_tools

        return vocal_tools.clear_alignment(self, clip_id)

    def add_double(self, track_id: str, mode: str = "adt", take_id: str = "", clip_ids=None):
        """One click: a double track (ADT, or another take aligned to this one)."""
        from . import vocal_tools

        return vocal_tools.add_double(self, track_id, mode=mode, take_id=take_id, clip_ids=clip_ids)

    def find_breaths(self, clip_id: str) -> list:
        from . import vocal_tools

        return vocal_tools.find_breaths(self, clip_id)

    def set_breath_gain(self, clip_id: str, gain_db: float, keys=None) -> int:
        """Breaths turned down (e.g. -8 dB), removed (-inf: <= -90) or restored (0)."""
        from . import vocal_tools

        return vocal_tools.set_breath_gain(self, clip_id, gain_db, keys)

    def shutdown(self, timeout: float = 60.0) -> None:
        """Stop, let a render in flight finish its step (it may be loading a plug-in:
        tearing that down mid-load crashed), join it, then close the engine."""
        try:
            self.stop()
        finally:
            self.close_render_threads(timeout)
            self.engine.close()
            if self._bridge is not None:
                self._bridge.close()

    def close_render_threads(self, timeout: float = 60.0) -> bool:
        """No more renders; wait for the one running. True if none is left."""
        self._render_closed = True
        thread = self._render_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout)
        thread = self._render_thread
        return thread is None or not thread.is_alive()

    def recover(self, left) -> None:
        """Reopen what a run that crashed had open (core/recovery.Leftover)."""
        from . import recovery

        if left.snapshot is not None:
            session = Session(recovery.load_snapshot(left))
            self._adopt(session)
            session._dirty = True             # still unsaved: Save asks where
            if self.recovery is not None:
                # The copy it came from is deleted below: until the next edit this was the song's only
                # copy anywhere, so a second crash before an edit lost it for good.
                try:
                    self.recovery.snapshot_unsaved(self.project)
                except OSError as exc:
                    self.note_message(f"could not keep a recovery copy: {exc}")
        elif left.song:
            self.open_project(left.song)
        recovery.discard(left)
