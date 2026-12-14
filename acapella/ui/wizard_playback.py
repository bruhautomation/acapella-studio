"""The Arrange wizard's one door to sound: play, stop, seek, loop, solo/mute, take-or-guide.

Everything the wizard plays goes through this adapter, which wraps the app's shared playback model
(``studio.playback``, core/playback.py). If that model changes, only this file follows it.

Solo, mute and the take/guide switch are *listening* choices for the wizard, not edits to the song: they are
set without an undo step and put back as they were when the wizard closes (:meth:`restore`).
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal


class WizardPlayback(QObject):
    #: The playhead (song beats), about 25 times a second while playing, and once after a seek.
    position = Signal(float)
    #: True when it starts playing, False when it stops.
    playing_changed = Signal(bool)

    def __init__(self, studio, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self._was_playing = False
        self._saved: dict[str, tuple[bool, bool, float]] = {}       # track id -> (mute, solo, source_blend)
        # The user's own loop and play mode, put back on close (restore() used to clear both every time).
        pb = self._pb
        self._user_loop = getattr(pb, "loop_range", None) if pb is not None else None
        settings = getattr(getattr(studio, "project", None), "settings", None)
        self._user_mode = getattr(settings, "play_mode", "song")
        self._looped = False                                         # did the wizard change the loop?
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @property
    def _pb(self):
        return getattr(self.studio, "playback", None)

    @property
    def ready(self) -> bool:
        return bool(getattr(self.studio.audio, "ready", False))

    @property
    def playing(self) -> bool:
        pb = self._pb
        return bool(pb.playing) if pb is not None else False

    @property
    def beat(self) -> float:
        return float(self.studio.position_beat)

    # -- transport -------------------------------------------------------------
    def play(self, from_beat: float | None = None) -> bool:
        if not self.ready or self._pb is None:
            return False
        self._pb.play(from_beat)
        return True

    def stop(self) -> None:
        if self._pb is not None:
            self._pb.stop()
        self._tick()

    def toggle(self, from_beat: float | None = None) -> bool:
        if self.playing:
            self.stop()
            return False
        return self.play(from_beat)

    def seek(self, beat: float) -> None:
        if self._pb is not None:
            self._pb.locate(beat)
        else:
            self.studio.seek_beat(beat)
        self.position.emit(self.beat)

    def scrub(self, beat: float) -> None:
        """Drag-scrub: while playing the playhead moves and plays on; while stopped a grain sounds there.
        The scrub belongs to this adapter until :meth:`end_scrub` (always called on release)."""
        pb = self._pb
        if pb is None:
            self.seek(beat)
            return
        if not getattr(self, "_scrubbing", False):
            pb.scrub_begin(self)
            self._scrubbing = True
        pb.scrub_to(beat, owner=self, listen=True)
        self.position.emit(self.beat)

    def end_scrub(self) -> None:
        pb = self._pb
        if pb is not None and getattr(self, "_scrubbing", False):
            pb.scrub_end(self)
        self._scrubbing = False

    def play_audio(self, name: str, audio, sample_rate: int) -> bool:
        """Play a sound of the wizard's own (the range exercise) through the shared model's source, so Stop
        stops it like everything else. Unloaded on shutdown."""
        pb = self._pb
        if pb is None or not self.ready:
            return False
        pb.load_source(name, audio, int(sample_rate))
        pb.play_source(0.0)
        self._source = True
        return True

    def loop(self, start: float, end: float) -> None:
        if self._pb is not None:
            self._looped = True
            self._pb.loop(start, end)

    def clear_loop(self) -> None:
        if self._pb is not None:
            self._looped = True
            self._pb.clear_loop()
            self.studio.set_play_mode("song")

    def audition(self, pitch: int, track_id: str | None = None) -> None:
        pb = self._pb
        if pb is not None and self.ready:
            pb.audition([int(pitch)], track_id=track_id)

    # -- what is heard (restored on close) ------------------------------------------
    def _remember(self, track) -> None:
        if track.id not in self._saved:
            self._saved[track.id] = (bool(track.mute), bool(getattr(track, "solo", False)),
                                     float(getattr(track, "source_blend", 1.0)))

    def set_mute(self, track_id: str, on: bool) -> None:
        t = self.studio.project.track_by_id(track_id)
        if t is not None:
            self._remember(t)
            t.mute = bool(on)
            self.studio.request_render("wizard mute")

    def set_solo(self, track_id: str, on: bool) -> None:
        t = self.studio.project.track_by_id(track_id)
        if t is not None:
            self._remember(t)
            t.solo = bool(on)
            self.studio.request_render("wizard solo")

    def hear(self, track_id: str, source: str) -> None:
        """A/B the melody track: "take" (the recording) or "guide" (its written notes as the guide tone)."""
        t = self.studio.project.track_by_id(track_id)
        if t is not None:
            self._remember(t)
            t.source_blend = 1.0 if source == "take" else 0.0
            self.studio.request_render("wizard source")

    def restore(self) -> None:
        project = self.studio.project
        for tid, (mute, solo, blend) in self._saved.items():
            t = project.track_by_id(tid)
            if t is not None:
                t.mute, t.solo, t.source_blend = mute, solo, blend
        if self._saved:
            self.studio.request_render("wizard closed")
        self._saved.clear()
        pb = self._pb
        if self._looped and pb is not None:
            self._looped = False
            if self._user_loop is not None:
                pb.loop(*self._user_loop)
            else:
                pb.clear_loop()
            self.studio.set_play_mode(self._user_mode)

    def _tick(self) -> None:
        now = self.playing
        if now:
            self.position.emit(self.beat)
        if now != self._was_playing:
            self._was_playing = now
            self.playing_changed.emit(now)

    def shutdown(self) -> None:
        self._timer.stop()
        self.end_scrub()
        if self.playing:
            self.stop()
        if getattr(self, "_source", False) and self._pb is not None:
            self._pb.unload_source()          # the preview never outlives the wizard
            self._source = False
        self.restore()
