"""The song itself: automation, tempo, metre, key, and the order and colour of parts.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

from ..fx import presets
from ..util.ids import new_id
from .model import AUTOMATION_PARAMS, AutomationPoint, PartRole, ROLE_COLORS, ScorePart, Track


class SongMixin:
    # ------------------------------------------------------------------
    # Automation
    # ------------------------------------------------------------------
    @staticmethod
    def _clamp_automation(param: str, value: float) -> float:
        low, high, _neutral = AUTOMATION_PARAMS.get(param, (-1e9, 1e9, 0.0))
        return float(min(max(value, low), high))

    def automation_points(self, track_id, param) -> list:
        track = self.project.track_by_id(track_id)
        if track is None:
            return []
        return list(track.automation.get(param, []))

    def _automation_edit(self, label, track_id, param, fn):
        track = self.project.track_by_id(track_id)
        if track is None or param not in AUTOMATION_PARAMS:
            return None
        self.session.begin(label)
        points = track.automation.setdefault(param, [])
        result = fn(points)
        if result is None or result is False:
            self.session.cancel()
            return result
        points.sort(key=lambda p: p.beat)
        if not points:
            track.automation.pop(param, None)
        self.session.commit("automation")
        self.request_render(label)
        self.emit("automation")
        return result

    def add_automation_point(self, track_id, param, beat, value):
        """Add a point; returns its index in the (beat-sorted) lane."""
        point = AutomationPoint(max(0.0, float(beat)), self._clamp_automation(param, value))

        def run(points):
            points.append(point)
            points.sort(key=lambda p: p.beat)
            return points.index(point)

        return self._automation_edit("automation point", track_id, param, run)

    def move_automation_point(self, track_id, param, index, beat, value):
        def run(points):
            if not (0 <= index < len(points)):
                return None
            point = points[index]
            point.beat = max(0.0, float(beat))
            point.value = self._clamp_automation(param, value)
            points.sort(key=lambda p: p.beat)
            return points.index(point)

        return self._automation_edit("move automation", track_id, param, run)

    def remove_automation_point(self, track_id, param, index) -> bool:
        def run(points):
            if not (0 <= index < len(points)):
                return None
            del points[index]
            return True

        return bool(self._automation_edit("remove automation", track_id, param, run))

    def clear_automation(self, track_id, param) -> bool:
        def run(points):
            if not points:
                return None
            points.clear()
            return True

        return bool(self._automation_edit("clear automation", track_id, param, run))

    def set_automation_view(self, track_id, param: str) -> None:
        track = self.project.track_by_id(track_id)
        if track is None:
            return
        track.automation_view = param if param in AUTOMATION_PARAMS else ""
        self.emit("automation")

    def automation_value_at(self, track_id, param, beat) -> float:
        """The lane's value at a beat, as the renderer will apply it."""
        points = sorted(self.automation_points(track_id, param), key=lambda p: p.beat)
        neutral = AUTOMATION_PARAMS.get(param, (0.0, 0.0, 0.0))[2]
        if not points:
            return neutral
        if beat <= points[0].beat:
            return points[0].value
        for a, b in zip(points, points[1:]):
            if a.beat <= beat <= b.beat:
                span = max(1e-9, b.beat - a.beat)
                return a.value + (b.value - a.value) * (beat - a.beat) / span
        return points[-1].value

    # ------------------------------------------------------------------
    # The song itself: tempo, metre, key
    # ------------------------------------------------------------------
    def _song_edit(self, label, fn, merge: bool = False) -> bool:
        self.session.begin(label, merge=merge)
        if not fn():
            self.session.cancel()
            return False
        self.session.commit("song")
        self.refresh_click()
        self.request_render(label)
        self.emit("project")
        return True

    def set_tempo(self, bpm: float, at_bar: int = 0) -> bool:
        """Set the tempo from a bar onwards (bar 0 = the whole song's start)."""
        from .timebase import TempoEvent

        bpm = float(min(max(bpm, 20.0), 400.0))
        tm = self.project.score.tempo_map

        def run():
            beat = tm.bar_to_beat(max(0, int(at_bar)))
            if abs(tm.bpm_at(beat) - bpm) < 1e-6:
                return False                      # already that tempo there
            events = [e for e in tm.events if abs(e.beat - beat) > 1e-6]
            events.append(TempoEvent(beat, bpm))
            tm.events = sorted(events, key=lambda e: e.beat)
            return True

        # merge: tapping Tap, or scrolling the BPM box, is one gesture and one Ctrl+Z -- each tap
        # and each wheel notch was an undo step of its own.
        return self._song_edit("tempo", run, merge=True)

    def set_time_signature(self, numerator: int, denominator: int, at_bar: int = 0) -> bool:
        from .timebase import TimeSignatureEvent

        numerator = int(min(max(numerator, 1), 32))
        denominator = denominator if denominator in (1, 2, 4, 8, 16, 32) else 4
        tm = self.project.score.tempo_map

        def run():
            current = tm.signature_at_bar(max(0, int(at_bar)))
            if (current.numerator, current.denominator) == (numerator, denominator) \
                    and current.bar == at_bar:
                return False
            signatures = [s for s in tm.signatures if s.bar != at_bar]
            signatures.append(TimeSignatureEvent(max(0, int(at_bar)), numerator, denominator))
            tm.signatures = sorted(signatures, key=lambda s: s.bar)
            return True

        return self._song_edit("time signature", run)

    def set_tempo_map(self, tempos, signatures) -> bool:
        """Replace the whole map: tempos as (bar, bpm), metre as (bar, num, den)."""
        from .timebase import TempoEvent, TimeSignatureEvent

        tm = self.project.score.tempo_map

        def run():
            before = ([(e.beat, e.bpm) for e in tm.events],
                      [(s.bar, s.numerator, s.denominator) for s in tm.signatures])
            new_sigs = sorted(
                (TimeSignatureEvent(max(0, int(bar)), int(num), int(den))
                 for bar, num, den in signatures),
                key=lambda s: s.bar,
            ) or [TimeSignatureEvent(0, 4, 4)]
            if new_sigs[0].bar != 0:
                new_sigs.insert(0, TimeSignatureEvent(0, 4, 4))
            tm.signatures = new_sigs
            new_tempos = sorted(
                (TempoEvent(tm.bar_to_beat(max(0, int(bar))), float(min(max(bpm, 20), 400)))
                 for bar, bpm in tempos),
                key=lambda e: e.beat,
            ) or [TempoEvent(0.0, 120.0)]
            if new_tempos[0].beat > 0:
                new_tempos.insert(0, TempoEvent(0.0, new_tempos[0].bpm))
            tm.events = new_tempos
            after = ([(e.beat, e.bpm) for e in tm.events],
                     [(s.bar, s.numerator, s.denominator) for s in tm.signatures])
            return after != before

        return self._song_edit("tempo map", run)

    def set_key(self, root: int, mode: str) -> bool:
        score = self.project.score

        def run():
            if score.key_root == root % 12 and score.key_mode == mode:
                return False
            score.key_root = root % 12
            score.key_mode = mode
            return True

        return self._song_edit("key", run)

    def set_song_settings(self, *, bar_origin: float | None = None, tempos=None,
                          signatures=None, key: tuple[int, str] | None = None) -> bool:
        """Everything the Song settings dialog can change, as one undo step.

        Pressing OK after changing the tempo, the key and where bar 1 starts was
        three separate steps, so it took three Ctrl+Z presses to get back and the
        first of them only put the key back. Each argument left out is left
        alone. Returns whether anything changed.
        """
        changed = False
        with self.one_undo_step("song settings"):
            if tempos is not None or signatures is not None:
                tm = self.project.score.tempo_map
                changed |= self.set_tempo_map(
                    tempos if tempos is not None
                    else [(tm.beat_to_bar(e.beat)[0], e.bpm) for e in tm.events],
                    signatures if signatures is not None
                    else [(s.bar, s.numerator, s.denominator) for s in tm.signatures],
                )
            if key is not None:
                changed |= self.set_key(int(key[0]), str(key[1]))
            # Last: setting where bar 1 is moves the whole song (tempo changes with it), so the tables'
            # bar numbers above are read against the song as it was when the dialog showed them.
            if bar_origin is not None:
                changed |= self.set_bar_origin(bar_origin)
        return bool(changed)

    def detect_key(self, cached_only: bool = False):
        """The key the recordings are in, or ``None`` if it cannot be told.

        Deliberately does not write it. The score's key decides what every
        untuned part gets corrected towards, so replacing one the singer chose
        deserves to be a separate, visible decision -- callers set it with
        :meth:`set_key`, which is already one undo step and already a no-op when
        the key is unchanged.

        Only material placed in the arrangement votes. ``project.takes`` keeps
        every take ever recorded, rejected ones included, and letting an
        abandoned take choose the key would quietly retune the whole song.
        Muted clips are out for the same reason: they are not the song.

        A take that has never been analysed costs a full pitch-detection pass
        here, so this blocks for a while on a cold project. Pass
        ``cached_only`` to consider only what has already been analysed.
        """
        from ..dsp.key import detect_from_spans

        spans = []
        for clip in self.project.clips:
            if clip.mute:
                continue
            if cached_only:
                key = self.renderer._analysis_key(clip)
                if self.renderer._analysis.get(key) is None:
                    continue
            analysis = self.renderer.analyse(clip)
            # Clip-local notes, clamped to the clip: a note the trim cut through
            # is kept at its full length and must only count for what is heard.
            spans.append((analysis.notes, 0.0, analysis.duration))
        return detect_from_spans(spans)

    # ------------------------------------------------------------------
    # Part order and colour
    # ------------------------------------------------------------------
    def move_track(self, track_id: str, delta: int) -> bool:
        tracks = self.project.tracks
        index = next((i for i, t in enumerate(tracks) if t.id == track_id), -1)
        target = index + delta
        if index < 0 or not (0 <= target < len(tracks)) or delta == 0:
            return False
        self.session.begin("reorder parts")
        tracks.insert(target, tracks.pop(index))
        self.session.commit("tracks")
        self.emit("project")
        return True

    def can_set_track_type(self, track_id: str, kind: str) -> str:
        """"" when the track can become ``kind`` ("singing" | "percussion"), else why not."""
        from .model import track_type

        track = self.project.track_by_id(track_id)
        if track is None or track.kind == "instrument" or kind not in ("singing", "percussion"):
            return "Only vocal tracks are singing or vocal percussion"
        if track_type(track) == kind:
            return ""
        if kind == "singing" and track.kind == "beat" and self.project.pattern_clips_on(track.id):
            return "Its beat patterns only play on a vocal-percussion track: remove them first"
        return ""

    def set_track_type(self, track_id: str, kind: str) -> bool:
        """Make a vocal track a singing track (Notes and Pitch) or a vocal-percussion track (Beat Box and
        Steps). One undo step; a no-op when it already is, or cannot be (see can_set_track_type)."""
        from .model import track_type

        track = self.project.track_by_id(track_id)
        if track is None or self.can_set_track_type(track_id, kind) or track_type(track) == kind:
            return False
        self.session.begin("singing track" if kind == "singing" else "vocal percussion track")
        if kind == "percussion":
            track.role = PartRole.VOCAL_PERCUSSION
            track.guide_enabled = False                # nothing written to sing against
        else:
            if track.kind == "beat":
                track.kind = "voice"
            track.role = PartRole.OTHER
            if self.project.part_for_track(track) is None:
                part = ScorePart(id=new_id("part"), name=track.name, role=PartRole.OTHER, color=track.color)
                self.project.score.parts.append(part)
                track.part_id = part.id
        self.session.commit("tracks")
        self.emit("project")
        return True

    def set_track_color(self, track_id: str, color: str) -> bool:
        track = self.project.track_by_id(track_id)
        if track is None or not color or color == track.color:
            return False
        self.session.begin("part colour")
        track.color = color
        part = self.project.part_for_track(track)
        if part is not None:
            part.color = color
        self.session.commit("tracks")
        self.emit("project")
        return True

    def set_show_takes(self, track_id: str, show: bool) -> None:
        track = self.project.track_by_id(track_id)
        if track is not None and track.show_takes != show:
            track.show_takes = show
            self.emit("clips")

    def add_track(self, name: str = "New Part", role: PartRole = PartRole.OTHER,
                  with_part: bool = True) -> Track:
        """Add a part, with an empty score of its own to write notes into.

        A track without a part cannot be sung against or tuned to anything, so
        one is created by default -- write the notes in the Notes tab, then arm
        the track and record over them.
        """
        self.session.begin("add part")
        colour = ROLE_COLORS.get(role, "#8B5CFF")
        track = Track(
            id=new_id("trk"), name=name, role=role,
            color=colour, fx=presets.for_role(role),
        )
        if with_part:
            part = ScorePart(id=new_id("part"), name=name, role=role, color=colour)
            self.project.score.parts.append(part)
            track.part_id = part.id
        choir = next((b for b in self.project.buses if b.name == "Choir"), None)
        if choir is not None and role not in (PartRole.LEAD, PartRole.VOCAL_PERCUSSION):
            track.output = choir.id
        self.project.tracks.append(track)
        self.session.commit("tracks")
        self.emit("project")
        return track
