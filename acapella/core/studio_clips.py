"""Clips: moving, splitting, comping, levelling, and separating notes.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path

import numpy as np
import soundfile as sf

from . import clip_edit, sections
from ..audio.engine import EngineError, TransportState
from ..util.ids import new_id
from .model import Clip, FxChain, PartRole, Take, Track, TrackGroup, WorkStatus
from .studio_common import _clip_cache_state, _safe


class ClipsMixin:
    # ------------------------------------------------------------------
    # Clips
    # ------------------------------------------------------------------
    def _clip_edit(self, label, fn):
        """Run one clip edit as one undo step, and only if it changed something."""
        self.session.begin(label)
        before = {c.id: _clip_cache_state(c) for c in self.project.clips}
        result = fn()
        if not result:
            self.session.cancel()
            return result
        sections.reassign_clips(self.project)
        self.session.commit("clips")
        # Drop what this edit superseded. Every other edit path calls
        # invalidate_clip; move, trim, split, duplicate and fades did not, so
        # each drag of a clip's end left its previous processed audio in the
        # renderer for the rest of the session -- 21 copies of one clip after
        # twenty ordinary edits, which at 192 kHz is 46 MB each.
        after = {c.id: _clip_cache_state(c) for c in self.project.clips}
        for clip_id, state in before.items():
            if after.get(clip_id) != state:
                self.renderer.invalidate(clip_id)
        self.request_render(label)
        self.emit("clips")
        return result

    # ------------------------------------------------------------------
    # Audio files in
    # ------------------------------------------------------------------
    AUDIO_SUFFIXES = (".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3")

    def import_audio(self, track_id: str, paths, start_beat: float = 0.0) -> list[str]:
        """Put audio files on a track, one clip each, end to end from ``start_beat``: what dragging
        WAVs from Explorer onto a lane, or Tracks > Import audio files..., does. The files are copied
        into the song's audio folder (the song must have one). One undo step. Returns the clip ids."""
        from .from_recording import _add_audio

        track = self.project.track_by_id(track_id)
        if track is None:
            raise ValueError("no such track")
        files = [p for p in map(Path, paths) if p.suffix.lower() in self.AUDIO_SUFFIXES and p.is_file()]
        if not files:
            return []
        before = {c.id for c in self.project.clips}
        tempo = self.project.score.tempo_map

        def run():
            beat = max(0.0, float(start_beat))
            for path in files:
                _add_audio(self, track, path, path.stem, start_beat=beat)
                # A take of the singer's own, like a recorded one: Arrange my melody and the AI voice
                # dialogs leave out "Import from a recording" takes (separated singers), and so left
                # this one out too.
                self.project.takes[-1].input_name = f"Imported file {path.name}"
                seconds = sf.info(str(path)).duration
                beat = tempo.time_to_beat(tempo.beat_to_time(beat) + seconds)
            return True

        self._clip_edit("import audio", run)
        return [c.id for c in self.project.clips if c.id not in before]

    # ------------------------------------------------------------------
    # Levelling
    # ------------------------------------------------------------------
    #: How far the macro will move any one note, in dB. Evening out a phrase is
    #: not the same as flattening it, and a note that needs more than this is
    #: usually a different problem.
    MAX_LEVEL_DB = 12.0

    #: How far a de-ess will pull one consonant down, in dB.
    MAX_DEESS_DB = 12.0

    #: How loud a sibilant may be, as a share of the singing around it, before
    #: it counts as harsh. An "s" is broadband noise, so even a piercing one
    #: measures *below* a sung vowel -- requiring it to be louder outright
    #: (a ratio of 1.0) means the de-esser never fires at all. Measured on sung
    #: material: a piercing "s" sits near 0.97 of the median note, a comfortable
    #: one near 0.54.
    SIBILANT_TARGET_RATIO = 0.7

    def de_ess(self, clip_id, keys=None, strength: float = 1.0) -> int:
        """Take the edge off the "s" sounds. Returns how many were moved.

        Only ever reduces -- a de-esser that can push a consonant up is a bug
        waiting to be reported -- and each sibilant is measured against how
        loud the singing around it is, so a quietly recorded take is not
        de-essed merely for being bright.
        """
        from ..dsp.analysis import note_level, span_level
        from ..dsp.correct import sibilant_key_for

        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return 0
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength <= 0.0:
            return 0

        analysis = self.renderer.analyse(clip)
        spans = list(getattr(analysis, "sibilants", []))
        if not spans:
            return 0
        sung = [note_level(analysis, note) for note in analysis.notes]
        sung = [value for value in sung if value > 1e-6]
        if not sung:
            return 0                       # nothing to measure the "s" against
        target = float(np.median(sung)) * self.SIBILANT_TARGET_RATIO

        wanted = set(keys) if keys else None
        self.session.begin("de-ess")
        changed = 0
        for start, end in spans:
            key = sibilant_key_for(analysis, start)
            if wanted is not None and key not in wanted:
                continue
            level = span_level(analysis, start, end)
            if level <= target or level <= 1e-9:
                continue                   # not standing out; leave it be
            gain = 20.0 * float(np.log10(target / level)) * strength
            gain = max(gain, -self.MAX_DEESS_DB)
            edit = clip.note_edit(key)
            if abs(gain - edit.gain_db) < 0.05:
                continue
            edit.gain_db = round(gain, 2)
            changed += 1

        clip.prune_note_edits()
        if not changed:
            self.session.cancel()
            return 0
        self.session.commit("de-ess")
        self.invalidate_clip(clip.id)
        self.emit("clips")
        return changed

    def harmonize_to_new_tracks(self, track_id: str, start_beat=None, end_beat=None, text: str = "",
                                choice: int = 0) -> list[str]:
        """Harmonies for a part, as new vocal tracks: the Co-writer's Harmonize (the same theory and
        styles), written to new tracks in one undo step. Returns the new tracks' ids ([] when nothing
        could be written).

        It harmonizes the part's written notes between ``start_beat`` and ``end_beat`` (default: the
        section at the playhead). ``text`` steers it like the Co-writer's wish box ("barbershop, darker");
        ``choice`` picks among its ideas (0 = its best). Harmonies are never added inside a take: a
        recording is one voice, and each harmony is a part of its own to sing, tune and mix.
        """
        from ..compose import coassist as CA

        project = self.project
        track = project.track_by_id(track_id)
        part = project.part_for_track(track) if track is not None else None
        if part is None or not part.notes:
            return []
        note_ids = None
        if start_beat is not None and end_beat is not None:
            note_ids = {n.id for n in part.notes
                        if float(start_beat) - 1e-6 <= n.start_beat < float(end_beat) - 1e-6}
            if not note_ids:
                return []
        playhead = float(start_beat) if start_beat is not None else float(self.position_beat)
        try:
            request = CA.request_for(project, part.id, "harmonize", note_ids=note_ids, playhead=playhead,
                                     text=text or "")
            ideas = CA.suggest(project, request)
        except CA.CoassistError:
            return []
        if not ideas:
            return []
        idea = ideas[max(0, min(int(choice), len(ideas) - 1))]
        return CA.apply(self, idea, "new")

    def clear_harmonies(self, clip_id, keys=None) -> int:
        """Take the extra voices off again. Returns how many notes lost one."""
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return 0
        wanted = set(keys) if keys else None

        self.session.begin("clear harmony")
        changed = 0
        for key, edit in list(clip.note_edits.items()):
            if wanted is not None and key not in wanted:
                continue
            if not edit.harmonies:
                continue
            edit.harmonies = []
            changed += 1

        clip.prune_note_edits()
        if not changed:
            self.session.cancel()
            return 0
        self.session.commit("clear harmony")
        self.invalidate_clip(clip.id)
        self.emit("clips")
        return changed

    def level_notes(self, clip_id, keys=None, strength: float = 1.0) -> int:
        """Even out how loud a clip's notes are. Returns how many moved.

        Each note is aimed at the median of the notes being levelled -- the
        median rather than the mean, so one shouted or swallowed note does not
        drag the whole phrase after it. ``strength`` is how far to go: 1 puts
        every note on the target, 0.5 halves the differences.
        """
        from ..dsp.analysis import note_level
        from ..dsp.correct import note_key_for

        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return 0
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength <= 0.0:
            return 0

        analysis = self.renderer.analyse(clip)
        wanted = set(keys) if keys else None
        measured: dict[str, float] = {}
        for note in analysis.notes:
            key = note_key_for(analysis, note)
            if wanted is not None and key not in wanted:
                continue
            level = note_level(analysis, note)
            if level > 1e-6:
                measured[key] = level
        if len(measured) < 2:
            return 0                       # nothing to be even with

        target = float(np.median(list(measured.values())))
        if target <= 1e-9:
            return 0

        self.session.begin("level notes")
        changed = 0
        for key, level in measured.items():
            gain = 20.0 * float(np.log10(target / level)) * strength
            gain = float(np.clip(gain, -self.MAX_LEVEL_DB, self.MAX_LEVEL_DB))
            edit = clip.note_edit(key)
            if abs(gain - edit.gain_db) < 0.05:
                continue
            edit.gain_db = round(gain, 2)
            changed += 1

        if not changed:
            self.session.cancel()
            clip.prune_note_edits()
            return 0
        clip.prune_note_edits()
        self.session.commit("level notes")
        self.invalidate_clip(clip.id)
        self.emit("clips")
        return changed

    # ------------------------------------------------------------------
    # Note separation
    # ------------------------------------------------------------------
    def _separation_edit(self, label, take_id, apply):
        """One change to where a take's notes begin.

        Nothing has to be cleared for *correctness*: the analysis key is built
        from the take's separations, and every clip's key from that, so both miss
        on their own the moment this commits. But a miss is not an eviction --
        the entry the new key supersedes can never be asked for again, and ten
        note-boundary edits used to leave ten copies of the clip's audio and two
        stale analyses each behind them.
        """
        take = self.project.take_by_id(take_id)
        if take is None:
            return False
        self.session.begin(label)
        if not apply(take):
            self.session.cancel()
            return False
        self.session.commit("separations")
        for clip in self.project.clips:
            if clip.take_id == take_id:
                self.renderer.invalidate(clip.id)
        self.request_render(label)
        self.emit("clips")
        return True

    @staticmethod
    def _near(points, seconds, tolerance):
        return next(
            (p for p in points if abs(p - seconds) <= tolerance), None
        )

    def split_note(self, take_id, seconds, tolerance=None) -> bool:
        """Start a new note at ``seconds`` into the take."""
        from ..dsp.analysis import SEPARATION_TOLERANCE

        tolerance = SEPARATION_TOLERANCE if tolerance is None else tolerance
        seconds = float(seconds)

        def apply(take):
            if seconds <= 0 or self._near(take.note_splits, seconds, tolerance) is not None:
                return False
            # A split here overrides a join that dissolved this same boundary.
            stale = self._near(take.note_joins, seconds, tolerance)
            if stale is not None:
                take.note_joins.remove(stale)
            take.note_splits.append(seconds)
            take.note_splits.sort()
            return True

        return self._separation_edit("split note", take_id, apply)

    def join_notes(self, take_id, seconds, tolerance=None) -> bool:
        """Dissolve the note boundary at ``seconds`` into the take."""
        from ..dsp.analysis import SEPARATION_TOLERANCE

        tolerance = SEPARATION_TOLERANCE if tolerance is None else tolerance
        seconds = float(seconds)

        def apply(take):
            # Undoing a split the user made themselves is the same gesture.
            mine = self._near(take.note_splits, seconds, tolerance)
            if mine is not None:
                take.note_splits.remove(mine)
                return True
            if self._near(take.note_joins, seconds, tolerance) is not None:
                return False
            take.note_joins.append(seconds)
            take.note_joins.sort()
            return True

        return self._separation_edit("join notes", take_id, apply)

    def clear_note_separations(self, take_id) -> bool:
        def apply(take):
            if not take.has_separations():
                return False
            take.note_splits.clear()
            take.note_joins.clear()
            return True

        return self._separation_edit("reset separations", take_id, apply)

    def move_clips(self, clip_ids, delta_beats, to_track_id=None):
        if to_track_id and self.project.track_by_id(to_track_id) is None:
            to_track_id = None
        if abs(delta_beats) < 1e-9 and not to_track_id:
            return []
        def run():
            moved = clip_edit.move(self.project, list(clip_ids), float(delta_beats), to_track_id)
            if moved and getattr(self.project.settings, "auto_crossfade", True):
                ids = [getattr(c, "id", c) for c in moved] if isinstance(moved, list) else list(clip_ids)
                clip_edit.auto_crossfade(self.project, ids)
            return moved

        return self._clip_edit("move clips", run) or []

    def set_fade_shapes(self, clip_ids, in_shape: str | None = None, out_shape: str | None = None) -> int:
        """Fade curves for the selection (clip_edit.FADE_SHAPES), one undo step."""
        for shape in (in_shape, out_shape):
            if shape is not None and shape not in clip_edit.FADE_SHAPES:
                raise ValueError(f"unknown fade shape {shape!r}")

        def run():
            n = 0
            for clip in (self.project.clip_by_id(i) for i in dict.fromkeys(clip_ids)):
                if clip is None:
                    continue
                if in_shape is not None and clip.fade_in_shape != in_shape:
                    clip.fade_in_shape = in_shape
                    n += 1
                if out_shape is not None and clip.fade_out_shape != out_shape:
                    clip.fade_out_shape = out_shape
                    n += 1
            return n

        return int(self._clip_edit("fade shape", run) or 0)

    def trim_clip(self, clip_id, edge, beat) -> bool:
        return bool(self._clip_edit(
            "trim clip", lambda: clip_edit.trim(self.project, clip_id, edge, float(beat))
        ))

    def split_clip(self, clip_id, beat):
        return self._clip_edit(
            "split clip", lambda: clip_edit.split(self.project, clip_id, float(beat))
        )

    # -- audio follows tempo (core/warp.py) ------------------------------------
    def set_follow_tempo(self, clip_ids, on: bool) -> int:
        """Pin clips to beats (they stretch with the tempo, pitch kept) or back to
        seconds. Each stays exactly where it sounds now. Returns how many changed."""
        from . import warp

        def run():
            done = 0
            for clip in [c for c in self.project.clips if c.id in set(clip_ids)]:
                if warp.warped(clip) != bool(on):
                    warp.follow(self.project, clip, bool(on))
                    done += 1
            return done

        return int(self._clip_edit("follow tempo" if on else "stop following tempo", run) or 0)

    def add_warp_marker(self, clip_id: str, beat: float) -> bool:
        """A warp marker on the audio now at song ``beat`` (the clip follows tempo
        from then on). Nothing moves until the marker is dragged."""
        from . import warp

        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return False

        def run():
            if not warp.warped(clip):
                warp.follow(self.project, clip, True)
            return bool(warp.add_marker(clip, warp.take_seconds_at(clip, float(beat)),
                                        clip_edit.take_length(self.project, clip)))

        return bool(self._clip_edit("add warp marker", run))

    def move_warp_marker(self, clip_id: str, index: int, beat: float) -> bool:
        """Drag a warp marker: the audio at it now lands on song ``beat``."""
        from . import warp

        clip = self.project.clip_by_id(clip_id)
        if clip is None or not warp.warped(clip):
            return False
        return bool(self._clip_edit("move warp marker",
                                    lambda: warp.move_marker(clip, int(index), float(beat))))

    def remove_warp_marker(self, clip_id: str, index: int) -> bool:
        from . import warp

        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return False
        return bool(self._clip_edit("remove warp marker", lambda: warp.remove_marker(clip, int(index))))

    def clear_warp_markers(self, clip_id: str) -> bool:
        """Every marker goes; the clip still follows tempo at the speed it was recorded."""
        clip = self.project.clip_by_id(clip_id)
        if clip is None or not clip.warp_markers:
            return False

        def run():
            clip.warp_markers = []
            return True

        return bool(self._clip_edit("remove warp markers", run))

    def auto_warp_markers(self, clip_id: str) -> int:
        """A warp marker on every detected onset in the clip (each where it is now)."""
        from ..dsp import analysis as an
        from . import warp

        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return 0
        audio, sr = self.renderer.take_audio(clip.take_id)
        if audio.size == 0:
            return 0
        onsets = an.detect_onsets(audio, sr)
        end = clip_edit.source_end(self.project, clip)

        inside = [t for t in onsets
                  if clip.source_start + warp.MIN_MARKER_GAP < t < end - warp.MIN_MARKER_GAP]
        if not inside:
            return 0                        # nothing to pin: leave Follow tempo as it is

        def run():
            if not warp.warped(clip):
                warp.follow(self.project, clip, True)
            return warp.markers_on_onsets(clip, onsets, end, clip_edit.take_length(self.project, clip))

        return int(self._clip_edit("warp markers on onsets", run) or 0)

    def split_at(self, beat, clip_ids=None, track_id=None) -> list:
        """Split every chosen clip that the playhead is inside.

        With no clips given this splits whatever is under ``beat`` on one part,
        or on every part -- the "S at the playhead" gesture.
        """
        project = self.project
        if clip_ids:
            candidates = [c for c in project.clips if c.id in set(clip_ids)]
        elif track_id:
            candidates = project.clips_on(track_id)
        else:
            candidates = list(project.clips)
        targets = [
            c.id for c in candidates
            if not c.mute and c.start_beat < beat < project.clip_end_beat(c)
        ]

        def run():
            made = []
            for clip_id in targets:
                right = clip_edit.split(project, clip_id, float(beat))
                if right is not None:
                    made.append(right)
            return made

        return self._clip_edit("split", run) or []

    def duplicate_clips(self, clip_ids, at_beat=None, to_track_id=None) -> list:
        """Copy clips, optionally onto another part -- one undo step either way.

        Ctrl-dragging a clip onto another part was duplicate *then* move, so one
        Ctrl+Z left the copy behind on the part it came from: a state the gesture
        cannot produce, and a silent duplicate for anyone who stopped there.
        """
        if to_track_id and self.project.track_by_id(to_track_id) is None:
            to_track_id = None

        def run():
            copies = clip_edit.duplicate(self.project, list(clip_ids), at_beat)
            for twin in copies if to_track_id else ():
                twin.track_id = to_track_id
            return copies

        return self._clip_edit("duplicate clips", run) or []

    # -- the clip clipboard (Ctrl+C / Ctrl+X / Ctrl+V in the arrangement) ----------
    def copy_clips(self, clip_ids) -> int:
        """Put copies of these clips on the clip clipboard. Returns how many.

        A snapshot, as in every DAW: editing or deleting the originals afterwards does
        not change what Ctrl+V puts down. Only the clip (a window onto its take, with
        its gain, fades, tuning and note edits) is copied; the audio file on disk is
        shared, exactly as Duplicate and Split share it.
        """
        wanted = set(clip_ids)
        chosen = sorted((c for c in self.project.clips if c.id in wanted), key=lambda c: c.start_beat)
        if not chosen:
            return 0
        self._clip_clipboard = [copy.deepcopy(c) for c in chosen]
        return len(chosen)

    def cut_clips(self, clip_ids) -> int:
        """Copy, then delete -- the delete is the one undo step (the clipboard is not undone)."""
        count = self.copy_clips(clip_ids)
        if count:
            self.delete_clips([c.id for c in self._clip_clipboard])
        return count

    def has_clip_clipboard(self) -> bool:
        return bool(self._pasteable())

    def _pasteable(self) -> list:
        # Only clips whose take is in this song: after opening another song the
        # clipboard's takes (and their audio files) are not here to play.
        return [c for c in getattr(self, "_clip_clipboard", None) or []
                if not c.take_id or self.project.take_by_id(c.take_id) is not None]

    def paste_clips(self, at_beat: float, track_id: str | None = None) -> list:
        """Put the clipboard down with its first clip at ``at_beat``, as one undo step.

        Clips copied from one track go onto ``track_id`` (the selected track) when one is
        given, else back onto their own track; clips copied from several tracks each go
        back onto their own track, keeping their places relative to each other. Overlaps
        are handled as a move handles them: a short overlap with a neighbour becomes a
        crossfade (when Auto-crossfade is on), a longer one plays both. Pasted clips are
        never muted (a muted clip pasted over audio would not even be drawn), and they
        come last in the list, so they are drawn on top. Returns the new clips.
        """
        source = self._pasteable()
        if not source:
            return []
        project = self.project
        tracks = {c.track_id for c in source}
        target = track_id if track_id and project.track_by_id(track_id) is not None else None
        fallback = target or (project.tracks[0].id if project.tracks else "")
        first = min(c.start_beat for c in source)
        at = max(0.0, float(at_beat))

        def run():
            copies = []
            for clip in source:
                twin = copy.deepcopy(clip)
                twin.id = new_id("clip")
                twin.mute = False
                twin.start_beat = at + (clip.start_beat - first)
                if len(tracks) == 1 and target:
                    twin.track_id = target
                elif project.track_by_id(twin.track_id) is None:
                    twin.track_id = fallback
                if not twin.track_id:
                    continue
                project.clips.append(twin)
                copies.append(twin)
            if copies and getattr(project.settings, "auto_crossfade", True):
                clip_edit.auto_crossfade(project, [c.id for c in copies])
            return copies

        return self._clip_edit("paste clips", run) or []

    def delete_clips(self, clip_ids) -> int:
        ids = list(clip_ids)
        count = self._clip_edit(
            "delete clips", lambda: clip_edit.delete(self.project, ids)
        )
        for clip_id in ids:
            self.renderer.invalidate(clip_id)
        return int(count or 0)

    def set_clip_fades(self, clip_id, fade_in=None, fade_out=None) -> bool:
        return bool(self.set_clips_fades([clip_id], fade_in, fade_out))

    def set_clips_fades(self, clip_ids, fade_in=None, fade_out=None) -> int:
        """Put the same fades on several clips, as one undo step.

        Mirrors :meth:`set_clips_mute`. The Fades submenu applies to the whole
        selection, and one call per clip made one menu choice into N undo steps
        whose intermediate states -- three of five clips faded -- are mixtures
        nobody asked for. Returns how many clips actually changed; a fade the
        clip already has, or one the clip's length clamps away, counts as none.
        """
        wanted = [
            clip for clip in (self.project.clip_by_id(i) for i in dict.fromkeys(clip_ids))
            if clip is not None and not (
                (fade_in is None or abs(fade_in - clip.fade_in) < 1e-6)
                and (fade_out is None or abs(fade_out - clip.fade_out) < 1e-6)
            )
        ]
        if not wanted:
            return 0          # before begin(), so a menu choice that asks for
                              # the fades already on the clips costs no snapshot

        def run():
            changed = 0
            for clip in wanted:
                before = (clip.fade_in, clip.fade_out)
                clip_edit.set_fades(self.project, clip.id, fade_in, fade_out)
                if (clip.fade_in, clip.fade_out) != before:
                    changed += 1
            return changed

        return int(self._clip_edit("clip fades", run) or 0)

    def set_clips_mute(self, clip_ids, mute: bool) -> int:
        def run():
            changed = 0
            for clip in self.project.clips:
                if clip.id in set(clip_ids) and clip.mute != mute:
                    clip.mute = mute
                    changed += 1
            return changed

        return int(self._clip_edit("mute clips", run) or 0)

    # -- Practice mode: live sung pitch against the track's notes ---------------------
    #: The live listening session (Practice, or a recording), or None:
    #: {"session", "tracker", "chunks", "track_id", "practice": bool}.
    _listening = None
    #: The newest reading (core.practice.Reading) while listening.
    practice_reading = None
    #: After a pass: {"score", "summary", "weak_spots", "track_id", "kind"}.
    practice_result = None

    #: Practice mode is on: a mode, not a playback state. Inside it every pass of
    #: playback is listened to and scored; Stop ends the pass, not the mode.
    practice_mode = False

    @property
    def practicing(self) -> bool:
        """A practice pass is running (playing and listening)."""
        return bool(self._listening and self._listening.get("practice"))

    @property
    def listening(self) -> bool:
        return self._listening is not None

    def practice_track(self):
        """The vocal track Practice listens for: the armed one, else the selected one."""
        from .model import track_type

        singing = [t for t in self.project.tracks if track_type(t) == "singing"]   # never a beatbox track
        armed = [t for t in singing if t.armed]
        if armed:
            return armed[0]
        selected = self.project.track_by_id(getattr(self, "selected_track_id", "") or "")
        return selected if selected is not None and track_type(selected) == "singing" else None

    def practice_targets(self, track) -> list[tuple[float, float, int]]:
        part = self.project.part_for_track(track) if track is not None else None
        return [(n.start_beat, n.end_beat, int(n.pitch)) for n in (part.notes if part else [])]

    def _start_listening(self, track, practice: bool) -> bool:
        from ..dsp.live_pitch import LivePitch
        from .practice import PracticeSession

        if track is None:
            return False
        chunks: list = []
        from .practice import LEVELS

        level = getattr(self.project.settings, "practice_level", "normal")
        tolerance = next((cents for key, _label, cents in LEVELS if key == level), None)
        spb = 60.0 / max(1e-6, self.project.score.tempo_map.bpm_at(self.position_beat))             if hasattr(self.project.score.tempo_map, "bpm_at") else             self.project.score.tempo_map.beat_to_time(1.0) - self.project.score.tempo_map.beat_to_time(0.0)
        self._listening = {
            "session": PracticeSession(self.practice_targets(track), seconds_per_beat=spb, tolerance=tolerance),
            "tracker": LivePitch(int(self.engine.sample_rate)),
            "chunks": chunks, "track_id": track.id, "practice": practice,
        }
        self.practice_reading = None
        self.practice_result = None
        try:
            self.engine.tap_frame = None             # nothing heard yet in this pass
        except Exception:  # noqa: BLE001 - an engine without the attribute
            pass
        self.engine.input_tap = chunks
        return True

    def _stop_listening(self, kind: str) -> dict | None:
        state = self._listening
        if state is None:
            return None
        self.practice_tick()
        self._listening = None
        try:
            self.engine.input_tap = None
        except Exception:  # noqa: BLE001 - the engine may already be gone
            pass
        session = state["session"]
        result = {
            "score": session.score(), "summary": session.summary(),
            "weak_spots": session.weak_spots(5), "track_id": state["track_id"], "kind": kind,
        }
        self.practice_result = result
        self.emit("practice")
        return result

    def start_practice(self, loop: bool = False) -> bool:
        """Practice on, and a first pass: play from the playhead (or loop the section)
        and listen to the microphone -- nothing is recorded. The live pitch shows
        against the track's notes; Stop ends the pass with a score and the weak
        spots, and Practice stays on for another go (exit_practice turns it off)."""
        if self._recording_context is not None or self._listening is not None:
            return False
        if not self.audio.ready:
            raise EngineError("audio is not running -- open Audio Settings first")
        track = self.practice_track()
        if track is None:
            raise EngineError("arm (or select) a vocal track to practise")
        self.practice_mode = True
        self._start_listening(track, practice=True)
        section = self.project.section_at(self.position_beat)
        if loop and section is not None:
            self.play_section(section, loop=True)
        else:
            self.play()
        self.emit("practice")
        return True

    def stop_practice(self) -> dict | None:
        """End the pass (playback stops, the pass is scored); Practice stays on."""
        if not self.practicing:
            return None
        self.engine.stop()
        self.emit("transport")
        return self._stop_listening("practice")

    def exit_practice(self) -> None:
        """Practice off: the pass (if any) ends, and the editor is left as it was."""
        if self.practicing:
            self.stop_practice()
        self.practice_mode = False
        self.practice_result = None
        self.practice_reading = None
        self.emit("practice")

    def _service_practice(self) -> None:
        """Inside Practice mode, every pass of playback is a practice pass: Play
        (Space) starts listening, and the transport stopping -- Stop, Space, the
        song's end -- ends and scores the pass."""
        if not self.practice_mode or self._recording_context is not None:
            return
        playing = self.engine.state is not TransportState.STOPPED
        if playing and self._listening is None:
            track = self.practice_track()
            if track is not None:
                self._start_listening(track, practice=True)
                self.emit("practice")
        elif not playing and self.practicing:
            self._stop_listening("practice")

    def practice_tick(self):
        """Turn the microphone audio that has arrived into a reading. Called often
        (the practice view runs it every ~15 ms); cheap when nothing is new."""
        state = self._listening
        if state is None:
            return None
        chunks = state["chunks"]
        if not chunks:
            return self.practice_reading
        taken = len(chunks)
        tracker = state["tracker"]
        for chunk in chunks[:taken]:
            tracker.feed(chunk)
        del chunks[:taken]
        midi, confidence = tracker.current()
        self.practice_reading = state["session"].feed(self.sung_beat(tracker.window), midi, confidence)
        return self.practice_reading

    def sung_beat(self, window: int = 0) -> float:
        """The song beat the singer was singing along to in the newest microphone audio.

        The playhead *now* is the wrong time to pin a live pitch to -- that drew the trace
        late, to the right of the notes, by everything below (~50-120 ms, a sixteenth at
        96 BPM), and the scoring then matched the singing against the wrong part of a note:

        * the newest tapped sample lines up with ``engine.tap_frame``, not the playhead the
          GUI reads up to a tick later;
        * it was sung to music played ``effective_latency_samples`` earlier -- the same
          round trip a recorded take is trimmed by, so the trace and a take of the same
          singing land in the same place;
        * YIN's pitch is the pitch of its whole window, so it is dated at the window's middle.
        """
        frame = getattr(self.engine, "tap_frame", None)
        if frame is None:
            frame = self.engine.position
        try:
            latency = int(self.effective_latency_samples)
        except Exception:  # noqa: BLE001 - no audio settings yet
            latency = 0
        sung = int(frame) - max(0, latency) - int(window) // 2
        engine = self.engine
        start, end = int(getattr(engine, "loop_start", 0)), int(getattr(engine, "loop_end", 0))
        if getattr(engine, "loop_enabled", False) and end > start and start <= int(frame) < end and sung < start:
            sung += end - start                       # just after the loop came round: the end of the last pass
        return self.frame_to_beat(sung)

    # -- editing gaps: slip, audio quantize, freeze/bounce, reverse, groups ----------
    def slip_clip(self, clip_id: str, delta_seconds: float) -> bool:
        """Alt-drag a clip's body: the audio slides inside it, the clip stays put."""
        return bool(self._clip_edit("slip", lambda: clip_edit.slip(self.project, clip_id, delta_seconds)))

    def quantize_clips(self, clip_ids=None, track_id: str = "", strength: float = 0.7,
                       mode: str | None = None, division: int | None = None,
                       enabled: bool = True) -> int:
        """Audio quantize: pull the sung onsets of these clips (or every audible clip
        on ``track_id``) towards the written notes, or a grid -- the timing half of
        tuning, as one command. ``strength`` 0..1. One undo step; returns how many."""
        from .model import QuantizeMode

        ids = set(clip_ids or [])
        clips = [c for c in self.project.clips
                 if (c.id in ids) or (track_id and c.track_id == track_id and not c.mute)]
        if not clips:
            return 0
        if mode is not None:
            mode = QuantizeMode(mode)       # an unknown one fails here, before the edit is open
        self.session.begin("quantize clips")
        for clip in clips:
            q = clip.quantize
            q.enabled = bool(enabled)
            q.strength = max(0.0, min(1.0, float(strength)))
            if mode is not None:
                q.mode = mode
            if division is not None:
                q.grid_division = int(division)
        self.session.commit("quantize")
        for clip in clips:
            self.invalidate_clip(clip.id)
        self.request_render("quantize clips")
        self.emit("clips")
        return len(clips)

    def _render_owner(self, owner_id: str) -> tuple[np.ndarray | None, str]:
        """A track's audio after its effects (pre-fader), or a bus's whole output."""
        track = self.project.track_by_id(owner_id)
        if track is not None:
            audio = self.renderer.render_track_full(track)
            return (None if audio is None else np.asarray(audio, dtype=np.float32)), track.name
        bus = self.project.bus_by_id(owner_id)
        if bus is not None:
            from ..dsp.render import RenderRequest

            result = self.renderer.render(RenderRequest(for_export=True))
            # By the bus's id: a second "Reverb return", or a part named like the bus, has its stem
            # under "Name (2)", and looking it up by name bounced the other one's sound.
            stem = next((name for name, owner in result.stem_owners.items() if owner == bus.id), None)
            return (np.asarray(result.stems[stem], dtype=np.float32) if stem is not None else None), bus.name
        return None, ""

    def _write_bounce(self, name: str, audio: np.ndarray) -> str:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = self._unique_audio_name(f"{_safe(name)}-bounce-{stamp}")
        data = audio if audio.ndim == 2 else audio[:, None]
        sf.write(str(self.session.audio_dir / filename), data, int(self.renderer.sample_rate), subtype="FLOAT")
        return filename

    def freeze_track(self, track_id: str) -> bool:
        """Freeze: render the track (its instrument and effects) to audio and play
        that instead, so a heavy VST3 costs nothing until you unfreeze. One undo step."""
        track = self.project.track_by_id(track_id)
        if track is None or track.frozen_file or self.session.folder is None:
            return False
        audio, name = self._render_owner(track_id)
        if audio is None or not np.any(audio):
            self.note_message(f"{track.name} makes no sound yet, so there is nothing to freeze")
            return False
        filename = self._write_bounce(name, audio)
        self.session.begin("freeze track")
        track.frozen_file = filename
        self.session.commit("tracks")
        self.note_message(f"{track.name} frozen: its instrument and effects are off until you unfreeze it")
        self.request_render("freeze")
        self.emit("project")
        return True

    def unfreeze_track(self, track_id: str) -> bool:
        track = self.project.track_by_id(track_id)
        if track is None or not track.frozen_file:
            return False
        self.session.begin("unfreeze track")
        track.frozen_file = ""
        self.session.commit("tracks")
        self.request_render("unfreeze")
        self.emit("project")
        return True

    def bounce_to_track(self, owner_id: str):
        """Bounce in place: render a track or bus to a new audio track, and mute the
        original (kept, to go back to). One undo step; returns the new track.
        Takes are mono, so the bounce is too -- Freeze keeps stereo."""
        audio, name = self._render_owner(owner_id)
        if audio is None or self.session.folder is None or not np.any(audio):
            return None
        # The render runs a few seconds past the song for effect tails: keep the tail, not the
        # silence after it, which made the song four seconds longer with every bounce.
        loud = np.flatnonzero(np.max(np.abs(audio.reshape(len(audio), -1)), axis=1) > 1e-6)
        audio = audio[: int(loud[-1]) + 1 + int(0.05 * self.renderer.sample_rate)]
        filename = self._write_bounce(name, audio)
        sr = int(self.renderer.sample_rate)
        self.session.begin("bounce in place")
        track = Track(id=new_id("trk"), name=f"{name} (bounced)", role=PartRole.OTHER,
                      color="#9aa4b5", fx=FxChain())
        original_track = self.project.track_by_id(owner_id)
        original_bus = self.project.bus_by_id(owner_id)
        if original_track is not None:
            import copy

            track.gain_db, track.pan, track.output = original_track.gain_db, original_track.pan, original_track.output
            # The bounce is the part after its effects and before its fader, so everything after
            # that point comes along: its sends (a muted original sends nothing, so the reverb and
            # echo it fed went silent) and the volume, pan and send automation drawn on it.
            track.sends = copy.deepcopy(original_track.sends)
            track.automation = {key: copy.deepcopy(points) for key, points in (original_track.automation or {}).items()
                                if key in ("volume", "pan") or key.startswith("send:")}
            original_track.mute = True
            index = self.project.tracks.index(original_track) + 1
        else:
            track.output = original_bus.output if original_bus is not None else "master"
            # A bus is stereo and a take is mono: its centred pan is 3 dB down on the bus it
            # replaces (constant-power pan), so it starts that much up to play as loud.
            track.gain_db = 3.0
            if original_bus is not None:
                original_bus.mute = True
            index = len(self.project.tracks)
        self.project.tracks.insert(index, track)
        take = Take(id=new_id("take"), track_id=track.id, file=filename, start_beat=0.0,
                    duration=len(audio) / float(sr), sample_rate=sr, channels=audio.shape[1] if audio.ndim == 2 else 1,
                    recorded_at=dt.datetime.now().isoformat(timespec="seconds"),
                    name=f"{name} bounce")
        self.project.takes.append(take)
        self.project.clips.append(Clip(id=new_id("clip"), track_id=track.id, take_id=take.id,
                                       start_beat=0.0, name=take.name))
        self.session.commit("tracks")
        self.request_render("bounce")
        self.emit("project")
        return track

    def reverse_clips(self, clip_ids) -> int:
        """Reverse: each clip plays its stretch of audio backwards. Done with a
        reversed copy of the take (made once, reused), so it is undoable and the
        original recording is untouched; reversing again goes back to it."""
        clips = [c for c in self.project.clips if c.id in set(clip_ids) and c.take_id]
        if not clips or self.session.folder is None:
            return 0
        self.session.begin("reverse clips")
        done = 0
        for clip in clips:
            take = self.project.take_by_id(clip.take_id)
            if take is None:
                continue
            if take.reversed_of:
                twin = self.project.take_by_id(take.reversed_of)
            else:
                twin = next((t for t in self.project.takes if t.reversed_of == take.id), None)
            if twin is None:
                data, sr = sf.read(str(self.session.audio_dir / take.file), dtype="float32", always_2d=True)
                filename = self._unique_audio_name(f"{_safe(take.name)}-reversed")
                sf.write(str(self.session.audio_dir / filename), data[::-1].copy(), sr, subtype="FLOAT")
                twin = Take(id=new_id("take"), track_id=take.track_id, section_id=take.section_id,
                            file=filename, start_beat=take.start_beat, duration=take.duration,
                            sample_rate=take.sample_rate, channels=take.channels,
                            recorded_at=take.recorded_at, name=f"{take.name} (reversed)",
                            kind="sound", reversed_of=take.id)
                self.project.takes.append(twin)
            length = take.duration
            a, b = clip.source_start, clip_edit.source_end(self.project, clip)
            clip.take_id = twin.id
            clip.source_start, clip.source_end = max(0.0, length - b), max(0.0, length - a)
            clip.fade_in, clip.fade_out = clip.fade_out, clip.fade_in
            clip.fade_in_shape, clip.fade_out_shape = clip.fade_out_shape, clip.fade_in_shape
            clip.note_edits = {}                 # keyed by take time: they name other notes now
            clip.beat_edits = {}
            self.invalidate_clip(clip.id)
            done += 1
        if done:
            self.session.commit("clips")
            self.request_render("reverse")
            self.emit("clips")
        else:
            self.session.cancel()
        return done

    # Track groups -----------------------------------------------------------------
    def group_by_id(self, group_id: str):
        return next((g for g in self.project.groups if g.id == group_id), None)

    def create_group(self, name: str, track_ids) -> "TrackGroup":
        from .model import TrackGroup

        self.session.begin("make group")
        group = TrackGroup(name=name or "Group",
                           track_ids=[t for t in track_ids if self.project.track_by_id(t) is not None])
        self.project.groups.append(group)
        self.session.commit("groups")
        self.emit("project")
        return group

    def delete_group(self, group_id: str) -> bool:
        group = self.group_by_id(group_id)
        if group is None:
            return False
        self.session.begin("delete group")
        self.project.groups.remove(group)
        self.session.commit("groups")
        self.emit("project")
        return True

    def set_group_gain(self, group_id: str, gain_db: float) -> bool:
        """The group fader: every member moves by the same amount, so their balance
        holds (members' own faders stay usable). Drags merge into one undo step."""
        group = self.group_by_id(group_id)
        if group is None:
            return False
        delta = float(gain_db) - group.gain_db
        members = [t for t in (self.project.track_by_id(tid) for tid in group.track_ids) if t is not None]
        # Never past a member's own fader (-60 .. +12 dB): the group stops where its loudest (or
        # quietest) member reaches the end, so the balance between them still holds. Unbounded, a
        # member went to +28 dB, past anything its fader could show or bring back.
        if members:
            delta = min(delta, self.GROUP_FADER_MAX - max(t.gain_db for t in members))
            delta = max(delta, self.GROUP_FADER_MIN - min(t.gain_db for t in members))
        if abs(delta) < 1e-9:
            return False
        self.session.begin(f"group gain {group_id}", merge=True)
        group.gain_db = round(group.gain_db + delta, 2)
        for track in members:
            track.gain_db = round(track.gain_db + delta, 2)
        self.session.commit("mixer")
        # Heard: the group moved its members' faders, and nothing else asks for a mix.
        self.request_render("group gain")
        # A light refresh (faders and headers), not "project": a drag sends one of these a notch.
        self.emit("automation")
        return True

    #: A member's fader range (the mixer strip's), which the group fader keeps them inside.
    GROUP_FADER_MIN, GROUP_FADER_MAX = -60.0, 12.0

    def set_group_mute(self, group_id: str, mute: bool) -> bool:
        return self._group_flag(group_id, "mute", mute)

    def set_group_solo(self, group_id: str, solo: bool) -> bool:
        return self._group_flag(group_id, "solo", solo)

    def _group_flag(self, group_id: str, attr: str, value: bool) -> bool:
        group = self.group_by_id(group_id)
        if group is None:
            return False
        self.session.begin(f"group {attr}")
        setattr(group, attr, bool(value))
        for tid in group.track_ids:
            track = self.project.track_by_id(tid)
            if track is not None:
                setattr(track, attr, bool(value))
        self.session.commit("mixer")
        self.request_render(f"group {attr}")
        self.emit("project")
        return True

    # -- comping gestures (core/comping.py), one undo step each ----------------
    def _comped(self, track_id: str, clip):
        """Mark the sections a comp piece covers Comped -- not one it only reaches into by its
        crossfade (using a take for the Chorus marked the Verse before it Comped too)."""
        if clip is not None:
            a, b = clip.start_beat, self.project.clip_end_beat(clip)
            for section in self.project.ordered_sections():
                if min(section.end_beat, b) - max(section.start_beat, a) > 0.25:
                    self.project.set_status(section.id, track_id, WorkStatus.COMPED)
        return clip

    def promote_take(self, track_id: str, take_id: str, beat: float):
        """Click a take lane: that take plays over the comp segment at ``beat``."""
        from . import comping
        return self._clip_edit("promote take", lambda: self._comped(
            track_id, comping.promote(self.project, track_id, take_id, float(beat))))

    def comp_whole_take(self, track_id: str, take_id: str):
        """Double-click a take lane: the whole take plays."""
        from . import comping
        return self._clip_edit("use whole take", lambda: self._comped(
            track_id, comping.whole(self.project, track_id, take_id)))

    def cycle_take(self, track_id: str, beat: float, step: int = 1):
        """Ctrl+Up / Ctrl+Down: the comp segment at ``beat`` switches take."""
        from . import comping
        return self._clip_edit("next take" if step >= 0 else "previous take", lambda: self._comped(
            track_id, comping.cycle(self.project, track_id, float(beat), step)))

    def set_seam_crossfade(self, track_id: str, beat: float, seconds: float) -> bool:
        """Alt-drag a comp seam: its crossfade length."""
        from . import comping
        return bool(self._clip_edit("crossfade", lambda: comping.set_seam_crossfade(
            self.project, track_id, float(beat), float(seconds))))

    def flag_take(self, take_id: str, flagged: bool = True) -> bool:
        """Flag a take ("keeper"), one undo step."""
        return self._take_mark(take_id, "flagged", bool(flagged), "flag take")

    def set_take_colour(self, take_id: str, colour: str) -> bool:
        """A take's own colour ("" = automatic), one undo step. Lanes, the comp row's
        stripes and the Takes list all use it."""
        return self._take_mark(take_id, "colour", str(colour or ""), "take colour")

    def set_take_filter(self, track_id: str, take_filter: str) -> bool:
        """Which takes the lanes show: "all", "flagged" or "1".."5" (stars and up).
        A view setting, saved but not an undo step."""
        track = self.project.track_by_id(track_id)
        value = str(take_filter or "all")
        if track is None or value not in ("all", "flagged", "1", "2", "3", "4", "5"):
            return False
        if track.take_filter == value:
            return False
        track.take_filter = value
        self._mark_dirty("takes")
        self.emit("clips")
        return True

    def _take_mark(self, take_id: str, attr: str, value, label: str) -> bool:
        take = self.project.take_by_id(take_id)
        if take is None or getattr(take, attr) == value:
            return False
        self.session.begin(label)
        setattr(take, attr, value)
        self.session.commit("takes")
        self.emit("clips")
        return True

    def rate_take(self, take_id: str, stars: int) -> bool:
        """Star a take (0..5) to remember which were good. One undo step."""
        take = self.project.take_by_id(take_id)
        stars = max(0, min(5, int(stars)))
        if take is None or take.rating == stars:
            return False
        self.session.begin("rate take")
        take.rating = stars
        self.session.commit("takes")
        self.emit("clips")
        return True

    def comp_take(self, track_id, take_id, start_beat, end_beat,
                  crossfade=clip_edit.COMP_CROSSFADE):
        """Use one take for a stretch of a part -- the heart of comping."""
        return self._clip_edit("comp", lambda: self._comped(track_id, clip_edit.comp(
            self.project, track_id, take_id, float(start_beat), float(end_beat), crossfade)))

    def flatten_comp(self, track_id: str, section_id: str | None = None) -> Clip | None:
        """Turn a part's comp into one take: "flatten" rather than "keep".

        The audible clips (in ``section_id``, or the whole part) are rendered as
        recorded -- no pitch correction, quantise or note edits, but with their
        trims, comp crossfades and clip gain -- and summed into one new take, which
        replaces them with a single clip. That clip keeps the tuning settings the
        comp had, so the result sounds the same once corrected. The source takes
        stay in the take lanes, so the comp can be redone; one undo step undoes all
        of it. Hand edits to notes belonged to the takes they were made on and are
        not carried over (as with comping itself).
        """
        import copy

        project = self.project
        track = project.track_by_id(track_id)
        if track is None:
            return None
        clips = [c for c in project.clips_on(track_id)
                 if not c.mute and (section_id is None or c.section_id == section_id)
                 and project.take_by_id(c.take_id) is not None]
        if len(clips) < 1:
            return None
        sr = self.renderer.sample_rate
        tm = project.score.tempo_map
        starts = [tm.beat_to_time(c.start_beat) for c in clips]
        rendered = []
        for clip, t0 in zip(clips, starts):
            raw = copy.deepcopy(clip)
            raw.id = new_id("flat")                         # never share the real clip's cache
            raw.correction.enabled = False
            # The flat clip gets this correction back, formant shift included: baked in
            # here too, a double's +0.15 st throat came out at +0.30 after a flatten.
            raw.correction.formant_shift = 0.0
            raw.quantize.enabled = False
            raw.note_edits = {}
            audio = self.renderer.clip_audio(raw)
            rendered.append((int(round(t0 * sr)), audio))
        lo = min(a for a, _ in rendered)
        hi = max(a + len(x) for a, x in rendered)
        mix = np.zeros(hi - lo, dtype=np.float32)
        for a, audio in rendered:
            mix[a - lo:a - lo + len(audio)] += audio
        first = min(clips, key=lambda c: c.start_beat)
        start_beat = tm.time_to_beat(lo / float(sr))
        filename = self._unique_audio_name(f"{_safe(track.name)}-comp")
        sf.write(str(self.session.audio_dir / filename), mix, sr, subtype="FLOAT")
        with self.session.group("flatten comp", reason="edit"):
            take = Take(
                id=new_id("take"), track_id=track_id, section_id=section_id or first.section_id,
                file=filename, start_beat=start_beat, duration=len(mix) / float(sr),
                sample_rate=sr, channels=1, recorded_at=dt.datetime.now().isoformat(timespec="seconds"),
                name=f"Comp ({len(clips)} pieces)",
            )
            project.takes.append(take)
            flat = Clip(
                id=new_id("clip"), track_id=track_id, take_id=take.id,
                section_id=section_id or first.section_id, start_beat=start_beat,
                source_start=0.0, source_end=0.0, name=take.name,
                fade_in=0.0, fade_out=0.0,          # the pieces' own fades are baked in already
            )
            flat.correction = copy.deepcopy(first.correction)
            flat.quantize = copy.deepcopy(first.quantize)
            gone = {c.id for c in clips}
            project.clips = [c for c in project.clips if c.id not in gone]
            project.clips.append(flat)
        self.emit("project")
        self.request_render("comp flattened")
        return flat

    def use_take_for_section(self, take_id, section_id=None):
        """Comp a whole take across its section in one go."""
        take = self.project.take_by_id(take_id)
        if take is None:
            return None
        section = self.project.section_by_id(section_id or take.section_id)
        if section is None:
            lo, hi = clip_edit.take_span_seconds(self.project, take_id)
            tm = self.project.score.tempo_map
            return self.comp_take(
                take.track_id, take_id, tm.time_to_beat(lo), tm.time_to_beat(hi)
            )
        return self.comp_take(take.track_id, take_id, section.start_beat, section.end_beat)
