"""Editing what is sung and written: correction, sections, the written parts, auditioning.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import score_edit, sections
from ..audio.engine import EngineError
from ..dsp import correct, psola
from .model import (
    CorrectionSettings,
    NoteEdit,
    PitchMode,
    QuantizeMode,
    Section,
    WorkStatus,
)
from .studio_common import _as_enum, _short_fades, bar_one_on_beat_zero


class EditingMixin:
    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------
    def set_correction(self, clip_id: str, **changes) -> None:
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return
        # Merged: these arrive from sliders, a change per pixel of travel.
        self.session.begin(f"correction {clip_id} {','.join(sorted(changes))}", merge=True)
        for key, value in changes.items():
            if hasattr(clip.correction, key):
                setattr(clip.correction, key, _as_enum(getattr(clip.correction, key), value))
        self.session.commit("correction")
        self.invalidate_clip(clip_id)

    def set_quantize(self, clip_id: str, **changes) -> None:
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return
        self.session.begin(f"quantize {clip_id} {','.join(sorted(changes))}", merge=True)
        for key, value in changes.items():
            if hasattr(clip.quantize, key):
                setattr(clip.quantize, key, _as_enum(getattr(clip.quantize, key), value))
        self.session.commit("quantize")
        self.invalidate_clip(clip_id)

    def apply_tune_preset(self, clip_id: str, correction: dict, quantize: dict) -> bool:
        """Set a clip's pitch and timing settings together, as one undo step.

        The inspector's tuning presets change both, and as two steps (with two
        different labels, so the merge machinery could not fold them) one Ctrl+Z
        left the clip with correction on and quantize off -- a state no single
        click can produce.
        """
        if self.project.clip_by_id(clip_id) is None:
            return False
        with self.one_undo_step(f"tune preset {clip_id}"):
            self.set_correction(clip_id, **correction)
            self.set_quantize(clip_id, **quantize)
        return True

    def auto_tune_section(
        self, section: Section, strength: float = 0.85, quantize_strength: float = 0.6
    ) -> int:
        """Switch on pitch and timing correction for everything sung in a section (Tune > Tune
        this section, Ctrl+T): the number of clips tuned. See :meth:`_auto_tune`."""
        return len(self._auto_tune([section], strength, quantize_strength, "auto tune section"))

    def auto_tune_song(self, strength: float = 0.85, quantize_strength: float = 0.6) -> int:
        """Tune > Tune the whole song: every section at once, one undo step, each clip counted once
        (a take that runs across three sections is one clip, not three)."""
        return len(self._auto_tune(self.project.ordered_sections(), strength, quantize_strength,
                                   "tune the whole song"))

    def _auto_tune(self, chosen, strength: float, quantize_strength: float, label: str) -> set[str]:
        """Switch on correction for every sung clip heard in the ``chosen`` sections.

        "Heard in a section" is filed under it, or overlapping it (see :meth:`_sounds_in`). By
        ``clip.section_id`` alone, a take that runs across the song (a harmony, the bass) or one
        filed under the section it was recorded for was skipped -- Ctrl+T on the Intro said
        "Nothing to tune" over the lead singing it. Beat and instrument tracks are not tuned.

        The settings are the Standard preset's; the rest of the clip's own choices (its voice
        character, Max move, the key, the timing grid) are kept -- they used to be reset to defaults.
        """
        from .model import track_type

        defaults = CorrectionSettings()
        tuned: set[str] = set()
        self.session.begin(label)
        for section in chosen:
            for clip in self.project.clips:
                if clip.mute or not self._sounds_in(clip, section):
                    continue
                track = self.project.track_by_id(clip.track_id)
                if track is not None and track_type(track) != "singing":
                    continue
                if clip.id not in tuned:
                    clip.correction = replace(
                        clip.correction, enabled=True, mode=PitchMode.MIDI, strength=strength,
                        **{name: getattr(defaults, name)
                           for name in ("retune_ms", "transition_ms", "vibrato_retain", "drift_correction")})
                    clip.quantize = replace(clip.quantize, enabled=quantize_strength > 0,
                                            mode=QuantizeMode.MIDI, strength=quantize_strength)
                    self.renderer.invalidate(clip.id)
                    tuned.add(clip.id)
                if clip.track_id:
                    self.project.set_status(section.id, clip.track_id, WorkStatus.TUNED)
        self.session.commit(label)
        if tuned:
            self.request_render("section tuned")
        return tuned

    #: A clip overlapping a section by less than this (beats) is a count-in or a tail, not singing in it.
    SECTION_OVERLAP_BEATS = 0.5

    def _sounds_in(self, clip, section: Section) -> bool:
        """Is this clip heard in ``section``: filed under it, or overlapping it by more than a sliver."""
        if clip.section_id == section.id:
            return True
        end = self.project.clip_end_beat(clip)
        overlap = min(end, section.end_beat) - max(clip.start_beat, section.start_beat)
        return overlap > self.SECTION_OVERLAP_BEATS

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------
    def _section_edit(self, label, fn):
        self.session.begin(label)
        result = fn()
        if not result:
            # Cancel, like every other transaction helper in this file. Left
            # open, the pending whole-project snapshot was retained (16 of them,
            # 13.9 MB on a 0.87 MB project) -- and clicking a section boundary
            # without moving it, which refuses, is the commonest ruler gesture.
            self.session.cancel()
            return result
        self.session.commit("sections")
        self.emit("project")
        return result

    def move_section_boundary(self, section_id, edge, beat, snap=True, division=0):
        """Drag one edge of a section; the neighbour follows so no gap opens."""
        if snap:
            beat = sections.snap_beat(self.project.score.tempo_map, beat, division)
        moved = self._section_edit(
            "move section",
            lambda: sections.move_boundary(self.project, section_id, edge, beat),
        )
        if moved:
            sections.reassign_clips(self.project)
            self.request_render("sections")
        return bool(moved)

    def split_section(self, section_id, beat, snap=True, division=0):
        """Cut a section in two. ``division`` 0 snaps to a bar, 4 to a beat, 16 to a
        sixteenth -- the same meaning as everywhere else."""
        self.last_split_problem = ""
        section = self.project.section_by_id(section_id)
        if section is None:
            return None
        if snap:
            # Falls back to the beat grid, then the playhead itself, when the bar
            # line is one of the section's own edges (any one-bar section).
            beat, why = sections.split_point(
                self.project.score.tempo_map, section, beat, division)
            if beat is None:
                self.last_split_problem = why
                return None
        return self._section_edit(
            "split section", lambda: sections.split(self.project, section_id, beat)
        )

    def set_bar_origin(self, beat: float) -> bool:
        """Say where bar 1 begins, in beats: one undo step.

        Nothing may sit before bar 1 (the ruler and every editor start there), so the bar grid does
        not move: the song does. Everything -- notes, clips, takes, tempo, sections -- moves together
        so ``beat`` lands on a bar line, bar 1 starts on beat 0, and anything before ``beat`` (a pickup)
        becomes the end of a whole bar 1.
        """
        tm = self.project.score.tempo_map
        beat = max(0.0, float(beat))
        if abs(tm.bar_origin_beat) < 1e-9:
            bar, offset = tm.beat_to_bar(beat)
            if offset < 1e-9 or tm.beats_per_bar(bar) - offset < 1e-9:
                return False                    # already a bar line: nothing to move
        self.session.begin("song start")
        tm.bar_origin_beat = beat
        #: How far the song moved, so the window can say so and keep the playhead on the music.
        self.last_song_shift = bar_one_on_beat_zero(self.project)
        self.session.commit("song")
        self.renderer.invalidate()
        self.refresh_click()
        # Where bar 1 is reaches the audio: beatbox tightening quantizes against
        # the song's own bar grid, so moving the origin moves where every hit
        # lands. Without this the mix kept playing the old grid until some other
        # edit happened to queue a render.
        self.request_render("bar origin")
        self.emit("project")
        return True

    def merge_section(self, section_id):
        return bool(self._section_edit(
            "merge sections", lambda: sections.merge_with_next(self.project, section_id)
        ))

    def add_section(self, after_id=None, bars=4, name="New section"):
        return self._section_edit(
            "add section",
            lambda: sections.add_after(
                self.project, after_id, self.project.score.tempo_map, bars, name
            ),
        )

    def delete_section(self, section_id):
        return bool(self._section_edit(
            "delete section", lambda: sections.remove(self.project, section_id)
        ))

    def rename_section(self, section_id, name):
        section = self.project.section_by_id(section_id)
        if section is None or not name.strip() or name == section.name:
            return False
        self.session.begin("rename section")
        section.name = name.strip()
        self.session.commit("sections")
        self.emit("project")
        return True

    # ------------------------------------------------------------------
    # The written parts
    # ------------------------------------------------------------------
    def _score_edit(self, label, part_id, fn):
        """Run one edit on a part, then rebuild what depends on it.

        Changing the written notes changes both the guide tones and the target
        every pitch-corrected clip is aiming at, so the clips on that part have
        to be re-rendered.
        """
        part = self.project.score.part_by_id(part_id)
        if part is None:
            # A melodic pattern, open in the piano roll: the same edits, and every
            # placement of it plays the change (its cache key digests the pattern).
            pattern = self.project.pattern_by_id(part_id)
            if pattern is None or getattr(pattern, "kind", "drums") != "notes":
                return None
            self.session.begin(label)
            result = fn(pattern)
            score_edit.normalise(pattern)
            self.session.commit("patterns")
            self.emit("patterns")
            self.emit("score")
            self.request_render(label)
            return result
        self.session.begin(label)
        result = fn(part)
        score_edit.normalise(part)
        self.session.commit("score")
        self._invalidate_part(part_id)
        self.emit("score")
        return result

    def _invalidate_part(self, part_id: str) -> None:
        for track in self.project.tracks:
            if track.part_id != part_id:
                continue
            for clip in self.project.clips_on(track.id):
                self.renderer.invalidate(clip.id)
        self.request_render("score edited")

    def set_bar_one(self, beat: float) -> None:
        """Put bar 1 at ``beat``: the song moves so it starts on bar 1 and a pickup ends a whole bar 1
        (nothing is ever before bar 1). One undo step."""
        import re

        self.session.begin("bar numbers")
        tm = self.project.score.tempo_map
        tm.bar_origin_beat = max(0.0, float(beat))
        bar_one_on_beat_zero(self.project)               # the song moves: nothing before bar 1
        # Sections the import named after their bar ("Section 2 (bar 10)") were named before bar 1 moved:
        # keep those names saying the bar the section list and the ruler show. Names the user gave are kept.
        for section in self.project.sections:
            m = re.fullmatch(r"Section (\d+) \(bar -?\d+\)", section.name)
            if m:
                section.name = f"Section {m.group(1)} (bar {tm.beat_to_bar(section.start_beat)[0] + 1})"
        self.session.commit("song")
        self.renderer.invalidate()
        # As in set_bar_origin: the click and beatbox tightening follow the bar
        # grid, so they have to be rebuilt when bar 1 moves.
        self.refresh_click()
        self.request_render("bar origin")
        self.emit("project")

    def set_score_lyrics(self, part_id, lyrics: dict) -> int:
        """Set the sung syllable of notes, {note_id: text} ("" clears), as one undo step.
        Returns how many notes changed."""
        def run(part):
            changed = 0
            for note in part.notes:
                if note.id in lyrics:
                    text = str(lyrics[note.id] or "").strip()
                    if text != (note.lyric or ""):
                        note.lyric = text
                        changed += 1
            return changed

        return self._score_edit("lyrics", part_id, run)

    def add_score_note(self, part_id, start_beat, end_beat, pitch, lyric=""):
        return self._score_edit(
            "add note", part_id,
            lambda part: score_edit.add(part, start_beat, end_beat, pitch, lyric),
        )

    def add_score_notes(self, part_id, specs):
        """Add several notes as one undo step -- a paste or a duplicate.

        Each spec is (start, end, pitch) optionally followed by velocity,
        lyric, release velocity and expression (the note's Glide / Slide /
        Press curves). Returns the notes that were actually added.
        """
        def run(part):
            made = []
            for spec in specs:
                start, end, pitch = spec[0], spec[1], spec[2]
                lyric = spec[4] if len(spec) > 4 else ""
                note = score_edit.add(part, start, end, pitch, lyric)
                if note is not None:
                    if len(spec) > 3:
                        note.velocity = int(spec[3])
                    if len(spec) > 5 and spec[5] is not None:
                        note.release_velocity = int(spec[5])
                    if len(spec) > 6 and spec[6]:
                        import copy

                        note.expression = copy.deepcopy(dict(spec[6]))
                    made.append(note)
            return made

        return self._score_edit("add notes", part_id, run) or []

    def replace_score_span(self, part_id, start_beat, end_beat, specs, label="replace notes"):
        """Replace the notes that start in [start_beat, end_beat) with ``specs``
        ((start, end, pitch[, velocity])) as one undo step: the co-writer's Keep.
        Returns the notes written."""
        def run(part):
            part.notes = [n for n in part.notes
                          if not (start_beat - 1e-9 <= n.start_beat < end_beat - 1e-9)]
            made = []
            for spec in specs:
                note = score_edit.add(part, spec[0], spec[1], spec[2])
                if note is not None:
                    if len(spec) > 3:
                        note.velocity = int(spec[3])
                    made.append(note)
            return made

        return self._score_edit(label, part_id, run) or []

    def remove_score_notes(self, part_id, note_ids):
        return self._score_edit(
            "delete notes", part_id, lambda part: score_edit.remove(part, note_ids)
        )

    def move_score_notes(self, part_id, note_ids, delta_beats, delta_pitch):
        return self._score_edit(
            "move notes", part_id,
            lambda part: score_edit.move(part, note_ids, delta_beats, delta_pitch),
        )

    def resize_score_notes(self, part_id, note_ids, delta_beats, edge="end"):
        return self._score_edit(
            "resize notes", part_id,
            lambda part: score_edit.resize(part, note_ids, delta_beats, edge),
        )

    def quantize_score_notes(self, part_id, note_ids, division=8, lengths_too=False):
        step = 4.0 / max(1, division)
        return self._score_edit(
            "quantize notes", part_id,
            lambda part: score_edit.quantize(part, note_ids, step, lengths_too),
        )

    def transpose_part(self, part_id, semitones, note_ids=None):
        return self._score_edit(
            "transpose", part_id,
            lambda part: score_edit.transpose(part, semitones, note_ids),
        )

    # -- velocity and expression ----------------------------------------------
    def set_note_velocities(self, part_id, velocities: dict, label: str = "velocity", release: bool = False):
        """{note id: 1..127} in one undo step. ``release`` sets the release velocity (Lift)."""
        def run(part):
            for note in part.notes:
                if note.id in velocities:
                    value = int(max(1 if not release else 0, min(127, round(velocities[note.id]))))
                    if release:
                        note.release_velocity = value
                    else:
                        note.velocity = value
            return len(velocities)
        return self._score_edit(label, part_id, run)

    def _velocity_targets(self, part_id, note_ids):
        part = self.project.score.part_by_id(part_id) or self.project.pattern_by_id(part_id)
        if part is None:
            return []
        ids = set(note_ids or ())
        return [n for n in part.notes if not ids or n.id in ids]

    def set_velocity(self, part_id, note_ids, value: int):
        """Set: every selected note (or every note) to ``value``."""
        return self.set_note_velocities(part_id, {n.id: value for n in self._velocity_targets(part_id, note_ids)},
                                        "set velocity")

    def scale_velocity(self, part_id, note_ids, percent: float):
        """Scale: louder or softer by ``percent`` (100 = unchanged), kept 1..127."""
        return self.set_note_velocities(
            part_id, {n.id: n.velocity * percent / 100.0 for n in self._velocity_targets(part_id, note_ids)},
            "scale velocity")

    def humanize_velocity(self, part_id, note_ids, amount: int = 10, seed: int | None = None):
        """Humanize: each note nudged by up to +/-``amount``, so a run is not machine-even."""
        import random

        rng = random.Random(seed)
        return self.set_note_velocities(
            part_id, {n.id: n.velocity + rng.randint(-amount, amount)
                      for n in self._velocity_targets(part_id, note_ids)},
            "humanize velocity")

    def set_note_expression(self, part_id, note_id, name: str, curve):
        """One note's Glide ("bend", semitones), Slide or Press (0..1) curve:
        [(beat offset from the note's start, value)...]; [] clears it."""
        from ..midi.mpe import CURVES

        if name not in CURVES:
            raise ValueError(name)

        def run(part):
            for note in part.notes:
                if note.id == note_id:
                    expression = dict(note.expression or {})
                    points = sorted([round(float(a), 6), round(float(v), 5)] for a, v in (curve or []))
                    if points:
                        expression[name] = points
                    else:
                        expression.pop(name, None)
                    note.expression = expression
                    return True
            return False
        return self._score_edit(f"edit {name}", part_id, run)

    # -- hearing notes as their part plays them ---------------------------------
    def track_for_part(self, part_id: str):
        """The track that plays ``part_id`` (a score part, or a melodic pattern painted
        on an instrument track), or None."""
        if not part_id:
            return None
        for track in self.project.tracks:
            if track.part_id == part_id:
                return track
        for clip in self.project.pattern_clips:
            if clip.pattern_id == part_id:
                return self.project.track_by_id(clip.track_id)
        return None

    def audition_notes(self, pitches, track_id=None, part_id=None, velocity=96, seconds=0.45,
                       playback=None) -> str:
        """Sound ``pitches`` the way their part sounds: an instrument track's own
        instrument (live, as MIDI, on the real-time engine; a short rendered slice on
        the classic one), a sung part's guide tone. "live", "rendered", "guide" or ""."""
        if not self.audio.ready:
            return ""
        track = self.project.track_by_id(track_id) if track_id else self.track_for_part(part_id)
        pitches = [int(p) for p in pitches]
        if track is not None and getattr(track, "kind", "voice") == "instrument":
            if self.realtime and hasattr(self.engine, "call"):
                if self.selected_track_id != track.id or self._bridge.midi_track() is None \
                        or self._bridge.midi_track().id != track.id:
                    self.select_track(track.id)          # its instrument, loaded live
                notes = [[p, int(velocity)] for p in pitches]
                try:
                    self.engine.call("midi_note", notes=notes, on=True)
                except EngineError:
                    return self._audition_guide(pitches, seconds)
                engine = self.engine

                def off():
                    try:
                        engine.call("midi_note", notes=notes, on=False)
                    except EngineError:
                        pass
                (playback or self.playback).after(seconds, off)
                return "live"
            audio = self._instrument_slice(track, pitches, int(velocity), seconds)
            if audio is not None:
                self.engine.preview(audio)
                return "rendered"
        return self._audition_guide(pitches, seconds)

    def render_notes(self, track, notes, seconds: float):
        """``notes`` (start_beat, end_beat, pitch, velocity, counted from 0) through
        ``track``'s instrument -- or the built-in synth for a track without one -- as
        mono float32 ``seconds`` long. For a pattern played on its own."""
        from types import SimpleNamespace

        from ..dsp import synth

        sr = self.renderer.sample_rate
        total = max(1, int(sr * seconds))
        objs = [SimpleNamespace(start_beat=float(a), end_beat=float(b), pitch=int(p), velocity=int(v),
                                release_velocity=64, expression={}) for a, b, p, v in notes]
        inst = getattr(track, "instrument", None) if track is not None else None
        if inst is not None and inst.kind == "vst3" and inst.plugin_path:
            audio = None
            host = self.renderer.instrument_host() if self.renderer.instrument_host else None
            if host is not None:
                audio = self.renderer._hosted_instrument(host, inst, objs, total)
            if audio is None:
                audio = self.renderer._vst3_instrument(inst, objs, total)
            if audio is not None and np.any(audio):
                return np.asarray(audio, dtype=np.float32)
        tm = self.project.score.tempo_map
        if inst is not None and inst.kind == "sampler":
            from ..dsp import sampler

            km = self.renderer.sampler_keymap(inst)
            if km is not None:
                return sampler.render(km, synth.notes_for(objs, tm, sr), total, sr)
        preset = inst.preset if inst is not None and inst.kind == "synth" else "soft"
        return synth.render(synth.notes_for(objs, tm, sr), total, sr, preset)

    def _instrument_slice(self, track, pitches, velocity, seconds):
        """A short dry render of these notes through the track's instrument (classic engine)."""
        from ..dsp import synth

        sr = self.renderer.sample_rate
        n = int(sr * seconds)
        inst = track.instrument
        if inst.kind == "vst3" and inst.plugin_path:
            from types import SimpleNamespace

            notes = [SimpleNamespace(start_beat=0.0, end_beat=self.project.score.tempo_map.time_to_beat(seconds),
                                     pitch=p, velocity=velocity) for p in pitches]
            total = n + int(sr * 0.3)
            try:
                audio = self.renderer._vst3_instrument(inst, notes, total)
            except Exception:  # noqa: BLE001
                audio = None
            if audio is None or not np.any(audio):
                return None
        elif inst.kind == "sampler":
            from ..dsp import sampler

            km = self.renderer.sampler_keymap(inst)
            if km is None:
                return None
            longest = max((z.end - z.start for z in km.zones if z.fired), default=0)
            notes = [synth.SynthNote(0, n, p, velocity) for p in pitches]
            audio = sampler.render(km, notes, max(n, longest) + int(sr * (km.release + 0.05)), sr)
        else:
            notes = [synth.SynthNote(0, n, p, velocity) for p in pitches]
            audio = synth.render(notes, n + int(sr * 0.3), sr, inst.preset)
        return _short_fades(np.asarray(audio, dtype=np.float32), sr)

    def _audition_guide(self, pitches, seconds) -> str:
        if len(pitches) == 1:
            self.audition_pitch(pitches[0], seconds)
            return "guide"
        from ..dsp.analysis import midi_to_hz
        from ..dsp.render import Renderer as _R

        sr = self.project.settings.sample_rate
        n = max(1, int(sr * seconds))
        tone = sum(_R._guide_note(float(midi_to_hz(int(p))), n, sr, 0, n) for p in pitches) / max(1, len(pitches))
        gain = 10.0 ** (self.project.settings.guide_gain_db / 20.0)
        self.engine.preview(tone * (gain * 2.0))
        return "guide"

    def audition_pitch(self, pitch, seconds=0.45):
        """Sound a single note so the editor is audible as well as visual."""
        if not self.audio.ready:
            return
        from ..dsp.analysis import midi_to_hz
        from ..dsp.render import Renderer as _R

        sr = self.project.settings.sample_rate
        n = max(1, int(sr * seconds))
        tone = _R._guide_note(float(midi_to_hz(int(pitch))), n, sr, 0, n)
        gain = 10.0 ** (self.project.settings.guide_gain_db / 20.0)
        self.engine.preview(tone * (gain * 2.0))

    # ------------------------------------------------------------------
    # Hearing what you are editing
    # ------------------------------------------------------------------
    def audition_clip_note(self, clip_id, start, end, semitones=0.0, note_key="",
                           corrected=True, gain=1.0):
        """Play one sung note the way the render will actually produce it.

        The point is that what you hear is what you will get: the note is run
        through the *same* correction curve the renderer uses -- retune speed,
        transition, vibrato retention, drift and the max-shift guard all
        included -- rather than being nudged by a flat pitch shift. Dragging a
        note adds its offset to that curve, so sliding it up plays the note as
        it will sound at the new target, still corrected.

        Pass ``corrected=False`` to hear the raw take instead.
        """
        import copy

        clip = self.project.clip_by_id(clip_id)
        if clip is None or not self.audio.ready:
            return False
        source = self.renderer.clip_source(clip)
        if source.size == 0:
            return False

        sr = self.project.settings.sample_rate
        lo = max(0, int(start * sr))
        hi = min(source.size, int(end * sr))
        if hi - lo < int(sr * 0.02):
            return False
        segment = source[lo:hi]

        analysis = self.renderer.analyse(clip)
        track = analysis.f0
        settings = clip.correction
        live = corrected and (
            (settings.enabled and settings.mode is not PitchMode.OFF)
            or clip.has_pitch_edits()
        )

        if live and note_key:
            # The note exactly as the render will have it, drag included: a copy
            # of the clip with the drag applied, rendered by the same segments
            # the final render uses (and leaves them cached for it).
            trial = copy.deepcopy(clip)
            if abs(semitones) > 1e-6:
                trial.note_edit(note_key).pitch += float(semitones)
            exact = self.renderer.render_clip_span(trial, start, end)
            if exact is not None and exact.size:
                self.engine.preview(_short_fades(exact, sr) * float(gain))
                return True

        ratio_times = ratio = None
        if live:
            edits = copy.deepcopy(clip.note_edits)
            if note_key and abs(semitones) > 1e-6:
                edits.setdefault(note_key, NoteEdit()).pitch += float(semitones)
            result = correct.build_ratio_curve(
                analysis, self.renderer._correction_for(clip), self.renderer.reference_notes(clip), edits
            )
            ratio_times = result.times - start
            ratio = result.ratio
            if not note_key and abs(semitones) > 1e-6:
                # No note to attach the drag to, so ride it on top.
                ratio = ratio * float(2.0 ** (semitones / 12.0))
        elif abs(semitones) > 1e-3:
            flat = float(2.0 ** (semitones / 12.0))
            ratio_times = np.asarray([0.0, len(segment) / sr])
            ratio = np.asarray([flat, flat])

        if ratio is not None:
            segment = psola.process(
                segment, sr, track.times - start, track.f0, track.voiced,
                pitch_ratio_times=ratio_times, pitch_ratio=ratio,
                formant_semitones=(
                    settings.formant_shift if settings.preserve_formants else 0.0
                ),
            )

        segment = _short_fades(segment, sr)
        self.engine.preview(segment * float(gain))
        return True

    def scrub(self, beat, seconds=0.09):
        """Play a short grain of the mix at ``beat`` -- dragging gives a scrub."""
        if self.realtime and self.audio.ready:
            # The real-time engine has no mix buffer to cut a grain from (scrubbing
            # was silent there): it scrubs itself, looping a few ms at the playhead.
            self._scrubbing_live = True
            return self.engine.scrub(self.beat_to_frame(max(0.0, beat)) / float(self.engine.sample_rate))
        result = self.render_state.last_result
        if result is None or not self.audio.ready:
            return False
        sr = result.sample_rate
        frame = self.beat_to_frame(beat) - result.start_frame
        if frame < 0 or frame >= len(result.audio):
            return False
        grain = result.audio[frame:frame + max(64, int(sr * seconds))]
        if grain.size == 0:
            return False
        self.engine.preview(_short_fades(np.array(grain, copy=True), sr))
        return True

    def play_from(self, beat, to_beat=None):
        """Start the transport at a point, for "press play and go from here"."""
        self.seek_beat(beat)
        self.play(beat, to_beat)

    #: A real-time scrub is in progress (ended by stop_audition).
    _scrubbing_live = False

    def stop_audition(self):
        if self._scrubbing_live:
            self._scrubbing_live = False
            self.engine.scrub(self.engine.position / float(self.engine.sample_rate), on=False)
        self.engine.stop_preview()
