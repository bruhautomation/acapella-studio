"""The beat box: patterns, kits, the sampler, and painting patterns into the playlist.

Part of :class:`~acapella.core.studio.Studio`: these methods are mixed into it and
are always called on a Studio, so ``self`` here is the whole controller.
"""
from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio.engine import EngineError
from ..util.ids import new_id
from .model import Bus, FxChain, InstrumentSlot, PartRole, ROLE_COLORS, Take, Track, WorkStatus
from .prefs import Preferences
from .studio_common import MAX_HIT_SLIDE, _safe


class BeatsMixin:
    # ------------------------------------------------------------------
    # Beat box: patterns, and painting them into the playlist
    # ------------------------------------------------------------------
    #: Patterns take these in turn, so neighbouring blocks are told apart.
    def add_instrument_track(self, name: str = "Instrument", preset: str = "soft",
                             plugin_path: str = "", plugin_name: str = "") -> Track:
        """A part that plays its notes through an instrument (the built-in synth, or a
        VST3). Write the notes in the Notes tab, or play them in from a MIDI keyboard."""
        with self.session.group("add instrument part", reason="tracks"):
            track = self.add_track(name, PartRole.OTHER)
            track.kind = "instrument"
            track.guide_enabled = False            # it sounds its notes itself
            track.fx = FxChain()                   # no vocal chain on a synth
            track.output = "master"
            track.instrument = InstrumentSlot(
                kind="vst3" if plugin_path else "synth", preset=preset,
                plugin_path=plugin_path, plugin_name=plugin_name, id=new_id("inst"))
            part = self.project.part_for_track(track)
            if part is not None:
                part.polyphonic = True             # an instrument plays chords
        self.emit("project")
        self.request_render("instrument added")
        return track

    # -- the built-in sampler / slicer (dsp/sampler.py) ------------------------------
    def is_sampler(self, track_id: str) -> bool:
        track = self.project.track_by_id(track_id)
        return bool(track is not None and getattr(track, "kind", "") == "instrument"
                    and track.instrument.kind == "sampler")

    def send_to_sampler(self, clip_id: str, mode: str = "slice", slice_by: str = "onsets",
                        lo_beat: float | None = None, hi_beat: float | None = None):
        """A new sampler track playing this clip (or the part of it between two beats).

        The clip's audio as heard -- tuned, timed, faded -- becomes the sampler's sound
        (a file in the song's audio folder). Slice mode cuts it on its onsets (or the
        beat grid) and writes the chops back as notes where they were sung, so the new
        track plays the phrase straight away; classic and one-shot get one note there.
        Returns the new track, or None.
        """
        import soundfile as sf

        from ..dsp import sampler
        from ..dsp import synth  # noqa: F401 - SynthNote for the pads
        from .model import SamplerSettings, SamplerSlice

        clip = self.project.clip_by_id(clip_id)
        if clip is None or self.session.folder is None:
            return None
        sr = self.renderer.sample_rate
        tm = self.project.score.tempo_map
        audio = self.renderer.warped_clip_audio(clip)
        if audio.size == 0:
            return None
        at = tm.beat_to_time(clip.start_beat)
        if lo_beat is not None and hi_beat is not None and hi_beat > lo_beat:
            a = int(round((tm.beat_to_time(lo_beat) - at) * sr))
            b = int(round((tm.beat_to_time(hi_beat) - at) * sr))
            a, b = max(0, a), min(audio.size, b)
            if b - a < int(0.02 * sr):
                return None
            audio, at = audio[a:b], at + a / sr
        start_beat = tm.time_to_beat(at)
        name = (clip.name or "clip").strip()
        filename = f"sampler-{new_id('smp')}.wav"
        sf.write(str(self.session.audio_dir / filename), np.asarray(audio, dtype=np.float32), sr,
                 subtype="FLOAT")
        settings = SamplerSettings(file=filename, name=name, mode=mode, slice_by=slice_by)
        if mode == "slice":
            spans = (sampler.slices_on_grid(audio.size / sr, tm.bpm_at(start_beat), settings.grid_beats)
                     if slice_by == "grid" else sampler.slices_on_onsets(audio, sr))
            settings.slices = [SamplerSlice(a, b) for a, b in spans] or [SamplerSlice(0.0, audio.size / sr)]
        with self.session.group("send to sampler", reason="tracks"):
            track = self.add_instrument_track(f"Sampler · {name}"[:40])
            track.instrument.kind = "sampler"
            track.instrument.sampler = settings
            part = self.project.part_for_track(track)
            if part is not None:
                from .model import Note

                if mode == "slice":
                    for i, sl in enumerate(settings.slices):
                        if settings.pad_base + i > 127:
                            break
                        b0 = tm.time_to_beat(at + sl.start)
                        b1 = tm.time_to_beat(at + sl.end)
                        part.notes.append(Note(pitch=settings.pad_base + i, start_beat=b0,
                                               end_beat=max(b1, b0 + 0.05), velocity=100))
                else:
                    part.notes.append(Note(pitch=settings.root, start_beat=start_beat,
                                           end_beat=tm.time_to_beat(at + audio.size / sr), velocity=100))
        self.emit("project")
        self.emit("instrument")
        self.request_render("sampler")
        return track

    def load_sampler_file(self, track_id: str, path, mode: str = "classic") -> bool:
        """Make an instrument track a sampler playing a sound file (copied into the song)."""
        import shutil

        from .model import SamplerSettings

        track = self.project.track_by_id(track_id)
        if track is None or track.kind != "instrument" or self.session.folder is None:
            return False
        src = Path(path)
        if not src.is_file():
            return False
        filename = f"sampler-{new_id('smp')}{src.suffix.lower() or '.wav'}"
        shutil.copyfile(src, self.session.audio_dir / filename)
        self.session.begin("sampler sound")
        track.instrument.kind = "sampler"
        track.instrument.sampler = SamplerSettings(file=filename, name=src.stem, mode=mode)
        if not track.instrument.id:
            track.instrument.id = new_id("inst")
        if mode == "slice":
            self._reslice(track.instrument.sampler)
        self.session.commit("instrument")
        self._sampler_changed(track_id)
        return True

    def set_sampler(self, track_id: str, **changes) -> bool:
        """Change the sampler's settings (mode, root, pitch_mode, ADSR, region...)."""
        track = self.project.track_by_id(track_id)
        if not self.is_sampler(track_id):
            return False
        settings = track.instrument.sampler
        changed = {k: v for k, v in changes.items() if hasattr(settings, k) and getattr(settings, k) != v}
        if not changed:
            return False
        self.session.begin("sampler")
        for key, value in changed.items():
            setattr(settings, key, value)
        if "mode" in changed and settings.mode == "slice" and not settings.slices:
            self._reslice(settings)
        self.session.commit("instrument")
        self._sampler_changed(track_id)
        return True

    def reslice(self, track_id: str, slice_by: str = "onsets", grid_beats: float | None = None) -> int:
        """Cut the sampler's sound again: on its onsets, or every ``grid_beats``."""
        track = self.project.track_by_id(track_id)
        if not self.is_sampler(track_id):
            return 0
        settings = track.instrument.sampler
        self.session.begin("slice")
        settings.slice_by = slice_by
        if grid_beats:
            settings.grid_beats = float(grid_beats)
        self._reslice(settings)
        self.session.commit("instrument")
        self._sampler_changed(track_id)
        return len(settings.slices)

    def _reslice(self, settings) -> None:
        from ..dsp import sampler
        from .model import SamplerSlice

        audio = self.renderer.sampler_sound(settings)
        sr = self.renderer.sample_rate
        if audio.size == 0:
            settings.slices = []
            return
        bpm = self.project.score.tempo_map.bpm_at(0.0)
        spans = (sampler.slices_on_grid(audio.size / sr, bpm, settings.grid_beats)
                 if settings.slice_by == "grid" else sampler.slices_on_onsets(audio, sr))
        settings.slices = [SamplerSlice(a, b) for a, b in spans] or [SamplerSlice(0.0, audio.size / sr)]

    def set_slice(self, track_id: str, index: int, **changes) -> bool:
        """One slice's start, end, fade_in, fade_out, gain_db, reverse or choke."""
        track = self.project.track_by_id(track_id)
        if not self.is_sampler(track_id):
            return False
        slices = track.instrument.sampler.slices
        if not 0 <= index < len(slices):
            return False
        sl = slices[index]
        changed = {k: v for k, v in changes.items() if hasattr(sl, k) and k != "id" and getattr(sl, k) != v}
        if not changed:
            return False
        self.session.begin("slice")
        for key, value in changed.items():
            setattr(sl, key, value)
        if sl.end <= sl.start + 0.005:
            sl.end = sl.start + 0.005
        self.session.commit("instrument")
        self._sampler_changed(track_id)
        return True

    def _sampler_changed(self, track_id: str) -> None:
        self.emit("project")
        self.emit("instrument")
        self.request_render("sampler")

    def sampler_pads(self, track_id: str) -> list[dict]:
        """The pads (rows) a sampler plays: note, label, index, start/end (s), choke."""
        track = self.project.track_by_id(track_id)
        if not self.is_sampler(track_id):
            return []
        settings = track.instrument.sampler
        if settings.mode == "slice":
            return [{"note": settings.pad_base + i, "label": f"Slice {i + 1}", "index": i,
                     "start": sl.start, "end": sl.end, "choke": sl.choke}
                    for i, sl in enumerate(settings.slices) if settings.pad_base + i <= 127]
        label = "One-shot" if settings.mode == "oneshot" else "Root"
        return [{"note": settings.root, "label": label, "index": 0, "start": settings.start,
                 "end": settings.end, "choke": settings.choke}]

    def audition_pad(self, track_id: str, note: int, velocity: int = 100) -> str:
        """Play one pad (note) of a sampler now: live on the real-time engine, else rendered."""
        seconds = 0.45
        track = self.project.track_by_id(track_id)
        if self.is_sampler(track_id):
            for pad in self.sampler_pads(track_id):
                if pad["note"] == int(note) and pad["end"] > pad["start"]:
                    seconds = min(8.0, max(0.1, pad["end"] - pad["start"]))
        if track is None:
            return ""
        return self.audition_notes([int(note)], track_id=track_id, velocity=int(velocity), seconds=seconds)

    def set_instrument(self, track_id: str, **changes) -> bool:
        """Change what an instrument part plays through (kind, preset, plugin...)."""
        track = self.project.track_by_id(track_id)
        if track is None or track.kind != "instrument":
            return False
        self.session.begin("instrument")
        for key, value in changes.items():
            if hasattr(track.instrument, key):
                setattr(track.instrument, key, value)
        self.session.commit("instrument")
        self.emit("project")
        self.request_render("instrument changed")
        self.check_instrument(track_id)
        return True

    # -- does a VST3 instrument actually make a sound? ----------------------------
    #: Test chord: [pitch, start s, end s, velocity].
    SOUND_CHECK_NOTES = [[60, 0.05, 1.2, 100], [64, 0.05, 1.2, 100], [67, 0.05, 1.2, 100]]

    def instrument_sound_check(self, plugin_path: str, plugin_state: str = "",
                               instance: str = "", offline: bool = True) -> tuple[str, str]:
        """Play a chord through a VST3 instrument the way playback will: through the
        audio server on the real-time engine (it hosts plug-ins with a message loop,
        which sample players such as LABS need to load their sounds), else offline.
        ("ok" | "silent" | "failed", why)."""
        import numpy as np

        from ..fx import plugins as vst

        name = Path(plugin_path).stem
        host = self._instrument_host()
        if host is not None:
            from types import SimpleNamespace

            inst = SimpleNamespace(plugin_path=plugin_path, plugin_state=plugin_state or "",
                                   id=(instance or "check") + "-soundcheck")
            try:
                audio = host(inst, self.SOUND_CHECK_NOTES, 1.5, 48000)
                peak = float(np.max(np.abs(audio))) if audio is not None and np.size(audio) else 0.0
                if peak >= 1e-4:
                    return "ok", f"{name} plays (test chord peak {20 * np.log10(peak):.0f} dBFS)."
                return "silent", (f"{name} made no sound with a test chord: no sound is loaded in it yet. "
                                  "Open its window and pick a patch or library.")
            except Exception:  # noqa: BLE001 - try it offline instead
                pass
        if not offline:
            return "unknown", ""
        result, why = vst.test_instrument(plugin_path, plugin_state)
        if result == "silent":
            why = (f"{name} made no sound with a test chord. Open its window and pick a patch or "
                   "library. Some sample players (LABS, Kontakt) only play on the real-time engine "
                   "(Audio settings > Engine).")
        return result, why

    #: track id -> {"key": (path, state), "result": ..., "why": ...} (or {"pending": key}).
    instrument_status: dict = {}

    def check_instrument(self, track_id: str, wait: bool = False) -> None:
        """Find out, in the background, whether a VST3 instrument track makes a sound; the
        track header shows "No sound loaded" when it does not ("instrument" is emitted)."""
        track = self.project.track_by_id(track_id)
        if not isinstance(self.instrument_status, dict) or self.instrument_status is type(self).instrument_status:
            self.instrument_status = {}
        if track is None or getattr(track, "kind", "voice") != "instrument"                 or track.instrument.kind != "vst3" or not track.instrument.plugin_path:
            self.instrument_status.pop(track_id, None)
            return
        if not wait and self._instrument_host() is None:
            # Checked on its own only through the audio server (the real-time engine), which
            # has the plug-in loaded anyway; never by loading a second copy here (a big
            # sampler costs seconds and memory, and LABS's copy held up quitting).
            return
        inst = track.instrument
        key = (inst.plugin_path, inst.plugin_state or "")
        now = self.instrument_status.get(track_id) or {}
        if now.get("key") == key or (now.get("pending") == key and not wait):
            return
        self.instrument_status[track_id] = {"pending": key}

        def run():
            try:
                result, why = self.instrument_sound_check(inst.plugin_path, inst.plugin_state or "",
                                                          inst.id or f"inst-{track_id}", offline=wait)
            except Exception as exc:  # noqa: BLE001
                result, why = "failed", str(exc)
            if (self.instrument_status.get(track_id) or {}).get("pending") == key:
                self.instrument_status[track_id] = {"key": key, "result": result, "why": why}
                self.emit("instrument")

        if wait:
            run()
        else:
            threading.Thread(target=run, name="acapella-sound-check", daemon=True).start()

    def instrument_silent(self, track_id: str) -> str:
        """Why the track's VST3 instrument makes no sound, or "" (it plays, or not known yet)."""
        track = self.project.track_by_id(track_id)
        status = (self.instrument_status or {}).get(track_id) or {}
        if track is None or status.get("result") not in ("silent", "failed"):
            return ""
        if status.get("key") != (track.instrument.plugin_path, track.instrument.plugin_state or ""):
            return ""
        return status.get("why", "")

    PATTERN_COLOURS = ("#d98f4a", "#4ab0d9", "#b36bd9", "#6bd98a", "#d9c24a", "#d96b8a")
    #: The grids a pattern may use, as notes to a whole note.
    PATTERN_DIVISIONS = (4, 8, 16, 32)
    MAX_PATTERN_BARS = 16

    def add_beat_track(self, name: str = "Vocal percussion") -> Track:
        """A track for painted drum patterns rather than recorded singing.

        No score part, since there is nothing written to sing against, and no
        guide tone for the same reason. Vocal percussion is already kept off
        the choir bus, so that routing comes for free.

        Named as Add track names it. The old default, "Beat Box", was the Beat
        Box tab's name too, and the Pitch tab then titled a take "Beat Box".
        """
        self.session.begin("add beat track")
        track = Track(
            id=new_id("trk"), name=name, role=PartRole.VOCAL_PERCUSSION,
            color=self.PATTERN_COLOURS[0], kind="beat",
        )
        track.guide_enabled = False
        self.project.tracks.append(track)
        self.session.commit("tracks")
        self.emit("project")
        return track

    def create_pattern(self, name: str = "", bars: int = 1):
        from .model import Pattern

        self.session.begin("new pattern")
        index = len(self.project.patterns)
        # Numbered among the drum patterns, and never a name already taken: the
        # count of every pattern made a first drum pattern "Pattern 3" after two
        # melodies, and after a delete the next one repeated a name in the list.
        drum_count = sum(1 for p in self.project.patterns if getattr(p, "kind", "drums") == "drums")
        pattern = Pattern(
            name=name or self._named(f"Pattern {drum_count + 1}"),
            bars=max(1, min(int(bars), self.MAX_PATTERN_BARS)),
            beats_per_bar=float(self.project.score.tempo_map.beats_per_bar(0)),
            color=self.PATTERN_COLOURS[index % len(self.PATTERN_COLOURS)],
        )
        self.project.patterns.append(pattern)
        self.session.commit("patterns")
        self.emit("patterns")
        return pattern

    def create_note_pattern(self, name: str = "", bars: int = 2):
        """A melodic pattern (melody, bass line, chords) for instrument tracks: write
        it in the piano roll, paint it on an instrument track's lane, and every
        copy plays the edit. One undo step."""
        from .model import Pattern

        self.session.begin("new melody pattern")
        index = len(self.project.patterns)
        count = sum(1 for p in self.project.patterns if getattr(p, "kind", "drums") == "notes")
        pattern = Pattern(
            name=name or self._named(f"Melody {count + 1}"), kind="notes",
            bars=max(1, min(int(bars), self.MAX_PATTERN_BARS)),
            beats_per_bar=float(self.project.score.tempo_map.beats_per_bar(0)),
            color=self.PATTERN_COLOURS[index % len(self.PATTERN_COLOURS)],
        )
        self.project.patterns.append(pattern)
        self.session.commit("patterns")
        self.emit("patterns")
        return pattern

    def clone_pattern(self, pattern_id: str):
        """FL's "make unique": a copy to change without touching the original."""
        import copy as _copy

        from .model import Note

        source = self.project.pattern_by_id(pattern_id)
        if source is None:
            return None
        self.session.begin("clone pattern")
        twin = _copy.deepcopy(source)
        twin.id = new_id("pat")
        twin.name = self._named(f"{source.name} copy")
        twin.notes = [Note(start_beat=n.start_beat, end_beat=n.end_beat, pitch=n.pitch,
                           velocity=n.velocity) for n in source.notes]
        for hit in twin.hits:              # its own hits, as Make unique gives them
            hit.id = new_id("hit")
        index = len(self.project.patterns)
        twin.color = self.PATTERN_COLOURS[index % len(self.PATTERN_COLOURS)]
        self.project.patterns.append(twin)
        self.session.commit("patterns")
        self.emit("patterns")
        return twin

    # -- the co-writer, for drums ---------------------------------------------
    def _named(self, name: str) -> str:
        """``name``, or ``name 2``, ``name 3``... if a pattern already has it."""
        taken = {p.name for p in self.project.patterns}
        if name not in taken:
            return name
        n = 2
        while f"{name} {n}" in taken:
            n += 1
        return f"{name} {n}"

    def _add_idea(self, idea):
        idea.name = self._named(idea.name)
        idea.color = self.PATTERN_COLOURS[len(self.project.patterns) % len(self.PATTERN_COLOURS)]
        idea.bars = max(1, min(int(idea.bars), self.MAX_PATTERN_BARS))
        self.project.patterns.append(idea)
        return idea

    def cowrite_pattern(self, pattern_id: str, kind: str, *, seed: int = 0, into_id: str = "",
                        beats: int = 1, bars: int = 0):
        """A new pattern from the co-writer: a variant, fill, build-up, break-down,
        or the way from this pattern into ``into_id``. One undo step; the source
        pattern is left as it was. Returns the new pattern, or None."""
        from ..compose import drum_cowriter as D

        source = self.project.pattern_by_id(pattern_id)
        into = self.project.pattern_by_id(into_id) if into_id else None
        if source is None or source.kind != "drums" or kind not in D.KINDS:
            return None
        idea = D.make(source, kind, seed, into=into, beats=beats, bars=bars)
        self.session.begin(f"co-writer: {D.KINDS[kind].lower()}")
        self._add_idea(idea)
        self.session.commit("patterns")
        self.emit("patterns")
        return idea

    def _next_block(self, clip):
        """The block that plays next on the same track after ``clip``, if any."""
        later = [c for c in self.project.pattern_clips
                 if c.track_id == clip.track_id and c.id != clip.id and c.start_beat >= clip.end_beat - 1e-6]
        return min(later, key=lambda c: c.start_beat) if later else None

    def cowrite_after_clip(self, clip_id: str, kind: str, *, seed: int = 0):
        """The co-writer while assembling the song, on one block of drums.

        * a variant, half-time, build-up or break-down goes right after the
          block (as far as the next block on the track, if that is nearer);
        * a fill takes over the block's last bar -- the bar it really plays
          there, with its fill -- or goes after a one-bar block;
        * a transition leads into the next block: it fills the gap before it
          (up to four bars), or takes over this block's last bar when they touch.

        One undo step. Returns (pattern, placement); placement is None when there
        was no room for it, and the pattern is made anyway, to be painted by hand.
        """
        from ..compose import drum_cowriter as D

        clip = self.project.pattern_clip_by_id(clip_id)
        source = self.project.pattern_by_id(clip.pattern_id) if clip is not None else None
        if source is None or source.kind != "drums" or kind not in D.KINDS:
            return None
        per = float(max(1, int(round(source.beats_per_bar))))
        nxt = self._next_block(clip)
        into = self.project.pattern_by_id(nxt.pattern_id) if nxt is not None else None
        # The bar of the pattern that plays last in this block.
        played = max(0.0, clip.length_beats - per)
        last_bar = int((played % max(per, source.length_beats)) // per)
        take_last_bar = clip.length_beats >= 2 * per - 1e-6
        with self.session.group(f"co-writer: {D.KINDS[kind].lower()}", reason="patterns"):
            self.session.begin("co-writer: drums")
            start, room = clip.end_beat, None
            if kind == "fill":
                idea = D.fill(D.bar_of(source, last_bar, source.name), beats=1, seed=seed)
                if take_last_bar:
                    clip.length_beats -= per
                    start = clip.end_beat
            elif kind == "transition":
                gap = (nxt.start_beat - clip.end_beat) if nxt is not None else 0.0
                if nxt is not None and gap >= per - 1e-6:
                    bars = int(min(4, gap // per))
                    idea, _why = D.transition(source, into, seed, bars, from_bar=last_bar)
                    start = nxt.start_beat - bars * per
                else:
                    idea, _why = D.transition(source, into, seed, 1, from_bar=last_bar)
                    if take_last_bar:
                        clip.length_beats -= per
                        start = clip.end_beat
            else:
                idea = D.make(source, kind, seed)
            self._add_idea(idea)
            length = idea.length_beats
            blocker = self._next_block(clip)
            if blocker is not None and blocker.start_beat < start + length - 1e-6:
                room = blocker.start_beat - start
                length = room if room >= per - 1e-6 else 0.0
            placement = None
            if length > 0:
                from .model import PatternClip

                placement = PatternClip(track_id=clip.track_id, pattern_id=idea.id,
                                        start_beat=max(0.0, start), length_beats=length)
                self.project.pattern_clips.append(placement)
            self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("co-writer drums")
        return idea, placement

    def set_pattern_bars(self, pattern_id: str, bars: int) -> bool:
        bars = max(1, min(int(bars), self.MAX_PATTERN_BARS))

        def run(pattern):
            if pattern.bars == bars:
                return False
            pattern.bars = bars
            return True

        return self._pattern_edit(pattern_id, "pattern length", run)

    def _pattern_edit(self, pattern_id: str, label: str, run) -> bool:
        """One undoable change to a pattern -- or, if nothing changed, nothing.

        Every placement of the pattern plays the edit. There is no invalidation
        to do by hand: ``Renderer.track_key`` digests each pattern along with
        its placements, so the changed content is a cache miss on its own.
        """
        pattern = self.project.pattern_by_id(pattern_id)
        if pattern is None:
            return False
        self.session.begin(label)
        if not run(pattern):
            self.session.cancel()
            return False
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render(label)
        return True

    def rename_pattern(self, pattern_id: str, name: str) -> bool:
        name = (name or "").strip()

        def run(pattern) -> bool:
            if not name or pattern.name == name:
                return False
            pattern.name = name
            return True

        return self._pattern_edit(pattern_id, "rename pattern", run)

    def set_pattern_grid(self, pattern_id: str, *, division=None, strength=None,
                         swing=None, bars=None) -> bool:
        """Change how a pattern is quantized, or how long it is.

        Nothing about the hits is rewritten. Quantizing is applied on playback,
        and a pattern made shorter hides its later hits rather than losing them.
        """
        def run(pattern) -> bool:
            before = (pattern.grid_division, pattern.strength, pattern.swing, pattern.bars)
            if division is not None and int(division) in self.PATTERN_DIVISIONS:
                pattern.grid_division = int(division)
            if strength is not None:
                pattern.strength = float(np.clip(float(strength), 0.0, 1.0))
            if swing is not None:
                pattern.swing = float(np.clip(float(swing), -0.5, 0.5))
            if bars is not None:
                pattern.bars = max(1, min(int(bars), self.MAX_PATTERN_BARS))
            return (pattern.grid_division, pattern.strength,
                    pattern.swing, pattern.bars) != before

        return self._pattern_edit(pattern_id, "pattern grid", run)

    def hits_on_step(self, pattern, lane: str, step: int, columns=None) -> list:
        """The hits of one drum that play in one column of the editor.

        A column is a step of the pattern's grid, or -- in a beat with a grid of
        its own (``pattern.beat_grids``) -- a third of a triplet beat, an eighth
        of a 32nd-note fill.
        """
        from ..dsp.patterns import cell_of, cells, in_span

        columns = columns if columns is not None else cells(pattern)
        return [
            h for h in pattern.hits
            if h.lane == lane and in_span(pattern, h.beat)
            and cell_of(pattern, h.beat, columns) == step
        ]

    def toggle_step(self, pattern_id: str, lane: str, step: int,
                    velocity: float = 1.0) -> bool:
        """Paint a hit on a step, or rub out whatever is there.

        A painted hit is a hit performed exactly on its line -- on the *swung*
        line, if the pattern swings. Rubbing out removes every hit of that drum
        on the step, so a doubled hit from a take goes in one click.
        """
        pattern = self.project.pattern_by_id(pattern_id)
        if pattern is None or lane not in pattern.lane_ids():
            return False
        on = not self.hits_on_step(pattern, lane, int(step))
        return self._paint(pattern_id, lane, [int(step)], on, velocity, "toggle step")

    def set_steps(self, pattern_id: str, lane: str, steps, on: bool,
                  velocity: float = 1.0) -> bool:
        """Paint or rub out a run of steps on one drum, as a single undo step.

        What a drag across the grid commits on release. One gesture, one undo
        step, the rule every drag in this app follows -- toggling each cell as
        the mouse crossed it would leave a drag across a bar as sixteen steps
        to undo.
        """
        pattern = self.project.pattern_by_id(pattern_id)
        if pattern is None or lane not in pattern.lane_ids():
            return False
        return self._paint(pattern_id, lane, steps, on, velocity, "paint steps")

    def _paint(self, pattern_id: str, lane: str, steps, on: bool, velocity: float,
               label: str) -> bool:
        from ..dsp.patterns import cell_line, cells
        from .model import DrumHit

        wanted = sorted({int(s) for s in steps})

        def run(pattern) -> bool:
            columns = cells(pattern)
            changed = False
            for step in wanted:
                if not 0 <= step < len(columns):
                    continue
                present = {h.id for h in self.hits_on_step(pattern, lane, step, columns)}
                if on and not present:
                    pattern.hits.append(DrumHit(
                        beat=cell_line(pattern, step, columns), lane=lane,
                        velocity=float(np.clip(velocity, 0.05, 1.0)),
                    ))
                    changed = True
                elif not on and present:
                    pattern.hits = [h for h in pattern.hits if h.id not in present]
                    changed = True
            return changed

        return self._pattern_edit(pattern_id, label, run)

    #: How finely one beat of a pattern can be cut on its own: a beat of
    #: triplets, of triplet eighths, of sixteenths or of 32nds.
    BEAT_GRIDS = (3, 4, 6, 8)

    def set_pattern_beat_grid(self, pattern_id: str, beat: int, per_beat: int | None) -> bool:
        """Give one beat a grid of its own (a triplet, a fast fill), or take it away.

        ``per_beat`` of None, or the pattern's own grid, puts the beat back on
        the pattern's grid. The hits are not moved: they are performed where
        they were and only snap to the new lines.
        """
        def run(pattern) -> bool:
            if not 0 <= int(beat) < int(np.ceil(pattern.length_beats)):
                return False
            grids = dict(pattern.beat_grids or {})
            own = max(1, int(round(pattern.grid_division / 4)))
            if per_beat is None or int(per_beat) == own:
                if int(beat) not in grids:
                    return False
                grids.pop(int(beat))
            else:
                if int(per_beat) not in self.BEAT_GRIDS or grids.get(int(beat)) == int(per_beat):
                    return False
                grids[int(beat)] = int(per_beat)
            pattern.beat_grids = grids
            return True

        return self._pattern_edit(pattern_id, "beat grid", run)

    # -- the rows of a pattern ---------------------------------------------
    @staticmethod
    def _own_lanes(pattern) -> None:
        """Give a pattern lanes of its own before one is changed.

        Older patterns have none and play the four built-in drums; the first
        rename, move or new sound writes those four down so they can change.
        """
        from ..dsp import drums
        from .model import DrumLane

        if not pattern.lanes:
            pattern.lanes = [DrumLane(id=lane, name=drums.label(lane), category=lane)
                             for lane in drums.LANES]

    def add_lane(self, pattern_id: str, category: str = "snare", name: str = "") -> str:
        """A new, empty row playing the built-in sound of its kind. Returns its id."""
        from ..dsp import drums
        from .model import DrumLane

        made: list[str] = []

        def run(pattern) -> bool:
            self._own_lanes(pattern)
            taken = {lane.id for lane in pattern.lanes}
            lane_id, n = category, 2
            while lane_id in taken:
                lane_id, n = f"{category}_{n}", n + 1
            pattern.lanes.append(DrumLane(
                id=lane_id, name=(name or "").strip() or drums.label(category),
                category=category, pitched=category in ("bass", "tone"),
            ))
            made.append(lane_id)
            return True

        return made[0] if self._pattern_edit(pattern_id, "add sound", run) else ""

    def rename_lane(self, pattern_id: str, lane: str, name: str) -> bool:
        name = (name or "").strip()

        def run(pattern) -> bool:
            if not name or lane not in pattern.lane_ids():
                return False
            self._own_lanes(pattern)
            row = pattern.lane(lane)
            if row.name == name:
                return False
            row.name = name
            return True

        return self._pattern_edit(pattern_id, "rename sound", run)

    def move_lane(self, pattern_id: str, lane: str, delta: int) -> bool:
        def run(pattern) -> bool:
            self._own_lanes(pattern)
            ids = [row.id for row in pattern.lanes]
            if lane not in ids:
                return False
            at = ids.index(lane)
            to = max(0, min(len(ids) - 1, at + int(delta)))
            if to == at:
                return False
            row = pattern.lanes.pop(at)
            pattern.lanes.insert(to, row)
            return True

        return self._pattern_edit(pattern_id, "move sound", run)

    def merge_lane(self, pattern_id: str, lane: str, into: str) -> bool:
        """Fold one sound into another: its hits play the other's sample.

        For when the transcriber heard two kicks where the singer meant one.
        The row and its sample go; a hit that would land on top of one already
        there is dropped rather than doubled.
        """
        from ..dsp.patterns import cell_of, cells

        def run(pattern) -> bool:
            ids = pattern.lane_ids()
            if lane == into or lane not in ids or into not in ids:
                return False
            self._own_lanes(pattern)
            columns = cells(pattern)
            taken = {cell_of(pattern, h.beat, columns) for h in pattern.hits if h.lane == into}
            kept = []
            for hit in pattern.hits:
                if hit.lane == lane:
                    if cell_of(pattern, hit.beat, columns) in taken:
                        continue
                    hit.lane = into
                kept.append(hit)
            pattern.hits = kept
            pattern.lanes = [row for row in pattern.lanes if row.id != lane]
            pattern.sounds = [s for s in pattern.sounds if s.lane != lane]
            return True

        return self._pattern_edit(pattern_id, "merge sounds", run)

    def delete_lane(self, pattern_id: str, lane: str) -> bool:
        """Remove a row: its hits and its sample go with it."""
        def run(pattern) -> bool:
            if lane not in pattern.lane_ids() or len(pattern.lane_ids()) <= 1:
                return False
            self._own_lanes(pattern)
            pattern.lanes = [row for row in pattern.lanes if row.id != lane]
            pattern.hits = [h for h in pattern.hits if h.lane != lane]
            pattern.sounds = [s for s in pattern.sounds if s.lane != lane]
            return True

        return self._pattern_edit(pattern_id, "delete sound", run)

    def set_drum_sound(self, pattern_id: str, lane: str, *, polish=None, gain_db=None) -> bool:
        """Turn the clean-up of a recorded sound on or off, or change its level."""
        def run(pattern) -> bool:
            sound = pattern.sound_for(lane)
            if sound is None:
                return False
            before = (sound.polish, sound.gain_db)
            if polish is not None:
                sound.polish = bool(polish)
            if gain_db is not None:
                sound.gain_db = float(np.clip(float(gain_db), -36.0, 12.0))
            return (sound.polish, sound.gain_db) != before

        return self._pattern_edit(pattern_id, "drum sound", run)

    def set_hits(self, pattern_id: str, hit_ids, *, velocity=None, pitch=None,
                 nudge_pitch=None, lane=None, length=None, checked: bool = False) -> bool:
        """Change several hits at once: how hard, which note, or which sound.

        Giving a hit another sound, or ``checked``, says it has been looked at:
        it is no longer marked as one the transcriber was unsure of.
        """
        chosen = set(hit_ids)

        def run(pattern) -> bool:
            if lane is not None and lane not in pattern.lane_ids():
                return False
            changed = False
            for hit in pattern.hits:
                if hit.id not in chosen:
                    continue
                before = (hit.velocity, hit.pitch, hit.lane, hit.confidence, hit.length)
                if checked or lane is not None:
                    hit.confidence = 1.0
                if velocity is not None:
                    hit.velocity = float(np.clip(float(velocity), 0.05, 1.0))
                if pitch is not None:
                    hit.pitch = float(np.clip(float(pitch), -36.0, 36.0))
                if nudge_pitch is not None:
                    hit.pitch = float(np.clip(hit.pitch + float(nudge_pitch), -36.0, 36.0))
                if lane is not None:
                    hit.lane = lane
                if length is not None:
                    hit.length = float(max(0.0, float(length)))
                changed |= (hit.velocity, hit.pitch, hit.lane, hit.confidence, hit.length) != before
            return changed

        return self._pattern_edit(pattern_id, "edit hits", run)

    def set_hit_velocity(self, pattern_id: str, hit_id: str, velocity: float) -> bool:
        value = float(np.clip(float(velocity), 0.05, 1.0))

        def run(pattern) -> bool:
            hit = next((h for h in pattern.hits if h.id == hit_id), None)
            if hit is None or abs(hit.velocity - value) < 1e-6:
                return False
            hit.velocity = value
            return True

        return self._pattern_edit(pattern_id, "hit velocity", run)

    def clear_pattern(self, pattern_id: str) -> bool:
        def run(pattern) -> bool:
            if not pattern.hits:
                return False
            pattern.hits = []
            return True

        return self._pattern_edit(pattern_id, "clear pattern", run)

    def delete_pattern(self, pattern_id: str) -> bool:
        """Remove a pattern and every place it has been painted."""
        if self.project.pattern_by_id(pattern_id) is None:
            return False
        self.session.begin("delete pattern")
        self.project.patterns = [p for p in self.project.patterns if p.id != pattern_id]
        self.project.pattern_clips = [
            c for c in self.project.pattern_clips if c.pattern_id != pattern_id
        ]
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern deleted")
        return True

    def paint_pattern(self, track_id: str, pattern_id: str, start_beat: float,
                      length_beats: float | None = None):
        """Place a pattern in the playlist, one pass long unless told otherwise."""
        from .model import PatternClip

        pattern = self.project.pattern_by_id(pattern_id)
        if self.project.track_by_id(track_id) is None or pattern is None:
            return None
        length = pattern.length_beats if length_beats is None else float(length_beats)
        if length <= 0:
            return None
        self.session.begin("paint pattern")
        clip = PatternClip(
            track_id=track_id, pattern_id=pattern_id,
            start_beat=max(0.0, float(start_beat)), length_beats=length,
        )
        self.project.pattern_clips.append(clip)
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern painted")
        return clip

    def move_pattern_clips(self, clip_ids, delta_beats: float,
                           to_track: str | None = None) -> bool:
        ids = set(clip_ids)
        clips = [c for c in self.project.pattern_clips if c.id in ids]
        if not clips:
            return False
        if to_track is not None and self.project.track_by_id(to_track) is None:
            return False
        # Never past the start of the song, and the group moves together.
        delta = max(float(delta_beats), -min(c.start_beat for c in clips))
        retracks = to_track is not None and any(c.track_id != to_track for c in clips)
        if abs(delta) < 1e-9 and not retracks:
            return False
        self.session.begin("move pattern")
        for clip in clips:
            clip.start_beat += delta
            if to_track is not None:
                clip.track_id = to_track
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern moved")
        return True

    def resize_pattern_clip(self, clip_id: str, length_beats: float) -> bool:
        """Stretch a placement: longer loops the pattern, shorter cuts it off."""
        clip = self.project.pattern_clip_by_id(clip_id)
        if clip is None:
            return False
        length = max(0.25, float(length_beats))
        if abs(length - clip.length_beats) < 1e-9:
            return False
        self.session.begin("resize pattern")
        clip.length_beats = length
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern resized")
        return True

    def delete_pattern_clips(self, clip_ids) -> int:
        ids = set(clip_ids)
        doomed = [c for c in self.project.pattern_clips if c.id in ids]
        if not doomed:
            return 0
        self.session.begin("delete pattern clips")
        self.project.pattern_clips = [
            c for c in self.project.pattern_clips if c.id not in ids
        ]
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern clips deleted")
        return len(doomed)

    def mute_pattern_clips(self, clip_ids, mute: bool) -> bool:
        ids = set(clip_ids)
        clips = [c for c in self.project.pattern_clips if c.id in ids and c.mute != bool(mute)]
        if not clips:
            return False
        self.session.begin("mute pattern")
        for clip in clips:
            clip.mute = bool(mute)
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern muted")
        return True

    def make_pattern_unique(self, clip_id: str):
        """Give one placement a private copy of its pattern.

        Every other placement is an instance of the same pattern, which is the
        point -- but it means one bar can never be varied on its own. This is
        FL's "make unique": the copy starts identical and edits to it touch only
        this placement.
        """
        import copy

        clip = self.project.pattern_clip_by_id(clip_id)
        source = self.project.pattern_by_id(clip.pattern_id) if clip else None
        if clip is None or source is None:
            return None
        self.session.begin("make pattern unique")
        twin = copy.deepcopy(source)
        twin.id = new_id("pat")
        twin.name = self._named(f"{source.name} copy")   # as Clone names it, and never twice
        for hit in twin.hits:
            hit.id = new_id("hit")
        index = len(self.project.patterns)
        twin.color = self.PATTERN_COLOURS[index % len(self.PATTERN_COLOURS)]
        self.project.patterns.append(twin)
        clip.pattern_id = twin.id
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("pattern made unique")
        return twin

    def _blocks_from_hits(self, hits, audio_start_beat: float, first_beat: float,
                          total_bars: int, name: str) -> list:
        """``hits`` as consecutive patterns, each at most MAX_PATTERN_BARS bars.

        A pattern is capped at 16 bars and :func:`hits_to_pattern` keeps only the
        hits inside a pattern's span, so a longer performance did not merely
        stop playing past the cap -- those hits were never put in a pattern at
        all, while the recording that still held them was muted. A 20-bar pass
        came out as one 16-bar pattern holding 64 of its 80 hits, with the track
        silent from bar 17 and nothing said. Laid end to end nothing is lost,
        and a performance that fits is still exactly one pattern.

        ``audio_start_beat`` is the beat the analysed audio's first sample sits
        at, as :func:`hits_to_pattern` means it.
        """
        from ..dsp.patterns import hits_to_pattern

        tm = self.project.score.tempo_map
        cap = max(1, int(self.MAX_PATTERN_BARS))
        first_bar, _ = tm.beat_to_bar(first_beat)
        blocks = []
        for index, bar in enumerate(range(0, max(1, int(total_bars)), cap)):
            start = float(tm.bar_to_beat(first_bar + bar))
            pattern = hits_to_pattern(
                hits, tm, audio_start_beat, start,
                min(cap, int(total_bars) - bar),
                float(tm.beats_per_bar(first_bar + bar)),
                name=name if index == 0 else f"{name} {index + 1}",
            )
            blocks.append((pattern, start))
        return blocks

    def _pattern_for_take(self, take, *, start_beat: float | None = None,
                          bars: int | None = None):
        """Detect a beatbox take into ``[(pattern, start beat), ...]``.

        More than one when the performance is longer than a pattern may be; see
        :meth:`_blocks_from_hits`.

        Adds nothing to the project and opens no undo step -- the callers do,
        so that a recording can make its take and its pattern as one step
        instead of nesting one transaction inside another.

        Latency is removed before detection, exactly as a clip trims it with
        ``source_start``. Left in, every hit would be detected late by the
        round trip -- tens of milliseconds, a real share of a sixteenth --
        before quantizing had even been asked for.
        """
        from ..dsp import beatbox

        audio, sample_rate = self.renderer.take_audio(take.id)
        latency = max(0, int(take.latency_samples))
        audio = audio[latency:] if latency < len(audio) else audio[:0]
        hits = beatbox.detect_hits(audio, sample_rate)

        tm = self.project.score.tempo_map
        section = self.project.section_by_id(take.section_id) if take.section_id else None
        if start_beat is None:
            start_beat = section.start_beat if section else max(0.0, take.start_beat)
        bar, _ = tm.beat_to_bar(start_beat)
        per_bar = float(tm.beats_per_bar(bar))
        if bars is None:
            if section is not None:
                span = section.end_beat - section.start_beat
            else:
                span = tm.time_to_beat(
                    tm.beat_to_time(take.start_beat) + take.duration
                ) - start_beat
            bars = int(np.ceil(max(per_bar, span) / per_bar - 1e-6))

        index = len(self.project.patterns)
        blocks = self._blocks_from_hits(
            hits, take.start_beat, float(start_beat), max(1, int(bars)),
            name=f"Beat {index + 1}",
        )
        for offset, (pattern, _start) in enumerate(blocks):
            pattern.source_take_id = take.id
            pattern.color = self.PATTERN_COLOURS[
                (index + offset) % len(self.PATTERN_COLOURS)
            ]
        return blocks

    def _place_new_pattern(self, track_id: str, pattern, start_beat: float):
        """Paint a freshly detected pattern, muting whatever it replaces.

        The newest take of a section is the one that sounds, for drums as for
        singing. An older placement underneath is muted rather than deleted:
        deleting it would throw away a take someone may want back.
        """
        from .model import PatternClip

        start = max(0.0, float(start_beat))
        end = start + pattern.length_beats
        for older in self.project.pattern_clips:
            if older.track_id == track_id and older.start_beat < end and older.end_beat > start:
                older.mute = True
        placement = PatternClip(
            track_id=track_id, pattern_id=pattern.id,
            start_beat=start, length_beats=pattern.length_beats,
        )
        self.project.pattern_clips.append(placement)
        return placement

    def pattern_from_take(self, take_id: str, *, start_beat: float | None = None,
                          bars: int | None = None, paint: bool = True):
        """Detect a beatbox take and turn it into a pattern.

        The take is kept, not consumed, so it can be detected again with other
        settings. Returns ``(pattern, placement)`` -- the first of them when the
        performance was too long for one pattern and became several, all made and
        placed in the one undo step; the placement is ``None`` when ``paint`` is
        off.
        """
        take = self.project.take_by_id(take_id)
        if take is None:
            return None
        blocks = self._pattern_for_take(take, start_beat=start_beat, bars=bars)

        self.session.begin("beatbox pattern")
        placements = []
        for pattern, begins in blocks:
            self.project.patterns.append(pattern)
            placements.append(
                self._place_new_pattern(take.track_id, pattern, begins) if paint else None
            )
        self.session.commit("patterns")
        self.emit("patterns")
        self.request_render("beatbox pattern")
        return blocks[0][0], placements[0]

    # -- transcribing a beatbox take ------------------------------------------
    def _transcribed_blocks(self, audio, sample_rate: int, *, take_id: str, slice_start: float,
                            start_beat: float, name: str):
        """A beatbox performance as ``[(pattern, start beat), ...]``: every sound its
        own lane with its own sample, each hit with its velocity (and, on a hummed
        line, its note and length), the swing and the per-beat grids it was played
        in. Touches nothing in the project.

        ``audio`` is what was performed, ``slice_start`` where it begins in its
        take (seconds; samples are stored as take times), ``start_beat`` the song
        beat its first sample sits at.

        The song's tempo is kept when the singer performed to it; otherwise the
        pattern is written in the singer's own beat, which is followed through any
        drift, and the pattern records that tempo so the song can be set to it.
        """
        from ..dsp import beatbox_transcribe as bt
        from .model import DrumHit, DrumLane, DrumSound, Pattern

        tm = self.project.score.tempo_map
        origin = tm.beat_to_time(float(start_beat))

        def song_beats(seconds):
            return np.asarray([tm.time_to_beat(origin + float(t)) for t in np.atleast_1d(seconds)])

        first_bar, _ = tm.beat_to_bar(max(0.0, float(start_beat)))
        per_bar = int(round(tm.beats_per_bar(first_bar))) or 4
        result = bt.transcribe(audio, sample_rate, song_beats=song_beats, beats_per_bar=per_bar)
        if not result.hits or result.timing is None:
            return None
        timing = result.timing
        if timing.from_song:
            lowest = min(h.beat for h in result.hits)
            bar, _ = tm.beat_to_bar(max(0.0, lowest + 0.125))
            place = float(tm.bar_to_beat(bar))
            offset = place                          # pattern beat = song beat - place
        else:
            # The singer's own beats, bar one at the bar the take starts in.
            place = float(tm.bar_to_beat(first_bar))
            offset = 0.0

        def beat_of(seconds: float) -> float:
            if timing.from_song:
                return float(song_beats(seconds)[0])
            return float(bt.beats_at([seconds], timing.beat_times)[0] - timing.beat_offset)

        lanes = []
        sounds = []
        used: set[str] = set()
        for sound in result.sounds:
            # The first sound of each kind keeps the kind's own name as its id
            # ("kick"), so a transcribed pattern reads like a hand-made one to
            # everything that knows the four built-in drums.
            key, n = sound.category, 1
            while key in used:
                n += 1
                key = f"{sound.category}_{n}"
            used.add(key)
            lane = DrumLane(id=key, name=sound.name, category=sound.category,
                            pitched=bool(sound.pitched and sound.category in ("bass", "tone")))
            lanes.append(lane)
            base = 69.0 + 12.0 * np.log2(sound.base_hz / 440.0) if sound.base_hz > 0 else 0.0
            sounds.append(DrumSound(
                lane=lane.id, take_id=take_id,
                start=float(slice_start) + sound.sample[0], end=float(slice_start) + sound.sample[1],
                gain_db=float(sound.gain_db), polish=True, base_pitch=float(base) if lane.pitched else 0.0,
            ))
        # The loudest sound plays at full level; the rest keep their balance to it.
        top_gain = max((snd.gain_db for snd in sounds), default=0.0)
        for snd in sounds:
            snd.gain_db = round(float(snd.gain_db - top_gain), 2)
        lane_of = {sound.index: lanes[i].id for i, sound in enumerate(result.sounds)}
        base_of = {lanes[i].id: sounds[i].base_pitch for i in range(len(lanes))}

        hits = []
        for hit in result.hits:
            beat = hit.beat - offset
            lane_id = lane_of[hit.sound]
            pitch = 0.0
            length = 0.0
            if base_of.get(lane_id) and hit.pitch_hz > 0:
                pitch = float(69.0 + 12.0 * np.log2(hit.pitch_hz / 440.0) - base_of[lane_id])
            if hit.tone:
                length = max(0.05, beat_of(hit.end) - offset - beat)
            hits.append((beat, DrumHit(beat=beat, lane=lane_id, velocity=float(hit.velocity),
                                       pitch=round(pitch, 2), length=round(length, 4),
                                       confidence=1.0 if hit.tone else round(float(hit.confidence), 2))))
        last = max(b + h.length for b, h in hits)
        total_bars = int(np.floor(max(0.0, last) / per_bar)) + 1
        cap = max(1, int(self.MAX_PATTERN_BARS))
        blocks = []
        for index, bar in enumerate(range(0, total_bars, cap)):
            bars = min(cap, total_bars - bar)
            begin = bar * per_bar
            pattern = Pattern(
                name=name if index == 0 else f"{name} {index + 1}", bars=bars,
                beats_per_bar=float(per_bar), grid_division=int(timing.division), strength=1.0,
                swing=float(timing.swing), source_take_id=take_id,
                lanes=[DrumLane(id=l.id, name=l.name, category=l.category, pitched=l.pitched) for l in lanes],
                performed_bpm=0.0 if timing.from_song else round(float(timing.bpm), 1),
            )
            span = bars * per_bar
            for beat, hit in hits:
                local = beat - begin
                # A hit sung a hair before the next block's downbeat belongs to that block.
                if -0.125 < local < span - 0.125:
                    pattern.hits.append(DrumHit(beat=local, lane=hit.lane, velocity=hit.velocity,
                                                pitch=hit.pitch, length=hit.length,
                                                confidence=hit.confidence))
            # The grids are keyed by the transcription's beats; the pattern's
            # beat 0 is ``offset`` of those, and this block starts ``begin`` in.
            shifted = {int(round(int(k) - offset)) - begin: int(v)
                       for k, v in timing.beat_grids.items()}
            pattern.beat_grids = {k: v for k, v in shifted.items() if 0 <= k < span}
            for sound in sounds:
                pattern.set_sound(DrumSound(**sound.__dict__))
            blocks.append((pattern, place + begin))
        return blocks

    def _beatbox_for_clip(self, clip):
        """Transcribe a clip's beatboxing into [(pattern, start beat), ...], or None.

        Touches nothing in the project. Detection runs on the clip's own audio,
        which already has the take's latency and any trims taken off; see
        :meth:`_transcribed_blocks` for what comes back.
        """
        audio = self.renderer.clip_source(clip)
        if audio.size == 0:
            return None
        return self._transcribed_blocks(
            audio, self.renderer.sample_rate, take_id=clip.take_id,
            slice_start=float(clip.source_start), start_beat=float(clip.start_beat),
            name=f"{clip.name or 'Beatbox'} drums",
        )

    def converted_from(self, clip) -> list:
        """The drum blocks a clip was already converted into, earliest first.

        Blocks on the clip's own track, over its stretch of the song, playing a
        pattern made from its take. Converting such a clip again stacked a
        second identical copy on top of the first -- the drums doubled, twice
        as loud, under two patterns of the same name.
        """
        if clip is None:
            return []
        end = self.project.clip_end_beat(clip)
        made = {p.id for p in self.project.patterns
                if p.source_take_id and p.source_take_id == clip.take_id}
        found = [c for c in self.project.pattern_clips
                 if c.pattern_id in made and c.track_id == clip.track_id
                 and c.start_beat < end - 1e-6 and c.end_beat > clip.start_beat + 1e-6]
        return sorted(found, key=lambda c: c.start_beat)

    def _apply_beatbox(self, clip, blocks):
        """Put a clip's converted patterns on its own track and mute the clip."""
        from .model import PatternClip

        placements = []
        for pattern, start in blocks:
            # Two takes both called "Take 1" (on two tracks) made two "Take 1 drums".
            pattern.name = self._named(pattern.name)
            pattern.color = self.PATTERN_COLOURS[
                len(self.project.patterns) % len(self.PATTERN_COLOURS)
            ]
            self.project.patterns.append(pattern)
            placement = PatternClip(
                track_id=clip.track_id, pattern_id=pattern.id,
                start_beat=max(0.0, float(start)), length_beats=pattern.length_beats,
            )
            self.project.pattern_clips.append(placement)
            placements.append(placement)
        # Muted rather than deleted, so one undo brings the recording back, and
        # the take is still there to convert again with other settings.
        clip.mute = True
        return placements

    def beatbox_to_convert(self) -> list:
        """Recordings on beat tracks not turned into drums yet, newest first.

        A converted recording is muted and its take is the source of a pattern;
        either one counts as done.
        """
        sources = {p.source_take_id for p in self.project.patterns if p.source_take_id}
        beat_tracks = {t.id for t in self.project.tracks if t.kind == "beat"}
        waiting = [c for c in self.project.clips
                   if c.track_id in beat_tracks and not c.mute and c.take_id not in sources]
        return waiting[::-1]                     # the last one recorded first

    def convert_clip_to_beatbox(self, clip_id: str):
        """Turn a recorded clip into drums on the same track: (pattern, placement).

        The first of them when the beatboxing was long enough to need more than
        one pattern; they are all made and placed in the one undo step.

        A clip already converted is not converted again (see
        :meth:`converted_from`): its existing pattern and block come back, and
        nothing changes. Undo the conversion to make it afresh.
        """
        clip = self.project.clip_by_id(clip_id)
        done = self.converted_from(clip)
        if done:
            return self.project.pattern_by_id(done[0].pattern_id), done[0]
        blocks = self._beatbox_for_clip(clip) if clip is not None else None
        if not blocks:
            return None
        self.session.begin("convert to beatbox")
        placements = self._apply_beatbox(clip, blocks)
        self.session.commit("patterns")
        self.emit("project")
        self.request_render("converted to beatbox")
        return blocks[0][0], placements[0]

    def convert_track_to_beatbox(self, track_id: str) -> int:
        """Convert every audible clip on a track, as one undo step. Returns how many."""
        found = []
        for clip in self.project.clips_on(track_id):
            if clip.mute or self.converted_from(clip):
                continue
            blocks = self._beatbox_for_clip(clip)
            if blocks:
                found.append((clip, blocks))
        if not found:
            return 0
        self.session.begin("convert track to beatbox")
        for clip, blocks in found:
            self._apply_beatbox(clip, blocks)
        self.session.commit("patterns")
        self.emit("project")
        self.request_render("converted to beatbox")
        return len(found)

    def convert_clips_to_beatbox(self, clip_ids) -> int:
        """Convert the chosen clips, as one undo step. Returns how many became drums.

        Clips already converted are left alone (see :meth:`converted_from`).
        """
        wanted = set(clip_ids)
        found = []
        for clip in self.project.clips:
            if clip.id not in wanted or self.converted_from(clip):
                continue
            blocks = self._beatbox_for_clip(clip)
            if blocks:
                found.append((clip, blocks))
        if not found:
            return 0
        self.session.begin("convert to beatbox")
        for clip, blocks in found:
            self._apply_beatbox(clip, blocks)
        self.session.commit("patterns")
        self.emit("project")
        self.request_render("converted to beatbox")
        return len(found)

    # -- beatboxing kept as audio: "processed" ------------------------------
    def beat_view(self, clip_id: str) -> dict | None:
        """What the Beats view draws for a beatbox take kept as audio.

        Each hit says where it was performed (its place in the recording) and
        where it will sound once tightening and any hand move are applied.
        """
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return None
        from ..dsp.render import beat_key

        hits = self.renderer.beat_hits(clip)
        moves = self.renderer.beat_moves(clip)
        rows = []
        for hit, move in zip(hits, moves):
            key = beat_key(clip, hit.time)
            edit = clip.beat_edits.get(key)
            rows.append({
                "key": key,
                "lane": hit.lane,
                "velocity": float(hit.velocity),
                "performed": float(hit.time),
                "sounds_at": float(move.target),
                "start": float(move.start),
                "end": float(move.end),
                "mute": bool(edit.mute) if edit is not None else False,
                "gain_db": float(edit.gain_db) if edit is not None else 0.0,
                "moved": float(edit.time) if edit is not None else 0.0,
            })
        return {
            "hits": rows,
            "quantize": float(clip.beat_quantize),
            "division": int(clip.beat_division),
            "swing": float(clip.beat_swing),
            "duration": self.renderer.clip_source(clip).size / float(
                self.renderer.sample_rate
            ),
        }

    def _beat_edit(self, clip_id: str, label: str, run, merge: bool = False) -> bool:
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return False
        self.session.begin(f"{label} {clip_id}", merge=merge)
        if not run(clip):
            self.session.cancel()
            return False
        clip.prune_beat_edits()
        self.session.commit("clips")
        # A beat edit changes where the hits are *put*, never which audio they
        # were found in, and the detection is keyed on the take and the clip's
        # trim -- so keep it. Dropping it re-ran the onset detector over the whole
        # take on the GUI thread for every notch of the Tighten slider.
        self.invalidate_clip(clip_id, audio_only=True)
        return True

    def set_beat_grid(self, clip_id: str, *, quantize=None, division=None,
                      swing=None) -> bool:
        """How hard the beatboxing is pulled onto the grid, and which grid."""
        def run(clip) -> bool:
            before = (clip.beat_quantize, clip.beat_division, clip.beat_swing)
            if quantize is not None:
                clip.beat_quantize = float(np.clip(float(quantize), 0.0, 1.0))
            if division is not None and int(division) in self.PATTERN_DIVISIONS:
                clip.beat_division = int(division)
            if swing is not None:
                clip.beat_swing = float(np.clip(float(swing), -0.5, 0.5))
            return (clip.beat_quantize, clip.beat_division, clip.beat_swing) != before

        return self._beat_edit(clip_id, "tighten", run, merge=True)

    def move_beat_hit(self, clip_id: str, key: str, seconds: float) -> bool:
        """Slide one hit of the recording earlier or later, by hand."""
        seconds = float(np.clip(float(seconds), -MAX_HIT_SLIDE, MAX_HIT_SLIDE))

        def run(clip) -> bool:
            edit = clip.beat_edit(key)
            if abs(edit.time - seconds) < 1e-6:
                return False
            edit.time = 0.0 if abs(seconds) < 1e-4 else round(seconds, 4)
            return True

        return self._beat_edit(clip_id, "move hit", run)

    def set_beat_hit(self, clip_id: str, key: str, *, gain_db=None, mute=None) -> bool:
        def run(clip) -> bool:
            edit = clip.beat_edit(key)
            before = (edit.gain_db, edit.mute)
            if gain_db is not None:
                edit.gain_db = float(np.clip(float(gain_db), -40.0, 12.0))
            if mute is not None:
                edit.mute = bool(mute)
            return (edit.gain_db, edit.mute) != before

        return self._beat_edit(clip_id, "hit level", run)

    def edit_beat_hit(self, clip_id: str, key: str, *, seconds=None, gain_db=None,
                      mute=None) -> bool:
        """One gesture on one hit -- moved and levelled together, one undo step."""
        def run(clip) -> bool:
            edit = clip.beat_edit(key)
            before = (edit.time, edit.gain_db, edit.mute)
            if seconds is not None:
                moved = float(np.clip(float(seconds), -MAX_HIT_SLIDE, MAX_HIT_SLIDE))
                edit.time = 0.0 if abs(moved) < 1e-4 else round(moved, 4)
            if gain_db is not None:
                edit.gain_db = float(np.clip(float(gain_db), -40.0, 12.0))
            if mute is not None:
                edit.mute = bool(mute)
            return (edit.time, edit.gain_db, edit.mute) != before

        return self._beat_edit(clip_id, "edit hit", run)

    def silence_beat_hit(self, clip_id: str, key: str) -> bool:
        """Take one hit out of the recording, or put it back."""
        clip = self.project.clip_by_id(clip_id)
        held = clip.beat_edits.get(key) if clip is not None else None
        return self.set_beat_hit(clip_id, key, mute=not (held.mute if held else False))

    def reset_beats(self, clip_id: str) -> bool:
        def run(clip) -> bool:
            if not clip.beat_edits and clip.beat_quantize <= 1e-9:
                return False
            clip.beat_edits.clear()
            clip.beat_quantize = 0.0
            return True

        return self._beat_edit(clip_id, "reset beats", run)

    def audition_beat_hit(self, clip_id: str, key: str) -> bool:
        """Play one hit as it sits in the recording."""
        clip = self.project.clip_by_id(clip_id)
        view = self.beat_view(clip_id) if clip is not None else None
        row = next((r for r in view["hits"] if r["key"] == key), None) if view else None
        if row is None:
            return False
        audio = self.renderer.clip_source(clip)
        sr = self.renderer.sample_rate
        lo, hi = int(row["start"] * sr), int(min(row["end"] * sr, audio.size))
        if hi <= lo:
            return False
        self.engine.preview(audio[lo:hi])
        return True

    # -- the beats of one take ---------------------------------------------
    def beats_for_clip(self, clip_id: str):
        """The drums a recorded clip was turned into: ``(pattern, placement)``.

        What the pitch editor's Beats view edits. The placement matters as much
        as the pattern: it is what says where beat one of the pattern sits
        against the recording. One on the clip's own track, and audible, is
        preferred -- that is the one the conversion made.
        """
        clip = self.project.clip_by_id(clip_id)
        if clip is None:
            return None
        made = [p for p in self.project.patterns if p.source_take_id == clip.take_id]
        candidates = [
            c for p in made for c in self.project.pattern_clips if c.pattern_id == p.id
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda c: (
            c.track_id != clip.track_id, c.mute, abs(c.start_beat - clip.start_beat),
        ))
        placement = candidates[0]
        return self.project.pattern_by_id(placement.pattern_id), placement

    def _clamp_beat(self, pattern, beat: float) -> float:
        # Kept inside one pass: a hit dragged past either end would be hidden
        # (see patterns.in_span), which looks exactly like deleting it.
        return float(np.clip(float(beat), 0.0, pattern.length_beats - 1e-6))

    def move_hit(self, pattern_id: str, hit_id: str, *, beat: float | None = None,
                 lane: str | None = None) -> bool:
        """Retime a hit, or give it to another drum -- one drag, one undo step."""

        def run(pattern) -> bool:
            hit = next((h for h in pattern.hits if h.id == hit_id), None)
            if hit is None:
                return False
            before = (hit.beat, hit.lane)
            if beat is not None:
                hit.beat = self._clamp_beat(pattern, beat)
            if lane is not None and lane in pattern.lane_ids():
                hit.lane = lane
            return (hit.beat, hit.lane) != before

        return self._pattern_edit(pattern_id, "move hit", run)

    def delete_hits(self, pattern_id: str, hit_ids) -> bool:
        doomed = set(hit_ids)

        def run(pattern) -> bool:
            kept = [h for h in pattern.hits if h.id not in doomed]
            if len(kept) == len(pattern.hits):
                return False
            pattern.hits = kept
            return True

        return self._pattern_edit(pattern_id, "delete hit", run)

    def add_hit(self, pattern_id: str, beat: float, lane: str,
                velocity: float = 0.9) -> str:
        """A new hit where it was asked for. Returns its id, or "" if none was made."""
        from .model import DrumHit

        pattern = self.project.pattern_by_id(pattern_id)
        if pattern is None or lane not in pattern.lane_ids():
            return ""
        made: list[str] = []

        def run(pattern) -> bool:
            hit = DrumHit(beat=self._clamp_beat(pattern, beat), lane=lane,
                          velocity=float(np.clip(velocity, 0.05, 1.0)))
            pattern.hits.append(hit)
            made.append(hit.id)
            return True

        return made[0] if self._pattern_edit(pattern_id, "add hit", run) else ""

    # -- the kit -----------------------------------------------------------
    def drum_voice(self, pattern_id: str, lane: str) -> np.ndarray:
        """What one drum of a pattern sounds like: the singer's, or the built-in."""
        from ..dsp import drums

        pattern = self.project.pattern_by_id(pattern_id) if pattern_id else None
        sound = pattern.sound_for(lane) if pattern is not None else None
        if sound is not None:
            audio = self.renderer.drum_sound(sound)
            if audio.size:
                return audio
        category = pattern.lane_category(lane) if pattern is not None else lane
        return drums.voice(drums.fallback(category), self.renderer.sample_rate)

    def clear_drum_sound(self, pattern_id: str, lane: str) -> bool:
        """Go back to the built-in sound for one drum."""
        def run(pattern) -> bool:
            if pattern.sound_for(lane) is None:
                return False
            pattern.sounds = [s for s in pattern.sounds if s.lane != lane]
            return True

        return self._pattern_edit(pattern_id, "built-in drum sound", run)

    #: How long a dub listens for, in seconds. One sound, then it stops itself.
    DUB_SECONDS = 1.5

    def _dub_track(self, pattern):
        placed = [c for c in self.project.pattern_clips if c.pattern_id == pattern.id]
        for placement in placed:
            track = self.project.track_by_id(placement.track_id)
            if track is not None:
                return track
        take = self.project.take_by_id(pattern.source_take_id) if pattern.source_take_id else None
        if take is not None and self.project.track_by_id(take.track_id) is not None:
            return self.project.track_by_id(take.track_id)
        for track in self.project.tracks:
            if track.kind == "beat":
                return track
        return self.add_beat_track()

    def start_sound_dub(self, pattern_id: str, lane: str) -> None:
        """Record one drum sound on its own, to replace that drum in the kit.

        No count-in and no section: it listens for a moment from wherever the
        playhead is, keeps the loudest sound it heard, and stops by itself.
        The take is kept like any other, so a sound can always be traced back
        to the recording it was cut from.
        """

        pattern = self.project.pattern_by_id(pattern_id)
        if self._recording_context is not None:
            # Taking over an open take's context turned the take into a dub:
            # it kept one sound and deleted the rest of the recording.
            raise EngineError("already recording -- stop the current take first")
        if pattern is None or lane not in pattern.lane_ids():
            raise EngineError("choose a pattern first")
        if not self.audio.ready:
            raise EngineError("audio is not running -- open Audio Settings first")
        if self.session.folder is None:
            raise EngineError("save the project once before recording")
        track = self._dub_track(pattern)

        beat = max(0.0, self.position_beat)
        frame = self.beat_to_frame(beat)
        self.engine.latency_samples = self.effective_latency_samples
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        raw_path = self.session.audio_dir / f"raw-{stamp}-{new_id('rec')}.wav"
        context = {
            "tracks": [track.id], "section_id": "", "record_beat": beat,
            "start_beat": beat, "raw_path": raw_path, "stamp": stamp,
            "dub": {"pattern_id": pattern_id, "lane": lane},
        }
        self.engine.start_record(
            raw_path, frame, input_name=self.audio.input_name,
            stop_at=frame + int(self.DUB_SECONDS * self.engine.sample_rate),
        )
        self._recording_context = context          # only once capture really began
        self.emit("transport")

    def _dub_from_recording(self, data: np.ndarray, sr: int, result, context) -> list[Take]:
        """Keep the loudest sound in a dub as that drum's sound."""
        from ..dsp import beatbox, kit
        from .model import DrumSound

        dub = context["dub"]
        pattern = self.project.pattern_by_id(dub["pattern_id"])
        track = self.project.track_by_id(context["tracks"][0]) if context["tracks"] else None
        lane = dub["lane"]
        if pattern is None or track is None:
            return []
        channel = min(self.input_channel_for(track), data.shape[1] - 1)
        mono = data[:, channel].astype(np.float32)
        latency = max(0, int(result.latency_samples))
        heard = mono[latency:] if latency < mono.size else mono[:0]
        region = kit.loudest_sound(
            beatbox.detect_hits(heard, sr), heard.size / float(sr), lane
        )
        label = pattern.lane_name(lane)
        if region is None:
            self.render_state.warnings = list(self.render_state.warnings) + [
                f"No {label.lower()} sound was heard -- try again, a "
                f"little louder"
            ]
            return []

        filename = self._unique_audio_name(f"{_safe(track.name)}-{context['stamp']}-{lane}")
        sf.write(str(self.session.audio_dir / filename), mono, sr, subtype="FLOAT")
        take = Take(
            id=new_id("take"), track_id=track.id, section_id="", file=filename,
            start_beat=float(context["record_beat"]), duration=len(mono) / float(sr),
            sample_rate=sr, channels=1,
            recorded_at=dt.datetime.now().isoformat(timespec="seconds"),
            input_name=result.input_name, name=f"{label} sound",
            latency_samples=latency,
            # Not singing: kept out of the take and comp lists, where "use for
            # section" would otherwise lay a kick sample across a verse.
            kind="sound",
        )
        offset = latency / float(sr)
        self.session.begin("dub drum sound")
        self.project.takes.append(take)
        pattern.set_sound(DrumSound(
            lane=lane, take_id=take.id, start=offset + region[0], end=offset + region[1],
            polish=True,
        ))
        self.session.commit("patterns")
        self.request_render("drum sound dubbed")
        return [take]

    def duplicate_track(self, track_id: str, name: str = "") -> Track | None:
        """Copy a part and its written notes, but not its recordings."""
        import copy

        source = self.project.track_by_id(track_id)
        if source is None:
            return None
        self.session.begin("duplicate part")
        track = copy.deepcopy(source)
        track.id = new_id("trk")
        track.name = name or f"{source.name} copy"
        track.armed = False
        track.solo = False
        # The copy has no recordings, so it must not play the original's frozen
        # audio (which has them baked in) or count as an overdub of anything.
        track.frozen_file = ""
        track.overdub_of = ""

        part = self.project.part_for_track(source)
        if part is not None:
            new_part = copy.deepcopy(part)
            new_part.id = new_id("part")
            new_part.name = track.name
            for note in new_part.notes:
                note.id = new_id("n")
            self.project.score.parts.append(new_part)
            track.part_id = new_part.id
        for slot in track.fx.slots:
            slot.id = new_id("fx")
        if getattr(track, "instrument", None) is not None:
            track.instrument.id = new_id("inst")     # its own plug-in copy, window and state

        index = self.project.tracks.index(source) + 1
        self.project.tracks.insert(index, track)
        self.session.commit("tracks")
        self.emit("project")
        return track

    def delete_track(self, track_id: str) -> bool:
        """Remove a part along with its score, clips and take references.

        The recorded files stay in the project's audio folder -- deleting a
        part should not quietly destroy singing that cannot be got back.
        """
        track = self.project.track_by_id(track_id)
        if track is None:
            return False
        if self._recording_context is not None and track_id in self._recording_context["tracks"]:
            return False                    # it is recording: its take would be lost
        self.session.begin("delete part")
        for clip in self.project.clips_on(track_id):
            self.renderer.invalidate(clip.id)
        # A drum kit may be playing slices of this part's takes. Those takes are
        # kept, hidden, so deleting the part a kick was cut from does not quietly
        # swap the kick for the synthesised one the next time the song opens.
        in_use = self.project.takes_used_by_kits()
        for take in self.project.takes:
            if take.track_id == track_id and take.id in in_use:
                take.kind = "sound"
                take.section_id = ""
        # A clip copied to another part still plays this part's take. The take goes with
        # it: deleted along with this part, the copy fell silent.
        elsewhere = {c.take_id: c.track_id for c in self.project.clips if c.track_id != track_id}
        for take in self.project.takes:
            if take.track_id == track_id and take.id not in in_use and take.id in elsewhere:
                take.track_id = elsewhere[take.id]
        self.project.clips = [c for c in self.project.clips if c.track_id != track_id]
        # Its placements too, or they outlive the track: never rendered, but
        # still counted by end_beat(), so the song would stay as long as drums
        # that no longer exist. The patterns themselves are kept -- a pattern is
        # defined once and may well be painted on another track.
        self.project.pattern_clips = [
            c for c in self.project.pattern_clips if c.track_id != track_id
        ]
        self.project.takes = [
            t for t in self.project.takes if t.track_id != track_id or t.id in in_use
        ]
        if track.part_id:
            self.project.score.parts = [
                p for p in self.project.score.parts if p.id != track.part_id
            ]
        self.project.tracks = [t for t in self.project.tracks if t.id != track_id]
        for cells in self.project.progress.values():
            cells.pop(track_id, None)
        self.session.commit("tracks")
        self.emit("project")
        self.request_render("part removed")
        return True

    def _fill_from_older_takes(self, spans, gone_take_id: str) -> int:
        """Comp the newest remaining take into each (track, start, end) stretch that nothing
        audible covers any more. Part of the caller's undo step. Returns how many pieces."""
        from . import clip_edit, comping

        project = self.project
        tm = project.score.tempo_map
        made = 0
        for track_id, a, b in spans:
            # The stretches of [a, b) nothing audible covers (a crossfade's overlap is not cover).
            gaps, x = [], a
            for s0, s1 in sorted((c.start_beat, project.clip_end_beat(c))
                                 for c in project.clips_on(track_id) if not c.mute):
                if s1 <= x or s0 >= b:
                    continue
                if s0 - x > 0.1:
                    gaps.append((x, s0))
                x = max(x, s1)
            if b - x > 0.1:
                gaps.append((x, b))
            for g0, g1 in gaps:
                options = [t for t in comping.candidates(project, track_id, g0, g1)
                           if t.id != gone_take_id and t.kind != "sound"]
                if not options:
                    continue
                newest = max(options, key=lambda t: (t.recorded_at or "", project.takes.index(t)))
                lo, hi = clip_edit.take_span_seconds(project, newest.id)
                a2, b2 = max(g0, tm.time_to_beat(lo)), min(g1, tm.time_to_beat(hi))
                if b2 - a2 > 1e-3 and clip_edit.comp(project, track_id, newest.id, a2, b2) is not None:
                    made += 1
        if made:
            from . import sections

            sections.reassign_clips(project)
        return made

    def delete_take(self, take_id: str) -> bool:
        """Remove a take and its clips from the song, as one undo step.

        The file stays on disk. A take a drum kit is playing a slice of is
        hidden rather than removed, so the kit keeps its sound.
        """
        take = self.project.take_by_id(take_id)
        if take is None or take.kind == "sound":
            return False
        clip_ids = [c.id for c in self.project.clips if c.take_id == take_id]
        # Where this take was playing: once it is gone, the newest other take sung there
        # plays instead. Deleting the take you were hearing used to leave silence -- the
        # older takes stayed muted -- so "get rid of the bad one" emptied the section.
        heard = [(c.track_id, c.start_beat, self.project.clip_end_beat(c))
                 for c in self.project.clips if c.take_id == take_id and not c.mute]
        self.session.begin("delete take")
        self.project.clips = [c for c in self.project.clips if c.take_id != take_id]
        if take_id in self.project.takes_used_by_kits():
            take.kind = "sound"
            take.section_id = ""
        else:
            self.project.takes = [t for t in self.project.takes if t.id != take_id]
            self.renderer.forget_take(take_id)
        self._fill_from_older_takes(heard, take_id)
        self.session.commit("takes")
        for clip_id in clip_ids:
            self.renderer.invalidate(clip_id)
        self.emit("clips")
        self.request_render("take deleted")
        return True

    # -- history -----------------------------------------------------------
    def undo(self) -> bool:
        return self._step_history(self.session.undo, "undo")

    def redo(self) -> bool:
        return self._step_history(self.session.redo, "redo")

    def _step_history(self, step, label: str) -> bool:
        """Undo or redo, and bring everything that depends on the model along.

        Not while recording: undoing "add part" mid-take removed the part the
        take was about to be written to, and the recording was thrown away.
        """
        if self._recording_context is not None:
            return False
        # Undo puts back the whole project, and the project carries settings
        # that are not edits to the song: the audio device, rate and latency of
        # this machine, and the session's monitoring choices. Stepping history
        # must not move them -- the engine stays on the rate it has open, so a
        # project that went back to the old rate put the playhead, the count-in
        # and every new take off by the ratio of the two.
        keep = Preferences.AUDIO_KEYS + tuple(self.SESSION_SETTINGS)
        before = self.project.settings
        held = {key: getattr(before, key) for key in keep if hasattr(before, key)}
        if not step():
            return False
        after = self.project.settings
        for key, value in held.items():
            if hasattr(after, key):
                setattr(after, key, value)
        self.renderer.invalidate()
        # The click is built from the tempo map; undoing a tempo change left it
        # ticking at the old tempo.
        self.refresh_click()
        self.request_render(label)
        self.emit("project")
        return True

    def set_track_role(self, track_id: str, role: PartRole) -> bool:
        track = self.project.track_by_id(track_id)
        if track is None or track.role is role:
            return False
        self.session.begin("part role")
        track.role = role
        track.color = ROLE_COLORS.get(role, track.color)
        part = self.project.part_for_track(track)
        if part is not None:
            part.role = role
            part.color = track.color
        self.session.commit("tracks")
        self.emit("project")
        return True

    def _unused_bus_name(self, name: str) -> str:
        """``name``, or "name 2", "name 3"... if a bus already has it. Two buses called "Reverb
        return" were indistinguishable in every output list and send window."""
        taken = {b.name for b in self.project.buses}
        unique, n = name, 2
        while unique in taken:
            unique, n = f"{name} {n}", n + 1
        return unique

    def rename_bus(self, bus_id: str, name: str) -> bool:
        """Rename a bus or return (right-click its mixer channel). One undo step."""
        bus = self.project.bus_by_id(bus_id)
        name = (name or "").strip()
        if bus is None or not name or name == bus.name:
            return False
        self.session.begin("rename bus")
        bus.name = name
        self.session.commit("buses")
        self.emit("project")
        return True

    def add_bus(self, name: str = "Bus") -> Bus:
        self.session.begin("add bus")
        bus = Bus(id=new_id("bus"), name=self._unused_bus_name(name))
        self.project.buses.append(bus)
        self.session.commit("buses")
        return bus

    # -- sends and returns ---------------------------------------------------
    RETURN_PRESETS = {
        # name -> (effect kind, params): a return carries its effect fully wet.
        "Reverb": ("reverb", {"room_size": 0.6, "damping": 0.5, "wet_level": 1.0,
                              "dry_level": 0.0, "width": 1.0}),
        "Delay": ("delay", {"delay_seconds": 0.375, "feedback": 0.35, "mix": 1.0}),
        "Empty": None,
    }

    def add_return(self, kind: str = "Reverb", name: str | None = None) -> Bus:
        """A bus meant to be sent to: a shared reverb or delay, fully wet.

        Parts reach it through their sends (:meth:`set_send`), not their output.
        """
        from ..core.model import FxSlot

        self.session.begin("add return")
        bus = Bus(id=new_id("bus"),
                  name=self._unused_bus_name(name or (f"{kind} return" if kind != "Empty" else "Return")),
                  color="#4f7a8a")
        preset = self.RETURN_PRESETS.get(kind)
        if preset is not None:
            fx_kind, params = preset
            bus.fx.slots.append(FxSlot(kind="builtin", name=fx_kind, params=dict(params)))
        self.project.buses.append(bus)
        self.session.commit("buses")
        self.emit("project")
        self.request_render("bus")
        return bus

    def remove_bus(self, bus_id: str) -> bool:
        """Delete a bus: whatever was routed into it goes to the master, and every
        send to it goes with it. Undoable."""
        bus = self.project.bus_by_id(bus_id)
        if bus is None:
            return False
        self.session.begin("remove bus")
        self.project.buses = [b for b in self.project.buses if b.id != bus_id]
        for owner in list(self.project.tracks) + list(self.project.buses):
            if owner.output == bus_id:
                owner.output = "master"
        for track in self.project.tracks:
            track.sends = [s for s in track.sends if s.target != bus_id]
            # ...and the automation of those sends: no menu lists a lane for a bus that is gone,
            # so its points could be neither seen nor cleared.
            lane = f"send:{bus_id}"
            if track.automation and lane in track.automation:
                track.automation.pop(lane, None)
            if getattr(track, "automation_view", "") == lane:
                track.automation_view = ""
        self.session.commit("buses")
        self.emit("project")
        self.request_render("bus")
        return True

    def set_send(self, track_id: str, target: str, *, level_db: float | None = None,
                 pre_fader: bool | None = None, enabled: bool | None = None,
                 merge: bool = False) -> bool:
        """Add or change a part's send to a bus. ``merge`` folds a slider drag
        into one undo step."""
        from ..core.model import Send

        track = self.project.track_by_id(track_id)
        if track is None or self.project.bus_by_id(target) is None:
            return False
        self.session.begin(f"send {track_id} {target}", merge=merge)
        send = next((s for s in track.sends if s.target == target), None)
        if send is None:
            send = Send(target=target)
            track.sends.append(send)
        if level_db is not None:
            send.level_db = float(max(-60.0, min(6.0, level_db)))
        if pre_fader is not None:
            send.pre_fader = bool(pre_fader)
        if enabled is not None:
            send.enabled = bool(enabled)
        self.session.commit("mixer")
        self.request_render("mixer")
        return True

    def remove_send(self, track_id: str, target: str) -> bool:
        track = self.project.track_by_id(track_id)
        if track is None or not any(s.target == target for s in track.sends):
            return False
        self.session.begin("remove send")
        track.sends = [s for s in track.sends if s.target != target]
        self.session.commit("mixer")
        self.request_render("mixer")
        return True

    def set_status(self, section_id: str, track_id: str, status: WorkStatus) -> None:
        self.session.begin("status")
        self.project.set_status(section_id, track_id, status)
        self.session.commit("status")
        # The workflow board is a view of this and nothing told it: a status set
        # from a panel stayed stale until an unrelated edit came along. "automation"
        # is the app's existing "something light changed" event -- the one the
        # window answers with _refresh_light, which is exactly what the board,
        # the takes list and the ruler need.
        self.emit("automation")
