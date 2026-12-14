"""Vocal tools for layering your own voice: align takes to a reference, make a double
(ADT, or another take aligned to this one), find breaths and turn them down.

Each is one undo step on the Studio and changes only clip settings (never the
recorded audio): alignment is anchors through the timing warp, a double is a new
track of clip copies with small pitch / time / formant edits, breaths are a gain
envelope. The render picks them up like any clip edit (focus-first, so it is heard
at once after the change).
"""
from __future__ import annotations

import copy

import numpy as np

from ..dsp import align as al
from ..dsp import breath as br
from .model import new_id


# ---------------------------------------------------------------- alignment
def alignment_anchors(studio, clip, reference) -> list[list[float]]:
    """Where each of ``clip``'s onsets should land to follow ``reference`` (clip time)."""
    renderer = studio.renderer
    tm = studio.project.score.tempo_map
    sr = renderer.sample_rate
    audio = renderer.clip_source(clip)
    ref_audio = renderer.clip_source(reference)
    if audio.size == 0 or ref_audio.size == 0:
        return []
    offset = tm.beat_to_time(clip.start_beat) - tm.beat_to_time(reference.start_beat)
    clip_times, ref_times = al.time_mapping(audio, ref_audio, sr, ref_offset=offset)
    analysis = renderer.analyse(clip)
    onsets = sorted({round(float(n.start), 4) for n in analysis.notes}
                    | {round(float(t), 4) for t in getattr(analysis, "onsets", [])})
    return al.anchors_for(np.asarray(onsets), clip_times, ref_times, audio.size / float(sr))


def align_clips(studio, clip_ids, reference_id: str, strength: float = 1.0) -> int:
    """Align each clip to the reference clip's timing (one undo step). Returns how many."""
    project = studio.project
    reference = project.clip_by_id(reference_id)
    if reference is None:
        return 0
    plans = []
    for cid in clip_ids:
        clip = project.clip_by_id(cid)
        if clip is None or clip.id == reference.id:
            continue
        plans.append((clip, alignment_anchors(studio, clip, reference)))
    plans = [(c, a) for c, a in plans if a]
    if not plans:
        return 0
    studio.session.begin("align to take")
    for clip, anchors in plans:
        clip.align_anchors = anchors
        clip.align_strength = float(np.clip(strength, 0.0, 1.0))
        clip.align_reference = reference.id
    studio.session.commit("clips")
    for clip, _a in plans:
        studio.invalidate_clip(clip.id)
    studio.emit("clips")
    return len(plans)


def set_align_strength(studio, clip_id: str, strength: float) -> bool:
    clip = studio.project.clip_by_id(clip_id)
    if clip is None or not clip.align_anchors:
        return False
    studio.session.begin(f"align strength {clip_id}", merge=True)
    clip.align_strength = float(np.clip(strength, 0.0, 1.0))
    studio.session.commit("clips")
    studio.invalidate_clip(clip_id)
    return True


def clear_alignment(studio, clip_id: str) -> bool:
    clip = studio.project.clip_by_id(clip_id)
    if clip is None or not clip.align_anchors:
        return False
    studio.session.begin("remove alignment")
    clip.align_anchors, clip.align_reference = [], ""
    studio.session.commit("clips")
    studio.invalidate_clip(clip_id)
    return True


# ---------------------------------------------------------------- doubling
DOUBLE_DELAY_MS = 22.0       # ADT: a short slap behind the original
DOUBLE_DETUNE_CENTS = 7.0    # a little sharp or flat, note by note
DOUBLE_FORMANT = 0.15        # semitones: a slightly different throat
DOUBLE_JITTER_MS = 8.0       # timing wobble, note by note


def _window_on_take(project, clip, take):
    """A copy of ``clip`` reading ``take`` over the same stretch of the song (as far as that
    take was sung), or None where it was not sung at all.

    "Double from another take" used to keep the clip's own window into its take, in
    seconds: a take recorded from another point (a retake from beat 24 doubling a
    take from 16) then played its beat-24 singing at beat 16. The hand edits, breath
    edits and alignment belonged to the other performance, so they are not carried.
    """
    from . import clip_edit
    from . import warp

    tm = project.score.tempo_map
    a_t, b_t = clip_edit.span_seconds(project, clip)
    lo, hi = clip_edit.take_span_seconds(project, take.id)
    a, b = max(a_t, lo), min(b_t, hi)
    if b - a < clip_edit.MIN_CLIP_SECONDS:
        return None
    latency = take.latency_samples / float(take.sample_rate or 1)
    origin = tm.beat_to_time(take.start_beat)
    probe = copy.deepcopy(clip)
    probe.id = new_id("clip")
    probe.take_id = take.id
    probe.note_edits, probe.breath_edits = {}, {}
    probe.beat_edits = {}
    probe.align_anchors, probe.align_reference = [], ""
    probe.start_beat = tm.time_to_beat(a)
    probe.source_start = latency + (a - origin)
    probe.source_end = latency + (b - origin)
    probe.follow_tempo, probe.warp_markers = False, []
    if a > a_t + 1e-6:
        probe.fade_in = 0.005
    if b < b_t - 1e-6:
        probe.fade_out = 0.010
    warp.follow(project, probe, warp.default_follow(float(take.duration or 0.0)))
    return probe


def add_double(studio, track_id: str, mode: str = "adt", take_id: str = "",
               clip_ids=None, seed: int = 7):
    """One click: a new "<name> double" track. ``mode`` "adt": copies of the clips, a
    little late, detuned note by note, formants nudged; "take": ``take_id`` (another
    performance of the part) aligned to these clips. Returns the new track or None."""
    from ..dsp.correct import note_key_for
    from .model import NoteEdit

    project = studio.project
    source = project.track_by_id(track_id)
    if source is None:
        return None
    clips = [c for c in project.clips_on(track_id) if clip_ids is None or c.id in set(clip_ids)]
    if not clips:
        return None
    if mode == "take":
        take = next((t for t in project.takes if t.id == take_id), None)
        if take is None:
            return None
    tm = project.score.tempo_map
    rng = np.random.default_rng(seed)
    # Work out the alignment before the edit (it reads audio; the edit is instant).
    aligned = {}
    windows = {}
    if mode == "take":
        for clip in clips:
            probe = _window_on_take(project, clip, take)
            if probe is None:
                continue                         # the other take was not sung here
            windows[clip.id] = probe
            aligned[clip.id] = alignment_anchors(studio, probe, clip)
        if not windows:
            return None
    studio.session.begin("double")
    double = copy.deepcopy(source)
    double.id = new_id("trk")
    double.name = f"{source.name} double"
    double.armed = double.solo = False
    double.guide_enabled = False
    # Its own (no) written part: sharing the original's meant deleting the
    # double deleted the original's notes and lyrics with it.
    double.part_id = ""
    double.pan = float(np.clip(-source.pan if abs(source.pan) > 0.05 else 0.35, -1.0, 1.0))
    double.gain_db = source.gain_db - 3.0
    for slot in double.fx.slots:
        slot.id = new_id("fx")
    if getattr(double, "instrument", None) is not None:
        double.instrument.id = new_id("inst")
    project.tracks.insert(project.tracks.index(source) + 1, double)
    for clip in clips:
        if mode == "take" and clip.id not in windows:
            continue
        twin = copy.deepcopy(windows[clip.id] if mode == "take" else clip)
        twin.id = new_id("clip")
        twin.track_id = double.id
        if mode == "take":
            twin.align_anchors = aligned.get(clip.id, [])
            twin.align_strength = 1.0
            twin.align_reference = clip.id
        else:
            start_s = tm.beat_to_time(clip.start_beat) + DOUBLE_DELAY_MS / 1000.0
            twin.start_beat = tm.time_to_beat(start_s)
            twin.correction.formant_shift = clip.correction.formant_shift + DOUBLE_FORMANT
            analysis = studio.renderer.analyse(clip)
            edits = dict(twin.note_edits)
            for note in analysis.notes:
                key = note_key_for(analysis, note)
                e = copy.deepcopy(edits.get(key)) or NoteEdit()
                e.pitch = float(e.pitch) + float(rng.choice([-1.0, 1.0])) * DOUBLE_DETUNE_CENTS / 100.0
                e.time = float(e.time) + float(rng.uniform(-1.0, 1.0)) * DOUBLE_JITTER_MS / 1000.0
                edits[key] = e
            twin.note_edits = edits
        project.clips.append(twin)
    studio.session.commit("tracks")
    studio.emit("project")
    studio.request_render("double")
    return double


# ---------------------------------------------------------------- breaths
def find_breaths(studio, clip_id: str) -> list:
    """The breaths in a clip (clip time), from its recording as sung."""
    clip = studio.project.clip_by_id(clip_id)
    if clip is None:
        return []
    renderer = studio.renderer
    key = renderer._analysis_key(clip) if hasattr(renderer, "_analysis_key") else clip.id
    cache = studio.__dict__.setdefault("_breath_cache", {})
    if key in cache:
        return cache[key]
    audio = renderer.clip_source(clip)
    analysis = renderer.analyse(clip)
    found = br.detect(audio, renderer.sample_rate, analysis.f0.times, analysis.f0.voiced, analysis.sibilants)
    cache[key] = found
    return found


def set_breath_gain(studio, clip_id: str, gain_db: float, keys=None) -> int:
    """Turn breaths down (``gain_db`` < 0), remove them (<= -90), or back (0 clears):
    the given ones (Breath.key) or all of them. One undo step. Returns how many."""
    clip = studio.project.clip_by_id(clip_id)
    if clip is None:
        return 0
    breaths = [b for b in find_breaths(studio, clip_id) if keys is None or b.key in set(keys)]
    if not breaths:
        return 0
    studio.session.begin("breaths")
    edits = dict(clip.breath_edits or {})
    for b in breaths:
        if abs(gain_db) < 1e-6:
            edits.pop(b.key, None)
        else:
            edits[b.key] = {"start": b.start, "end": b.end, "gain_db": float(gain_db)}
    clip.breath_edits = edits
    studio.session.commit("clips")
    studio.invalidate_clip(clip_id)
    return len(breaths)
