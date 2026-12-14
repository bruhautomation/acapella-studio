"""Clip editing, comping, automation, song settings, part order and MP3.

The audio assertions measure what the renderer actually produces -- level,
pitch, stereo balance -- rather than trusting that the model changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import clip_edit, sections  # noqa: E402
from acapella.core.model import Clip, CorrectionSettings, PitchMode, Take, WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp import analysis  # noqa: E402
from acapella.dsp.analysis import hz_to_midi, midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key, note_key_for  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from acapella.util.ids import new_id  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import BEAT, SR, sing_part  # noqa: E402


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def make(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Clips"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.project.settings.guide_tones_enabled = False
    for track in studio.project.tracks:
        track.fx.slots.clear()
    for bus in studio.project.buses:
        bus.fx.slots.clear()
    studio.project.master.fx.slots.clear()
    verse, chorus = studio.project.ordered_sections()
    verse.start_beat, verse.end_beat = 0.0, 4.0
    chorus.start_beat, chorus.end_beat = 4.0, 8.0
    studio.save_project(tmp_path / "Clips")
    return studio


def add_audio(studio: Studio, audio: np.ndarray, track_index: int = 0,
              start_beat: float = 0.0, clip: bool = True, latency: int = 0,
              name: str = "Take") -> tuple[Take, Clip | None]:
    project = studio.project
    track = project.tracks[track_index]
    take_id = new_id("take")
    filename = f"{take_id}.wav"
    sf.write(str(studio.session.audio_dir / filename), audio, SR, subtype="FLOAT")
    take = Take(
        id=take_id, track_id=track.id, file=filename, start_beat=start_beat,
        duration=len(audio) / SR, sample_rate=SR, channels=1, name=name,
        latency_samples=latency,
    )
    project.takes.append(take)
    made = None
    if clip:
        made = Clip(
            id=new_id("clip"), track_id=track.id, take_id=take_id,
            start_beat=start_beat, source_start=latency / SR, name=name,
            fade_in=0.0, fade_out=0.0,
        )
        project.clips.append(made)
    sections.reassign_clips(project)
    return take, made


def tone(midi: float, seconds: float) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


def render(studio: Studio, **kw) -> np.ndarray:
    kw.setdefault("end_beat", 8.0)
    kw.setdefault("tail_seconds", 0.05)
    return Renderer(studio.session).render(RenderRequest(**kw)).audio


def pitch_between(audio: np.ndarray, start_s: float, end_s: float) -> float:
    seg = audio[int(start_s * SR):int(end_s * SR)]
    seg = seg.mean(axis=1) if seg.ndim > 1 else seg
    return float(hz_to_midi(analysis.analyze_f0(seg, SR).median_hz()))


def rms_between(audio: np.ndarray, start_s: float, end_s: float) -> float:
    seg = audio[int(start_s * SR):int(end_s * SR)]
    return float(np.sqrt(np.mean(np.square(seg))))


# ==========================================================================
# Analysis once per take, and note identity
# ==========================================================================
def test_a_clip_sees_its_share_of_the_take_analysis(tmp_path):
    studio = make(tmp_path)
    take, clip = add_audio(studio, sing_part(0, 0.0))
    renderer = Renderer(studio.session)
    whole = renderer.analyse_take(take.id)

    clip.source_start = 1.0
    clip.source_end = 3.0
    part = renderer.analyse(clip)
    assert part.origin == pytest.approx(1.0)
    assert part.duration == pytest.approx(2.0, abs=1e-3)
    inside = [n for n in whole.notes if n.end > 1.0 and n.start < 3.0]
    assert [round(n.start - 1.0, 6) for n in inside] == [round(n.start, 6) for n in part.notes]


def test_note_identity_is_stable_across_a_split(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    renderer = Renderer(studio.session)
    before = {note_key_for(renderer.analyse(clip), n) for n in renderer.analyse(clip).notes}

    right = studio.split_clip(clip.id, 4.0)
    assert right is not None
    renderer = Renderer(studio.session)
    left_keys = {note_key_for(renderer.analyse(clip), n) for n in renderer.analyse(clip).notes}
    right_keys = {note_key_for(renderer.analyse(right), n) for n in renderer.analyse(right).notes}
    assert left_keys | right_keys == before, "no note may be renamed by a split"


def test_old_clip_local_note_edits_are_migrated_to_take_time(tmp_path):
    import json

    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    clip.source_start = 0.25
    clip.correction.note_offsets = {"0.500": 2.0}      # schema 2 spelling
    clip.correction.note_bypass = ["1.000"]
    song = studio.save_project()

    data = json.loads(song.read_text(encoding="utf-8"))
    data["schema_version"] = 2
    song.write_text(json.dumps(data), encoding="utf-8")

    migrated = Session.open(song.parent).project.clips[0]
    assert migrated.note_edits["0.750"].pitch == 2.0
    assert migrated.note_edits["1.250"].bypass
    assert migrated.correction.note_offsets == {}, "folded into the note records"


# ==========================================================================
# Move, trim, split, duplicate, delete, fades
# ==========================================================================
def test_moving_a_clip_in_time_and_onto_another_part(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    alto = studio.project.tracks[1]

    assert studio.move_clips([clip.id], 2.0, to_track_id=alto.id)
    assert clip.start_beat == pytest.approx(2.0)
    assert clip.track_id == alto.id


def test_a_clip_cannot_be_dragged_before_the_start(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0), start_beat=1.0)
    studio.move_clips([clip.id], -10.0)
    assert clip.start_beat == pytest.approx(0.0)


def test_a_no_op_edit_leaves_no_undo_step(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    depth = len(studio.session._undo)
    assert studio.move_clips([clip.id], 0.0) == []
    assert studio.trim_clip(clip.id, "start", 0.0) is False
    assert len(studio.session._undo) == depth


def test_trimming_the_start_keeps_the_audio_where_it_was(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    tm = studio.project.score.tempo_map

    assert studio.trim_clip(clip.id, "start", 2.0)
    assert clip.start_beat == pytest.approx(2.0)
    assert clip.source_start == pytest.approx(tm.beat_to_time(2.0), abs=1e-6)


def test_trimming_the_end_and_its_limits(tmp_path):
    studio = make(tmp_path)
    take, clip = add_audio(studio, sing_part(0, 0.0))
    tm = studio.project.score.tempo_map

    assert studio.trim_clip(clip.id, "end", 3.0)
    assert clip_edit.source_end(studio.project, clip) == pytest.approx(tm.beat_to_time(3.0))

    studio.trim_clip(clip.id, "end", 999.0)
    assert clip_edit.source_end(studio.project, clip) == pytest.approx(take.duration)

    studio.trim_clip(clip.id, "start", 999.0)
    assert clip_edit.length_seconds(studio.project, clip) >= clip_edit.MIN_CLIP_SECONDS - 1e-9


def test_trimming_can_never_reach_before_the_take(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0), start_beat=2.0)
    studio.trim_clip(clip.id, "start", 0.0)
    assert clip.source_start == pytest.approx(0.0)
    assert clip.start_beat == pytest.approx(2.0)


def test_a_split_sounds_exactly_like_the_clip_it_came_from(tmp_path):
    """Two windows onto one take, crossfaded linearly, must sum back to it."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    whole = render(studio)

    right = studio.split_clip(clip.id, 3.0)
    assert right is not None
    assert clip.fade_out_shape == "linear" and right.fade_in_shape == "linear"
    halves = render(studio)

    n = min(len(whole), len(halves))
    assert np.max(np.abs(whole[:n] - halves[:n])) < 0.02
    assert rms_between(halves, 3 * BEAT - 0.01, 3 * BEAT + 0.01) == pytest.approx(
        rms_between(whole, 3 * BEAT - 0.01, 3 * BEAT + 0.01), rel=0.05
    )


def test_a_split_at_the_very_edge_is_refused(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    assert studio.split_clip(clip.id, 0.0) is None
    assert studio.split_clip(clip.id, 1000.0) is None
    assert len(studio.project.clips) == 1


def test_pitch_edits_follow_their_note_into_whichever_half_it_lands_in(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 30.0))
    clip.correction = CorrectionSettings(enabled=True, mode=PitchMode.MIDI, strength=1.0,
                                         vibrato_retain=0.0)
    renderer = Renderer(studio.session)
    notes = renderer.analyse(clip).notes
    late = next(n for n in notes if n.start > 4 * BEAT)
    key = note_key_for(renderer.analyse(clip), late)
    clip.note_edit(key).pitch = 3.0

    right = studio.split_clip(clip.id, 4.0)
    assert right.note_edits[key].pitch == 3.0

    audio = render(studio)
    start = late.start + 0.12
    assert pitch_between(audio, start, start + 0.3) == pytest.approx(
        round(late.midi) + 3, abs=0.4
    )


def test_split_at_the_playhead_hits_only_what_is_under_it(tmp_path):
    studio = make(tmp_path)
    _t0, soprano = add_audio(studio, sing_part(0, 0.0), 0)
    _t1, alto = add_audio(studio, sing_part(1, 0.0), 1)
    _t2, short = add_audio(studio, tone(60, 0.5), 2)

    made = studio.split_at(4.0)
    assert len(made) == 2
    assert {c.track_id for c in made} == {soprano.track_id, alto.track_id}
    assert short.track_id not in {c.track_id for c in made}


def test_duplicating_places_the_copy_after_the_original(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, tone(60, 1.0))
    copies = studio.duplicate_clips([clip.id])
    assert len(copies) == 1
    assert copies[0].start_beat == pytest.approx(studio.project.clip_end_beat(clip))
    assert copies[0].take_id == clip.take_id and copies[0].id != clip.id


def test_deleting_clips(tmp_path):
    studio = make(tmp_path)
    _a, one = add_audio(studio, tone(60, 1.0))
    _b, two = add_audio(studio, tone(62, 1.0), start_beat=4.0)
    assert studio.delete_clips([one.id]) == 1
    assert [c.id for c in studio.project.clips] == [two.id]


def test_fades_are_clamped_to_half_the_clip(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, tone(60, 1.0))
    assert studio.set_clip_fades(clip.id, fade_in=5.0, fade_out=0.2)
    assert clip.fade_in == pytest.approx(0.5, abs=1e-3)
    assert clip.fade_out == pytest.approx(0.2)


def test_a_long_fade_in_really_starts_silent(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, tone(60, 2.0))
    studio.set_clip_fades(clip.id, fade_in=0.8)
    audio = render(studio)
    assert rms_between(audio, 0.0, 0.05) < rms_between(audio, 1.0, 1.2) * 0.2


def test_muting_clips(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, tone(60, 1.0))
    assert studio.set_clips_mute([clip.id], True) == 1
    assert rms_between(render(studio), 0.1, 0.9) < 1e-4
    assert studio.set_clips_mute([clip.id], True) == 0, "already muted: no step"


def test_clip_edits_are_undoable(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    studio.split_clip(clip.id, 4.0)
    assert len(studio.project.clips) == 2
    assert studio.session.undo()
    assert len(studio.project.clips) == 1


# ==========================================================================
# Sections follow where a clip mostly sits
# ==========================================================================
def test_a_clip_that_starts_in_the_count_in_stays_in_its_section(tmp_path):
    """Regression: filing by start put every chorus take into the verse."""
    studio = make(tmp_path)
    _verse, chorus = studio.project.ordered_sections()
    # Recorded for the chorus with a one-bar count-in: starts in the verse.
    _take, clip = add_audio(studio, tone(60, 3.0), start_beat=3.0)
    sections.reassign_clips(studio.project)
    assert clip.section_id == chorus.id


def test_a_take_keeps_the_section_it_was_recorded_for(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    take, _clip = add_audio(studio, tone(60, 3.0), start_beat=0.0)
    take.section_id = chorus.id
    sections.reassign_clips(studio.project)
    assert take.section_id == chorus.id


# ==========================================================================
# Comping
# ==========================================================================
def comp_setup(tmp_path):
    """Two takes of the same part: take A on one pitch, take B a fifth up."""
    studio = make(tmp_path)
    take_a, clip_a = add_audio(studio, tone(57, 5.0), name="Take 1")
    take_b, _ = add_audio(studio, tone(64, 5.0), clip=False, name="Take 2")
    return studio, take_a, clip_a, take_b


def test_comping_a_region_plays_the_other_take_there(tmp_path):
    studio, take_a, clip_a, take_b = comp_setup(tmp_path)
    track = studio.project.tracks[0]
    new = studio.comp_take(track.id, take_b.id, 2.0, 4.0)
    assert new is not None and new.take_id == take_b.id

    audio = render(studio)
    assert pitch_between(audio, 0.2, 2 * BEAT - 0.1) == pytest.approx(57, abs=0.3)
    assert pitch_between(audio, 2 * BEAT + 0.1, 4 * BEAT - 0.1) == pytest.approx(64, abs=0.3)
    assert pitch_between(audio, 4 * BEAT + 0.1, 5 * BEAT) == pytest.approx(57, abs=0.3)


def test_comping_carves_a_hole_with_equal_power_seams(tmp_path):
    studio, _take_a, clip_a, take_b = comp_setup(tmp_path)
    track = studio.project.tracks[0]
    studio.comp_take(track.id, take_b.id, 2.0, 4.0, crossfade=0.04)

    audible = [c for c in studio.project.clips_on(track.id) if not c.mute]
    assert len(audible) == 3, "the original is split round the hole"
    left, middle, right = sorted(audible, key=lambda c: c.start_beat)
    assert middle.take_id == take_b.id
    assert left.fade_out_shape == "power" and middle.fade_in_shape == "power"
    assert middle.fade_out_shape == "power" and right.fade_in_shape == "power"
    tm = studio.project.score.tempo_map
    assert clip_edit.span_seconds(studio.project, left)[1] > clip_edit.span_seconds(
        studio.project, middle)[0], "seams overlap by the crossfade"
    assert tm.beat_to_time(2.0) == pytest.approx(
        (clip_edit.span_seconds(studio.project, left)[1]
         + clip_edit.span_seconds(studio.project, middle)[0]) / 2, abs=1e-3)


def test_the_level_holds_through_a_comp_seam(tmp_path):
    studio, _a, _clip, take_b = comp_setup(tmp_path)
    track = studio.project.tracks[0]
    studio.comp_take(track.id, take_b.id, 2.0, 4.0, crossfade=0.06)
    audio = render(studio)
    seam = 2 * BEAT
    around = rms_between(audio, seam - 0.25, seam - 0.1)
    at = rms_between(audio, seam - 0.02, seam + 0.02)
    assert at > around * 0.6, "an equal-power seam must not dip to silence"


def test_comping_over_a_whole_clip_removes_it(tmp_path):
    studio, _a, clip_a, take_b = comp_setup(tmp_path)
    track = studio.project.tracks[0]
    studio.comp_take(track.id, take_b.id, 0.0, 8.0)
    assert studio.project.clip_by_id(clip_a.id) is None
    assert [c.take_id for c in studio.project.clips_on(track.id)] == [take_b.id]


def test_comping_keeps_the_tuning_but_drops_the_old_takes_note_edits(tmp_path):
    studio, _a, clip_a, take_b = comp_setup(tmp_path)
    clip_a.correction = CorrectionSettings(enabled=True, strength=0.66)
    clip_a.note_edit("1.000").pitch = 2.0
    new = studio.comp_take(studio.project.tracks[0].id, take_b.id, 2.0, 4.0)
    assert new.correction.enabled and new.correction.strength == pytest.approx(0.66)
    assert new.note_edits == {}


def test_a_comp_cannot_reach_past_the_end_of_the_take(tmp_path):
    studio = make(tmp_path)
    _a, _clip = add_audio(studio, tone(57, 5.0))
    short, _ = add_audio(studio, tone(64, 1.0), clip=False)
    new = studio.comp_take(studio.project.tracks[0].id, short.id, 0.0, 8.0)
    assert new is not None
    assert clip_edit.length_seconds(studio.project, new) <= 1.0 + 1e-6


def test_comping_marks_the_section_comped(tmp_path):
    studio, _a, _clip, take_b = comp_setup(tmp_path)
    track = studio.project.tracks[0]
    verse = studio.project.ordered_sections()[0]
    studio.comp_take(track.id, take_b.id, 1.0, 3.0)
    assert studio.project.status_of(verse.id, track.id).status is WorkStatus.COMPED


def test_latency_is_respected_when_comping(tmp_path):
    """A take recorded late must be pulled back into place by its latency."""
    studio = make(tmp_path)
    latency = int(0.05 * SR)
    late = np.concatenate([np.zeros(latency, dtype=np.float32), tone(64, 3.0)])
    take, _ = add_audio(studio, late, clip=False, latency=latency)
    new = studio.comp_take(studio.project.tracks[0].id, take.id, 1.0, 3.0)
    assert new.source_start == pytest.approx(
        latency / SR + studio.project.score.tempo_map.beat_to_time(1.0) - 0.015, abs=1e-3
    )


def test_use_a_take_for_its_whole_section(tmp_path):
    studio, _a, _clip, take_b = comp_setup(tmp_path)
    chorus = studio.project.ordered_sections()[1]
    new = studio.use_take_for_section(take_b.id, chorus.id)
    assert new is not None
    assert new.start_beat == pytest.approx(chorus.start_beat, abs=0.1)


def test_used_spans_report_where_a_take_is_heard(tmp_path):
    studio, take_a, _clip, take_b = comp_setup(tmp_path)
    track = studio.project.tracks[0]
    studio.comp_take(track.id, take_b.id, 2.0, 4.0)
    spans = clip_edit.used_spans(studio.project, track.id, take_b.id)
    assert len(spans) == 1
    assert spans[0][0] == pytest.approx(2.0, abs=0.1)
    assert len(clip_edit.used_spans(studio.project, track.id, take_a.id)) == 2


# ==========================================================================
# Automation
# ==========================================================================
def test_volume_automation_dips_the_level_where_it_is_drawn(tmp_path):
    studio = make(tmp_path)
    _take, _clip = add_audio(studio, tone(60, 4.0))
    track = studio.project.tracks[0]
    studio.add_automation_point(track.id, "volume", 2.0, 0.0)
    studio.add_automation_point(track.id, "volume", 2.01, -20.0)

    audio = render(studio)
    before = rms_between(audio, 0.3, 1.0)
    after = rms_between(audio, 2 * BEAT + 0.2, 2 * BEAT + 0.8)
    assert after / before == pytest.approx(10 ** (-20 / 20), rel=0.15)


def test_volume_ramps_are_smooth_between_points(tmp_path):
    studio = make(tmp_path)
    _take, _clip = add_audio(studio, tone(60, 4.0))
    track = studio.project.tracks[0]
    studio.add_automation_point(track.id, "volume", 0.0, 0.0)
    studio.add_automation_point(track.id, "volume", 4.0, -24.0)
    assert studio.automation_value_at(track.id, "volume", 2.0) == pytest.approx(-12.0)

    audio = render(studio)
    first = rms_between(audio, 0.4, 0.6)
    middle = rms_between(audio, 2 * BEAT - 0.1, 2 * BEAT + 0.1)
    # The first window is already part-way down the ramp (beat 0.8 = -4.8 dB).
    drop = studio.automation_value_at(track.id, "volume", 2.0) - studio.automation_value_at(
        track.id, "volume", 0.5 / BEAT)
    assert middle / first == pytest.approx(10 ** (drop / 20), rel=0.08)


def test_pan_automation_moves_the_part_across_the_stereo_field(tmp_path):
    studio = make(tmp_path)
    _take, _clip = add_audio(studio, tone(60, 4.0))
    track = studio.project.tracks[0]
    studio.add_automation_point(track.id, "pan", 0.0, -1.0)
    studio.add_automation_point(track.id, "pan", 3.0, -1.0)
    studio.add_automation_point(track.id, "pan", 3.01, 1.0)

    audio = render(studio)
    early = audio[int(0.3 * SR):int(1.0 * SR)]
    late = audio[int((3 * BEAT + 0.2) * SR):int((3 * BEAT + 0.6) * SR)]
    assert np.sqrt(np.mean(early[:, 1] ** 2)) < np.sqrt(np.mean(early[:, 0] ** 2)) * 0.05
    assert np.sqrt(np.mean(late[:, 0] ** 2)) < np.sqrt(np.mean(late[:, 1] ** 2)) * 0.05


def test_automation_points_stay_sorted_and_clamped(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    studio.add_automation_point(track.id, "volume", 4.0, 99.0)
    index = studio.add_automation_point(track.id, "volume", 1.0, -99.0)
    assert index == 0
    points = studio.automation_points(track.id, "volume")
    assert [p.beat for p in points] == [1.0, 4.0]
    assert points[0].value == pytest.approx(-40.0) and points[1].value == pytest.approx(12.0)

    new_index = studio.move_automation_point(track.id, "volume", 0, 6.0, -3.0)
    assert new_index == 1
    assert studio.remove_automation_point(track.id, "volume", 0)
    assert studio.clear_automation(track.id, "volume")
    assert "volume" not in track.automation


def test_unknown_automation_parameters_are_refused(tmp_path):
    studio = make(tmp_path)
    assert studio.add_automation_point(studio.project.tracks[0].id, "wobble", 0, 1) is None


def test_drawing_automation_never_reruns_the_effects(tmp_path):
    studio = make(tmp_path)
    _take, _clip = add_audio(studio, tone(60, 2.0))
    renderer = Renderer(studio.session)
    renderer.render(RenderRequest(end_beat=8.0))
    misses = renderer._tracks_rendered.misses
    studio.add_automation_point(studio.project.tracks[0].id, "volume", 1.0, -6.0)
    renderer.render(RenderRequest(end_beat=8.0))
    assert renderer._tracks_rendered.misses == misses


def test_automation_survives_a_save(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    studio.add_automation_point(track.id, "pan", 2.0, 0.5)
    studio.save_project()
    reopened = Session.open(studio.session.folder).project
    points = reopened.tracks[0].automation["pan"]
    assert points[0].beat == pytest.approx(2.0) and points[0].value == pytest.approx(0.5)


# ==========================================================================
# Sliding a note in time by hand
# ==========================================================================
def test_a_hand_slid_note_moves_even_with_timing_correction_off(tmp_path):
    from acapella.core.model import QuantizeSettings
    from acapella.dsp import quantize

    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    renderer = Renderer(studio.session)
    clip_an = renderer.analyse(clip)
    note = clip_an.notes[2]
    from acapella.core.model import NoteEdit

    settings = QuantizeSettings(enabled=False)
    tmap = quantize.build_time_map(
        clip_an, settings, edits={note_key_for(clip_an, note): NoteEdit(time=0.08)}
    )
    assert float(tmap.to_output(note.start)) == pytest.approx(note.start + 0.08, abs=0.01)
    assert float(tmap.to_output(note.end)) == pytest.approx(note.end + 0.08, abs=0.01)


# ==========================================================================
# Tempo, metre, key
# ==========================================================================
def test_changing_the_tempo_moves_where_clips_play(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, tone(60, 1.0), start_beat=4.0)
    tm = studio.project.score.tempo_map
    assert tm.beat_to_time(4.0) == pytest.approx(4 * 60 / 96)
    assert studio.set_tempo(120)
    assert tm.beat_to_time(4.0) == pytest.approx(2.0)
    assert not studio.set_tempo(120), "no change, no undo step"


def test_a_tempo_change_part_way_through(tmp_path):
    studio = make(tmp_path)
    studio.set_tempo(120)
    studio.set_tempo(60, at_bar=2)
    tm = studio.project.score.tempo_map
    assert tm.bpm_at(0.0) == pytest.approx(120)
    assert tm.bpm_at(tm.bar_to_beat(2) + 0.5) == pytest.approx(60)


def test_time_signature_and_key(tmp_path):
    studio = make(tmp_path)
    assert studio.set_time_signature(3, 4)
    assert studio.project.score.tempo_map.beats_per_bar(0) == pytest.approx(3.0)
    assert studio.set_key(9, "minor")
    assert (studio.project.score.key_root, studio.project.score.key_mode) == (9, "minor")


def test_replacing_the_whole_tempo_map(tmp_path):
    studio = make(tmp_path)
    assert studio.set_tempo_map([(0, 100), (4, 140)], [(0, 4, 4), (2, 6, 8)])
    tm = studio.project.score.tempo_map
    assert tm.bpm_at(0.0) == pytest.approx(100)
    assert tm.signature_at_bar(3).numerator == 6
    assert tm.bpm_at(tm.bar_to_beat(4) + 0.1) == pytest.approx(140)


# ==========================================================================
# Part order, colour, take lanes
# ==========================================================================
def test_reordering_parts(tmp_path):
    studio = make(tmp_path)
    names = [t.name for t in studio.project.tracks]
    assert studio.move_track(studio.project.tracks[0].id, 2)
    assert [t.name for t in studio.project.tracks] == [names[1], names[2], names[0], names[3]]
    assert not studio.move_track(studio.project.tracks[0].id, -1), "already first"


def test_recolouring_a_part_recolours_its_score(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    assert studio.set_track_color(track.id, "#123456")
    assert studio.project.part_for_track(track).color == "#123456"


# ==========================================================================
# MP3
# ==========================================================================
def test_mp3_export_at_a_supported_rate(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, tone(60, 2.0))
    result = studio.export_mix(studio.session.export_dir / "mix.wav", None, "mp3")
    info = sf.info(str(result.path))
    assert result.path.suffix == ".mp3"
    assert info.samplerate == SR
    # ~320 kbps constant: far more than libsndfile's ~40 kbps default.
    assert result.path.stat().st_size > 2.0 * 320_000 / 8 * 0.8


def test_mp3_export_resamples_rates_mpeg_cannot_carry(tmp_path):
    from acapella.dsp.render import write_audio

    t = np.arange(96000) / 96000.0
    stereo = np.column_stack([np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32) * 0.3
    path = write_audio(tmp_path / "hi.wav", stereo, 96000, "mp3")
    back, rate = sf.read(str(path))
    assert rate == 48000
    assert back.shape[1] == 2
