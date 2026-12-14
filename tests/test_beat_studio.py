"""Beat box at the studio level: patterns, painting, and recording into them.

The two properties that define the feature are tested directly:

* **Patterns are shared.** The playlist holds instances, so editing a pattern
  changes every placement of it -- FL Studio's model, taken literally -- and
  "make unique" is the only way to vary one copy.
* **An edit is heard.** The renderer caches part buffers by content, so a step
  toggle has to change that key or the model changes while the old drums keep
  playing. That is the de-esser's failure shape: stored perfectly, heard nowhere.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core.model import DrumHit, Project  # noqa: E402
from acapella.dsp import patterns as pt  # noqa: E402
from acapella.dsp.beatbox import Hit, HitFeatures  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_beatbox import MOUTHS  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402

SR = 48000


@pytest.fixture
def beat(tmp_path):
    """A studio with a beat track, at the rate the mouth sounds are made for."""
    studio = make(tmp_path)
    studio.project.settings.sample_rate = SR
    track = studio.add_beat_track()
    yield studio, track
    studio.engine.close()


def render_track(studio, track) -> np.ndarray:
    result = Renderer(studio.session).render(
        RenderRequest(track_ids=[track.id], tail_seconds=0.5)
    )
    return result.audio


def fake_hit(time: float, lane: str) -> Hit:
    return Hit(time=time, lane=lane, velocity=0.9, confidence=1.0,
               features=HitFeatures(0.0, 0.0, 0.0, 0.9))


def beatboxed(studio, groove, audio_start_beat: float = 0.0, latency: int = 0,
              seed: int = 4) -> np.ndarray:
    """Mouth sounds placed at song beats, through the song's own tempo map."""
    tm = studio.project.score.tempo_map
    origin = tm.beat_to_time(audio_start_beat)
    last = max(b for b, _lane in groove)
    total = int((tm.beat_to_time(last + 2.0) - origin + 0.5) * SR) + latency
    rng = np.random.default_rng(seed)
    audio = rng.standard_normal(total) * 0.0015
    for beat_at, lane in groove:
        sound = MOUTHS[lane](rng)
        sound = sound / (np.max(np.abs(sound)) + 1e-9) * 0.7
        start = int(round((tm.beat_to_time(beat_at) - origin) * SR)) + latency
        end = min(total, start + sound.size)
        if end > start >= 0:
            audio[start:end] += sound[: end - start]
    return audio.astype(np.float32)


def record_into(studio, track, audio, *, record_beat: float = 0.0,
                start_beat: float = 0.0, latency: int = 0, section=None):
    """Hand the studio a finished capture, as the engine would after a take."""
    track.armed = True
    path = studio.session.audio_dir / f"raw-beat-{np.random.randint(1e9)}.wav"
    sf.write(str(path), audio, SR, subtype="FLOAT")
    result = RecordResult(path=path, start_frame=0, frames=len(audio),
                          sample_rate=SR, channels=1, latency_samples=latency,
                          input_name="Test")
    context = {
        "tracks": [track.id], "record_beat": record_beat, "start_beat": start_beat,
        "section_id": section.id if section is not None else "",
        "raw_path": path, "stamp": "20260914-000000",
    }
    return studio._takes_from_recording(result, context)


def on_step(pattern, lane: str, step: int) -> bool:
    grid, steps = pt.grid_for(pattern), pt.step_count(pattern)
    return any(
        h.lane == lane and pt.in_span(pattern, h.beat)
        and grid.nearest(h.beat) % steps == step
        for h in pattern.hits
    )


# --------------------------------------------------------------------------
# Tracks and patterns
# --------------------------------------------------------------------------
def test_a_beat_track_is_not_a_singing_part(beat):
    studio, track = beat
    assert track.kind == "beat"
    assert track.part_id == "", "nothing written to sing against"
    assert not track.guide_enabled


def test_adding_a_beat_track_is_one_undo_step(beat):
    studio, _track = beat
    depth = len(studio.session._undo)
    studio.add_beat_track("Second")
    assert len(studio.session._undo) == depth + 1


def test_patterns_are_named_and_coloured_apart(beat):
    studio, _track = beat
    first, second = studio.create_pattern(), studio.create_pattern()
    assert first.name != second.name
    assert first.color != second.color


def test_a_pattern_length_is_kept_sensible(beat):
    studio, _track = beat
    assert studio.create_pattern(bars=0).bars == 1
    assert studio.create_pattern(bars=999).bars == studio.MAX_PATTERN_BARS


# --------------------------------------------------------------------------
# Editing steps
# --------------------------------------------------------------------------
def test_toggling_a_step_paints_then_rubs_out(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    assert studio.toggle_step(pattern.id, "snare", 4)
    assert on_step(pattern, "snare", 4)
    assert studio.toggle_step(pattern.id, "snare", 4)
    assert not on_step(pattern, "snare", 4)


def test_a_painted_step_sits_exactly_on_its_line(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    studio.toggle_step(pattern.id, "hat", 6)
    assert pattern.hits[0].beat == pytest.approx(1.5)


def test_a_painted_step_on_a_swung_grid_sits_on_the_swung_line(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    studio.set_pattern_grid(pattern.id, swing=0.3)
    studio.toggle_step(pattern.id, "hat", 1)
    assert pattern.hits[0].beat == pytest.approx(0.25 + 0.25 * 0.3)


def test_rubbing_out_takes_a_doubled_hit_in_one_click(beat):
    """A take can leave two hits on a step; one click should clear both."""
    studio, _track = beat
    pattern = studio.create_pattern()
    pattern.hits += [DrumHit(beat=1.0, lane="snare"), DrumHit(beat=1.03, lane="snare")]
    studio.toggle_step(pattern.id, "snare", 4)
    assert not any(h.lane == "snare" for h in pattern.hits)


def test_nonsense_steps_are_refused(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    assert not studio.toggle_step(pattern.id, "cowbell", 0)
    assert not studio.toggle_step(pattern.id, "kick", 16), "a one-bar 16th grid has 16 steps"
    assert not studio.toggle_step(pattern.id, "kick", -1)
    assert not studio.toggle_step("nope", "kick", 0)


def test_a_refused_edit_leaves_no_undo_step(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    depth = len(studio.session._undo)
    studio.toggle_step(pattern.id, "kick", 99)
    studio.set_pattern_grid(pattern.id, strength=pattern.strength)
    assert len(studio.session._undo) == depth


def test_undoing_a_step_brings_the_pattern_back(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    studio.toggle_step(pattern.id, "kick", 0)
    assert studio.session.undo()
    # Undo restores a snapshot, so fetch the pattern again rather than trust it.
    assert studio.project.pattern_by_id(pattern.id).hits == []


def test_the_grid_is_kept_in_range(beat):
    studio, _track = beat
    pattern = studio.create_pattern()
    studio.set_pattern_grid(pattern.id, strength=4.0, swing=-9.0, division=7)
    assert pattern.strength == 1.0
    assert pattern.swing == -0.5
    assert pattern.grid_division == 16, "an unsupported division is ignored"


# --------------------------------------------------------------------------
# The playlist
# --------------------------------------------------------------------------
def test_painting_places_one_pass_of_the_pattern(beat):
    studio, track = beat
    pattern = studio.create_pattern(bars=2)
    clip = studio.paint_pattern(track.id, pattern.id, 8.0)
    assert clip.start_beat == 8.0
    assert clip.length_beats == pytest.approx(pattern.length_beats)


def test_painting_nowhere_is_refused(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    assert studio.paint_pattern("nope", pattern.id, 0.0) is None
    assert studio.paint_pattern(track.id, "nope", 0.0) is None


def test_editing_a_pattern_changes_every_place_it_is_painted(beat):
    """The FL model: the playlist holds instances, not copies."""
    studio, track = beat
    pattern = studio.create_pattern()
    studio.paint_pattern(track.id, pattern.id, 0.0)
    studio.paint_pattern(track.id, pattern.id, 8.0)
    before = render_track(studio, track)
    assert not np.any(before), "an empty pattern is silent"

    studio.toggle_step(pattern.id, "kick", 0)
    after = render_track(studio, track)
    tm = studio.project.score.tempo_map
    for start in (0.0, 8.0):
        at = int(round(tm.beat_to_time(start) * SR))
        assert np.max(np.abs(after[at:at + SR // 10])) > 0.05, f"no kick at beat {start}"


def test_making_a_placement_unique_lets_it_differ(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    studio.toggle_step(pattern.id, "kick", 0)
    studio.paint_pattern(track.id, pattern.id, 0.0)
    second = studio.paint_pattern(track.id, pattern.id, 8.0)

    twin = studio.make_pattern_unique(second.id)
    studio.toggle_step(twin.id, "snare", 4)
    assert not on_step(pattern, "snare", 4), "the original is untouched"
    assert on_step(twin, "snare", 4)
    assert on_step(twin, "kick", 0), "the copy started identical"
    assert {h.id for h in twin.hits}.isdisjoint({h.id for h in pattern.hits})


def test_moving_placements_stops_at_the_start_of_the_song(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    clip = studio.paint_pattern(track.id, pattern.id, 2.0)
    studio.move_pattern_clips([clip.id], -10.0)
    assert clip.start_beat == 0.0


def test_a_placement_can_move_to_another_beat_track(beat):
    studio, track = beat
    other = studio.add_beat_track("Other")
    pattern = studio.create_pattern()
    clip = studio.paint_pattern(track.id, pattern.id, 0.0)
    assert studio.move_pattern_clips([clip.id], 0.0, to_track=other.id)
    assert clip.track_id == other.id


def test_stretching_a_placement_loops_the_pattern(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    studio.toggle_step(pattern.id, "kick", 0)
    clip = studio.paint_pattern(track.id, pattern.id, 0.0)
    studio.resize_pattern_clip(clip.id, pattern.length_beats * 3)
    assert len(pt.positions(pattern, clip.length_beats)) == 3


def test_deleting_a_pattern_removes_every_placement(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    studio.paint_pattern(track.id, pattern.id, 0.0)
    studio.paint_pattern(track.id, pattern.id, 8.0)
    studio.delete_pattern(pattern.id)
    assert studio.project.pattern_clips == []


def test_deleting_the_track_takes_its_placements_but_keeps_the_pattern(beat):
    """Placements left behind would never play but would still hold the song long."""
    studio, track = beat
    pattern = studio.create_pattern()
    studio.paint_pattern(track.id, pattern.id, 64.0)
    studio.delete_track(track.id)
    assert studio.project.pattern_clips == []
    assert studio.project.pattern_by_id(pattern.id) is not None
    assert studio.project.end_beat() < 64.0


def test_placements_count_towards_the_length_of_the_song(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    studio.paint_pattern(track.id, pattern.id, 100.0)
    assert studio.project.end_beat() >= 100.0 + pattern.length_beats


# --------------------------------------------------------------------------
# What is heard
# --------------------------------------------------------------------------
def test_a_step_edit_is_heard_not_just_stored(beat):
    """The cache must notice, or the old drums keep playing."""
    studio, track = beat
    pattern = studio.create_pattern()
    studio.toggle_step(pattern.id, "kick", 0)
    studio.paint_pattern(track.id, pattern.id, 0.0)
    renderer = Renderer(studio.session)
    request = RenderRequest(track_ids=[track.id], tail_seconds=0.5)
    before = renderer.render(request).audio.copy()

    studio.toggle_step(pattern.id, "snare", 8)
    after = renderer.render(request).audio
    assert not np.array_equal(before, after), "the same renderer served the stale buffer"


def test_a_grid_change_is_heard_too(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    pattern.hits.append(DrumHit(beat=1.06, lane="snare"))
    studio.paint_pattern(track.id, pattern.id, 0.0)
    renderer = Renderer(studio.session)
    request = RenderRequest(track_ids=[track.id], tail_seconds=0.5)
    before = renderer.render(request).audio.copy()

    studio.set_pattern_grid(pattern.id, strength=0.0)
    assert not np.array_equal(before, renderer.render(request).audio)


def test_a_song_of_nothing_but_drums_plays(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    for step, lane in ((0, "kick"), (4, "snare"), (8, "kick"), (12, "snare")):
        studio.toggle_step(pattern.id, lane, step)
    studio.paint_pattern(track.id, pattern.id, 0.0)
    result = Renderer(studio.session).render(RenderRequest(tail_seconds=0.5))
    assert np.max(np.abs(result.audio)) > 0.05


def test_a_muted_placement_is_silent(beat):
    studio, track = beat
    pattern = studio.create_pattern()
    studio.toggle_step(pattern.id, "kick", 0)
    clip = studio.paint_pattern(track.id, pattern.id, 0.0)
    clip.mute = True
    audio = render_track(studio, track)
    assert audio is None or not np.any(audio)


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def test_patterns_survive_being_saved_and_loaded(beat):
    studio, track = beat
    pattern = studio.create_pattern(bars=2)
    studio.set_pattern_grid(pattern.id, swing=0.2, strength=0.8)
    studio.toggle_step(pattern.id, "open_hat", 14)
    studio.paint_pattern(track.id, pattern.id, 4.0, length_beats=24.0)

    loaded = from_jsonable(Project, to_jsonable(studio.project))
    again = loaded.pattern_by_id(pattern.id)
    assert again is not None and again.bars == 2
    assert (again.swing, again.strength) == (0.2, 0.8)
    assert [(h.lane, h.beat) for h in again.hits] == [(h.lane, h.beat) for h in pattern.hits]
    assert loaded.pattern_clips[0].length_beats == 24.0
    assert loaded.track_by_id(track.id).kind == "beat"


def test_an_older_project_opens_with_no_patterns_and_singing_tracks():
    data = to_jsonable(Project())
    for key in ("patterns", "pattern_clips"):
        data.pop(key, None)
    loaded = from_jsonable(Project, data)
    assert loaded.patterns == [] and loaded.pattern_clips == []


# --------------------------------------------------------------------------
# From hits to a pattern
# --------------------------------------------------------------------------
def test_hits_become_beats_through_the_tempo_map(beat):
    studio, _track = beat
    tm = studio.project.score.tempo_map
    hits = [fake_hit(tm.beat_to_time(b), lane) for b, lane in ((0.0, "kick"), (1.0, "snare"))]
    pattern = pt.hits_to_pattern(hits, tm, 0.0, 0.0, bars=1)
    assert [h.beat for h in pattern.hits] == pytest.approx([0.0, 1.0])


def test_a_count_in_before_the_song_is_allowed_for(beat):
    """The capture starts bars before beat zero, so its first sample is negative."""
    studio, _track = beat
    tm = studio.project.score.tempo_map
    origin = tm.beat_to_time(-8.0)
    hits = [fake_hit(tm.beat_to_time(b) - origin, lane)
            for b, lane in ((-6.0, "hat"), (0.0, "kick"), (2.0, "snare"))]
    pattern = pt.hits_to_pattern(hits, tm, -8.0, 0.0, bars=1)
    kept = sorted((h.beat, h.lane) for h in pattern.hits)
    assert [lane for _b, lane in kept] == ["kick", "snare"], "the count-in is not the pattern"
    assert [b for b, _l in kept] == pytest.approx([0.0, 2.0], abs=1e-6)


def test_a_hair_early_downbeat_is_kept_and_anything_after_the_end_is_not(beat):
    studio, _track = beat
    tm = studio.project.score.tempo_map
    hits = [fake_hit(tm.beat_to_time(b) - tm.beat_to_time(-1.0), "kick")
            for b in (-0.05, 1.0, 4.2)]
    pattern = pt.hits_to_pattern(hits, tm, -1.0, 0.0, bars=1)
    assert sorted(round(h.beat, 3) for h in pattern.hits) == [-0.05, 1.0]


# --------------------------------------------------------------------------
# Recording, then converting when asked
# --------------------------------------------------------------------------
GROOVE = ((0.0, "kick"), (1.0, "snare"), (2.0, "kick"), (2.5, "hat"), (3.0, "snare"))


def recorded(studio, track, audio, **kwargs):
    """Record a take and hand back the clip it became."""
    record_into(studio, track, audio, **kwargs)
    return studio.project.clips_on(track.id)[-1]


def verse(studio):
    return studio.project.ordered_sections()[0]


def test_a_take_on_a_beat_track_is_a_clip_you_can_see(beat):
    """No more turning straight into drums: there is a waveform to look at."""
    studio, track = beat
    record_into(studio, track, beatboxed(studio, GROOVE), section=verse(studio))
    assert studio.project.clips_on(track.id), "the take should be an ordinary clip"
    assert studio.project.patterns == []


def test_converting_a_clip_puts_its_hits_on_the_right_steps(beat):
    studio, track = beat
    clip = recorded(studio, track, beatboxed(studio, GROOVE), section=verse(studio))
    pattern, placement = studio.convert_clip_to_beatbox(clip.id)
    assert placement.track_id == track.id, "the drums go on the track it came from"
    for beat_at, lane in GROOVE:
        assert on_step(pattern, lane, int(beat_at * 4)), f"{lane} on beat {beat_at}"


def test_converting_mutes_the_recording_rather_than_deleting_it(beat):
    studio, track = beat
    clip = recorded(studio, track, beatboxed(studio, GROOVE), section=verse(studio))
    studio.convert_clip_to_beatbox(clip.id)
    assert clip.mute
    assert studio.project.take_by_id(clip.take_id) is not None


def test_converting_is_one_undo_step_that_brings_the_recording_back(beat):
    studio, track = beat
    clip = recorded(studio, track, beatboxed(studio, GROOVE), section=verse(studio))
    depth = len(studio.session._undo)
    studio.convert_clip_to_beatbox(clip.id)
    assert len(studio.session._undo) == depth + 1

    assert studio.session.undo()
    assert not studio.project.clip_by_id(clip.id).mute
    assert studio.project.patterns == [] and studio.project.pattern_clips == []


def test_the_drums_are_as_long_as_the_beatboxing_not_the_section(beat):
    """The verse is one bar. Three bars of beatboxing must not be cut to one."""
    studio, track = beat
    three_bars = tuple((b + 4.0 * bar, lane) for bar in range(3) for b, lane in GROOVE)
    clip = recorded(studio, track, beatboxed(studio, three_bars), section=verse(studio))
    pattern, _placement = studio.convert_clip_to_beatbox(clip.id)
    assert pattern.bars == 3
    for beat_at, lane in three_bars:
        assert on_step(pattern, lane, int(beat_at * 4)), f"{lane} on beat {beat_at} was cut off"


def test_the_drums_start_at_the_bar_the_beatboxing_starts(beat):
    studio, track = beat
    in_bar_two = tuple((b + 4.0, lane) for b, lane in GROOVE)
    clip = recorded(studio, track, beatboxed(studio, in_bar_two), section=verse(studio))
    pattern, placement = studio.convert_clip_to_beatbox(clip.id)
    assert placement.start_beat == pytest.approx(4.0)
    for beat_at, lane in GROOVE:
        assert on_step(pattern, lane, int(beat_at * 4))


def test_a_count_in_is_left_out_of_the_drums(beat):
    studio, track = beat
    audio = beatboxed(studio, GROOVE, audio_start_beat=-8.0)
    clip = recorded(studio, track, audio, record_beat=-8.0, start_beat=0.0,
                    section=verse(studio))
    pattern, placement = studio.convert_clip_to_beatbox(clip.id)
    assert placement.start_beat == pytest.approx(0.0)
    assert pattern.bars == 1
    for beat_at, lane in GROOVE:
        assert on_step(pattern, lane, int(beat_at * 4))


def test_latency_is_taken_out_before_quantizing(beat):
    """A round trip of 90 ms is more than half a sixteenth at most tempos."""
    studio, track = beat
    latency = int(0.09 * SR)
    clip = recorded(studio, track, beatboxed(studio, GROOVE, latency=latency),
                    latency=latency, section=verse(studio))
    pattern, _placement = studio.convert_clip_to_beatbox(clip.id)
    for beat_at, lane in GROOVE:
        assert on_step(pattern, lane, int(beat_at * 4)), f"{lane} slid late by the latency"


def test_a_clip_with_no_beatboxing_is_left_alone(beat):
    studio, track = beat
    clip = recorded(studio, track, np.zeros(SR * 2, dtype=np.float32), section=verse(studio))
    depth = len(studio.session._undo)
    assert studio.convert_clip_to_beatbox(clip.id) is None
    assert not clip.mute and studio.project.patterns == []
    assert len(studio.session._undo) == depth


def test_converting_a_whole_track_is_one_undo_step(beat):
    studio, track = beat
    verse_section, chorus = studio.project.ordered_sections()[:2]
    recorded(studio, track, beatboxed(studio, GROOVE), section=verse_section)
    later = tuple((b + 4.0, lane) for b, lane in GROOVE)
    recorded(studio, track, beatboxed(studio, later, audio_start_beat=4.0),
             record_beat=4.0, start_beat=4.0, section=chorus)
    depth = len(studio.session._undo)

    assert studio.convert_track_to_beatbox(track.id) == 2
    assert len(studio.session._undo) == depth + 1
    assert all(c.mute for c in studio.project.clips_on(track.id))


def test_converting_the_chosen_clips_is_one_undo_step(beat):
    studio, track = beat
    clip = recorded(studio, track, beatboxed(studio, GROOVE), section=verse(studio))
    depth = len(studio.session._undo)
    assert studio.convert_clips_to_beatbox([clip.id]) == 1
    assert len(studio.session._undo) == depth + 1


def test_converted_drums_play_on_a_singing_track(beat):
    """Drums live wherever the beatboxing was recorded, not only on beat tracks."""
    studio, _track = beat
    voice = studio.project.tracks[0]
    clip = recorded(studio, voice, beatboxed(studio, GROOVE), section=verse(studio))
    _pattern, placement = studio.convert_clip_to_beatbox(clip.id)
    assert placement.track_id == voice.id
    assert np.max(np.abs(render_track(studio, voice))) > 0.05


# --------------------------------------------------------------------------
# Recording keeps going, and can be watched
# --------------------------------------------------------------------------
def start_capturing(studio, track, **kwargs) -> dict:
    """Start a recording against a stand-in engine; return what it was asked."""
    track.armed = True
    studio.audio.ready = True
    asked: dict = {}
    studio.engine.start_record = lambda path, from_frame, **k: asked.update(
        k, from_frame=from_frame
    )
    studio.start_recording(verse(studio), **kwargs)
    studio._recording_context = None
    return asked


def test_pressing_record_keeps_going_until_it_is_stopped(beat):
    """Stopping at the section's end is what cut beatbox takes off."""
    studio, track = beat
    assert start_capturing(studio, track)["stop_at"] is None


def test_recording_a_section_from_the_board_still_stops_at_its_end(beat):
    studio, track = beat
    asked = start_capturing(studio, track, punch_out=True)
    assert asked["stop_at"] == studio.beat_to_frame(verse(studio).end_beat + 1.0)


def test_the_take_is_there_to_draw_while_it_records(beat):
    studio, track = beat
    assert studio.recording_view() is None, "nothing to draw when not recording"

    studio._recording_context = {"tracks": [track.id], "record_beat": -8.0}
    # Three blocks of a take, through the engine's bounded summary rather than
    # the per-block Python list it used to keep (see test_fixes_engine.py).
    studio.engine._reset_rec_peaks()
    for peak in (0.1, 0.6, 0.3):
        studio.engine._fold_rec_peak(peak)
    studio.engine._rec_frames = 768
    view = studio.recording_view()
    studio._recording_context = None

    assert view["tracks"] == [track.id]
    assert view["start_beat"] == -8.0
    assert view["peaks"] == pytest.approx([0.1, 0.6, 0.3])
    assert view["frames_per_peak"] == pytest.approx(256.0)
