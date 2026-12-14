"""The drum kit made of the singer's own sounds.

Three promises:

* **Converting keeps your sounds.** Each drum's sound is a real hit cut from the
  take, and the drums you then hear are those hits -- not the synthesised kit.
* **A sound can be re-dubbed on its own**, as one undo step, without touching the
  hits or the rest of the kit.
* **The render invariant still holds.** A window of a pattern playing sampled
  sounds is sample-identical to the same stretch of the full render.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core.model import DrumSound, Pattern, PatternClip, Project  # noqa: E402
from acapella.dsp import drums, kit  # noqa: E402
from acapella.dsp import patterns as pt  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_beat_studio import (  # noqa: E402,F401
    SR, beat, beatboxed, fake_hit, record_into, render_track,
)

GROOVE = [
    (0.0, "kick"), (0.5, "hat"), (1.0, "snare"), (1.5, "hat"),
    (2.0, "kick"), (2.5, "hat"), (3.0, "snare"), (3.5, "hat"),
]


def converted(studio, track):
    record_into(studio, track, beatboxed(studio, GROOVE))
    clip = studio.project.clips[-1]
    made = studio.convert_clip_to_beatbox(clip.id)
    assert made is not None
    pattern, placement = made
    return clip, pattern, placement


# --------------------------------------------------------------------------
# Choosing the cleanest hit
# --------------------------------------------------------------------------
def test_the_cleanest_hit_of_each_drum_is_kept():
    hits = [
        fake_hit(0.00, "kick"),
        fake_hit(0.05, "hat"),        # sung straight over the kick's tail
        fake_hit(1.00, "kick"),       # the same kick with room to ring
        fake_hit(2.00, "snare"),
    ]
    regions = kit.choose_sounds(hits, duration=3.0)
    assert set(regions) == {"kick", "hat", "snare"}
    start, end = regions["kick"]
    assert start == pytest.approx(1.0 - kit.PRE_ROLL_SECONDS)
    assert end == pytest.approx(1.0 + kit.SOUND_SECONDS["kick"])


def test_a_sound_never_runs_into_the_next_hit():
    hits = [fake_hit(0.0, "open_hat"), fake_hit(0.2, "kick")]
    start, end = kit.choose_sounds(hits, duration=1.0)["open_hat"]
    assert end < 0.2


def test_a_click_too_short_to_be_a_drum_is_not_a_sound():
    hits = [fake_hit(0.0, "snare"), fake_hit(0.01, "hat"), fake_hit(0.5, "hat")]
    regions = kit.choose_sounds(hits, duration=1.0)
    assert "snare" not in regions


def test_a_prepared_sound_is_faded_scaled_and_read_only():
    rng = np.random.default_rng(3)
    raw = rng.standard_normal(4800).astype(np.float32) * 0.2
    out = kit.prepare(raw, SR)
    assert not out.flags.writeable
    assert float(np.max(np.abs(out))) == pytest.approx(kit.PEAK, rel=1e-4)
    assert abs(float(out[0])) < 1e-6 and abs(float(out[-1])) < 0.05


# --------------------------------------------------------------------------
# Playing them
# --------------------------------------------------------------------------
def test_a_hit_plays_the_sound_it_is_given():
    project = Project()
    tm = project.score.tempo_map
    pattern = Pattern(bars=1)
    pattern.hits = [pt.DrumHit(beat=0.0, lane="kick")]
    clip = PatternClip(pattern_id=pattern.id, start_beat=0.0, length_beats=4.0)
    mine = np.linspace(1.0, 0.0, 500, dtype=np.float32)
    out = pt.render_clip(pattern, clip, tm, SR, 0, 1000, voices={"kick": mine})
    assert np.allclose(out[:500], mine)
    assert not np.any(out[500:])


def test_a_drum_with_no_sound_of_its_own_falls_back_to_the_built_in():
    project = Project()
    pattern = Pattern(bars=1)
    pattern.hits = [pt.DrumHit(beat=0.0, lane="snare")]
    clip = PatternClip(pattern_id=pattern.id, length_beats=4.0)
    built_in = drums.voice("snare", SR)
    out = pt.render_clip(pattern, clip, project.score.tempo_map, SR, 0, built_in.size,
                         voices={"kick": np.ones(10, dtype=np.float32)})
    assert np.allclose(out, built_in)


@pytest.mark.parametrize("start", [0, 7919, 24000, 50111])
def test_a_window_of_sampled_drums_matches_the_full_render(start):
    project = Project()
    tm = project.score.tempo_map
    pattern = Pattern(bars=1)
    pattern.hits = [pt.DrumHit(beat=b, lane=l) for b, l in
                    [(0.0, "kick"), (0.5, "open_hat"), (1.0, "snare"), (2.75, "hat")]]
    clip = PatternClip(pattern_id=pattern.id, start_beat=1.0, length_beats=8.0)
    rng = np.random.default_rng(9)
    voices = {lane: kit.prepare(rng.standard_normal(9000).astype(np.float32), SR)
              for lane in ("kick", "open_hat", "snare")}
    full = pt.render_clip(pattern, clip, tm, SR, 0, 5 * SR, voices=voices)
    window = pt.render_clip(pattern, clip, tm, SR, start, 3000, voices=voices)
    assert np.array_equal(window, full[start:start + 3000])


# --------------------------------------------------------------------------
# Converting keeps them
# --------------------------------------------------------------------------
def test_converting_keeps_a_sound_per_drum_from_the_take(beat):
    studio, track = beat
    clip, pattern, _placement = converted(studio, track)
    take = studio.project.take_by_id(clip.take_id)
    heard = {h.lane for h in pattern.hits}
    kept = {s.lane for s in pattern.sounds}
    assert kept and kept <= heard
    assert {"kick", "snare"} <= kept
    for sound in pattern.sounds:
        assert sound.take_id == clip.take_id
        assert 0.0 <= sound.start < sound.end <= take.duration
        assert sound.end - sound.start >= kit.MIN_SOUND_SECONDS


def test_the_drums_you_hear_are_your_sounds(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    yours = render_track(studio, track)
    key = studio.renderer.track_key(track)

    studio.session.begin("test")
    pattern.sounds = []
    studio.session.commit("test")
    assert studio.renderer.track_key(track) != key, "changing the kit is a cache miss"
    built_in = render_track(studio, track)
    n = min(len(yours), len(built_in))
    assert not np.allclose(yours[:n], built_in[:n], atol=1e-3)


def test_the_kit_survives_saving(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    back = from_jsonable(Project, to_jsonable(studio.project))
    again = back.pattern_by_id(pattern.id)
    assert [to_jsonable(s) for s in again.sounds] == [to_jsonable(s) for s in pattern.sounds]
    assert isinstance(again.sounds[0], DrumSound)


def test_an_old_project_without_sounds_still_opens():
    data = to_jsonable(Project())
    data["patterns"] = [{"id": "pat_old", "name": "Old", "hits": []}]
    project = from_jsonable(Project, data)
    assert project.patterns[0].sounds == []


def test_make_unique_copies_the_kit_too(beat):
    studio, track = beat
    _clip, pattern, placement = converted(studio, track)
    twin = studio.make_pattern_unique(placement.id)
    assert [s.lane for s in twin.sounds] == [s.lane for s in pattern.sounds]
    twin.sounds.clear()
    assert pattern.sounds, "the copy's kit is its own"


def test_going_back_to_a_built_in_sound_is_one_undo_step(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    depth = len(studio.session._undo)
    assert studio.clear_drum_sound(pattern.id, "kick")
    assert pattern.sound_for("kick") is None
    assert np.array_equal(studio.drum_voice(pattern.id, "kick"), drums.voice("kick", SR))
    assert len(studio.session._undo) == depth + 1
    assert not studio.clear_drum_sound(pattern.id, "kick"), "nothing left to clear"


def test_drum_voice_plays_the_sound_when_there_is_one(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    sound = pattern.sound_for("snare")
    assert np.array_equal(studio.drum_voice(pattern.id, "snare"),
                          studio.renderer.drum_sound(sound))


# --------------------------------------------------------------------------
# Dubbing one sound
# --------------------------------------------------------------------------
def dub(studio, track, pattern, lane, audio, latency=0):
    path = studio.session.audio_dir / f"raw-dub-{np.random.randint(1e9)}.wav"
    sf.write(str(path), audio, SR, subtype="FLOAT")
    result = RecordResult(path=path, start_frame=0, frames=len(audio), sample_rate=SR,
                          channels=1, latency_samples=latency, input_name="Test")
    context = {
        "tracks": [track.id], "record_beat": 0.0, "start_beat": 0.0, "section_id": "",
        "raw_path": path, "stamp": "20260915-000000",
        "dub": {"pattern_id": pattern.id, "lane": lane},
    }
    return studio._takes_from_recording(result, context), path


def one_sound(latency: int = 0) -> np.ndarray:
    audio = np.zeros(int(1.5 * SR) + latency, dtype=np.float32)
    rng = np.random.default_rng(1)
    sound = (rng.standard_normal(int(0.2 * SR)) * np.exp(-np.linspace(0, 8, int(0.2 * SR))))
    at = int(0.4 * SR) + latency
    audio[at:at + sound.size] = (sound * 0.6).astype(np.float32)
    return audio


def test_a_dub_replaces_one_drum_and_nothing_else(beat):
    studio, track = beat
    clip, pattern, _placement = converted(studio, track)
    hits_before = [to_jsonable(h) for h in pattern.hits]
    others = {s.lane: to_jsonable(s) for s in pattern.sounds if s.lane != "kick"}
    clips_before = len(studio.project.clips)
    depth = len(studio.session._undo)

    takes, raw = dub(studio, track, pattern, "kick", one_sound(latency=480), latency=480)

    assert len(takes) == 1
    sound = pattern.sound_for("kick")
    assert sound.take_id == takes[0].id
    assert sound.start == pytest.approx(0.4 + 480 / SR - kit.PRE_ROLL_SECONDS, abs=0.01)
    assert [to_jsonable(h) for h in pattern.hits] == hits_before
    assert {s.lane: to_jsonable(s) for s in pattern.sounds if s.lane != "kick"} == others
    assert len(studio.project.clips) == clips_before, "a dub is not a clip in the song"
    assert len(studio.session._undo) == depth + 1
    assert not raw.exists(), "the raw capture is tidied away"


def test_a_silent_dub_changes_nothing_and_says_so(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    before = to_jsonable(pattern.sound_for("snare"))
    takes, _raw = dub(studio, track, pattern, "snare", np.zeros(SR, dtype=np.float32))
    assert takes == []
    assert to_jsonable(pattern.sound_for("snare")) == before
    assert any("snare" in w.lower() for w in studio.render_state.warnings)


def test_a_dub_needs_audio_running(beat):
    from acapella.audio.engine import EngineError

    studio, track = beat
    pattern = studio.create_pattern()
    with pytest.raises(EngineError):
        studio.start_sound_dub(pattern.id, "kick")


# --------------------------------------------------------------------------
# The beats of one take
# --------------------------------------------------------------------------
def test_a_converted_clip_knows_its_beats(beat):
    studio, track = beat
    record_into(studio, track, beatboxed(studio, GROOVE))
    clip = studio.project.clips[-1]
    assert studio.beats_for_clip(clip.id) is None
    studio.convert_clip_to_beatbox(clip.id)
    pattern, placement = studio.beats_for_clip(clip.id)
    assert pattern.source_take_id == clip.take_id
    assert placement.pattern_id == pattern.id and placement.track_id == clip.track_id


def test_moving_a_hit_is_one_undo_step_and_stays_in_the_loop(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    hit = pattern.hits[0]
    # A converted pattern's rows are the singer's own sounds, so move it to another of those.
    other = next(lane for lane in pattern.lane_ids() if lane != hit.lane)
    depth = len(studio.session._undo)
    assert studio.move_hit(pattern.id, hit.id, beat=1.3, lane=other)
    assert (hit.beat, hit.lane) == (pytest.approx(1.3), other)
    assert len(studio.session._undo) == depth + 1

    studio.move_hit(pattern.id, hit.id, beat=-2.0)
    assert hit.beat == 0.0
    studio.move_hit(pattern.id, hit.id, beat=pattern.length_beats + 5)
    assert pt.in_span(pattern, hit.beat), "never dragged somewhere it would vanish"
    assert not studio.move_hit(pattern.id, hit.id, lane="cowbell")


def test_adding_and_deleting_hits(beat):
    studio, track = beat
    _clip, pattern, _placement = converted(studio, track)
    count = len(pattern.hits)
    made = studio.add_hit(pattern.id, 2.25, "hat")
    assert made and len(pattern.hits) == count + 1
    assert studio.delete_hits(pattern.id, [made])
    assert len(pattern.hits) == count
    assert not studio.delete_hits(pattern.id, ["nope"])
    assert studio.add_hit(pattern.id, 1.0, "cowbell") == ""
