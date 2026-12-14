"""A new take over a part sung in one go (a whole-song clip with no section).

Recording into a section used to mute that section's older takes and nothing
else, so on a part like Mary's whole-song Lead the old singing kept playing
under the new take. Now only the covered stretch of the old clip goes quiet, in
the recording's own undo step.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import soundfile as sf  # noqa: E402

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core import clip_edit  # noqa: E402
from acapella.core.model import Clip, Take  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402

SR = 48000


def _whole_song_clip(studio, track_id: str) -> Clip:
    project = studio.project
    seconds = project.score.tempo_map.beat_to_time(8.0)
    audio = (0.2 * np.sin(np.arange(int(seconds * SR)) * 2 * np.pi * 220 / SR)).astype(np.float32)
    sf.write(str(studio.session.audio_dir / "whole.wav"), audio, SR, subtype="FLOAT")
    studio.session.begin("whole song clip")
    take = Take(id="take_whole", track_id=track_id, section_id="", file="whole.wav",
                start_beat=0.0, duration=seconds, sample_rate=SR, channels=1, name="Whole song")
    clip = Clip(id="clip_whole", track_id=track_id, take_id=take.id, section_id="",
                start_beat=0.0, name="Whole song")
    project.takes.append(take)
    project.clips.append(clip)
    studio.session.commit("clips")
    return clip


def _record(studio, track_id: str, section, beats: float, tmp_path: Path, name="take.wav"):
    tm = studio.project.score.tempo_map
    seconds = tm.beat_to_time(section.start_beat + beats) - tm.beat_to_time(section.start_beat)
    data = (0.3 * np.sin(np.arange(int(seconds * SR)) * 2 * np.pi * 330 / SR)).astype(np.float32)
    path = tmp_path / name
    sf.write(str(path), data, SR, subtype="FLOAT")
    result = RecordResult(path=path, start_frame=0, frames=len(data), sample_rate=SR,
                          channels=1, latency_samples=0)
    context = {"tracks": [track_id], "midi_tracks": [], "section_id": section.id if section else "",
               "record_beat": section.start_beat, "start_beat": section.start_beat, "stamp": "t"}
    return studio._takes_from_recording(result, context)


def test_a_take_in_a_section_silences_only_that_stretch_of_a_whole_song_clip(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    _whole_song_clip(studio, track.id)
    verse, chorus = studio.project.ordered_sections()
    takes = _record(studio, track.id, chorus, 4.0, tmp_path)
    assert len(takes) == 1
    tm = studio.project.score.tempo_map
    clips = studio.project.clips_on(track.id)
    old = [c for c in clips if c.take_id == "take_whole"]
    audible = [c for c in old if not c.mute]
    quiet = [c for c in old if c.mute]
    assert len(audible) == 1 and len(quiet) == 1
    # The verse half still plays; the chorus half is the muted piece.
    a0, a1 = clip_edit.span_seconds(studio.project, audible[0])
    q0, q1 = clip_edit.span_seconds(studio.project, quiet[0])
    chorus_t = tm.beat_to_time(chorus.start_beat)
    assert a0 == pytest.approx(0.0) and a1 == pytest.approx(chorus_t, abs=0.02)
    assert q0 == pytest.approx(chorus_t, abs=0.02)
    # The new take is the one heard in the chorus.
    new = next(c for c in clips if c.take_id == takes[0].id)
    assert not new.mute
    # One undo puts the whole-song clip back, whole and audible.
    assert studio.session.undo()
    old = [c for c in studio.project.clips_on(track.id) if c.take_id == "take_whole"]
    assert len(old) == 1 and not old[0].mute
    assert clip_edit.span_seconds(studio.project, old[0])[1] == pytest.approx(tm.beat_to_time(8.0), abs=0.02)
    assert not any(c.take_id == takes[0].id for c in studio.project.clips)


def test_the_mix_no_longer_doubles_the_part(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    for t in studio.project.tracks[1:]:
        t.mute = True
    _whole_song_clip(studio, track.id)
    verse, chorus = studio.project.ordered_sections()
    _record(studio, track.id, chorus, 4.0, tmp_path)
    tm = studio.project.score.tempo_map
    span = slice(int(tm.beat_to_time(chorus.start_beat + 0.25) * SR),
                 int(tm.beat_to_time(chorus.end_beat - 0.25) * SR))
    studio.renderer.invalidate()
    heard = studio.renderer.render_track(studio.project.track_by_id(track.id))[span]
    # The same part with the whole-song clip silenced everywhere: the chorus
    # must sound exactly like that, i.e. the new take alone.
    for c in studio.project.clips_on(track.id):
        if c.take_id == "take_whole":
            c.mute = True
    studio.renderer.invalidate()
    alone = studio.renderer.render_track(studio.project.track_by_id(track.id))[span]
    assert np.max(np.abs(heard)) > 0.01
    np.testing.assert_allclose(heard, alone, atol=1e-6)


def test_takes_in_the_same_section_still_become_lanes(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    verse, chorus = studio.project.ordered_sections()
    first = _record(studio, track.id, verse, 4.0, tmp_path, "a.wav")
    second = _record(studio, track.id, verse, 4.0, tmp_path, "b.wav")
    clips = {c.take_id: c for c in studio.project.clips_on(track.id)}
    assert clips[first[0].id].mute and not clips[second[0].id].mute
    assert len(clips) == 2                 # muted whole as a lane, not split
