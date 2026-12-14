"""AI Voice: the written parts -> a singing job, and sung results -> takes on the parts' tracks.

The singing itself (SoulX-Singer on the GPU) runs in ai/ and is exercised there; here a hand-made result
stands in for it so this runs in the normal suite.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import ai_voice as AV  # noqa: E402
from acapella.core.from_recording import EngineRun  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402


def _studio(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Voice Test"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"), apply_presets=True)
    studio.save_project(tmp_path / "Voice Test")
    return studio


def _fake_run(studio, job, folder: Path) -> EngineRun:
    folder.mkdir(parents=True, exist_ok=True)
    done = []
    for p in job["parts"]:
        f = folder / f"{p['name']}.wav"
        sf.write(f, 0.1 * np.sin(np.arange(48000) / 8.0).astype(np.float32), 48000)
        done.append({"name": p["name"], "file": f.name})
    return EngineRun({"voice": job["voice"], "parts": done, "job": job}, folder, [])


def test_the_job_carries_each_parts_notes_in_seconds_with_lyrics_and_choices(tmp_path):
    studio = _studio(tmp_path)
    parts = studio.project.score.parts
    parts[0].notes[0].lyric = "Glo"
    job = AV.make_job(studio, "Me", [{"part_id": parts[0].id, "words": "lyrics", "octave": -1},
                                     {"part_id": parts[3].id, "words": "ooh", "octave": 0}], 12)
    assert job["voice"] == "Me" and job["steps"] == 12
    a, b = job["parts"]
    assert a["name"] == parts[0].name and a["octave"] == -1 and b["words"] == "ooh"
    tm = studio.project.score.tempo_map
    first = sorted(parts[0].notes, key=lambda n: n.start_beat)[0]
    assert a["notes"][0][:3] == [tm.beat_to_time(first.start_beat), tm.beat_to_time(first.end_beat), first.pitch]
    assert a["notes"][0][3] == "Glo"
    assert len(a["notes"]) == len(parts[0].notes)


def test_sung_parts_land_on_their_tracks_and_a_newer_take_mutes_the_older(tmp_path):
    studio = _studio(tmp_path)
    parts = studio.project.score.parts
    job = AV.make_job(studio, "Me", [{"part_id": p.id} for p in parts[:2]], 12)
    placed = AV.apply_sung(studio, _fake_run(studio, job, tmp_path / "run1"))
    assert placed == [parts[0].name, parts[1].name]
    track = next(t for t in studio.project.tracks if t.part_id == parts[0].id)
    clips = studio.project.clips_on(track.id)
    assert [c.name for c in clips] == ["AI voice (Me)"] and not clips[0].mute
    assert track.source_blend == 1.0
    AV.apply_sung(studio, _fake_run(studio, AV.make_job(studio, "Me", [{"part_id": parts[0].id}], 12),
                                    tmp_path / "run2"))
    clips = studio.project.clips_on(track.id)
    assert [c.mute for c in clips] == [True, False], "only the newest AI take sounds"


def test_ai_takes_are_not_offered_as_voice_samples(tmp_path):
    studio = _studio(tmp_path)
    part = studio.project.score.parts[0]
    AV.apply_sung(studio, _fake_run(studio, AV.make_job(studio, "Me", [{"part_id": part.id}], 12),
                                    tmp_path / "run"))
    assert AV.voice_takes(studio) == []
