"""Import from a recording: an engine result (MIDI + separated voices) becomes a project.

The engine itself (PyTorch, separation, pitch tracking) lives in ai/ with its own
environment; here a small hand-made result stands in for it, so this runs in the
normal suite.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.from_recording import START_BLEND, EngineRun, apply_recording  # noqa: E402
from acapella.core.model import PartRole  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402

SR = 44100
BPM = 100.0
PARTS = {"Lead": [67, 69, 71, 72], "Soprano": [64, 65, 67, 69], "Alto": [60, 62, 64, 65],
         "Tenor": [55, 57, 59, 60], "Bass": [43, 45, 47, 48]}


def _engine_result(folder: Path, with_beatbox: bool = True) -> EngineRun:
    """What ai/core/ensemble.py writes: parts.mid, stems/*.wav, result.json."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stems").mkdir(exist_ok=True)
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    meta = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM), time=0)])
    mid.tracks.append(meta)
    report = []
    for ch, (name, pitches) in enumerate(PARTS.items()):
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0),
                             mido.Message("program_change", program=52, channel=ch, time=0)])
        for p in pitches:  # one note per beat
            tr.append(mido.Message("note_on", note=p, velocity=90, channel=ch, time=0))
            tr.append(mido.Message("note_off", note=p, velocity=0, channel=ch, time=tpb))
        mid.tracks.append(tr)
        t = np.arange(int(SR * 2.4)) / SR
        sf.write(folder / "stems" / f"{name}.wav", 0.2 * np.sin(2 * np.pi * 440 * 2 ** ((pitches[0] - 69) / 12) * t),
                 SR)
        report.append({"name": name, "notes": len(pitches), "stem": f"stems/{name}.wav"})
    if with_beatbox:
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name="Vocal Percussion", time=0)])
        for _ in range(4):
            tr.append(mido.Message("note_on", note=36, velocity=100, channel=9, time=0))
            tr.append(mido.Message("note_off", note=36, velocity=0, channel=9, time=tpb))
        mid.tracks.append(tr)
        sf.write(folder / "stems" / "Vocal Percussion.wav", np.random.default_rng(0).normal(0, 0.05, SR * 2), SR)
        report.append({"name": "Vocal Percussion", "notes": 4, "drum": True, "stem": "stems/Vocal Percussion.wav"})
    mid.save(folder / "parts.mid")
    sf.write(folder / "stems" / "Original.wav", np.zeros((SR * 2, 2), np.float32), SR)
    result = {"midi": "parts.mid", "original": "stems/Original.wav", "tempo_bpm": BPM, "parts": report,
              "audio_offset_s": 0.3}
    (folder / "result.json").write_text(json.dumps(result))
    return EngineRun(result, folder, [])


def _studio(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("From Recording"))
    studio.save_project(tmp_path / "From Recording")
    return studio


def test_every_singer_becomes_a_part_with_its_voice_on_its_track(tmp_path):
    studio = _studio(tmp_path)
    apply_recording(studio, _engine_result(tmp_path / "engine"))
    project = studio.project

    names = [p.name for p in project.score.parts]
    assert names == list(PARTS), names
    roles = {p.name: p.role for p in project.score.parts}
    assert roles["Lead"] == PartRole.LEAD and roles["Bass"] == PartRole.BASS
    for part in project.score.parts:
        assert [n.pitch for n in part.notes] == PARTS[part.name], "notes arrive exactly as transcribed"

    for name in PARTS:
        track = next(t for t in project.tracks if t.name == name)
        clips = project.clips_on(track.id)
        assert len(clips) == 1 and not clips[0].mute, f"{name} should carry its separated voice"
        take = next(t for t in project.takes if t.id == clips[0].take_id)
        assert (studio.session.audio_dir / take.file).exists()
        assert track.source_blend == START_BLEND
        # the engine delayed the notes by 0.3 s to put the beats on the grid; the voice moves with them
        assert abs(clips[0].start_beat - 0.3 * BPM / 60) < 1e-6


def test_recording_and_beatbox_get_tracks_of_their_own(tmp_path):
    studio = _studio(tmp_path)
    apply_recording(studio, _engine_result(tmp_path / "engine"))
    project = studio.project

    original = next(t for t in project.tracks if t.name == "Original recording")
    assert not original.part_id and original.mute, "reference only, muted until wanted"
    assert len(project.clips_on(original.id)) == 1

    beat = next(t for t in project.tracks if t.name == "Vocal Percussion")
    assert beat.kind == "beat" and len(project.clips_on(beat.id)) == 1
    assert not any(p.role == PartRole.VOCAL_PERCUSSION for p in project.score.parts), \
        "drum notes must not become a pitched part with guide tones"


def test_project_saves_and_reopens(tmp_path):
    studio = _studio(tmp_path)
    apply_recording(studio, _engine_result(tmp_path / "engine", with_beatbox=False))
    folder = studio.save_project()
    reopened = Session.open(folder)
    assert len(reopened.project.score.parts) == len(PARTS)
    assert len(reopened.project.takes) == len(PARTS) + 1


def test_imported_song_renders(tmp_path):
    studio = _studio(tmp_path)
    apply_recording(studio, _engine_result(tmp_path / "engine"))
    studio.request_render("test")
    assert studio.wait_for_render(60)
    assert studio.engine.mix_frames > 0
