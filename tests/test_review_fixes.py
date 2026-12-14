"""Regression tests for what the three-way code review found (2026-09-15).

Each test is the reviewer's reproduction turned into an assertion: it failed
before the fix. Grouped by the reviewer that found it -- the realtime engine,
rendering, and the project's data and undo history.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.audio.engine import AudioEngine, EngineError, RecordResult, TransportState  # noqa: E402
from acapella.core.model import Project, WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.dsp import correct as co  # noqa: E402
from acapella.dsp import psola  # noqa: E402
from acapella.dsp import quantize  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer, write_audio  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import sing_part  # noqa: E402

SR = 48000
BLOCK = 256


# ==========================================================================
# The realtime engine
# ==========================================================================
def steady(engine: AudioEngine, mix: np.ndarray, pos: int) -> None:
    """An engine already playing at ``pos``, as if many blocks had gone by."""
    engine.set_mix(mix)
    engine._xfade = None
    engine.play(pos)
    engine._last_state = TransportState.PLAYING
    engine._expected_pos = pos


def block(engine: AudioEngine) -> np.ndarray:
    out = np.zeros((BLOCK, 2), dtype=np.float32)
    engine._callback(out, BLOCK, None, None)
    return out


def constant(value: float, frames: int = SR) -> np.ndarray:
    return np.full((frames, 2), value, dtype=np.float32)


def test_the_loop_wraps_exactly_at_its_end():
    engine = AudioEngine(SR, BLOCK)
    ramp = (np.arange(SR, dtype=np.float32) / 1e5)
    steady(engine, np.column_stack([ramp, ramp]), 4900)
    engine.set_loop(1000, 5000, True)
    out = block(engine)
    assert np.allclose(out[:100, 0], ramp[4900:5000]), "nothing past the loop end plays"
    assert engine.position == 1000 + (BLOCK - 100), "and it carries on from the loop start"
    assert out[-1, 0] == pytest.approx(ramp[1000 + BLOCK - 100 - 1], abs=1e-6)


def test_starting_fades_in():
    engine = AudioEngine(SR, BLOCK)
    engine.set_mix(constant(0.5))
    engine.play(0)
    out = block(engine)
    assert abs(out[0, 0]) < 0.01 and out[-1, 0] == pytest.approx(0.5)


def test_stopping_fades_out_instead_of_cutting_off():
    engine = AudioEngine(SR, BLOCK)
    steady(engine, constant(0.5), 1000)
    engine.stop()
    out = block(engine)
    assert out[0, 0] == pytest.approx(0.5, abs=0.01)
    assert np.max(np.abs(np.diff(out[:, 0]))) < 0.01
    assert out[-1, 0] == 0.0


def test_a_new_mix_crossfades_in_under_the_playhead():
    engine = AudioEngine(SR, BLOCK)
    steady(engine, constant(0.5), 1000)
    engine.set_mix(constant(-0.5))
    out = block(engine)
    assert out[0, 0] == pytest.approx(0.5, abs=0.01)
    assert out[-1, 0] == pytest.approx(-0.5, abs=0.01)
    assert np.max(np.abs(np.diff(out[:, 0]))) < 0.01, "no step: no click"


def test_a_patch_under_the_playhead_crossfades():
    engine = AudioEngine(SR, BLOCK)
    steady(engine, constant(0.5), 1000)
    engine.patch_mix(0, constant(-0.5, 5000))
    out = block(engine)
    assert out[0, 0] == pytest.approx(0.5, abs=0.01)
    assert np.max(np.abs(np.diff(out[:, 0]))) < 0.01


def test_seeking_while_playing_crossfades():
    engine = AudioEngine(SR, BLOCK)
    t = np.arange(SR, dtype=np.float32) / SR
    sine = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    steady(engine, np.column_stack([sine, sine]), 1000)
    engine.seek(24000 + 123)
    out = block(engine)
    assert np.max(np.abs(np.diff(out[:, 0]))) < 0.06


def test_nan_never_reaches_the_speakers_or_the_meters():
    engine = AudioEngine(SR, BLOCK)
    bad = constant(0.2)
    bad[100:200] = np.nan
    steady(engine, bad, 0)
    out = block(engine)
    assert np.all(np.isfinite(out))
    assert np.all(np.isfinite(engine.output_peak))


def test_play_and_seek_do_nothing_to_a_take():
    engine = AudioEngine(SR, BLOCK)
    engine._state = TransportState.RECORDING
    engine._pos = 500
    engine.seek(9000)
    engine.play(123)
    assert engine.position == 500
    assert engine.state is TransportState.RECORDING


def test_a_dead_disk_writer_cannot_hang_stop(tmp_path):
    engine = AudioEngine(SR, BLOCK)
    engine._input_device = object()
    engine._in_channels = 1
    unwritable = tmp_path / "a folder, not a file"
    unwritable.mkdir()
    engine.start_record(unwritable, 0)
    indata = np.zeros((BLOCK, 1), dtype=np.float32)
    for _ in range(40):
        engine._callback(indata, np.zeros((BLOCK, 2), np.float32), BLOCK, None, None)
    began = time.monotonic()
    with pytest.raises(EngineError):
        engine.stop_record()
    assert time.monotonic() - began < 8.0


def test_count_in_clicks_are_not_doubled_on_a_later_section():
    engine = AudioEngine(SR, BLOCK)
    tm = Project().score.tempo_map
    engine.set_click_from_tempo(tm, 40.0, count_in_bars=1, count_in_from_beat=16.0)
    positions = engine._click_pos
    assert np.unique(positions).size == positions.size


# ==========================================================================
# Recording, takes and the history
# ==========================================================================
def capture(studio, audio: np.ndarray, sr: int = SR) -> Path:
    path = studio.session.audio_dir / f"raw-test-{np.random.randint(1e9)}.wav"
    sf.write(str(path), audio, sr, subtype="FLOAT")
    return path


def result_for(path: Path, frames: int, channels: int = 1) -> RecordResult:
    return RecordResult(path=path, start_frame=0, frames=frames, sample_rate=SR,
                        channels=channels, latency_samples=0, input_name="Test")


def context_for(tracks, path, **extra) -> dict:
    context = {"tracks": [t.id for t in tracks], "record_beat": 0.0, "start_beat": 0.0,
               "section_id": "", "raw_path": path, "stamp": "20260915-120000"}
    context.update(extra)
    return context


def test_parts_with_the_same_name_do_not_overwrite_each_other(tmp_path):
    studio = make(tmp_path)
    first, second = studio.project.tracks[0], studio.project.tracks[1]
    first.name = second.name = "Alto"
    first.input_channel, second.input_channel = 0, 1
    first.use_default_input = second.use_default_input = False
    audio = np.column_stack([np.full(SR, 0.1, np.float32), np.full(SR, 0.9, np.float32)])
    path = capture(studio, audio)
    takes = studio._takes_from_recording(result_for(path, SR, 2), context_for([first, second], path))
    assert len({t.file for t in takes}) == 2
    means = sorted(
        float(np.mean(sf.read(str(studio.session.audio_dir / t.file))[0])) for t in takes
    )
    assert means == pytest.approx([0.1, 0.9], abs=1e-4)


def test_a_take_after_a_deleted_one_gets_a_new_name_and_file(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    made = []
    for level in (0.1, 0.2):
        path = capture(studio, np.full(SR, level, np.float32))
        made += studio._takes_from_recording(result_for(path, SR), context_for([track], path))
    assert [t.name for t in made] == ["Take 1", "Take 2"]
    studio.delete_take(made[0].id)
    path = capture(studio, np.full(SR, 0.7, np.float32))
    third = studio._takes_from_recording(result_for(path, SR), context_for([track], path))[0]
    assert third.name == "Take 3"
    survivor = sf.read(str(studio.session.audio_dir / made[1].file))[0]
    assert float(np.mean(survivor)) == pytest.approx(0.2, abs=1e-4), "take 2 untouched"


def test_nothing_new_can_start_while_a_take_is_open(tmp_path):
    studio = make(tmp_path)
    pattern = studio.create_pattern()
    open_take = {"tracks": [studio.project.tracks[0].id], "record_beat": 0.0}
    studio._recording_context = open_take
    with pytest.raises(EngineError):
        studio.start_sound_dub(pattern.id, "kick")
    with pytest.raises(EngineError):
        studio.start_recording()
    assert studio._recording_context is open_take, "the take's own context survives"
    studio._recording_context = None


def test_a_take_stopped_during_the_count_in_is_not_kept(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    _take, good = add_audio(studio, sing_part(0, 0.0))
    good.section_id = "sec"
    path = capture(studio, np.full(SR // 2, 0.3, np.float32))     # half a second
    context = context_for([track], path, record_beat=-8.0, start_beat=0.0, section_id="sec")
    takes = studio._takes_from_recording(result_for(path, SR // 2), context)
    assert takes == []
    assert not good.mute, "the good take is still the one that plays"


def test_undoing_a_take_puts_the_board_back_not_on_recording(tmp_path, monkeypatch):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    section = studio.project.ordered_sections()[0]
    studio.project.set_status(section.id, track.id, WorkStatus.COMPED)
    path = capture(studio, np.full(SR * 2, 0.3, np.float32))
    context = context_for([track], path, section_id=section.id,
                          previous_status={(section.id, track.id): WorkStatus.COMPED})
    studio.project.set_status(section.id, track.id, WorkStatus.RECORDING)
    studio._recording_context = context
    monkeypatch.setattr(studio.engine, "stop_record", lambda: result_for(path, SR * 2))
    studio.finish_recording()
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.RECORDED
    assert studio.undo()
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.COMPED


def test_a_part_deleted_mid_take_leaves_the_recording_on_disk(tmp_path):
    studio = make(tmp_path)
    ghost = studio.project.tracks[0]
    path = capture(studio, np.full(SR, 0.3, np.float32))
    context = context_for([ghost], path)
    studio.project.tracks = studio.project.tracks[1:]
    assert studio._takes_from_recording(result_for(path, SR), context) == []
    assert path.exists()


def test_undo_waits_until_the_take_is_finished(tmp_path):
    studio = make(tmp_path)
    studio.add_track("Extra")
    studio._recording_context = {"tracks": [], "record_beat": 0.0}
    assert not studio.undo()
    studio._recording_context = None
    assert studio.undo()


def test_deleting_the_part_a_kit_came_from_keeps_the_kit(tmp_path):
    from tests.test_sampler import converted
    from tests.test_beat_studio import beat  # noqa: F401 - fixture machinery

    studio = make(tmp_path)
    studio.project.settings.sample_rate = SR
    track = studio.add_beat_track()
    _clip, pattern, _placement = converted(studio, track)
    sound = pattern.sound_for("kick")
    assert studio.delete_track(track.id)
    take = studio.project.take_by_id(sound.take_id)
    assert take is not None and take.kind == "sound"
    assert studio.project.takes_for(track.id) == []
    fresh = Renderer(studio.session)
    assert fresh.drum_sound(sound).size > 0, "still the singer's kick after reopening"


# ==========================================================================
# The session: undo steps, saving, backups
# ==========================================================================
def test_an_edit_that_changes_nothing_is_not_an_undo_step_and_keeps_redo(tmp_path):
    studio = make(tmp_path)
    studio.add_track("One")
    assert studio.session.undo()
    assert studio.session.can_redo
    depth = len(studio.session._undo)
    studio.session.begin("nothing")
    studio.session.commit("nothing")
    assert len(studio.session._undo) == depth
    assert studio.session.can_redo


def test_a_fader_drag_is_one_undo_step(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    depth = len(studio.session._undo)
    for value in np.linspace(0.0, -12.0, 50):
        studio.session.begin(f"mixer {track.id} gain", merge=True)
        track.gain_db = float(value)
        studio.session.commit("mixer")
    assert len(studio.session._undo) == depth + 1
    assert studio.session.undo()
    assert studio.project.tracks[0].gain_db == pytest.approx(0.0)


def test_different_controls_are_different_steps(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    depth = len(studio.session._undo)
    for label, field, value in (("gain", "gain_db", -3.0), ("pan", "pan", 0.5)):
        studio.session.begin(f"mixer {track.id} {label}", merge=True)
        setattr(track, field, value)
        studio.session.commit("mixer")
    assert len(studio.session._undo) == depth + 2


def test_save_as_takes_the_recordings_along(tmp_path):
    (tmp_path / "first").mkdir()
    studio = make(tmp_path / "first")
    take, _clip = add_audio(studio, sing_part(0, 0.0))
    studio.save_project(tmp_path / "copy")
    assert studio.session.folder.name.startswith("copy")
    audio, _sr = Renderer(studio.session).take_audio(take.id)
    assert audio.size > 0


def test_a_damaged_song_file_opens_from_its_newest_backup(tmp_path):
    studio = make(tmp_path)
    studio.add_track("Keep me")
    studio.session.save(backup=True)
    studio.session.save(backup=True)
    song = studio.session.folder / "song.acap"
    song.write_text("{ this is not json", encoding="utf-8")
    reopened = Session.open(studio.session.folder)
    assert reopened.recovered_from is not None
    assert any(t.name == "Keep me" for t in reopened.project.tracks)


def test_autosaves_do_not_churn_through_the_backups(tmp_path):
    studio = make(tmp_path)
    studio.session.save(backup=True)
    before = len(list(studio.session.backup_dir.glob("song-*.acap")))
    for _ in range(5):
        studio.session.save()
    assert len(list(studio.session.backup_dir.glob("song-*.acap"))) == before


# ==========================================================================
# Rendering
# ==========================================================================
def test_take_audio_follows_a_change_of_sample_rate(tmp_path):
    studio = make(tmp_path)
    take, _clip = add_audio(studio, sing_part(0, 0.0))
    renderer = studio.renderer
    first, rate = renderer.take_audio(take.id)
    studio.project.settings.sample_rate = rate * 2
    second, new_rate = renderer.take_audio(take.id)
    assert new_rate == rate * 2
    assert second.size == pytest.approx(first.size * 2, rel=0.01)


def a_level_edited_clip(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    analysis = studio.renderer.analyse(clip)
    clip.note_edit(co.note_key_for(analysis, analysis.notes[4])).gain_db = -6.0
    clip.fade_in = 1.0
    return studio, clip


def test_a_preview_window_has_the_clips_fades_and_its_sound(tmp_path):
    studio, clip = a_level_edited_clip(tmp_path)
    renderer = Renderer(studio.session)
    sr = renderer.sample_rate
    window = renderer.clip_audio_window(clip, 0.2, 0.8)
    assert window is not None
    full = renderer.clip_audio(clip)
    assert np.allclose(window, full[int(0.2 * sr):int(0.2 * sr) + window.size], atol=1e-4)


def test_a_section_export_is_the_same_audio_as_the_song(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    add_audio(studio, sing_part(1, 0.0), track_index=1)
    project = studio.project
    project.master.fx.slots = []
    project.master.normalise_on_export = False
    for bus in project.buses:
        bus.fx.slots = []
    section = project.ordered_sections()[1]
    renderer = Renderer(studio.session)
    part = renderer.render(RenderRequest(start_beat=section.start_beat,
                                         end_beat=section.end_beat, for_export=True))
    song = renderer.render(RenderRequest(for_export=True, tail_seconds=0.0))
    fade = int(0.02 * renderer.sample_rate)
    start = part.start_frame - song.start_frame
    n = len(part.audio) - fade
    assert np.allclose(part.audio[:n], song.audio[start:start + n], atol=1e-4)


def test_a_centred_bus_does_not_lose_three_decibels(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    track = studio.project.tracks[0]
    bus = studio.project.buses[0]
    bus.fx.slots, bus.pan, bus.gain_db = [], 0.0, 0.0
    renderer = Renderer(studio.session)

    def peak(output: str) -> float:
        track.output = output
        renderer.invalidate()
        return float(np.max(np.abs(renderer.render(RenderRequest(track_ids=[track.id])).audio)))

    via_master = peak("master")
    via_bus = peak(bus.id)
    assert via_bus == pytest.approx(via_master, rel=0.01)


def test_parts_with_the_same_name_are_separate_stems(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    add_audio(studio, sing_part(1, 0.0), track_index=1)
    studio.project.tracks[0].name = studio.project.tracks[1].name = "Alto 1"
    written = Renderer(studio.session).export_stems(tmp_path / "stems")
    assert len({p.name for p in written}) >= 2


def test_the_multiband_crossover_sums_flat():
    from acapella.fx.builtins import _crossover

    impulse = np.zeros((8192, 1), dtype=np.float32)
    impulse[0] = 1.0
    low, high = _crossover(impulse, 48000.0, 6500.0)
    response = np.abs(np.fft.rfft((low + high)[:, 0]))
    db = 20 * np.log10(np.maximum(response, 1e-12))
    assert np.max(np.abs(db[1:-1])) < 0.1, "no boost at the crossover"


def test_sliding_one_note_leaves_the_rest_of_the_phrase_in_time(tmp_path):
    from acapella.core.model import NoteEdit, QuantizeSettings

    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    analysis = studio.renderer.analyse(clip)
    moved, later = analysis.notes[2], analysis.notes[5]
    tmap = quantize.build_time_map(
        analysis, QuantizeSettings(enabled=False),
        edits={co.note_key_for(analysis, moved): NoteEdit(time=0.15)},
    )
    assert float(tmap.to_output(moved.start)) == pytest.approx(moved.start + 0.15, abs=0.01)
    assert float(tmap.to_output(later.start)) == pytest.approx(later.start, abs=0.005)
    assert float(tmap.output_duration) == pytest.approx(analysis.duration, abs=0.005)


def test_a_clip_shorter_than_a_pitch_period_is_not_silenced():
    y = np.full(50, 0.1, dtype=np.float32)
    out = psola.synthesize(y, SR, np.zeros(0, dtype=np.int64), np.array([400.0]))
    assert out.size == 50 and np.allclose(out, y)


def test_sixteen_bit_exports_are_dithered(tmp_path):
    quiet = np.full((4800, 2), 0.3 / 32768.0, dtype=np.float32)
    path = write_audio(tmp_path / "quiet.wav", quiet, SR, "PCM_16")
    data, _sr = sf.read(str(path), dtype="int16")
    assert np.any(data != 0), "truncation alone would round all of this to silence"
