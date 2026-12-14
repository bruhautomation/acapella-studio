"""Instrument parts, the built-in synth, MIDI recording and MIDI learn, plug-in scanning.

The server side (the synth's C++ twin, live MIDI) is checked by
engine/synth_parity.py and the live checks in engine/README.md; here the app's
side, against tests/fake_engine_server.py where an engine is needed.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.audio import realtime as rt  # noqa: E402
from acapella.audio.engine import EngineError, RecordResult  # noqa: E402
from acapella.core.model import InstrumentSlot, Note, Project  # noqa: E402
from acapella.dsp import synth  # noqa: E402
from acapella.fx import plugins as vst  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402
from tests.test_realtime_engine import Dev, factory, sent, wait_for  # noqa: E402

SR = 48000


# ----------------------------------------------------------------------------
# The built-in synth
# ----------------------------------------------------------------------------
def test_the_synth_plays_a_note_where_and_for_how_long_it_should():
    n = synth.SynthNote(start=4800, end=9600, pitch=69, velocity=127)
    audio = synth.render([n], SR, SR, "organ")
    assert np.all(audio[:4800] == 0.0)
    assert np.max(np.abs(audio[4800:9600])) > 0.1
    release = int(np.ceil(synth.PRESETS["organ"][4] * SR))
    assert np.all(audio[9600 + release + 1:] == 0.0)
    spectrum = np.abs(np.fft.rfft(audio[5000:9000]))
    assert abs(np.argmax(spectrum) * SR / 4000 - 440.0) < 15.0


def test_the_synth_is_deterministic_and_velocity_scales_it():
    a = synth.render([synth.SynthNote(0, 4800, 60, 100)], 9600, SR)
    b = synth.render([synth.SynthNote(0, 4800, 60, 100)], 9600, SR)
    c = synth.render([synth.SynthNote(0, 4800, 60, 50)], 9600, SR)
    np.testing.assert_array_equal(a, b)
    assert np.max(np.abs(c)) == pytest.approx(np.max(np.abs(a)) * 50 / 100, rel=1e-5)


def test_every_preset_renders():
    for preset in synth.PRESETS:
        audio = synth.render([synth.SynthNote(0, 2400, 64, 100)], SR, SR, preset)
        assert np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.01


# ----------------------------------------------------------------------------
# Instrument parts
# ----------------------------------------------------------------------------
def test_an_instrument_part_plays_its_notes(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys", preset="pluck")
    assert track.kind == "instrument" and track.instrument.preset == "pluck"
    assert not track.guide_enabled and not track.fx.slots
    part = studio.project.part_for_track(track)
    assert studio.renderer.track_dry(track) is None              # no notes yet: silent
    part.notes = [Note(start_beat=0.0, end_beat=1.0, pitch=60, velocity=100),
                  Note(start_beat=2.0, end_beat=3.0, pitch=67, velocity=100)]
    studio.renderer.invalidate()
    dry = studio.renderer.track_dry(track)
    tm = studio.project.score.tempo_map
    sr = studio.renderer.sample_rate
    one = int(tm.beat_to_time(1.5) * sr)
    two = int(tm.beat_to_time(2.0) * sr)               # a pluck is loudest just after it starts
    assert np.max(np.abs(dry[:one])) > 0.01 and np.max(np.abs(dry[two:two + int(0.05 * sr)])) > 0.01


def test_notes_and_instrument_changes_change_the_dry_key(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    part = studio.project.part_for_track(track)
    part.notes = [Note(start_beat=0.0, end_beat=1.0, pitch=60)]
    key = studio.renderer.dry_key(track)
    part.notes[0].pitch = 62
    assert studio.renderer.dry_key(track) != key
    key = studio.renderer.dry_key(track)
    track.instrument.preset = "pad"
    assert studio.renderer.dry_key(track) != key


def test_changing_the_instrument_is_undoable(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    studio.set_instrument(track.id, preset="organ")
    assert studio.project.track_by_id(track.id).instrument.preset == "organ"
    assert studio.session.undo()
    assert studio.project.track_by_id(track.id).instrument.preset == "soft"


def test_older_songs_open_with_the_instrument_defaulted():
    project = Project()
    from acapella.core.model import Track
    project.tracks.append(Track(name="Lead"))
    data = to_jsonable(project)
    for t in data["tracks"]:
        t.pop("instrument", None)                    # as written before this field existed
    back = from_jsonable(Project, json.loads(json.dumps(data)))
    assert back.tracks[0].instrument == InstrumentSlot()
    assert back.tracks[0].kind == "voice"


# ----------------------------------------------------------------------------
# MIDI recording and the classic engine
# ----------------------------------------------------------------------------
def test_played_notes_land_in_the_instrument_part(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    tm = studio.project.score.tempo_map
    result = RecordResult(path=tmp_path / "none.wav", start_frame=0, frames=0, sample_rate=SR,
                          channels=0, latency_samples=0,
                          midi_notes=[[60, 1.0, 1.5, 100], [64, 1.5, 2.0, 90]])
    context = {"tracks": [], "midi_tracks": [track.id], "section_id": "", "record_beat": 0.0,
               "start_beat": 0.0, "stamp": "t"}
    takes = studio._takes_from_recording(result, context)
    assert takes == []
    notes = studio.project.part_for_track(track).notes
    assert [(n.pitch, n.velocity) for n in notes] == [(60, 100), (64, 90)]
    assert notes[0].start_beat == pytest.approx(tm.time_to_beat(1.0))
    assert notes[1].end_beat == pytest.approx(tm.time_to_beat(2.0))
    assert studio.session.undo()
    assert studio.project.part_for_track(studio.project.track_by_id(track.id)).notes == []


def test_the_classic_engine_says_why_it_cannot_record_midi(tmp_path):
    from acapella.core.studio import MIDI_NEEDS_REALTIME, AudioStatus

    studio = make(tmp_path)
    studio.audio = AudioStatus(True, "test")
    track = studio.add_instrument_track("Keys")
    for t in studio.project.tracks:
        t.armed = t.id == track.id
    with pytest.raises(EngineError) as info:
        studio.start_recording()
    assert str(info.value) == MIDI_NEEDS_REALTIME


# ----------------------------------------------------------------------------
# The engine client's MIDI
# ----------------------------------------------------------------------------
def test_the_engine_client_records_midi_only(tmp_path):
    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl"))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256,
                     exclusive=False, in_channels=0)
    try:
        engine.open(attempts=1)
        assert engine.midi_devices() == ["Test Keyboard"]
        engine.midi_target("trk_keys", {"kind": "synth", "preset": "soft"})
        target = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "midi_target"][-1]
        assert target["track"] == "trk_keys" and target["instrument"]["preset"] == "soft"
        engine.start_record(tmp_path / "take.wav", 0, channels=0, midi=True)
        start = [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "record_start"][-1]
        assert start["midi"] is True and start["channels"] == 0
        engine.stop()
        result = engine.stop_record()
        assert result.frames == 0 and result.midi_notes == [[60, 1.0, 1.5, 100], [64, 1.5, 2.0, 90]]
    finally:
        engine.close()


def test_midi_learn_maps_a_controller_to_a_fader(tmp_path):
    studio = make(tmp_path)
    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl"))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256,
                     exclusive=False, in_channels=0)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    try:
        engine.open(attempts=1)
        track = studio.project.tracks[0]
        target = f"track:{track.id}:gain"
        studio.midi_learn(target)
        engine.call("fake_midi", message={"type": "cc", "channel": 1, "cc": 7, "value": 64})
        assert wait_for(lambda: bool(studio._midi_queue), 2.0)
        studio.service()
        assert studio.prefs.midi_map.get("1:7") == target
        engine.call("fake_midi", message={"type": "cc", "channel": 1, "cc": 7, "value": 127})
        assert wait_for(lambda: bool(studio._midi_queue), 2.0)
        studio.service()
        assert studio.project.track_by_id(track.id).gain_db == pytest.approx(12.0)
        assert studio.forget_midi(target) == 1 and "1:7" not in studio.prefs.midi_map
    finally:
        studio.shutdown()


# ----------------------------------------------------------------------------
# Plug-in scanning
# ----------------------------------------------------------------------------
def test_scan_finds_user_folders_and_linked_files(tmp_path, monkeypatch):
    monkeypatch.setattr(vst, "DEFAULT_SEARCH_PATHS", [])
    monkeypatch.setattr(vst, "EXTRA_SEARCH_PATHS", [tmp_path / "daw"])
    (tmp_path / "mine" / "Synth A.vst3" / "Contents").mkdir(parents=True)
    (tmp_path / "daw" / "Synth B.vst3").mkdir(parents=True)
    (tmp_path / "daw" / "OldSynth.dll").write_bytes(b"")
    linked = tmp_path / "elsewhere" / "Synth C.vst3"
    linked.mkdir(parents=True)
    names = [p.name for p in vst.scan([str(tmp_path / "mine")], deep=True, files=[str(linked)])]
    assert names == ["Synth A", "Synth B", "Synth C"]
    assert [p.name for p in vst.scan([str(tmp_path / "mine")])] == ["Synth A"]   # not deep
    assert vst.scan_vst2() == [str(tmp_path / "daw" / "OldSynth.dll")]
    assert vst.link(str(linked)).name == "Synth C"
    with pytest.raises(ValueError, match="only VST3"):
        vst.link(str(tmp_path / "daw" / "OldSynth.dll"))


def test_the_instrument_picker_adds_a_synth_part(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui.instrument_picker import InstrumentPicker

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    before = len(studio.project.tracks)
    picker = InstrumentPicker(studio, None)
    picker.builtin.setChecked(True)
    picker.preset.setCurrentIndex(picker.preset.findData("pad"))
    picker._accept()
    assert len(studio.project.tracks) == before + 1
    track = studio.project.track_by_id(picker.track_id)
    assert track.kind == "instrument" and track.instrument.kind == "synth" and track.instrument.preset == "pad"
