"""Regression: a real, installed VST3 instrument must make sound when a part plays it,
and a real VST3 effect must pass a voice through. Skipped on machines without one."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core.model import FxSlot  # noqa: E402
from acapella.fx import plugins as vst  # noqa: E402
from tests.test_clip_edit import SR, add_audio, make  # noqa: E402

#: Instruments that play their default patch (sample players like LABS start empty).
INSTRUMENTS = ("Surge XT", "Dexed", "OB-Xf", "Odin2")
EFFECTS = ("Tape Cassette 2", "ZL Equalizer 2", "DragonflyRoomReverb", "Airwindows Consolidated")


def _find(names):
    found = {p.name: p.path for p in vst.scan()}
    for name in names:
        if name in found:
            return name, found[name]
    return None, None


def _db(audio) -> float:
    audio = np.asarray(audio if audio is not None else np.zeros(1), dtype=np.float64)
    return 20 * np.log10(max(float(np.sqrt(np.mean(np.square(audio)))), 1e-9))


def test_a_real_vst3_instrument_plays_its_notes(tmp_path):
    name, path = _find(INSTRUMENTS)
    if path is None:
        pytest.skip("no VST3 instrument that plays a default patch is installed")
    assert vst.test_instrument(path)[0] == "ok", name
    studio = make(tmp_path)
    track = studio.add_instrument_track(name, plugin_path=path, plugin_name=name)
    part = studio.project.part_for_track(track)
    studio.replace_score_span(part.id, 0, 8, [(0, 2, 60, 100), (2, 4, 64, 100)])
    audio = studio.renderer.render_track_full(studio.project.track_by_id(track.id))
    assert audio is not None and _db(audio) > -50.0, f"{name} rendered silence"
    studio.shutdown()


def test_a_real_vst3_effect_passes_a_voice(tmp_path):
    name, path = _find(EFFECTS)
    if path is None:
        pytest.skip("no VST3 effect from the list is installed")
    studio = make(tmp_path)
    t = np.arange(int(SR * 2)) / SR
    add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), track_index=0)
    track = studio.project.tracks[0]
    track.fx.slots = [FxSlot(kind="vst3", name=name, plugin_path=path)]
    runtime = studio.renderer._chain_for(track.id, track.fx)
    assert not runtime.errors, runtime.errors
    audio = studio.renderer.render_track_full(track)
    assert audio is not None and _db(audio) > -40.0, f"{name} rendered silence"
    studio.shutdown()


def test_a_silent_instrument_says_so_on_its_track(tmp_path, monkeypatch):
    """A sample player with nothing loaded: "No sound loaded" on the header, one click
    from its window; gone once a sound is picked (its state changes and it plays)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.ui.arrangement import TrackHeader

    QApplication.instance() or QApplication(["test"])
    answers = {"": ("silent", "no sound"), "PATCH": ("ok", "plays")}
    monkeypatch.setattr(vst, "test_instrument", lambda path, state="": answers[state])
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    studio.set_instrument(track.id, kind="vst3", plugin_path="C:/x/Sampler.vst3", plugin_name="Sampler")
    studio.check_instrument(track.id, wait=True)
    assert "pick a patch" in studio.instrument_silent(track.id)
    header = TrackHeader(studio, studio.project.track_by_id(track.id))
    header.refresh()
    assert not header.no_sound.isHidden() and "Open" in header.no_sound.text()
    studio.set_instrument(track.id, plugin_state="PATCH")
    studio.check_instrument(track.id, wait=True)
    assert studio.instrument_silent(track.id) == ""
    header.refresh()
    assert header.no_sound.isHidden()
    studio.shutdown()


def test_the_picker_recommends_an_instrument_that_plays_at_once(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.fx.plugins import PluginInfo
    from acapella.ui.instrument_picker import InstrumentPicker

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    picker = InstrumentPicker(studio, None)
    picker._fill([PluginInfo("c:/a/LABS (64 Bit).vst3", "LABS (64 Bit)"),
                  PluginInfo("c:/a/Surge XT.vst3", "Surge XT")])
    picker.list.setCurrentRow(-1)
    picker.builtin.setChecked(True)
    picker.vst.setChecked(True)                        # "A VST3 instrument", nothing picked yet
    assert picker._selected_path() == "c:/a/Surge XT.vst3"
    assert "recommended" in picker.list.currentItem().text().lower()
    picker.close()
    studio.shutdown()


def test_a_live_vst3_track_sounds_from_the_keyboard():
    """The keyboard (or Lightpad) playing a VST3 instrument track on the real-time engine.

    Played-live tracks host their instrument for their own notes, and the keyboard plays a
    second copy on a "MIDI in" track routed into the track. With the track's instrument
    first in the track's own chain it wrote over the routed keyboard audio: every key was
    silent while the song's notes played fine. Real server, real plug-in, real device
    output (captured by the server); skipped without any of them."""
    import time

    from acapella.audio import realtime as rt

    name, path = _find(INSTRUMENTS)
    if path is None or sys.platform != "win32" or not rt.server_available():
        pytest.skip("needs the audio server and a VST3 instrument")
    conn = rt.Connection()
    conn.start()
    try:
        shared = next((t for t in conn.call("devices").get("types", []) if t.get("type") == "Windows Audio"), {})
        outputs = shared.get("outputs") or []
        if not outputs:
            pytest.skip("no audio output device")
        try:
            conn.call("open", type="Windows Audio", output=outputs[0], input="", rate=48000, block=480)
        except Exception as exc:  # noqa: BLE001 - the device would not open
            pytest.skip(f"no audio device: {exc}")
        instrument = {"kind": "vst3", "preset": "", "plugin_path": path, "plugin_state": "",
                      "instance": "inst-t"}
        conn.call("scene_reset")
        conn.call("owner_add", id="t", kind="track")
        conn.call("live_notes", id="t", instrument=instrument, notes=[], timeout=60.0)
        conn.call("midi_target", track="t", instrument=instrument, monitor=True, timeout=60.0)
        time.sleep(1.0)
        conn.call("capture", seconds=1.5)
        conn.call("midi_note", notes=[[60, 110], [64, 110], [67, 110]], on=True)
        time.sleep(1.0)
        conn.call("midi_note", notes=[[60, 0], [64, 0], [67, 0]], on=False)
        time.sleep(0.6)
        out = Path(os.environ.get("TEMP", "/tmp")) / "strata_vst_live_test.wav"
        conn.call("capture_save", file=str(out))
        import soundfile as sf

        captured, _ = sf.read(str(out), dtype="float32", always_2d=True)
        out.unlink(missing_ok=True)
        assert float(np.abs(captured).max()) > 0.01, f"{name} made no sound from the keyboard"
    finally:
        conn.close()
