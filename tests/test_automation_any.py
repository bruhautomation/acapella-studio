"""Automation of any parameter: a built-in effect's, a send's level -- drawn as points
on the track like volume and pan, heard in the render (and sent to the real-time engine)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from acapella.core.model import AUTOMATION_PARAMS, FxSlot  # noqa: E402
from acapella.dsp.render import RenderRequest  # noqa: E402
from tests.test_clip_edit import SR, add_audio, make  # noqa: E402


def tone_track(tmp_path, seconds=4.0):
    studio = make(tmp_path)
    t = np.arange(int(SR * seconds)) / SR
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    add_audio(studio, audio, track_index=0)
    return studio, studio.project.tracks[0]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def test_the_keys_resolve():
    assert "fx:s1:gain:gain_db" in AUTOMATION_PARAMS and AUTOMATION_PARAMS["fx:s1:gain:gain_db"][:2] == (-60.0, 24.0)
    assert AUTOMATION_PARAMS["send:bus_1"] == (-60.0, 6.0, -6.0)
    assert AUTOMATION_PARAMS["plugin:inst_1:3"] == (0.0, 1.0, 0.5)
    assert "fx:s1:nosuch:x" not in AUTOMATION_PARAMS and "volume" in AUTOMATION_PARAMS


def test_an_effect_parameter_moves_over_time(tmp_path):
    studio, track = tone_track(tmp_path)
    slot = FxSlot(kind="builtin", name="gain", params={"gain_db": 0.0})
    track.fx.slots = [slot]
    key = f"fx:{slot.id}:gain:gain_db"
    tm = studio.project.score.tempo_map
    studio.set_automation_view(track.id, key)
    assert track.automation_view == key
    studio.add_automation_point(track.id, key, tm.time_to_beat(0.0), 0.0)
    studio.add_automation_point(track.id, key, tm.time_to_beat(3.0), -40.0)
    audio = studio.renderer.render_track_full(track)
    early = rms(audio[int(0.2 * SR):int(0.5 * SR)])
    late = rms(audio[int(3.2 * SR):int(3.6 * SR)])
    assert 20 * np.log10(late / early) < -35.0                  # it followed the line down
    mid = rms(audio[int(1.4 * SR):int(1.6 * SR)])
    assert -25.0 < 20 * np.log10(mid / early) < -15.0             # half way: about -20 dB
    assert studio.session.undo()                                  # one point at a time, undoable
    studio.shutdown()


def test_a_send_level_follows_its_automation(tmp_path):
    studio, track = tone_track(tmp_path)
    ret = studio.add_return("Empty")
    studio.set_send(track.id, ret.id, level_db=0.0)
    track = studio.project.track_by_id(track.id)
    track.fx.slots.clear()
    track.output = ret.id if False else track.output
    key = f"send:{ret.id}"
    tm = studio.project.score.tempo_map
    studio.add_automation_point(track.id, key, tm.time_to_beat(0.0), -60.0)
    studio.add_automation_point(track.id, key, tm.time_to_beat(3.0), 0.0)
    studio.set_track_mute(track.id, True) if hasattr(studio, "set_track_mute") else None
    result = studio.renderer.render(RenderRequest(include_guide=False))
    env = result.envelopes.get(ret.id)
    assert env is not None and len(env) > 300
    hz = result.envelope_rate
    early, late = float(np.max(env[int(0.1 * hz):int(0.5 * hz)])), float(np.max(env[int(3.1 * hz):int(3.5 * hz)]))
    assert late > early * 20                                      # the return fades in with its send
    studio.shutdown()


def test_the_automation_menu_offers_effects_and_sends(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from acapella.ui import arrangement as arr

    QApplication.instance() or QApplication(["test"])
    studio, track = tone_track(tmp_path)
    slot = FxSlot(kind="builtin", name="gain", params={"gain_db": 0.0})
    track.fx.slots = [slot]
    ret = studio.add_return("Empty")
    studio.set_send(track.id, ret.id, level_db=-6.0)
    targets = arr.automation_targets(studio.project, studio.project.track_by_id(track.id))
    keys = [k for k, _label in targets]
    assert "volume" in keys and "pan" in keys
    assert f"fx:{slot.id}:gain:gain_db" in keys and f"send:{ret.id}" in keys
    studio.shutdown()


def test_the_realtime_engine_gets_every_lane(tmp_path):
    from acapella.audio import realtime as rt
    from tests.test_realtime_engine import Dev, factory, sent

    studio, track = tone_track(tmp_path)
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256, exclusive=False, in_channels=0)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    try:
        engine.open(attempts=1)
        slot = FxSlot(kind="builtin", name="gain", params={"gain_db": 0.0})
        studio.project.track_by_id(track.id).fx.slots = [slot]
        ret = studio.add_return("Empty")
        studio.set_send(track.id, ret.id, level_db=-6.0)
        tm = studio.project.score.tempo_map
        studio.add_automation_point(track.id, f"fx:{slot.id}:gain:gain_db", tm.time_to_beat(1.0), -12.0)
        studio.add_automation_point(track.id, f"send:{ret.id}", tm.time_to_beat(2.0), -30.0)
        studio.add_automation_point(track.id, "plugin:fx_vst_1:4", tm.time_to_beat(0.5), 0.25)
        autos = [m for m in sent(log) if m["cmd"] == "automation" and m["id"] == track.id]
        params = autos[-1]["params"]
        assert {"slot": slot.id, "key": "gain_db", "index": -1, "points": [[1.0, -12.0]]} in params
        assert any(p["slot"] == "fx_vst_1" and p["index"] == 4 for p in params)
        sends = [m for m in sent(log) if m["cmd"] == "sends" and m["id"] == track.id][-1]["sends"]
        assert sends[0]["automation"] == [[2.0, -30.0]]
    finally:
        studio.shutdown()


def test_moving_a_learned_control_while_playing_writes_automation(tmp_path):
    from acapella.audio.engine import TransportState

    studio, track = tone_track(tmp_path)
    studio.set_automation_write(True)
    studio.engine._state = TransportState.PLAYING
    try:
        for beat, cc in ((1.0, 0), (2.0, 64), (3.0, 127)):
            studio.engine.seek(studio.beat_to_frame(beat))
            studio._midi_control(f"track:{track.id}:gain", cc)
        lane = studio.project.track_by_id(track.id).automation["volume"]
        assert [round(p.value, 1) for p in lane] == [-40.0, -13.8, 12.0]
        assert studio.project.track_by_id(track.id).automation_view == "volume"
        assert studio.session.undo()                    # the pass is one step
        assert not studio.project.track_by_id(track.id).automation.get("volume")
    finally:
        studio.engine._state = TransportState.STOPPED
        studio.shutdown()


class _Param:
    def __init__(self, value):
        self.raw_value = value


class _FakeVst:
    """A stand-in VST3: parameter 1 is an output level, 0..1 -> 0..2x."""

    def __init__(self):
        self._parameters = [_Param(0.3), _Param(0.5)]

    def process(self, audio, sr, reset=False):
        return audio * (self._parameters[1].raw_value * 2.0)

    def reset(self):
        pass


def test_a_vst_parameter_lane_plays_on_the_classic_engine(tmp_path):
    from acapella.fx.builtins import PedalboardProcessor

    studio, track = tone_track(tmp_path)
    slot = FxSlot(kind="vst3", name="Fake", plugin_path="fake.vst3")
    track.fx.slots = [slot]
    tm = studio.project.score.tempo_map
    studio.add_automation_point(track.id, f"plugin:{slot.id}:1", tm.time_to_beat(0.0), 0.5)
    studio.add_automation_point(track.id, f"plugin:{slot.id}:1", tm.time_to_beat(2.0), 0.0)
    studio.add_automation_point(track.id, "plugin:inst-x:3", tm.time_to_beat(0.0), 0.2)  # not this chain's
    curves = studio.renderer.fx_automation(track)
    assert set(curves) == {slot.id} and set(curves[slot.id]) == {"#1"}
    proc = PedalboardProcessor(_FakeVst())
    audio = np.ones((SR * 3, 1), dtype=np.float32)
    out = proc.process_automated(audio, SR, curves[slot.id])
    assert abs(out[100, 0] - 1.0) < 0.02 and abs(out[SR, 0] - 0.5) < 0.02 and out[int(2.5 * SR), 0] < 0.01
    assert proc.plugin._parameters[1].raw_value == 0.5           # put back for the next render
    studio.shutdown()


def test_a_rebuilt_chain_shares_its_plugins_lock():
    from acapella.core.model import FxChain
    from acapella.fx.chain import ChainRuntime

    chain = FxChain(slots=[FxSlot(kind="builtin", name="gain", params={"gain_db": 0.0})])
    first = ChainRuntime.build(chain)
    chain.slots[0].params["gain_db"] = -6.0
    second = first.refresh(chain)
    assert second is not first and second.lock is first.lock


def test_a_part_edited_mid_render_is_not_cached_under_the_old_key(tmp_path):
    studio, track = tone_track(tmp_path)
    renderer = studio.renderer
    real = renderer._render_track_uncached

    def edit_while_rendering(t, start, length):
        out = real(t, start, length)
        t.automation.setdefault("plugin:fx_x:1", []).append(
            __import__("acapella.core.model", fromlist=["AutomationPoint"]).AutomationPoint(beat=1.0, value=0.2))
        return out

    renderer._tracks_rendered = type(renderer._tracks_rendered)()
    renderer._render_track_uncached = edit_while_rendering
    key = renderer.track_key(track)
    renderer.render_track_full(track)
    assert renderer._tracks_rendered.get(key) is None
    studio.shutdown()


TAPE = Path(r"C:\Program Files\Common Files\VST3\Tape Cassette 2.vst3")


def test_a_real_vst3_follows_its_lane(tmp_path):
    import pytest

    if not TAPE.exists():
        pytest.skip("Tape Cassette 2 is not installed")
    studio, track = tone_track(tmp_path)
    slot = FxSlot(kind="vst3", name="Tape Cassette 2", plugin_path=str(TAPE))
    track.fx.slots = [slot]
    names = [p["name"] for p in studio.plugin_parameters(slot.id)]
    assert names[5] == "Output"                                   # listed without the real-time engine
    tm = studio.project.score.tempo_map
    key = f"plugin:{slot.id}:5"
    studio.add_automation_point(track.id, key, tm.time_to_beat(0.0), 0.5)
    studio.add_automation_point(track.id, key, tm.time_to_beat(3.0), 0.0)
    studio.wait_for_render(60)
    audio = studio.renderer.render_track_full(track)
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    drop = 20 * np.log10(rms(audio[int(3.2 * SR):int(3.6 * SR)]) / rms(audio[int(0.1 * SR):int(0.3 * SR)]))
    assert drop < -15.0
    studio.clear_automation(track.id, key)
    studio.wait_for_render(60)
    audio = studio.renderer.render_track_full(track)
    audio = audio.mean(axis=1) if audio.ndim > 1 else audio
    back = 20 * np.log10(rms(audio[int(3.2 * SR):int(3.6 * SR)]) / rms(audio[int(0.1 * SR):int(0.3 * SR)]))
    assert abs(back) < 1.0
    studio.shutdown()


class _Picky:
    """Stands in for a DPF plug-in: stereo only, and resets only on the plug-in thread."""

    def __init__(self):
        self._parameters = []

    def process(self, audio, sr, reset=False):
        import threading

        if reset and threading.current_thread().name != "acapella-plugins":
            raise RuntimeError("Plugin must be reloaded on the main thread.")
        if audio.ndim == 1 or audio.shape[1] != 2:
            raise ValueError("Plugin 'Picky' does not support 1-channel output.")
        return audio * np.array([1.0, 0.5], dtype=np.float32)

    def reset(self):
        pass


def test_a_stereo_only_plugin_that_resets_on_its_own_thread_still_plays_on_a_mono_part():
    from acapella.fx.builtins import PedalboardProcessor

    proc = PedalboardProcessor(_Picky())
    mono = np.ones((5000, 1), dtype=np.float32)
    out = proc.process(mono, SR)
    assert out.shape == (5000, 1) and abs(float(out[10, 0]) - 0.75) < 1e-6    # L and R averaged
    assert proc._needs_plugin_thread and proc._needs_stereo
    out = proc.process_automated(mono, SR, {})
    assert out.shape == (5000, 1)
