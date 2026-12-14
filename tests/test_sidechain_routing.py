"""Sidechain routing: which part keys which chain, in the Python mix and the engine sync.

The DSP itself (the keyed compressor and gate, Python against C++) is
tests/test_sidechain_fx.py and engine/fx/sidechain_parity.py; the real-time
engine's routing of the key is ``engine/scene_check.py --sidechain``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from acapella.audio.realtime import SceneSync  # noqa: E402
from acapella.core.model import FxSlot, Note  # noqa: E402
from acapella.dsp.render import RenderRequest  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def _two_parts(tmp_path):
    """A sustained pad and a short, loud key part, everything else muted."""
    studio = make(tmp_path)
    for t in studio.project.tracks:
        t.mute = True
    pad = studio.add_instrument_track("Pad", preset="organ")
    studio.project.part_for_track(pad).notes = [Note(start_beat=0.0, end_beat=8.0, pitch=57, velocity=100)]
    key = studio.add_instrument_track("Key", preset="organ")
    studio.project.part_for_track(key).notes = [Note(start_beat=2.0, end_beat=3.0, pitch=72, velocity=127)]
    studio.project.settings.guide_tones_enabled = False
    studio.renderer.invalidate()
    return studio, pad.id, key.id


def _duck(studio, pad_id, key_id, **params):
    pad = studio.project.track_by_id(pad_id)
    p = {"threshold_db": -40.0, "ratio": 20.0, "attack_ms": 1.0, "release_ms": 50.0, "sidechain": key_id}
    p.update(params)
    pad.fx.slots = [FxSlot(kind="builtin", name="compressor", params=p)]
    studio.renderer.invalidate()


def _window(studio, a_beat, b_beat):
    tm = studio.project.score.tempo_map
    sr = studio.renderer.sample_rate
    return slice(int(tm.beat_to_time(a_beat) * sr), int(tm.beat_to_time(b_beat) * sr))


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def test_a_keyed_compressor_ducks_the_pad_only_while_the_key_plays(tmp_path):
    studio, pad_id, key_id = _two_parts(tmp_path)
    studio.project.track_by_id(key_id).gain_db = -60.0    # the key is pre-fader: still keys
    _duck(studio, pad_id, key_id)
    pad = studio.renderer.render_track(studio.project.track_by_id(pad_id))
    before, during = pad[_window(studio, 1.0, 1.9)], pad[_window(studio, 2.2, 2.9)]
    assert _rms(during) < 0.3 * _rms(before)
    _duck(studio, pad_id, "")                              # unkeyed: keyed by itself, no dip
    pad = studio.renderer.render_track(studio.project.track_by_id(pad_id))
    assert _rms(pad[_window(studio, 2.2, 2.9)]) > 0.7 * _rms(pad[_window(studio, 1.0, 1.9)])


def test_the_key_part_reaches_the_pads_cache_key(tmp_path):
    studio, pad_id, key_id = _two_parts(tmp_path)
    _duck(studio, pad_id, key_id)
    pad = studio.project.track_by_id(pad_id)
    k1 = studio.renderer.track_key(pad)
    studio.project.part_for_track(studio.project.track_by_id(key_id)).notes[0].start_beat = 4.0
    assert studio.renderer.track_key(pad) != k1
    k2 = studio.renderer.track_key(pad)
    studio.project.track_by_id(key_id).mute = True
    assert studio.renderer.track_key(pad) != k2


def test_a_muted_key_keys_nothing_and_a_keyed_gate_stays_shut(tmp_path):
    studio, pad_id, key_id = _two_parts(tmp_path)
    pad = studio.project.track_by_id(pad_id)
    pad.fx.slots = [FxSlot(kind="builtin", name="gate", params={
        "threshold_db": -40.0, "ratio": 20.0, "attack_ms": 1.0, "release_ms": 50.0, "sidechain": key_id})]
    studio.renderer.invalidate()
    out = studio.renderer.render_track(pad)
    assert _rms(out[_window(studio, 2.2, 2.9)]) > 10 * _rms(out[_window(studio, 5.0, 6.0)])
    studio.project.track_by_id(key_id).mute = True
    studio.renderer.invalidate()
    out = studio.renderer.render_track(studio.project.track_by_id(pad_id))
    assert _rms(out[_window(studio, 2.2, 2.9)]) < 0.05 * _rms(out[_window(studio, 2.2, 2.9)] + 1.0)


def test_two_parts_keying_each_other_do_not_recurse(tmp_path):
    studio, pad_id, key_id = _two_parts(tmp_path)
    _duck(studio, pad_id, key_id)
    _duck(studio, key_id, pad_id)
    result = studio.renderer.render(RenderRequest())
    assert np.isfinite(result.audio).all()
    assert any("sidechain loop" in w for w in studio.renderer.warnings)


def test_a_bus_compressor_can_be_keyed_by_a_part(tmp_path):
    studio, pad_id, key_id = _two_parts(tmp_path)
    bus = studio.add_return("Empty")
    studio.project.track_by_id(pad_id).output = bus.id
    studio.project.track_by_id(key_id).output = "master"
    studio.project.track_by_id(key_id).gain_db = -80.0       # out of the mix; still the key
    bus = studio.project.bus_by_id(bus.id)
    bus.fx.slots = [FxSlot(kind="builtin", name="compressor", params={
        "threshold_db": -40.0, "ratio": 20.0, "attack_ms": 1.0, "release_ms": 50.0, "sidechain": key_id})]
    studio.renderer.invalidate()
    out = studio.renderer.render(RenderRequest()).audio
    assert _rms(out[_window(studio, 2.2, 2.9)]) < 0.3 * _rms(out[_window(studio, 1.0, 1.9)])


def test_scene_sync_routes_the_key(tmp_path):
    studio, pad_id, key_id = _two_parts(tmp_path)
    _duck(studio, pad_id, key_id)
    calls = []
    sync = SceneSync(lambda cmd, **kw: calls.append((cmd, kw)) or {}, studio.renderer, tmp_path / "s")
    sync.sync_mix()
    assert ("sidechain", {"id": pad_id, "source": key_id}) in calls
    calls.clear()
    sync.sync_mix()
    assert not [c for c in calls if c[0] == "sidechain"]
    _duck(studio, pad_id, "")
    sync.sync_mix()
    assert ("sidechain", {"id": pad_id, "source": ""}) in calls


def test_the_effects_rack_offers_the_parts_as_keys(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui.fx_rack import SlotWidget

    QApplication.instance() or QApplication(["test"])
    studio, pad_id, key_id = _two_parts(tmp_path)
    slot = FxSlot(kind="builtin", name="compressor", params={})
    widget = SlotWidget(slot, 48000, sources=[(key_id, "Key")])
    assert widget.key is not None and widget.key.count() == 2
    widget.key.setCurrentIndex(1)
    assert slot.params["sidechain"] == key_id
    reverb = SlotWidget(FxSlot(kind="builtin", name="reverb", params={}), 48000, sources=[(key_id, "Key")])
    assert reverb.key is None
