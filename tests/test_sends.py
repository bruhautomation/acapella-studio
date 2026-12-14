"""Sends and return buses: the model, the Python mix, the engine sync, the mixer UI.

The engine's own mix of sends (aux send/return in Tracktion, with delay
compensation) is checked against the Python mix by
``engine/scene_check.py --sends [--fx --pdc]``; here the app's side.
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

from acapella.audio.realtime import SceneSync  # noqa: E402
from acapella.core.model import Note, Project, Send, Track  # noqa: E402
from acapella.dsp.render import RenderRequest  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def _studio_with_a_part(tmp_path):
    """Every voice part muted and one synth part playing: a known, audible source."""
    studio = make(tmp_path)
    for t in studio.project.tracks:
        t.mute = True
    track = studio.add_instrument_track("Keys", preset="organ")
    studio.project.part_for_track(track).notes = [Note(start_beat=0.0, end_beat=2.0, pitch=60, velocity=100)]
    studio.project.settings.guide_tones_enabled = False
    studio.renderer.invalidate()
    return studio, track.id


def _mix(studio) -> np.ndarray:
    return studio.renderer.render(RenderRequest()).audio


def test_older_songs_open_with_no_sends():
    project = Project()
    project.tracks.append(Track(name="Lead"))
    data = to_jsonable(project)
    for t in data["tracks"]:
        t.pop("sends", None)                       # as written before sends existed
    back = from_jsonable(Project, json.loads(json.dumps(data)))
    assert back.tracks[0].sends == []


def test_sends_round_trip():
    project = Project()
    project.tracks.append(Track(name="Lead", sends=[Send(target="bus_x", level_db=-9.0, pre_fader=True)]))
    back = from_jsonable(Project, json.loads(json.dumps(to_jsonable(project))))
    assert back.tracks[0].sends == [Send(target="bus_x", level_db=-9.0, pre_fader=True, enabled=True)]


def test_a_post_fader_send_adds_the_part_again_at_its_level(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    dry = _mix(studio)
    assert np.max(np.abs(dry)) > 0.01
    bus = studio.add_return("Empty")
    studio.set_send(tid, bus.id, level_db=0.0)
    np.testing.assert_allclose(_mix(studio), 2.0 * dry, atol=1e-6)
    studio.set_send(tid, bus.id, level_db=-6.0)
    np.testing.assert_allclose(_mix(studio), dry * (1.0 + 10 ** (-6 / 20)), atol=1e-6)


def test_a_pre_fader_send_ignores_the_fader_and_pan(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    bus = studio.add_return("Empty")
    studio.set_send(tid, bus.id, level_db=0.0, pre_fader=True)
    track = studio.project.track_by_id(tid)
    track.gain_db, track.pan = -60.0, -1.0
    studio.renderer.invalidate()
    out = _mix(studio)
    # The fader is down 60 dB: what is left is the send, centred, at unity.
    track.sends[0].enabled = False
    studio.renderer.invalidate()
    faded = _mix(studio)
    send = out - faded
    np.testing.assert_allclose(send[:, 0], send[:, 1], atol=1e-7)
    assert np.max(np.abs(send)) > 100 * np.max(np.abs(faded))


def test_a_muted_part_or_a_muted_bus_sends_nothing(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    dry = _mix(studio)
    bus = studio.add_return("Empty")
    studio.set_send(tid, bus.id, level_db=0.0)
    studio.project.bus_by_id(bus.id).mute = True
    studio.renderer.invalidate()
    np.testing.assert_allclose(_mix(studio), dry, atol=1e-7)
    studio.project.bus_by_id(bus.id).mute = False
    studio.project.track_by_id(tid).mute = True
    studio.renderer.invalidate()
    assert np.max(np.abs(_mix(studio))) == 0.0


def test_a_send_change_re_keys_the_bus_and_the_master(tmp_path):
    """The summing stages are cached on a description of their input: a send
    level that did not reach that description would play the old mix."""
    studio, tid = _studio_with_a_part(tmp_path)
    bus = studio.add_return("Empty")
    studio.set_send(tid, bus.id, level_db=-12.0)
    a = _mix(studio)
    studio.set_send(tid, bus.id, level_db=-3.0)            # no invalidate: the keys must see it
    b = _mix(studio)
    assert np.max(np.abs(b)) > np.max(np.abs(a))
    studio.set_send(tid, bus.id, pre_fader=True)
    c = _mix(studio)
    assert not np.allclose(b, c)


def test_a_reverb_return_rings_on_after_the_part(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    end = int(studio.project.score.tempo_map.beat_to_time(2.0) * studio.renderer.sample_rate)
    dry = _mix(studio)
    bus = studio.add_return("Reverb")
    assert bus.fx.slots[0].name == "reverb" and bus.fx.slots[0].params["dry_level"] == 0.0
    studio.set_send(tid, bus.id, level_db=0.0)
    wet = _mix(studio)
    tail = slice(end + 4800, end + 9600)
    assert np.max(np.abs(wet[tail])) > 10 * np.max(np.abs(dry[tail])) + 1e-6


def test_removing_a_bus_takes_its_sends_and_reroutes_its_parts(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    bus = studio.add_return("Delay")
    studio.set_send(tid, bus.id)
    studio.session.begin("route")
    studio.project.track_by_id(tid).output = bus.id
    studio.session.commit("mixer")
    assert studio.remove_bus(bus.id)
    track = studio.project.track_by_id(tid)
    assert track.sends == [] and track.output == "master"
    assert studio.session.undo()
    track = studio.project.track_by_id(tid)
    assert studio.project.bus_by_id(bus.id) is not None
    assert [s.target for s in track.sends] == [bus.id] and track.output == bus.id


def test_send_edits_are_undoable_and_a_drag_is_one_step(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    bus = studio.add_return("Empty")
    studio.set_send(tid, bus.id, level_db=-6.0)
    for level in (-5.0, -4.0, -3.0):
        studio.set_send(tid, bus.id, level_db=level, merge=True)
    assert studio.project.track_by_id(tid).sends[0].level_db == -3.0
    assert studio.session.undo()
    assert studio.project.track_by_id(tid).sends[0].level_db == -6.0
    assert studio.remove_send(tid, bus.id)
    assert studio.project.track_by_id(tid).sends == []
    assert not studio.set_send(tid, "bus_missing")


# ----------------------------------------------------------------------------
# The engine sync
# ----------------------------------------------------------------------------
def test_scene_sync_splits_parts_and_sends_pre_fader_sends_first(tmp_path):
    studio, tid = _studio_with_a_part(tmp_path)
    reverb = studio.add_return("Reverb")
    delay = studio.add_return("Delay")
    studio.set_send(tid, delay.id, level_db=-6.0)
    studio.set_send(tid, reverb.id, level_db=0.0, pre_fader=True)
    calls: list[tuple[str, dict]] = []
    sync = SceneSync(lambda cmd, **kw: calls.append((cmd, kw)) or {}, studio.renderer, tmp_path / "stems")
    sync.sync_mix()
    adds = {kw["id"]: kw for cmd, kw in calls if cmd == "owner_add"}
    assert adds[tid].get("split") is True and "split" not in adds[reverb.id]
    sends = [kw for cmd, kw in calls if cmd == "sends" and kw["id"] == tid]
    assert sends == [{"id": tid, "sends": [
        {"bus": reverb.id, "gain": 1.0, "pre": True},
        {"bus": delay.id, "gain": pytest.approx(10 ** (-6 / 20)), "pre": False},
    ]}]
    calls.clear()
    sync.sync_mix()
    assert not [c for c in calls if c[0] == "sends"]          # unchanged: nothing sent
    studio.project.track_by_id(tid).mute = True
    sync.sync_mix()
    assert [kw["sends"] for cmd, kw in calls if cmd == "sends"] == [[]]


# ----------------------------------------------------------------------------
# The mixer
# ----------------------------------------------------------------------------
def test_the_sends_dialog_and_the_add_bus_menu(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui.mixer import MixerView, SendsDialog

    QApplication.instance() or QApplication(["test"])
    studio, tid = _studio_with_a_part(tmp_path)
    mixer = MixerView(studio)
    before = len(studio.project.buses)
    mixer._add_return("Reverb")
    assert len(studio.project.buses) == before + 1
    bus = studio.project.buses[-1]
    assert bus.id in mixer.strips
    dialog = SendsDialog(studio, tid)
    on, level, _readout, pre = dialog.rows[bus.id]
    on.setChecked(True)
    level.setValue(-90)
    pre.setChecked(True)
    send = studio.project.track_by_id(tid).sends[0]
    assert (send.target, send.level_db, send.pre_fader, send.enabled) == (bus.id, -9.0, True, True)
    on.setChecked(False)
    assert not studio.project.track_by_id(tid).sends[0].enabled
    dialog._new_return("Delay")
    assert studio.project.buses[-1].name == "Delay return"
    assert any(s.target == studio.project.buses[-1].id for s in studio.project.track_by_id(tid).sends)
    mixer.refresh()
    assert mixer.strips[tid].sends.text() == "SEND 1"
