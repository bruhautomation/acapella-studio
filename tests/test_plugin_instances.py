"""Every plug-in copy is its own thing: its own id (kept on save/load, new on a
duplicate, untouched by undo), its own state, its own window keyed on that id.
Plus the bigger controls (the labelled Plugin button, a real volume fader) and
VST instruments rendered through the audio server when it is there."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core.model import FxSlot  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402

LABS = r"C:\Program Files\VSTPlugins\LABS (64 Bit).vst3"
VERB = r"C:\Program Files\Common Files\VST3\SomeReverb.vst3"


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def song_with_copies(tmp_path):
    """LABS on two tracks, the same reverb twice on one track, and once on a bus."""
    studio = make(tmp_path)
    a = studio.add_instrument_track("Synth 1", plugin_path=LABS, plugin_name="LABS")
    b = studio.add_instrument_track("Synth 2", plugin_path=LABS, plugin_name="LABS")
    alto = studio.project.tracks[1]
    alto.fx.slots += [FxSlot(kind="vst3", name="Reverb", plugin_path=VERB),
                      FxSlot(kind="vst3", name="Reverb", plugin_path=VERB)]
    bus = studio.project.buses[0]
    bus.fx.slots.append(FxSlot(kind="vst3", name="Reverb", plugin_path=VERB))
    return studio, a, b, alto, bus


class FakeEngine:
    """Just the plug-in calls, recorded; states held per instance like the server."""

    def __init__(self):
        self.calls, self.states, self.open = [], {}, set()
        self.plugin_state_listeners = []

    def plugin_window(self, **kw):
        self.calls.append(kw)
        if kw.get("close"):
            self.open.discard(kw["instance"])
        else:
            self.open.add(kw["instance"])
            self.states.setdefault(kw["instance"], kw.get("plugin_state", ""))
        return {"opened": True}

    def plugin_info(self, instance="", track_id=""):
        return {"state": self.states.get(instance, ""), "window_open": instance in self.open}


def test_every_copy_has_its_own_id_and_title(tmp_path):
    studio, a, b, alto, bus = song_with_copies(tmp_path)
    found = studio.plugin_instances()
    ids = [a.instrument.id, b.instrument.id] + [s.id for s in alto.fx.slots] + [bus.fx.slots[0].id]
    assert len(set(ids)) == 5 and all(i in found for i in ids)
    assert found[a.instrument.id]["title"] == "LABS: Synth 1 (instrument)"
    assert found[b.instrument.id]["title"] == "LABS: Synth 2 (instrument)"
    assert found[alto.fx.slots[1].id]["title"] == f"Reverb: {alto.name}, slot 2"
    assert found[bus.fx.slots[0].id]["owner"] == bus.name


def test_ids_survive_save_load_and_undo_and_a_duplicate_gets_new_ones(tmp_path):
    studio, a, b, alto, bus = song_with_copies(tmp_path)
    before = set(studio.plugin_instances())
    folder = studio.save_project(tmp_path / "Copies.acapproj")
    again = Studio(Session.open(folder))
    try:
        assert set(again.plugin_instances()) == before
        copy = again.duplicate_track(a.id)
        assert copy.instrument.id and copy.instrument.id not in before
        assert again.session.undo()
        assert set(again.plugin_instances()) == before
    finally:
        again.shutdown()
    dup = studio.duplicate_track(alto.id)
    assert not {s.id for s in dup.fx.slots} & {s.id for s in alto.fx.slots}
    studio.shutdown()


def test_older_songs_get_a_stable_instrument_id(tmp_path):
    studio, a, *_ = song_with_copies(tmp_path)
    a.instrument.id = ""
    from acapella.core.studio import _upgrade_project

    _upgrade_project(studio.project)
    assert a.instrument.id == f"inst-{a.id}"
    studio.shutdown()


def test_opening_one_copy_never_touches_another(tmp_path, monkeypatch):
    studio, a, b, alto, bus = song_with_copies(tmp_path)
    a.instrument.plugin_state, b.instrument.plugin_state = "QUFB", "QkJC"     # "AAA" / "BBB"
    engine = FakeEngine()
    real_engine, studio.engine = studio.engine, engine
    monkeypatch.setattr(Studio, "realtime", property(lambda self: True))   # as if it were up
    studio.audio.ready = True
    try:
        studio.prefs.plugin_windows = {b.instrument.id: [100, 120, 600, 400]}
        assert studio.open_plugin(a.instrument.id) == ""
        assert studio.open_plugin(b.instrument.id) == ""
        first, second = engine.calls
        assert first["instance"] == a.instrument.id and first["plugin_state"] == "QUFB"
        assert second["instance"] == b.instrument.id and second["plugin_state"] == "QkJC"
        assert second["bounds"] == [100, 120, 600, 400] and "Synth 2" in second["title"]
        assert studio._plugin_windows == {a.instrument.id, b.instrument.id}

        # A knob turned in B's window reaches B (and only B) within a poll.
        engine.states[b.instrument.id] = "Q0ND"
        studio._poll_plugin_windows(1e9)
        assert b.instrument.plugin_state == "Q0ND" and a.instrument.plugin_state == "QUFB"

        # Its window closes: the state and where it was are kept, A's window stays open.
        studio._on_plugin_state({"event": "plugin_state", "instance": b.instrument.id, "state": "RERE",
                                 "closed": True, "x": 50, "y": 60, "w": 640, "h": 420})
        studio._apply_plugin_states()
        assert b.instrument.plugin_state == "RERE" and a.instrument.plugin_state == "QUFB"
        assert studio.prefs.plugin_windows[b.instrument.id] == [50, 60, 640, 420]
        assert studio._plugin_windows == {a.instrument.id}

        # Two copies of one effect on one track: each its own.
        first_verb, second_verb = alto.fx.slots
        studio._on_plugin_state({"event": "plugin_state", "instance": second_verb.id, "state": "VkVSQg=="})
        studio._apply_plugin_states()
        assert second_verb.plugin_state == "VkVSQg==" and first_verb.plugin_state == ""
        assert studio.session.undo()                      # one undo puts it back
        assert studio.project.track_by_id(alto.id).fx.slots[1].plugin_state == ""
    finally:
        studio.engine = real_engine
        monkeypatch.undo()
        studio.shutdown()


def test_a_vst_instrument_renders_through_the_server_when_it_is_there(tmp_path):
    studio, a, *_ = song_with_copies(tmp_path)
    part = studio.project.part_for_track(a)
    studio.replace_score_span(part.id, 0, 4, [(0, 2, 60, 100)])
    seen = []

    def host(inst, notes, length, sr):
        seen.append((inst.id, notes[0][0]))
        n = int(length * sr)
        return np.vstack([np.full(n, 0.25, np.float32)] * 2)

    studio.renderer.instrument_host = lambda: host
    dry = studio.renderer._instrument_dry(a, 0, 1000)
    assert seen == [(a.instrument.id, 60)] and dry is not None and abs(float(dry[500]) - 0.25) < 1e-6

    def broken(inst, notes, length, sr):
        raise RuntimeError("server went away")

    studio.renderer.instrument_host = lambda: broken
    studio.renderer.invalidate()
    studio.renderer._vst3_instrument = lambda inst, notes, total: np.full(total, 0.5, np.float32)
    dry = studio.renderer._instrument_dry(a, 0, 1000)
    assert abs(float(dry[10]) - 0.5) < 1e-6                 # the offline host takes over
    assert any("audio server" in w for w in studio.renderer.warnings)
    studio.shutdown()


def test_plugin_button_is_labelled_and_the_fader_is_big(tmp_path, app):
    from acapella.ui.arrangement import ArrangementView
    from acapella.ui.mixer import ChannelStrip

    studio, a, *_ = song_with_copies(tmp_path)
    view = ArrangementView(studio)
    view.resize(1400, 700)
    view.show()
    view.refresh()
    app.processEvents()
    header = view.headers.headers[a.id]
    # The detail rows (plugin, fader, pan) show for the selected track; full size when shown.
    view._select_track(a.id)
    app.processEvents()
    assert header.details.isVisible()
    assert not header.plugin_button.isHidden() and "Plugin" in header.plugin_button.text()
    assert header.fader.width() >= 120 and header.fader.height() >= 20
    for pill in (header.mute, header.solo, header.arm):
        assert pill.width() >= 24 and pill.height() >= 22
    header.fader.setValue(-65)
    assert header.gain_readout.text() == "-6.5 dB" and abs(a.gain_db + 6.5) < 1e-9
    header.pan.setValue(-40)
    assert abs(a.pan + 0.4) < 1e-9

    strip = ChannelStrip(studio, "track", a.id)
    strip.show()
    strip.refresh()
    app.processEvents()
    assert not strip.plugin.isHidden() and "LABS" in strip.plugin.text()
    assert strip.mute.height() >= 24 and strip.fader.minimumHeight() >= 110
    view.close()
    strip.close()
    studio.shutdown()
