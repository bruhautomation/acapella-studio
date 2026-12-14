"""MIDI learn for the knobs inside plug-ins (per plug-in copy, saved with the song) and
the MPE switch per plug-in with the track's default -- with simulated MIDI."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.test_plugin_instances import LABS, song_with_copies  # noqa: E402


class FakeEngine:
    """The plug-in calls the server answers: windows, parameters, a touched knob."""

    def __init__(self):
        self.calls, self.open, self.states = [], set(), {}
        self.touched, self.seq = -1, 0
        self.values = {}
        self.plugin_state_listeners = []

    def plugin_window(self, **kw):
        self.open.add(kw["instance"])
        return {"opened": True}

    def plugin_info(self, instance="", track_id=""):
        return {"state": self.states.get(instance, ""), "window_open": instance in self.open}

    def call(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if cmd == "plugin_params":
            params = [] if kw.get("list") is False else [
                {"index": i, "name": n, "value": 0.5, "text": "50%"} for i, n in enumerate(["Volume", "Reverb", "Cutoff"])]
            return {"params": params, "touched": self.touched, "touch_seq": self.seq}
        if cmd == "plugin_param":
            self.values[(kw["instance"], kw["index"])] = kw["value"]
            return {"moved": 1}
        return {}

    def move_knob(self, index):            # as if turned in the plug-in's window
        self.touched, self.seq = index, self.seq + 1


def cc(studio, channel, number, value, device="nanoKONTROL2"):
    studio._on_midi_expression({"event": "midi", "device": device, "t": 1.0,
                                "raw": [0xB0 | (channel - 1), number, value]})


@pytest.fixture
def live(tmp_path, monkeypatch):
    studio, a, b, alto, bus = song_with_copies(tmp_path)
    engine = FakeEngine()
    real, studio.engine = studio.engine, engine
    monkeypatch.setattr(Studio, "realtime", property(lambda self: True))
    studio.audio.ready = True
    yield studio, engine, a, b, alto
    studio.engine = real
    monkeypatch.undo()
    studio.shutdown()


def test_move_a_knob_then_a_controller_and_they_are_linked(live):
    studio, engine, a, b, _alto = live
    assert studio.learn_plugin_param(a.instrument.id) == ""
    assert a.instrument.id in engine.open                      # its window opened to move the knob in
    cc(studio, 1, 21, 64)                                      # a controller before the knob: ignored
    studio._service_plugin_knobs(1.0)
    assert studio.plugin_learn_state()["index"] is None
    engine.move_knob(2)                                        # "Cutoff" turned in the window
    studio._service_plugin_knobs(2.0)
    assert studio.plugin_learn_state()["index"] == 2 and studio.plugin_learn_state()["name"] == "Cutoff"
    cc(studio, 1, 21, 10)                                      # now the controller
    studio._service_plugin_knobs(3.0)
    assert studio.plugin_learn_state() is None
    assert a.instrument.midi_params == {"1:21": {"index": 2, "name": "Cutoff"}}
    assert b.instrument.midi_params == {}                      # the other LABS copy is untouched
    # The controller now moves that knob on that copy only.
    cc(studio, 1, 21, 127)
    studio._service_plugin_knobs(4.0)
    assert engine.values == {(a.instrument.id, 2): 1.0}
    assert studio.plugin_param_mappings() == [{"instance": a.instrument.id, "title": "LABS: Synth 1 (instrument)",
                                               "cc": "1:21", "index": 2, "name": "Cutoff"}]


def test_learn_from_the_list_and_effects_too(live):
    studio, engine, a, b, alto = live
    second_verb = alto.fx.slots[1]
    assert studio.learn_plugin_param(second_verb.id, 1, "Reverb") == ""
    cc(studio, 2, 7, 0)
    studio._service_plugin_knobs(1.0)
    assert second_verb.midi_params == {"2:7": {"index": 1, "name": "Reverb"}}
    assert alto.fx.slots[0].midi_params == {}
    # The same controller learned on two copies moves both, each its own knob.
    studio.learn_plugin_param(b.instrument.id, 0, "Volume")
    cc(studio, 2, 7, 0)
    studio._service_plugin_knobs(2.0)
    cc(studio, 2, 7, 127)
    studio._service_plugin_knobs(3.0)
    assert engine.values[(second_verb.id, 1)] == 1.0 and engine.values[(b.instrument.id, 0)] == 1.0
    assert studio.forget_plugin_param(b.instrument.id) == 1
    assert studio.project.track_by_id(b.id).instrument.midi_params == {}


def test_slide_and_rpn_are_never_learned(live):
    studio, engine, a, _b, _alto = live
    studio.midi_mapping("Lightpad BLOCK")                       # an MPE controller
    studio.midi_decoder("Lightpad BLOCK")
    studio.learn_plugin_param(a.instrument.id, 0, "Volume")
    cc(studio, 2, 74, 50, device="Lightpad BLOCK")             # Slide: a note's own expression
    cc(studio, 1, 101, 0)                                      # RPN select
    studio._service_plugin_knobs(1.0)
    assert studio.plugin_learn_state() is not None and studio.plugin_learn_state()["cc"] is None
    cc(studio, 1, 22, 1)
    studio._service_plugin_knobs(2.0)
    assert a.instrument.midi_params == {"1:22": {"index": 0, "name": "Volume"}}


def test_learned_knobs_are_saved_per_copy(tmp_path, live):
    studio, engine, a, b, _alto = live
    studio.learn_plugin_param(a.instrument.id, 2, "Cutoff")
    cc(studio, 1, 30, 0)
    studio._service_plugin_knobs(1.0)
    folder = studio.save_project(tmp_path / "Knobs.acapproj")
    again = Studio(Session.open(folder))
    try:
        loaded = {m["instance"]: m for m in again.plugin_param_mappings()}
        assert loaded[a.instrument.id]["cc"] == "1:30" and b.instrument.id not in loaded
        copy = again.duplicate_track(a.id)
        assert copy.instrument.midi_params == {"1:30": {"index": 2, "name": "Cutoff"}}   # copied with it
        assert copy.instrument.id != a.instrument.id
    finally:
        again.shutdown()


def test_mpe_per_plugin_with_the_track_default(tmp_path):
    from tests.test_clip_edit import make
    from acapella.dsp.render import mpe_for

    studio = make(tmp_path)
    t = studio.add_instrument_track("Keys", plugin_path=LABS, plugin_name="LABS")
    part = studio.project.part_for_track(t)
    studio.replace_score_span(part.id, 0, 4, [(0, 1, 60, 100), (0, 1, 64, 100)])
    notes = studio.project.part_for_track(t).notes

    def channels():
        events = studio.renderer.midi_events(t.instrument, notes, mpe_for(t))
        return {e[1] & 0x0F for e in events if e[1] & 0xF0 == 0x90}

    assert t.instrument.mpe is None and not mpe_for(t) and channels() == {0}     # default: off
    studio.set_track_mpe(t.id, True)                                            # the track's default
    assert mpe_for(t) and len(channels()) == 2 and 0 not in channels()
    studio.set_plugin_mpe(t.instrument.id, False)                               # this plug-in overrides it
    assert not mpe_for(t) and channels() == {0}
    studio.set_plugin_mpe(t.instrument.id, None)                                # back to following the track
    assert mpe_for(t)
    assert studio.session.undo() and studio.project.track_by_id(t.id).instrument.mpe is False
    studio.shutdown()


def test_the_plugin_button_menu_and_the_mapping_screen(live, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMenu

    from acapella.ui import controls
    from acapella.ui.midi_mapping import MidiMappingPanel

    QApplication.instance() or QApplication(["test"])
    studio, engine, a, _b, _alto = live
    picked = []

    class Chooser(QMenu):
        def exec(self, *_a):
            picked.append([act.text() for act in self.actions()])
            return next(act for act in self.actions() if act.text().startswith("MIDI learn a knob: move"))
    monkeypatch.setattr(controls, "QMenu", Chooser)
    controls.plugin_menu(None, studio, a.instrument.id, None)
    assert any("Forget its learned knobs (0)" in t for t in picked[0])
    assert studio.plugin_learn_state()["instance"] == a.instrument.id
    studio.cancel_plugin_learn()
    studio.learn_plugin_param(a.instrument.id, 1, "Reverb")
    cc(studio, 1, 40, 0)
    studio._service_plugin_knobs(1.0)
    panel = MidiMappingPanel(studio)
    texts = [panel.knobs.item(i).text() for i in range(panel.knobs.count())]
    assert texts == ["CC 40 (channel 1)  →  LABS: Synth 1 (instrument): Reverb"]
    panel.knobs.setCurrentRow(0)
    panel._forget_knob()
    assert a.instrument.midi_params == {} and panel.knobs.item(0).text() == "None yet"
    panel.close()
    panel.deleteLater()
    QApplication.processEvents()
