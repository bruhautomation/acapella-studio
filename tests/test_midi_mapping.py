"""The MIDI mapping screen and MPE capture, fed a simulated Lightpad through the same
event path the server uses ({"event": "midi", "device", "t", "raw"})."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.midi import mpe  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402
from tests.test_mpe import lightpad_stream  # noqa: E402

PAD = "Lightpad BLOCK LKVK"


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def play(studio, stream, device=PAD, clock0=100.0):
    for t, m in stream:
        studio._on_midi_expression({"event": "midi", "device": device, "t": clock0 + t, "raw": list(m)})


def test_the_lightpad_is_set_up_as_mpe_and_its_setup_is_saved(tmp_path):
    studio = make(tmp_path)
    studio.prefs.midi_mappings = {}
    studio._mpe_decoders = {}
    assert studio.midi_mapping(PAD).mode == "mpe"
    assert studio.midi_mapping("Keystation 49").mode == "single"
    m = studio.midi_mapping(PAD)
    m.velocity_curve = "soft"
    m.member_bend_range = 24
    studio.set_midi_mapping(m)
    assert studio.midi_mapping(PAD).velocity_curve == "soft"
    assert studio.prefs.midi_mappings[PAD]["member_bend_range"] == 24
    studio.shutdown()


def test_live_touches_show_every_dimension_per_finger(tmp_path):
    studio = make(tmp_path)
    studio.prefs.midi_mappings = {}
    studio._mpe_decoders = {}
    play(studio, lightpad_stream()[:-2])                  # both fingers still down
    touches = sorted(studio.midi_touches(PAD), key=lambda t: t["pitch"])
    assert [t["pitch"] for t in touches] == [60, 64]
    c4, e4 = touches
    assert (c4["channel"], e4["channel"]) == (2, 3)
    assert abs(c4["glide"] - 2.0) < 0.01 and abs(e4["glide"] + 1.0) < 0.01
    assert c4["press"] == 1.0 and c4["strike"] == 90
    play(studio, lightpad_stream()[-2:])
    assert studio.midi_touches(PAD) == []
    studio.shutdown()


def test_recorded_notes_get_their_expression(tmp_path):
    """The server's recorded notes are matched to what was played and keep it."""
    from acapella.core.model import Note

    studio = make(tmp_path)
    studio.prefs.midi_mappings = {}
    studio._mpe_decoders = {}

    class Clock:
        clock_marks = [(100.0, 10.0, True)]               # clock 100 s = song 10 s, playing

    real = studio.engine
    studio.engine = Clock()
    try:
        play(studio, lightpad_stream(), clock0=100.0)
        tm = studio.project.score.tempo_map
        note = Note(start_beat=tm.time_to_beat(10.10), end_beat=tm.time_to_beat(10.50), pitch=60, velocity=90)
        studio._attach_expression(note, 60, 10.10, 10.50)
        assert note.release_velocity == 110
        bend = note.expression["bend"]
        assert abs(bend[-1][1] - 2.0) < 0.01
        assert abs(bend[-1][0] - (tm.time_to_beat(10.20) - note.start_beat)) < 1e-6   # in beats
        assert "slide" in note.expression and "press" in note.expression
        other = Note(start_beat=0, end_beat=1, pitch=61, velocity=90)
        studio._attach_expression(other, 61, 10.1, 10.5)  # nothing played on 61: left plain
        assert other.expression == {} and other.release_velocity == 64
    finally:
        studio.engine = real
        studio.shutdown()


def test_the_mapping_screen(tmp_path, app):
    from acapella.ui.midi_mapping import MidiMappingPanel

    studio = make(tmp_path)
    studio.prefs.midi_mappings = {}
    studio._mpe_decoders = {}
    studio.midi_device_names = [PAD, "Keystation 49"]
    panel = MidiMappingPanel(studio)
    panel.show()
    panel.refresh([PAD, "Keystation 49"])
    assert panel.device.currentData() == PAD
    assert panel.mode_mpe.isChecked() and "MPE controller" in panel.banner.text()
    assert panel.routes["bend"].currentData() == "mpe:bend"
    assert panel.routes["cc74"].currentData() == "mpe:slide"
    assert panel.member_range.value() == 48
    play(studio, lightpad_stream()[:-2])
    panel._tick()
    assert panel.meters["bend"].value() > 50 and panel.meters["cc74"].value() > 50
    assert panel.meters["button"].value() == 0
    # Change it: saved for this device only.
    panel.routes["pressure"].setCurrentIndex(panel.routes["pressure"].findData("ignore"))
    panel.curve.setCurrentIndex(panel.curve.findData("hard"))
    assert studio.midi_mapping(PAD).route("pressure") == "ignore"
    assert studio.midi_mapping(PAD).velocity_curve == "hard"
    assert "Keystation 49" not in studio.prefs.midi_mappings
    panel.device.setCurrentIndex(panel.device.findData("Keystation 49"))
    assert panel.mode_single.isChecked()
    panel.device.setCurrentIndex(panel.device.findData(PAD))
    panel._reset()
    assert studio.midi_mapping(PAD).route("pressure") == "mpe:press"
    panel.close()
    studio.shutdown()
