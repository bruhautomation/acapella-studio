"""Audio settings Cancel, and the slow audio / voice / Claude checks moved off the GUI thread.

- Cancel said "Close without changing anything", but the tests and the guided setup had already
  written the settings and reopened the device.
- measure_latency changed the song, the preferences and the engine from the worker thread.
- The buffer and backend tests, the voice take check and the Claude Code lookup froze the window.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.audio import devices as dv  # noqa: E402
from acapella.audio.devices import DeviceInfo  # noqa: E402

YETI_IN, YETI_OUT = "Microphone (Yeti Stereo Microphone)", "Speakers (Yeti Stereo Microphone)"
IN_LABEL = f"{YETI_IN}  [Windows WASAPI, 2 ch]"
OUT_LABEL = f"{YETI_OUT}  [Windows WASAPI, 2 ch]"


def dev(index, name, host, ins, outs):
    return DeviceInfo(index, name, host, ins, outs, 48000.0, 0.01, 0.01)


PC = [dev(31, YETI_OUT, "Windows WASAPI", 0, 2), dev(39, YETI_IN, "Windows WASAPI", 2, 0)]
MAIN = threading.get_ident()


def spin(until, seconds=5.0):
    app = QApplication.instance()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture()
def studio(monkeypatch):
    """A studio on the fake Yeti whose stream is 'open', recording which thread reopens it."""
    from acapella.core.session import Session
    from acapella.core.studio import AudioStatus, Studio

    QApplication.instance() or QApplication(["test"])
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: list(PC))
    s = Studio(Session.new("Audio"))
    s.project.settings.input_device = IN_LABEL
    s.project.settings.output_device = OUT_LABEL
    s.project.settings.sample_rate, s.project.settings.block_size = 48000, 256
    state = {"open": True, "applied": []}
    monkeypatch.setattr(type(s.engine), "is_open", property(lambda self: state["open"]))
    monkeypatch.setattr(s.engine, "close", lambda: state.update(open=False))

    def apply():
        state["applied"].append(threading.get_ident())
        state["open"] = True
        s.audio = AudioStatus(True, "Yeti")
        return s.audio

    monkeypatch.setattr(s, "apply_audio_settings", apply)
    s.audio = AudioStatus(True, "Yeti")
    s.probe_state = state
    return s


def dialog(studio):
    from acapella.ui.dialogs import AudioSettingsDialog

    return AudioSettingsDialog(studio)


# ==========================================================================
# 1. Cancel is true
# ==========================================================================
def test_cancel_puts_back_what_a_test_changed_and_reopens_once(studio):
    d = dialog(studio)
    settings = studio.project.settings
    undo_before = studio.session.history()[0]
    prefs_block = studio.prefs.block_size
    studio.prefs.block_size = 64            # what apply_audio_settings remembers for the machine
    # What the buffer test and "Apply and test" do before OK: write the combos back, reopen.
    d.block.setCurrentIndex(d.block.findData(64))
    d.rate.setCurrentIndex(d.rate.findData(96000))
    d._write_back()
    studio.apply_audio_settings()
    assert (settings.sample_rate, settings.block_size) == (96000, 64)
    studio.probe_state["applied"].clear()

    d.reject()
    assert (settings.sample_rate, settings.block_size) == (48000, 256)
    assert studio.prefs.block_size == prefs_block
    assert len(studio.probe_state["applied"]) == 1, "re-applied exactly once"
    assert studio.session.history()[0] == undo_before, "putting machine settings back is not an undo step"


def test_cancel_with_nothing_changed_does_not_reopen(studio):
    d = dialog(studio)
    studio.probe_state["applied"].clear()
    d.reject()
    assert studio.probe_state["applied"] == []


# ==========================================================================
# 2. The loopback measurement: only the measuring on the worker
# ==========================================================================
def test_measure_latency_touches_the_song_only_on_the_gui_thread(studio, monkeypatch):
    from acapella.audio import calibrate

    seen = {}

    def measure(*a, **k):
        seen["measure"] = threading.get_ident()
        return calibrate.CalibrationResult(528, 48000, 0.9, 400)

    begin = studio.session.begin
    monkeypatch.setattr(calibrate, "measure", measure)
    monkeypatch.setattr(studio.session, "begin",
                        lambda *a, **k: (seen.setdefault("begin", threading.get_ident()), begin(*a, **k)))
    d = dialog(studio)
    d.latency_manual.setChecked(True)
    studio.probe_state["applied"].clear()
    d._measure()
    assert spin(lambda: "Measured 528" in d.latency_note.text())
    assert seen["measure"] != MAIN
    assert seen["begin"] == MAIN
    assert studio.probe_state["applied"] and set(studio.probe_state["applied"]) == {MAIN}
    assert studio.project.settings.input_latency_samples == 528
    assert studio.project.settings.latency_samples_rate == 48000
    assert d.measure.isEnabled() and d.ok_button.isEnabled()


def test_measure_latency_on_its_own_still_does_the_whole_job(studio, monkeypatch):
    from acapella.audio import calibrate

    monkeypatch.setattr(calibrate, "measure", lambda *a, **k: calibrate.CalibrationResult(480, 48000, 0.9, 400))
    result = studio.measure_latency()
    assert result.round_trip_samples == 480
    assert studio.project.settings.input_latency_samples == 480
    assert studio.probe_state["open"], "the stream was reopened"


# ==========================================================================
# 3. Buffer and backend tests: worker, busy button, progress, Stop
# ==========================================================================
def fake_round_trip(log, block_on_cancel=False):
    def timed(inp, out, rate, block, exclusive, seconds, cancel=None):
        log.append((threading.get_ident(), rate, block))
        if block_on_cancel and cancel is not None and cancel.wait(5.0):
            return {"error": "", "cancelled": True}
        return {"error": "", "cancelled": False, "round_trip_ms": block / 10.0, "jitter_ms": 0.1,
                "xruns": 0, "callbacks": 50, "usable": 40}
    return staticmethod(timed)


def test_the_buffer_test_runs_on_a_worker_and_picks(studio, monkeypatch):
    from acapella.core.studio import Studio

    log = []
    monkeypatch.setattr(Studio, "_time_round_trip", fake_round_trip(log))
    d = dialog(studio)
    studio.probe_state["applied"].clear()
    d._tune()
    assert spin(lambda: "Picked 64 frames" in d.tune_result.text())
    assert {t for t, _r, _b in log} and MAIN not in {t for t, _r, _b in log}
    assert [b for _t, _r, b in log] == [64, 128, 256, 512, 1024]
    assert d.block.currentData() == 64
    assert d.tune_button.text() == "Test buffer sizes" and d.tune_button.isEnabled()
    assert set(studio.probe_state["applied"]) == {MAIN}, "the device is reopened on the GUI thread"


def test_the_buffer_test_can_be_stopped_and_says_what_it_is_doing(studio, monkeypatch):
    from acapella.core.studio import Studio

    log = []
    monkeypatch.setattr(Studio, "_time_round_trip", fake_round_trip(log, block_on_cancel=True))
    d = dialog(studio)
    d._tune()
    assert spin(lambda: "64-frame" in d.tune_result.text())
    assert d.tune_button.text() == "Stop test" and d.tune_button.isEnabled()
    assert not d.ok_button.isEnabled() and not d.benchmark_button.isEnabled()
    d.tune_button.click()                                  # Stop
    assert spin(lambda: "Stopped" in d.tune_result.text())
    assert len(log) == 1, "no further sizes after Stop"
    assert d.tune_button.text() == "Test buffer sizes"
    assert d.block.currentData() == 256, "a stopped test picks nothing"
    assert studio.probe_state["open"]


def test_closing_during_a_test_stops_it_then_closes_and_restores(studio, monkeypatch):
    from acapella.core.studio import Studio

    monkeypatch.setattr(Studio, "_time_round_trip", fake_round_trip([], block_on_cancel=True))
    d = dialog(studio)
    d.show()
    d.block.setCurrentIndex(d.block.findData(1024))
    d._tune()                                             # writes 1024 back
    assert studio.project.settings.block_size == 1024
    d.reject()
    assert d.isVisible(), "waits for the worker to let go of the device"
    assert spin(lambda: not d.isVisible())
    assert studio.project.settings.block_size == 256


def test_the_backend_test_runs_on_a_worker(studio, monkeypatch):
    from acapella.core.studio import Studio
    from acapella.ui import dialogs

    log = []
    yeti_in, yeti_out = PC[1], PC[0]
    cand = SimpleNamespace(label="WASAPI exclusive", input_device=yeti_in, output_device=yeti_out,
                           block_size=128, exclusive=True, latency_is_trustworthy=False)
    monkeypatch.setattr(dv, "candidates", lambda: [cand])
    monkeypatch.setattr(Studio, "_time_round_trip", fake_round_trip(log))
    asked = []
    monkeypatch.setattr(dialogs.QMessageBox, "question",
                        lambda *a, **k: asked.append(a) or dialogs.QMessageBox.StandardButton.No)
    d = dialog(studio)
    d._benchmark()
    assert spin(lambda: "WASAPI exclusive" in d.benchmark_result.text() and asked)
    assert log and log[0][0] != MAIN and log[0][1] == 48000
    assert d.benchmark_button.text() == "Test every backend"


# ==========================================================================
# 4. The voice take check and the Claude Code lookup
# ==========================================================================
def test_the_voice_take_is_checked_off_the_gui_thread(tmp_path, monkeypatch):
    from acapella.core import voice_training as VT
    from acapella.ui import voice_training as UI
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    monkeypatch.setattr(VT, "VOICES", tmp_path / "voices")
    monkeypatch.setattr("acapella.core.ai_voice.voice_problem", lambda: None)
    audio = np.zeros(48000, dtype=np.float32)
    gate = threading.Event()
    seen = {}

    class FakeRecorder:
        def __init__(self, engine):
            self.rate, self.chunks = 48000, [audio]

        def start(self):
            pass

        def level(self):
            return 0.1

        def seconds(self):
            return 1.0

        def stop(self):
            return audio

    def check(a, sr, step):
        seen["thread"] = threading.get_ident()
        gate.wait(5.0)
        return VT.TakeCheck(seconds=30.0, low_note="A3", high_note="E4")

    monkeypatch.setattr(UI, "Recorder", FakeRecorder)
    monkeypatch.setattr(VT, "check_take", check)
    w = UI.VoiceTrainingWizard(make(tmp_path))
    w.show()
    try:
        w.currentPage().name.setText("Me")
        w.next()
        page = w.currentPage()
        page.record.click()
        page.record.click()
        assert page.verdict.text() == "Checking the take..."
        assert not page.record.isEnabled() and not page.list.isEnabled()
        gate.set()
        assert spin(lambda: "Good take" in page.verdict.text())
        assert seen["thread"] != MAIN
        assert w.session.has(VT.SCRIPT[0]) and w.session.check(VT.SCRIPT[0]).ok
        assert page.record.isEnabled() and page.list.isEnabled()
    finally:
        gate.set()
        w.close()


def test_claude_settings_look_for_claude_code_on_a_worker(monkeypatch):
    from acapella.core import assistant as A
    from acapella.core import claude_code as CC
    from acapella.core.prefs import Preferences
    from acapella.ui.assistant_panel import AssistantSettingsDialog

    QApplication.instance() or QApplication(["test"])
    gate = threading.Event()
    seen = {}

    def find(refresh=False):
        seen["thread"] = threading.get_ident()
        gate.wait(5.0)
        return {"problem": "Claude Code is not installed."}

    monkeypatch.setattr(CC, "find", find)
    monkeypatch.setattr(A, "get_api_key", lambda: "")
    prefs = Preferences()
    prefs.claude_backend = "subscription"
    d = AssistantSettingsDialog(prefs)
    assert d.status.text() == "Checking for Claude Code..."
    gate.set()
    assert spin(lambda: "not installed" in d.status.text())
    assert seen["thread"] != MAIN
