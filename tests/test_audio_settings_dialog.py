"""Audio settings with a saved device that is not plugged in.

Regression: preferences named the Focusrite's ASIO driver; with only a Blue Yeti connected the dialog showed
Input "(none)" and Output "FL Studio ASIO" (the first ASIO entry). Apply then paired the Yeti's WASAPI mic
with an ASIO output -- an "Illegal combination of I/O devices" -- failed, and never saved, so every change
to the sample rate or buffer size appeared to revert.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.audio import devices as dv  # noqa: E402
from acapella.audio.devices import DeviceInfo  # noqa: E402

YETI_IN, YETI_OUT = "Microphone (Yeti Stereo Microphone)", "Speakers (Yeti Stereo Microphone)"


def dev(index, name, host, ins, outs):
    return DeviceInfo(index, name, host, ins, outs, 48000.0, 0.01, 0.01)


PC = [
    dev(1, "FL Studio ASIO", "ASIO", 2, 2),
    dev(2, "Realtek ASIO", "ASIO", 2, 2),
    dev(30, "Speakers (Sonic Studio Virtual Mixer)", "Windows WASAPI", 0, 2),
    dev(31, YETI_OUT, "Windows WASAPI", 0, 2),
    dev(39, YETI_IN, "Windows WASAPI", 2, 0),
]


@pytest.fixture()
def studio(monkeypatch):
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    QApplication.instance() or QApplication(["test"])
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: list(PC))
    s = Studio(Session.new("Audio"))
    s.project.settings.input_device = "Focusrite USB ASIO  [ASIO, 2 ch]"
    s.project.settings.output_device = "Focusrite USB ASIO  [ASIO, 2 ch]"
    return s


def test_a_saved_device_that_is_unplugged_shows_the_connected_one(studio):
    from acapella.ui.dialogs import AudioSettingsDialog

    d = AudioSettingsDialog(studio)
    assert d.input.currentData() == f"{YETI_IN}  [Windows WASAPI, 2 ch]"
    assert d.output.currentData() == f"{YETI_OUT}  [Windows WASAPI, 2 ch]"
    assert "Not connected now: Focusrite USB ASIO" in d.status.text()


def test_a_mic_and_output_on_different_driver_types_are_paired_on_the_mics(studio, monkeypatch):
    """Yeti mic (WASAPI) + FL Studio ASIO output cannot run as one stream: keep the mic, play through the
    Yeti's own output, and say so -- instead of failing and losing the settings."""
    opened = {}

    def fake_open(negotiated, in_channels, attempts=4):
        opened["pair"] = (negotiated.input_device.name, negotiated.output_device.name,
                          negotiated.output_device.host_api)
        studio.engine.is_open = True  # pretend the stream is running
        return True

    monkeypatch.delenv("ACAPELLA_NO_AUDIO", raising=False)
    monkeypatch.setattr(studio, "_try_open", fake_open)
    monkeypatch.setattr(type(studio.engine), "is_open", False, raising=False)
    s = studio.project.settings
    s.input_device = f"{YETI_IN}  [Windows WASAPI, 2 ch]"
    s.output_device = "FL Studio ASIO  [ASIO, 2 ch]"
    s.sample_rate, s.block_size = 44100, 512
    status = studio.apply_audio_settings()
    assert opened["pair"] == (YETI_IN, YETI_OUT, "Windows WASAPI")
    assert status.ready and "cannot run together" in status.warning
    assert s.output_device == f"{YETI_OUT}  [Windows WASAPI, 2 ch]"
    assert (s.sample_rate, s.block_size) == (44100, 512), "the user's choice is kept"
