"""The guided audio setup: its decisions (acapella/audio/setup.py) and its pages.

The device list in tests/golden/engine_devices.json is what the real server reported
on the development machine (Blue Yeti, Focusrite drivers installed, FL Studio ASIO,
Realtek). The wizard is driven against tests/fake_engine_server.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWizard  # noqa: E402

from acapella.audio import devices as dv  # noqa: E402
from acapella.audio import realtime as rt  # noqa: E402
from acapella.audio import setup as su  # noqa: E402
from acapella.audio.devices import DeviceInfo  # noqa: E402

REAL = json.loads((Path(__file__).parent / "golden" / "engine_devices.json").read_text())
FAKE = Path(__file__).with_name("fake_engine_server.py")


def by_name(boxes, name):
    return next(b for b in boxes if b.name == name)


# ----------------------------------------------------------------------------
# Decisions
# ----------------------------------------------------------------------------
def test_hardware_is_grouped_and_the_right_driver_recommended():
    boxes = su.catalog(REAL)
    names = [b.name for b in boxes]
    assert names[0].startswith("Focusrite")                 # interfaces first
    yeti = by_name(boxes, "Yeti Stereo Microphone")
    assert yeti.kind == "usb-mic"
    assert yeti.recommended.driver == "Windows Audio (Exclusive Mode)"   # a USB mic: WASAPI
    assert yeti.recommended.input == "Microphone (Yeti Stereo Microphone)"
    assert yeti.recommended.output == "Speakers (Yeti Stereo Microphone)"
    focusrite = by_name(boxes, "Focusrite USB")
    assert focusrite.recommended.driver == "ASIO" and not focusrite.recommended.warning


@pytest.mark.parametrize("driver", ["FL Studio ASIO", "Realtek ASIO", "ASIO4ALL v2"])
def test_wrapper_asio_drivers_are_warned_against(driver):
    types = [{"type": "ASIO", "outputs": [driver], "inputs": [driver]}]
    box = su.catalog(types)[0]
    opt = box.options[0]
    assert box.kind == "wrapper" and not opt.recommended
    assert opt.warning.startswith("Not recommended:") and len(opt.warning.splitlines()) == 1
    assert "generic" in opt.label


def test_wrapper_drivers_do_not_swallow_real_devices():
    boxes = su.catalog(REAL)
    realtek_asio = by_name(boxes, "Realtek ASIO")
    assert [o.driver for o in realtek_asio.options] == ["ASIO"]
    assert by_name(boxes, "FL Studio ASIO").kind == "wrapper"
    assert boxes[-1].kind == "wrapper"                       # listed last


def test_software_endpoints_are_left_out():
    names = " ".join(b.name for b in su.catalog(REAL)).lower()
    assert "stereo mix" not in names and "steam" not in names and "nvidia broadcast" not in names


def test_buffer_advice():
    asio = su.Option("ASIO", "Focusrite USB ASIO", "Focusrite USB ASIO", "ASIO", True)
    excl = su.Option("Windows Audio (Exclusive Mode)", "o", "i", "Windows WASAPI", True)
    shared = su.Option("Windows Audio", "o", "i", "Windows WASAPI", False)
    assert su.recommended_buffer(asio) == 128
    assert su.recommended_buffer(excl) == 256
    assert su.recommended_buffer(shared) == 512
    assert "less delay" in su.BUFFER_EXPLANATION and "safer" in su.BUFFER_EXPLANATION
    assert su.buffer_note(256, 48000) == "256 samples = 5.3 ms per buffer"


def test_explain_in_use_names_the_usual_culprits():
    p = su.explain("AUDCLNT_E_DEVICE_IN_USE (0x8889000A)", "Focusrite USB")
    assert "Another program" in p.title
    for culprit in ("FL Studio", "DAW", "browser"):
        assert culprit in p.fix


def test_explain_exclusive_disabled_says_where_the_box_is():
    p = su.explain("Couldn't open the output device!", "Yeti", exclusive=True, shared_works=True)
    assert "exclusive" in p.title
    assert "Control Panel > Sound" in p.fix and "Advanced" in p.fix
    assert "Allow applications to take exclusive control of this device" in p.fix
    assert "FL Studio" in p.fix                              # the other likely cause


def test_explain_unplugged():
    p = su.explain("anything", "Focusrite USB", present=False)
    assert "isn't connected" in p.title and "Rescan" in p.fix


def test_explain_asio_that_does_not_answer():
    p = su.explain("Failed to open", "Focusrite USB", asio=True)
    assert "plugged in" in p.fix and "FL Studio" in p.fix


def test_portaudio_glue():
    devices = [
        DeviceInfo(1, "FL Studio ASIO", "ASIO", 2, 2, 48000.0, 0.01, 0.01),
        DeviceInfo(2, "Speakers (Yeti Stereo Microphone)", "Windows WASAPI", 0, 2, 48000.0, 0.01, 0.01),
        DeviceInfo(3, "Microphone (Yeti Stereo Microphone)", "Windows WASAPI", 2, 0, 48000.0, 0.01, 0.01),
    ]
    types = su.types_from_portaudio(devices)
    boxes = su.catalog(types)
    yeti = by_name(boxes, "Yeti Stereo Microphone")
    inp, out = su.resolve(yeti.recommended, devices)
    assert inp.index == 3 and out.index == 2
    assert su.present(yeti.recommended, types)
    assert not su.present(su.Option("ASIO", "Gone ASIO", "", "ASIO"), types)


# ----------------------------------------------------------------------------
# The wizard, against the fake server
# ----------------------------------------------------------------------------
TEST_DEVICES = [
    DeviceInfo(5, "Speakers (Test)", "Windows WASAPI", 0, 2, 48000.0, 0.01, 0.01),
    DeviceInfo(6, "Mic (Test)", "Windows WASAPI", 2, 0, 48000.0, 0.01, 0.01),
]


@pytest.fixture
def wizard(tmp_path, monkeypatch):
    from acapella.core.studio import AudioStatus
    from acapella.ui.audio_setup import AudioSetupWizard
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: list(TEST_DEVICES))
    studio = make(tmp_path)
    log = tmp_path / "log.jsonl"
    def make_conn(on_event=None, on_lost=None):
        return rt.Connection([sys.executable, str(FAKE), "--app", "--port", "0", "--log", str(log)],
                             on_event=on_event, on_lost=on_lost)

    engine = rt.EngineClient(connection_factory=make_conn)
    engine.on_stop = studio._on_transport_stopped
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    engine.ensure_server()

    def apply_audio_settings():
        # The Studio's own device negotiation needs real PortAudio devices; this
        # opens the chosen ones on the (fake) server the same way it would.
        s = studio.project.settings
        out = dv.find_by_name(s.output_device, "out", TEST_DEVICES)
        inp = dv.find_by_name(s.input_device, "in", TEST_DEVICES)
        try:
            engine.configure(inp, out, sample_rate=s.sample_rate, block_size=s.block_size,
                             exclusive=s.exclusive_mode, in_channels=2)
            engine.open(attempts=1, backoff=0.0)
            studio.audio = AudioStatus(True, "ok", sample_rate=s.sample_rate, block_size=s.block_size)
        except rt.EngineError as exc:
            studio.audio = AudioStatus(False, str(exc))
        return studio.audio

    monkeypatch.setattr(studio, "apply_audio_settings", apply_audio_settings)
    w = AudioSetupWizard(studio)
    w.show()
    yield w, studio, log
    w.close()
    studio.shutdown()


def sent(log):
    return [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []


def pump(seconds):
    app = QApplication.instance()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def test_wizard_walks_through_every_page(wizard, monkeypatch):
    w, studio, log = wizard
    from acapella.audio.calibrate import CalibrationResult
    import acapella.ui.audio_setup as ui

    # Interface: the fake server's box, recommended option preselected.
    page = w.currentPage()
    assert page.isComplete()
    box, opt = page.options[page.group.checkedId()]
    assert box.name == "Test" and opt.recommended
    w.next()
    assert w.currentId() == w.PAGE_CHANNELS
    assert any(m["cmd"] == "open" for m in sent(log))

    # Channels: two inputs offered, the meter is bound and moves, the tone plays.
    page = w.currentPage()
    assert page.input.count() == 2
    page.input.setCurrentIndex(1)
    assert [m for m in sent(log) if m["cmd"] == "input"][-1]["channel"] == 1
    studio.engine.input_peak = 0.3
    pump(0.15)
    assert page.meter.value() > 50 and "Heard" in page.heard.text()
    page.tone.click()
    assert any(m["cmd"] == "preview" for m in sent(log))
    w.next()

    # Buffer: the recommended size is preselected; the glitch test reports.
    page = w.currentPage()
    assert w.currentId() == w.PAGE_BUFFER
    assert "recommended" in page.size.currentText()
    monkeypatch.setattr(ui, "GLITCH_TEST_SECONDS", 0.3)
    page.test.click()
    pump(0.8)
    assert "No glitches" in page.result.text()
    w.next()

    # Latency: the existing calibration, reported in plain words.
    monkeypatch.setattr(studio, "measure_latency",
                        lambda ch, **_kw: CalibrationResult(round_trip_samples=480, sample_rate=48000,
                                                     confidence=0.9, reported_samples=400))
    page = w.currentPage()
    page.measure.click()
    pump(0.5)
    assert "10.0 ms late" in page.result.text()
    w.next()

    assert w.currentId() == w.PAGE_MIDI            # optional: a MIDI keyboard
    assert "MIDI keyboard" in w.currentPage().title()
    w.next()

    page = w.currentPage()
    assert w.currentId() == w.PAGE_SUMMARY
    text = page.text.text()
    assert "Test" in text and "input 2" in text and "no glitches" in text and "10.0 ms" in text
    # The recommended exclusive mode says what it costs, on the page and in the summary.
    assert "other apps (FL Studio, the browser) can't use this device" in text
    studio.prefs.audio_configured = False
    w.accept()
    assert studio.prefs.audio_configured is True


def test_wizard_explains_a_device_that_will_not_open(tmp_path, monkeypatch):
    from acapella.core.studio import AudioStatus
    from acapella.ui.audio_setup import AudioSetupWizard
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    monkeypatch.setattr(dv, "list_devices", lambda refresh=False: list(TEST_DEVICES))
    studio = make(tmp_path)
    tries = []

    def failing_apply():
        tries.append(studio.project.settings.exclusive_mode)
        # Exclusive is refused; shared opens: "works, but not in exclusive mode".
        ok = not studio.project.settings.exclusive_mode
        studio.audio = AudioStatus(ok, "" if ok else "Couldn't open the output device!")
        return studio.audio

    monkeypatch.setattr(studio, "apply_audio_settings", failing_apply)
    w = AudioSetupWizard(studio)
    w.show()
    try:
        page = w.currentPage()
        assert page.options[page.group.checkedId()][1].exclusive
        w.next()
        assert w.currentId() == w.PAGE_INTERFACE                      # stays put
        assert "not in exclusive mode" in page.problem.text()
        assert "Allow applications to take exclusive control" in page.problem.text()
        assert tries == [True, False]                                  # it checked shared too
    finally:
        w.close()
        studio.shutdown()


def test_exclusive_choice_states_its_cost_on_the_interface_page(wizard):
    w, studio, log = wizard
    page = w.currentPage()
    found = page.scroll.widget().findChildren(type(page.problem))
    labels = [lbl.text() for lbl in found]
    # Said in a line on the page; the whole cost is that line's tooltip.
    assert any("other apps can't use it" in t for t in labels)
    assert any("can't use this device" in lbl.toolTip() for lbl in found)
    assert any("Works alongside other apps" in t for t in labels)
