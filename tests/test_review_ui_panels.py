"""Regression tests for the reviewed defects in the arrangement, the panels and the dialogs (Dec 2026)."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication(["test"])


@pytest.fixture()
def studio(qapp):
    from acapella.core.studio import Studio

    s = Studio()
    yield s


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    w.show()
    QApplication.processEvents()
    yield w
    w.close()


# ---------------------------------------------------------------- arrangement
def test_automation_readouts_use_each_parameters_own_unit():
    from acapella.ui.arrangement import _format_automation

    assert _format_automation("volume", -3.0) == "-3.0 dB"
    assert _format_automation("send:bus_1", -6.0) == "-6.0 dB"          # was "L 600"
    assert _format_automation("plugin:inst_1:3", 0.25) == "25 %"
    assert _format_automation("pan", -0.5) == "L 50"
    assert _format_automation("pan", 0.0) == "centre"
    assert "R" not in _format_automation("fx:s1:gain:gain_db", 6.0)


def test_ruler_scrub_keeps_going_over_the_brace_band(window, monkeypatch):
    ruler = window.arrangement.ruler
    seen = []
    monkeypatch.setattr(ruler, "_scrub_to", lambda beat: seen.append(beat))
    monkeypatch.setattr(ruler, "_on_brace_band", lambda y: True)
    ruler._scrubbing = True
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QEvent

    event = QMouseEvent(QEvent.Type.MouseMove, QPointF(50, 5), QPointF(50, 5), Qt.MouseButton.NoButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    ruler.mouseMoveEvent(event)
    ruler._scrubbing = False
    assert seen, "the hover branch returned before the scrub"


def test_take_lanes_wait_for_the_button_to_be_let_go(window):
    from acapella.ui import arrangement as arr

    view = window.arrangement
    track = window.studio.add_track("Lead")
    window.studio.project.takes_for = lambda tid, _f=window.studio.project.takes_for: (
        ["take"] if tid == track.id else _f(tid))
    arr.AUTO_OPEN.clear()
    view.lanes._pressed = True
    view._auto_expand(track.id)
    QApplication.processEvents()
    assert track.id not in arr.AUTO_OPEN                    # nothing moves under a drag
    assert view._expand_pending == track.id
    view.lanes._pressed = False
    view.lanes.selected_track = track.id
    view._expand_after_press()
    end = time.monotonic() + 1.0
    while track.id not in arr.AUTO_OPEN and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert track.id in arr.AUTO_OPEN
    arr.AUTO_OPEN.clear()


def test_the_start_card_fits_a_short_window(window):
    view = window.arrangement
    card = view._start_card
    window.resize(1200, 1000)
    QApplication.processEvents()
    view._update_start_card()
    assert view._card_startup.isVisibleTo(card)
    view.resize(700, 260)                                    # a short arrangement
    view._update_start_card()
    room = view.height() - 28
    for key in ("part", "empty", "open", "demo"):
        assert view._card_buttons[key].isVisibleTo(card)
    assert card.height() <= room or not view._card_startup.isVisibleTo(card)


def test_track_header_controls_have_names(window):
    window.studio.add_track("Lead")
    window._refresh_all()
    QApplication.processEvents()
    from acapella.ui.arrangement import TrackHeader

    headers = window.arrangement.headers.findChildren(TrackHeader)
    assert headers
    header = headers[0]
    assert header.fader.accessibleName() == "Track volume"
    assert header.pan.accessibleName() == "Track pan"
    assert header.input.accessibleName()


# ---------------------------------------------------------------- panels
def test_knob_ignores_the_wheel_until_it_has_focus(qapp):
    from acapella.ui.knobs import Knob

    k = Knob("Drive", 0.0, 10.0, 5.0)
    event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    k.wheelEvent(event)
    assert k.value() == 5.0 and not event.isAccepted()


def test_bus_strips_offer_an_output_now_both_engines_route_it(studio, qapp):
    """Hidden while the classic renderer ignored a bus's output; it routes it now
    (tests/test_review_routing_voices.py), so the control is back."""
    from acapella.ui.mixer import ChannelStrip

    bus = studio.add_bus("Bus A")
    track = studio.add_track("Lead")
    assert not ChannelStrip(studio, "bus", bus.id).output.isHidden()
    assert not ChannelStrip(studio, "track", track.id).output.isHidden()


def test_a_failed_sampler_ok_adds_no_track(studio, qapp, tmp_path):
    from acapella.ui.instrument_picker import InstrumentPicker

    wav = tmp_path / "chop.wav"
    import soundfile as sf

    sf.write(str(wav), np.zeros(4800, np.float32), 48000)
    picker = InstrumentPicker(studio, None)
    picker.sampler_path = str(wav)
    picker.sampler.setChecked(True)
    before = len(studio.project.tracks)
    for _ in range(3):
        picker._accept()                                     # unsaved song: refused, nothing added
    assert len(studio.project.tracks) == before
    assert "Save the song first" in picker.status.text()


def test_loudness_is_single_flight_and_keeps_only_the_latest(monkeypatch, qapp):
    from acapella.ui import loudness as L

    started, gate = [], threading.Event()

    class Fake:
        def __init__(self, audio, sr, start):
            started.append(audio)
            gate.wait(2)

    monkeypatch.setattr(L, "Analysis", Fake)

    class Res:
        def __init__(self, tag):
            self.audio, self.sample_rate, self.start_frame = tag, 48000, 0

    sig = L._Signals()
    first, middle, last = Res("a"), Res("b"), Res("c")
    L._measure(first, sig)
    time.sleep(0.05)
    L._measure(middle, sig)
    L._measure(last, sig)                                    # replaces "b" before it starts
    gate.set()
    end = time.monotonic() + 3
    while L._worker["running"] and time.monotonic() < end:
        time.sleep(0.01)
    assert started == ["a", "c"]
    assert L._cache["last"][0] is last


def test_loudness_matches_the_reference_on_a_long_stereo_mix():
    import pyloudnorm

    from acapella.ui.loudness import Analysis

    x = (np.random.default_rng(5).standard_normal((48000 * 20, 2)) * 0.05).astype(np.float32)
    x[48000 * 5:48000 * 6] *= 8
    a = Analysis(x, 48000, 0)
    assert abs(a.integrated - pyloudnorm.Meter(48000).integrated_loudness(x.astype(np.float64))) < 0.05
    assert a.true_peak > 20 * np.log10(np.max(np.abs(x))) - 0.01


def test_group_and_midi_panel_names_are_escaped_and_samplers_named(studio, qapp):
    from acapella.ui.groups import GroupRow
    from acapella.ui.midi_panel import _instrument_name

    t = studio.add_track("A <b>")
    group = studio.create_group("Backing & <i>", [t.id])
    row = GroupRow(studio, group, lambda: None)
    from PySide6.QtWidgets import QLabel

    text = row.findChild(QLabel).text()
    assert "&lt;i&gt;" in text and "&amp;" in text

    class Inst:
        kind = "sampler"
        preset = "soft"

        class sampler:
            name, file = "chop.wav", ""

    class Track:
        instrument = Inst()

    assert _instrument_name(Track()) == "built-in sampler, chop.wav"


def test_free_plugin_failures_are_plain(qapp):
    import urllib.error

    from acapella.fx import plugin_library as lib
    from acapella.ui.free_plugins import _plain_failure

    assert _plain_failure(lib.InstallError("checksum mismatch")) == "checksum mismatch"
    text = _plain_failure(urllib.error.URLError("[Errno 11001] getaddrinfo failed"))
    assert "internet" in text and "Errno" not in text


# ---------------------------------------------------------------- dialogs
def test_report_error_shows_one_plain_line(monkeypatch, qapp):
    from acapella.ui.widgets import error_reason, report_error

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    exc = PermissionError(13, "Permission denied")
    text = report_error(None, "Save", "The song could not be saved.", exc, "Choose another folder.")
    assert text == "The song could not be saved.\n\nPermission denied.\n\nChoose another folder."
    assert shown and "PermissionError" not in shown[0][2] and "Errno" not in shown[0][2]
    assert error_reason(ValueError("first line\nTraceback ...")) == "First line."
    assert error_reason(RuntimeError()) == "Something unexpected went wrong."


def test_undo_names_keep_ordinary_words():
    from acapella.ui.undo_history import human

    assert human("correction clip_ab12cd3xyz retune_speed,vibrato_depth") == \
        "Correction retune speed,vibrato depth"
    assert human("write track_x low_shelf") == "Write track x low shelf"
    assert human("fx slot_ab12cd Threshold") == "Fx Threshold"


def test_three_pane_fold_gives_the_space_to_a_neighbour(qapp):
    from PySide6.QtWidgets import QSplitter, QWidget

    from acapella.ui.window_state import toggle_fold

    s = QSplitter()
    for _ in range(3):
        s.addWidget(QWidget())
    s.resize(600, 100)
    s.show()
    s.setSizes([300, 100, 200])
    QApplication.processEvents()
    before = sum(s.sizes())
    toggle_fold(s)
    QApplication.processEvents()
    sizes = s.sizes()
    assert sizes[1] == 0 and sum(sizes) == before


def test_shortcut_edit_keeps_the_table_and_reverts_a_renamed_key(qapp):
    from acapella.ui.shortcuts import ShortcutsDialog

    defaults = {f"Edit > Command {i}": "" for i in range(60)}
    defaults["Transport > Record"] = "R"
    d = ShortcutsDialog(defaults, "Acapella Studio", {"Transport > Record section": "Ctrl+R"})
    d.show()
    QApplication.processEvents()
    assert d.keys()["Transport > Record"] == "Ctrl+R"
    bar = d.table.verticalScrollBar()
    bar.setValue(bar.maximum())
    d.set_key("Edit > Command 50", "Ctrl+J")
    assert bar.value() == bar.maximum()                      # no jump to the top
    d.set_key("Transport > Record", "R")                     # back to the default
    assert d.keys()["Transport > Record"] == "R" and not d.overrides.get("Transport > Record section")


def test_wizard_restore_keeps_the_users_loop(studio, qapp):
    from acapella.ui.wizard_playback import WizardPlayback

    pb = studio.playback
    pb.loop(4.0, 8.0)
    wp = WizardPlayback(studio)
    wp.restore()                                             # the wizard never looped: untouched
    assert pb.loop_range == (4.0, 8.0) and studio.project.settings.play_mode == "loop"
    wp.loop(0.0, 2.0)
    wp.restore()
    assert pb.loop_range == (4.0, 8.0) and studio.project.settings.play_mode == "loop"
    wp.shutdown()


def test_play_file_reads_stereo_as_mono(tmp_path, qapp):
    import soundfile as sf

    from acapella.ui.voice_training import play_file

    path = tmp_path / "s.wav"
    sf.write(str(path), np.zeros((4410, 2), np.float32), 44100)

    class Engine:
        is_open, sample_rate = True, 48000

        def __init__(self):
            self.got = None

        def preview(self, audio):
            self.got = audio

    e = Engine()
    assert play_file(e, path) == "" and e.got.ndim == 1 and abs(len(e.got) - 4800) <= 2
    assert play_file(e, tmp_path / "missing.wav")            # a plain reason, no exception


def test_recording_import_cleans_up_and_uses_a_fresh_cancel(studio, qapp, tmp_path, monkeypatch):
    from acapella.core.from_recording import EngineError
    from acapella.ui import recording_import as RI

    monkeypatch.setattr(RI, "engine_problem", lambda: "")
    calls = []

    def fake_run(audio, out_dir, progress, cancel):
        calls.append(cancel.is_set())
        raise EngineError("The engine stopped (exit code 3).\nTraceback: lots of text")

    monkeypatch.setattr(RI, "run_engine", fake_run)
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"x")
    d = RI.RecordingImportDialog(studio, audio=str(audio))
    target = tmp_path / f"Out{RI.PROJECT_SUFFIX}"
    d.folder.setText(str(target))
    d._cancel.set()                                          # left set by an earlier Stop
    d._start()
    end = time.monotonic() + 5
    while d._running and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert calls == [False]                                  # a fresh event for this run
    assert not target.exists()                               # the orphan song folder is gone
    assert "Traceback" not in d.status.text() and "exit code 3" in d.status.text()
    assert studio.session.folder is None


def test_recording_import_refuses_a_file_of_that_name(studio, qapp, tmp_path, monkeypatch):
    from acapella.ui import recording_import as RI

    monkeypatch.setattr(RI, "engine_problem", lambda: "")
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[1]))
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"x")
    taken = tmp_path / f"Taken{RI.PROJECT_SUFFIX}"
    taken.write_text("a file, not a folder")
    d = RI.RecordingImportDialog(studio, audio=str(audio))
    d.folder.setText(str(taken))
    d._start()                                               # iterdir() on a file raised here
    assert warned == ["Name in use"]


def test_tour_first_step_names_the_play_button():
    from acapella.ui import tour

    class W:
        transport = type("T", (), {"play": None, "record": None})()

        def menuBar(self):
            from PySide6.QtWidgets import QMenuBar

            return QMenuBar()

    first = tour.steps(W())[0]
    assert "▶" in first.text and "Space" in first.text
