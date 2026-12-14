"""The Claude panel in the real window: opened from the menu, a request sent, the tools run on the GUI thread,
the song changed and the reply shown; the microphone taps the open audio input. The Claude API is a stand-in
(no network, no key)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from test_assistant import FakeClient, _Block  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    app, w = build_app(["test"])
    monkeypatch.setattr(w, "_confirm_discard", lambda: True)
    w.studio.prefs.claude_enabled = True
    w.studio.prefs.claude_backend = "api"      # these drive the API route with a stand-in client
    yield app, w
    w.close()


def _wait(app, cond, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end and not cond():
        app.processEvents()
        time.sleep(0.01)
    return cond()


def test_a_request_from_the_panel_changes_the_song_and_shows_the_reply(window):
    from acapella.core.model import PartRole

    app, w = window
    w.studio.add_track("Tenor", PartRole.TENOR)
    action = next(a for m in w.menuBar().actions() if m.text() == "&AI" for a in m.menu().actions()
                  if a.text() == "Talk to Claude")
    action.trigger()
    panel = w.assistant_dock.widget()
    assert not w.assistant_dock.isHidden() and panel.input.isEnabled()
    panel.assistant._client = FakeClient([
        ([_Block(type="tool_use", id="t1", name="run_python",
                 input={"description": "Mute the tenor",
                        "code": "next(t for t in project.tracks if t.name == 'Tenor').mute = True"})],
         "tool_use", []),
        ([_Block(type="text", text="Tenor muted.")], "end_turn", ["Tenor ", "muted."]),
    ])
    panel.input.setPlainText("mute the tenor")
    panel.send()
    assert _wait(app, lambda: not panel._busy)
    assert next(t for t in w.studio.project.tracks if t.name == "Tenor").mute
    shown = panel.view.toPlainText()
    assert "mute the tenor" in shown and "Tenor muted." in shown
    assert panel.threads.count() >= 1 and panel.threads.currentText().startswith("mute the tenor")
    w.studio.undo()
    assert not next(t for t in w.studio.project.tracks if t.name == "Tenor").mute


def test_when_claude_is_off_the_panel_says_how_to_turn_it_on(window):
    app, w = window
    w.studio.prefs.claude_enabled = False
    panel = w._assistant_panel()
    panel._update_state()
    assert not panel.input.isEnabled() and "Settings" in panel.activity.text()


def test_the_microphone_records_from_the_open_audio_input(tmp_path):
    from acapella.ui.assistant_panel import MicRecorder

    class Engine:
        is_open = True
        _in_channels = 1
        sample_rate = 48000
        input_tap = None

    eng = Engine()
    mic = MicRecorder(eng)
    mic.start()
    assert eng.input_tap is mic.chunks
    for _ in range(40):                                   # what the audio callback does each block
        eng.input_tap.append(np.full(512, 0.1, np.float32))
    wav = mic.stop()
    assert eng.input_tap is None and wav is not None and wav.exists()
    import soundfile as sf

    data, sr = sf.read(wav)
    assert sr == 48000 and len(data) == 40 * 512
    wav.unlink()
