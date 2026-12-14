"""Training your AI voice: the session, its checks, the training call, the wizard."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core import voice_training as VT  # noqa: E402

SR = 48000


def sung(seconds=20.0, f0=220.0, level=0.3, noise=0.0005):
    t = np.arange(int(seconds * SR)) / SR
    tone = level * np.sin(2 * np.pi * f0 * (1 + 0.5 * t / seconds) * t)       # a slow glide
    gate = (np.sin(2 * np.pi * 0.25 * t) > -0.6).astype(np.float32)          # phrases with gaps
    return (tone * gate + noise * np.random.default_rng(0).standard_normal(len(t))).astype(np.float32)


@pytest.fixture
def voices(tmp_path, monkeypatch):
    monkeypatch.setattr(VT, "VOICES", tmp_path / "voices")
    return tmp_path / "voices"


def step(key):
    return next(s for s in VT.SCRIPT if s.key == key)


def test_the_script_covers_range_vowels_dynamics_and_words():
    keys = {s.key for s in VT.SCRIPT}
    assert {"scale-ah", "scale-ee", "scale-oo", "low", "high", "soft", "full", "words", "held", "glide"} <= keys
    assert 6 * 60 <= sum(s.seconds for s in VT.SCRIPT) <= 10 * 60       # about eight minutes


def test_a_good_take_passes():
    c = VT.check_take(sung(), SR, step("middle"))
    assert c.ok, c.problems
    assert c.low_note and c.high_note


@pytest.mark.parametrize("audio,expect", [
    (sung(4.0), "short"),
    (np.clip(sung(level=3.0), -1, 1), "clipped"),
    (sung(level=0.003), "quiet"),
    (sung(noise=0.08), "Noisy"),
])
def test_bad_takes_say_why(audio, expect):
    c = VT.check_take(audio, SR, step("middle"))
    assert not c.ok
    assert any(expect.lower() in p.lower() for p in c.problems), c.problems


def test_session_records_checks_and_readiness(voices):
    s = VT.Session("Me")
    ok, why = s.ready()
    assert not ok and "Amazing" not in why and "Record these first" in why
    for key in ("middle", "scale-ah", "low", "high"):
        s.save(step(key), sung(65.0), SR)
    assert VT.Session("Me").done                                  # read back from disk
    ok, _ = s.ready()
    assert ok and s.recorded_seconds >= 240
    lo, hi = s.range()
    assert lo and hi
    assert s.best_prompt()[0].name.startswith("01-middle")
    s.remove(step("high"))
    assert not s.ready()[0]


def test_training_runs_the_engine_with_the_session(voices, monkeypatch):
    calls = {}

    class Run:
        result = {"training": {"epochs": 160}}

    def fake_run_ai(module, src, out, on_progress, cancel, before=(), after=()):
        calls.update(module=module, src=Path(src), out=Path(out), before=list(before), after=list(after))
        return Run()

    monkeypatch.setattr(VT, "run_ai", fake_run_ai)
    monkeypatch.setattr(VT, "voice_problem", lambda: None)
    monkeypatch.setattr(VT, "AI_DIR", Path(__file__).resolve().parents[1] / "ai")
    s = VT.Session("Me")
    for key in ("middle", "scale-ah", "low", "high"):
        s.save(step(key), sung(65.0), SR)
    result = VT.train("Me", 160)
    assert calls["module"] == "core.voice_cli" and calls["before"] == ["train"]
    assert calls["src"] == s.folder
    assert calls["after"][:4] == ["--name", "Me", "--epochs", "160"]
    assert "--prompt" in calls["after"] and "Amazing grace" in calls["after"][-1]
    assert result["finished"]


def test_training_refuses_an_unfinished_session(voices, monkeypatch):
    monkeypatch.setattr(VT, "voice_problem", lambda: None)
    with pytest.raises(VT.EngineError, match="Record these first"):
        VT.train("Nobody", 60)


def test_stop_request_leaves_a_stop_file(voices):
    VT.request_stop("Me")
    assert (VT.train_dir("Me") / "STOP").exists()


def test_the_wizard_records_a_take_and_checks_it(voices, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui import voice_training as UI
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    monkeypatch.setattr("acapella.core.ai_voice.voice_problem", lambda: None)
    fake = sung(30.0)

    class FakeRecorder:
        def __init__(self, engine):
            self.rate, self.chunks = SR, [fake]

        def start(self):
            pass

        def level(self):
            return 0.3

        def seconds(self):
            return 30.0

        def stop(self):
            return fake

    monkeypatch.setattr(UI, "Recorder", FakeRecorder)
    studio = make(tmp_path)
    w = UI.VoiceTrainingWizard(studio)
    w.show()
    try:
        w.currentPage().name.setText("Me")
        w.next()
        page = w.currentPage()
        assert w.currentId() == w.PAGE_RECORD and page.list.count() == len(VT.SCRIPT)
        assert "Amazing grace" in page.lyrics.text()
        page.record.click()                      # start
        page.record.click()                      # stop -> saved and checked
        import time
        from PySide6.QtWidgets import QApplication
        end = time.monotonic() + 10                # the check runs off the UI thread
        while "Good take" not in page.verdict.text() and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        assert w.session.has(VT.SCRIPT[0])
        assert "Good take" in page.verdict.text()
        assert page.list.item(0).text().startswith("✔")
        assert not page.isComplete()             # not enough yet to train
    finally:
        w.close()


def test_a_held_note_without_pauses_is_not_called_noisy():
    t = np.arange(25 * SR) / SR
    held = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    c = VT.check_take(held, SR, step("held"))
    assert not any("Noisy" in p for p in c.problems), c.problems
