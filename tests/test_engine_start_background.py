"""The window must not wait while the real-time engine starts (a 5 s freeze in the app's own log, Dec 17)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.audio import realtime as rt  # noqa: E402
from acapella.audio.engine import AudioEngine  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402
from tests.test_realtime_engine import factory  # noqa: E402


def _on(studio, connection_factory):
    engine = rt.EngineClient(connection_factory=connection_factory)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    return engine


def _service_until(studio, done, seconds=20.0):
    end = time.monotonic() + seconds
    while not done and time.monotonic() < end:
        studio.service()
        time.sleep(0.01)
    return bool(done)


def test_a_slow_engine_start_does_not_hold_the_window(tmp_path):
    studio = make(tmp_path)
    real = factory(tmp_path / "log.jsonl")

    def slow(**kw):
        conn = real(**kw)
        start = conn.start

        def late(*args, **kwargs):
            time.sleep(1.0)
            start(*args, **kwargs)

        conn.start = late
        return conn

    engine = _on(studio, slow)
    done = []
    try:
        began = time.monotonic()
        studio.start_engine_then(lambda: done.append(engine.conn is not None and engine.conn.alive))
        assert time.monotonic() - began < 0.3 and not done
        assert _service_until(studio, done) and done == [True]
    finally:
        engine.close()


def test_an_engine_that_will_not_start_hands_over_to_the_classic_one(tmp_path):
    studio = make(tmp_path)
    tries = []

    class Broken(rt.Connection):
        def start(self, timeout=1.0):
            tries.append(1)
            raise rt.ServerUnavailable("not in time")

    _on(studio, lambda **kw: Broken([sys.executable], **kw))
    done = []
    studio.start_engine_then(lambda: done.append(type(studio.engine)))
    assert _service_until(studio, done)
    assert done == [AudioEngine] and tries == [1], "it was started a second time, on the window's thread"


def test_closing_while_the_engine_starts_leaves_none_running(tmp_path):
    studio = make(tmp_path)
    real, made = factory(tmp_path / "log.jsonl"), []

    def slow(**kw):
        conn = real(**kw)
        start = conn.start
        conn.start = lambda *a, **k: (time.sleep(0.8), start(*a, **k))
        made.append(conn)
        return conn

    engine = _on(studio, slow)
    done = []
    studio.start_engine_then(lambda: done.append(1))
    time.sleep(0.2)
    studio.shutdown()
    end = time.monotonic() + 15
    while time.monotonic() < end and not (made[0].port and made[0].proc is None):
        time.sleep(0.05)
    assert made[0].proc is None and engine.conn is None
    studio.service()
    assert not done


def test_the_update_installer_is_not_logged_as_a_freeze(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from acapella.core.updates import Prepared
    from acapella.ui import updates_ui

    order = []
    monkeypatch.setattr(updates_ui.diagnostics, "stop_watchdog", lambda: order.append("watchdog off"))
    monkeypatch.setattr(updates_ui.U, "launch_installer", lambda path, reopen: order.append("installer"))
    dialog = SimpleNamespace(status=SimpleNamespace(setText=lambda text: None), accept=lambda: None,
                             window_=SimpleNamespace(close=lambda: order.append("closed") or True))
    updates_ui.UpdateDialog._downloaded(dialog, Prepared("9.9.0", tmp_path / "setup.exe"), "")
    assert order == ["closed", "watchdog off", "installer"]
