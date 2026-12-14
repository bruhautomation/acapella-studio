"""Diagnostics (acapella/core/diagnostics.py, ui/diagnostics_ui.py): logs, error hooks on every
thread, the freeze watchdog, unclean-exit detection, the engine's output and exit code, and bug
reports with secrets removed."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import textwrap
import threading
import time
import zipfile
from pathlib import Path

import pytest

from acapella.core import diagnostics


@pytest.fixture()
def logs(tmp_path, monkeypatch):
    folder = tmp_path / "logs"
    monkeypatch.setenv("ACAPELLA_LOGS_DIR", str(folder))
    monkeypatch.setattr(diagnostics, "_known_secrets", lambda: ["sk-ant-THISISTHESECRETKEY123"])
    diagnostics._reset_for_tests()
    yield folder
    diagnostics._reset_for_tests()


def _flush() -> None:
    for _, handler in diagnostics._state.get("handlers", []):
        handler.flush()


def test_setup_writes_a_log_with_versions(logs):
    path = diagnostics.setup_logging()
    assert path == logs / "acapella.log"
    logging.getLogger("acapella.ui.free_plugins").warning("Plug-in install failed")
    _flush()
    text = path.read_text(encoding="utf-8")
    assert "Acapella Studio started" in text and "python" in text
    assert "Plug-in install failed" in text       # warnings modules log are no longer lost
    assert diagnostics.setup_logging() == path    # idempotent: no second handler
    assert sum(isinstance(h, logging.handlers.RotatingFileHandler)
               for h in logging.getLogger().handlers) == 1


def test_errors_on_any_thread_are_logged_and_reported(logs):
    diagnostics.setup_logging()
    diagnostics.install_hooks()
    seen = []
    diagnostics.on_error(lambda summary, details: seen.append((summary, details)))

    def boom():
        raise ValueError("background failure")

    thread = threading.Thread(target=boom, name="acapella-test-worker")
    thread.start()
    thread.join()
    try:
        raise RuntimeError("main thread failure")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    _flush()
    text = (logs / "acapella.log").read_text(encoding="utf-8")
    assert "background failure" in text and "acapella-test-worker" in text
    assert "main thread failure" in text
    assert [s for s, _ in seen] == ["ValueError: background failure", "RuntimeError: main thread failure"]
    assert (logs / "crash-native.log").exists()   # faulthandler is armed for hard crashes


def test_freeze_watchdog_saves_every_threads_stack(logs):
    diagnostics.setup_logging()
    froze = threading.Event()
    diagnostics.start_watchdog(freeze_seconds=0.6, on_freeze=lambda s, p: froze.set())
    assert froze.wait(5), "a missing heartbeat was not noticed"
    reports = list(logs.glob("freeze-*.txt"))
    assert reports
    text = reports[0].read_text(encoding="utf-8")
    assert "did not respond" in text and "acapella-freeze-watchdog" in text
    diagnostics.heartbeat()
    time.sleep(1.0)
    diagnostics.stop_watchdog()
    _flush()
    assert "responded again" in (logs / "acapella.log").read_text(encoding="utf-8")


def test_an_unclean_exit_is_noticed_once(logs):
    logs.mkdir(parents=True)
    (logs / "running-999999.json").write_text(json.dumps({"pid": 999999, "started": "yesterday"}))
    unclean = diagnostics.mark_running()
    assert [s["started"] for s in unclean] == ["yesterday"]
    assert (logs / f"running-{os.getpid()}.json").exists()
    assert diagnostics.mark_running() == []       # our own marker is not a crash
    diagnostics.mark_clean_exit()
    assert not (logs / f"running-{os.getpid()}.json").exists()


def test_exit_codes_in_words():
    assert "access violation" in diagnostics.describe_exit_code(-1073741819)   # 0xC0000005 signed
    assert "access violation" in diagnostics.describe_exit_code(0xC0000005)
    assert "0xC0000005" in diagnostics.describe_exit_code(0xC0000005)
    assert diagnostics.describe_exit_code(0).startswith("exited normally")


def test_redaction_removes_keys_and_the_user_name(monkeypatch):
    monkeypatch.setenv("USERNAME", "benjamin")
    monkeypatch.setenv("USER", "benjamin")
    text = ("key sk-ant-api03-abcdefghijklmnop and Bearer abcdefghijklmnopqrstu "
            "in C:\\Users\\benjamin\\Documents and mysecretvalue12")
    out = diagnostics.redact_text(text, ["mysecretvalue12"])
    assert "sk-ant" not in out and "abcdefghijklmnopqrstu" not in out
    assert "benjamin" not in out and "mysecretvalue12" not in out
    prefs = {"assistant_mode": "api", "api_key": "hunter2hunter2", "nested": {"auth_token": "x" * 10},
             "recent": ["song.acap"], "elevenlabs_key": ""}
    clean = diagnostics.redact_settings(prefs)
    assert clean["api_key"] == diagnostics.REMOVED and clean["nested"]["auth_token"] == diagnostics.REMOVED
    assert clean["assistant_mode"] == "api" and clean["recent"] == ["song.acap"]


def test_bug_report_zip_has_logs_and_no_secrets(logs, tmp_path):
    diagnostics.setup_logging()
    diagnostics.breadcrumb("Transport > Record")
    diagnostics.log.warning("leaking sk-ant-THISISTHESECRETKEY123 by accident")
    diagnostics.engine_line("engine says hello")
    report = diagnostics.build_report(tmp_path / "out" / "report.zip", "it froze", "Traceback ...")
    with zipfile.ZipFile(report) as zf:
        names = set(zf.namelist())
        assert {"report.txt", "recent-actions.txt", "logs/acapella.log", "logs/engine.log"} <= names
        everything = "".join(zf.read(n).decode("utf-8", "replace") for n in names)
    assert "THISISTHESECRETKEY" not in everything
    assert "Transport > Record" in everything and "it froze" in everything
    assert "engine says hello" in everything


FAKE_CRASHING_ENGINE = textwrap.dedent("""
    import socket, sys
    s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1)
    print("hello from the engine"); print("READY port=%d" % s.getsockname()[1], flush=True)
    c, _ = s.accept()
    print("about to crash", flush=True)
    sys.exit(7)
""")


def test_engine_output_and_exit_code_reach_the_log(logs, tmp_path):
    from acapella.audio import realtime as rt

    diagnostics.setup_logging()
    script = tmp_path / "engine_scripts" / "crashing_engine.py"
    script.parent.mkdir()
    script.write_text(FAKE_CRASHING_ENGINE)
    lost = threading.Event()
    reasons = []
    conn = rt.Connection([sys.executable, "-I", str(script)],
                         on_lost=lambda reason: (reasons.append(reason), lost.set()))
    conn.start(timeout=10)
    try:
        assert lost.wait(10)
    finally:
        conn.kill()
    _flush()
    assert "code 7" in reasons[0]
    engine_log = (logs / "engine.log").read_text(encoding="utf-8")
    assert "hello from the engine" in engine_log and "about to crash" in engine_log
    app_log = (logs / "acapella.log").read_text(encoding="utf-8")
    assert "Lost the real-time engine" in app_log and "about to crash" in app_log


def test_default_engine_command_passes_a_dump_folder(logs):
    from acapella.audio import realtime as rt

    command = rt._default_command()
    assert "--dump-dir" in command
    assert Path(command[command.index("--dump-dir") + 1]) == logs / "engine-dumps"


def test_report_dialog_copies_a_redacted_report(logs, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication, QMainWindow

    from acapella.ui import diagnostics_ui

    app = QApplication.instance() or QApplication([])
    diagnostics.setup_logging()
    window = QMainWindow()
    diag = diagnostics_ui.install(window)
    diag.timer.stop()
    diagnostics.stop_watchdog()
    dialog = diagnostics_ui.BugReportDialog(window, "Report a bug", "It went wrong", "details here")
    dialog.what.setPlainText("I pressed record with key sk-ant-THISISTHESECRETKEY123")
    dialog.copy_report()
    copied = QGuiApplication.clipboard().text()
    assert "I pressed record" in copied and "THISISTHESECRETKEY" not in copied
    assert "details here" in copied
    # an error on a worker thread opens the dialog on the window's thread, once per kind
    diag.bridge.error.emit("ValueError: x", "tb")
    diag.bridge.error.emit("ValueError: x", "tb")
    app.processEvents()
    assert diag._dialog is not None and diag._dialog.isVisible()
    diag._dialog.close()
    window.close()
