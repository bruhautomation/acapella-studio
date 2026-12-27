"""Updates that install themselves, the Mac's swap of the old app for the new one, and the set-up window."""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from acapella.core import updates as U

mac_or_linux = pytest.mark.skipif(sys.platform == "win32", reason="the Mac's swap is a shell script")


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _app(folder, text):
    folder.mkdir(parents=True)
    (folder / "marker").write_text(text)
    return folder


def _ended() -> int:
    done = subprocess.Popen([sys.executable, "-c", ""])
    done.wait()
    return done.pid


@mac_or_linux
def test_the_mac_app_is_swapped_for_the_new_one(tmp_path):
    old, new = _app(tmp_path / "Acapella Studio.app", "old"), _app(tmp_path / ".Acapella Studio 9.app", "new")
    subprocess.run(U.mac_swap_command(new, old, reopen=False, pid=_ended()), check=True, timeout=20)
    assert (old / "marker").read_text() == "new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Acapella Studio.app"]


@mac_or_linux
def test_the_old_mac_app_comes_back_when_the_new_one_is_gone(tmp_path):
    old = _app(tmp_path / "Acapella Studio.app", "old")
    subprocess.run(U.mac_swap_command(tmp_path / "gone.app", old, reopen=False, pid=_ended()), timeout=20,
                   stderr=subprocess.DEVNULL)
    assert (old / "marker").read_text() == "old"


@mac_or_linux
def test_the_swap_waits_for_the_app_to_close(tmp_path):
    old, new = _app(tmp_path / "Acapella Studio.app", "old"), _app(tmp_path / ".new.app", "new")
    app = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    swap = subprocess.Popen(U.mac_swap_command(new, old, reopen=False, pid=app.pid))
    with pytest.raises(subprocess.TimeoutExpired):
        swap.wait(1)
    assert (old / "marker").read_text() == "old"
    app.communicate(b"\n")
    swap.wait(10)
    assert (old / "marker").read_text() == "new"


def test_a_mac_app_opened_from_the_download_is_not_installed():
    from pathlib import PurePosixPath as P

    assert U.mac_needs_moving(P("/Volumes/Acapella Studio/Acapella Studio.app"))
    assert U.mac_needs_moving(P("/private/var/folders/x/AppTranslocation/1/d/Acapella Studio.app"))
    assert not U.mac_needs_moving(P("/Applications/Acapella Studio.app"))


def test_a_closed_app_updates_unseen_and_stays_closed(tmp_path):
    command = U.installer_command(tmp_path / "setup.exe", reopen=False)
    assert "/VERYSILENT" in command and "/UPDATE=0" in command


def _window(**prefs):
    defaults = dict(check_updates=True, update_tried="", skipped_version="", last_update_check=0.0,
                    save=lambda: True)
    return SimpleNamespace(studio=SimpleNamespace(
        prefs=SimpleNamespace(**{**defaults, **prefs}), recording=False,
        playback=SimpleNamespace(playing=False)))


@pytest.fixture
def installs(monkeypatch):
    done = []
    monkeypatch.setattr(U, "install", lambda ready, reopen=True: done.append((ready.version, reopen)))
    return done


def test_a_ready_update_is_installed_when_the_app_closes(tmp_path, installs):
    from acapella.ui import updates_ui as UI

    window = _window()
    window.update_checker = SimpleNamespace(ready=U.Prepared("9.9.0", tmp_path / "x"), shutting_down=False)
    UI.install_on_close(window)
    assert installs == [("9.9.0", False)] and window.studio.prefs.update_tried == "9.9.0"

    window.update_checker.shutting_down = True            # not while the computer is switching off
    UI.install_on_close(window)
    window.update_checker.shutting_down = False
    window.studio.prefs.check_updates = False             # nor when automatic updates are off
    UI.install_on_close(window)
    UI.install_on_close(_window())                        # nor when there is none
    assert len(installs) == 1


@pytest.fixture
def checker(qapp, monkeypatch):
    """A real checker on a bare window, that says which way it went instead of doing it."""
    from PySide6.QtWidgets import QMainWindow

    from acapella.ui import updates_ui as UI

    window = QMainWindow()
    window.studio = _window().studio
    went = []
    monkeypatch.setattr(UI.UpdateChecker, "_fetch", lambda self, release: went.append("background"))
    monkeypatch.setattr(UI, "UpdateDialog", lambda w, release: SimpleNamespace(show=lambda: went.append("window")))
    monkeypatch.setattr(U, "can_install_quietly", lambda: True)
    checker = UI.UpdateChecker(window)
    checker.went, checker.keep = went, window
    return checker


def test_a_newer_version_is_fetched_without_asking(checker, monkeypatch):
    release = U.Release("v99.0.0", "", "", "")
    checker._checked(release, "")
    assert checker.went == ["background"]
    checker.keep.studio.prefs.update_tried = "99.0.0"     # it was installed, and here is the old version still
    checker._checked(release, "")
    monkeypatch.setattr(U, "can_install_quietly", lambda: False)
    checker.keep.studio.prefs.update_tried = ""
    checker._checked(release, "")
    assert checker.went == ["background", "window", "window"]
    checker.keep.studio.prefs.skipped_version = "99.0.0"
    checker._checked(release, "")
    assert len(checker.went) == 3


def test_the_ready_window_never_opens_over_a_take(checker, tmp_path):
    from PySide6.QtWidgets import QLabel

    checker.keep.studio.recording = True
    checker._ready(U.Prepared("99.0.0", tmp_path / "x"), "")
    assert checker.dialog is None and checker.ready is not None
    checker.keep.studio.recording = False
    checker._announce()
    assert "99.0.0" in checker.dialog.findChild(QLabel).text()
    checker.dialog.close()


# ------------------------------------------------------------------------ the set-up window
@pytest.fixture
def setup_ui(qapp, tmp_path, monkeypatch):
    from acapella.core import ai_setup as S
    from acapella.ui import ai_setup_ui

    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(S, "available", lambda: True)
    monkeypatch.setattr(S, "supported", lambda: None)
    monkeypatch.setattr(S, "nvidia", lambda: False)
    monkeypatch.setattr(ai_setup_ui, "_JOB", None)
    return ai_setup_ui


def _until(qapp, condition):
    import time

    end = time.time() + 10
    while not condition() and time.time() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert condition()


def test_one_button_sets_it_up_and_a_failure_can_be_tried_again(qapp, setup_ui, monkeypatch):
    from acapella.core import ai_setup as S

    answers = [S.SetupError("No network"), None]

    def run(on_progress, cancel):
        on_progress(0.5, "Half way")
        if (error := answers.pop(0)):
            raise error

    monkeypatch.setattr(S, "run", run)
    dialog = setup_ui.SetupDialog()
    assert "GB" in dialog.size.text() and dialog.go.text() == "Set up AI features"
    dialog.go.click()
    _until(qapp, lambda: not dialog.job.running)
    assert dialog.status.text() == "No network" and dialog.go.text() == "Try again"
    dialog.go.click()
    _until(qapp, lambda: not dialog.job.running)
    assert "ready" in dialog.status.text()


def test_stop_stops_and_closing_the_window_does_not(qapp, setup_ui, monkeypatch):
    from acapella.core import ai_setup as S

    def run(on_progress, cancel):
        on_progress(0.25, "Downloading")
        cancel.wait(10)
        raise S.Cancelled()

    monkeypatch.setattr(S, "run", run)
    dialog = setup_ui.SetupDialog()
    dialog.go.click()
    _until(qapp, lambda: dialog.bar.value() == 250)
    dialog.close()
    assert dialog.job.running
    again = setup_ui.SetupDialog()
    assert again.later.text() == "Stop" and again.bar.value() == 250
    again.later.click()
    _until(qapp, lambda: not again.job.running)
    assert "kept" in again.status.text()


def test_a_missing_engine_offers_to_set_it_up(qapp, setup_ui):
    from PySide6.QtWidgets import QLabel

    from acapella.core import from_recording as FR
    from acapella.ui import ai_engine_locate as L

    label = QLabel()
    L.show_problem(label, FR.not_installed_message())
    assert L.SETUP_LINK in label.text() and L.LINK in label.text()
