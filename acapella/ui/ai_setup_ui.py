"""AI > Set up AI features: one button that downloads and configures the AI engine (core/ai_setup.py does it).

There is one set-up for the whole app (:func:`job`), and it goes on while you use the app: closing the window
only hides it, and a small notice in the status bar shows how far it is. If the app is closed first, it
carries on at the next start. The first start offers it once.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from ..core import ai_setup as S, diagnostics, from_recording as FR
from . import theme, window_state

WHAT = ("This adds the AI features, which run on your own computer:\n\n"
        "•  AI voices: hear your parts sung, in a copy of your voice if you like\n"
        "•  Import from a recording: every singer in a song separated and written down as notes\n"
        "•  Arrange my melody: sing a tune and get the other parts\n"
        "•  Speaking to the assistant")


class Job(QObject):
    progress = Signal(float, str)
    finished = Signal(str)                    # "" when it worked, else what went wrong

    def __init__(self) -> None:
        super().__init__()
        self.running = False
        self.fraction, self.message = 0.0, ""
        self._cancel = threading.Event()
        self.finished.connect(self._ended)
        self.progress.connect(self._note)

    def _note(self, fraction: float, message: str) -> None:
        self.fraction, self.message = fraction, message

    def _ended(self, _error: str) -> None:
        self.running = False

    def start(self) -> None:
        if self.running:
            return
        self.running, self._cancel = True, threading.Event()
        cancel = self._cancel

        def work() -> None:
            error = ""
            try:
                S.run(lambda f, m: self.progress.emit(float(f), m), cancel)
            except S.Cancelled as exc:
                error = str(exc)
            except S.SetupError as exc:
                error = str(exc)
                diagnostics.log.warning("AI set-up stopped: %s", exc)
            except Exception as exc:  # noqa: BLE001 - reported in the window
                diagnostics.log.exception("AI set-up failed")
                error = f"Something went wrong: {exc}"
            self.finished.emit(error)

        threading.Thread(target=work, name="ai-setup", daemon=True).start()

    def stop(self) -> None:
        """The user's Stop: it does not start again by itself."""
        S.stop_for_now()
        self._cancel.set()

    def close(self) -> None:
        """The app is closing: stop now, and carry on at the next start."""
        self._cancel.set()


_JOB: Job | None = None


def job() -> Job:
    global _JOB
    if _JOB is None:
        _JOB = Job()
    return _JOB


class SetupDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Set up AI features")
        self.setMinimumWidth(520)
        self.job = job()
        root = QVBoxLayout(self)
        root.setSpacing(12)
        what = QLabel(WHAT)
        what.setWordWrap(True)
        root.addWidget(what)
        self.room = QLabel("")
        self.room.setWordWrap(True)
        self.room.setStyleSheet(f"color:{theme.TEXT_DIM};")
        root.addWidget(self.room)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        root.addWidget(self.bar)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        row = QHBoxLayout()
        self.locate = QPushButton("I already have it...")
        self.locate.setToolTip("Choose the folder of an AI engine that is already on this computer")
        self.locate.clicked.connect(self._locate)
        row.addWidget(self.locate)
        row.addStretch(1)
        self.later = QPushButton("Not now")
        self.later.setToolTip("Close this. AI > Set up AI features opens it again")
        self.later.clicked.connect(self._later)
        row.addWidget(self.later)
        self.go = QPushButton("Set up AI features")
        self.go.setToolTip("Download everything and set it up. You can keep using Acapella Studio meanwhile")
        self.go.setDefault(True)
        self.go.setProperty("role", "primary")
        self.go.clicked.connect(self._start)
        row.addWidget(self.go)
        root.addLayout(row)
        self.job.progress.connect(self._progress)
        self.job.finished.connect(self._finished)
        self._show_state()

    def _show_state(self) -> None:
        self._fill_in()
        if self.isVisible():
            window_state.fit_minimum(self)        # each state shows other lines

    def _fill_in(self) -> None:
        running = self.job.running
        self.bar.setVisible(running)
        self.locate.setVisible(not running)
        self.go.setVisible(True)
        self.go.setEnabled(True)
        if running:
            self.go.setText("Keep working")
            self.go.setToolTip("Close this window. The set-up goes on in the background")
            self.later.setText("Stop")
            self.later.setToolTip("Stop the set-up. What was downloaded is kept")
            self.room.setText("You can keep using Acapella Studio while this runs. If you close it, the set-up "
                              "carries on the next time you open it.")
            self._progress(self.job.fraction, self.job.message)
            return
        self.go.setText("Set up AI features")
        self.later.setText("Not now")
        why = S.supported()
        if S.installed() and not S.outdated() and not S.unfinished():
            self.status.setText("The AI features are set up.")
            self.room.setText("")
            self.go.hide()
            self.locate.hide()
            self.later.setText("Close")
        elif why or not S.available():
            self.status.setText(why or "This copy of Acapella Studio cannot set them up. Download the newest version.")
            self.go.setEnabled(False)
        else:
            gpu = S.nvidia()
            self.room.setText(f"It downloads about {S.download_size(gpu) / 1e9:.0f} GB and needs about "
                              f"{S.space_needed(gpu) / 1e9:.0f} GB of free space. No account is needed.")

    def _start(self) -> None:
        if self.job.running:
            self.accept()                         # "Keep working"
            return
        self.status.setStyleSheet("")
        self.job.message = "Getting ready"
        self.job.fraction = 0.0
        self.job.start()
        self._show_state()

    def _later(self) -> None:
        if self.job.running:
            self.status.setText("Stopping...")
            self.later.setEnabled(False)
            self.job.stop()
            return
        self.reject()

    def _locate(self) -> None:
        from .ai_engine_locate import locate

        if locate(self):
            self.accept()

    def _progress(self, fraction: float, message: str) -> None:
        self.bar.setValue(int(1000 * fraction))
        self.status.setText(message)

    def _finished(self, error: str) -> None:
        self.later.setEnabled(True)
        self._show_state()
        if error == "Cancelled":
            self.status.setText("Stopped. What was downloaded is kept.")
        elif error:
            self.status.setText(error)
            self.status.setStyleSheet(f"color:{theme.RECORD};")
            self.go.setText("Try again")
        else:
            self.status.setText("Done. The AI features are ready to use.")


def show(parent: QWidget | None = None) -> SetupDialog:
    dialog = SetupDialog(parent)
    dialog.show()
    return dialog


def _chip(window) -> None:
    """How far the set-up is, in the status bar, while it runs."""
    j = job()
    chip = QPushButton("")
    chip.setFlat(True)
    chip.setToolTip("The AI features are being set up. Keep working: this happens in the background")
    chip.clicked.connect(lambda: window.show_ai_setup())
    chip.hide()
    window.statusBar().addPermanentWidget(chip)

    def progress(fraction: float, _message: str) -> None:
        chip.setText(f"Setting up AI features… {int(100 * fraction)}%")
        chip.show()

    def finished(error: str) -> None:
        chip.hide()
        if not error:
            window.statusBar().showMessage("The AI features are ready to use.", 15000)
        elif error != "Cancelled":
            window.statusBar().showMessage("The AI set-up stopped. AI > Set up AI features carries on.", 30000)

    j.progress.connect(progress)
    j.finished.connect(finished)


def install(window) -> None:
    """At start-up: bring an installed engine up to date with this version of the app, carry on with an
    unfinished set-up, or offer it the first time."""
    _chip(window)
    if not S.available():
        return
    if FR.AI_DIR != FR.setup_dir() and FR.is_engine_folder(FR.AI_DIR):
        return                                    # an engine of the user's own: leave it all alone
    if S.unfinished():
        if S.wants_to_carry_on():
            QTimer.singleShot(5000, job().start)
        return
    if S.installed():
        try:
            S.refresh_code()
        except OSError:
            diagnostics.log.exception("the AI engine's code could not be updated")
        if S.outdated():
            QTimer.singleShot(5000, job().start)
        return
    prefs = window.studio.prefs
    if prefs.ai_setup_offered or S.supported():
        return
    timer = QTimer(window)
    timer.setInterval(2000)

    def offer() -> None:                          # once nothing else is in the way: the tour comes first
        from PySide6.QtWidgets import QApplication

        if getattr(window, "_tour", None) is not None or QApplication.activeModalWidget() is not None \
                or window.studio.recording:
            return
        timer.stop()
        prefs.ai_setup_offered = True
        prefs.save()
        if not job().running:
            window.show_ai_setup()

    timer.timeout.connect(offer)
    timer.start()
    window._ai_offer_timer = timer
