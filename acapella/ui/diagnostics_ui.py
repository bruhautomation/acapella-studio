"""The Qt side of diagnostics (core/diagnostics.py): Qt's own warnings into the log, the heartbeat
the freeze watchdog listens for, the "Something went wrong" dialog with Copy / Save bug report,
and Help > Report a bug / Open logs folder."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal, QtMsgType, qInstallMessageHandler
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QLabel,
                               QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from ..core import diagnostics

HEARTBEAT_MS = 250
qt_log = logging.getLogger("strata.qt")

_LEVELS = {
    QtMsgType.QtInfoMsg: logging.INFO,
    QtMsgType.QtWarningMsg: logging.WARNING,
    QtMsgType.QtCriticalMsg: logging.ERROR,
    QtMsgType.QtFatalMsg: logging.CRITICAL,
}


def _qt_message(kind, context, message) -> None:
    level = _LEVELS.get(kind)
    if level is None:                         # QtDebugMsg: noise
        return
    where = f" ({context.file}:{context.line})" if context is not None and context.file else ""
    qt_log.log(level, "%s%s", message, where)


def install_qt_message_handler() -> None:
    qInstallMessageHandler(_qt_message)


def _extra(window) -> dict:
    """What the window knows that a report should say: the audio device, the song."""
    info = {}
    studio = getattr(window, "studio", None)
    engine = getattr(studio, "engine", None)
    status = getattr(engine, "last_status", None)
    if status:
        info["audio"] = str(status)
    lost = getattr(engine, "lost_reason", None)
    if lost:
        info["engine last lost"] = str(lost)
    return info


class BugReportDialog(QDialog):
    """Shown after an error, after a crash last time, or from Help > Report a bug."""

    def __init__(self, parent: QWidget | None = None, title: str = "Report a bug",
                 message: str = "Describe what went wrong, then copy or save the report and send it with "
                                "your message.", details: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(560)
        self._details = details
        self._window = parent
        layout = QVBoxLayout(self)
        intro = QLabel(message)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        layout.addWidget(QLabel("What were you doing when it happened? (optional)"))
        self.what = QPlainTextEdit()
        self.what.setPlaceholderText("For example: I pressed Record on the Tenor track and the window froze.")
        self.what.setFixedHeight(70)
        layout.addWidget(self.what)
        if details:
            self.detail_view = QPlainTextEdit(details)
            self.detail_view.setReadOnly(True)
            self.detail_view.setVisible(False)
            toggle = QPushButton("Show details")
            toggle.setToolTip("Show or hide the technical details that go into the report")
            toggle.setCheckable(True)
            toggle.toggled.connect(self.detail_view.setVisible)
            toggle.toggled.connect(lambda on: toggle.setText("Hide details" if on else "Show details"))
            layout.addWidget(toggle, 0, Qt.AlignmentFlag.AlignLeft)
            layout.addWidget(self.detail_view)
        privacy = QLabel("The report holds Acapella Studio's logs, versions and settings. API keys and your "
                         "user name are removed. Nothing is sent anywhere: you choose where it goes.")
        privacy.setWordWrap(True)
        privacy.setStyleSheet("color: gray;")
        layout.addWidget(privacy)
        self.status = QLabel("")
        layout.addWidget(self.status)
        buttons = QDialogButtonBox()
        copy = buttons.addButton("Copy bug report", QDialogButtonBox.ButtonRole.ActionRole)
        save = buttons.addButton("Save bug report...", QDialogButtonBox.ButtonRole.ActionRole)
        logs = buttons.addButton("Open logs folder", QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(QDialogButtonBox.StandardButton.Close)
        copy.clicked.connect(self.copy_report)
        save.clicked.connect(self.save_report)
        logs.clicked.connect(open_logs_folder)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._problem = message

    def _problem_text(self) -> str:
        said = self.what.toPlainText().strip()
        return self._problem + (f"\n\nThe user said: {said}" if said else "")

    def copy_report(self) -> None:
        text = diagnostics.summary_text(self._problem_text(), self._details, _extra(self._window))
        QGuiApplication.clipboard().setText(text)
        self.status.setText("Copied. Paste it into an email or an issue.")

    def save_report(self) -> None:
        from ..core.prefs import documents_dir

        try:
            start = documents_dir()
        except Exception:  # noqa: BLE001
            start = Path.home()
        path, _ = QFileDialog.getSaveFileName(self, "Save bug report",
                                              str(start / diagnostics.default_report_name()),
                                              "Zip files (*.zip)")
        if not path:
            return
        try:
            diagnostics.build_report(Path(path), self._problem_text(), self._details, _extra(self._window))
        except OSError as exc:
            self.status.setText(f"Could not save it: {exc}")
            return
        self.status.setText(f"Saved to {path}")
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent)))


def open_logs_folder() -> None:
    folder = diagnostics.logs_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def report_bug(window: QWidget | None) -> None:
    """Help > Report a bug."""
    BugReportDialog(window).exec()


class _Bridge(QObject):
    """Errors and freezes are noticed on other threads; the dialog has to open on this one."""

    error = Signal(str, str)
    froze = Signal(float, str)


class Diagnostics(QObject):
    """Owns the heartbeat and decides when to show the dialog."""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.window = window
        self._shown: set[str] = set()
        self._dialog: BugReportDialog | None = None
        self.bridge = _Bridge(self)
        self.bridge.error.connect(self._on_error, Qt.ConnectionType.QueuedConnection)
        self.bridge.froze.connect(self._on_freeze, Qt.ConnectionType.QueuedConnection)
        diagnostics.on_error(lambda summary, details: self.bridge.error.emit(summary, details))
        self.timer = QTimer(self)
        self.timer.setInterval(HEARTBEAT_MS)
        self.timer.timeout.connect(diagnostics.heartbeat)
        self.timer.start()
        diagnostics.start_watchdog(on_freeze=lambda s, p: self.bridge.froze.emit(s, str(p or "")))

    def _status(self, text: str) -> None:
        try:
            self.window.statusBar().showMessage(text, 15000)
        except (AttributeError, RuntimeError):
            pass

    def _show(self, title: str, message: str, details: str = "") -> None:
        if self._dialog is not None and self._dialog.isVisible():
            return
        self._dialog = BugReportDialog(self.window, title, message, details)
        self._dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._dialog.destroyed.connect(lambda *_: setattr(self, "_dialog", None))
        self._dialog.show()

    def _on_error(self, summary: str, details: str) -> None:
        self._status("That did not work because of a problem in Acapella Studio. "
                     "Help > Report a bug saves the details.")
        key = summary.split("\n", 1)[0][:200]
        if key in self._shown:                # once per kind of error per run
            return
        self._shown.add(key)
        self._show("Something went wrong",
                   f"Acapella Studio hit a problem it did not expect:\n{summary}\n\n"
                   "Your song is still open. If this keeps happening, please send a bug report.",
                   details)

    def _on_freeze(self, seconds: float, path: str) -> None:
        # Runs once the window is responding again (it is queued behind whatever froze it).
        self._status(f"Acapella Studio stopped responding for a while; details were saved to {path}")

    def offer_after_unclean(self, sessions: list[dict], delay_ms: int = 2500) -> None:
        """The last run crashed or was killed: offer a report once the window (and the
        song-recovery question, if any) has settled."""
        if not sessions:
            return

        def offer() -> None:
            if QApplication.activeModalWidget() is not None:
                QTimer.singleShot(2000, offer)
                return
            started = ", ".join(str(s.get("started", "?")) for s in sessions)
            self._show("Acapella Studio closed unexpectedly",
                       f"Acapella Studio did not close normally last time (the run started {started}). "
                       "Its logs were kept. Sending a bug report helps find out why.")

        QTimer.singleShot(delay_ms, offer)


def install(window: QWidget, unclean: list[dict] | None = None) -> Diagnostics:
    install_qt_message_handler()
    diag = Diagnostics(window)
    window._diagnostics = diag                # noqa: SLF001 - kept alive with the window
    diag.offer_after_unclean(unclean or [])
    if threading.current_thread() is not threading.main_thread():
        diagnostics.log.warning("diagnostics installed off the main thread")
    return diag
