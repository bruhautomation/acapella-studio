"""Help > Check for updates, the daily check at start-up, and "What's new" (core/updates.py does the work).

A newer release opens one small window: its version, its changelog (the release notes), and what can be
done here. An installed Windows copy offers **Update now**: download, check the checksum, then close the
app the normal way (so an unsaved song is asked about first) and run the installer, which starts the new
version. Elsewhere it offers **Download** (the release page). **Skip this version** stops the automatic
check offering it again; **Later** just closes.
"""
from __future__ import annotations

import threading
import time
import webbrowser

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QLabel, QMessageBox, QProgressBar, QPushButton,
                               QTextBrowser, QVBoxLayout)

from ..core import diagnostics, updates as U
from ..version import __version__


class _Signals(QObject):
    checked = Signal(object, str)          # Release | None, error text
    progress = Signal(int, int)
    downloaded = Signal(object, str)       # Path | None, error text


def _notes_view(markdown: str) -> QTextBrowser:
    view = QTextBrowser()
    view.setOpenExternalLinks(True)
    view.setMarkdown(markdown.strip() or "_No notes for this release._")
    view.setMinimumSize(520, 260)
    return view


class UpdateDialog(QDialog):
    def __init__(self, window, release: U.Release) -> None:
        super().__init__(window)
        self.window_ = window
        self.release = release
        self._cancel = threading.Event()
        self._signals = _Signals()
        self._signals.progress.connect(self._progress)
        self._signals.downloaded.connect(self._downloaded)
        self.setWindowTitle("Update available")
        lay = QVBoxLayout(self)
        head = QLabel(f"<b>Acapella Studio {release.version}</b> is available. You have {__version__}.")
        lay.addWidget(head)
        lay.addWidget(QLabel("What's new:"))
        lay.addWidget(_notes_view(release.notes), 1)
        self.bar = QProgressBar()
        self.bar.hide()
        lay.addWidget(self.bar)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        buttons = QDialogButtonBox()
        self.installer = release.installer()
        if U.can_install_itself() and self.installer is not None:
            self.go = QPushButton("Update now")
            self.go.setToolTip("Download the new version, check it, then close Acapella Studio (asking about "
                               "unsaved changes first) and install it. It starts again by itself.")
            self.go.clicked.connect(self._update_now)
        else:
            self.go = QPushButton("Download...")
            self.go.setToolTip("Open the release page to download the new version")
            self.go.clicked.connect(self._open_page)
        self.go.setDefault(True)
        buttons.addButton(self.go, QDialogButtonBox.ButtonRole.AcceptRole)
        skip = QPushButton("Skip this version")
        skip.setToolTip(f"Don't offer {release.version} again (Help > Check for updates still shows it)")
        skip.clicked.connect(self._skip)
        buttons.addButton(skip, QDialogButtonBox.ButtonRole.RejectRole)
        later = QPushButton("Later")
        later.setToolTip("Close this; the next check offers it again")
        later.clicked.connect(self.reject)
        buttons.addButton(later, QDialogButtonBox.ButtonRole.RejectRole)
        lay.addWidget(buttons)

    def _open_page(self) -> None:
        if self.release.page:
            webbrowser.open(self.release.page)
        self.accept()

    def _skip(self) -> None:
        prefs = self.window_.studio.prefs
        prefs.skipped_version = self.release.version
        prefs.save()
        self.reject()

    def _update_now(self) -> None:
        self.go.setEnabled(False)
        self.bar.show()
        self.bar.setRange(0, 0)
        self.status.setText("Downloading...")
        release, asset = self.release, self.installer

        def work():
            try:
                path = U.download(release, asset, on_progress=lambda d, t: self._signals.progress.emit(d, t),
                                  cancel=self._cancel)
                self._signals.downloaded.emit(path, "")
            except Exception as exc:  # noqa: BLE001 - reported in the window
                self._signals.downloaded.emit(None, str(exc))

        threading.Thread(target=work, name="acapella-update-download", daemon=True).start()

    def _progress(self, done: int, total: int) -> None:
        if total > 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * done / total))
            self.status.setText(f"Downloading... {done / 1e6:.0f} of {total / 1e6:.0f} MB")

    def _downloaded(self, path, error: str) -> None:
        if path is None:
            self.bar.hide()
            self.go.setEnabled(True)
            self.status.setText(f"The update could not be downloaded: {error}")
            return
        self.status.setText("Downloaded and checked. Closing Acapella Studio to install it...")
        self.accept()
        window = self.window_
        # Close the normal way: a song with unsaved changes is asked about, and a "Cancel" there keeps
        # the app open and the installer unstarted.
        if window.close():
            # The window is gone, so nothing can freeze: Windows may check the installer for
            # several seconds before it starts, and that was logged as the window not responding.
            diagnostics.stop_watchdog()
            try:
                U.launch_installer(path)
            except OSError as exc:
                QMessageBox.warning(None, "Update", f"The installer could not be started: {exc}\n\n{path}")
        else:
            QMessageBox.information(window, "Update", "The update is downloaded but not installed, because "
                                    "Acapella Studio stayed open. Use Help > Check for updates to try again.")

    def reject(self) -> None:
        self._cancel.set()
        super().reject()


class UpdateChecker(QObject):
    """Runs the check on a worker thread and shows the result on the GUI thread."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window_ = window
        self._signals = _Signals()
        self._signals.checked.connect(self._checked)
        self._manual = False
        self._busy = False
        self.dialog: UpdateDialog | None = None

    def check(self, manual: bool) -> None:
        if self._busy:
            return
        self._busy, self._manual = True, manual

        def work():
            try:
                self._signals.checked.emit(U.latest_release(), "")
            except Exception as exc:  # noqa: BLE001
                self._signals.checked.emit(None, str(exc))

        threading.Thread(target=work, name="acapella-update-check", daemon=True).start()

    def _checked(self, release, error: str) -> None:
        self._busy = False
        prefs = self.window_.studio.prefs
        prefs.last_update_check = time.time()
        prefs.save()
        if error:
            if self._manual:
                QMessageBox.information(self.window_, "Check for updates",
                                        f"Could not check for updates: {error}")
            return
        newer = release is not None and U.is_newer(release.tag)
        if not newer:
            if self._manual:
                QMessageBox.information(self.window_, "Check for updates",
                                        f"Acapella Studio {__version__} is the newest version.")
            return
        if not self._manual and release.version == prefs.skipped_version:
            return
        self.dialog = UpdateDialog(self.window_, release)
        self.dialog.show()


def install(window) -> UpdateChecker:
    """Attach the checker to the main window and schedule the automatic check (when on and due)."""
    checker = UpdateChecker(window)
    window.update_checker = checker
    prefs = window.studio.prefs
    if getattr(prefs, "check_updates", True) and time.time() - getattr(prefs, "last_update_check", 0.0) > U.CHECK_EVERY:
        QTimer.singleShot(8000, lambda: checker.check(manual=False))
    QTimer.singleShot(1500, lambda: show_whats_new_once(window))
    return checker


def show_whats_new(window, version: str = __version__) -> QDialog:
    """Help > What's new: this version's part of CHANGELOG.md, with the whole file below a link."""
    dialog = QDialog(window)
    dialog.setWindowTitle(f"What's new in Acapella Studio {version}")
    lay = QVBoxLayout(dialog)
    text = U.changes_for(version) or U.changelog_text() or "No changelog was found."
    lay.addWidget(_notes_view(text), 1)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    full = QPushButton("Every version...")
    full.setToolTip("The whole changelog, newest first")
    full.clicked.connect(lambda: (lay.itemAt(0).widget().setMarkdown(U.changelog_text())))
    buttons.addButton(full, QDialogButtonBox.ButtonRole.ActionRole)
    buttons.rejected.connect(dialog.reject)
    lay.addWidget(buttons)
    dialog.resize(620, 480)
    dialog.show()
    return dialog


def show_whats_new_once(window) -> None:
    """After an update, show the new version's changes once. A first-ever run shows nothing."""
    prefs = window.studio.prefs
    seen = getattr(prefs, "last_run_version", "")
    if seen != __version__:
        prefs.last_run_version = __version__
        prefs.save()
        if seen and U.is_newer(__version__, seen) and U.changes_for(__version__):
            window._whats_new = show_whats_new(window)


def toggle_auto(window, on: bool) -> None:
    window.studio.prefs.check_updates = bool(on)
    window.studio.prefs.save()


__all__ = ["install", "show_whats_new", "UpdateChecker", "UpdateDialog", "toggle_auto", "Qt"]
