"""The "Free plug-ins" screen: the curated catalogue (acapella/fx/plugin_library.py)
grouped by type, with what is installed marked, one-click installs for the open-source
ones (downloaded from their official release, size and SHA-256 checked, unpacked into
the per-user VST3 folder) and "Get it" for the rest, which opens the maker's page.

Installs run one at a time on a worker thread; each row shows its own progress or
why it failed. Afterwards the new plug-ins are scanned, so they appear straight away
in the instrument list and the effects' insert menu.
"""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ..fx import plugin_library as lib
from ..fx import plugins as vst
from . import theme

COL_NAME, COL_STATUS, COL_ACTION = 0, 1, 2


def _plain_failure(exc: Exception) -> str:
    """Why an install failed, for its row. The library's own reasons are already plain; anything
    else (a network or unpacking error) gets a sentence instead of its raw Python text."""
    import logging
    import urllib.error
    import zipfile

    if isinstance(exc, lib.InstallError):
        return str(exc)
    logging.getLogger(__name__).warning("Plug-in install failed", exc_info=True)
    if isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return "the download failed: check your internet connection and press Retry"
    if isinstance(exc, zipfile.BadZipFile):
        return "the download arrived damaged: press Retry"
    if isinstance(exc, PermissionError):
        return "Acapella Studio may not write to the plug-in folder: close other music programs and press Retry"
    if isinstance(exc, OSError):
        return "the files could not be written (is the disk full?): press Retry"
    return "something unexpected went wrong: press Retry"


class _Relay(QObject):
    progress = Signal(str, float, str)      # id, fraction, message
    finished = Signal(str, bool, str)       # id, ok, message


class FreePluginsDialog(QDialog):
    def __init__(self, studio, parent: QWidget | None = None, installer=None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Free plug-ins")
        self.setMinimumSize(760, 560)
        #: lib.install, or a stand-in in tests.
        self._install = installer or lib.install
        self._relay = _Relay()
        self._relay.progress.connect(self._on_progress)
        self._relay.finished.connect(self._on_finished)
        self._queue: list[str] = []
        self._busy = ""
        self._failed: dict[str, str] = {}
        self.rows: dict[str, QTreeWidgetItem] = {}
        self.buttons: dict[str, QPushButton] = {}

        root = QVBoxLayout(self)
        intro = QLabel(
            "Excellent free plug-ins for voices, sorted by type. <b>Install</b> downloads an open-"
            "source plug-in from its official release, checks it against a recorded checksum and "
            f"puts it in your VST3 folder ({lib.user_vst3_dir()}); no installer runs. "
            "<b>Get it</b> opens the maker's page for the ones that need an account or ask you "
            "to accept their licence.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {theme.TEXT_DIM};")
        root.addWidget(intro)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Plug-in", "Status", ""])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(False)
        self.tree.setColumnWidth(COL_NAME, 330)
        self.tree.setColumnWidth(COL_STATUS, 250)
        root.addWidget(self.tree, 1)

        row = QHBoxLayout()
        self.install_all = QPushButton("Install all")
        self.install_all.setToolTip("Install every one-click plug-in that is not installed yet, one at a time")
        self.install_all.setMinimumHeight(28)
        self.install_all.clicked.connect(self.install_everything)
        row.addWidget(self.install_all)
        self.status = QLabel("")
        self.status.setStyleSheet(f"color: {theme.TEXT_DIM};")
        row.addWidget(self.status, 1)
        root.addLayout(row)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.button(QDialogButtonBox.StandardButton.Close).setToolTip("Close this window")
        box.rejected.connect(self.reject)
        root.addWidget(box)

        self._names = self._scanned_names()
        self._fill()

    # -- listing ----------------------------------------------------------------
    def _prefs(self):
        return self.studio.prefs

    def _scanned_names(self) -> list[str]:
        prefs = self._prefs()
        found = vst.scan(prefs.vst_folders, deep=True, files=prefs.vst_files)
        return [p.name for p in found]

    def is_installed(self, entry: lib.FreePlugin) -> bool:
        return lib.installed(entry, self._names)

    def _fill(self) -> None:
        self.tree.clear()
        self.rows.clear()
        self.buttons.clear()
        for category in lib.CATEGORIES:
            entries = [e for e in lib.CATALOG if e.category == category]
            if not entries:
                continue
            head = QTreeWidgetItem([f"{lib.group_of(category)} · {category}"])
            head.setFirstColumnSpanned(True)
            head.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = head.font(0)
            font.setBold(True)
            head.setFont(0, font)
            head.setForeground(0, theme.c(theme.TEXT_DIM))
            self.tree.addTopLevelItem(head)
            for entry in entries:
                item = QTreeWidgetItem([f"{entry.name}  —  {entry.maker}", ""])
                item.setToolTip(COL_NAME, f"{entry.name} by {entry.maker}: {entry.what}\n{entry.page}")
                self.tree.addTopLevelItem(item)
                self.rows[entry.id] = item
                button = QPushButton()
                button.setToolTip(f"Install {entry.name}, or open its page")   # set per state in _show
                button.setMinimumHeight(24)
                button.setMinimumWidth(96)
                button.clicked.connect(lambda _c=False, e=entry: self._act(e))
                self.tree.setItemWidget(item, COL_ACTION, button)
                self.buttons[entry.id] = button
                self._show(entry)
        self._update_all_button()

    def _show(self, entry: lib.FreePlugin, text: str = "", colour: str = "") -> None:
        item, button = self.rows[entry.id], self.buttons[entry.id]
        if not text:
            if self.is_installed(entry):
                text, colour = "✓ Installed", theme.PLAY
            elif entry.id in self._failed:
                text, colour = "Failed: " + self._failed[entry.id], theme.RECORD
            elif entry.installable:
                d = entry.download
                text = f"One click · {d.licence} · v{d.version} · {d.size / 1e6:.1f} MB"
            else:
                text = entry.why_link or "From the maker's page"
        item.setText(COL_STATUS, text)
        item.setToolTip(COL_STATUS, text)
        item.setForeground(COL_STATUS, theme.c(colour or theme.TEXT_DIM))
        busy = entry.id == self._busy or entry.id in self._queue
        if entry.installable and not self.is_installed(entry):
            button.setText("Retry" if entry.id in self._failed else "Install")
            button.setToolTip(f"Download {entry.name} from its official release and install it")
            button.setEnabled(not busy)
        else:
            button.setText("Get it")
            button.setToolTip(f"Open {entry.page} in your browser")
            button.setEnabled(True)

    def _update_all_button(self) -> None:
        left = [e for e in lib.CATALOG if e.installable and not self.is_installed(e)]
        self.install_all.setEnabled(bool(left) and not self._busy)
        self.install_all.setText(f"Install all ({len(left)})" if left else "Install all")

    # -- actions ----------------------------------------------------------------
    def _act(self, entry: lib.FreePlugin) -> None:
        if entry.installable and not self.is_installed(entry):
            self.install(entry.id)
        else:
            QDesktopServices.openUrl(QUrl(entry.page))

    def install(self, entry_id: str) -> None:
        if entry_id == self._busy or entry_id in self._queue:
            return
        self._failed.pop(entry_id, None)
        self._queue.append(entry_id)
        self._show(lib.BY_ID[entry_id], "Waiting…")
        self._next()

    def install_everything(self) -> None:
        for entry in lib.CATALOG:
            if entry.installable and not self.is_installed(entry):
                self.install(entry.id)

    def _next(self) -> None:
        if self._busy or not self._queue:
            self._update_all_button()
            return
        self._busy = self._queue.pop(0)
        entry = lib.BY_ID[self._busy]
        self._show(entry, "Starting…")
        self._update_all_button()
        relay, install = self._relay, self._install
        prefs = self._prefs()
        self._found = None

        def work():
            try:
                placed = install(entry, progress=lambda f, m: relay.progress.emit(entry.id, f, m))
                relay.progress.emit(entry.id, 1.0, "scanning")
                self._learn(placed)
                # The rescan here, not on the GUI thread: a deep scan stalled the window after each install.
                self._found = vst.scan(prefs.vst_folders, deep=True, files=prefs.vst_files)
                relay.finished.emit(entry.id, True, f"installed {len(placed)} plug-in(s)")
            except Exception as exc:  # noqa: BLE001 - shown on its row
                relay.finished.emit(entry.id, False, _plain_failure(exc))

        self._worker = threading.Thread(target=work, name="acapella-plugin-install", daemon=True)
        self._worker.start()

    def _learn(self, placed) -> None:
        """Load each new plug-in once: instrument or effect, and its type."""
        for path in placed:
            vst.is_instrument(str(path))

    def _on_progress(self, entry_id: str, fraction: float, message: str) -> None:
        if entry_id in lib.BY_ID:
            self._show(lib.BY_ID[entry_id], f"{message} ({fraction * 100:.0f}%)", theme.ACCENT)

    def _on_finished(self, entry_id: str, ok: bool, message: str) -> None:
        self._busy = ""
        entry = lib.BY_ID[entry_id]
        if ok:
            found = getattr(self, "_found", None)
            if found is None:
                prefs = self._prefs()
                found = vst.scan(prefs.vst_folders, deep=True, files=prefs.vst_files)
            self._names = [p.name for p in found]
            self._record_instruments(found)
            self.status.setText(f"{entry.name}: {message}.")
        else:
            self._failed[entry_id] = message
            self.status.setText(f"{entry.name} was not installed: {message}")
        self._show(entry)
        self._next()

    def _record_instruments(self, found=None) -> None:
        prefs = self._prefs()
        if found is None:
            found = vst.scan(prefs.vst_folders, deep=True, files=prefs.vst_files)
        new ={p.path for p in found if (lib.known(p.path) or {}).get("instrument")}
        if not new <= set(prefs.vst_instruments):
            prefs.vst_instruments = sorted(set(prefs.vst_instruments) | new)
            prefs.save()

    def wait(self, timeout: float = 60.0) -> None:
        """Tests: until the queue is empty (pumping Qt events so the rows update)."""
        import time

        from PySide6.QtWidgets import QApplication

        end = time.monotonic() + timeout
        while (self._busy or self._queue) and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.01)
        QApplication.processEvents()
