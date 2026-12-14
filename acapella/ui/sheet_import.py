"""File > Import sheet music: a PDF (read from its engraved vector music; scans by optical recognition),
an image, or MusicXML -> parts.mid,
which then goes through the ordinary MIDI import screen."""
from __future__ import annotations

import glob
import json
import re
import shutil
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.from_recording import audiveris_installed, run_sheet, sheet_problem
from ..core.prefs import imports_dir
from . import theme
from .ai_engine_locate import show_problem

SCORE_FILTER = "Sheet music (*.pdf *.mxl *.musicxml *.xml *.png *.jpg *.jpeg *.tif *.tiff)"


def _source_of(folder: Path) -> str:
    """The sheet music an earlier import in this folder was read from ("" if unknown)."""
    try:
        return str(json.loads((folder / "result.json").read_text(encoding="utf-8")).get("source", ""))
    except (OSError, ValueError, AttributeError):
        return ""


def _same_file(a: str, b: Path) -> bool:
    try:
        return bool(a) and Path(a).resolve() == b.resolve()
    except OSError:
        return False


def import_folder(src: Path, root: Path | None = None) -> Path:
    """Where an import of ``src`` is written: one folder per source file, reused when the same file is
    imported again (its old result is cleared first), and older copies of that file's runs removed.
    Different files with the same name ("musescore.pdf" from two folders) get "name (2)", "name (3)"..."""
    root = Path(root) if root is not None else imports_dir()
    src = Path(src)
    candidates = [root / src.stem] + sorted(
        (p for p in root.glob(f"{glob.escape(src.stem)} (*)") if p.is_dir()),
        key=lambda p: int(re.search(r"\((\d+)\)$", p.name).group(1)) if re.search(r"\((\d+)\)$", p.name) else 0)
    mine = [p for p in candidates if p.is_dir() and _same_file(_source_of(p), src)]
    if mine:
        out = mine[-1]                                   # the latest run of this file
        for old in mine[:-1]:
            shutil.rmtree(old, ignore_errors=True)
        for name in ("result.json", "parts.mid"):
            (out / name).unlink(missing_ok=True)         # never read an old result if this run fails
        return out
    out, n = root / src.stem, 2
    while out.exists():
        out = root / f"{src.stem} ({n})"
        n += 1
    return out


class _Signals(QObject):
    progress = Signal(float, str)
    done = Signal(object)
    failed = Signal(str)


class SheetImportDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, score: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle("Import sheet music")
        self.setMinimumWidth(600)
        self.midi_path: Path | None = None
        self.warnings = ""
        self.bar_one_beat = 0.0
        self.source = ""
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._cancel = threading.Event()
        self._running = False

        root = QVBoxLayout(self)
        from .ai_notes import badge_row

        root.addLayout(badge_row("sheet", self))
        intro = QLabel(
            "Each staff becomes a part, with its notes and lyrics; repeats are written out as sung. You "
            "check the parts on the next screen.\n\n"
            "•  PDF saved from music software (MuseScore and others): read note for note in seconds. "
            "Check the first bars if it came from Sibelius, Finale or Dorico (not yet tested).\n"
            "•  Scan or photo of printed music: takes a few minutes; check it against the page.\n"
            "•  MusicXML (.mxl / .musicxml): exact."
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        row = QHBoxLayout()
        self.score = QLineEdit(score)
        browse = QPushButton("Browse...")
        browse.setToolTip('Choose the sheet music file (PDF or image) to import')
        browse.clicked.connect(self._browse)
        row.addWidget(self.score, 1)
        row.addWidget(browse)
        root.addLayout(row)

        self.progress = QProgressBar()
        self.progress.hide()      # shown once the job starts: an empty bar before it looked broken
        self.progress.setRange(0, 100)
        root.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        self.cancel_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        self.run = buttons.addButton("Convert", QDialogButtonBox.ButtonRole.AcceptRole)
        self.run.setToolTip("Read the sheet music and turn it into a song with a track per part")
        self.run.clicked.connect(self._start)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        problem = sheet_problem()
        if problem:
            self._fail_static(problem)
        elif not audiveris_installed():
            self.status.setText("Scans and photos need Audiveris in ai\\vendor\\audiveris; PDFs exported from "
                                "notation software and MusicXML files work without it.")

    def _fail_static(self, message: str) -> None:
        show_problem(self.status, message, self._engine_found)
        self.status.setStyleSheet(f"color:{theme.RECORD};")
        self.run.setEnabled(False)

    def _engine_found(self) -> None:
        problem = sheet_problem()
        if problem:
            self._fail_static(problem)
            return
        self.status.setStyleSheet("")
        self.run.setEnabled(True)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose sheet music", self.score.text(), SCORE_FILTER)
        if path:
            self.score.setText(path)

    def _start(self) -> None:
        if self._running:
            return
        src = Path(self.score.text().strip())
        if not src.is_file():
            QMessageBox.warning(self, "No file", "Choose the sheet music to convert first.")
            return
        self.source = str(src)
        out = import_folder(src)
        # A fresh Event every run: one left set by Stop made every later run stop at once.
        self._cancel = threading.Event()
        signals, cancel = self._signals, self._cancel

        def work() -> None:
            try:
                signals.done.emit(run_sheet(src, out, lambda f, m: signals.progress.emit(float(f), str(m)), cancel))
            except Exception as exc:  # noqa: BLE001
                signals.failed.emit(str(exc))

        self._running = True
        self.progress.show()
        self.run.setEnabled(False)
        self.score.setEnabled(False)
        self.cancel_button.setText("Stop")
        self.status.setStyleSheet("")
        self.status.setText("Starting...")
        threading.Thread(target=work, daemon=True, name="import-sheet").start()

    def _on_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(int(fraction * 100))
        self.status.setText(message)

    def _on_done(self, run) -> None:
        self._running = False
        self.midi_path = run.out_dir / run.result["midi"]
        self.warnings = " ".join(run.result.get("warnings", []))
        self.bar_one_beat = float(run.result.get("bar_one_beat", 0.0) or 0.0)
        self.accept()

    def _on_failed(self, message: str) -> None:
        self._running = False
        self.run.setEnabled(True)
        self.score.setEnabled(True)
        self.cancel_button.setText("Cancel")
        self.progress.setValue(0)
        self.progress.hide()
        self.status.setText("Stopped." if message == "Cancelled" else f"Could not convert: {message}")
        self.status.setStyleSheet(f"color:{theme.RECORD};")

    def reject(self) -> None:
        if self._running:
            self._cancel.set()
            self.status.setText("Stopping...")
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._running:
            self._cancel.set()
            event.ignore()
            return
        super().closeEvent(event)
