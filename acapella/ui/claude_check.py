"""AI > Check notes against the sheet music: Claude reads the PDF and the parts as read, and lists
every difference; tick the corrections to make (pitches and lyrics), one undo step."""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import claude_tasks as CT
from . import theme


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class ClaudeCheckDialog(QDialog):
    def __init__(self, studio, parent: QWidget | None = None, pdf: str = "") -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Check the notes with Claude")
        self.setMinimumSize(760, 520)
        self.fixed = 0
        self._cancel = threading.Event()
        self._running = False
        self._diffs: list[dict] = []
        self._signals = _Signals()
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)

        root = QVBoxLayout(self)
        intro = QLabel("Claude reads the sheet music and every part as the app read it, bar by bar, and lists "
                       "anything that differs. It is reliable on lyrics and words, and its corrections to those "
                       "come ticked. It is not reliable at reading notes off the staff, so pitch and rhythm "
                       "notes are left unticked: check those against the page. (A PDF saved from music "
                       "software is usually read exactly by the app; this check helps most with scans.) Nothing "
                       "changes until you press Apply.")
        intro.setWordWrap(True)
        root.addWidget(intro)
        row = QHBoxLayout()
        source = pdf or self._known_pdf()
        self.pdf = QLineEdit(source)
        self.pdf.setPlaceholderText("The sheet music PDF this song came from")
        browse = QPushButton("Browse...")
        browse.setToolTip('Choose the sheet-music PDF to check')
        browse.clicked.connect(self._browse)
        self.run = QPushButton("Check")
        self.run.setToolTip('Ask Claude to read the PDF and compare it with what Acapella Studio imported')
        self.run.clicked.connect(self._start)
        row.addWidget(self.pdf, 1)
        row.addWidget(browse)
        row.addWidget(self.run)
        root.addLayout(row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        root.addWidget(self.progress)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Fix", "Part", "Bar", "Beat", "What", "Read as", "Page shows"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.hide()
        root.addWidget(self.table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setToolTip('Close this window')
        self.apply = buttons.addButton("Apply ticked corrections", QDialogButtonBox.ButtonRole.ActionRole)
        self.apply.setToolTip("Change the imported song to match the corrections you ticked in the list")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(self._apply)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        if not getattr(studio.prefs, "claude_enabled", False):
            self._problem("Claude is off: turn it on in AI > Claude settings first.")
        elif not any(p.notes for p in studio.project.score.parts):
            self._problem("This song has no written parts to check.")

    def _known_pdf(self) -> str:
        src = getattr(self.studio.project.score, "source_file", "") or ""
        return src if src.lower().endswith(".pdf") and Path(src).exists() else ""

    def _problem(self, text: str) -> None:
        self.summary.setText(text)
        self.summary.setStyleSheet(f"color:{theme.RECORD};")
        self.run.setEnabled(False)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "The sheet music", self.pdf.text(), "PDF (*.pdf)")
        if path:
            self.pdf.setText(path)

    def _start(self) -> None:
        pdf = Path(self.pdf.text().strip())
        if not pdf.is_file():
            self.summary.setText("Choose the PDF this song came from.")
            return
        self._running = True
        self._cancel = threading.Event()
        self.run.setEnabled(False)
        self.progress.show()
        self.summary.setStyleSheet("")
        self.summary.setText("Claude is reading the score and comparing every part...")
        project, prefs, cancel, signals = self.studio.project, self.studio.prefs, self._cancel, self._signals

        def work():
            try:
                signals.done.emit(CT.audit_transcription(project, pdf, prefs, cancel))
            except Exception as exc:  # noqa: BLE001 - said in the window
                signals.failed.emit(str(exc))

        threading.Thread(target=work, daemon=True, name="claude-check").start()

    def _on_done(self, data: dict) -> None:
        self._running = False
        self.progress.hide()
        self.run.setEnabled(True)
        self._diffs = [d for d in data.get("differences", []) if isinstance(d, dict)]
        n = len(self._diffs)
        self.summary.setText((data.get("summary") or "") + (f"\n{n} difference{'s' if n != 1 else ''} found."
                                                            if n else "\nNo differences found."))
        self.table.setRowCount(n)
        any_fix = False
        for r, d in enumerate(self._diffs):
            tick = QCheckBox()
            can = CT.fixable(self.studio.project, d)
            tick.setEnabled(can)
            # Measured on a score whose right answer is known: Claude found a wrong lyric every time, but
            # missed a planted wrong pitch and "found" pitch errors that were not there (often a tenor an
            # octave off). So only lyric corrections it confirmed on a second look come ticked.
            trusted = d.get("kind") == "lyric" and d.get("verified", True)
            tick.setChecked(can and trusted)
            tick.setToolTip(("Make this correction" if trusted else
                             "Claude often misreads notes on the staff: check the page before ticking this")
                            if can else "Not one the app can make by itself: fix it in the Notes tab")
            any_fix = any_fix or can
            self.table.setCellWidget(r, 0, tick)
            for c, key in enumerate(("part", "bar", "beat", "kind", "found", "should_be"), start=1):
                item = QTableWidgetItem(str(d.get(key, "")))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if d.get("confidence") == "low":
                    item.setForeground(theme.c(theme.TEXT_DIM))
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.setVisible(n > 0)
        self.apply.setEnabled(any_fix)

    def _on_failed(self, message: str) -> None:
        self._running = False
        self.progress.hide()
        self.run.setEnabled(True)
        self.summary.setText(f"Could not check: {message}")
        self.summary.setStyleSheet(f"color:{theme.RECORD};")

    def _apply(self) -> None:
        chosen = [d for r, d in enumerate(self._diffs)
                  if isinstance(self.table.cellWidget(r, 0), QCheckBox) and self.table.cellWidget(r, 0).isChecked()]
        self.fixed += CT.apply_fixes(self.studio, chosen)
        self.summary.setText(f"{self.fixed} correction(s) made: Ctrl+Z takes them back. Check again to confirm.")
        self.apply.setEnabled(False)

    def reject(self) -> None:
        if self._running:
            self._cancel.set()
            self._running = False
        super().reject()
