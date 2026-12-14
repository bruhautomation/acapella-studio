"""A take just recorded: a small notice instead of a question.

Asking "Keep this take?" in a dialog after every take stopped the session dead
-- one more click before you could listen, or go again. The take is simply kept
now, and this notice floats over the bottom of the window for a few seconds with
Discard and Discard & go again; Ctrl+Backspace (Transport > Discard last take)
does the same afterwards.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget


class TakeToast(QFrame):
    """Floating, non-modal: "Alto Take 3 kept · Discard · Go again"."""

    discardRequested = Signal()
    againRequested = Signal()
    settingsRequested = Signal()

    SHOW_MS = 9000

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("takeToast")
        self.setStyleSheet(
            "#takeToast{background:#1d222c;border:1px solid #3a4150;border-radius:10px;}"
            "#takeToast QLabel{color:#e8ebf1;font-weight:600;}")
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 8, 10, 8)
        row.setSpacing(10)
        self.label = QLabel("")
        self.label.setToolTip("The take you just recorded is kept and playing")
        row.addWidget(self.label)
        self.discard = QPushButton("Discard")
        self.discard.setToolTip("Throw this take away and put back what was there (Ctrl+Backspace)")
        self.discard.clicked.connect(self._discard)
        row.addWidget(self.discard)
        self.again = QPushButton("Discard && go again")
        self.again.setToolTip("Throw this take away and record the same spot again")
        self.again.clicked.connect(self._again)
        row.addWidget(self.again)
        self.settings = QPushButton("Audio settings…")
        self.settings.setToolTip("Pick your microphone or audio interface, and check its level")
        self.settings.clicked.connect(lambda: (self.hide(), self.settingsRequested.emit()))
        self.settings.hide()
        row.addWidget(self.settings)
        self._timer = QTimer(self, singleShot=True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_take(self, text: str, silent: bool = False) -> None:
        """``silent``: the take is near-silence -- muted mic, wrong input -- so say so, with the fix."""
        self.label.setText("That take was silent — check your mic" if silent else text)
        self.label.setStyleSheet("color:#ff8a80;" if silent else "")
        self.settings.setVisible(silent)
        self.adjustSize()
        self.place()
        self.show()
        self.raise_()
        self._timer.start(self.SHOW_MS)

    def place(self) -> None:
        host = self.parentWidget()
        if host is None:
            return
        self.move(max(0, (host.width() - self.width()) // 2), max(0, host.height() - self.height() - 48))

    def _discard(self) -> None:
        self.hide()
        self.discardRequested.emit()

    def _again(self) -> None:
        self.hide()
        self.againRequested.emit()
