"""A take just recorded: a notice instead of a question, but one you cannot miss.

Asking "Keep this take?" in a dialog after every take stopped the session dead
-- one more click before you could listen, or go again. The take is simply kept
now, and this card floats over the lower middle of the window with three big
buttons: Keep, Discard and Go again. It stays up while the mouse is over it and
a bar along its bottom shows how long it has left. Ctrl+Backspace (Transport >
Discard last take) discards afterwards. (No bare-key shortcuts on the card:
Return, Esc and R already mean Stop, Stop practice and Record.)
"""
from __future__ import annotations

from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from . import theme


def _button_style(bg: str, hover: str, fg: str = "#ffffff") -> str:
    return (
        f"QPushButton{{background:{bg};color:{fg};border:none;border-radius:10px;"
        "font-size:16px;font-weight:700;padding:12px 26px;min-width:120px;}"
        f"QPushButton:hover{{background:{hover};}}"
        f"QPushButton:pressed{{background:{bg};padding-top:13px;}}"
    )


class TakeToast(QFrame):
    """Floating, non-modal card: "Alto Take 3 kept" with Keep / Discard / Go again."""

    keepRequested = Signal()
    discardRequested = Signal()
    againRequested = Signal()
    settingsRequested = Signal()

    SHOW_MS = 15000

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("takeToast")
        self.setStyleSheet(
            f"#takeToast{{background:{theme.BG_RAISED};border:2px solid {theme.ACCENT};border-radius:16px;}}"
            "#takeToast QLabel#takeTitle{color:#ffffff;font-size:20px;font-weight:700;}"
            f"#takeToast QLabel#takeHint{{color:{theme.TEXT_DIM};font-size:12px;}}"
            f"#takeToast QProgressBar{{background:{theme.LINE_SOFT};border:none;border-radius:2px;}}"
            f"#takeToast QProgressBar::chunk{{background:{theme.ACCENT};border-radius:2px;}}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 18, 24, 14)
        outer.setSpacing(12)

        self.label = QLabel("")
        self.label.setObjectName("takeTitle")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setToolTip("The take you just recorded is kept and playing")
        outer.addWidget(self.label)

        row = QHBoxLayout()
        row.setSpacing(14)
        self.keep = QPushButton("✓  Keep")
        self.keep.setStyleSheet(_button_style("#1f9d6b", "#26b67c"))
        self.keep.setToolTip("Keep this take as it is")
        self.keep.clicked.connect(self._keep)
        row.addWidget(self.keep)
        self.discard = QPushButton("✕  Discard")
        self.discard.setStyleSheet(_button_style("#c8323f", theme.RECORD))
        self.discard.setToolTip("Throw this take away and put back what was there (Ctrl+Backspace later)")
        self.discard.clicked.connect(self._discard)
        row.addWidget(self.discard)
        self.again = QPushButton("⟳  Go again")
        self.again.setStyleSheet(_button_style(theme.ACCENT, "#9d76ff"))
        self.again.setToolTip("Throw this take away and record the same spot again")
        self.again.clicked.connect(self._again)
        row.addWidget(self.again)
        self.settings = QPushButton("Audio settings…")
        self.settings.setStyleSheet(_button_style(theme.BG_HOVER, theme.LINE))
        self.settings.setToolTip("Pick your microphone or audio interface, and check its level")
        self.settings.clicked.connect(lambda: (self.hide(), self.settingsRequested.emit()))
        self.settings.hide()
        row.addWidget(self.settings)
        outer.addLayout(row)

        self.hint = QLabel("Kept unless you choose  ·  Ctrl+Backspace discards it later")
        self.hint.setObjectName("takeHint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self.hint)

        self.countdown = QProgressBar()
        self.countdown.setTextVisible(False)
        self.countdown.setFixedHeight(4)
        self.countdown.setRange(0, 1000)
        outer.addWidget(self.countdown)

        self._clock = QElapsedTimer()
        self._left_ms = self.SHOW_MS
        self._tick = QTimer(self)
        self._tick.setInterval(50)
        self._tick.timeout.connect(self._step)
        self.hide()

    # -- showing -------------------------------------------------------------
    def show_take(self, text: str, silent: bool = False) -> None:
        """``silent``: the take is near-silence -- muted mic, wrong input -- so say so, with the fix."""
        self.label.setText("That take was silent — check your mic" if silent else text)
        self.label.setStyleSheet("color:#ff8a80;" if silent else "")
        self.settings.setVisible(silent)
        self.adjustSize()
        self.place()
        self.show()
        self.raise_()
        self._left_ms = self.SHOW_MS
        self.countdown.setValue(1000)
        self._clock.start()
        self._tick.start()

    def place(self) -> None:
        host = self.parentWidget()
        if host is None:
            return
        # Lower middle of the window, clear of the bottom editors' edge.
        y = int(host.height() * 0.62) - self.height() // 2
        y = min(y, host.height() - self.height() - 64)
        self.move(max(0, (host.width() - self.width()) // 2), max(0, y))

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().hideEvent(event)
        self._tick.stop()

    def _step(self) -> None:
        """Count down, but not while the mouse is over the card (you are about to choose)."""
        elapsed = self._clock.restart()
        if not self.underMouse():
            self._left_ms -= elapsed
        if self._left_ms <= 0:
            self.hide()
            return
        self.countdown.setValue(int(1000 * self._left_ms / self.SHOW_MS))

    # -- choices -------------------------------------------------------------
    def _keep(self) -> None:
        if not self.isVisible():
            return
        self.hide()
        self.keepRequested.emit()

    def _discard(self) -> None:
        if not self.isVisible():
            return
        self.hide()
        self.discardRequested.emit()

    def _again(self) -> None:
        if not self.isVisible():
            return
        self.hide()
        self.againRequested.emit()
