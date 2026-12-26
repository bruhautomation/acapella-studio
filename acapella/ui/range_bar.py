"""The small bar beside a stretch of the song you dragged out: record just that, loop it, or let it go.

Dragging along the ruler (or across empty space in the tracks) chooses a stretch. On its own that would
leave the next step to be guessed at, so the things a stretch is for are offered right where it starts.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QWidget

from . import theme
from .icons import icon


class RangeBar(QFrame):
    recordRequested = Signal()
    loopRequested = Signal()
    cleared = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("rangeBar")
        self.setStyleSheet(f"#rangeBar{{background:{theme.BG_RAISED};border:1px solid {theme.LINE};"
                           f"border-radius:{theme.RADIUS_PANEL}px;}}")
        row = QHBoxLayout(self)
        row.setContentsMargins(theme.SPACE_S, theme.SPACE_XS, theme.SPACE_XS, theme.SPACE_XS)
        row.setSpacing(theme.SPACE_XS + 2)
        self.label = QLabel("")
        self.label.setProperty("role", "dim")
        self.label.setToolTip("The stretch of the song you chose. Drag along the bar numbers for another one, "
                              "or click them to let it go")
        row.addWidget(self.label)
        self.record = self._button("Record this part", "record", theme.RECORD,
                                   "Punch in: counts you in, records only this part, then stops by itself   (Shift+R)")
        self.record.clicked.connect(self.recordRequested.emit)
        row.addWidget(self.record)
        self.loop = self._button("Loop this part", "loop", theme.TEXT_DIM,
                                 "Play this part over and over. Record while it loops and each pass is a take"
                                 "   (Ctrl+Shift+L)")
        self.loop.clicked.connect(self.loopRequested.emit)
        row.addWidget(self.loop)
        close = QToolButton()
        close.setIcon(icon("close", theme.TEXT_DIM))
        close.setIconSize(QSize(12, 12))
        close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close.setToolTip("Let the chosen part go   (Esc)")
        close.setAccessibleName("Clear the chosen part")
        close.clicked.connect(self.cleared.emit)
        row.addWidget(close)
        self.hide()

    @staticmethod
    def _button(text: str, glyph: str, colour: str, tip: str) -> QPushButton:
        button = QPushButton(text)
        button.setProperty("role", "compact")
        button.setFixedHeight(theme.HEIGHT_S)
        button.setIcon(icon(glyph, colour))
        button.setIconSize(QSize(12, 12))
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # Space goes on playing the song
        button.setToolTip(tip)
        return button


def describe(tempo_map, start: float, end: float) -> str:
    """"Bars 5–8" for whole bars, "Bar 5", or from one bar.beat to another."""
    bar_a, beat_a = tempo_map.beat_to_bar(start)[:2]
    bar_b, beat_b = tempo_map.beat_to_bar(end)[:2]
    if abs(beat_a) < 1e-6 and abs(beat_b) < 1e-6 and bar_b > bar_a:
        return f"Bar {bar_a + 1}" if bar_b == bar_a + 1 else f"Bars {bar_a + 1}–{bar_b}"
    short = lambda beat: tempo_map.format_position(beat).rsplit(".", 1)[0]  # noqa: E731
    return f"{short(start)} to {short(end)}"
