"""The piano keys down the left of the Notes and Pitch editors, and the pitch range they share.

* :class:`KeyboardStrip` -- the Notes roll's keys (moved here from notes.py, the
  same widget): integer pixel rows read off the canvas on every use.
* :class:`PianoKeys` -- the same keyboard for a zoomable axis (the Pitch
  editor's plot): it is handed pitch -> y and y -> pitch, fractional semitones,
  pitch rising upwards. Same look; a click plays the key; the selected notes'
  pitches are lit.
* :class:`PitchView` -- the pitch range in view, one per window. Whichever
  editor was scrolled or zoomed last publishes (centre pitch, row height), and
  the other follows, so switching between Notes and Pitch keeps the same notes
  in view.
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme

ROW_HEIGHT = 13
KEY_WIDTH = 46
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BLACK_KEYS = {1, 3, 6, 8, 10}


def note_name(pitch: float) -> str:
    value = int(round(pitch))
    return f"{NOTE_NAMES[value % 12]}{value // 12 - 1}"


class PitchView(QObject):
    """The pitch range in view, shared by a window's Notes and Pitch editors.

    ``changed(centre, row_height, source)``: the pitch at the middle of the view,
    how tall one semitone is drawn (px), and who moved it -- so an editor can
    ignore its own publication.
    """

    changed = Signal(float, float, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.centre = 60.0
        self.row_height = float(ROW_HEIGHT)
        self.known = False
        self.source = None

    def publish(self, centre: float, row_height: float, source=None) -> None:
        centre, row_height = float(centre), float(row_height)
        if self.known and abs(centre - self.centre) < 0.01 and abs(row_height - self.row_height) < 0.01:
            return
        self.centre, self.row_height, self.known, self.source = centre, row_height, True, source
        self.changed.emit(centre, row_height, source)


def _paint_keys(widget: QWidget, rows, lit: set[int]) -> None:
    """Rows as (pitch, top y, height), any order: an ivory column, hairlines, black keys on top."""
    painter = QPainter(widget)
    painter.fillRect(widget.rect(), theme.c(theme.BG_DEEP))
    painter.setFont(QFont("Segoe UI", 7))
    ivory, hairline, ebony = theme.c("#cfd6e2"), theme.c("#8f98ac"), theme.c("#1a1e27")
    if rows:
        top = min(y for _p, y, _h in rows)
        bottom = max(y + h for _p, y, h in rows)
        painter.fillRect(QRectF(0, top, KEY_WIDTH - 1, bottom - top), ivory)
    accent = theme.c(theme.ACCENT)
    for pitch, y, h in rows:
        if pitch in lit and pitch % 12 not in BLACK_KEYS:
            painter.fillRect(QRectF(0, y, KEY_WIDTH - 1, h), accent.lighter(135))
        if pitch % 12 in (0, 5):                  # C and F: where two white keys meet below
            painter.setPen(QPen(hairline, 1))
            painter.drawLine(0, int(y + h - 1), KEY_WIDTH - 2, int(y + h - 1))
        elif pitch % 12 not in BLACK_KEYS:
            painter.setPen(QPen(theme.c("#b3bccb"), 1))
            painter.drawLine(int(KEY_WIDTH * 0.62), int(y + h - 1), KEY_WIDTH - 2, int(y + h - 1))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    for pitch, y, h in rows:
        if pitch % 12 in BLACK_KEYS:
            painter.setBrush(accent if pitch in lit else ebony)
            painter.drawRoundedRect(QRectF(-3, y + 1, KEY_WIDTH * 0.62 + 3, max(1.0, h - 2)), 2.0, 2.0)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    for pitch, y, h in rows:
        if pitch % 12 == 0 and h >= 6:
            painter.setPen(theme.c("#4a5266"))
            painter.drawText(QRect(0, int(y), KEY_WIDTH - 5, max(1, int(h))),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, note_name(pitch))
    painter.setPen(QPen(theme.c(theme.LINE), 1))
    painter.drawLine(KEY_WIDTH - 1, 0, KEY_WIDTH - 1, widget.height())
    painter.end()


class KeyboardStrip(QWidget):
    """The piano keys down the left edge of the Notes roll.

    It draws the canvas's own rows, so it *asks* for them on every use rather
    than keeping a copy. The canvas grows its rows to fit the window and
    re-frames them whenever the part changes, and a cached copy drifted the
    moment either happened: the keys then labelled rows up to an octave out and
    clicking one auditioned a pitch nowhere near the row it was drawn beside.
    """

    pitchPressed = Signal(int)

    def __init__(self, rows=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        #: Where the rows come from: () -> (lowest, highest, row height).
        self._rows = rows if rows is not None else (lambda: (48, 84, ROW_HEIGHT))
        self.offset = 0
        self.lit: set[int] = set()
        self.setFixedWidth(KEY_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setToolTip("Piano keys: click one to hear that pitch. Each C is labelled.")

    @property
    def lowest(self) -> int:
        return int(self._rows()[0])

    @property
    def highest(self) -> int:
        return int(self._rows()[1])

    @property
    def row_h(self) -> int:
        return max(1, int(self._rows()[2]))

    def y_of(self, pitch: int) -> int:
        return (self.highest - pitch) * self.row_h - self.offset

    def pitch_at(self, y: int) -> int:
        return self.highest - int((y + self.offset) // self.row_h)

    def paintEvent(self, _event) -> None:
        row_h = self.row_h
        rows = [(p, self.y_of(p), row_h) for p in range(self.lowest, self.highest + 1)]
        rows = [(p, y, h) for p, y, h in rows if -row_h <= y <= self.height()]
        _paint_keys(self, rows, self.lit)

    def mousePressEvent(self, event) -> None:
        # The strip is taller than its keys whenever the rows do not fill it,
        # and a click in that blank space is not a pitch.
        pitch = self.pitch_at(int(event.position().y()))
        if self.lowest <= pitch <= self.highest:
            self.pitchPressed.emit(pitch)


class PianoKeys(QWidget):
    """Piano keys for a zoomable pitch axis, given as two functions (the Pitch editor)."""

    pitchPressed = Signal(int)

    def __init__(self, y_of: Callable[[float], float], pitch_at: Callable[[float], float],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._y_of = y_of
        self._pitch_at = pitch_at
        #: Pitches drawn lit (the selected notes).
        self.lit: set[int] = set()
        self.setFixedWidth(KEY_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setToolTip("Piano keys: click one to hear that pitch. Every C is labelled; "
                        "a lit key is the pitch of the selected note.")

    def visible_pitches(self) -> range:
        a, b = self._pitch_at(0.0), self._pitch_at(float(self.height()))
        lo, hi = int(min(a, b)) - 1, int(max(a, b)) + 2
        return range(max(0, lo), min(128, hi))

    def paintEvent(self, _event) -> None:
        rows = []
        for p in self.visible_pitches():
            top, bottom = self._y_of(p + 0.5), self._y_of(p - 0.5)
            rows.append((p, min(top, bottom), abs(bottom - top)))
        _paint_keys(self, rows, self.lit)

    def mousePressEvent(self, event) -> None:
        pitch = int(round(self._pitch_at(float(event.position().y()))))
        if 0 <= pitch < 128:
            self.pitchPressed.emit(pitch)
