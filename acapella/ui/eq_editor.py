"""The EQ curve, drawn and dragged.

Sliders are the wrong instrument for an EQ. What you want to say is "less
around here, more up there", and the way to say it is to point at the spectrum.
So this draws the response and lets you grab it:

* drag a **handle** to move that band -- sideways for frequency, up and down
  for gain;
* drag across **empty space** to sweep out a region, and the band that lands
  there is centred on it with a Q matching how wide you made it;
* the **wheel** over a handle narrows or widens it;
* **right-click** a handle to switch that band off.

The curve comes from :func:`acapella.fx.eq.response_db`, which reads the same
coefficients the audio goes through -- the display is not an approximation of
the filters, it *is* them.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..core.model import FxSlot
from ..fx import eq
from . import theme

#: The window on the spectrum. Below 20 Hz and above 20 kHz there is nothing to
#: decide about a voice.
FREQ_LOW, FREQ_HIGH = 20.0, 20000.0
#: Vertical range, in dB. Wider than the band limit so a maxed band still has
#: air above it and does not look clipped.
DB_RANGE = 18.0

#: Grab radius for a handle, in pixels.
GRAB = 11
#: A drag shorter than this is a click, not a region sweep.
SWEEP_MIN = 12

#: Frequencies to label along the bottom.
TICKS = (50, 100, 200, 500, 1000, 2000, 5000, 10000)


def _tick_label(freq: int) -> str:
    return f"{freq // 1000}k" if freq >= 1000 else str(freq)


class EqEditor(QWidget):
    """A draggable response curve for one EQ slot."""

    #: Emitted just before the slot is changed, so the change can be undone.
    aboutToChange = Signal()
    changed = Signal()

    def __init__(self, slot: FxSlot, sample_rate: int = 48000,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.slot = slot
        # The response is warped by the sample rate near the top of the range,
        # so the curve is drawn at the rate the song actually runs at. Drawing
        # everything at 48 kHz would quietly disagree with what is heard.
        self.sample_rate = int(sample_rate)
        self.selected = -1

        self._drag_band = -1
        self._sweep_from: QPoint | None = None
        self._sweep_to: QPoint | None = None

        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setToolTip(
            "Drag a handle to move a band · drag across the display to sweep out "
            "a region · wheel to narrow or widen · right-click a handle to "
            "switch it off"
        )

    # ------------------------------------------------------------------
    # Frequency and level to pixels
    # ------------------------------------------------------------------
    def rebind(self, slot: FxSlot) -> None:
        """Point at the slot of the same id in a freshly restored project.

        An undo replaces every model object, so a widget that kept the old
        FxSlot would be editing something the project no longer holds. The
        curve is painted straight from ``slot.params``, so re-pointing and
        repainting is the whole of it.
        """
        self.slot = slot
        self.update()

    def x_of(self, freq: float) -> float:
        """Log frequency: an octave is the same width wherever it sits."""
        span = np.log10(FREQ_HIGH / FREQ_LOW)
        return float(np.log10(max(freq, 1e-6) / FREQ_LOW) / span * self.width())

    def freq_at(self, x: float) -> float:
        span = np.log10(FREQ_HIGH / FREQ_LOW)
        ratio = float(np.clip(x / max(1, self.width()), 0.0, 1.0))
        return float(FREQ_LOW * (10.0 ** (ratio * span)))

    def y_of(self, db: float) -> float:
        middle = self.height() / 2.0
        return float(middle - (db / DB_RANGE) * middle)

    def db_at(self, y: float) -> float:
        middle = max(1.0, self.height() / 2.0)
        return float((middle - y) / middle * DB_RANGE)

    # ------------------------------------------------------------------
    def bands(self) -> list[eq.Band]:
        return eq.bands_from(self.slot.params)

    def _handle_at(self, point: QPoint) -> int:
        """Which band's handle is under the cursor, or -1."""
        best, best_distance = -1, float(GRAB)
        for index, band in enumerate(self.bands()):
            if band.kind == eq.OFF:
                continue
            dx = self.x_of(band.freq) - point.x()
            dy = self.y_of(self._handle_db(band)) - point.y()
            distance = float(np.hypot(dx, dy))
            if distance <= best_distance:
                best, best_distance = index, distance
        return best

    @staticmethod
    def _handle_db(band: eq.Band) -> float:
        """Where a band's handle sits vertically.

        A pass filter has no gain, so its handle rides the centre line rather
        than pretending a value it does not have.
        """
        return band.gain_db if band.kind in eq.GAIN_TYPES else 0.0

    def _set(self, index: int, field: str, value) -> None:
        self.slot.params[eq.key_for(index, field)] = value

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), theme.c(theme.BG_DEEP))

        self._paint_grid(painter)
        if self._sweep_from is not None and self._sweep_to is not None:
            self._paint_sweep(painter)
        self._paint_curve(painter)
        self._paint_handles(painter)
        painter.end()

    def _paint_grid(self, painter: QPainter) -> None:
        painter.setFont(QFont("Segoe UI", 7))
        for freq in TICKS:
            x = int(self.x_of(freq))
            painter.setPen(QPen(theme.c(theme.GRID), 1))
            painter.drawLine(x, 0, x, self.height())
            painter.setPen(theme.c(theme.TEXT_FAINT))
            painter.drawText(x + 3, self.height() - 3, _tick_label(freq))

        for db in (-12, -6, 6, 12):
            y = int(self.y_of(db))
            painter.setPen(QPen(theme.c(theme.GRID), 1))
            painter.drawLine(0, y, self.width(), y)
            painter.setPen(theme.c(theme.TEXT_FAINT))
            painter.drawText(3, y - 2, f"{db:+d}")

        painter.setPen(QPen(theme.c(theme.LINE), 1))
        middle = int(self.y_of(0.0))
        painter.drawLine(0, middle, self.width(), middle)

    def _paint_curve(self, painter: QPainter) -> None:
        width = max(2, self.width())
        freqs = np.geomspace(FREQ_LOW, FREQ_HIGH, width)
        curve = eq.response_db(self.slot.params, freqs, self.sample_rate)

        path = QPainterPath()
        path.moveTo(0.0, self.y_of(float(curve[0])))
        for x in range(1, width):
            path.lineTo(float(x), self.y_of(float(curve[x])))

        # A soft fill back to the centre line, so a boost reads as "more" at a
        # glance without having to follow the line.
        under = QPainterPath(path)
        under.lineTo(float(width - 1), self.y_of(0.0))
        under.lineTo(0.0, self.y_of(0.0))
        under.closeSubpath()
        tint = QColor(theme.ACCENT)
        tint.setAlpha(38)
        painter.fillPath(under, tint)

        painter.setPen(QPen(theme.c(theme.ACCENT), 2))
        painter.drawPath(path)

    def _paint_handles(self, painter: QPainter) -> None:
        painter.setFont(QFont("Segoe UI", 7))
        for index, band in enumerate(self.bands()):
            if band.kind == eq.OFF:
                continue
            x = self.x_of(band.freq)
            y = self.y_of(self._handle_db(band))
            chosen = index == self.selected
            radius = 7 if chosen else 5

            colour = QColor(theme.PLAYHEAD if chosen else theme.PLAY)
            painter.setPen(QPen(colour, 2))
            fill = QColor(colour)
            fill.setAlpha(90 if chosen else 55)
            painter.setBrush(fill)
            painter.drawEllipse(QPoint(int(x), int(y)), radius, radius)

            if chosen:
                painter.setPen(theme.c(theme.TEXT_DIM))
                painter.drawText(
                    int(x) + 10, int(y) - 6,
                    f"{band.kind}  {band.freq:.0f} Hz  "
                    f"{band.gain_db:+.1f} dB  Q {band.q:.2f}",
                )

    def _paint_sweep(self, painter: QPainter) -> None:
        left = min(self._sweep_from.x(), self._sweep_to.x())
        right = max(self._sweep_from.x(), self._sweep_to.x())
        rect = QRect(left, 0, max(1, right - left), self.height())
        tint = QColor(theme.WARN)
        tint.setAlpha(45)
        painter.fillRect(rect, tint)
        painter.setPen(QPen(theme.c(theme.WARN), 1))
        painter.drawRect(rect)

        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(theme.c(theme.TEXT_DIM))
        painter.drawText(
            left + 4, 14,
            f"{self.freq_at(left):.0f} – {self.freq_at(right):.0f} Hz",
        )

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        index = self._handle_at(point)

        if event.button() == Qt.MouseButton.RightButton:
            if index >= 0:
                self.aboutToChange.emit()
                self._set(index, "type", eq.OFF)
                self.selected = -1
                self.changed.emit()
                self.update()
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if index >= 0:
            self.selected = index
            self._drag_band = index
            self.update()
            return

        # Empty space: begin sweeping out a region.
        self._sweep_from = point
        self._sweep_to = point
        self.update()

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()

        if self._drag_band >= 0:
            band = self.bands()[self._drag_band]
            self.aboutToChange.emit()
            self._set(self._drag_band, "freq",
                      float(np.clip(self.freq_at(point.x()), eq.FREQ_MIN, eq.FREQ_MAX)))
            if band.kind in eq.GAIN_TYPES:
                self._set(self._drag_band, "gain",
                          float(np.clip(self.db_at(point.y()),
                                        eq.GAIN_MIN, eq.GAIN_MAX)))
            self.changed.emit()
            self.update()
            return

        if self._sweep_from is not None:
            self._sweep_to = point
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_band >= 0:
            self._drag_band = -1
            return

        if self._sweep_from is None:
            return
        start, end = self._sweep_from, self._sweep_to or self._sweep_from
        self._sweep_from = self._sweep_to = None

        if abs(end.x() - start.x()) < SWEEP_MIN:
            self.selected = -1                 # a click on nothing: deselect
            self.update()
            return

        self.apply_region(
            self.freq_at(min(start.x(), end.x())),
            self.freq_at(max(start.x(), end.x())),
            self.db_at(end.y()),
        )

    def wheelEvent(self, event) -> None:
        index = self._handle_at(event.position().toPoint())
        if index < 0:
            event.ignore()
            return
        band = self.bands()[index]
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.aboutToChange.emit()
        self._set(index, "q", float(np.clip(band.q * factor, eq.Q_MIN, eq.Q_MAX)))
        self.selected = index
        self.changed.emit()
        self.update()
        event.accept()

    # ------------------------------------------------------------------
    def apply_region(self, low: float, high: float, gain_db: float) -> int:
        """Aim a band at the swept region. Returns which band was used.

        The Q comes from how wide the sweep was: Q is centre frequency over
        bandwidth, so sweeping a narrow strip gives a surgical notch and
        sweeping an octave gives a broad tilt. That is the whole gesture --
        say where and how much, and the shape follows.
        """
        low, high = max(FREQ_LOW, min(low, high)), min(FREQ_HIGH, max(low, high))
        centre = float(np.sqrt(max(low, 1e-6) * max(high, 1e-6)))
        width = max(1e-6, high - low)
        q = float(np.clip(centre / width, eq.Q_MIN, eq.Q_MAX))

        index = self._band_for(centre)
        self.aboutToChange.emit()
        self._set(index, "type", eq.PEAK)
        self._set(index, "freq", float(np.clip(centre, eq.FREQ_MIN, eq.FREQ_MAX)))
        self._set(index, "gain", float(np.clip(gain_db, eq.GAIN_MIN, eq.GAIN_MAX)))
        self._set(index, "q", q)
        self.selected = index
        self.changed.emit()
        self.update()
        return index

    def _band_for(self, centre: float) -> int:
        """Which band to use for a new region.

        An unused one if there is a spare, so sweeping twice gives two bands
        rather than moving the first. Otherwise the nearest in frequency, which
        is the one a person would think they were adjusting.
        """
        bands = self.bands()
        for index, band in enumerate(bands):
            if band.is_flat():
                return index
        distances = [abs(np.log2(max(b.freq, 1e-6) / centre)) for b in bands]
        return int(np.argmin(distances))
