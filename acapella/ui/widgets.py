"""Small reusable widgets: parameter rows, meters, status pills."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import theme


class ParamSlider(QWidget):
    """Label + slider + value readout, with float range and optional log scale."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        minimum: float,
        maximum: float,
        value: float,
        unit: str = "",
        decimals: int = 2,
        log: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min, self._max, self._log = float(minimum), float(maximum), log
        self._decimals = decimals
        self._unit = unit
        self._emitting = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(8)

        self.name = QLabel(label)
        self.name.setMinimumWidth(104)
        self.name.setProperty("role", "dim")
        layout.addWidget(self.name)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._slider_moved)
        layout.addWidget(self.slider, 1)

        self.readout = QLabel()
        self.readout.setMinimumWidth(62)
        self.readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.readout.setFont(theme.mono_font(9))
        layout.addWidget(self.readout)

        self.set_value(value)

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt naming
        """Explain the whole row: hovering the name, the bar or the number all
        show the same tip."""
        super().setToolTip(text)
        for part in (self.name, self.slider, self.readout):
            part.setToolTip(text)

    # -- mapping -----------------------------------------------------------
    def _to_slider(self, value: float) -> int:
        lo, hi = self._min, self._max
        value = min(max(value, lo), hi)
        if self._log and lo > 0:
            frac = math.log(value / lo) / math.log(hi / lo)
        else:
            frac = (value - lo) / (hi - lo) if hi > lo else 0.0
        return int(round(frac * 1000))

    def _from_slider(self, ticks: int) -> float:
        lo, hi = self._min, self._max
        frac = ticks / 1000.0
        if self._log and lo > 0:
            return lo * ((hi / lo) ** frac)
        return lo + frac * (hi - lo)

    # -- api ---------------------------------------------------------------
    _exact: float | None = None

    def value(self) -> float:
        # The value that was set, while the slider still sits where it put it: read back through the
        # slider's 1000 steps, a stored 10000 Hz / 1.0 dB / 1.6:1 showed as 10.01k / 1.01 / 1.61.
        ticks = self.slider.value()
        if self._exact is not None and ticks == self._to_slider(self._exact):
            return self._exact
        return self._from_slider(ticks)

    def set_value(self, value: float) -> None:
        self._emitting = True
        self._exact = min(max(float(value), self._min), self._max)
        self.slider.setValue(self._to_slider(self._exact))
        self._emitting = False
        self._update_readout()

    def _slider_moved(self, _ticks: int) -> None:
        self._update_readout()
        if not self._emitting:
            self.valueChanged.emit(self.value())

    def _update_readout(self) -> None:
        value = self.value()
        text = f"{value:.{self._decimals}f}"
        if abs(value) >= 1000 and self._unit == "Hz":
            text = f"{value / 1000:.2f}".rstrip("0").rstrip(".") + "k"
        # "1.6:1", not "1.6 :1"
        unit = self._unit if self._unit.startswith(":") else f" {self._unit}"
        self.readout.setText(f"{text}{unit}".strip())


class ParamChoice(QWidget):
    valueChanged = Signal(str)

    def __init__(self, label: str, choices: list[str], value: str = "",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(8)
        name = QLabel(label)
        name.setMinimumWidth(104)
        name.setProperty("role", "dim")
        layout.addWidget(name)
        self.combo = QComboBox()
        self.combo.addItems(choices)
        if value in choices:
            self.combo.setCurrentText(value)
        self.combo.currentTextChanged.connect(self.valueChanged.emit)
        layout.addWidget(self.combo, 1)
        self._name = name

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt naming
        super().setToolTip(text)
        self._name.setToolTip(text)
        self.combo.setToolTip(text)

    def value(self) -> str:
        return self.combo.currentText()

    def set_value(self, value: str) -> None:
        blocked = self.combo.blockSignals(True)
        self.combo.setCurrentText(value)
        self.combo.blockSignals(blocked)


class ParamToggle(QWidget):
    valueChanged = Signal(bool)

    def __init__(self, label: str, value: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        self.check = QCheckBox(label)
        self.check.setChecked(value)
        self.check.toggled.connect(self.valueChanged.emit)
        layout.addWidget(self.check)

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt naming
        super().setToolTip(text)
        self.check.setToolTip(text)

    def value(self) -> bool:
        return self.check.isChecked()

    def set_value(self, value: bool) -> None:
        blocked = self.check.blockSignals(True)
        self.check.setChecked(value)
        self.check.blockSignals(blocked)


class LevelMeter(QWidget):
    """Peak meter with a slow-falling hold line."""

    def __init__(self, channels: int = 2, horizontal: bool = False,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.channels = channels
        self.horizontal = horizontal
        self._levels = np.zeros(channels, dtype=np.float32)
        self._hold = np.zeros(channels, dtype=np.float32)
        self._clip = np.zeros(channels, dtype=bool)
        if horizontal:
            self.setMinimumHeight(9 * channels + 2)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        else:
            self.setMinimumWidth(9 * channels + 2)
            self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        # A general explanation; the places that use a meter give a more
        # specific one where it helps.
        self.setToolTip(
            "Level meter: how loud the sound is right now. Keep it mostly green; "
            "a red mark at the end means it got too loud and distorted. "
            "Click the meter to clear the red mark."
        )

    def sizeHint(self) -> QSize:
        return QSize(14, 120) if not self.horizontal else QSize(120, 14)

    def set_levels(self, values) -> None:
        arr = np.atleast_1d(np.asarray(values, dtype=np.float32))
        if arr.size < self.channels:
            arr = np.resize(arr, self.channels)
        self._levels = arr[: self.channels]
        self._hold = np.maximum(self._hold * 0.94, self._levels)
        self._clip |= self._levels >= 0.999
        self.update()

    def reset_clip(self) -> None:
        self._clip[:] = False
        self.update()

    def mousePressEvent(self, _event) -> None:
        self.reset_clip()

    @staticmethod
    def _norm(level: float) -> float:
        """Map amplitude to a meter scale that behaves like dB but shows silence."""
        if level <= 1e-5:
            return 0.0
        db = 20.0 * math.log10(min(level, 1.0))
        return float(np.clip((db + 60.0) / 60.0, 0.0, 1.0))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        # A quiet rounded track, so an idle meter reads as a meter and not as a stray glyph.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(theme.c(theme.LINE_SOFT))
        painter.setBrush(theme.c(theme.BG_DEEP))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 2, 2)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(Qt.PenStyle.NoPen)
        width, height = self.width(), self.height()

        for i in range(self.channels):
            if self.horizontal:
                band = height / self.channels
                y0 = int(i * band) + 1
                y1 = int((i + 1) * band) - 1
                filled = int(self._norm(float(self._levels[i])) * width)
                painter.fillRect(0, y0, filled, y1 - y0, self._brush(self._levels[i]))
                hold = int(self._norm(float(self._hold[i])) * width)
                if hold > 1:                    # no hold mark at silence: it drew a white tick at zero
                    painter.fillRect(max(0, hold - 1), y0, 2, y1 - y0, theme.c(theme.TEXT))
                if self._clip[i]:
                    painter.fillRect(width - 3, y0, 3, y1 - y0, theme.c(theme.RECORD))
            else:
                band = width / self.channels
                x0 = int(i * band) + 1
                x1 = int((i + 1) * band) - 1
                filled = int(self._norm(float(self._levels[i])) * height)
                painter.fillRect(
                    x0, height - filled, x1 - x0, filled, self._brush(self._levels[i])
                )
                hold = int(self._norm(float(self._hold[i])) * height)
                if hold > 1:                    # no hold mark at silence: it read as an underscore
                    painter.fillRect(x0, height - hold - 1, x1 - x0, 2, theme.c(theme.TEXT))
                if self._clip[i]:
                    painter.fillRect(x0, 0, x1 - x0, 3, theme.c(theme.RECORD))
        painter.end()

    @staticmethod
    def _brush(level: float) -> QColor:
        if level >= 0.95:
            return theme.c(theme.RECORD)
        if level >= 0.7:
            return theme.c(theme.WARN)
        return theme.c(theme.PLAY)


class _ReturnGuard(QObject):
    """Gives the widget it watches the Return key, ahead of any shortcut.

    Qt offers ShortcutOverride to the focused widget before firing a shortcut,
    but QLineEdit and QAbstractSpinBox only claim keys below Key_Escape plus a
    short list that does not include Return. Stop is registered on Return as
    an application shortcut, so it won every time: typing a new part name and
    pressing Enter -- which is what that field's tooltip says to do -- stopped
    the transport, moved the playhead, and never committed the rename.
    """

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (event.type() == QEvent.Type.ShortcutOverride
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            event.accept()
            return True
        return super().eventFilter(watched, event)


def claim_return(editor: QWidget) -> None:
    """Let this text field or spin box keep Return for itself."""
    editor.installEventFilter(_ReturnGuard(editor))


class Pill(QLabel):
    """A small coloured status chip."""

    def __init__(self, text: str = "", colour: str = theme.LINE,
                 parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_colour(colour)

    def set_colour(self, colour: str) -> None:
        self.setStyleSheet(
            f"background:{colour}; color:{theme.TEXT}; border-radius:7px;"
            f"padding:2px 9px; font-size:10px; font-weight:600;"
        )


class ClickableLabel(QLabel):
    clicked = Signal()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def section_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "section")
    return label


#: How much of a ToolStrip's height its scrollbar takes. Thin, and always
#: reserved whether or not the bar is showing, so a row of controls never
#: changes height as the window is dragged past the width it needs.
STRIP_BAR_HEIGHT = 6


class NaturalRow(QWidget):
    """A ToolStrip's contents, never squeezed below what its row asks for.

    ``QScrollArea.setWidgetResizable(True)`` sizes its widget to the viewport,
    and most controls can shrink below their hint -- so a narrow window would
    squeeze the labels and combo boxes rather than scroll, which is the one
    thing the strip exists to avoid. Answering the layout's own hint keeps the
    figure current: a section name or a pattern name changes it, and a number
    measured once in ``__init__`` is stale by the time the panel is shown.
    """

    def minimumSizeHint(self) -> QSize:                # noqa: N802 - Qt naming
        layout = self.layout()
        if layout is None:
            return super().minimumSizeHint()
        hint = layout.sizeHint()
        return QSize(hint.width(), super().minimumSizeHint().height())


class ToolStrip(QWidget):
    """A row of controls that scrolls sideways instead of widening the window.

    A ``QHBoxLayout``'s minimum width is the sum of its children's minimums,
    and Qt makes a panel's minimum the window's -- so one toolbar of controls
    that cannot shrink stops the window fitting the screen it is used on.
    Measured on the tabs before this existed: the Beat Box kit row asked for
    1029 px, the Notes toolbar 851, the Pitch note panel 779, the Beat Box grid
    controls 570 and its pattern bar 549, the Workflow header 533 and its
    legend 478 -- and the window's own floor was 1449 px, which a 1366x768
    laptop cannot show at all.

    Hiding a control afterwards does not give the width back. A layout caches
    its minimum and only recomputes it when something invalidates it, and
    hiding a widget several levels down does not reach the cache above: the
    Pitch note panel was built with its four sliders visible, hid them before
    the window was ever shown, and went on reporting all 779 px for the life of
    the process -- ``row.invalidate()`` on the inner layout dropped it to 120
    while its parent stayed at 779. A row cannot be made narrow by hiding what
    is in it.

    What works is letting the row keep the width it wants inside a scroll area:
    nothing is squeezed, elided, wrapped or dropped, and the strip itself asks
    only for ``least``. :class:`~acapella.ui.transport.TransportBar` solved the
    same problem the same way first; this is the shared form of it.
    """

    def __init__(self, least: int = 120, spacing: int = 6,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._least = int(least)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.strip = QScrollArea()
        self.strip.setFrameShape(QFrame.Shape.NoFrame)
        self.strip.setWidgetResizable(True)
        self.strip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setStyleSheet(
            f"QScrollArea{{background:transparent;}}"
            f"QScrollBar:horizontal{{background:{theme.BG_DEEP};"
            f"height:{STRIP_BAR_HEIGHT}px;margin:0;}}"
        )
        self._content = NaturalRow()
        self._content.setStyleSheet("NaturalRow{background:transparent;}")   # this row only: unscoped, it blanked every button in it
        self._content.installEventFilter(self)          # see eventFilter below
        self.strip.setWidget(self._content)
        outer.addWidget(self.strip)

        self.row = QHBoxLayout(self._content)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(spacing)
        # One row's worth of height, whatever it ends up holding, so the strip
        # never eats the space the editor under it needs.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        # More to the side? Say so. The 6 px scrollbar alone was invisible: a narrowed window cut the
        # Notes toolbar off after "Vel" with nothing to show that Co-writer and the rest were there.
        self._more_left = self._chevron("chevron-left", -1, "More controls to the left")
        self._more_right = self._chevron("chevron-right", 1, "More controls: click or scroll the wheel here")
        bar = self.strip.horizontalScrollBar()
        bar.rangeChanged.connect(lambda *_a: self._sync_chevrons())
        bar.valueChanged.connect(lambda *_a: self._sync_chevrons())
        self.strip.viewport().installEventFilter(self)       # the wheel scrolls the row sideways

    def _chevron(self, glyph: str, direction: int, tip: str) -> QWidget:
        from PySide6.QtWidgets import QToolButton

        from .icons import icon

        class _Chevron(QToolButton):
            # As tall as the strip it sits on, whatever the style's padding would ask for.
            def sizeHint(self):  # noqa: N802 - Qt naming
                return QSize(20, 14)

            minimumSizeHint = sizeHint

        button = _Chevron(self)
        button.setIcon(icon(glyph, theme.TEXT))
        button.setIconSize(QSize(12, 12))
        button.setToolTip(tip)
        button.setAutoRaise(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setStyleSheet(
            f"QToolButton{{background:{theme.BG_RAISED};border:1px solid {theme.LINE};"
            f"border-radius:{theme.RADIUS_CONTROL}px;padding:0;}}"
            f"QToolButton:hover{{background:{theme.BG_HOVER};border-color:{theme.TEXT_FAINT};}}")
        button.clicked.connect(lambda: self._step(direction))
        button.hide()
        return button

    def _step(self, direction: int) -> None:
        bar = self.strip.horizontalScrollBar()
        bar.setValue(bar.value() + direction * max(120, self.strip.viewport().width() // 2))

    def _sync_chevrons(self) -> None:
        bar = self.strip.horizontalScrollBar()
        height = max(18, self.height() - STRIP_BAR_HEIGHT)
        self._more_left.setGeometry(0, 0, 20, height)
        self._more_right.setGeometry(self.width() - 20, 0, 20, height)
        self._more_left.setVisible(bar.value() > bar.minimum())
        self._more_right.setVisible(bar.value() < bar.maximum())
        for b in (self._more_left, self._more_right):
            b.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self._sync_chevrons()

    # -- the bits of QBoxLayout the panels use ----------------------------
    def addWidget(self, widget: QWidget, stretch: int = 0) -> None:  # noqa: N802
        self.row.addWidget(widget, stretch)

    def addLayout(self, layout: QLayout, stretch: int = 0) -> None:   # noqa: N802
        self.row.addLayout(layout, stretch)

    def addStretch(self, stretch: int = 1) -> None:                   # noqa: N802
        self.row.addStretch(stretch)

    def addSpacing(self, size: int) -> None:                          # noqa: N802
        self.row.addSpacing(size)

    def setSpacing(self, spacing: int) -> None:                       # noqa: N802
        self.row.setSpacing(spacing)

    # -- sizing ------------------------------------------------------------
    def sizeHint(self) -> QSize:                       # noqa: N802 - Qt naming
        hint = self._content.sizeHint()
        return QSize(hint.width(), hint.height() + STRIP_BAR_HEIGHT)

    def minimumSizeHint(self) -> QSize:                # noqa: N802 - Qt naming
        return QSize(self._least, self.sizeHint().height())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Grow and shrink with the row, which a scroll area does not do.

        A QScrollArea's own size hint has nothing to do with its widget's, so
        the strip answers for the row itself -- but Qt caches a widget's hint
        until the widget says otherwise, and showing something inside the row
        never reaches out here. The Pitch note panel showed what that costs:
        its four sliders appear when a note is selected, the strip stayed at
        the 21 px the bare "Click a note to shape it" needed, and the sliders
        were drawn half outside the tab.
        """
        if watched is self._content and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        if watched is self.strip.viewport() and event.type() == QEvent.Type.Wheel:
            bar = self.strip.horizontalScrollBar()
            if bar.maximum() > 0:
                delta = event.angleDelta().y() or event.angleDelta().x()
                bar.setValue(bar.value() - delta)
                return True
        return super().eventFilter(watched, event)


def hline() -> QWidget:
    line = QWidget()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background:{theme.LINE_SOFT};")
    return line


def column(*widgets: QWidget, spacing: int = 4, margins: tuple = (0, 0, 0, 0)) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    for w in widgets:
        layout.addWidget(w)
    return holder


def waveform_peaks(audio: np.ndarray, buckets: int) -> tuple[np.ndarray, np.ndarray]:
    """Min/max envelope for drawing, computed without a Python loop.

    reduceat does in one call what the per-bucket loop did in `buckets` of
    them, bit for bit: 13.4 ms -> 0.29 ms for a 4 s take at 4000 buckets, and
    22.3 ms -> 11.3 ms for a 34 M sample one. Zooming asks for this for every
    visible clip at once, so it was 37% of a zoom notch.
    """
    if audio.size == 0 or buckets <= 0:
        return np.zeros(0), np.zeros(0)
    buckets = min(buckets, audio.size)
    edges = np.linspace(0, audio.size, buckets + 1).astype(int)
    # reduceat runs each bucket from its own start to the next one's, and for
    # a start that repeats (more buckets than samples can fill) it yields that
    # one sample -- which is the `max(edges[i] + 1, edges[i + 1])` guard the
    # loop used. Clamping keeps the last start inside the array.
    starts = np.minimum(edges[:-1], audio.size - 1)
    lows = np.minimum.reduceat(audio, starts).astype(np.float32)
    highs = np.maximum.reduceat(audio, starts).astype(np.float32)
    return lows, highs


def draw_dashed_line(painter: QPainter, x0: int, y0: int, x1: int, y1: int,
                     colour: QColor, width: int = 1) -> None:
    pen = QPen(colour, width, Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.drawLine(x0, y0, x1, y1)


def error_reason(exc: BaseException | None) -> str:
    """One plain line saying why ``exc`` happened: the first line of its message, without the
    "[Errno 13]" / "[WinError 32]" prefix, and never a traceback or a class name."""
    import re

    if exc is None:
        return ""
    if isinstance(exc, OSError) and getattr(exc, "strerror", None):
        text = str(exc.strerror)
    else:
        text = str(exc)
    text = (text.strip().splitlines() or [""])[0].strip()
    text = re.sub(r"^\[(?:Errno|WinError)\s*-?\d+\]\s*", "", text)
    if not text:
        if isinstance(exc, PermissionError):
            text = "Permission was denied"
        elif isinstance(exc, FileNotFoundError):
            text = "A file it needed could not be found"
        elif isinstance(exc, MemoryError):
            text = "The computer ran out of memory"
        elif isinstance(exc, OSError):
            text = "The computer could not read or write a file"
        else:
            text = "Something unexpected went wrong"
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def report_error(parent, title: str, what_happened: str, exc: BaseException | None = None,
                 next_step: str = "") -> str:
    """Show an error the plain way: what happened, a one-line reason taken from ``exc`` (first line
    only), and what to do next. The full exception goes to the log, not the dialog. Returns the text
    shown."""
    import logging

    from PySide6.QtWidgets import QMessageBox

    if exc is not None:
        logging.getLogger("acapella.ui").warning("%s: %s", title, what_happened,
                                                 exc_info=(type(exc), exc, exc.__traceback__))
    parts = [what_happened.strip()]
    reason = error_reason(exc)
    if reason:
        parts.append(reason)
    if next_step:
        parts.append(next_step.strip())
    text = "\n\n".join(p for p in parts if p)
    QMessageBox.warning(parent, title, text)
    return text


def confirm_signal(fn: Callable[[], None]) -> Callable[[], None]:
    """Wrap a slot so an exception shows up instead of vanishing into Qt."""
    def wrapper() -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            report_error(None, "Acapella Studio", "That didn't work.", exc,
                         "Try again. If it keeps happening, save your song and restart Acapella Studio.")
    return wrapper


# ---------------------------------------------------------------------------- progressive disclosure
#: A visible sentence says the essential in at most this many words; the rest is its tooltip.
MAX_VISIBLE_WORDS = 8


def compact(widget, short: str, detail: str = "") -> None:
    """Show ``short`` and keep the whole explanation one hover away.

    For a label, a checkbox or a radio button whose text had grown into a paragraph: the text becomes
    ``short`` (eight words or fewer) and the tooltip the full explanation -- ``detail``, or the old text
    when none is given. A label also gets a small "?" after it, so it is clear there is more to read.
    """
    from PySide6.QtWidgets import QAbstractButton, QLabel

    old = widget.text() if hasattr(widget, "text") else ""
    full = (detail or old or "").strip()
    if isinstance(widget, (QLabel, QAbstractButton)):
        widget.setText(short)
    if full and full != short:
        tip = widget.toolTip()
        widget.setToolTip(full if not tip or tip in full else f"{full}\n\n{tip}")
        if isinstance(widget, QLabel) and not widget.property("compact_help"):
            widget.setProperty("compact_help", True)
            widget.setTextFormat(Qt.TextFormat.RichText)
            from .icons import pixmap_data_uri

            widget.setText(f"{short}&nbsp;&nbsp;<img src='{pixmap_data_uri('help', 14, theme.TEXT_FAINT)}' "
                           f"width='12' height='12'>")
            widget.setCursor(Qt.CursorShape.WhatsThisCursor)
