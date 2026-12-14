"""Themed effect controls: knobs, a choice strip, and a picture of what each effect does.

An effect slot in the rack shows its settings as a row of knobs over a small live
drawing -- the transfer curve of a compressor or saturator, the sweep of a chorus,
the decay of a reverb, the bands of a vocoder, the intervals of a harmonizer -- so
moving a knob shows what it changes. Colours and fonts come from ``theme``.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from . import theme

#: The arc a knob sweeps: from 225 degrees (7 o'clock) clockwise to -45 (5 o'clock).
_START, _SPAN = 225.0, -270.0


class Knob(QWidget):
    """A rotary control with the ParamSlider API (value / set_value / valueChanged).

    Drag up or down (Shift: finer), scroll, or type with the arrow keys; double-click
    returns it to its default. Log scales for frequencies, like the sliders.
    """

    valueChanged = Signal(float)

    def __init__(self, label: str, minimum: float, maximum: float, value: float, unit: str = "",
                 decimals: int = 2, log: bool = False, default: float | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = label
        self._min, self._max, self._log = float(minimum), float(maximum), bool(log and minimum > 0)
        self._unit, self._decimals = unit, decimals
        self._default = float(value if default is None else default)
        self._value = self._clamp(value)
        self._drag = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(label)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(62, 74)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return self.sizeHint()

    # -- value <-> position -----------------------------------------------------
    def _clamp(self, v: float) -> float:
        return min(max(float(v), self._min), self._max)

    def fraction(self) -> float:
        lo, hi, v = self._min, self._max, self._value
        if hi <= lo:
            return 0.0
        if self._log:
            return math.log(v / lo) / math.log(hi / lo)
        return (v - lo) / (hi - lo)

    def _from_fraction(self, f: float) -> float:
        f = min(1.0, max(0.0, f))
        lo, hi = self._min, self._max
        return lo * (hi / lo) ** f if self._log else lo + f * (hi - lo)

    # -- ParamSlider API -----------------------------------------------------------
    def value(self) -> float:
        return self._value

    def set_value(self, value: float) -> None:
        self._value = self._clamp(value)
        self.update()

    def _change(self, value: float) -> None:
        value = self._clamp(value)
        if abs(value - self._value) < 1e-12:
            return
        self._value = value
        self.update()
        self.valueChanged.emit(value)

    def text(self) -> str:
        v = self._value
        if self._unit == "Hz" and abs(v) >= 1000:
            return f"{v / 1000:.2f}".rstrip("0").rstrip(".") + " kHz"
        digits = 0 if self._unit in ("Hz", "ms", "st") and abs(v) >= 10 else self._decimals
        if self._unit == "st":
            digits = 0
        text = f"{v:+.{digits}f}" if self._unit in ("st", "dB") and self._min < 0 else f"{v:.{digits}f}"
        unit = self._unit if self._unit.startswith(":") else (f" {self._unit}" if self._unit else "")
        return f"{text}{unit}"

    # -- mouse and keys --------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = (event.position().y(), self.fraction())
            self.setFocus()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag is None:
            return
        y0, f0 = self._drag
        scale = 600.0 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 160.0
        self._change(self._from_fraction(f0 + (y0 - event.position().y()) / scale))

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        self._drag = None

    def mouseDoubleClickEvent(self, _event) -> None:  # noqa: N802
        self._change(self._default)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self.hasFocus():
            # Scrolling the effects list moved whichever knob passed under the pointer, silently.
            # Click (or Tab to) the knob first; otherwise the wheel scrolls what it is in.
            event.ignore()
            return
        steps = event.angleDelta().y() / 120.0
        fine = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        self._change(self._from_fraction(self.fraction() + steps * (0.005 if fine else 0.02)))
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        step = {Qt.Key.Key_Up: 0.01, Qt.Key.Key_Right: 0.01, Qt.Key.Key_Down: -0.01,
                Qt.Key.Key_Left: -0.01, Qt.Key.Key_PageUp: 0.1, Qt.Key.Key_PageDown: -0.1}.get(event.key())
        if step is None:
            super().keyPressEvent(event)
            return
        self._change(self._from_fraction(self.fraction() + step))

    # -- drawing -------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        size = min(w - 10, 44)
        ring = QRectF((w - size) / 2.0, 4, size, size)
        focus = self.hasFocus()
        p.setPen(QPen(theme.c(theme.LINE), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(ring, int(_START * 16), int(_SPAN * 16))
        # From the centre for bipolar ranges (gain, pan, tilt), else from the start.
        origin = 0.0
        if self._min < 0 < self._max and not self._log:
            origin = (0.0 - self._min) / (self._max - self._min)
        f = self.fraction()
        a0, a1 = _START + _SPAN * origin, _START + _SPAN * f
        p.setPen(QPen(theme.c(theme.ACCENT, 255 if focus else 225), 4, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawArc(ring, int(a0 * 16), int((a1 - a0) * 16))
        # The pointer.
        centre = ring.center()
        angle = math.radians(a1)
        r = size / 2.0 - 7
        tip = QPointF(centre.x() + r * math.cos(angle), centre.y() - r * math.sin(angle))
        p.setPen(QPen(theme.c(theme.TEXT), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(centre.x() + 0.35 * r * math.cos(angle), centre.y() - 0.35 * r * math.sin(angle)), tip)
        # Value in the middle row, name under it.
        p.setFont(theme.mono_font(8))
        p.setPen(theme.c(theme.TEXT))
        p.drawText(QRectF(0, ring.bottom() + 1, w, 12), Qt.AlignmentFlag.AlignCenter, self.text())
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        p.setFont(font)
        p.setPen(theme.c(theme.TEXT_DIM))
        p.drawText(QRectF(0, ring.bottom() + 13, w, 14), Qt.AlignmentFlag.AlignCenter,
                   p.fontMetrics().elidedText(self.label, Qt.TextElideMode.ElideRight, w))


class ChoiceStrip(QWidget):
    """A row of toggle buttons for a choice parameter (Tape / Tube / Fuzz)."""

    valueChanged = Signal(str)

    def __init__(self, label: str, choices, value: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        name = QLabel(label)
        name.setProperty("role", "dim")
        row.addWidget(name)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QPushButton] = {}
        for choice in choices:
            b = QPushButton(str(choice).title() if str(choice).islower() else str(choice))
            b.setCheckable(True)
            b.setProperty("role", "tiny")
            b.setStyleSheet(f"QPushButton {{ background: transparent; border: 1px solid {theme.LINE}; "
                            f"border-radius: 5px; padding: 1px 8px; color: {theme.TEXT_DIM}; }}"
                            f" QPushButton:checked {{ background: {theme.ACCENT}; border-color: {theme.ACCENT}; "
                            f"color: {theme.TEXT}; }}")
            b.setMinimumHeight(22)
            b.setToolTip(f"{label}: {choice}")
            self.group.addButton(b)
            self.buttons[str(choice)] = b
            b.clicked.connect(lambda _c=False, v=str(choice): self._picked(v))
            row.addWidget(b)
        row.addStretch(1)
        self._value = ""
        self.set_value(value)

    def value(self) -> str:
        return self._value

    def set_value(self, value) -> None:
        self._value = str(value)
        button = self.buttons.get(self._value)
        if button is not None:
            button.setChecked(True)

    def _picked(self, value: str) -> None:
        if value != self._value:
            self._value = value
            self.valueChanged.emit(value)


# --------------------------------------------------------------------------
# Pictures
# --------------------------------------------------------------------------
DYNAMICS = {"compressor", "gate", "limiter", "brickwall", "de_esser", "multiband"}
MODULATION = {"chorus", "ensemble", "flanger", "phaser"}
SHAPERS = {"saturator", "distortion", "clipping"}
SPACES = {"reverb", "space_reverb", "delay", "convolution"}


def has_picture(effect_key: str) -> bool:
    return effect_key in DYNAMICS | MODULATION | SHAPERS | SPACES | {"vocoder", "harmonizer", "pitch_shift"}


class EffectPicture(QWidget):
    """What the effect does to the sound, drawn from its current settings."""

    def __init__(self, effect_key: str, values_of, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = effect_key
        self._values = values_of          # () -> {param: value}
        self.setMinimumHeight(56)
        self.setMaximumHeight(86)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setToolTip("What this effect does with its current settings")

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(260, 86)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
        p.setBrush(theme.c(theme.BG_DEEP))
        p.drawRoundedRect(r, 6, 6)
        inner = r.adjusted(8, 8, -8, -8)
        v = dict(self._values() or {})
        try:
            if self.key in DYNAMICS:
                self._transfer(p, inner, self._dynamics_curve(v), "in", "out")
            elif self.key in SHAPERS:
                self._transfer(p, inner, self._shaper_curve(v), "in", "out", bipolar=True)
            elif self.key in MODULATION:
                self._lfo(p, inner, v)
            elif self.key in SPACES:
                self._decay(p, inner, v)
            elif self.key == "vocoder":
                self._bands(p, inner, v)
            elif self.key in ("harmonizer", "pitch_shift"):
                self._intervals(p, inner, v)
        finally:
            p.end()

    # -- helpers ---------------------------------------------------------------------
    def _grid(self, p: QPainter, r: QRectF, rows: int = 4, cols: int = 4) -> None:
        p.setPen(QPen(theme.c(theme.GRID), 1))
        for i in range(1, cols):
            x = r.left() + r.width() * i / cols
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for i in range(1, rows):
            y = r.top() + r.height() * i / rows
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))

    def _path(self, p: QPainter, pts, colour=None, width: float = 2.0, fill: bool = False, base: float = 0.0) -> None:
        if not pts:
            return
        path = QPainterPath(QPointF(*pts[0]))
        for x, y in pts[1:]:
            path.lineTo(QPointF(x, y))
        if fill:
            area = QPainterPath(path)
            area.lineTo(QPointF(pts[-1][0], base))
            area.lineTo(QPointF(pts[0][0], base))
            area.closeSubpath()
            p.fillPath(area, theme.c(colour or theme.ACCENT, 50))
        p.setPen(QPen(theme.c(colour or theme.ACCENT), width))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    def _caption(self, p: QPainter, r: QRectF, text: str) -> None:
        p.setFont(theme.mono_font(7))
        p.setPen(theme.c(theme.TEXT_FAINT))
        p.drawText(r, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, text)

    # -- dynamics and shapers: transfer curves -------------------------------------------
    def _dynamics_curve(self, v: dict):
        thr = float(v.get("threshold_db", v.get("ceiling_db", v.get("mid_threshold_db", -18.0))))
        ratio = float(v.get("ratio", 20.0 if self.key in ("limiter", "brickwall") else 4.0))
        pts = []
        for i in range(61):
            x = -60.0 + i
            if self.key == "gate":
                y = x if x >= thr else thr + (x - thr) * ratio
            elif x > thr:
                y = thr + (x - thr) / max(1.0, ratio)
            else:
                y = x
            pts.append((x / 60.0 + 1.0, max(-60.0, y) / 60.0 + 1.0))
        return pts, f"{thr:.0f} dB  {ratio:.1f}:1"

    def _shaper_curve(self, v: dict):
        drive = float(v.get("drive_db", v.get("threshold_db", 6.0)))
        g = 10 ** (drive / 20.0)
        kind = v.get("character", "tape") if self.key == "saturator" else ("clip" if self.key == "clipping" else "tape")
        pts = []
        for i in range(81):
            x = -1.0 + 2.0 * i / 80
            if self.key == "clipping":
                lim = 10 ** (drive / 20.0)
                y = max(-lim, min(lim, x))
            elif kind == "tube":
                y = math.tanh(g * x + 0.25) - math.tanh(0.25)
            elif kind == "fuzz":
                u = g * x
                y = 0.85 * max(-1.0, min(1.0, u)) + 0.15 * math.tanh(u)
            else:
                y = math.tanh(g * x)
            pts.append(((x + 1) / 2, (max(-1.0, min(1.0, y)) + 1) / 2))
        return pts, (kind.title() if self.key == "saturator" else "") + f"  {drive:+.0f} dB"

    def _transfer(self, p, r, curve, _xl, _yl, bipolar: bool = False) -> None:
        pts, caption = curve
        self._grid(p, r)
        p.setPen(QPen(theme.c(theme.TEXT_FAINT), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(r.left(), r.bottom()), QPointF(r.right(), r.top()))
        self._path(p, [(r.left() + x * r.width(), r.bottom() - y * r.height()) for x, y in pts])
        self._caption(p, r, caption)

    # -- modulation: the sweep -------------------------------------------------------
    def _lfo(self, p, r, v) -> None:
        self._grid(p, r, 2, 4)
        rate = float(v.get("rate_hz", 1.0))
        depth = float(v.get("depth", v.get("depth_ms", 3.0) / 10.0))
        mid = r.center().y()
        cycles = max(1.0, min(6.0, rate * 2.0))
        voices = 3 if self.key == "ensemble" else (2 if self.key == "flanger" else 1)
        colours = (theme.ACCENT, theme.WARM, theme.PLAY)
        for k in range(voices):
            offset = k / 3.0 if self.key == "ensemble" else 0.25 * k
            pts = []
            for i in range(121):
                t = i / 120.0
                y = math.sin(2 * math.pi * (cycles * t + offset))
                pts.append((r.left() + t * r.width(), mid - y * depth * r.height() * 0.45))
            self._path(p, pts, colours[k % 3], 1.6)
        self._caption(p, r, f"{rate:.2f} Hz")

    # -- spaces: how the tail falls away -----------------------------------------------
    def _decay(self, p, r, v) -> None:
        self._grid(p, r, 3, 4)
        if self.key == "delay":
            t, fb, mix = float(v.get("delay_seconds", 0.3)), float(v.get("feedback", 0.3)), float(v.get("mix", 0.2))
            span = max(1.0, t * 6)
            p.setPen(QPen(theme.c(theme.ACCENT), 3))
            for k in range(8):
                x = r.left() + (k * t / span) * r.width()
                h = (1.0 if k == 0 else mix * fb ** (k - 1)) * r.height()
                if x > r.right():
                    break
                p.drawLine(QPointF(x, r.bottom()), QPointF(x, r.bottom() - h))
            self._caption(p, r, f"{t * 1000:.0f} ms  fb {fb:.2f}")
            return
        decay = float(v.get("decay_s", 0.4 + 3.0 * float(v.get("room_size", 0.5))))
        pre = float(v.get("predelay_ms", 0.0)) / 1000.0
        span = max(1.5, pre + decay * 1.2)
        pts = []
        for i in range(121):
            t = span * i / 120.0
            a = 0.0 if t < pre else 10 ** (-3.0 * (t - pre) / max(0.05, decay) / 1.0)
            pts.append((r.left() + t / span * r.width(), r.bottom() - min(1.0, a) * r.height()))
        self._path(p, pts, theme.ACCENT, 2.0, fill=True, base=r.bottom())
        label = str(v.get("preset", "")) + (f"  {decay:.1f} s" if decay else "")
        self._caption(p, r, label.strip())

    # -- vocoder: its bands ----------------------------------------------------------
    def _bands(self, p, r, v) -> None:
        bands = int(round(float(v.get("bands", 16))))
        low, high = float(v.get("low_hz", 120.0)), float(v.get("high_hz", 8000.0))
        lo, hi = math.log(50.0), math.log(16000.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(theme.c(theme.ACCENT, 170))
        for b in range(max(1, bands)):
            f = low * (high / low) ** ((b + 0.5) / bands)
            x = r.left() + (math.log(f) - lo) / (hi - lo) * r.width()
            h = r.height() * (0.35 + 0.6 * abs(math.sin(b * 1.7 + 0.4)))
            p.drawRoundedRect(QRectF(x - 2, r.bottom() - h, 4, h), 2, 2)
        self._caption(p, r, f"{bands} bands")

    # -- pitch: the intervals on a little keyboard ---------------------------------------
    def _intervals(self, p, r, v) -> None:
        keys = 49
        w = r.width() / keys
        black = {1, 3, 6, 8, 10}
        for k in range(keys):
            note = k - 24
            x = r.left() + k * w
            fill = theme.BG_RAISED if (note % 12) in black else theme.LINE_SOFT
            p.fillRect(QRectF(x, r.top() + 14, w - 1, r.height() - 14), theme.c(fill))
        marks = [(0, theme.TEXT, "dry")]
        if self.key == "pitch_shift":
            marks = [(round(float(v.get("semitones", 0.0))), theme.ACCENT, "")]
        else:
            if float(v.get("voice1_db", -6)) > -48:
                marks.append((round(float(v.get("voice1_st", 4))), theme.ACCENT, "1"))
            if float(v.get("voice2_db", -9)) > -48:
                marks.append((round(float(v.get("voice2_st", 7))), theme.WARM, "2"))
        p.setFont(theme.mono_font(7))
        for st, colour, name in marks:
            k = int(st) + 24
            if 0 <= k < keys:
                x = r.left() + k * w
                p.fillRect(QRectF(x, r.top() + 14, w - 1, r.height() - 14), theme.c(colour, 220))
                p.setPen(theme.c(colour))
                p.drawText(QRectF(x - 12, r.top(), w + 24, 12), Qt.AlignmentFlag.AlignCenter,
                           name or f"{int(st):+d}")
