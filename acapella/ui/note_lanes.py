"""The lane under the piano roll: each note's Velocity (Strike) as a bar to drag, and
its own expression -- Glide (per-note pitch bend), Slide (CC74), Press (pressure)
and Lift (release velocity) -- as played on an MPE controller such as the ROLI
Lightpad, or drawn here. A plain part works the same: velocity bars, empty curves.

Velocity and Lift: drag a bar up or down, or sweep across several to draw a ramp.
Glide / Slide / Press: drag along a note (the selected one, or the one under the
pointer) to draw its curve; right-click a note to clear its curve. One undo step
per gesture.
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from ..midi import mpe
from . import theme

#: (key, label, tooltip)
LANES = (
    ("velocity", "Velocity", "Strike: how hard each note starts. Drag a bar, or sweep across several."),
    ("bend", "Glide", "Glide: the note's own pitch bend, in semitones (MPE). Drag along a note to draw it."),
    ("slide", "Slide", "Slide: the note's own brightness, CC74 (MPE). Drag along a note to draw it."),
    ("press", "Press", "Press: the note's own pressure, how hard it is held (MPE). Drag along a note."),
    ("lift", "Lift", "Lift: how fast each note is let go (release velocity). Drag a bar."),
)
LANE_HEIGHT = 96
#: The lane's floor and its default height in the editor's splitter.
LANE_MIN_HEIGHT, LANE_DEFAULT_HEIGHT = 36, 60
BEND_SPAN = 12.0          # the Glide lane shows +/- an octave


class ExpressionLane(QWidget):
    """Draws and edits one dimension of the notes of the canvas's part."""

    edited = Signal()

    def __init__(self, canvas, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.canvas = canvas
        self.studio = canvas.studio
        self.kind = "velocity"
        self.offset = 0
        # Short by default and resizable (the editor's splitter): at 96 px fixed it took more of the
        # editor than the notes did.
        self.setMinimumHeight(LANE_MIN_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._drag: dict | None = None
        self.setToolTip(LANES[0][2])

    # -- geometry ----------------------------------------------------------------
    def x_of(self, beat: float) -> int:
        return self.canvas.x_of(beat) - self.offset

    def beat_at(self, x: int) -> float:
        return self.canvas.beat_at(x + self.offset)

    def _value_y(self, value: float) -> int:
        h = self.height() - 8
        if self.kind == "bend":
            frac = 0.5 + max(-1.0, min(1.0, value / BEND_SPAN)) / 2.0
        elif self.kind in ("velocity", "lift"):
            frac = value / 127.0
        else:
            frac = value
        return int(4 + h * (1.0 - max(0.0, min(1.0, frac))))

    def _value_at(self, y: int) -> float:
        h = self.height() - 8
        frac = 1.0 - (y - 4) / max(1, h)
        frac = max(0.0, min(1.0, frac))
        if self.kind == "bend":
            return round((frac - 0.5) * 2.0 * BEND_SPAN, 2)
        if self.kind in ("velocity", "lift"):
            return round(frac * 127)
        return round(frac, 3)

    def set_kind(self, kind: str) -> None:
        self.kind = kind
        self.setToolTip(next(t for k, _l, t in LANES if k == kind))
        self.update()

    # -- painting ------------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.c(theme.BG_DEEP))
        part = self.canvas.part
        if part is None:
            return
        colour = QColor(part.color)
        painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
        for frac in (0.25, 0.5, 0.75):
            y = int(4 + (self.height() - 8) * frac)
            painter.drawLine(0, y, self.width(), y)
        if self.kind == "bend":
            painter.setPen(QPen(theme.c(theme.LINE), 1))
            mid = self._value_y(0.0)
            painter.drawLine(0, mid, self.width(), mid)
        lo, hi = self.beat_at(0), self.beat_at(self.width())
        selected = self.canvas.selected
        preview = self._drag.get("values", {}) if self._drag else {}
        for note in part.notes:
            if note.end_beat < lo or note.start_beat > hi:
                continue
            x0, x1 = self.x_of(note.start_beat), self.x_of(note.end_beat)
            chosen = note.id in selected
            pen_colour = theme.c(theme.PLAYHEAD) if chosen else colour
            if self.kind in ("velocity", "lift"):
                value = note.velocity if self.kind == "velocity" else note.release_velocity
                value = preview.get(note.id, value)
                y =self._value_y(value)
                painter.setPen(QPen(pen_colour, 2))
                painter.drawLine(x0, self.height() - 4, x0, y)
                painter.setBrush(pen_colour)
                painter.drawEllipse(QPoint(x0, y), 4, 4)
                if chosen or x1 - x0 > 28:
                    painter.setPen(theme.c(theme.TEXT_DIM))
                    painter.drawText(QRect(x0 + 6, y - 7, 40, 14), Qt.AlignmentFlag.AlignVCenter, str(int(value)))
                continue
            curve = (note.expression or {}).get(self.kind) or []
            painter.fillRect(QRect(x0, 2, max(2, x1 - x0), self.height() - 4),
                             theme.c(colour.name(), 40 if chosen else 18))
            if not curve:
                continue
            painter.setPen(QPen(pen_colour, 2 if chosen else 1))
            beat_len = max(1e-6, note.end_beat - note.start_beat)
            prev = None
            points = [(0.0, curve[0][1])] + [(a, v) for a, v in curve] + [(beat_len, curve[-1][1])]
            for at, value in points:
                at = max(0.0, min(beat_len, at))
                x = self.x_of(note.start_beat + at)
                y = self._value_y(value)
                if prev is not None:
                    painter.drawLine(prev[0], prev[1], x, prev[1])       # held until the next value
                    painter.drawLine(x, prev[1], x, y)
                prev = (x, y)
        if not self.canvas.part.notes:
            painter.setPen(theme.c(theme.TEXT_FAINT))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No notes yet")

    # -- editing -------------------------------------------------------------------
    def _note_near(self, x: int):
        part = self.canvas.part
        if part is None:
            return None
        beat = self.beat_at(x)
        if self.kind in ("velocity", "lift"):
            best, gap = None, 7
            for note in part.notes:
                d = abs(self.x_of(note.start_beat) - x)
                if d <= gap:
                    best, gap = note, d
            return best
        inside = [n for n in part.notes if n.start_beat <= beat <= n.end_beat]
        chosen = [n for n in inside if n.id in self.canvas.selected]
        return (chosen or inside or [None])[0]

    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        part = self.canvas.part
        if part is None:
            return
        note = self._note_near(point.x())
        if event.button() == Qt.MouseButton.RightButton:
            if note is not None and self.kind in mpe.CURVES:
                self.studio.set_note_expression(part.id, note.id, self.kind, [])
                self.edited.emit()
                self.update()
            return
        if self.kind in ("velocity", "lift"):
            self._drag = {"values": {}, "last": point}
            self._paint_bars(point, point)
        elif note is not None:
            self._drag = {"note": note.id, "points": {}, "start": note.start_beat, "end": note.end_beat}
            self._draw_point(point)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            return
        point = event.position().toPoint()
        if "values" in self._drag:
            self._paint_bars(self._drag["last"], point)
            self._drag["last"] = point
        else:
            self._draw_point(point)
        self.update()

    def _paint_bars(self, a: QPoint, b: QPoint) -> None:
        """Every note whose bar lies between a and b gets the value under the line a-b."""
        part = self.canvas.part
        left, right = sorted((a.x(), b.x()))
        for note in part.notes:
            x = self.x_of(note.start_beat)
            if left - 6 <= x <= right + 6:
                t = 0.0 if b.x() == a.x() else (x - a.x()) / (b.x() - a.x())
                y = int(a.y() + max(0.0, min(1.0, t)) * (b.y() - a.y()))
                value = self._value_at(y)
                # Only a preview: the model is changed on release through the studio, so the
                # edit is one undo step and marks the song changed.
                self._drag["values"][note.id] = int(max(1, value)) if self.kind == "velocity" else int(value)

    def _draw_point(self, point: QPoint) -> None:
        d = self._drag
        beat = max(d["start"], min(d["end"], self.beat_at(point.x())))
        grid = max(1e-3, (d["end"] - d["start"]) / 64.0)
        offset = round((beat - d["start"]) / grid) * grid
        d["points"][round(offset, 6)] = self._value_at(point.y())

    def mouseReleaseEvent(self, _event) -> None:
        d, self._drag = self._drag, None
        part = self.canvas.part
        if d is None or part is None:
            return
        if "values" in d and d["values"]:
            self.studio.set_note_velocities(part.id, d["values"], label="velocity" if self.kind == "velocity"
                                            else "release velocity", release=self.kind == "lift")
        elif d.get("points"):
            points = sorted(d["points"].items())
            if points[0][0] > 0:
                points.insert(0, (0.0, points[0][1]))
            self.studio.set_note_expression(part.id, d["note"], self.kind, points)
        self.edited.emit()
        self.update()


class ExpressionPanel(QWidget):
    """The lane with its tabs: Velocity | Glide | Slide | Press | Lift."""

    edited = Signal()

    def __init__(self, canvas, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        tabs = QHBoxLayout()
        tabs.setSpacing(3)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for key, label, tip in LANES:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setProperty("role", "tiny")
            button.setToolTip(tip)
            button.clicked.connect(lambda _c=False, k=key: self.lane.set_kind(k))
            self.group.addButton(button)
            tabs.addWidget(button)
            self.buttons[key] = button
        tabs.addStretch(1)
        from .icons import icon as _icon

        self.fold = QPushButton()
        self.fold.setCheckable(True)
        self.fold.setChecked(True)
        self.fold.setProperty("role", "tiny")
        # A fold control, not a selection: no highlight when it is "on".
        self.fold.setStyleSheet("QPushButton:checked { background: transparent; border-color: transparent; }")
        self.fold.setIcon(_icon("chevron-down", theme.TEXT_DIM))
        self.fold.setAccessibleName("Show the lane")
        self.fold.setToolTip("Show or fold away the velocity and expression lane")
        self.fold.toggled.connect(self._fold)
        tabs.addWidget(self.fold)
        # The tab row never sets the window's minimum width.
        holder = QWidget()
        holder.setLayout(tabs)
        holder.setMinimumWidth(1)
        holder.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        root.addWidget(holder)
        self.lane = ExpressionLane(canvas, self)
        self.lane.edited.connect(self.edited.emit)
        root.addWidget(self.lane, 1)
        self.buttons["velocity"].setChecked(True)

    def set_instrument(self, on: bool) -> None:
        """Glide, Slide, Press and Lift shape an instrument's notes; a sung part has only its velocity."""
        for key, button in self.buttons.items():
            button.setVisible(on or key == "velocity")
        if not on and self.lane.kind != "velocity":
            self.buttons["velocity"].setChecked(True)
            self.lane.set_kind("velocity")

    def sizeHint(self):  # noqa: N802 - Qt naming
        from PySide6.QtCore import QSize

        return QSize(400, LANE_DEFAULT_HEIGHT + 26)

    def _fold(self, shown: bool) -> None:
        from .icons import icon as _icon

        self.lane.setVisible(shown)
        self.fold.setIcon(_icon("chevron-down" if shown else "chevron-up", theme.TEXT_DIM))
