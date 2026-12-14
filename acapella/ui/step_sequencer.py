"""The Steps tab: a step sequencer for a cappella, FL's Channel Rack and step grid.

Rows are sounds -- the built-in beatbox kit, a sampler track's pads (the vocal
sampler's slices) and any instrument track -- and columns are steps. Click a step
to turn it on, drag along a row to paint a run (right-drag rubs out). Under the grid
one lane edits the selected row's steps: velocity, pitch (instrument rows) or the
chance that a step plays on each pass.

Nothing here is stored twice. A step pattern's rows write notes into ordinary
patterns, one per track (see ``core/rack.py``): the piano roll opens them, the song
plays them where they are dropped, and an instrument or pad row's edit reaches the
real-time engine as live MIDI at once. Space plays the pattern on its own, looping,
and an edit made while it loops is heard on the next pass of the playhead.

    Space            play / stop the pattern on its own, looping
    click / drag     turn steps on along a row; right-drag turns them off
    Up / Down        choose a row (the lane under the grid edits it)
    M / S            mute / solo the chosen row
    Ctrl+D           duplicate the pattern
    Ctrl+Return      add the pattern to the song at the playhead
"""
from __future__ import annotations

import time

from PySide6.QtCore import QMimeData, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QFont, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..core import rack as R
from ..core.studio import Studio
from . import theme
from .widgets import ToolStrip

#: The drag payload that drops a step pattern into the arrangement.
MIME = "application/x-strata-step-pattern"

STEP_SIZES = ((4, "1/4"), (8, "1/8"), (16, "1/16"), (32, "1/32"))
STEP_TIPS = {
    4: "Each step is a beat (a quarter note)",
    8: "Each step is half a beat (an eighth note)",
    16: "Each step is a quarter of a beat (a sixteenth note): the usual beat grid",
    32: "Each step is an eighth of a beat (a 32nd note), for fast rolls",
}
LANE_LABELS = {"velocity": "Velocity", "pitch": "Pitch", "probability": "Chance"}
LANE_TIPS = {
    "velocity": "Velocity (V) — how hard each step of the chosen row plays; drag the bars",
    "pitch": "Pitch (P) — each step's note on an instrument row; drag a bar up or down",
    "probability": "Chance (C) — how likely each step is to play on every pass; drag the bars",
}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


from .piano_keys import note_name  # noqa: E402,F401 - the one octave convention (60 = C4)


class _Shared:
    """What the grid and the lane under it agree on: the pattern, the chosen row, the
    lane shown and the step width (so a lane's bar is under its step)."""

    def __init__(self) -> None:
        self.rack_id = ""
        self.row_id = ""
        self.lane = "velocity"
        self.step_w = 26.0
        self.playhead_beat = -1.0
        self.views: list = []

    def update(self) -> None:
        for view in self.views:
            view.update()


class RackGrid(QWidget):
    """The rows and their steps (``part="rows"``), or the lane of the chosen row's step
    values under them (``part="lane"``, its own strip so it is always on screen).
    Both paint from one geometry, shared through :class:`_Shared`."""

    edited = Signal()
    rowChosen = Signal(str)
    rowAuditioned = Signal(str)
    rowMenuRequested = Signal(str, QPoint)

    ROW_H = 28
    HEADER = 20
    NAME_W = 214
    STEP_W = 26
    LANE_H = 76
    GAP = 10
    #: The row header's controls, x ranges inside NAME_W.
    MUTE = (6, 26)
    SOLO = (28, 48)
    VOLUME = (52, 96)
    NAME = (102, 212)

    def __init__(self, studio: Studio, parent: QWidget | None = None, part: str = "rows",
                 shared: _Shared | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.part = part
        self.shared = shared or _Shared()
        self.shared.views.append(self)
        self._drag: dict | None = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip("Steps — click a step to turn it on; drag along a row to paint, right-drag to rub out"
                        if part == "rows" else "Lane — drag across the bars to set the chosen row's steps")
        # A row holds a name and a subtitle: as tall as those two lines are at this display's scale.
        from PySide6.QtGui import QFontMetrics

        two_lines = (QFontMetrics(QFont("Segoe UI", 9, QFont.Weight.DemiBold)).height()
                     + QFontMetrics(QFont("Segoe UI", 7)).height())
        self.ROW_H = max(28, two_lines + 4)
        self.HEADER = max(20, QFontMetrics(QFont("Segoe UI", 7)).height() + 8)

    # shared state, so the grid and its lane never disagree
    rack_id = property(lambda self: self.shared.rack_id, lambda self, v: setattr(self.shared, "rack_id", v))
    row_id = property(lambda self: self.shared.row_id, lambda self, v: setattr(self.shared, "row_id", v))
    lane = property(lambda self: self.shared.lane, lambda self, v: setattr(self.shared, "lane", v))
    STEP_W = property(lambda self: self.shared.step_w)
    playhead_beat = property(lambda self: self.shared.playhead_beat)

    # -- model ---------------------------------------------------------------------
    @property
    def rack(self):
        return self.studio.project.rack_by_id(self.rack_id) if self.rack_id else None

    def rows(self):
        rack = self.rack
        return list(rack.rows) if rack is not None else []

    def row(self):
        return next((r for r in self.rows() if r.id == self.row_id), None)

    # -- geometry --------------------------------------------------------------------
    def beat_w(self) -> float:
        rack = self.rack
        division = rack.division if rack is not None else 16
        return self.STEP_W * division / 4.0

    def x_of_beat(self, beat: float) -> int:
        return int(round(self.NAME_W + beat * self.beat_w()))

    def cell_w(self, row) -> float:
        return R.step_beats(self.rack, row) * self.beat_w()

    def row_top(self, index: int) -> int:
        return self.HEADER + index * self.ROW_H

    def lane_top(self) -> int:
        return 0 if self.part == "lane" else 10 ** 6

    def cell_rect(self, index: int, row, k: int) -> QRect:
        w = self.cell_w(row)
        x = self.NAME_W + k * w
        return QRect(int(round(x)), self.row_top(index), max(4, int(round(x + w)) - int(round(x))), self.ROW_H)

    def sizeHint(self) -> QSize:
        rack = self.rack
        beats = R.length_beats(rack) if rack is not None else 4.0
        rows = self.rows()
        widest = max([beats] + [R.row_steps(rack, r) * R.step_beats(rack, r) for r in rows]) if rack else beats
        height = self.LANE_H if self.part == "lane" else self.HEADER + len(rows) * self.ROW_H + 2
        return QSize(int(self.NAME_W + widest * self.beat_w()) + 2, height)

    def recompute_size(self) -> None:
        self.setMinimumSize(self.sizeHint())
        self.resize(self.sizeHint())
        self.update()

    def hit(self, point) -> tuple[str, int, int] | None:
        """(what, row index, step): what is "mute", "solo", "volume", "name", "cell",
        "lane" (row index -1) or None."""
        x, y = int(point.x()), int(point.y())
        rows = self.rows()
        lane_top = self.lane_top()
        if y >= lane_top and y < lane_top + self.LANE_H and x >= self.NAME_W:
            row = self.row()
            if row is None:
                return None
            k = int((x - self.NAME_W) // self.cell_w(row))
            return ("lane", -1, k) if 0 <= k < R.row_steps(self.rack, row) else None
        if y < self.HEADER:
            return None
        index = (y - self.HEADER) // self.ROW_H
        if not 0 <= index < len(rows):
            return None
        if x < self.NAME_W:
            for what, (a, b) in (("mute", self.MUTE), ("solo", self.SOLO), ("volume", self.VOLUME),
                                 ("name", self.NAME)):
                if a <= x < b:
                    return what, index, -1
            return "name", index, -1
        row = rows[index]
        k = int((x - self.NAME_W) // self.cell_w(row))
        if 0 <= k < R.row_steps(self.rack, row):
            return "cell", index, k
        return None

    # -- painting ----------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        visible = event.rect()
        painter.fillRect(visible, theme.c(theme.BG_DEEP))
        rack = self.rack
        if rack is None:
            painter.end()
            return
        if self.part == "lane":
            self._paint_lane(painter, 0)
            self._paint_playhead(painter)
            painter.end()
            return
        project = self.studio.project
        rows = self.rows()
        per_beat = max(1, rack.division // 4)
        bpb = max(1, int(round(project.score.tempo_map.beats_per_bar(0))))
        colour = QColor(rack.color)

        # beat numbers
        painter.setFont(QFont("Segoe UI", 7))
        beats = int(round(R.length_beats(rack))) + 1
        for b in range(beats):
            x = self.x_of_beat(b)
            bar, beat = divmod(b, bpb)
            painter.setPen(theme.c(theme.TEXT if beat == 0 else theme.TEXT_FAINT))
            if b < R.length_beats(rack) - 1e-9:
                painter.drawText(x + 3, self.HEADER - 6, f"{bar + 1}" if beat == 0 else f"{bar + 1}.{beat + 1}")

        drag = self._drag or {}
        for index, row in enumerate(rows):
            top = self.row_top(index)
            chosen = row.id == self.row_id
            painter.fillRect(0, top, self.NAME_W, self.ROW_H,
                             theme.c(theme.BG_HOVER if chosen else theme.BG_RAISED))
            if chosen:
                painter.fillRect(0, top, 3, self.ROW_H, theme.c(theme.ACCENT))
            self._paint_button(painter, self.MUTE, top, "M", row.mute, theme.WARN)
            self._paint_button(painter, self.SOLO, top, "S", row.solo, theme.PLAY)
            # volume: a small bar
            a, b = self.VOLUME
            bar = QRect(a, top + self.ROW_H // 2 - 3, b - a, 6)
            painter.fillRect(bar, theme.c(theme.BG_DEEP))
            fill = QRect(bar.left(), bar.top(), int(bar.width() * min(1.0, row.volume / 1.5)), bar.height())
            painter.fillRect(fill, theme.c(theme.TEXT_DIM if not row.mute else theme.TEXT_FAINT))
            painter.setPen(QPen(theme.c(theme.TEXT), 1))
            unity = bar.left() + int(bar.width() / 1.5)
            painter.drawLine(unity, bar.top() - 2, unity, bar.bottom() + 2)
            # name
            painter.setPen(theme.c(theme.TEXT if not row.mute else theme.TEXT_FAINT))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            label = row.name or "Row"
            extra = []
            if row.division and row.division != rack.division:
                extra.append(dict(STEP_SIZES).get(row.division, ""))
            if row.steps:
                extra.append(f"{row.steps} steps")
            metrics = painter.fontMetrics()
            text = metrics.elidedText(label, Qt.TextElideMode.ElideRight, self.NAME[1] - self.NAME[0] - 4)
            name_h = painter.fontMetrics().height()
            painter.drawText(QRect(self.NAME[0], top + 1, self.NAME[1] - self.NAME[0], name_h),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            painter.setFont(QFont("Segoe UI", 7))
            painter.setPen(theme.c(theme.TEXT_FAINT))
            kind = {"kit": "beatbox kit", "pad": f"pad · {note_name(row.pitch)}",
                    "instrument": f"instrument · {note_name(row.pitch)}"}[row.kind]
            painter.drawText(QRect(self.NAME[0], top + 1 + name_h, self.NAME[1] - self.NAME[0],
                                   self.ROW_H - name_h - 2),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             " · ".join([kind] + extra))

            on = R.cells(project, rack, row)
            steps = R.row_steps(rack, row)
            held = drag.get("steps", set()) if drag.get("row") == row.id else set()
            step_beats = R.step_beats(rack, row)
            for k in range(steps):
                cell = self.cell_rect(index, row, k)
                if cell.right() < visible.left() or cell.left() > visible.right():
                    continue
                beat = k * step_beats
                shade = theme.BG_RAISED if int(beat + 1e-9) % 2 == 0 else theme.BG_HOVER
                inner = cell.adjusted(1, 2, -1, -2)
                painter.fillRect(inner, theme.c(shade))
                painter.setPen(QPen(theme.c(theme.LINE), 1))
                painter.drawRect(inner.adjusted(0, 0, -1, -1))
                state = (k in on) if k not in held else drag.get("on", True)
                if state:
                    note = on.get(k)
                    level = (note.velocity / 127.0) if note is not None else R.DEFAULT_VELOCITY / 127.0
                    fill = QColor(colour if not row.mute else theme.c(theme.TEXT_FAINT))
                    chance = note.probability if note is not None else 1.0
                    fill.setAlpha(int(110 + 145 * level * (0.45 + 0.55 * chance)))
                    body = inner.adjusted(2, 2, -2, -2)
                    painter.fillRect(body, fill)
                    if chance < 1.0 - 1e-9:
                        painter.setPen(QPen(theme.c(theme.BG_DEEP), 1, Qt.PenStyle.DotLine))
                        painter.drawRect(body.adjusted(0, 0, -1, -1))
                    if row.kind == "instrument" and note is not None and note.pitch != row.pitch \
                            and body.width() >= 18:
                        painter.setPen(theme.c(theme.BG_DEEP))
                        painter.setFont(QFont("Segoe UI", 6))
                        painter.drawText(body, Qt.AlignmentFlag.AlignCenter, note_name(note.pitch))
            # a row that repeats inside the pattern: its later passes, faintly
            if row.steps:
                cycle = steps * step_beats
                t = cycle
                painter.setPen(QPen(theme.c(theme.TEXT_FAINT), 1, Qt.PenStyle.DashLine))
                while t < R.length_beats(rack) - 1e-9:
                    x = self.x_of_beat(t)
                    painter.drawLine(x, top + 4, x, top + self.ROW_H - 4)
                    t += cycle
            painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
            painter.drawLine(0, top + self.ROW_H - 1, self.width(), top + self.ROW_H - 1)

        bottom = self.HEADER + len(rows) * self.ROW_H
        for b in range(beats):
            x = self.x_of_beat(b)
            painter.setPen(QPen(theme.c(theme.GRID_BAR if b % bpb == 0 else theme.GRID), 2 if b % bpb == 0 else 1))
            painter.drawLine(x, self.HEADER, x, bottom)
        self._paint_playhead(painter)
        painter.end()

    def _paint_playhead(self, painter) -> None:
        if self.playhead_beat >= 0:
            x = self.x_of_beat(self.playhead_beat)
            painter.setPen(QPen(theme.c(theme.PLAYHEAD), 2))
            painter.drawLine(x, 0, x, self.height())

    def _paint_button(self, painter, span, top, text, on, colour) -> None:
        a, b = span
        rect = QRect(a, top + 5, b - a, self.ROW_H - 10)
        painter.fillRect(rect, theme.c(colour) if on else theme.c(theme.BG_DEEP))
        painter.setPen(theme.c(theme.BG_DEEP if on else theme.TEXT_DIM))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_lane(self, painter, _per_beat) -> None:
        top = self.lane_top()
        rack, row = self.rack, self.row()
        painter.fillRect(0, top, self.NAME_W, self.LANE_H, theme.c(theme.BG_RAISED))
        painter.setPen(theme.c(theme.TEXT_DIM))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        title = LANE_LABELS[self.lane]
        painter.drawText(QRect(10, top + 4, self.NAME_W - 14, 16),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(theme.c(theme.TEXT_FAINT))
        painter.drawText(QRect(10, top + 20, self.NAME_W - 14, 30),
                         int(Qt.AlignmentFlag.AlignLeft) | int(Qt.TextFlag.TextWordWrap),
                         (row.name if row is not None else "Choose a row") +
                         ("" if row is None or self.lane != "pitch" or row.kind == "instrument"
                          else " · pitch is the pad itself"))
        if row is None or rack is None:
            return
        steps = R.row_steps(rack, row)
        on = R.cells(self.studio.project, rack, row)
        held = (self._drag or {}).get("values", {}) if (self._drag or {}).get("kind") == "lane" else {}
        area_h = self.LANE_H - 10
        for k in range(steps):
            rect = self.cell_rect(0, row, k)
            rect.moveTop(top)
            rect.setHeight(self.LANE_H)
            painter.fillRect(rect.adjusted(1, 0, -1, 0), theme.c(theme.BG))
            note = on.get(k)
            if note is None:
                continue
            value = held.get(k, R.step_value(note, self.lane))
            if self.lane == "velocity":
                frac = value / 127.0
            elif self.lane == "probability":
                frac = float(value)
            else:
                frac = 0.5 + (value - row.pitch) / 24.0
            frac = max(0.02, min(1.0, frac))
            h = int(area_h * frac)
            bar = QRect(rect.left() + 3, top + 5 + area_h - h, max(2, rect.width() - 6), h)
            painter.fillRect(bar, QColor(rack.color))
            if self.lane == "pitch" and rect.width() >= 18:
                painter.setPen(theme.c(theme.TEXT))
                painter.setFont(QFont("Segoe UI", 6))
                painter.drawText(QRect(rect.left(), top + 1, rect.width(), 10), Qt.AlignmentFlag.AlignCenter,
                                 note_name(value))
        if self.lane == "pitch":
            painter.setPen(QPen(theme.c(theme.LINE), 1, Qt.PenStyle.DotLine))
            mid = top + 5 + area_h // 2
            painter.drawLine(self.NAME_W, mid, self.width(), mid)

    def set_playhead(self, beat: float) -> None:
        if abs(beat - self.playhead_beat) > 1e-4:
            self.shared.playhead_beat = beat
            self.shared.update()

    # -- tooltips by region ------------------------------------------------------------------
    def event(self, event):  # noqa: D401 - Qt naming
        if event.type() == event.Type.ToolTip:
            found = self.hit(event.pos())
            tips = {
                "mute": "Mute (M) — silence this row everywhere the pattern plays",
                "solo": "Solo (S) — hear only the soloed rows",
                "volume": "Level — drag to set this row's volume; the tick is full level",
                "name": "Row — click to hear it and choose it; right-click for step size, length and more",
                "cell": "Step — click to turn on or off; drag to paint; right-drag to rub out",
                "lane": "Lane — drag across the bars to set the chosen row's steps",
            }
            QToolTip.showText(event.globalPos(), tips.get(found[0], self.toolTip()) if found else self.toolTip(),
                              self)
            return True
        return super().event(event)

    # -- mouse ---------------------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        found = self.hit(event.position().toPoint())
        rack = self.rack
        if found is None or rack is None:
            return
        what, index, k = found
        rows = self.rows()
        right = event.button() == Qt.MouseButton.RightButton
        if what == "lane":
            row = self.row()
            self._drag = {"kind": "lane", "row": row.id, "values": {}}
            self._lane_drag(event.position().toPoint())
            return
        row = rows[index]
        if what == "name":
            self.choose(row.id)
            if right:
                self.rowMenuRequested.emit(row.id, event.globalPosition().toPoint())
            else:
                self.rowAuditioned.emit(row.id)
            return
        if what in ("mute", "solo"):
            if R.set_row(self.studio, rack.id, row.id, **{what: not getattr(row, what)}):
                self.edited.emit()
            self.shared.update()
            return
        if what == "volume":
            self.choose(row.id)
            self._drag = {"kind": "volume", "row": row.id, "value": row.volume}
            self._volume_drag(event.position().toPoint())
            return
        if what == "cell":
            self.choose(row.id)
            on = not right and k not in R.cells(self.studio.project, rack, row)
            self._drag = {"kind": "cells", "row": row.id, "index": index, "on": on, "steps": {k}}
            if on:
                self.rowAuditioned.emit(row.id)              # hear the step you paint
            self.shared.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        drag = self._drag
        if drag is None:
            return
        point = event.position().toPoint()
        if drag["kind"] == "cells":
            found = self.hit(point)
            if found and found[0] == "cell" and found[1] == drag["index"] and found[2] not in drag["steps"]:
                drag["steps"].add(found[2])
                self.shared.update()
        elif drag["kind"] == "lane":
            self._lane_drag(point)
        elif drag["kind"] == "volume":
            self._volume_drag(point)

    def _lane_drag(self, point) -> None:
        rack, row = self.rack, self.row()
        if row is None:
            return
        k = int((point.x() - self.NAME_W) // self.cell_w(row))
        if not 0 <= k < R.row_steps(rack, row) or k not in R.cells(self.studio.project, rack, row):
            return
        top = self.lane_top() + 5
        frac = 1.0 - (point.y() - top) / float(self.LANE_H - 10)
        frac = max(0.0, min(1.0, frac))
        if self.lane == "velocity":
            value = max(1, int(round(frac * 127)))
        elif self.lane == "probability":
            value = round(frac * 20) / 20.0
        else:
            if row.kind != "instrument":
                return
            value = int(round(row.pitch + (frac - 0.5) * 24))
        self._drag["values"][k] = value
        self.shared.update()

    def _volume_drag(self, point) -> None:
        a, b = self.VOLUME
        frac = max(0.0, min(1.0, (point.x() - a) / float(b - a)))
        self._drag["value"] = round(frac * 1.5, 3)
        row = self.row()
        if row is not None:
            QToolTip.showText(self.mapToGlobal(point), f"Level {int(round(self._drag['value'] * 100))}%", self)

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        drag, self._drag = self._drag, None
        rack = self.rack
        if drag is None or rack is None:
            return
        changed = False
        if drag["kind"] == "cells":
            changed = R.set_steps(self.studio, rack.id, drag["row"], drag["steps"], drag["on"])
        elif drag["kind"] == "lane" and drag["values"]:
            changed = R.set_step_values(self.studio, rack.id, drag["row"], self.lane, drag["values"])
        elif drag["kind"] == "volume":
            changed = R.set_row(self.studio, rack.id, drag["row"], volume=drag["value"])
        if changed:
            self.edited.emit()
        self.shared.update()

    def choose(self, row_id: str) -> None:
        if row_id != self.row_id:
            self.row_id = row_id
            self.rowChosen.emit(row_id)
            self.shared.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        rows = self.rows()
        rack = self.rack
        if not rows or rack is None:
            return super().keyPressEvent(event)
        ids = [r.id for r in rows]
        at = ids.index(self.row_id) if self.row_id in ids else -1
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            at = max(0, min(len(ids) - 1, at + (-1 if key == Qt.Key.Key_Up else 1)))
            self.choose(ids[at])
            return
        row = self.row()
        if row is not None and key in (Qt.Key.Key_M, Qt.Key.Key_S) and not event.modifiers():
            what = "mute" if key == Qt.Key.Key_M else "solo"
            if R.set_row(self.studio, rack.id, row.id, **{what: not getattr(row, what)}):
                self.edited.emit()
            self.shared.update()
            return
        super().keyPressEvent(event)


class StepSequencer(QWidget):
    """Step patterns: make one, paint its rows, hear it loop, drop it into the song."""

    #: Open this pattern (a member of the step pattern) in the piano roll.
    openInPianoRoll = Signal(str)
    #: The song changed (a pattern was added to it).
    placed = Signal(list)
    changed = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self._loading = False
        self.loop = R.LoopAudio(studio)
        #: Milliseconds from the last edit to its sound reaching the audio engine.
        self.last_edit_ms = -1.0
        #: Where the song's playhead is, for "Add to song".
        self.playhead_beat = lambda: float(studio.position_beat or 0.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(6)

        bar = ToolStrip(least=260)
        self.tools = bar
        title = QLabel("Steps")
        title.setProperty("role", "title")
        title.setToolTip("Step sequencer (F6) — rows of sounds by steps, like a drum machine")
        bar.addWidget(title)
        bar.addSpacing(8)
        self.picker = QComboBox()
        self.picker.setMinimumWidth(170)
        self.picker.setToolTip("Pattern — the step pattern you are editing")
        self.picker.currentIndexChanged.connect(self._picked)
        bar.addWidget(self.picker)

        self.new_button = QPushButton("New")
        self.new_button.setToolTip("New pattern — start an empty step pattern with the kit and your instruments")
        self.new_button.clicked.connect(self.new_pattern)
        bar.addWidget(self.new_button)

        menu = QMenu(self)
        self.rename_action = menu.addAction("Rename…", self._rename)
        self.duplicate_action = menu.addAction("Duplicate (Ctrl+D)", self.duplicate)
        menu.addSeparator()
        self.delete_action = menu.addAction("Delete pattern", self._delete)
        more = QToolButton()
        more.setText("⋯")
        more.setToolTip("Pattern menu — rename, duplicate or delete this pattern")
        more.setMenu(menu)
        more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        more.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        bar.addWidget(more)
        bar.addSpacing(10)

        self.steps = QSpinBox()
        self.steps.setRange(R.MIN_STEPS, R.MAX_STEPS)
        self.steps.setSuffix(" steps")
        self.steps.setToolTip("Length — how many steps the pattern has before it repeats (8 to 64)")
        self.steps.valueChanged.connect(self._steps_changed)
        self.steps.installEventFilter(self)                     # its text undo would eat Ctrl+Z
        self.steps.lineEdit().installEventFilter(self)
        bar.addWidget(self.steps)

        self.step_size_box = QComboBox()
        for division, label in STEP_SIZES:
            self.step_size_box.addItem(label, division)
            self.step_size_box.setItemData(self.step_size_box.count() - 1, STEP_TIPS[division], Qt.ItemDataRole.ToolTipRole)
        self.step_size_box.setToolTip("Step size — how long each step is; 1/16 is the usual beat grid")
        self.step_size_box.currentIndexChanged.connect(self._size_changed)
        bar.addWidget(self.step_size_box)

        self.swing = _Swing()
        self.swing.setToolTip("Swing — push every other step late, for a shuffle")
        self.swing.valueChanged.connect(self._swing_moved)
        self._swing_settle = QTimer(self)
        self._swing_settle.setSingleShot(True)
        self._swing_settle.setInterval(300)
        self._swing_settle.timeout.connect(self._commit_swing)
        bar.addWidget(self.swing)
        bar.addStretch(1)

        self.add_row_button = QToolButton()
        self.add_row_button.setText("+ Row ▾")
        self.add_row_button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        self.add_row_button.setToolTip("Add row — a kit drum, a sampler pad or an instrument track")
        self.add_row_menu = QMenu(self)
        self.add_row_menu.aboutToShow.connect(self._fill_add_row)
        self.add_row_button.setMenu(self.add_row_menu)
        self.add_row_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        bar.addWidget(self.add_row_button)

        self.play_button = QPushButton("▶ Play")
        self.play_button.setCheckable(True)
        self.play_button.setToolTip("Play (Space) — loop this pattern on its own; edits are heard as you make them")
        self.play_button.clicked.connect(self.toggle_play)
        bar.addWidget(self.play_button)

        self.place_button = _DragButton(self, "Add to song")
        self.place_button.setToolTip("Add to song (Ctrl+Return) — drop it at the playhead, or drag it onto "
                                     "the arrangement")
        self.place_button.clicked.connect(self.place_at_playhead)
        bar.addWidget(self.place_button)
        root.addWidget(bar)

        self.grid = RackGrid(studio)
        self.grid.edited.connect(self._after_edit)
        self.grid.rowChosen.connect(self._row_chosen)
        self.grid.rowAuditioned.connect(self.audition)
        self.grid.rowMenuRequested.connect(self._row_menu)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.grid)
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.scroll.setToolTip(self.grid.toolTip())
        self._grid_viewport = self.scroll.viewport()
        self._grid_viewport.installEventFilter(self)          # steps fit the room it really has
        root.addWidget(self.scroll, 1)

        # The lane: its own strip, always on screen, scrolled sideways with the grid.
        self.lane_view = RackGrid(studio, part="lane", shared=self.grid.shared)
        self.lane_view.edited.connect(self._after_edit)
        self.lane_scroll = QScrollArea()
        self.lane_scroll.setWidget(self.lane_view)
        self.lane_scroll.setWidgetResizable(False)
        self.lane_scroll.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.lane_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.lane_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.lane_scroll.setFixedHeight(RackGrid.LANE_H + 2)
        self.lane_scroll.setToolTip(self.lane_view.toolTip())
        self.scroll.horizontalScrollBar().valueChanged.connect(self.lane_scroll.horizontalScrollBar().setValue)
        root.addWidget(self.lane_scroll)

        lanes = ToolStrip(least=200)
        self.lane_tools = lanes
        caption = QLabel("Lane")
        caption.setProperty("role", "dim")
        caption.setToolTip("Lane — what the bars under the grid set for the chosen row's steps")
        lanes.addWidget(caption)
        self.lane_group = QButtonGroup(self)
        self.lane_buttons: dict[str, QPushButton] = {}
        for lane in R.LANES:
            button = QPushButton(LANE_LABELS[lane])
            button.setCheckable(True)
            button.setToolTip(LANE_TIPS[lane])
            button.clicked.connect(lambda _on=False, ln=lane: self.set_lane(ln))
            self.lane_group.addButton(button)
            self.lane_buttons[lane] = button
            lanes.addWidget(button)
        self.lane_buttons["velocity"].setChecked(True)
        lanes.addSpacing(12)
        self.piano_button = QPushButton("Open in piano roll")
        self.piano_button.setToolTip("Piano roll (F7) — the chosen row's notes; it is the same pattern")
        self.piano_button.clicked.connect(self.open_row_in_piano_roll)
        lanes.addWidget(self.piano_button)
        lanes.addStretch(1)
        root.addWidget(lanes)
        self.lane_strip = lanes

        self.empty = QWidget()
        empty = QVBoxLayout(self.empty)
        empty.addStretch(1)
        prompt = QLabel("Make a beat with steps")
        prompt.setProperty("role", "title")
        prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(prompt)
        detail = QLabel("Rows of beatbox, sampler and instrument sounds")
        detail.setProperty("role", "dim")
        detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(detail)
        for label in (prompt, detail):          # wrap rather than set the window's minimum width
            label.setWordWrap(True)
            label.setMinimumWidth(1)
        self.empty_new = QPushButton("New pattern")
        self.empty_new.setToolTip("New pattern — start a step pattern with the kit and your instruments")
        self.empty_new.clicked.connect(self.new_pattern)
        empty.addWidget(self.empty_new, 0, Qt.AlignmentFlag.AlignCenter)
        empty.addStretch(1)
        root.addWidget(self.empty, 1)

        self.status = QLabel("")
        self.status.setProperty("role", "dim")
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(1)
        self.status.setToolTip("About this pattern: its rows, its length and where it is in the song")
        root.addWidget(self.status)

        for keys, fn in (("Ctrl+D", self.duplicate), ("Ctrl+Return", self.place_at_playhead),
                         ("V", lambda: self.set_lane("velocity")), ("P", lambda: self.set_lane("pitch")),
                         ("C", lambda: self.set_lane("probability"))):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(fn)

        self._clock = QTimer(self)
        self._clock.setInterval(33)
        self._clock.timeout.connect(self._follow)
        self.refresh()

    # -- which pattern ----------------------------------------------------------------
    def current_rack_id(self) -> str:
        data = self.picker.currentData()
        return str(data) if data else ""

    @property
    def rack(self):
        return self.studio.project.rack_by_id(self.current_rack_id())

    def refresh(self) -> None:
        keep = self.current_rack_id()
        self._loading = True
        self.picker.clear()
        for rack in self.studio.project.racks:
            self.picker.addItem(rack.name, rack.id)
        index = self.picker.findData(keep) if keep else -1
        self.picker.setCurrentIndex(index if index >= 0 else (self.picker.count() - 1 if self.picker.count() else -1))
        self._loading = False
        self._show()

    def set_rack(self, rack_id: str) -> None:
        index = self.picker.findData(rack_id)
        if index >= 0:
            self.picker.setCurrentIndex(index)

    def _picked(self, _index: int) -> None:
        if not self._loading:
            self.stop()
            self._show()

    def _show(self) -> None:
        rack = self.rack
        self.grid.rack_id = rack.id if rack is not None else ""
        if rack is not None and self.grid.row() is None:
            self.grid.row_id = rack.rows[0].id if rack.rows else ""
        enabled = rack is not None
        for widget in (self.steps, self.step_size_box, self.swing, self.add_row_button, self.play_button,
                       self.place_button, self.piano_button, *self.lane_buttons.values()):
            widget.setEnabled(enabled)
        for widget in (self.steps, self.step_size_box, self.swing, self.add_row_button, self.play_button,
                       self.place_button):
            widget.setVisible(enabled)         # an empty page shows New, not settings for nothing
        for action in (self.rename_action, self.duplicate_action, self.delete_action):
            action.setEnabled(enabled)
        for widget in (self.scroll, self.lane_scroll, self.lane_strip):
            widget.setVisible(enabled)
        self.empty.setVisible(not enabled)
        self.grid.setVisible(enabled)
        self.lane_view.setVisible(enabled)
        self._loading = True
        if rack is not None:
            self.steps.setValue(rack.steps)
            self.step_size_box.setCurrentIndex(max(0, self.step_size_box.findData(rack.division)))
            self.swing.set_value(rack.swing * 200.0)
        self._loading = False
        self._fit_steps()
        self._update_row_tools()
        self._update_status()
        if rack is not None:
            # Load and render the pattern's sounds while nobody is waiting (a sampler's file is read
            # and resampled once), so Play and every later edit only swap a cached loop.
            QTimer.singleShot(30, self._warm)

    def _warm(self) -> None:
        rack = self.rack
        if rack is not None and not self.playing:
            try:
                self.loop.render(rack, passes=4)
            except Exception:  # noqa: BLE001 - warming is a courtesy; Play renders anyway
                pass

    def _update_row_tools(self) -> None:
        row = self.grid.row()
        self.lane_buttons["pitch"].setEnabled(row is not None and row.kind == "instrument")
        if self.grid.lane == "pitch" and (row is None or row.kind != "instrument"):
            self.set_lane("velocity")
        self.piano_button.setEnabled(row is not None and self.rack is not None
                                     and R.member(self.studio.project, self.rack, row) is not None)
        self.grid.shared.update()

    def set_lane(self, lane: str) -> None:
        if lane == "pitch" and not self.lane_buttons["pitch"].isEnabled():
            return
        self.grid.lane = lane
        self.lane_buttons[lane].setChecked(True)
        self.grid.shared.update()

    # -- pattern commands ------------------------------------------------------------------
    def new_pattern(self) -> None:
        rack = R.create(self.studio)
        self.refresh()
        self.set_rack(rack.id)
        self.changed.emit()

    def duplicate(self) -> None:
        rack = self.rack
        if rack is None:
            return
        twin = R.duplicate(self.studio, rack.id)
        self.refresh()
        if twin is not None:
            self.set_rack(twin.id)
        self.changed.emit()

    def _rename(self) -> None:
        rack = self.rack
        if rack is None:
            return
        name, ok = QInputDialog.getText(self, "Rename pattern", "Name:", text=rack.name)
        if ok and R.rename(self.studio, rack.id, name):
            self.refresh()
            self.changed.emit()

    def _delete(self) -> None:
        rack = self.rack
        if rack is not None and R.delete(self.studio, rack.id):
            self.stop()
            self.refresh()
            self.changed.emit()

    def _steps_changed(self, value: int) -> None:
        if not self._loading and self.rack is not None and R.set_rack(self.studio, self.rack.id, steps=value):
            self._after_edit()

    def _size_changed(self, _index: int) -> None:
        if not self._loading and self.rack is not None and \
                R.set_rack(self.studio, self.rack.id, division=self.step_size_box.currentData()):
            self._after_edit()

    def _swing_moved(self, _value: float) -> None:
        if not self._loading:
            self._swing_settle.start()

    def _commit_swing(self) -> None:
        if self.rack is not None and R.set_rack(self.studio, self.rack.id, swing=self.swing.value() / 200.0):
            self._after_edit()

    def _fill_add_row(self) -> None:
        self.add_row_menu.clear()
        rack = self.rack
        if rack is None:
            return
        have = {(r.kind, r.track_id, r.pitch) for r in rack.rows}
        groups: dict[str, QMenu] = {}
        for c in R.candidates(self.studio.project):
            if (c.kind, c.track_id, c.pitch) in have or (c.kind == "instrument" and any(
                    r.kind == "instrument" and r.track_id == c.track_id for r in rack.rows)):
                continue
            if c.kind == "pad":
                track = self.studio.project.track_by_id(c.track_id)
                title = track.name if track else "Sampler"
                sub = groups.get(title)
                if sub is None:
                    sub = self.add_row_menu.addMenu(f"{title} pads")
                    groups[title] = sub
                sub.addAction(c.name.split(": ", 1)[-1], lambda cc=c: self._add_row(cc))
            else:
                self.add_row_menu.addAction(c.name, lambda cc=c: self._add_row(cc))
        if self.add_row_menu.isEmpty():
            none = self.add_row_menu.addAction("Every sound is already a row")
            none.setEnabled(False)

    def _add_row(self, candidate) -> None:
        row = R.add_row(self.studio, self.current_rack_id(), candidate)
        if row is not None:
            self.grid.row_id = row.id
            self._after_edit()

    def _row_menu(self, row_id: str, where: QPoint) -> None:
        rack = self.rack
        row = next((r for r in rack.rows if r.id == row_id), None) if rack else None
        if row is None:
            return
        menu = QMenu(self)
        size = menu.addMenu("Step size")
        for division, label in ((0, f"Same as the pattern ({dict(STEP_SIZES)[rack.division]})"),) + STEP_SIZES:
            action = size.addAction(label, lambda d=division: self._set_row(row.id, division=d))
            action.setCheckable(True)
            action.setChecked(row.division == division)
        length = menu.addMenu("Row length")
        for steps in (0, 3, 4, 5, 6, 7, 8, 12, 16):
            label = "Whole pattern" if steps == 0 else f"{steps} steps, then repeat"
            action = length.addAction(label, lambda s=steps: self._set_row(row.id, steps=s))
            action.setCheckable(True)
            action.setChecked(row.steps == steps)
        if row.kind == "instrument":
            menu.addAction(f"Base note ({note_name(row.pitch)})…", lambda: self._ask_pitch(row.id, row.pitch))
        menu.addAction("Rename row…", lambda: self._rename_row(row.id, row.name))
        menu.addSeparator()
        piano = menu.addAction("Open in piano roll", lambda: self.open_row_in_piano_roll(row.id))
        piano.setEnabled(R.member(self.studio.project, rack, row) is not None)
        menu.addAction("Remove row", lambda: self._remove_row(row.id))
        menu.exec(where)

    def _set_row(self, row_id: str, **changes) -> None:
        if R.set_row(self.studio, self.current_rack_id(), row_id, **changes):
            self._after_edit()

    def _ask_pitch(self, row_id: str, pitch: int) -> None:
        value, ok = QInputDialog.getInt(self, "Base note", "MIDI note (60 is middle C):", pitch, 0, 127)
        if ok:
            self._set_row(row_id, pitch=value)

    def _rename_row(self, row_id: str, name: str) -> None:
        value, ok = QInputDialog.getText(self, "Rename row", "Name:", text=name)
        if ok and value.strip():
            self._set_row(row_id, name=value.strip())

    def _remove_row(self, row_id: str) -> None:
        if R.remove_row(self.studio, self.current_rack_id(), row_id):
            if self.grid.row_id == row_id:
                self.grid.row_id = ""
            self._show()
            self._after_edit()

    def open_row_in_piano_roll(self, row_id: str = "") -> None:
        rack = self.rack
        row = next((r for r in rack.rows if r.id == (row_id or self.grid.row_id)), None) if rack else None
        pattern = R.member(self.studio.project, rack, row) if row is not None else None
        if pattern is not None:
            self.openInPianoRoll.emit(pattern.id)

    # -- the song -------------------------------------------------------------------------------
    #: Where the last "Add to song" went ("Vocal percussion and Keys at bar 5").
    last_place = ""

    def place_at_playhead(self) -> list[str]:
        """At the playhead -- or the first bar after it where it covers no block already there."""
        rack = self.rack
        if rack is None:
            return []
        return self.place(R.free_start(self.studio.project, rack, self.playhead_beat()))

    def place(self, beat: float) -> list[str]:
        rack = self.rack
        if rack is None:
            return []
        made = R.place(self.studio, rack.id, beat)
        self.last_place = R.where(self.studio.project, made) if made else ""
        if made:
            self.placed.emit(made)
            self.changed.emit()
        self._update_status()
        if self.last_place:
            self.status.setText(f"Added to {self.last_place}. Ctrl+Z takes it back.")
        return made

    # -- hearing it --------------------------------------------------------------------------------
    def audition(self, row_id: str) -> None:
        rack = self.rack
        row = next((r for r in rack.rows if r.id == row_id), None) if rack else None
        if row is None:
            return
        try:
            if row.kind == "kit":
                from ..dsp.patterns import PITCH_KIT

                lane = PITCH_KIT[row.pitch]
                pattern = R.member(self.studio.project, rack, row)
                voices = self.studio.renderer.pattern_voices(pattern) if pattern is not None else {}
                if lane in voices:
                    self.studio.engine.preview(voices[lane])
                else:
                    from ..dsp import drums

                    self.studio.engine.preview(drums.voice(lane, self.studio.renderer.sample_rate))
            elif row.kind == "pad" and hasattr(self.studio, "audition_pad"):
                self.studio.audition_pad(row.track_id, row.pitch)     # the sampler's own pad, either engine
            else:
                self.studio.playback.audition(row.pitch, track_id=row.track_id)
        except Exception:  # noqa: BLE001 - hearing a row is a courtesy, never an error
            pass

    @property
    def playing(self) -> bool:
        src = self.studio.playback.source
        return bool(src is not None and src.playing and src.meta.get("rack_id") == self.current_rack_id()
                    and self.current_rack_id())

    def toggle_play(self) -> None:
        if self.playing:
            self.stop()
        else:
            self.play()

    def play(self, from_beat: float | None = None) -> bool:
        rack = self.rack
        if rack is None:
            self.play_button.setChecked(False)
            return False
        audio, sr, seconds = self.loop.render(rack, passes=4)
        beats = R.length_beats(rack)
        playback = self.studio.playback
        playback.load_source(rack.name, audio, sr, loop=True, units_per_second=beats / max(1e-6, seconds),
                             rack_id=rack.id, beats=beats)
        playback.play_source(from_beat if from_beat is not None else 0.0)
        self._playing_rack_id = rack.id
        self.play_button.setChecked(True)
        self.play_button.setText("■ Stop")
        self._clock.start()
        return True

    def stop(self) -> None:
        # By ownership, not by the picker: _picked calls this after the picker has moved on,
        # when `playing` (which compares with the picker's rack) is already False.
        src = self.studio.playback.source
        owned = getattr(self, "_playing_rack_id", "")
        if self.playing or (src is not None and src.playing and owned and src.meta.get("rack_id") == owned):
            self.studio.playback.stop_source()
        self._playing_rack_id = ""
        self.play_button.setChecked(False)
        self.play_button.setText("▶ Play")
        self._clock.stop()
        self.grid.set_playhead(-1.0)

    def _follow(self) -> None:
        if not self.playing:
            self.stop()
            return
        rack = self.rack
        beats = R.length_beats(rack)
        self.grid.set_playhead(self.studio.playback.source_position() % beats)

    def _relive(self) -> None:
        """An edit while the pattern loops: render the changed tracks, swap the loop under
        the playhead. Instrument and pad rows also reach the real-time engine as live MIDI
        through the patterns they write (Studio.request_render)."""
        t0 = time.perf_counter()
        rack = self.rack
        position = self.studio.playback.source_position() % R.length_beats(rack)
        self.play(position)
        self.last_edit_ms = (time.perf_counter() - t0) * 1000.0

    def _fit_steps(self) -> None:
        """Steps as wide as the room allows (22-44 px), so a short pattern fills the view
        and a 64-step one scrolls."""
        rack = self.rack
        if rack is not None:
            room = self.scroll.viewport().width() - RackGrid.NAME_W - 12
            self.grid.shared.step_w = float(max(22.0, min(44.0, room / max(1, rack.steps))))
        self.grid.recompute_size()
        self.lane_view.recompute_size()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt naming
        if event.type() == event.Type.ShortcutOverride and watched in (self.steps, self.steps.lineEdit()) and (
                event.matches(QKeySequence.StandardKey.Undo) or event.matches(QKeySequence.StandardKey.Redo)):
            event.ignore()                     # not the box's own text undo: the song's
            return True
        if event.type() == event.Type.KeyPress and watched in (self.steps, self.steps.lineEdit()):
            # If the key still reaches the box, it is the song's undo, not the box's text undo.
            if event.matches(QKeySequence.StandardKey.Undo):
                self.studio.undo()
                return True
            if event.matches(QKeySequence.StandardKey.Redo):
                self.studio.redo()
                return True
        if watched is getattr(self, "_grid_viewport", None) and event.type() == event.Type.Resize:
            self._fit_steps()
        return super().eventFilter(watched, event)

    def _row_chosen(self, row_id: str) -> None:
        rows = [r.id for r in self.grid.rows()]
        if row_id in rows:
            top = self.grid.row_top(rows.index(row_id))
            self.scroll.ensureVisible(self.scroll.horizontalScrollBar().value() + 10, top + self.grid.ROW_H // 2,
                                      0, self.grid.ROW_H)
        self._update_row_tools()

    def _after_edit(self) -> None:
        if self.playing:
            self._relive()
        self._fit_steps()
        self._update_row_tools()
        self._update_status()
        self.changed.emit()

    def _update_status(self) -> None:
        rack = self.rack
        if rack is None:
            self.status.setText("")
            return
        project = self.studio.project
        on = sum(len(R.cells(project, rack, r)) for r in rack.rows)
        pids = set(rack.members.values())
        placed = len({round(c.start_beat, 3) for c in project.pattern_clips if c.pattern_id in pids})
        where = "not in the song yet" if not placed else ("in the song once" if placed == 1
                                                          else f"in the song {placed} times")
        self.status.setText(f"{len(rack.rows)} rows · {on} steps on · {rack.steps} steps of "
                            f"{dict(STEP_SIZES)[rack.division]} · {where}")


class _Swing(QWidget):
    """"Swing", a short slider and its value right beside it (0-100 %)."""

    from PySide6.QtCore import Signal as _Signal

    valueChanged = _Signal(float)

    def __init__(self) -> None:
        super().__init__()
        from PySide6.QtWidgets import QHBoxLayout, QSlider

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        name = QLabel("Swing")
        name.setProperty("role", "dim")
        row.addWidget(name)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setFixedWidth(110)
        row.addWidget(self.slider)
        self.readout = QLabel("0 %")
        self.readout.setMinimumWidth(self.readout.fontMetrics().horizontalAdvance("100 %") + 4)
        row.addWidget(self.readout)
        self.slider.valueChanged.connect(self._moved)

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt naming
        super().setToolTip(text)
        self.slider.setToolTip(text)

    def _moved(self, value: int) -> None:
        self.readout.setText(f"{value} %")
        self.valueChanged.emit(float(value))

    def value(self) -> float:
        return float(self.slider.value())

    def set_value(self, value: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(value)))
        self.slider.blockSignals(False)
        self.readout.setText(f"{int(round(value))} %")


class _DragButton(QPushButton):
    """A button that is also a drag handle: click to add at the playhead, drag onto the
    arrangement to drop the pattern where you let go."""

    def __init__(self, owner: StepSequencer, text: str) -> None:
        super().__init__(text)
        self.owner = owner
        self._press: QPoint | None = None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._press is not None and (event.position().toPoint() - self._press).manhattanLength() > 10 \
                and self.owner.current_rack_id():
            self._press = None
            self.setDown(False)
            drag = QDrag(self)
            data = QMimeData()
            data.setData(MIME, self.owner.current_rack_id().encode())
            data.setText(self.owner.rack.name if self.owner.rack else "")
            drag.setMimeData(data)
            drag.exec(Qt.DropAction.CopyAction)
            return
        super().mouseMoveEvent(event)
