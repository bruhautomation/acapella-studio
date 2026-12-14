"""The Beat Box tab: beatbox a loop, fix it by hand, paint it into the song.

The grid *is* the pattern, and the pattern is shared. Every block of it in the
playlist plays whatever this grid says -- FL Studio's model, and the point of it:
fix the hi-hats once and every bar using the pattern is fixed. To vary one bar
on its own, right-click its block in the arrangement and make it unique.

Quantizing is shown rather than hidden. Each cell says which step a hit belongs
to, and a thin mark inside it shows where the hit will actually *sound* -- off
the cell's edge by however much swing and a partial strength leave it. So
turning the strength down visibly lets the performance back in.
"""
from __future__ import annotations

from bisect import bisect_right

import numpy as np

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.studio import Studio
from ..dsp import drums
from ..dsp.patterns import cell_of, cells, in_span, loop_position
from . import theme
from .widgets import ParamSlider, ToolStrip

#: Grids a pattern can use, as notes to a whole note.
DIVISIONS = (
    (4, "Quarter notes"),
    (8, "Eighth notes"),
    (16, "Sixteenth notes"),
    (32, "32nd notes"),
)

#: What each grid choice means, for the grid pickers' item tooltips.
DIVISION_TIPS = {
    4: "One step per beat (quarter notes, crotchets)",
    8: "Two steps per beat (eighth notes, quavers)",
    16: "Four steps per beat (sixteenth notes, semiquavers): the usual beatbox grid",
    32: "Eight steps per beat (32nd notes), for very fast fills",
}

#: How long the grid sliders wait for the hand to stop before committing. One
#: drag of a slider is one undo step, not one per pixel of travel.
SETTLE_MS = 350


#: A transcribed hit less sure than this of its sound is marked for a second look.
UNSURE = 0.5

#: Smallest a column may be drawn, in pixels: a beat cut into 32nds widens
#: rather than shrinking its cells to slivers.
MIN_CELL = 16

#: The grids one beat can be given on its own, for the header's menu.
BEAT_GRID_CHOICES = (
    (None, "Same as the pattern"),
    (3, "Triplets (3 to the beat)"),
    (4, "Sixteenths (4 to the beat)"),
    (6, "Triplet sixteenths (6 to the beat)"),
    (8, "32nds (8 to the beat), for fast fills"),
)

#: A colour per kind of sound, so a kit of nine reads at a glance.
CATEGORY_COLOURS = {
    "kick": "#e0734f", "snare": "#e2b04a", "clap": "#d98fd0", "rim": "#c9a27a",
    "hat": "#5fc2c0", "open_hat": "#4f9fd6", "click": "#9aa6b8",
    "bass": "#8f7cf0", "tone": "#b18cf0",
}

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def note_label(midi: float) -> str:
    m = int(round(midi))
    return f"{_NOTE_NAMES[m % 12]}{m // 12 - 1}"


class StepGrid(QWidget):
    """Your sounds down the side, the beat across. Click a cell to paint, drag
    for a run.

    The rows are the pattern's own sounds -- as many as the beatbox take had,
    a hummed bass line among them -- and the columns follow each beat's grid:
    a beat of triplets is cut in three, a 32nd-note fill in eight, every
    other beat by the pattern's grid. A beat is always the same width, so a
    triplet's cells are wider than a sixteenth's.

    A drag stays in the sound it started on and commits once, on release, as
    one undo step. While it is held, the cells it has crossed are drawn as they
    will be, so a run can be seen before it is committed. Right-click a
    sound's name, a hit, or the beat numbers for everything else.
    """

    laneAuditioned = Signal(str)
    edited = Signal()
    #: Right-clicks, with where the menu should open: (sound, point) ...
    laneMenuRequested = Signal(str, QPoint)
    #: ... (sound, column, point) on a cell ...
    cellMenuRequested = Signal(str, int, QPoint)
    #: ... and (beat, point) on the beat numbers.
    beatMenuRequested = Signal(int, QPoint)
    #: The wheel over a note of a pitched sound: (sound, column, semitones).
    noteNudged = Signal(str, int, int)

    LANE_HEIGHT = 38
    LABEL_WIDTH = 112
    STEP_WIDTH = 26
    HEADER = 18

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.pattern_id = ""
        self._drag: dict | None = None
        self._geo_key = None
        self._geo: tuple = ()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(
            "Click a cell to paint a hit, click it again to rub it out · drag "
            "along a sound to paint a run · click a sound's name to hear it · "
            "right-click a name, a hit or a beat number for more"
        )

    # -- the pattern -----------------------------------------------------
    @property
    def pattern(self):
        return self.studio.project.pattern_by_id(self.pattern_id) if self.pattern_id else None

    def lanes(self) -> list[str]:
        pattern = self.pattern
        return pattern.lane_ids() if pattern is not None else list(drums.LANES)

    def _geometry(self) -> tuple[list[tuple[float, float]], list[float], float]:
        """(columns, their starts, pixels a beat), worked out once per shape."""
        pattern = self.pattern
        if pattern is None:
            key = None
        else:
            key = (pattern.id, pattern.length_beats, pattern.grid_division,
                   tuple(sorted((pattern.beat_grids or {}).items())))
        if key != self._geo_key or not self._geo:
            if pattern is None:
                columns = [(k * 0.25, (k + 1) * 0.25) for k in range(16)]
                width = float(self.STEP_WIDTH * 4)
            else:
                columns = cells(pattern)
                per = max(1, int(round(pattern.grid_division / 4)))
                most = max((int(v) for v in (pattern.beat_grids or {}).values()), default=0)
                width = float(max(self.STEP_WIDTH * per, MIN_CELL * most))
            self._geo = (columns, [a for a, _b in columns], width)
            self._geo_key = key
        return self._geo

    def columns(self) -> list[tuple[float, float]]:
        return self._geometry()[0]

    def steps(self) -> int:
        return len(self.columns())

    def steps_per_beat(self) -> int:
        pattern = self.pattern
        division = pattern.grid_division if pattern is not None else 16
        return max(1, int(round(division / 4)))

    def beats_per_bar(self) -> int:
        pattern = self.pattern
        return max(1, int(round(pattern.beats_per_bar))) if pattern is not None else 4

    def beat_width(self) -> float:
        return self._geometry()[2]

    def x_of(self, beat: float) -> int:
        return self.LABEL_WIDTH + int(round(float(beat) * self.beat_width()))

    def beat_at_x(self, x: float) -> float:
        return (float(x) - self.LABEL_WIDTH) / max(1e-6, self.beat_width())

    def is_on(self, lane: str, step: int) -> bool:
        pattern = self.pattern
        return bool(pattern is not None and self.studio.hits_on_step(pattern, lane, step))

    def velocity_at(self, lane: str, step: int) -> float:
        pattern = self.pattern
        if pattern is None:
            return 0.0
        hits = self.studio.hits_on_step(pattern, lane, step)
        return max((h.velocity for h in hits), default=0.0)

    def hits_at(self, lane: str, step: int) -> list:
        pattern = self.pattern
        if pattern is None:
            return []
        return self.studio.hits_on_step(pattern, lane, step, self.columns())

    @staticmethod
    def hit_map(pattern, columns=None) -> dict[tuple[str, int], float]:
        """Which cells are painted, and how loud, from one walk of the hits.

        ``is_on`` and ``velocity_at`` each scan the whole of ``pattern.hits``,
        so asking them per cell cost lanes × steps × hits: 64 ms a frame on an
        ordinary 4-bar sixteenth-note loop, and 3.2 s at 16 bars of 32nds --
        both of which the Bars box and the grid combo offer side by side. One
        walk is O(hits + lanes × steps) instead.

        A cell is on when it is *in* the map, not when its value is non-zero:
        a hit recorded at zero velocity is still a hit, which is what the
        ``max(..., default=0.0)`` reading it used to lose.
        """
        if pattern is None:
            return {}
        columns = columns if columns is not None else cells(pattern)
        out: dict[tuple[str, int], float] = {}
        for hit in pattern.hits:
            if not in_span(pattern, hit.beat):
                continue
            cell = (hit.lane, cell_of(pattern, hit.beat, columns))
            level = float(hit.velocity)
            if level > out.get(cell, -1.0):
                out[cell] = level
        return out

    @staticmethod
    def unsure_cells(pattern, columns=None) -> set[tuple[str, int]]:
        """Cells holding a hit the transcriber was not sure was that sound."""
        if pattern is None:
            return set()
        columns = columns if columns is not None else cells(pattern)
        return {(h.lane, cell_of(pattern, h.beat, columns)) for h in pattern.hits
                if h.confidence < UNSURE and in_span(pattern, h.beat)}

    def _notes(self, pattern, columns) -> dict[tuple[str, int], tuple[float, float]]:
        """For pitched sounds: each painted cell's note (MIDI) and length (beats)."""
        out: dict[tuple[str, int], tuple[float, float]] = {}
        for lane in pattern.lane_ids():
            row = pattern.lane(lane)
            if row is None or not row.pitched:
                continue
            sound = pattern.sound_for(lane)
            base = float(sound.base_pitch) if sound is not None and sound.base_pitch else \
                drums.VOICE_PITCH.get(drums.fallback(row.category), 48.0)
            for hit in pattern.hits:
                if hit.lane == lane and in_span(pattern, hit.beat):
                    out[(lane, cell_of(pattern, hit.beat, columns))] = (
                        base + float(hit.pitch), float(hit.length))
        return out

    # -- geometry ----------------------------------------------------------
    def sizeHint(self) -> QSize:
        pattern = self.pattern
        length = pattern.length_beats if pattern is not None else 4.0
        return QSize(
            self.x_of(length) + 1,
            self.HEADER + len(self.lanes()) * self.LANE_HEIGHT + 1,
        )

    def recompute_size(self) -> None:
        self.setMinimumSize(self.sizeHint())
        self.resize(self.sizeHint())
        self.update()

    def cell_rect(self, lane_index: int, step: int) -> QRect:
        start, end = self._geometry()[0][step]
        left = self.x_of(start)
        return QRect(left, self.HEADER + lane_index * self.LANE_HEIGHT,
                     self.x_of(end) - left, self.LANE_HEIGHT)

    def _column_at(self, x: float) -> int:
        columns, starts, _width = self._geometry()
        beat = self.beat_at_x(x)
        if beat < 0 or not columns or beat >= columns[-1][1]:
            return -1
        return max(0, bisect_right(starts, beat + 1e-9) - 1)

    def cell_at(self, point) -> tuple[str, int] | None:
        x, y = int(point.x()), int(point.y())
        if x < self.LABEL_WIDTH or y < self.HEADER:
            return None
        lanes = self.lanes()
        lane = (y - self.HEADER) // self.LANE_HEIGHT
        step = self._column_at(x)
        if not (0 <= lane < len(lanes) and step >= 0):
            return None
        return lanes[lane], step

    def lane_label_at(self, point) -> str | None:
        x, y = int(point.x()), int(point.y())
        if x >= self.LABEL_WIDTH or y < self.HEADER:
            return None
        lanes = self.lanes()
        lane = (y - self.HEADER) // self.LANE_HEIGHT
        return lanes[lane] if 0 <= lane < len(lanes) else None

    def beat_at_header(self, point) -> int | None:
        x, y = int(point.x()), int(point.y())
        pattern = self.pattern
        if pattern is None or y >= self.HEADER or x < self.LABEL_WIDTH:
            return None
        beat = int(self.beat_at_x(x))
        return beat if 0 <= beat < int(round(pattern.length_beats)) else None

    # -- painting ------------------------------------------------------------
    def _preview(self) -> dict[tuple[str, int], bool]:
        drag = self._drag
        if drag is None:
            return {}
        return {(drag["lane"], step): drag["on"] for step in drag["steps"]}

    def visible_steps(self, visible: QRect, steps: int) -> tuple[int, int]:
        """The first and last column a dirty rect covers, as a closed range.

        The grid is 13425 px wide at the sizes the Bars box and the grid combo
        offer between them, and every cell of it used to be painted whether it
        was on screen or not. ``last < first`` means the rect is all label
        column, and nothing needs drawing.
        """
        starts = self._geometry()[1]
        first_beat = self.beat_at_x(max(visible.left(), self.LABEL_WIDTH))
        last_beat = self.beat_at_x(visible.right())
        if visible.right() < self.LABEL_WIDTH:
            return 0, -1
        first = max(0, bisect_right(starts, first_beat + 1e-9) - 1)
        last = min(steps - 1, max(0, bisect_right(starts, last_beat - 1e-9) - 1))
        return int(first), int(last)

    def _lane_subtitle(self, pattern, lane: str) -> str:
        category = pattern.lane_category(lane) if pattern is not None else lane
        row = pattern.lane(lane) if pattern is not None else None
        if row is not None and row.pitched:
            # A Bass row added from "Add a sound" was never hummed.
            hummed = pattern.sound_for(lane) is not None
            return "♪ hummed, with notes" if hummed else "♪ with notes"
        return drums.MOUTH.get(category, drums.label(category).lower())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        visible = event.rect()
        painter.fillRect(visible, theme.c(theme.BG_DEEP))
        pattern = self.pattern
        columns = self.columns()
        steps = len(columns)
        per_bar = self.beats_per_bar()
        colour = QColor(pattern.color if pattern is not None else theme.ACCENT)
        preview = self._preview()
        painted = self.hit_map(pattern, columns)
        unsure = self.unsure_cells(pattern, columns)
        notes = self._notes(pattern, columns) if pattern is not None else {}
        grids = (pattern.beat_grids or {}) if pattern is not None else {}
        first_step, last_step = self.visible_steps(visible, steps)
        lanes = self.lanes()
        length = columns[-1][1] if columns else 0.0

        # The beat numbers, and which beats have a grid of their own.
        painter.setFont(QFont("Segoe UI", 7))
        first_beat = max(0, int(self.beat_at_x(visible.left())) - 1)
        last_beat = min(int(np.ceil(length)), int(self.beat_at_x(visible.right())) + 1)
        for beat in range(first_beat, last_beat):
            bar, in_bar = divmod(beat, per_bar)
            x = self.x_of(beat)
            painter.setPen(theme.c(theme.TEXT if in_bar == 0 else theme.TEXT_FAINT))
            label = f"{bar + 1}" if in_bar == 0 else f"{bar + 1}.{in_bar + 1}"
            painter.drawText(x + 3, self.HEADER - 5, label)
            own = grids.get(beat)
            if own:
                painter.setPen(theme.c(theme.ACCENT))
                tag = {3: "×3", 6: "×6", 8: "×8", 4: "×4"}.get(int(own), f"×{own}")
                painter.drawText(QRect(x, 0, int(self.beat_width()) - 3, self.HEADER - 1),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, tag)

        for index, lane in enumerate(lanes):
            top = self.HEADER + index * self.LANE_HEIGHT
            category = pattern.lane_category(lane) if pattern is not None else lane
            painter.fillRect(0, top, self.LABEL_WIDTH, self.LANE_HEIGHT,
                             theme.c(theme.BG_RAISED))
            painter.fillRect(0, top + 3, 4, self.LANE_HEIGHT - 6,
                             QColor(CATEGORY_COLOURS.get(category, theme.ACCENT)))
            painter.setPen(theme.c(theme.TEXT))
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
            name = pattern.lane_name(lane) if pattern is not None else drums.label(lane)
            painter.drawText(QRect(10, top + 3, self.LABEL_WIDTH - 12, 17),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
            painter.setPen(theme.c(theme.TEXT_FAINT))
            painter.setFont(QFont("Segoe UI", 7))
            painter.drawText(QRect(10, top + 20, self.LABEL_WIDTH - 12, 14),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             self._lane_subtitle(pattern, lane))

            for step in range(first_step, last_step + 1):
                cell = self.cell_rect(index, step).adjusted(1, 1, -1, -1)
                beat = int(np.floor(columns[step][0] + 1e-9))
                shade = theme.BG if beat % 2 == 0 else theme.BG_RAISED
                painter.fillRect(cell, theme.c(shade))
                held = preview.get((lane, step))
                on = ((lane, step) in painted) if held is None else held
                if not on:
                    continue
                level = painted.get((lane, step), 0.0) or 1.0
                fill = QColor(colour)
                fill.setAlpha(int(95 + 160 * min(1.0, level)))
                inner = cell.adjusted(2, 3, -2, -3)
                painter.fillRect(inner, fill)
                # How hard: a bar up the left edge of the hit, full height at full.
                tall = max(2, int(inner.height() * min(1.0, level)))
                painter.fillRect(inner.left(), inner.bottom() - tall + 1, 2, tall,
                                 theme.c(theme.TEXT))
                if (lane, step) in unsure:
                    # The transcriber was not sure this was this sound: look again.
                    painter.setPen(QPen(theme.c(theme.WARN), 1,
                                        Qt.PenStyle.DashLine))
                    painter.drawRect(inner.adjusted(0, 0, -1, -1))
                    painter.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
                    painter.drawText(inner.adjusted(0, 0, -2, 0),
                                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, "?")
                note = notes.get((lane, step))
                if note is not None:
                    midi, held_for = note
                    if held_for > 0:
                        end = self.x_of(columns[step][0] + held_for)
                        painter.fillRect(inner.left(), inner.bottom() - 2,
                                         max(2, end - inner.left()), 3, QColor(colour).lighter(150))
                    painter.setPen(theme.c(theme.TEXT))
                    painter.setFont(QFont("Segoe UI", 6))
                    painter.drawText(inner.adjusted(3, 0, 0, 0),
                                     Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                                     note_label(midi))

            painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
            painter.drawLine(0, top + self.LANE_HEIGHT - 1, self.width(),
                             top + self.LANE_HEIGHT - 1)

        # A line at each beat, a heavier one at each bar, and one closing the pattern.
        for beat in range(first_beat, last_beat + 1):
            x = self.x_of(beat)
            if beat % per_bar == 0 or beat >= length - 1e-9:
                painter.setPen(QPen(theme.c(theme.GRID_BAR), 2))
            else:
                painter.setPen(QPen(theme.c(theme.GRID), 1))
            painter.drawLine(x, self.HEADER, x, self.height())

        # Where each hit will really sound, which quantizing and swing decide.
        if pattern is not None:
            rows = {lane: i for i, lane in enumerate(lanes)}
            painter.setPen(QPen(theme.c(theme.PLAYHEAD, 210), 1))
            for hit in pattern.hits:
                index = rows.get(hit.lane)
                if index is None or not in_span(pattern, hit.beat):
                    continue
                x = self.x_of(loop_position(pattern, hit.beat))
                if not (visible.left() - 2 <= x <= visible.right() + 2):
                    continue
                top = self.HEADER + index * self.LANE_HEIGHT
                painter.drawLine(x, top + 5, x, top + self.LANE_HEIGHT - 6)
        if self.playhead_beat >= 0 and pattern is not None:
            # The pattern's own playhead, while it plays on its own.
            x = self.x_of(self.playhead_beat)
            painter.setPen(QPen(theme.c(theme.PLAYHEAD), 2))
            painter.drawLine(x, 0, x, self.height())
        painter.end()

    #: Where the pattern's own playback is, in its beats (-1: not playing).
    playhead_beat = -1.0

    def set_playhead(self, beat: float) -> None:
        if abs(beat - self.playhead_beat) > 1e-4:
            self.playhead_beat = beat
            self.update()

    # -- mouse ---------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        if event.button() == Qt.MouseButton.RightButton:
            where = self.mapToGlobal(point)
            lane = self.lane_label_at(point)
            if lane is not None and self.pattern is not None:
                self.laneMenuRequested.emit(lane, where)
                return
            beat = self.beat_at_header(point)
            if beat is not None:
                self.beatMenuRequested.emit(beat, where)
                return
            cell = self.cell_at(point)
            if cell is not None and self.pattern is not None:
                self.cellMenuRequested.emit(cell[0], cell[1], where)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        lane = self.lane_label_at(point)
        if lane is not None:
            self.laneAuditioned.emit(lane)
            return
        cell = self.cell_at(point)
        if cell is None or self.pattern is None:
            return
        lane, step = cell
        # The first cell decides the whole run: pressing an empty cell paints,
        # pressing a painted one rubs out, so a drag never flickers between.
        self._drag = {"lane": lane, "on": not self.is_on(lane, step), "steps": {step}}
        if self._drag["on"]:
            self.laneAuditioned.emit(lane)          # hear the hit you are painting
        self._repaint_cell(lane, step)

    def wheelEvent(self, event) -> None:
        """Over a note of a hummed line, the wheel moves it a semitone (Shift: an
        octave). Anywhere else it scrolls, as it always did."""
        pattern = self.pattern
        cell = self.cell_at(event.position().toPoint())
        row = pattern.lane(cell[0]) if pattern is not None and cell is not None else None
        if row is None or not row.pitched or not self.hits_at(*cell):
            super().wheelEvent(event)
            return
        notches = event.angleDelta().y() // 120 or (1 if event.angleDelta().y() > 0 else -1)
        octave = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.noteNudged.emit(cell[0], cell[1], int(notches) * (12 if octave else 1))
        event.accept()

    def _repaint_cell(self, lane: str, step: int) -> None:
        """Invalidate one cell rather than the whole grid.

        Crossing a cell mid-drag changes that cell and nothing else, and a
        plain ``update()`` asked Qt to repaint all 4 × 512 of them.
        """
        lanes = self.lanes()
        if lane in lanes:
            self.update(self.cell_rect(lanes.index(lane), step))

    def mouseMoveEvent(self, event) -> None:
        if self._drag is None:
            return
        cell = self.cell_at(event.position().toPoint())
        if cell is not None and cell[0] == self._drag["lane"]:
            if cell[1] not in self._drag["steps"]:
                self._drag["steps"].add(cell[1])
                self._repaint_cell(*cell)

    def mouseReleaseEvent(self, _event) -> None:
        drag, self._drag = self._drag, None
        if drag is None:
            return
        if self.studio.set_steps(self.pattern_id, drag["lane"], drag["steps"], drag["on"]):
            self.edited.emit()
        self.update()


class SoundChip(QFrame):
    """One sound of the kit: its name, where it came from, play, re-dub."""

    def __init__(self, lane: str, name: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lane = lane
        name = name or drums.label(lane)
        self.setObjectName("soundChip")
        self.setStyleSheet(
            f"#soundChip {{ background: {theme.BG_RAISED}; border-radius: 6px; }}"
        )
        self.setToolTip(
            f"The {name.lower()} sound in your kit. Hear it, record your own, or go "
            "back to the built-in one. Right-click for rename, merge and more."
        )
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.setSpacing(4)
        names = QVBoxLayout()
        names.setSpacing(0)
        self.name = QLabel(name)
        self.name.setStyleSheet("font-weight: 600;")
        self.source = QLabel("built-in")
        self.source.setProperty("role", "dim")
        self.source.setToolTip(
            "Where this sound comes from: the app's built-in sound, or one you recorded"
        )
        names.addWidget(self.name)
        names.addWidget(self.source)
        layout.addLayout(names, 1)

        self.play = QPushButton("▶")
        self.play.setFixedWidth(30)
        self.play.setToolTip(f"Hear the {name.lower()}")
        self.dub = QPushButton("● Re-dub")
        self.dub.setToolTip(
            f"Record a new {name.lower()} sound: press, then make "
            "the sound once. It stops by itself."
        )
        self.built_in = QPushButton("Built-in")
        self.built_in.setToolTip(
            "Stop using your recorded sound and go back to the app's built-in one"
        )
        for button in (self.play, self.dub, self.built_in):
            layout.addWidget(button)

    def show_source(self, text: str, own: bool) -> None:
        self.source.setText(text)
        self.built_in.setEnabled(own)


class BeatBoxEditor(QWidget):
    """Patterns: make them by beatboxing, edit them, choose one to paint with."""

    #: The pattern to paint into the playlist with.
    patternChosen = Signal(str)
    #: Record a new pattern on this beat track.
    recordRequested = Signal(str)
    #: Record a new sound for one drum of this pattern: (pattern id, drum).
    dubRequested = Signal(str, str)
    changed = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self._loading = False
        self._pending: dict = {}
        #: The project the pending change was made against -- see _flush_grid.
        self._pending_project = None
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._flush_grid)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(8)

        # -- which pattern, and the one big button --------------------------
        # Title, picker, menu and two buttons: 549 px that cannot shrink, so
        # they scroll rather than set the window's minimum width.
        #: Enough for the title and the pattern picker.
        bar = ToolStrip(least=260)
        self.pattern_tools = bar
        title = QLabel("Beat Box")
        title.setToolTip(
            "Make drum patterns from your own beatbox sounds, then paint them onto "
            "a beat track in the arrangement."
        )
        title.setProperty("role", "title")
        bar.addWidget(title)
        from .ai_notes import InfoBadge

        bar.addWidget(InfoBadge("beatbox", self, "ⓘ"))
        bar.addSpacing(10)
        self.picker = QComboBox()
        self.picker.setMinimumWidth(200)
        self.picker.setToolTip(
            "The pattern you are editing. It is also the one a click paints onto a "
            "beat track in the arrangement."
        )
        self.picker.currentIndexChanged.connect(self._picked)
        bar.addWidget(self.picker)

        from .pitch_editor import menu_button

        menu = QMenu(self)
        menu.addAction("Rename…", self._rename)
        self.add_sound_menu = menu.addMenu("Add a sound")
        self._fill_add_menu(self.add_sound_menu)
        menu.addSeparator()
        menu.addAction("Clear every hit", self._clear)
        menu.addAction("Delete pattern", self._delete)
        bar.addWidget(menu_button(menu, "Rename, clear or delete a pattern"))
        bar.addStretch(1)

        # The co-writer, for drums: new patterns grown from this one.
        self.cowriter_menu = QMenu(self)
        self.cowriter_menu.setToolTipsVisible(True)
        self.cowriter_menu.aboutToShow.connect(self._fill_cowriter_menu)
        self.cowriter_button = QPushButton("Co-writer")
        self.cowriter_button.setToolTip(
            "Ideas from this pattern, each as a new pattern: a variant, a fill, a "
            "build-up, a break-down, or the bar that leads into another pattern"
        )
        self.cowriter_button.setMenu(self.cowriter_menu)
        bar.addWidget(self.cowriter_button)

        # Starting a pattern by hand is one of this tab's two ways in, and the
        # empty state tells the user to do it -- so it is a button, not an
        # item inside a menu hung off a 12-pixel "⋯".
        self.new_button = QPushButton("New pattern")
        self.new_button.setToolTip(
            "Start an empty pattern and paint the hits in by hand"
        )
        self.new_button.clicked.connect(self._new)
        bar.addWidget(self.new_button)

        self.record_button = QPushButton("●  Record beatbox")
        self.record_button.setToolTip(
            "Record over the click onto a beat track, until you stop. Then "
            "choose Make it a pattern here to turn it into drums you can edit."
        )
        self.record_button.clicked.connect(self._record)
        bar.addWidget(self.record_button)
        root.addWidget(bar)

        # A beatbox recording that has not been turned into drums yet: say so,
        # and do it in one click, instead of leaving the singer to find a
        # right-click menu on the take.
        self.offer = QFrame()
        self.offer.setObjectName("convertOffer")
        self.offer.setStyleSheet(
            f"#convertOffer {{ background: {theme.BG_RAISED}; border-radius: 6px; }}")
        offer_row = QHBoxLayout(self.offer)
        offer_row.setContentsMargins(10, 4, 6, 4)
        self.offer_text = QLabel("")
        self.offer_text.setWordWrap(True)
        self.offer_text.setMinimumWidth(1)
        offer_row.addWidget(self.offer_text, 1)
        self.convert_button = QPushButton("Make it a pattern")
        self.convert_button.setToolTip(
            "Find every sound in the recording, cut a sample of each, and write the "
            "hits on the grid with their loudness, swing and fills. The recording "
            "is muted, not deleted; Undo brings it back."
        )
        self.convert_button.clicked.connect(self.convert_waiting)
        self.not_now = QPushButton("Not now")
        self.not_now.setToolTip("Leave this recording as audio. Right-click it later and choose Convert to beatbox.")
        self.not_now.clicked.connect(self._dismiss_offer)
        offer_row.addWidget(self.convert_button)
        offer_row.addWidget(self.not_now)
        self.offer.hide()
        self._dismissed: set[str] = set()
        root.addWidget(self.offer)

        # -- your sounds -------------------------------------------------------
        # The four chips are 237 px each whatever the window is -- a "Re-dub"
        # and a "Built-in" button do not shrink -- so the row asked for 1029 px,
        # the widest thing in the app. They keep that size and the row scrolls.
        #: Enough for the caption and the first drum's chip.
        sounds = ToolStrip(least=300, spacing=8)
        self.sound_tools = sounds
        self.sounds_title = QLabel("Your sounds")
        self.sounds_title.setProperty("role", "dim")
        self.sounds_title.setToolTip(
            "The drum sounds this pattern plays. Re-dub one to use your own voice."
        )
        sounds.addWidget(self.sounds_title)
        self.chips: dict[str, SoundChip] = {}
        self._chip_key: tuple = ()
        self._build_chips(list(drums.LANES), None)
        root.addWidget(sounds)

        # -- the grid itself ------------------------------------------------------
        # 570 px of grid combo, bar count and two sliders with minimum widths
        # of their own.
        #: Enough for the grid combo and the bar count beside it.
        controls = ToolStrip(least=240, spacing=10)
        self.grid_tools = controls
        self.division = QComboBox()
        for division, label in DIVISIONS:
            self.division.addItem(label, division)
            self.division.setItemData(
                self.division.count() - 1, DIVISION_TIPS.get(division, ""),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.division.setToolTip(
            "How fine the grid is: how many steps there are per beat. Smaller notes "
            "give more, finer steps"
        )
        self.division.currentIndexChanged.connect(self._division_changed)
        controls.addWidget(self.division)

        self.bars = QSpinBox()
        self.bars.setRange(1, Studio.MAX_PATTERN_BARS)
        self.bars.setPrefix("Bars  ")
        self.bars.setToolTip(
            "How many bars long the pattern is before it repeats"
        )
        self.bars.valueChanged.connect(self._bars_changed)
        controls.addWidget(self.bars)

        self.strength = ParamSlider("Quantize", 0.0, 100.0, 100.0, "%", 0)
        self.strength.name.setMinimumWidth(60)
        self.strength.setMaximumWidth(320)
        self.strength.setToolTip(
            "How firmly hits are pulled onto the grid. 100% is exactly on it; "
            "lower lets the feel of the performance back in."
        )
        self.strength.valueChanged.connect(lambda v: self._queue(strength=v / 100.0))
        controls.addWidget(self.strength, 1)

        self.swing = ParamSlider("Swing", -50.0, 50.0, 0.0, "%", 0)
        self.swing.name.setMinimumWidth(44)
        self.swing.setMaximumWidth(300)
        self.swing.setToolTip(
            "Swing: push every other step late for a shuffling, bouncy feel "
            "(or early, below zero)"
        )
        self.swing.valueChanged.connect(lambda v: self._queue(swing=v / 100.0))
        controls.addWidget(self.swing, 1)

        # A beatbox take keeps the tempo it was performed at when that differs
        # from the song's; this offers to move the song to it instead.
        self.match_tempo = QPushButton("")
        self.match_tempo.setToolTip(
            "You beatboxed this at a different tempo from the song. Set the song's "
            "tempo to yours, so the pattern plays at the speed you performed it."
        )
        self.match_tempo.clicked.connect(self._match_tempo)
        self.match_tempo.hide()
        controls.addWidget(self.match_tempo)
        controls.addStretch(1)
        root.addWidget(controls)

        self.grid = StepGrid(studio)
        self.grid.laneAuditioned.connect(self._audition)
        self.grid.edited.connect(self._after_edit)
        self.grid.laneMenuRequested.connect(lambda lane, at: self.lane_menu(lane).exec(at))
        self.grid.cellMenuRequested.connect(
            lambda lane, step, at: self.cell_menu(lane, step).exec(at))
        self.grid.beatMenuRequested.connect(lambda beat, at: self.beat_menu(beat).exec(at))
        self.grid.noteNudged.connect(self.nudge_note)
        scroll = QScrollArea()
        scroll.setWidget(self.grid)
        scroll.setWidgetResizable(False)
        scroll.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        scroll.setToolTip(self.grid.toolTip())
        root.addWidget(scroll, 1)

        self.status = QLabel("")
        self.status.setProperty("role", "dim")
        self.status.setToolTip(
            "About this pattern: its hits, and where it is used in the song"
        )
        # A one-line label reports its whole text width as a minimum -- 900 px
        # for the empty state, which the window's minimum width then inherited.
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(1)
        root.addWidget(self.status)

        #: Patterns already seen, so one that has just arrived can be told apart.
        self._known: set[str] = {p.id for p in studio.project.patterns}
        self.refresh()

    # -- which pattern -----------------------------------------------------
    def current_pattern_id(self) -> str:
        data = self.picker.currentData()
        return str(data) if data else ""

    def refresh(self) -> None:
        """Rebuild the picker, keeping the pattern that was selected if it lives."""
        keep = self.current_pattern_id()
        # Drum patterns only: a melody or step-sequencer pattern listed here
        # opened as an empty kick/snare/hat grid, and a click wrote drum hits
        # into it. Those open in the piano roll and the Steps page.
        patterns = [p for p in self.studio.project.patterns
                    if getattr(p, "kind", "drums") == "drums"]
        # A pattern that has just arrived from a beatbox take is the one worth
        # looking at. Select it, rather than leaving the old pattern on screen
        # and making the singer go looking for what they just recorded.
        fresh = [p for p in patterns if p.id not in self._known and p.source_take_id]
        if fresh:
            keep = fresh[-1].id
        self._known = {p.id for p in patterns}

        self._loading = True
        self.picker.clear()
        for pattern in patterns:
            self.picker.addItem(pattern.name, pattern.id)
        index = self.picker.findData(keep) if keep else -1
        self.picker.setCurrentIndex(index if index >= 0 else (0 if self.picker.count() else -1))
        self._loading = False
        self._show(self.current_pattern_id())
        self._update_offer()
        now = self.current_pattern_id()
        # The pattern shown is the brush. When the one that was shown has gone
        # (deleted, undone away) or there was none -- an undone delete brings it
        # back -- the brush follows what is shown now; before, the picker showed
        # "Verse beat" while a click on a beat track painted nothing.
        lost = not keep or keep not in self._known
        if fresh or (lost and now != keep):
            self.patternChosen.emit(now)

    def set_pattern(self, pattern_id: str) -> None:
        index = self.picker.findData(pattern_id)
        if index >= 0:
            self.picker.setCurrentIndex(index)

    def _picked(self, _index: int) -> None:
        if self._loading:
            return
        self._show(self.current_pattern_id())
        self.patternChosen.emit(self.current_pattern_id())

    def _show(self, pattern_id: str) -> None:
        self._flush_grid()
        self.grid.pattern_id = pattern_id
        pattern = self.grid.pattern
        self._loading = True
        enabled = pattern is not None
        for widget in (self.division, self.bars, self.strength, self.swing):
            widget.setEnabled(enabled)
        # With no pattern the grid used to be drawn anyway, looking ready to click, under a picker that read
        # "Quarter notes" beside 16 steps a bar: hide it until there is a pattern (the status line says how).
        self.grid.setVisible(enabled)
        if pattern is None:
            self.division.setCurrentIndex(max(0, self.division.findData(16)))
        if pattern is not None:
            self.division.setCurrentIndex(max(0, self.division.findData(pattern.grid_division)))
            self.bars.setValue(pattern.bars)
            self.strength.set_value(pattern.strength * 100.0)
            self.swing.set_value(pattern.swing * 100.0)
        self._loading = False
        self.grid.recompute_size()
        self.refresh_sounds()
        self._update_tempo_button()
        self._update_status()

    # -- editing -------------------------------------------------------------
    def _new(self) -> None:
        pattern = self.studio.create_pattern()
        self.refresh()
        self.set_pattern(pattern.id)
        self.changed.emit()

    def _rename(self) -> None:
        pattern = self.grid.pattern
        if pattern is None:
            return
        name, ok = QInputDialog.getText(self, "Rename pattern", "Name:", text=pattern.name)
        if ok and self.studio.rename_pattern(pattern.id, name):
            self.refresh()
            self.changed.emit()

    def _clear(self) -> None:
        if self.studio.clear_pattern(self.current_pattern_id()):
            self._after_edit()

    def _delete(self) -> None:
        if self.studio.delete_pattern(self.current_pattern_id()):
            self.refresh()
            self.patternChosen.emit(self.current_pattern_id())
            self.changed.emit()

    def _division_changed(self, _index: int) -> None:
        if not self._loading:
            self._queue(division=self.division.currentData())
            self._flush_grid()                 # a choice, not a slide: commit now

    def _bars_changed(self, value: int) -> None:
        if not self._loading:
            self._queue(bars=value)
            self._flush_grid()

    def _queue(self, **settings) -> None:
        """Hold a grid change until the hand stops moving."""
        if self._loading or not self.current_pattern_id():
            return
        self._pending.update(settings)
        self._pending_project = self.studio.project
        self._settle.start()

    def cancel_pending(self) -> None:
        """Throw away a grid change that has not been committed yet."""
        self._settle.stop()
        self._pending = {}
        self._pending_project = None

    def _flush_grid(self) -> None:
        """Commit the held grid change -- unless the project moved under it.

        An undo replaces the whole project object, and MainWindow's refresh
        then runs ``refresh() -> _show() -> _flush_grid()`` *inside* the undo.
        Committing there wrote the value the user was still dragging into the
        project they had just rolled back, in the same breath, and cleared
        redo. A queued value belongs to the project it was made against;
        against any other it is discarded, not applied.
        """
        self._settle.stop()
        pending, self._pending = self._pending, {}
        project, self._pending_project = self._pending_project, None
        if project is not None and project is not self.studio.project:
            return
        pattern_id = self.grid.pattern_id
        if pending and pattern_id and self.studio.set_pattern_grid(pattern_id, **pending):
            self._after_edit()

    def _after_edit(self) -> None:
        self.grid.recompute_size()
        self.refresh_sounds()
        self._update_status()
        self.changed.emit()

    def _audition(self, lane: str) -> None:
        self.studio.engine.preview(self.studio.drum_voice(self.current_pattern_id(), lane))

    # -- the pattern plays on its own, with its playhead -------------------------------
    def play_pattern(self, from_beat: float | None = None) -> None:
        """Play this drum pattern on its own, looping, with a playhead on the grid
        (Space while it is open). Press again to stop."""
        import numpy as np

        from ..core.model import PatternClip
        from ..dsp.patterns import render_clip

        playback = self.studio.playback
        if playback.source is not None and playback.source.playing:
            playback.stop()
            self.grid.set_playhead(-1.0)
            return
        pattern = self.studio.project.pattern_by_id(self.current_pattern_id())
        if pattern is None:
            return
        tm = self.studio.project.score.tempo_map
        sr = self.studio.renderer.sample_rate
        seconds = tm.beat_to_time(pattern.length_beats) - tm.beat_to_time(0.0)
        n = max(1, int(seconds * sr))
        voices = {}
        for lane in pattern.lane_ids():
            try:
                voices[lane] = np.asarray(self.studio.drum_voice(pattern.id, lane), dtype=np.float32)
            except Exception:  # noqa: BLE001 - the synthesised hit plays instead
                pass
        audio = render_clip(pattern, PatternClip(pattern_id=pattern.id, length_beats=pattern.length_beats),
                            tm, sr, 0, n, voices)
        playback.load_source(pattern.name, audio, sr, loop=True,
                             units_per_second=pattern.length_beats / max(1e-6, seconds), pattern_id=pattern.id)
        playback.play_source(from_beat)
        if not hasattr(self, "_clock"):
            self._clock = QTimer(self)
            self._clock.setInterval(33)
            self._clock.timeout.connect(self._follow)
        self._clock.start()

    def _follow(self) -> None:
        src = self.studio.playback.source
        if src is None or not src.playing or src.meta.get("pattern_id") != self.current_pattern_id():
            self.grid.set_playhead(-1.0)
            self._clock.stop()
            return
        self.grid.set_playhead(self.studio.playback.source_position())

    # -- the kit ---------------------------------------------------------------
    def _build_chips(self, lanes: list[str], pattern) -> None:
        """One chip per sound of the pattern, rebuilt only when the sounds change."""
        names = [pattern.lane_name(l) if pattern is not None else drums.label(l) for l in lanes]
        key = tuple(zip(lanes, names))
        if key == self._chip_key:
            return
        self._chip_key = key
        row = self.sound_tools.row
        for chip in self.chips.values():
            row.removeWidget(chip)
            chip.hide()                    # gone now, not when the loop gets to it
            chip.setParent(None)
            chip.deleteLater()
        self.chips = {}
        for lane, name in key:
            chip = SoundChip(lane, name)
            chip.play.clicked.connect(lambda _on=False, l=lane: self._audition(l))
            chip.dub.clicked.connect(lambda _on=False, l=lane: self._dub(l))
            chip.built_in.clicked.connect(lambda _on=False, l=lane: self._use_built_in(l))
            chip.customContextMenuRequested.connect(
                lambda at, l=lane, c=chip: self.grid.pattern is not None
                and self.lane_menu(l).exec(c.mapToGlobal(at)))
            row.addWidget(chip, 1)
            self.chips[lane] = chip

    def refresh_sounds(self) -> None:
        """Say, for each sound, whose it is."""
        pattern = self.grid.pattern
        project = self.studio.project
        self._build_chips(pattern.lane_ids() if pattern is not None else list(drums.LANES),
                          pattern)
        own = 0
        for lane, chip in self.chips.items():
            chip.setEnabled(pattern is not None)
            sound = pattern.sound_for(lane) if pattern is not None else None
            take = project.take_by_id(sound.take_id) if sound is not None else None
            if sound is not None:
                own += 1
                chip.show_source(f"you · {take.name}" if take else "you", True)
            else:
                chip.show_source("built-in", False)
        self.sounds_title.setText(
            "Your sounds" if own else "Sounds"
        )

    def _dub(self, lane: str) -> None:
        pattern_id = self.current_pattern_id()
        if pattern_id:
            self.dubRequested.emit(pattern_id, lane)

    def _use_built_in(self, lane: str) -> None:
        if self.studio.clear_drum_sound(self.current_pattern_id(), lane):
            self.refresh_sounds()
            self.changed.emit()

    # -- recordings waiting to be converted --------------------------------------
    def waiting_clip(self):
        """The newest beatbox recording not yet turned into drums (and not put off)."""
        return next((c for c in self.studio.beatbox_to_convert() if c.id not in self._dismissed), None)

    def _update_offer(self) -> None:
        clip = self.waiting_clip()
        if clip is None:
            self.offer.hide()
            return
        track = self.studio.project.track_by_id(clip.track_id)
        where = f" on {track.name}" if track is not None else ""
        self.offer_text.setText(f"You recorded beatbox{where}. Turn it into a pattern you can edit?")
        self.offer.show()

    def _dismiss_offer(self) -> None:
        clip = self.waiting_clip()
        if clip is not None:
            self._dismissed.add(clip.id)
        self._update_offer()

    def convert_waiting(self) -> str:
        """Convert the waiting recording and show its pattern. Returns the pattern's id."""
        clip = self.waiting_clip()
        if clip is None:
            return ""
        # Finding the sounds takes a few seconds (3 s for two bars): say so, rather
        # than leave the button looking dead while the window does not answer.
        from PySide6.QtWidgets import QApplication

        self.status.setText("Listening to your beatbox for its sounds…")
        self.status.repaint()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            made = self.studio.convert_clip_to_beatbox(clip.id)
        finally:
            QApplication.restoreOverrideCursor()
        if made is None:
            self._dismissed.add(clip.id)
            self._update_offer()
            self.status.setText("No beatbox sounds found in that recording.")
            return ""
        pattern, _placement = made
        self.refresh()
        self.set_pattern(pattern.id)
        self.changed.emit()
        return pattern.id

    # -- the co-writer ----------------------------------------------------------
    #: (kind, label, what it does) for the co-writer menu.
    COWRITER = (
        ("variant", "Variant", "The same groove with new details: a pushed kick, a ghost note, an open hat"),
        ("busier", "Busier variant", "Sixteenth hats, an extra kick, ghost notes round the backbeat"),
        ("sparser", "Sparser variant", "Down to the bones: kick, backbeat, hats on the beat"),
        ("halftime", "Half-time", "The backbeat on three: the same sounds, twice as laid back"),
        ("fill", "Fill on the last beat", "The pattern, ending in a fill into whatever comes next"),
        ("fill2", "Fill on the last two beats", "A longer fill: the last two beats"),
        ("buildup", "Build-up", "Rising to a drop, on these sounds: two bars long (one from a one-bar pattern)"),
        ("breakdown", "Break-down", "The groove taken right down"),
    )

    def _fill_cowriter_menu(self) -> None:
        menu = self.cowriter_menu
        menu.clear()
        pattern = self.grid.pattern
        if pattern is None:
            menu.addAction("Make or record a pattern first").setEnabled(False)
            return
        for kind, label, tip in self.COWRITER:
            action = menu.addAction(label, lambda k=kind: self.cowrite(k))
            action.setToolTip(tip + ". Ask again for another idea.")
        others = [p for p in self.studio.project.patterns if p.id != pattern.id and p.kind == "drums"]
        lead = menu.addMenu("Lead into")
        lead.setToolTipsVisible(True)
        lead.setToolTip("The bar that gets from this pattern to another: a fill, a build-up or a "
                        "thinning out, whichever the other one needs")
        for other in others:
            lead.addAction(other.name, lambda o=other.id: self.cowrite("transition", into=o))
        lead.setEnabled(bool(others))

    #: How many times each idea has been asked for, so the next one is different.
    _asks: dict

    def cowrite(self, kind: str, into: str = "") -> str:
        """Make one co-writer idea from the pattern on screen and show it. Returns its id."""
        pattern = self.grid.pattern
        if pattern is None:
            return ""
        if not hasattr(self, "_asks"):
            self._asks = {}
        key = (pattern.id, kind, into)
        seed = self._asks.get(key, 0)
        self._asks[key] = seed + 1
        beats = 2 if kind == "fill2" else 1
        idea = self.studio.cowrite_pattern(pattern.id, "fill" if kind == "fill2" else kind,
                                           seed=seed, into_id=into, beats=beats)
        if idea is None:
            return ""
        self.refresh()
        self.set_pattern(idea.id)
        self.changed.emit()
        self.status.setText(
            f"Made “{idea.name}” from “{pattern.name}”. Space to hear it; ask "
            "again for another; right-click a track and choose Add drums here to place it."
        )
        return idea.id

    # -- right-click menus ------------------------------------------------------
    def _fill_add_menu(self, menu: QMenu) -> None:
        for category in drums.LANES + drums.EXTRA:
            menu.addAction(drums.label(category),
                           lambda c=category: self._add_sound(c))

    def _add_sound(self, category: str) -> None:
        if self.studio.add_lane(self.current_pattern_id(), category):
            self._after_edit()

    def lane_menu(self, lane: str) -> QMenu:
        """Everything that can be done to one sound of the kit."""
        menu = QMenu(self)
        pattern = self.grid.pattern
        if pattern is None:
            return menu
        pid = pattern.id
        lanes = pattern.lane_ids()
        sound = pattern.sound_for(lane)
        menu.addAction("Hear it", lambda: self._audition(lane))
        menu.addAction("Rename…", lambda: self._rename_lane(lane))
        menu.addAction("Record a new sound for it…", lambda: self._dub(lane))
        built_in = menu.addAction("Use the built-in sound", lambda: self._use_built_in(lane))
        built_in.setEnabled(sound is not None)
        polish = menu.addAction("Clean up the recorded sound")
        polish.setToolTip("Take out rumble and hiss and trim the tail of your recorded sound")
        polish.setCheckable(True)
        polish.setChecked(bool(sound is not None and sound.polish))
        polish.setEnabled(sound is not None)
        polish.toggled.connect(
            lambda on: self.studio.set_drum_sound(pid, lane, polish=on) and self._after_edit())
        menu.addSeparator()
        at = lanes.index(lane) if lane in lanes else 0
        up = menu.addAction("Move up", lambda: self.studio.move_lane(pid, lane, -1)
                            and self._after_edit())
        up.setEnabled(at > 0)
        down = menu.addAction("Move down", lambda: self.studio.move_lane(pid, lane, 1)
                              and self._after_edit())
        down.setEnabled(at < len(lanes) - 1)
        merge = menu.addMenu("Merge into")
        merge.setToolTip("These were one sound all along: play these hits with another sound")
        for other in lanes:
            if other != lane:
                merge.addAction(pattern.lane_name(other),
                                lambda o=other: self.studio.merge_lane(pid, lane, o)
                                and self._after_edit())
        merge.setEnabled(len(lanes) > 1)
        self._fill_add_menu(menu.addMenu("Add a sound"))
        menu.addSeparator()
        gone = menu.addAction("Delete this sound and its hits",
                              lambda: self.studio.delete_lane(pid, lane) and self._after_edit())
        gone.setEnabled(len(lanes) > 1)
        return menu

    def _rename_lane(self, lane: str) -> None:
        pattern = self.grid.pattern
        if pattern is None:
            return
        name, ok = QInputDialog.getText(self, "Rename sound", "Name:",
                                        text=pattern.lane_name(lane))
        if ok and self.studio.rename_lane(pattern.id, lane, name):
            self._after_edit()

    #: Loudness choices for a hit, as (label, velocity).
    LOUDNESS = (("Ghost (25%)", 0.25), ("Soft (50%)", 0.5), ("Medium (75%)", 0.75),
                ("Full (100%)", 1.0))

    def cell_menu(self, lane: str, step: int) -> QMenu:
        """A hit's loudness, its sound and its note; or, on an empty cell, the sound's menu."""
        pattern = self.grid.pattern
        hits = self.grid.hits_at(lane, step)
        if pattern is None or not hits:
            return self.lane_menu(lane)
        pid = pattern.id
        ids = [h.id for h in hits]
        menu = QMenu(self)
        if any(h.confidence < UNSURE for h in hits):
            sure = menu.addAction("This sound is right",
                                  lambda: self.studio.set_hits(pid, ids, checked=True) and self._after_edit())
            sure.setToolTip("The beatbox transcriber was not sure this hit was this sound. "
                            "Keep it as it is, or choose Play it with to move it.")
            menu.addSeparator()
        level = max(h.velocity for h in hits)
        loud = menu.addMenu("Loudness")
        for label, value in self.LOUDNESS:
            action = loud.addAction(label, lambda v=value: self.studio.set_hits(pid, ids, velocity=v)
                                    and self._after_edit())
            action.setCheckable(True)
            action.setChecked(abs(level - value) < 0.125)
        play_with = menu.addMenu("Play it with")
        for other in pattern.lane_ids():
            if other != lane:
                play_with.addAction(pattern.lane_name(other),
                                    lambda o=other: self.studio.set_hits(pid, ids, lane=o)
                                    and self._after_edit())
        row = pattern.lane(lane)
        if row is not None and row.pitched:
            menu.addSeparator()
            menu.addAction("Set note…", lambda: self._set_note(lane, step))
            for label, amount in (("Up a semitone", 1), ("Down a semitone", -1),
                                  ("Up an octave", 12), ("Down an octave", -12)):
                menu.addAction(label, lambda a=amount: self.nudge_note(lane, step, a))
            hold = menu.addAction("Hold to the next note",
                                  lambda: self.studio.set_hits(pid, ids, length=self._gap_after(lane, step))
                                  and self._after_edit())
            hold.setToolTip("Hold the note until the next one starts (or the end of the pattern)")
            menu.addAction("Make it short", lambda: self.studio.set_hits(pid, ids, length=0.25)
                           and self._after_edit())
        menu.addSeparator()
        menu.addAction("Rub it out", lambda: self.studio.delete_hits(pid, ids) and self._after_edit())
        return menu

    # -- notes of a hummed line ------------------------------------------------
    def base_note(self, lane: str) -> float:
        """The MIDI note a pitched sound plays at a hit's pitch 0."""
        pattern = self.grid.pattern
        row = pattern.lane(lane) if pattern is not None else None
        sound = pattern.sound_for(lane) if pattern is not None else None
        if sound is not None and sound.base_pitch:
            return float(sound.base_pitch)
        category = row.category if row is not None else lane
        return drums.VOICE_PITCH.get(drums.fallback(category), 48.0)

    def nudge_note(self, lane: str, step: int, semitones: int) -> bool:
        pattern = self.grid.pattern
        hits = self.grid.hits_at(lane, step)
        if pattern is None or not hits:
            return False
        if not self.studio.set_hits(pattern.id, [h.id for h in hits], nudge_pitch=semitones):
            return False
        self._after_edit()
        self._hear_note(lane, hits[0].pitch)
        return True

    def _hear_note(self, lane: str, pitch: float) -> None:
        from ..dsp.patterns import retune

        try:
            voice = self.studio.drum_voice(self.current_pattern_id(), lane)
            self.studio.engine.preview(retune(np.asarray(voice, dtype=np.float32), pitch))
        except Exception:  # noqa: BLE001 - hearing it is a courtesy, not the edit
            pass

    #: The notes "Set note…" offers, as MIDI numbers: E1 to C5.
    NOTE_RANGE = range(28, 73)

    def _set_note(self, lane: str, step: int) -> None:
        pattern = self.grid.pattern
        hits = self.grid.hits_at(lane, step)
        if pattern is None or not hits:
            return
        base = self.base_note(lane)
        names = [note_label(m) for m in self.NOTE_RANGE]
        now = note_label(base + hits[0].pitch)
        name, ok = QInputDialog.getItem(self, "Set note", "Note:", names,
                                        names.index(now) if now in names else 0, False)
        if ok and self.set_note(lane, step, self.NOTE_RANGE[names.index(name)]):
            self._hear_note(lane, self.grid.hits_at(lane, step)[0].pitch)

    def set_note(self, lane: str, step: int, midi: int) -> bool:
        """Put a hummed note on this MIDI note."""
        pattern = self.grid.pattern
        hits = self.grid.hits_at(lane, step)
        if pattern is None or not hits:
            return False
        done = self.studio.set_hits(pattern.id, [h.id for h in hits],
                                    pitch=float(midi) - self.base_note(lane))
        if done:
            self._after_edit()
        return done

    def _gap_after(self, lane: str, step: int) -> float:
        """Beats from this note to the next of its row (or the pattern's end)."""
        pattern = self.grid.pattern
        here = self.grid.hits_at(lane, step)
        start = min(h.beat for h in here)
        later = [h.beat for h in pattern.hits if h.lane == lane and h.beat > start + 0.05]
        return float((min(later) if later else pattern.length_beats) - start)

    def beat_menu(self, beat: int) -> QMenu:
        """How finely one beat is cut: a triplet, a 32nd-note fill, or as the pattern."""
        menu = QMenu(self)
        pattern = self.grid.pattern
        if pattern is None:
            return menu
        pid = pattern.id
        per_bar = max(1, int(round(pattern.beats_per_bar)))
        bar, in_bar = divmod(int(beat), per_bar)
        title = menu.addAction(f"Grid for beat {bar + 1}.{in_bar + 1}")
        title.setEnabled(False)
        current = (pattern.beat_grids or {}).get(int(beat))
        for per, label in BEAT_GRID_CHOICES:
            action = menu.addAction(label, lambda p=per: self.studio.set_pattern_beat_grid(pid, beat, p)
                                    and self._after_edit())
            action.setCheckable(True)
            action.setChecked(per == current)
        return menu

    # -- tempo -----------------------------------------------------------------
    def song_bpm(self) -> float:
        return float(self.studio.project.score.tempo_map.bpm_at(0.0))

    def _update_tempo_button(self) -> None:
        pattern = self.grid.pattern
        performed = float(getattr(pattern, "performed_bpm", 0.0) or 0.0) if pattern else 0.0
        if performed > 0 and abs(performed - self.song_bpm()) >= 0.5:
            self.match_tempo.setText(f"Song to {performed:.0f} BPM")
            self.match_tempo.show()
        else:
            self.match_tempo.hide()

    def _match_tempo(self) -> None:
        pattern = self.grid.pattern
        if pattern is not None and pattern.performed_bpm > 0:
            if self.studio.set_tempo(round(pattern.performed_bpm, 1)):
                self._update_tempo_button()
                self.changed.emit()

    # -- recording -------------------------------------------------------------
    def beat_track(self):
        """The beat track to record onto -- the first one, made if there is none."""
        for track in self.studio.project.tracks:
            if track.kind == "beat":
                return track
        return None

    def _record(self) -> None:
        track = self.beat_track() or self.studio.add_beat_track()
        self.recordRequested.emit(track.id)

    def _update_status(self) -> None:
        pattern = self.grid.pattern
        if pattern is None:
            self.status.setText("No pattern yet: New pattern, or record one.")
            self.status.setToolTip("Record beatbox to sing a pattern over the click, or New pattern to "
                                   "paint one in by hand.")
            return
        placed = sum(1 for c in self.studio.project.pattern_clips if c.pattern_id == pattern.id)
        where = "not in the song yet" if placed == 0 else (
            "in the song once" if placed == 1 else f"in the song {placed} times"
        )
        unsure = len(StepGrid.unsure_cells(pattern))
        check = (f" · {unsure} hit{'s' if unsure != 1 else ''} marked ? to check (right-click one)"
                 if unsure else "")
        self.status.setText(
            f"{len(pattern.hits)} hits · {pattern.bars} bar(s) · {where}{check} · "
            f"right-click any track and choose Add drums here to place it"
        )
