"""The Beats view: tightening a beatbox take that stays a recording.

This is *processed* beatboxing. The take is the instrument: every hit is found
in the recording, and moving, silencing or levelling one edits the audio where
it lies -- the way a drum take is edited. Your own mouth is what plays.

The other way is *sliced*, in the Beat Box tab: the take is cut up, one clean
sound per drum is kept, and a step pattern triggers those samples. "Slice into
a drum pattern" here is the door to it.

    Tighten          pulls every hit onto the grid, 0% as played, 100% dead on
    drag a hit       move it by hand; up and down make it louder or softer
    right-click      silence it, and right-click again to bring it back
    double-click     hear that hit on its own
    wheel            scroll; Ctrl+wheel zooms where the cursor is
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.studio import Studio
from ..dsp import drums
from . import theme
from .widgets import ParamSlider, ToolStrip

#: Samples per waveform bin. Fine enough to see a transient at any sane zoom.
BIN = 128
#: A hit is grabbed within this many pixels of either of its marks.
GRAB_PX = 9
#: A drag travels this far before it retimes, so a level change does not nudge
#: a hit in time on the way -- and this far vertically before it changes level.
TIME_DEADZONE_PX = 5
LEVEL_DEADZONE_PX = 8
#: Pixels of vertical drag per decibel.
PX_PER_DB = 4.0

#: How long the Tighten slider waits for the hand to stop before committing.
#: The same 350 ms as PitchEditor._slider_moved and BeatBoxEditor._queue: one
#: slide is one undo step, not one per notch of a thousand-notch slider.
SETTLE_MS = 350

#: What the grid box offers, as (division, label).
DIVISIONS = ((4, "1/4"), (8, "1/8"), (16, "1/16"), (32, "1/32"))

#: What each grid choice means, for the grid pickers' item tooltips.
DIVISION_TIPS = {
    4: "One grid line per beat (quarter notes, crotchets)",
    8: "Two grid lines per beat (eighth notes, quavers)",
    16: "Four grid lines per beat (sixteenth notes, semiquavers): the usual beatbox grid",
    32: "Eight grid lines per beat (32nd notes), for very fast fills",
}

#: One letter per drum, so a hit says what it was heard as without a lane.
INITIALS = {"kick": "K", "snare": "S", "hat": "H", "open_hat": "O"}


class BeatsView(QWidget):
    """A beatbox take, its hits, and what tightening will do to them."""

    seekRequested = Signal(float)          # seconds into the clip
    sliceRequested = Signal()              # turn it into a drum pattern instead
    edited = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.clip_id = ""
        #: Whether pressing a hit sounds it. The pitch editor points this at
        #: its own Listen switch, so one switch covers both views.
        self.listen = lambda: True
        self._loading = False
        self._pending: dict = {}
        self._pending_clip_id = ""
        #: The project the pending change was made against -- see _flush_grid.
        self._pending_project = None
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._flush_grid)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Tighten, the grid combo and two buttons: 488 px that do not shrink,
        # and this view is the Pitch tab's other half, so it set the tab's
        # minimum in turn.
        #: Enough for the Tighten slider to be usable.
        bar = ToolStrip(least=220, spacing=8)
        self.tools = bar
        self.tighten = ParamSlider("Tighten", 0.0, 100.0, 0.0, "%", 0)
        self.tighten.name.setMinimumWidth(52)
        self.tighten.setMaximumWidth(320)
        self.tighten.setToolTip(
            "Pull the hits onto the grid. 0% is exactly as you performed it, "
            "100% is dead on the beat. Your recording is what plays either way."
        )
        self.tighten.valueChanged.connect(
            lambda value: self._queue(quantize=value / 100.0)
        )
        bar.addWidget(self.tighten, 1)

        self.division = QComboBox()
        for division, label in DIVISIONS:
            self.division.addItem(label, division)
            self.division.setItemData(
                self.division.count() - 1, DIVISION_TIPS.get(division, ""),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.division.setToolTip(
            "How fine the grid is that hits are pulled onto. Smaller notes make "
            "a finer grid"
        )
        self.division.currentIndexChanged.connect(self._division_chosen)
        bar.addWidget(self.division)

        self.reset_button = QPushButton("As performed")
        self.reset_button.setToolTip("Undo the tightening and every hit edit on this take")
        self.reset_button.clicked.connect(self._reset)
        bar.addWidget(self.reset_button)

        bar.addStretch(1)
        self.slice_button = QPushButton("Slice into a drum pattern…")
        self.slice_button.setToolTip(
            "The other way of beatboxing: keep your cleanest kick, snare and hat "
            "as a kit, and play them from a step pattern in the Beat Box tab."
        )
        self.slice_button.clicked.connect(self.sliceRequested.emit)
        bar.addWidget(self.slice_button)
        root.addWidget(bar)

        self.canvas = _Canvas(studio, self)
        root.addWidget(self.canvas, 1)

        self.status = QLabel("")
        self.status.setProperty("role", "dim")
        self.status.setToolTip(
            "How many hits were found in this take, and what has been changed"
        )
        # It ends with how to drag a hit, so with a take loaded it asked for
        # 790 px on one line and the window inherited it.
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(1)
        root.addWidget(self.status)

    # -- what is shown -----------------------------------------------------
    @property
    def clip(self):
        return self.studio.project.clip_by_id(self.clip_id) if self.clip_id else None

    def load(self, clip_id: str) -> None:
        changed = clip_id != self.clip_id
        if changed:
            # A held slide belongs to the take it was made on, so land it
            # before the view moves to another one.
            self._flush_grid()
        self.clip_id = clip_id
        self.canvas.load(clip_id, refit=changed)
        self.refresh()

    def refresh(self) -> None:
        clip = self.clip
        self._loading = True
        for widget in (self.tighten, self.division, self.reset_button, self.slice_button):
            widget.setEnabled(clip is not None)
        if clip is not None:
            self.tighten.set_value(clip.beat_quantize * 100.0)
            index = self.division.findData(clip.beat_division)
            self.division.setCurrentIndex(max(0, index))
        self._loading = False
        self.canvas.reload()
        self._update_status()

    def fit(self) -> None:
        self.canvas.fit()

    def set_playhead(self, seconds: float) -> None:
        self.canvas.set_playhead(seconds)

    def _update_status(self) -> None:
        clip = self.clip
        if clip is None:
            self.status.setText("Select a recording in the arrangement.")
            return
        rows = self.canvas.rows
        silenced = sum(1 for r in rows if r["mute"])
        moved = sum(1 for r in rows if abs(r["moved"]) > 1e-6)
        bits = [f"{len(rows)} hits heard"]
        if clip.beat_quantize > 0:
            bits.append(f"tightened {clip.beat_quantize * 100:.0f}%")
        if moved:
            bits.append(f"{moved} moved by hand")
        if silenced:
            bits.append(f"{silenced} silenced")
        self.status.setText(
            " · ".join(bits)
            + " · drag a hit to move it, up or down for its level · right-click "
            "silences it · double-click hears it"
        )

    # -- edits ---------------------------------------------------------------
    def _division_chosen(self, _index: int) -> None:
        """A choice, not a slide: commit now, with whatever Tighten was holding."""
        self._queue(division=self.division.currentData())
        self._flush_grid()

    def _queue(self, **changes) -> None:
        """Hold a grid change until the hand stops moving.

        Tighten is a thousand-notch slider and was wired straight through, so
        every notch of a drag was its own snapshot, its own undo step and its
        own clip invalidation -- and each one took longer than the merge window
        Session.commit folds a continuous control in, so a small nudge left
        twenty-odd steps on the stack and pushed earlier edits off it.
        """
        if self._loading or not self.clip_id:
            return
        self._pending.update(changes)
        self._pending_clip_id = self.clip_id
        self._pending_project = self.studio.project
        self._settle.start()

    def cancel_pending(self) -> None:
        """Throw away a grid change that has not been committed yet."""
        self._settle.stop()
        self._pending = {}
        self._pending_clip_id = ""
        self._pending_project = None

    def _flush_grid(self) -> None:
        """Commit the held grid change -- unless the project moved under it.

        An undo replaces the whole project object, so a value queued against
        the old one would land on the rolled-back project as a fresh edit and
        take redo with it. Against any project but its own it is discarded.
        """
        self._settle.stop()
        pending, self._pending = self._pending, {}
        clip_id, self._pending_clip_id = self._pending_clip_id, ""
        project, self._pending_project = self._pending_project, None
        if not pending or not clip_id:
            return
        if project is not None and project is not self.studio.project:
            return
        if self.studio.set_beat_grid(clip_id, **pending):
            self.canvas.reload()
            self._update_status()
            self.edited.emit()

    def _reset(self) -> None:
        self.cancel_pending()
        if self.clip_id and self.studio.reset_beats(self.clip_id):
            self.refresh()
            self.edited.emit()

    # -- what the canvas tells us --------------------------------------------
    def after_edit(self) -> None:
        self.canvas.reload()
        self._update_status()
        self.edited.emit()

    # -- kept so the pitch editor and tests can reach the canvas -------------
    @property
    def rows(self):
        return self.canvas.rows

    def hit_at(self, point):
        return self.canvas.hit_at(point)

    def x_of(self, seconds: float) -> float:
        return self.canvas.x_of(seconds)

    def seconds_at(self, x: float) -> float:
        return self.canvas.seconds_at(x)


class _Canvas(QWidget):
    """The waveform, the grid and the hits drawn on it."""

    RULER = 18

    def __init__(self, studio: Studio, owner: BeatsView) -> None:
        super().__init__(owner)
        self.studio = studio
        self.owner = owner
        self.clip_id = ""
        self.rows: list[dict] = []
        self.x0, self.x1 = 0.0, 1.0
        self.playhead = 0.0
        self._bins = np.zeros(0, dtype=np.float32)
        self._duration = 0.0
        self._drag: dict | None = None
        self._scrubbing = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(180)
        self.setToolTip(
            "Your beatbox take and the hits found in it. Drag a hit sideways to "
            "move it, up or down to make it louder or softer · right-click to "
            "silence it (again to bring it back) · double-click to hear it · "
            "click empty space to move the playhead · Ctrl+wheel to zoom"
        )

    # -- loading -------------------------------------------------------------
    def load(self, clip_id: str, refit: bool = True) -> None:
        self.clip_id = clip_id
        clip = self.studio.project.clip_by_id(clip_id) if clip_id else None
        audio = self.studio.renderer.clip_source(clip) if clip is not None else np.zeros(0)
        sr = float(self.studio.renderer.sample_rate)
        self._duration = audio.size / sr if audio.size else 0.0
        if audio.size >= BIN:
            usable = audio[: audio.size - audio.size % BIN]
            self._bins = np.abs(usable.reshape(-1, BIN)).max(axis=1)
            peak = float(self._bins.max()) or 1.0
            self._bins = (self._bins / peak).astype(np.float32)
        elif audio.size:
            self._bins = np.array([float(np.max(np.abs(audio)))], dtype=np.float32)
        else:
            self._bins = np.zeros(0, dtype=np.float32)
        if refit:
            self.fit()
        self.reload()

    def reload(self) -> None:
        view = self.studio.beat_view(self.clip_id) if self.clip_id else None
        self.rows = list(view["hits"]) if view else []
        self.update()

    def fit(self) -> None:
        self.x0, self.x1 = 0.0, max(0.5, self._duration)
        self.update()

    def set_playhead(self, seconds: float) -> None:
        self.playhead = float(seconds)
        self.update()

    # -- geometry ------------------------------------------------------------
    def x_of(self, seconds: float) -> float:
        span = max(1e-6, self.x1 - self.x0)
        return (seconds - self.x0) / span * max(1, self.width())

    def seconds_at(self, x: float) -> float:
        return self.x0 + x / max(1, self.width()) * (self.x1 - self.x0)

    def hit_at(self, point):
        """The hit under the cursor, by either of its marks."""
        best, best_distance = None, float(GRAB_PX)
        for row in self.rows:
            for seconds in (row["performed"], row["sounds_at"]):
                distance = abs(self.x_of(seconds) - point.x())
                if distance <= best_distance:
                    best, best_distance = row, distance
        return best

    # -- painting ------------------------------------------------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), theme.c(theme.BG_DEEP))
        if not self.clip_id:
            painter.setPen(theme.c(theme.TEXT_DIM))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Select a recording in the arrangement.")
            painter.end()
            return

        self._paint_grid(painter)
        self._paint_waveform(painter)
        self._paint_hits(painter)

        x = self.x_of(self.playhead)
        if 0 <= x <= self.width():
            painter.setPen(QPen(theme.c(theme.PLAYHEAD), 1))
            painter.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        painter.end()

    def _paint_grid(self, painter) -> None:
        """The song's own grid, so a hit can be seen against the beat."""
        clip = self.studio.project.clip_by_id(self.clip_id)
        if clip is None:
            return
        tm = self.studio.project.score.tempo_map
        origin = tm.beat_to_time(clip.start_beat)
        step = 4.0 / max(1, int(clip.beat_division))
        first = tm.time_to_beat(origin + self.x0)
        beat = tm.bar_to_beat(0) + step * np.floor(
            (first - tm.bar_to_beat(0)) / step
        )
        painter.setFont(QFont("Segoe UI", 7))
        guard = 0
        while guard < 4000:
            guard += 1
            seconds = tm.beat_to_time(beat) - origin
            if seconds > self.x1:
                break
            x = self.x_of(seconds)
            bar, offset = tm.beat_to_bar(beat)
            if abs(offset) < 1e-6:
                painter.setPen(QPen(theme.c(theme.GRID_BAR), 2))
                painter.drawLine(QPointF(x, 0), QPointF(x, self.height()))
                painter.setPen(theme.c(theme.TEXT_DIM))
                painter.drawText(QPointF(x + 3, self.RULER - 5), str(bar + 1))
            elif abs(beat - round(beat)) < 1e-6:
                painter.setPen(QPen(theme.c(theme.GRID), 1))
                painter.drawLine(QPointF(x, self.RULER), QPointF(x, self.height()))
            else:
                painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
                painter.drawLine(QPointF(x, self.RULER), QPointF(x, self.height()))
            beat += step

    def _paint_waveform(self, painter) -> None:
        if self._bins.size == 0:
            return
        sr = float(self.studio.renderer.sample_rate)
        columns = np.arange(0, self.width(), dtype=float)
        if columns.size < 2:
            return
        seconds = self.x0 + columns / max(1, self.width()) * (self.x1 - self.x0)
        index = np.clip((seconds * sr / BIN).astype(int), 0, self._bins.size)
        ends = np.append(index[1:], index[-1] + 1)
        levels = np.zeros(columns.size, dtype=np.float32)
        for i, (lo, hi) in enumerate(zip(index, ends)):
            if lo < self._bins.size:
                levels[i] = float(self._bins[lo:max(hi, lo + 1)].max())
        top, bottom = self.RULER, self.height()
        middle, half = (top + bottom) / 2.0, (bottom - top) / 2.0 * 0.9
        path = QPainterPath()
        path.moveTo(columns[0], middle - levels[0] * half)
        for x, level in zip(columns[1:], levels[1:]):
            path.lineTo(x, middle - level * half)
        for x, level in zip(columns[::-1], levels[::-1]):
            path.lineTo(x, middle + level * half)
        path.closeSubpath()
        fill = QColor(theme.TEXT_FAINT)
        fill.setAlpha(80)
        painter.fillPath(path, fill)

    def _paint_hits(self, painter) -> None:
        drag = self._drag
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        for row in self.rows:
            live = drag is not None and drag["key"] == row["key"] and drag["live"]
            performed = row["performed"]
            lands = drag["seconds"] if live else row["sounds_at"]
            gain = drag["gain_db"] if live else row["gain_db"]
            self._paint_hit(painter, row, performed, lands, gain, live)

    def _paint_hit(self, painter, row, performed, lands, gain_db, live) -> None:
        top, bottom = self.RULER, self.height()
        middle = (top + bottom) / 2.0
        silenced = row["mute"]
        colour = QColor(theme.PLAYHEAD if live else (
            theme.TEXT_FAINT if silenced else theme.ACCENT
        ))
        xp, xl = self.x_of(performed), self.x_of(lands)

        # Where it was performed, but only once it has moved: two lines on top
        # of each other say nothing, and there is one per hit.
        if abs(xl - xp) > 1.5:
            pen = QPen(QColor(theme.TEXT_DIM), 1)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(xp, top), QPointF(xp, bottom))

        # Where it will sound.
        painter.setPen(QPen(colour, 2 if live else 1))
        if silenced:
            pen = QPen(colour, 1)
            pen.setStyle(Qt.PenStyle.DotLine)
            painter.setPen(pen)
        painter.drawLine(QPointF(xl, top), QPointF(xl, bottom))
        painter.setBrush(colour if not silenced else Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(colour, 1.5))
        radius = 4.0 + 3.0 * float(np.clip(row["velocity"], 0.0, 1.0))
        painter.drawEllipse(QPointF(xl, middle), radius, radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        label = INITIALS.get(row["lane"], "?")
        if silenced:
            label += " ✕"
        elif abs(gain_db) > 0.05:
            label += f" {gain_db:+.0f} dB"
        painter.setPen(theme.c(theme.TEXT if not silenced else theme.TEXT_FAINT))
        painter.drawText(QPointF(xl + radius + 3, middle - radius - 2), label)

    # -- mouse ---------------------------------------------------------------
    def _audition(self, key: str) -> None:
        if self.owner.listen():
            self.studio.audition_beat_hit(self.clip_id, key)

    def mousePressEvent(self, event) -> None:
        self.setFocus()
        point = event.position()
        row = self.hit_at(point)

        if event.button() == Qt.MouseButton.RightButton:
            if row is not None and self.studio.silence_beat_hit(self.clip_id, row["key"]):
                self.owner.after_edit()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if row is not None:
            self._drag = {
                "key": row["key"], "press": QPointF(point),
                "grab": self.seconds_at(point.x()) - row["sounds_at"],
                "start_seconds": row["sounds_at"], "seconds": row["sounds_at"],
                "start_gain": row["gain_db"], "gain_db": row["gain_db"],
                "moved": row["moved"], "live": False, "timed": False, "levelled": False,
            }
            self._audition(row["key"])
            return
        self._scrubbing = True
        self.seekRequested_emit(point.x())

    def seekRequested_emit(self, x: float) -> None:
        self.owner.seekRequested.emit(max(0.0, self.seconds_at(x)))

    def mouseMoveEvent(self, event) -> None:
        point = event.position()
        if self._scrubbing:
            self.seekRequested_emit(point.x())
            return
        drag = self._drag
        if drag is None:
            return
        travel = point - drag["press"]
        if not drag["live"] and abs(travel.x()) + abs(travel.y()) < 3:
            return
        drag["live"] = True
        if abs(travel.x()) >= TIME_DEADZONE_PX:
            drag["timed"] = True
        if abs(travel.y()) >= LEVEL_DEADZONE_PX:
            drag["levelled"] = True
        if drag["timed"]:
            drag["seconds"] = max(0.0, self.seconds_at(point.x()) - drag["grab"])
        if drag["levelled"]:
            drag["gain_db"] = float(np.clip(
                drag["start_gain"] - travel.y() / PX_PER_DB, -40.0, 12.0
            ))
        self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._scrubbing = False
        drag, self._drag = self._drag, None
        if drag is None or not drag["live"]:
            return
        seconds = gain = None
        if drag["timed"]:
            # The hand offset is on top of whatever tightening did, so it is
            # measured against where the hit was going to land.
            seconds = drag["moved"] + (drag["seconds"] - drag["start_seconds"])
        if drag["levelled"]:
            gain = round(drag["gain_db"], 1)
        if (seconds is not None or gain is not None) and self.studio.edit_beat_hit(
            self.clip_id, drag["key"], seconds=seconds, gain_db=gain,
        ):
            self.owner.after_edit()
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        row = self.hit_at(event.position())
        if row is not None:
            self._audition(row["key"])

    def wheelEvent(self, event) -> None:
        """Ctrl+wheel zooms about the cursor; a plain wheel scrolls sideways."""
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return
        span = self.x1 - self.x0
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            at = self.seconds_at(event.position().x())
            wanted = float(np.clip(span * (0.8 ** steps), 0.05,
                                   max(0.5, self._duration) + 2.0))
            share = (at - self.x0) / max(1e-6, span)
            self.x0 = at - share * wanted
            self.x1 = self.x0 + wanted
        else:
            shift = -steps * span * 0.15
            self.x0 += shift
            self.x1 += shift
        limit = max(0.5, self._duration)
        width = self.x1 - self.x0
        if self.x0 < -0.5:
            self.x0, self.x1 = -0.5, -0.5 + width
        if self.x1 > limit + 2.0:
            self.x0, self.x1 = limit + 2.0 - width, limit + 2.0
        self.update()
        event.accept()
