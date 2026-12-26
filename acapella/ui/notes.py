"""The note editor: a piano roll for the written parts.

This is where the MIDI itself is edited -- the notes you sing against, and the
targets pitch correction aims at. Editing is gesture-based: a drag previews
while the button is held and commits once on release, so one gesture is one
undo step. Clicking or dragging a note sounds it, because a score editor you
cannot hear is only half a score editor.

The mouse works the way FL Studio's piano roll does, with no tool to pick
first:

* left-click empty space writes a note as long as the last one you placed,
  resized or clicked (keep the button down and drag to set its length);
* left-drag a note to move it, or its right edge to lengthen it;
* right-click a note to delete it, and right-drag to delete every note the
  pointer passes over -- one undo step for the whole sweep;
* Ctrl-drag on empty space draws a selection box.

A time ruler along the top shows the bars and moves the playhead: click it to
jump there, drag along it to scrub.
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QLineF, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygon
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..audio.engine import TransportState
from ..core import score_edit
from ..core.model import Note, ScorePart, Track
from ..core.studio import Studio
from . import theme
from .widgets import ToolStrip

ROW_HEIGHT = 13
#: Rows grow to fill the height available, up to this. Past it a piano roll
#: stops looking like one and a phrase no longer fits on screen at once.
MAX_ROW_HEIGHT = 26
#: The smallest a row may shrink to so that a part's whole range fits the roll (a
#: bass line over an octave and a half in a short editor pane): every note on screen
#: matters more than a roomy row. An empty roll keeps ``ROW_HEIGHT`` to draw in.
MIN_FIT_ROW_HEIGHT = 7
#: Opening a part never zooms in further than this, px per beat, however short it is.
FIT_MAX_PX_PER_BEAT = 96.0
KEY_WIDTH = 46
#: The time ruler along the top of the roll.
RULER_HEIGHT = 22
MIN_PX_PER_BEAT = 4.0
MAX_PX_PER_BEAT = 240.0
EDGE_GRAB = 6

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BLACK_KEYS = {1, 3, 6, 8, 10}
#: The scale's steps above its root.
SCALE_STEPS = {"major": (0, 2, 4, 5, 7, 9, 11), "minor": (0, 2, 3, 5, 7, 8, 10)}


def scale_classes(root: int, mode: str) -> set[int]:
    """The pitch classes (0-11) in a key."""
    return {(root + step) % 12 for step in SCALE_STEPS.get(mode, SCALE_STEPS["major"])}


def snap_to_scale(pitch: int, classes: set[int]) -> int:
    """The nearest pitch in the scale (the higher one on a tie)."""
    if not classes or pitch % 12 in classes:
        return pitch
    for d in (1, -1, 2, -2):
        if (pitch + d) % 12 in classes:
            return pitch + d
    return pitch

#: (label, beats) for the snap selector. 0 means no snapping.
SNAP_CHOICES = [
    ("Bar", -1.0), ("1/2", 2.0), ("1/4", 1.0), ("1/8", 0.5),
    ("1/8T", 1.0 / 3.0), ("1/16", 0.25), ("1/32", 0.125), ("Off", 0.0),
]


from .piano_keys import note_name  # noqa: E402,F401 - the one octave convention (60 = C4)


def parse_lyric_tokens(text: str) -> list[str]:
    """'Ma-ry did _ you' -> ['Ma-', 'ry', 'did', '', 'you']: one entry per note.

    A syllable that continues its word keeps a trailing hyphen ("Ma-"), the MIDI / score convention: the AI
    singer rebuilds "Mary" from it and pronounces the word, not "mah" + "rye"."""
    out: list[str] = []
    for word in text.split():
        if word == "_":
            out.append("")
            continue
        pieces = [p for p in word.split("-") if p != ""]   # "know-" / "-ing": stray hyphens are not notes
        for k, p in enumerate(pieces):
            if p == "_":
                out.append("")
            else:
                out.append(p + "-" if k < len(pieces) - 1 or (word.endswith("-") and k == len(pieces) - 1)
                           else p)
    return out


def lyrics_text(notes, rest_beats: float = 0.75) -> str:
    """The inverse, for editing: syllables (or _) separated by spaces, a new line at each rest."""
    lines, cur = [], []
    prev_end = None
    for n in notes:
        if prev_end is not None and n.start_beat - prev_end >= rest_beats and cur:
            lines.append(" ".join(cur))
            cur = []
        token = (n.lyric or "").strip().replace(" ", "_") or "_"
        if cur and cur[-1].endswith("-") and token != "_":
            cur[-1] += token            # "Ma-" "ry" -> "Ma-ry", as it was typed
        else:
            cur.append(token)
        prev_end = n.end_beat
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def edge_grab(rect: QRect) -> int:
    """How close to a note's right edge still means "lengthen it".

    Capped against the note's own drawn width. At the widest zoom -- 4 px a
    beat, which is what you zoom to to see a whole song -- a quarter note is
    4 px wide, so a flat 6 px threshold made every press but the leftmost
    pixel a resize. The release then lengthened the note instead of moving it,
    and a part is strictly monophonic, so normalise() deleted every note the
    lengthened one now covered. The middle of a note is always a move, however
    narrow it is drawn.
    """
    return min(EDGE_GRAB, max(1, rect.width() // 3))


# The piano keys are shared with the Pitch editor (ui/piano_keys.py).
from .piano_keys import KeyboardStrip, PitchView  # noqa: E402,F401


class TimeRuler(QWidget):
    """Bar numbers along the top of the roll; click or drag it to scrub.

    Like :class:`KeyboardStrip` it keeps no copy of the canvas's geometry: it
    reads the zoom off the canvas on every use, and ``offset`` is the roll's
    horizontal scroll position, so bar 5 on the ruler is always over bar 5 of
    the notes. It scrubs the same way the arrangement's ruler does -- a seek,
    plus a short grain of the mix while the transport is stopped.
    """

    seek = Signal(float)

    #: Don't fire scrub grains faster than this while dragging.
    SCRUB_INTERVAL = 0.07

    def __init__(self, canvas: "NoteCanvas", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.canvas = canvas
        self.offset = 0
        self.playhead_beat = 0.0
        self._scrubbing = False
        self._last_scrub = 0.0
        self.setFixedHeight(RULER_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setToolTip(
            "Time ruler: click to move the playhead there, drag along it to "
            "scrub through the song."
        )

    @property
    def studio(self) -> Studio:
        return self.canvas.studio

    def x_of(self, beat: float) -> int:
        return self.canvas.x_of(beat) - self.offset

    def beat_at(self, x: int) -> float:
        return self.canvas.beat_at(x + self.offset)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.c(theme.BG_DEEP))
        tm = self.studio.project.score.tempo_map
        width, height = self.width(), self.height()
        painter.setFont(theme.mono_font(8))
        bar = max(0, tm.beat_to_bar(self.beat_at(0))[0])
        # Zoomed far out the numbers would overprint; label every nth bar.
        bar_px = tm.beats_per_bar(bar) * self.canvas.px_per_beat
        every = 1
        while bar_px * every < 28:
            every *= 2
        while True:
            beat = tm.bar_to_beat(bar)
            x = self.x_of(beat)
            if x > width:
                break
            if x >= -60:
                painter.setPen(QPen(theme.c(theme.GRID_BAR), 1))
                painter.drawLine(x, 4, x, height)
                if bar % every == 0:
                    painter.setPen(theme.c(theme.TEXT_DIM))
                    painter.drawText(x + 3, 13, str(bar + 1))
                if self.canvas.px_per_beat > 16:
                    sig = tm.signature_at_bar(bar)
                    unit = 4.0 / max(1, sig.denominator)
                    painter.setPen(QPen(theme.c(theme.GRID), 1))
                    for sub in range(1, max(1, sig.numerator)):
                        sx = self.x_of(beat + sub * unit)
                        painter.drawLine(sx, height - 6, sx, height)
            bar += 1
            if bar > 20000:
                break
        painter.setPen(QPen(theme.c(theme.LINE), 1))
        painter.drawLine(0, height - 1, width, height - 1)

        x = self.x_of(self.playhead_beat)
        if -8 <= x <= width + 8:
            painter.setPen(QPen(theme.c(theme.PLAYHEAD), 1))
            painter.drawLine(x, 0, x, height)
            head = QPolygon([QPoint(x - 5, 0), QPoint(x + 5, 0), QPoint(x, 8)])
            painter.setBrush(QBrush(theme.c(theme.PLAYHEAD)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(head)
        painter.end()

    def set_playhead(self, beat: float) -> None:
        old = self.x_of(self.playhead_beat)
        self.playhead_beat = beat
        new = self.x_of(beat)
        for x in (old, new):
            self.update(QRect(x - 6, 0, 13, self.height()))

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._scrubbing = True
        self._scrub_to(self.beat_at(int(event.position().x())))

    def mouseMoveEvent(self, event) -> None:
        if self._scrubbing and (event.buttons() & Qt.MouseButton.LeftButton):
            self._scrub_to(self.beat_at(int(event.position().x())))

    def mouseReleaseEvent(self, _event) -> None:
        if self._scrubbing:
            self._scrubbing = False
            self.studio.playback.scrub_end(self)

    #: Set by the editor: a pattern's own scrub (pattern beats), or None for the song.
    pattern_scrub = None

    def _scrub_to(self, beat: float) -> None:
        """Move the playhead and sound what is under it (a grain while stopped, play on
        from there while playing). A pattern scrubs its own time, not the song's."""
        if self.canvas.pattern is not None and self.pattern_scrub is not None:
            self.pattern_scrub(beat)
            self.set_playhead(beat)
            return
        self.seek.emit(beat)
        self.studio.playback.scrub_to(beat, owner=self)


class NoteCanvas(QWidget):
    """The grid, the notes, and every gesture that edits them."""

    changed = Signal()
    seek = Signal(float)
    selectionChanged = Signal()
    audition = Signal(int)
    #: Tab with ghost notes showing: keep them (the co-writer's suggestion).
    ghostAccepted = Signal()
    #: D or V pressed in the roll: switch to the Draw or Select tool.
    toolRequested = Signal(str)
    #: The zoom changed, so anything drawn to the canvas's scale must repaint.
    zoomed = Signal()
    #: F pressed in the roll: put every note of the part back on screen.
    fitRequested = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.part_id = ""
        self.px_per_beat = 48.0
        self.lowest = 48
        self.highest = 84
        self.snap_beats = 0.5
        self.playhead_beat = 0.0
        self.selected: set[str] = set()
        #: "select" (the default: a stray click never writes a note -- double-click
        #: empty space for one) or "draw" -- click empty space to write a note.
        self.tool = "select"
        #: The pencil writes notes as long as the last one you touched --
        #: placed, resized or just clicked, as in FL Studio.
        self._last_length = 0.0
        self.setToolTip(self.TIPS["select"])

        #: "", "move", "resize", "band", "draw" or "erase".
        self._mode = ""
        #: Notes a right-drag has swept over: hidden now, deleted on release.
        self._erasing: set[str] = set()
        self._erase_last = QPoint()
        self._anchor = QPoint()
        #: The pitch the pencil is drawing on, while it is held down.
        self._draw_pitch = 60
        self._delta_beats = 0.0
        self._delta_pitch = 0
        self._band = QRect()
        self._last_audition = -1
        # Where the grabbed note began, so snapping lands the *note* on the
        # grid rather than wherever inside it the cursor happened to be.
        self._grab_start = 0.0
        self._grab_end = 0.0

        #: Suggested notes (start, end, pitch, velocity) drawn as ghosts over the
        #: part: the co-writer's idea, not yet written in.
        self.ghost: list[tuple[float, float, int, int]] = []

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    #: The roll's tooltip for each tool: it used to say "click empty space to write a note" while the
    #: default Select tool, which never writes on a click, was on.
    TIPS = {
        "select": "The written notes of this part: higher rows are higher pitches, and time runs left to "
                  "right. Select tool: click a note to pick it, drag empty space to select a group, "
                  "double-click empty space to write a note. Drag a note to move it or its right edge to "
                  "lengthen it; right-click a note to delete it (right-drag deletes every note you sweep "
                  "over). Press D for the Draw tool.",
        "draw": "The written notes of this part: higher rows are higher pitches, and time runs left to "
                "right. Draw tool: click empty space to write a note (drag to set its length). Drag a note "
                "to move it or its right edge to lengthen it; right-click a note to delete it (right-drag "
                "deletes every note you sweep over); Ctrl-drag selects a group. Press V for the Select tool.",
    }

    def set_tool(self, tool: str) -> None:
        """"draw" or "select", with the tooltip that describes it."""
        self.tool = "draw" if tool == "draw" else "select"
        self.setToolTip(self.TIPS[self.tool])

    def set_ghost(self, notes) -> None:
        self.ghost = list(notes or [])
        if self.ghost:
            lo = min(n[2] for n in self.ghost)
            hi = max(n[2] for n in self.ghost)
            if lo < self.lowest or hi > self.highest:
                self.lowest = min(self.lowest, lo - 2)
                self.highest = max(self.highest, hi + 2)
                self.recompute_size()
        self.update()

    def focusNextPrevChild(self, forward: bool) -> bool:
        # Tab belongs to the ghost notes while there are some to keep.
        if self.ghost:
            return False
        return super().focusNextPrevChild(forward)

    # -- model -------------------------------------------------------------
    @property
    def part(self) -> ScorePart | None:
        """The part being edited -- or a melodic pattern, which edits the same way."""
        if not self.part_id:
            return None
        project = self.studio.project
        return project.score.part_by_id(self.part_id) or self.pattern

    @property
    def pattern(self):
        """The melodic pattern open in the roll, or None for a song part."""
        pattern = self.studio.project.pattern_by_id(self.part_id) if self.part_id else None
        # "kit": a step pattern's beatbox rows, as notes at drum pitches (core/rack.py).
        return pattern if pattern is not None and getattr(pattern, "kind", "drums") in ("notes", "kit") else None

    def set_part(self, part_id: str) -> None:
        self.part_id = part_id
        self.selected.clear()
        self.frame_part()
        self.recompute_size()
        self.update()
        self.selectionChanged.emit()

    #: Rows of air kept above and below the part, so there is somewhere to
    #: drag a note to.
    MARGIN_ROWS = 3

    def _wanted_rows(self) -> tuple[int, int] | None:
        part = self.part
        if part is None or not part.notes:
            return None
        low, high = part.pitch_range()
        return max(12, low - self.MARGIN_ROWS), min(108, high + self.MARGIN_ROWS)

    def frame_part(self) -> None:
        """Frame the rows on the part afresh -- what opening a part does."""
        wanted = self._wanted_rows()
        if wanted is not None:
            self.lowest, self.highest = wanted

    def reframe(self) -> bool:
        """Widen the rows so every note of the part is inside them.

        The framed range used to be derived only in :meth:`set_part`, so an
        edit that moved notes further than the margin -- "+12", Shift+Up, a
        transpose from another panel -- put every note outside the rows the
        canvas has. They were drawn at a negative y, and since the canvas is
        exactly ``rows * row_height`` tall the scroll bar had nothing to reach
        them with: the roll simply went blank.

        Only ever widens. Narrowing it as well would make the roll jump about
        while a part is being edited note by note.
        """
        wanted = self._wanted_rows()
        if wanted is None:
            return False
        lowest, highest = min(self.lowest, wanted[0]), max(self.highest, wanted[1])
        if (lowest, highest) == (self.lowest, self.highest):
            return False
        self.lowest, self.highest = lowest, highest
        return True

    # -- geometry ----------------------------------------------------------
    def song_beats(self) -> float:
        # The whole song and plenty of room after it, so there is always
        # somewhere to write the next phrase. A pattern is as long as it is.
        if self.pattern is not None:
            return float(self.pattern.length_beats)
        return max(16.0, self.studio.project.end_beat() + 32.0)

    def recompute_size(self) -> None:
        """Size the roll to its content, but never smaller than the viewport.

        The canvas used to be exactly ``rows * ROW_HEIGHT`` tall -- 37 rows at
        13 px is 481 px -- so on any real screen the piano roll sat in a band
        with dead space under it, however much room the window had. Filling the
        viewport is what lets the rows grow (see :meth:`row_height`).
        """
        rows = max(1, self.highest - self.lowest + 1)
        width = int(self.song_beats() * self.px_per_beat) + 40
        height = rows * self.row_height()
        viewport = self.parentWidget()
        if viewport is not None:
            width = max(width, viewport.width())
            height = max(height, viewport.height())
        self.setMinimumSize(width, height)
        self.resize(width, height)

    def row_height(self) -> int:
        """How tall one semitone is, grown to use the height available.

        A fixed 13 px is unreadable on a large display and wastes most of it.
        """
        rows = max(1, self.highest - self.lowest + 1)
        viewport = self.parentWidget()
        if viewport is None or viewport.height() <= 0:
            return ROW_HEIGHT
        # A part with notes shrinks its rows (to MIN_FIT_ROW_HEIGHT) rather than leave some of
        # them below the fold: at a fixed 13 px floor a bass part's lowest notes opened out of sight.
        part = self.part
        floor = MIN_FIT_ROW_HEIGHT if part is not None and part.notes else ROW_HEIGHT
        return max(floor, min(MAX_ROW_HEIGHT, viewport.height() // rows))

    def x_of(self, beat: float) -> int:
        return int(beat * self.px_per_beat)

    def beat_at(self, x: int) -> float:
        return max(0.0, x / self.px_per_beat)

    def y_of(self, pitch: int) -> int:
        return (self.highest - pitch) * self.row_height()

    def pitch_at(self, y: int) -> int:
        return self.highest - int(y // self.row_height())

    def note_rect(self, note: Note) -> QRect:
        x0 = self.x_of(note.start_beat)
        x1 = self.x_of(note.end_beat)
        return QRect(
            x0, self.y_of(note.pitch) + 1,
            max(3, x1 - x0), self.row_height() - 2,
        )

    def snap(self, beat: float) -> float:
        if self.snap_beats == 0.0:
            return max(0.0, beat)
        if self.snap_beats < 0:                      # snap to bars
            tm = self.studio.project.score.tempo_map
            bar, offset = tm.beat_to_bar(max(0.0, beat))
            span = tm.beats_per_bar(bar)
            start = tm.bar_to_beat(bar)
            return start if offset < span / 2 else tm.bar_to_beat(bar + 1)
        return max(0.0, round(beat / self.snap_beats) * self.snap_beats)

    def note_at(self, point: QPoint) -> Note | None:
        part = self.part
        if part is None:
            return None
        for note in reversed(part.notes):
            if self.note_rect(note).adjusted(-1, -1, 1, 1).contains(point):
                return note
        return None

    # -- painting ----------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), theme.c(theme.BG_DEEP))
        part = self.part
        self._paint_rows(painter, event.rect())
        self._paint_grid(painter, event.rect())
        if self.pattern is not None:
            # Past the pattern's end: shaded, so its length reads at a glance.
            end_x = self.x_of(self.pattern.length_beats)
            if end_x < self.width():
                painter.fillRect(end_x, 0, self.width() - end_x, self.height(), theme.c("#000000", 110))
                painter.setPen(QPen(theme.c(theme.ACCENT), 2))
                painter.drawLine(end_x, 0, end_x, self.height())
        if part is not None:
            lo, hi = self._visible_beats(event.rect())
            self._paint_other_parts(painter, lo, hi)
            self._paint_notes(painter, part, lo, hi)
            if self.ghost:
                self._paint_ghost(painter, part, lo, hi)
        elif self.pattern is None:
            # An empty song opened on a blank grid and a full toolbar, with "No part selected" in a
            # corner: nothing said what to do. Say it where the eye is.
            view = self.visibleRegion().boundingRect()
            painter.setPen(theme.c(theme.TEXT_DIM))
            painter.drawText(view, Qt.AlignmentFlag.AlignCenter,
                             "Add a track to write notes" if not self.studio.project.tracks
                             else "Pick a track to see its notes")
        if self._mode == "band" and not self._band.isNull():
            painter.setPen(QPen(theme.c(theme.ACCENT), 1, Qt.PenStyle.DashLine))
            painter.fillRect(self._band, theme.c(theme.ACCENT, 40))
            painter.drawRect(self._band)
        elif self._mode == "draw" and part is not None:
            # The pencil's note before it is committed, drawn as it will be.
            preview = self._drawn_rect()
            painter.fillRect(preview, theme.c(QColor(part.color).name(), 235))
            painter.setPen(QPen(theme.c(theme.PLAYHEAD), 2))
            painter.drawRect(preview)

        x = self.x_of(self.playhead_beat)
        painter.setPen(QPen(theme.c(theme.PLAYHEAD), 1))
        painter.drawLine(x, 0, x, self.height())
        painter.end()

    #: Shade the song key's rows; snap drawn notes to the key; show the other parts faintly.
    show_scale = True
    snap_scale = False
    show_others = True

    def scale(self) -> set[int]:
        score = self.studio.project.score
        return scale_classes(int(getattr(score, "key_root", 0)), getattr(score, "key_mode", "major"))

    def snapped_pitch(self, y: int) -> int:
        """The row under ``y`` -- moved to the nearest note of the key when Snap to scale is on."""
        pitch = self.pitch_at(y)
        return snap_to_scale(pitch, self.scale()) if self.snap_scale else pitch

    def _paint_rows(self, painter: QPainter, visible: QRect) -> None:
        row = self.row_height()
        in_key = self.scale() if self.show_scale else set()
        for pitch in range(self.lowest, self.highest + 1):
            y = self.y_of(pitch)
            if y + row < visible.top() or y > visible.bottom():
                continue
            if pitch % 12 in BLACK_KEYS:
                painter.fillRect(0, y, self.width(), row, theme.c("#171b23"))
            if in_key and pitch % 12 in in_key:
                # The song's key, lightly: the rows a note "belongs" on stand out.
                painter.fillRect(0, y, self.width(), row, theme.c(theme.TEXT, 9))
            if pitch % 12 == 0:
                painter.setPen(QPen(theme.c(theme.LINE), 1))
                painter.drawLine(0, y + row, self.width(), y + row)

    def _paint_grid(self, painter: QPainter, visible: QRect) -> None:
        tm = self.studio.project.score.tempo_map
        bar = max(0, tm.beat_to_bar(self.beat_at(visible.left()))[0])
        while True:
            beat = tm.bar_to_beat(bar)
            x = self.x_of(beat)
            if x > visible.right():
                break
            # The bar numbers are on the time ruler above the roll.
            painter.setPen(QPen(theme.c(theme.GRID_BAR), 1))
            painter.drawLine(x, 0, x, self.height())
            if self.px_per_beat > 20:
                per_bar = int(tm.beats_per_bar(bar))
                painter.setPen(QPen(theme.c(theme.GRID), 1))
                for sub in range(1, per_bar):
                    sx = self.x_of(beat + sub)
                    painter.drawLine(sx, 0, sx, self.height())
            bar += 1
            if bar > 20000:
                break

    def _visible_beats(self, visible: QRect) -> tuple[float, float]:
        """The beat span a dirty rect covers, with room for a note mid-drag.

        The note passes used to cull against ``self.width()``, which is the
        whole scrollable canvas -- 32000 px on a 160-bar song -- so nothing was
        ever culled and every frame of a drag drew all 5120 notes of the score
        instead of the 492 on screen. The dirty rect Qt hands a scrolled widget
        is the viewport, which is the span worth drawing.
        """
        # A selected note is drawn where the drag has put it, so the span has
        # to reach back to where such a note started.
        slack = abs(self._delta_beats) + 1.0
        return (self.beat_at(visible.left()) - slack,
                self.beat_at(visible.right()) + slack)

    def _paint_other_parts(self, painter: QPainter, lo: float, hi: float) -> None:
        """Ghost the other voices so a part can be edited in context."""
        if self.pattern is not None or not self.show_others:
            return                   # a pattern has its own timeline, not the song's
        painter.setPen(Qt.PenStyle.NoPen)
        for other in self.studio.project.score.parts:
            if other.id == self.part_id:
                continue
            colour = QColor(other.color)
            colour.setAlpha(44)
            painter.setBrush(colour)
            for note in other.notes:
                if note.end_beat < lo or note.start_beat > hi:
                    continue
                if not (self.lowest <= note.pitch <= self.highest):
                    continue
                painter.drawRect(self.note_rect(note))

    def _paint_ghost(self, painter: QPainter, part: ScorePart, lo: float, hi: float) -> None:
        """The co-writer's suggestion: see-through, dashed, with its note names. A ghost note may carry a lane
        name and colour (start, end, pitch, velocity, lane, colour): a new part, labelled at its first note."""
        painter.setFont(QFont("Segoe UI", 7))
        labelled: set[str] = set()
        for g in self.ghost:
            start, end, pitch = g[0], g[1], g[2]
            lane = g[4] if len(g) > 4 else ""
            colour = QColor(g[5]) if len(g) > 5 and g[5] else QColor(part.color)
            if end < lo or start > hi:
                continue
            rect = QRect(self.x_of(start), self.y_of(pitch),
                         max(3, int((end - start) * self.px_per_beat)), self.row_height())
            fill = QColor(colour)
            fill.setAlpha(80)
            painter.fillRect(rect, fill)
            painter.setPen(QPen(colour if lane else theme.c(theme.PLAYHEAD), 1, Qt.PenStyle.DashLine))
            painter.drawRect(rect)
            if rect.width() > 26:
                painter.setPen(theme.c(theme.TEXT))
                painter.drawText(rect.adjusted(3, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter,
                                 note_name(pitch))
            if lane and lane not in labelled:
                labelled.add(lane)
                tag = f"{lane} (idea)"
                painter.setPen(colour)
                x = max(rect.x(), self.visibleRegion().boundingRect().left() + 4)   # in view
                painter.drawText(QRect(x, rect.y() - 14, 180, 13), Qt.AlignmentFlag.AlignLeft, tag)

    def _paint_notes(self, painter: QPainter, part: ScorePart,
                     lo: float, hi: float) -> None:
        base = theme.legible(part.color, 150)
        painter.setFont(QFont("Segoe UI", 7))
        for note in part.notes:
            if note.end_beat < lo or note.start_beat > hi:
                continue
            if note.id in self._erasing:
                continue                      # swept by a right-drag
            rect = self.note_rect(note)
            if note.id in self.selected and self._mode in ("move", "resize"):
                rect = rect.translated(int(self._delta_beats * self.px_per_beat),
                                       -self._delta_pitch * self.row_height())
                if self._mode == "resize":
                    rect = self.note_rect(note)
                    rect.setWidth(max(3, rect.width()
                                      + int(self._delta_beats * self.px_per_beat)))

            chosen = note.id in self.selected
            # Brighter the harder it is played (velocity), so dynamics show at a glance.
            strength = max(0.0, min(1.0, getattr(note, "velocity", 96) / 127.0))
            alpha = 235 if chosen else int(70 + 165 * strength)
            painter.fillRect(rect, theme.c(base.name(), alpha))
            painter.setPen(QPen(theme.c(theme.PLAYHEAD if chosen else base.darker(150).name()),
                                2 if chosen else 1))
            painter.drawRect(rect)
            lyric = (note.lyric or "").strip() if getattr(self, "show_lyrics", True) else ""
            if lyric:
                # The sung syllable, in bold: what the AI voice will sing on this note. Drawn even on a
                # narrow note (trimmed to fit) so every syllable's place can be checked.
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.setPen(theme.c("#0b0e14"))
                room = max(1, rect.width() - 4)
                text = painter.fontMetrics().elidedText(lyric, Qt.TextElideMode.ElideRight, room)
                if rect.width() < 14:
                    text = lyric[:1]
                painter.drawText(rect.adjusted(2, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, text)
                painter.setFont(QFont("Segoe UI", 7))
            elif rect.width() > 26:
                painter.setPen(theme.c("#10131a"))
                painter.drawText(rect.adjusted(3, 0, -2, 0),
                                 Qt.AlignmentFlag.AlignVCenter, note_name(note.pitch))

    # -- gestures ----------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        part = self.part
        if part is None:
            return
        self._just_drawn = ""
        self.setFocus()
        if (event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.AltModifier):
            self.seek.emit(self.beat_at(point.x()))       # Alt+click: the playhead goes here
            return
        note = self.note_at(point)
        additive = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)

        if event.button() == Qt.MouseButton.RightButton:
            # FL Studio: right-click deletes, right-drag deletes everything
            # it passes over. The notes vanish as the pointer reaches them,
            # and the whole sweep is one Studio edit -- one undo step -- when
            # the button comes up.
            if self._mode not in ("", "erase"):
                return                        # mid-way through a left drag
            self._mode = "erase"
            self._erasing = set()
            self._erase_last = point
            if note is not None:
                self._erasing.add(note.id)
            self.update()
            return
        if self._mode == "erase":
            return

        if note is None:
            ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            if self.tool == "draw" and not (ctrl or additive):
                self._draw_note(point)
                return
            if not additive:
                self.selected.clear()
            self._mode = "band"
            self._anchor = point
            self._band = QRect(point, point)
            self.selectionChanged.emit()
            self.update()
            return

        if additive:
            self.selected.add(note.id)
        elif note.id not in self.selected:
            self.selected = {note.id}

        self._last_length = note.duration
        rect = self.note_rect(note)
        self._mode = "resize" if abs(rect.right() - point.x()) <= edge_grab(rect) else "move"
        self._anchor = point
        self._grab_start = note.start_beat
        self._grab_end = note.end_beat
        self._delta_beats = 0.0
        self._delta_pitch = 0
        self._last_audition = note.pitch
        self.audition.emit(note.pitch)
        self.selectionChanged.emit()
        self.update()

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        if self._mode == "":
            note = self.note_at(point)
            rect = self.note_rect(note) if note is not None else None
            if rect is not None and abs(rect.right() - point.x()) <= edge_grab(rect):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            else:
                self.unsetCursor()
            return

        if self._mode == "band":
            self._band = QRect(self._anchor, point).normalized()
            self.update()
            return

        if self._mode == "erase":
            self._sweep(self._erase_last, point)
            self._erase_last = point
            return

        raw = self.beat_at(point.x()) - self.beat_at(self._anchor.x())
        if self.snap_beats == 0.0:
            self._delta_beats = raw
        elif self._mode in ("resize", "draw"):
            self._delta_beats = self.snap(self._grab_end + raw) - self._grab_end
        else:
            self._delta_beats = self.snap(self._grab_start + raw) - self._grab_start
        if self._mode == "move":
            self._delta_pitch = self.pitch_at(point.y()) - self.pitch_at(self._anchor.y())
            first = self._first_selected()
            if first is not None:
                pitch = first.pitch + self._delta_pitch
                if pitch != self._last_audition:
                    self._last_audition = pitch
                    self.audition.emit(pitch)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._mode == "erase":
            if event.button() == Qt.MouseButton.RightButton:
                self._commit_erase()
            return
        if event.button() == Qt.MouseButton.RightButton:
            return              # a right tap mid-way through a left drag does not end the drag
        mode, self._mode = self._mode, ""
        self.unsetCursor()
        if mode == "band":
            self._select_in_band()
            self._band = QRect()
            self.update()
            return
        if mode == "draw":
            self._commit_drawn_note()
            self._delta_beats = 0.0
            self.update()
            return
        if not self.selected or mode == "":
            return

        ids = list(self.selected)
        if mode == "move" and (self._delta_beats or self._delta_pitch):
            self.studio.move_score_notes(
                self.part_id, ids, self._delta_beats, self._delta_pitch
            )
            self.changed.emit()
        elif mode == "resize" and self._delta_beats:
            self.studio.resize_score_notes(self.part_id, ids, self._delta_beats, "end")
            first = self._first_selected()
            if first is not None:
                self._last_length = first.duration
            self.changed.emit()
        self._delta_beats = 0.0
        self._delta_pitch = 0
        self.update()

    def _sweep(self, a: QPoint, b: QPoint) -> None:
        """Mark every note the pointer crossed between ``a`` and ``b``.

        Testing only the end point of each mouse event would skip the short
        notes a quick sweep jumps clean over.
        """
        part = self.part
        if part is None:
            return
        line = QLineF(QPointF(a), QPointF(b))
        steps = max(1, int(line.length() // 2))
        points = [line.pointAt(i / steps).toPoint() for i in range(steps + 1)]
        hit = False
        for note in part.notes:
            if note.id in self._erasing:
                continue
            rect = self.note_rect(note).adjusted(-1, -1, 1, 1)
            if any(rect.contains(pt) for pt in points):
                self._erasing.add(note.id)
                hit = True
        if hit:
            self.update()

    def _commit_erase(self) -> None:
        ids, self._erasing = list(self._erasing), set()
        self._mode = ""
        if ids:
            self.studio.remove_score_notes(self.part_id, ids)
            self.selected.difference_update(ids)
            self.changed.emit()
            self.selectionChanged.emit()
        self.update()

    def _draw_note(self, point: QPoint) -> None:
        """Pencil: put a note down, and keep dragging to set its length.

        Nothing is committed until the button comes up. Adding on the press and
        resizing on the release was two undo steps for one gesture -- the first
        Ctrl+Z only shortened the note back to the pencil's default length and
        left it in the score, reading as "undo did nothing".
        """
        beat = self.beat_at(point.x())
        step = self.snap_beats
        # The note starts in the grid cell you clicked, not the nearest line.
        if step > 0:
            start = math.floor(beat / step) * step
            default = step
        elif step < 0:                               # bars
            tm = self.studio.project.score.tempo_map
            bar = tm.beat_to_bar(beat)[0]
            start = tm.bar_to_beat(bar)
            default = tm.beats_per_bar(bar)
        else:
            start = self.snap(beat)
            default = 1.0
        # FL Studio's "last used length": as long as the last note placed,
        # resized or clicked; the snap length until there is one.
        length = self._last_length or default
        self.selected.clear()
        self._mode = "draw"
        self._anchor = point
        self._draw_pitch = self.snapped_pitch(point.y())
        self._grab_start = start
        self._grab_end = start + length
        self._delta_beats = 0.0
        self._delta_pitch = 0
        self._last_audition = self._draw_pitch
        self.audition.emit(self._draw_pitch)
        self.selectionChanged.emit()
        self.update()

    def _drawn_rect(self) -> QRect:
        """Where the pencil's note will land, as it is being dragged out."""
        end = max(self._grab_end + self._delta_beats,
                  self._grab_start + score_edit.MIN_LENGTH)
        x0, x1 = self.x_of(self._grab_start), self.x_of(end)
        return QRect(x0, self.y_of(self._draw_pitch) + 1,
                     max(3, x1 - x0), self.row_height() - 2)

    def _commit_drawn_note(self) -> None:
        end = max(self._grab_end + self._delta_beats,
                  self._grab_start + score_edit.MIN_LENGTH)
        added = self.studio.add_score_note(
            self.part_id, self._grab_start, end, self._draw_pitch
        )
        if added is None:
            return
        self.selected = {added.id}
        self._last_length = added.duration
        #: The note this click wrote: the second click of a double-click lands on it, and must not
        #: then open its lyric box (double-click empty space adds a note, with either tool).
        self._just_drawn = added.id
        self.changed.emit()
        self.selectionChanged.emit()

    _just_drawn = ""

    def prune_selection(self) -> bool:
        """Forget selected notes the part no longer has (an undo took them away). True if any went."""
        part = self.part
        have = {n.id for n in part.notes} if part is not None else set()
        gone = self.selected - have
        if gone:
            self.selected -= gone
        return bool(gone)

    def edit_lyric(self, note) -> bool:
        """Ask for the syllable sung on one note. Returns True if it changed."""
        from PySide6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(
            self, "Lyric", f"Syllable sung on this {note_name(note.pitch)} (empty for none):",
            text=note.lyric or "")
        if not ok:
            return False
        changed = bool(self.studio.set_score_lyrics(self.part_id, {note.id: text.strip()}))
        if changed:
            self.changed.emit()
        self.update()
        return changed

    def mouseDoubleClickEvent(self, event) -> None:
        part = self.part
        if part is None:
            return
        hit = self.note_at(event.position().toPoint())
        just_drawn, self._just_drawn = self._just_drawn, ""
        if hit is not None and hit.id == just_drawn:
            return                    # Draw: the first click of this double-click wrote the note
        if hit is not None:
            # double-click a note: type or fix the syllable sung on it
            self.selected = {hit.id}
            self.selectionChanged.emit()
            self.edit_lyric(hit)
            return
        point = event.position().toPoint()
        start = self.snap(self.beat_at(point.x()))
        length = abs(self.snap_beats) if self.snap_beats else 1.0
        added = self.studio.add_score_note(
            self.part_id, start, start + length, self.snapped_pitch(point.y())
        )
        if added is not None:
            self.selected = {added.id}
            self.audition.emit(added.pitch)
            self.changed.emit()
            self.selectionChanged.emit()
        self.update()

    def wheelEvent(self, event) -> None:
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.2 if event.angleDelta().y() > 0 else 1 / 1.2
            self.zoom_at(int(event.position().x()), factor)
            event.accept()
            return
        event.ignore()

    def zoom_at(self, x: int, factor: float) -> None:
        """Zoom, keeping the beat under ``x`` under ``x``.

        Zooming without touching the scroll position slid the notes out from
        under the pointer, which is what made the roll hard to steer.
        """
        from PySide6.QtWidgets import QAbstractScrollArea

        beat = self.beat_at(x)
        area = self.parent()
        while area is not None and not isinstance(area, QAbstractScrollArea):
            area = area.parent()
        bar = area.horizontalScrollBar() if area is not None else None
        keep = x - (bar.value() if bar is not None else 0)
        self.set_zoom(self.px_per_beat * factor)
        if bar is not None:
            bar.setValue(max(0, int(self.x_of(beat) - keep)))

    def keyPressEvent(self, event) -> None:
        key = event.key()
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if key == Qt.Key.Key_Tab and self.ghost:
            self.ghostAccepted.emit()
            event.accept()
            return
        if not event.modifiers() and key in (Qt.Key.Key_D, Qt.Key.Key_V):
            self.toolRequested.emit("draw" if key == Qt.Key.Key_D else "select")
            event.accept()
            return
        if not event.modifiers() and key == Qt.Key.Key_F:
            self.fitRequested.emit()
            event.accept()
            return
        if self.part is not None and ctrl and key in (
            Qt.Key.Key_A, Qt.Key.Key_C, Qt.Key.Key_X, Qt.Key.Key_V, Qt.Key.Key_D
        ):
            self._clipboard_key(key)
            event.accept()
            return
        if key == Qt.Key.Key_Escape and self.selected:
            self.selected.clear()
            self.selectionChanged.emit()
            self.update()
            return
        if not self.selected:
            super().keyPressEvent(event)
            return
        ids = list(self.selected)
        step = abs(self.snap_beats) or 0.25
        if self.snap_beats < 0:
            # Snap "Bar": a nudge is a bar (it was one beat, the -1 that stands for "bar").
            first = self._first_selected()
            tm = self.studio.project.score.tempo_map
            step = float(tm.beats_per_bar(tm.beat_to_bar(first.start_beat if first else 0.0)[0]))
        key = event.key()

        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.studio.remove_score_notes(self.part_id, ids)
            self.selected.clear()
        elif key == Qt.Key.Key_Left:
            self.studio.move_score_notes(self.part_id, ids, -step, 0)
        elif key == Qt.Key.Key_Right:
            self.studio.move_score_notes(self.part_id, ids, step, 0)
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            delta = 1 if key == Qt.Key.Key_Up else -1
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                delta *= 12
            self.studio.move_score_notes(self.part_id, ids, 0.0, delta)
            first = self._first_selected()
            if first is not None:
                self.audition.emit(first.pitch)
        else:
            super().keyPressEvent(event)
            return
        self.changed.emit()
        self.update()

    # -- clipboard ---------------------------------------------------------
    #: Shared by every part, so a line can be copied from one voice to another.
    _clipboard: list[tuple] = []

    def _chosen_notes(self) -> list[Note]:
        part = self.part
        if part is None:
            return []
        return sorted((n for n in part.notes if n.id in self.selected),
                      key=lambda n: n.start_beat)

    @staticmethod
    def _as_clip(notes: list[Note]) -> list[tuple]:
        """(offset, length, pitch, velocity, lyric, release velocity, expression) per note: a copy or a
        duplicate keeps each note's Lift and its Glide / Slide / Press curves, not only its pitch."""
        import copy

        first = notes[0].start_beat
        return [(n.start_beat - first, n.duration, n.pitch, n.velocity, n.lyric,
                 int(getattr(n, "release_velocity", 64)), copy.deepcopy(getattr(n, "expression", None) or {}))
                for n in notes]

    def _clipboard_key(self, key) -> None:
        part = self.part
        if key == Qt.Key.Key_A:
            self.selected = {n.id for n in part.notes}
        elif key in (Qt.Key.Key_C, Qt.Key.Key_X):
            chosen = self._chosen_notes()
            if not chosen:
                return
            NoteCanvas._clipboard = self._as_clip(chosen)
            if key == Qt.Key.Key_X:
                self.studio.remove_score_notes(self.part_id, [n.id for n in chosen])
                self.selected.clear()
                self.changed.emit()
        elif key == Qt.Key.Key_V:
            self._paste(NoteCanvas._clipboard, self.snap(self.playhead_beat))
        elif key == Qt.Key.Key_D:
            chosen = self._chosen_notes()
            if not chosen:
                return
            end = max(n.end_beat for n in chosen)
            step = abs(self.snap_beats) if self.snap_beats > 0 else 0.0
            if step:
                end = math.ceil(end / step - 1e-9) * step
            self._paste(self._as_clip(chosen), end)
        self.selectionChanged.emit()
        self.update()

    def _paste(self, notes, at: float) -> None:
        if not notes:
            return
        specs = [(at + n[0], at + n[0] + n[1], *n[2:]) for n in notes]
        made = self.studio.add_score_notes(self.part_id, specs)
        self.selected = {n.id for n in made}
        if made:
            self.audition.emit(made[0].pitch)
        self.changed.emit()

    # -- helpers -----------------------------------------------------------
    def _first_selected(self) -> Note | None:
        part = self.part
        if part is None:
            return None
        chosen = [n for n in part.notes if n.id in self.selected]
        return min(chosen, key=lambda n: n.start_beat) if chosen else None

    def _select_in_band(self) -> None:
        part = self.part
        if part is None or self._band.isNull():
            return
        for note in part.notes:
            if self._band.intersects(self.note_rect(note)):
                self.selected.add(note.id)
        self.selectionChanged.emit()

    def set_zoom(self, px_per_beat: float) -> None:
        self.px_per_beat = float(min(max(px_per_beat, MIN_PX_PER_BEAT), MAX_PX_PER_BEAT))
        self.recompute_size()
        self.update()
        self.zoomed.emit()

    def set_playhead(self, beat: float) -> None:
        old = self.x_of(self.playhead_beat)
        self.playhead_beat = beat
        new = self.x_of(beat)
        for x in (old, new):
            self.update(QRect(x - 2, 0, 5, self.height()))


class NoteEditor(QWidget):
    """Toolbar + keyboard + roll."""

    #: The line under the roll: the essentials (every shortcut is in its tooltip).
    HINT = "Double-click: add a note. D draws, V selects."

    changed = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(6)

        # Fourteen controls that cannot shrink: 851 px of minimum width, which
        # Qt handed to the window. In a strip they keep their size and scroll.
        #: Enough for the title, the part picker and the first tool button.
        bar = ToolStrip(least=260, spacing=6)
        self.tools = bar
        title = QLabel("Notes")
        title.setToolTip(
            "Write and edit the notes each part should sing. These are what the "
            "guide tones play and what tuning aims for."
        )
        title.setProperty("role", "title")
        # The tab above already says Notes: the part picker leads the toolbar.
        title.hide()

        self.part_combo = QComboBox()
        self.part_combo.setMinimumWidth(170)
        self.part_combo.setToolTip("Which part's notes you are editing")
        self.part_combo.currentIndexChanged.connect(self._part_chosen)
        bar.addWidget(self.part_combo)

        self.draw_tool = QPushButton("Draw")
        self.draw_tool.setCheckable(True)
        self.draw_tool.setToolTip(
            "Draw (D): click an empty spot to write a note as long as the last one "
            "you used, and keep dragging to set its length. Right-click a note to "
            "delete it; right-drag deletes every note you sweep over."
        )
        self.select_tool = QPushButton("Select")
        self.select_tool.setCheckable(True)
        self.select_tool.setChecked(True)
        self.select_tool.setToolTip(
            "Select (V, the default): click notes to pick them, drag a box round "
            "several. Double-click empty space to add a note. Right-click deletes."
        )
        tools = QButtonGroup(self)
        tools.setExclusive(True)
        tools.addButton(self.draw_tool)
        tools.addButton(self.select_tool)
        self.draw_tool.toggled.connect(lambda on: self.canvas.set_tool("draw" if on else "select"))
        bar.addWidget(self.draw_tool)
        bar.addWidget(self.select_tool)

        snap_label = QLabel("Snap")
        snap_label.setProperty("role", "dim")
        snap_label.setToolTip(
            "Snap: the grid that notes line up to as you draw and drag them"
        )
        bar.addWidget(snap_label)
        self.snap = QComboBox()
        for label, beats in SNAP_CHOICES:
            self.snap.addItem(label, beats)
        self.snap.setCurrentIndex(3)                 # 1/8
        self.snap.setAccessibleName("Snap")
        self.snap.setToolTip(
            "The grid notes line up to as you draw and move them. Choose Off to "
            "place notes freely."
        )
        for index, text in enumerate((
            "Line notes up to whole bars",
            "Line notes up to half notes (minims)",
            "Line notes up to quarter notes (crotchets, one beat)",
            "Line notes up to eighth notes (quavers, half a beat)",
            "Line notes up to eighth-note triplets (three per beat)",
            "Line notes up to sixteenth notes (semiquavers)",
            "Line notes up to thirty-second notes, for very fine placement",
            "No snapping: place notes exactly where you click",
        )):
            if index < self.snap.count():
                self.snap.setItemData(index, text, Qt.ItemDataRole.ToolTipRole)
        self.snap.currentIndexChanged.connect(self._snap_chosen)
        bar.addWidget(self.snap)

        self.lyrics_toggle = QPushButton("Lyrics")
        self.lyrics_toggle.setCheckable(True)
        self.lyrics_toggle.setChecked(True)
        self.lyrics_toggle.setToolTip(
            "Show the sung syllable on each note (bold), instead of its note name. "
            "Double-click a note to change its syllable"
        )
        self.lyrics_toggle.toggled.connect(self._lyrics_shown)
        bar.addWidget(self.lyrics_toggle)

        # Only the selected track's notes unless asked: the other parts are an off-by-default toggle,
        # remembered between runs.
        prefs = getattr(studio, "prefs", None)
        self.others_toggle = QPushButton("Other parts")
        self.others_toggle.setCheckable(True)
        self.others_toggle.setChecked(bool(getattr(prefs, "notes_show_others", False)))
        self.others_toggle.setToolTip("Show the other parts' notes faintly behind this one, to write in context")
        self.others_toggle.toggled.connect(self._others_shown)
        bar.addWidget(self.others_toggle)
        type_lyrics = QPushButton("Type lyrics...")
        type_lyrics.setToolTip(
            "Type the words for this part, starting at the selected note (or the first note): "
            "Ma-ry did you know -- one syllable per note, hyphens split a word, _ skips a note"
        )
        type_lyrics.clicked.connect(self._type_lyrics)
        self.type_lyrics_button = type_lyrics          # an action in the "more" menu (below)

        from PySide6.QtWidgets import QMenu

        from .icons import icon as _icon

        # Transpose: one button, its four moves in a menu (four buttons in a row read as clutter).
        self.transpose_button = QPushButton("Transpose ▲▼")
        self.transpose_button.setStyleSheet(f"QPushButton{{color:{theme.TEXT};font-weight:600;}}")
        self.transpose_button.setToolTip("Move the selected notes (or all of them) up or down a semitone or "
                                         "an octave")
        transpose_menu = QMenu(self.transpose_button)
        transpose_menu.setToolTipsVisible(True)
        self.transpose_button.setMenu(transpose_menu)
        bar.addWidget(self.transpose_button)
        self.transpose_actions = {}

        # Higher at the top of the list, lower at the bottom, like the keyboard beside the notes.
        for text, label, tip, slot in (
            ("+12", "▲▲  Up an octave  (+12)", "Move the selected notes (or all of them) up an octave",
             lambda: self._transpose(12)),
            ("+1", "▲  Up a semitone  (+1)", "Move the selected notes (or all of them) up a semitone",
             lambda: self._transpose(1)),
            (None, None, None, None),
            ("−1", "▼  Down a semitone  (−1)", "Move the selected notes (or all of them) down a semitone",
             lambda: self._transpose(-1)),
            ("−12", "▼▼  Down an octave  (−12)", "Move the selected notes (or all of them) down an octave",
             lambda: self._transpose(-12)),
        ):
            if text is None:
                transpose_menu.addSeparator()
                continue
            action = transpose_menu.addAction(label)
            action.setToolTip(tip)
            action.triggered.connect(lambda _c=False, f=slot: f())
            self.transpose_actions[text] = action

        quantize = QPushButton("Quantize")
        quantize.setToolTip("Snap the selected notes (or all of them) to the grid")
        quantize.clicked.connect(self._quantize)

        harmonize = QPushButton("Harmonize...")
        harmonize.setToolTip("Harmony for the selected notes, in the co-writer: three ideas to hear as ghost "
                             "notes before anything is written")
        harmonize.clicked.connect(self._harmonize)
        self.quantize_button, self.harmonize_button = quantize, harmonize

        # The less-used actions, one click further: "more" (the buttons stay, unshown, as their handlers).
        self.more_button = QPushButton()
        self.more_button.setIcon(_icon("more", theme.TEXT))
        self.more_button.setAccessibleName("More")
        # "..." already says "more": Qt's extra menu arrow beside it made it read "... v".
        self.more_button.setStyleSheet("QPushButton::menu-indicator { image: none; width: 0px; }")
        self.more_button.setToolTip("More: type lyrics, quantize, harmonize, key shading, mute note preview")
        more = QMenu(self.more_button)
        more.setToolTipsVisible(True)
        for button in (type_lyrics, quantize, harmonize):
            action = more.addAction(button.text())
            action.setToolTip(button.toolTip())
            action.triggered.connect(button.click)
            if button is harmonize:
                self.harmonize_action = action
                action.setVisible(False)            # shown once the window's Co-writer is attached
        more.addSeparator()
        fit = more.addAction("Show all notes  (F)")
        fit.setToolTip("Zoom and scroll so every note of this part is on screen -- what opening a part does")
        fit.triggered.connect(self.fit_part)
        self.fit_action = fit
        # The key's rows are shaded (the song's key is set in the transport, not here).
        self.scale_toggle = more.addAction("Shade the song's key")
        self.scale_toggle.setCheckable(True)
        self.scale_toggle.setChecked(True)
        self.scale_toggle.setToolTip("Shade the rows of the song's key, so in-key notes are easy to find")
        self.scale_toggle.toggled.connect(self._scale_shown)
        self.snap_scale_action = more.addAction("Snap to scale")
        self.snap_scale_action.setCheckable(True)
        self.snap_scale_action.setToolTip("Notes you draw land on the song's key: an out-of-key row moves to "
                                          "the nearest note of the scale")
        self.snap_scale_action.toggled.connect(self._snap_scale)
        # Clicking or dragging a note always plays it; this quiets that.
        self.mute_preview_action = more.addAction("Mute note preview")
        self.mute_preview_action.setCheckable(True)
        self.mute_preview_action.setChecked(bool(getattr(prefs, "notes_mute_preview", False)))
        self.mute_preview_action.setToolTip("Don't play notes as you click, draw or drag them")
        self.mute_preview_action.toggled.connect(lambda on: self._remember("notes_mute_preview", bool(on)))
        self.more_button.setMenu(more)
        self.more_actions = {a.text(): a for a in more.actions()
                             if a.text() and not a.isCheckable() and a is not self.fit_action}

        # Velocity of the selected notes (or of every note), and set / scale / humanize.
        vel_label = QLabel("Vel")
        vel_label.setProperty("role", "dim")
        bar.addWidget(vel_label)
        from PySide6.QtWidgets import QSpinBox as _Spin

        self.velocity = _Spin()
        self.velocity.setRange(1, 127)
        self.velocity.setValue(96)
        self.velocity.setToolTip("Velocity (how hard) of the selected notes: type a value and press Enter "
                                 "to set them all. The lane under the roll shows every note's bar.")
        self.velocity.editingFinished.connect(self._velocity_typed)
        bar.addWidget(self.velocity)
        vel_menu = QPushButton("Velocity ▾")
        vel_menu.setToolTip("Set, scale or humanize the velocity of the selected notes (or all of them)")
        vel_menu.clicked.connect(lambda: self._velocity_menu(vel_menu))
        bar.addWidget(vel_menu)

        from PySide6.QtWidgets import QSpinBox

        self.pattern_bars_label = QLabel("Bars")
        self.pattern_bars_label.setProperty("role", "dim")
        bar.addWidget(self.pattern_bars_label)
        self.pattern_bars = QSpinBox()
        self.pattern_bars.setRange(1, 64)
        self.pattern_bars.setToolTip("How long this pattern is; every copy in the song follows")
        self.pattern_bars.valueChanged.connect(self._pattern_bars_changed)
        bar.addWidget(self.pattern_bars)
        for w in (self.pattern_bars_label, self.pattern_bars):
            w.setVisible(False)                    # only while a pattern is open
            w.setProperty("pattern_only", True)

        self.cowriter_toggle = QPushButton("✦ Co-writer")
        self.cowriter_toggle.setToolTip(
            "Ideas for the selected notes -- harmony, what comes next, variations, an answer, a bass line, a "
            "groove -- as ghost notes you can hear before you keep them (it opens at the right edge of the roll)")
        self.cowriter_toggle.clicked.connect(lambda: self.open_cowriter())
        # The Co-writer opens from its drawer's rail at the roll's right edge; this button is kept for
        # the commands that click it, out of the toolbar.
        self.cowriter_toggle.setVisible(False)
        bar.addWidget(self.more_button)

        bar.addStretch(1)
        root.addWidget(bar)
        # The count lives on the line under the roll: at the end of the toolbar it was the first thing cut
        # off on a laptop ("275 n...", "No pa...").
        self.status = QLabel("")
        self.status.setProperty("role", "dim")
        self.status.setToolTip(
            "How many notes this part has, its lowest and highest note, and how "
            "many are selected"
        )

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(False)
        self.canvas = NoteCanvas(studio)
        self.canvas.toolRequested.connect(
            lambda tool: (self.draw_tool if tool == "draw" else self.select_tool).setChecked(True))
        self.canvas.changed.connect(self._after_edit)
        self.canvas.selectionChanged.connect(self._update_status)
        self.canvas.audition.connect(self._audition)
        self.canvas.seek.connect(self._seek)
        self.canvas.fitRequested.connect(self.fit_part)
        self.scroll.setWidget(self.canvas)
        self.scroll.verticalScrollBar().valueChanged.connect(self._scrolled)
        self.scroll.horizontalScrollBar().valueChanged.connect(self._scrolled_h)

        # The time ruler sits over the roll, indented past the piano keys so
        # its bars line up with the canvas's. Click it to move the playhead,
        # drag along it to scrub -- the same as the arrangement's ruler.
        self.ruler = TimeRuler(self.canvas)
        self.ruler.seek.connect(self._seek)
        self.ruler.pattern_scrub = self._pattern_scrub
        self.canvas.zoomed.connect(self.ruler.update)
        ruler_row = QHBoxLayout()
        ruler_row.setContentsMargins(0, 0, 0, 0)
        ruler_row.setSpacing(0)
        corner = QWidget()
        corner.setFixedSize(KEY_WIDTH, RULER_HEIGHT)
        ruler_row.addWidget(corner)
        ruler_row.addWidget(self.ruler, 1)
        # The roll (ruler, keys, notes) and the expression lane share a splitter: the roll gets most of
        # the height, the lane starts short and can be dragged taller or folded away.
        from PySide6.QtWidgets import QSplitter

        roll = QWidget()
        roll_layout = QVBoxLayout(roll)
        roll_layout.setContentsMargins(0, 0, 0, 0)
        roll_layout.setSpacing(0)
        roll_layout.addLayout(ruler_row)
        from .sections_layout import GripSplitter

        self.roll_split = GripSplitter(Qt.Orientation.Vertical)
        self.roll_split.addWidget(roll)

        # The strip reads the canvas's rows rather than keeping a copy, so it
        # is built after the canvas it reads.
        self.keys = KeyboardStrip(rows=lambda: (
            self.canvas.lowest, self.canvas.highest, self.canvas.row_height()
        ))
        self.keys.pitchPressed.connect(self._audition)
        body.addWidget(self.keys)
        body.addWidget(self.scroll, 1)
        # The Co-writer lives in a drawer at the roll's right edge (made by attach_cowriter); the window
        # hands the panel over with connect_cowriter().
        self.cowriter = None
        self._open_cowriter = None
        roll_layout.addLayout(body, 1)

        # Velocity and the notes' own expression (MPE), lined up under the roll.
        from .note_lanes import ExpressionPanel

        lanes_row = QHBoxLayout()
        lanes_row.setContentsMargins(0, 0, 0, 0)
        lanes_row.setSpacing(0)
        lanes_corner = QWidget()
        lanes_corner.setFixedWidth(KEY_WIDTH)
        lanes_row.addWidget(lanes_corner)
        self.lanes = ExpressionPanel(self.canvas)
        self.lanes.edited.connect(self._after_edit)
        self.canvas.selectionChanged.connect(self.lanes.lane.update)
        self.canvas.selectionChanged.connect(self._sync_velocity_box)
        self.canvas.zoomed.connect(self.lanes.lane.update)
        lanes_row.addWidget(self.lanes, 1)
        lanes_holder = QWidget()
        lanes_holder.setLayout(lanes_row)
        self.roll_split.addWidget(lanes_holder)
        self.roll_split.setStretchFactor(0, 6)
        self.roll_split.setStretchFactor(1, 1)
        self.roll_split.setCollapsible(0, False)
        self.roll_split.setCollapsible(1, True)
        # The roll and its drawer (the Co-writer) side by side: the drawer is made by attach_cowriter,
        # so the editor inside Arrange my melody has none.
        self.drawer_split = GripSplitter(Qt.Orientation.Horizontal)
        self.drawer_split.addWidget(self.roll_split)
        self.drawer_split.setStretchFactor(0, 1)
        self.drawer_split.setChildrenCollapsible(False)
        self.drawer = None
        root.addWidget(self.drawer_split, 1)
        # The divider and the lane's chevron are one control. With the lane folded, dragging the divider
        # down used to open a blank area under a 30 px piano roll; now dragging it open unfolds the lane,
        # dragging it shut folds it, and folding hands the room back to the roll.
        self._lanes_holder = lanes_holder
        self.lanes.fold.toggled.connect(self._lanes_folded)
        self.roll_split.splitterMoved.connect(lambda *_a: self._lanes_dragged())

        # One short line of the essentials; every shortcut is in its tooltip (the full list was a
        # two-line wall of text under the roll).
        hint = QLabel(self.HINT)
        self.hint = hint
        hint.setToolTip(
            "Select (V): click a note to pick it, drag a box round several, double-click empty space to add a note · Draw (D): click to write a note (drag to set its length; it is as long as the "
            "last note you used) · drag a note to move it, its right edge to "
            "lengthen it · right-click a note to delete it, right-drag to delete "
            "every note you sweep over · Ctrl-drag to select a group · Delete "
            "removes the selection · click or drag the ruler to move the "
            "playhead and scrub · Ctrl+A / C / X / V / D: all, copy, cut, paste "
            "at the playhead, duplicate · arrows nudge · Ctrl+wheel zoom"
        )
        hint.setProperty("role", "dim")
        # A one-line hint reports its whole text width as a minimum, and this
        # one asked for 2988 px -- most of the window's 3550 px floor, which is
        # wider than the screen it is meant to fit. Wrapped and unpinned it
        # asks for nothing.
        hint.setWordWrap(True)
        hint.setMinimumWidth(1)
        foot = QHBoxLayout()
        foot.addWidget(hint, 1)
        foot.addWidget(self.status)
        root.addLayout(foot)

        self.canvas.show_others = self.others_toggle.isChecked()     # off unless chosen (remembered)
        self.refresh()
        self._sync_rows()

    # ------------------------------------------------------------------
    def _scale_shown(self, on: bool) -> None:
        self.canvas.show_scale = bool(on)
        self.scale_toggle.setText(f"Shade the song's key ({self._scale_name()})")
        self.canvas.update()

    def _remember(self, name: str, value) -> None:
        prefs = getattr(self.studio, "prefs", None)
        if prefs is not None and hasattr(prefs, name) and getattr(prefs, name) != value:
            setattr(prefs, name, value)
            try:
                prefs.save()
            except Exception:  # noqa: BLE001 - a preference that will not save is not worth an error
                pass

    def _scale_name(self) -> str:
        score = self.studio.project.score
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        return f"{names[int(getattr(score, 'key_root', 0)) % 12]} {getattr(score, 'key_mode', 'major')}"

    def _others_shown(self, on: bool) -> None:
        self.canvas.show_others = bool(on)
        self.canvas.update()
        self._remember("notes_show_others", bool(on))

    def _snap_scale(self, on: bool) -> None:
        self.canvas.snap_scale = bool(on)

    def resizeEvent(self, event) -> None:
        """Re-fit the roll whenever there is more (or less) room for it."""
        super().resizeEvent(event)
        self._sync_rows()
        if self._fit_pending:
            QTimer.singleShot(0, self._fit_if_pending)
        QTimer.singleShot(0, self._clamp_folded_lane)

    def _sync_rows(self) -> None:
        """Re-fit the roll and repaint both halves of it.

        The strip reads its rows straight off the canvas (see
        :class:`KeyboardStrip`), so there is nothing to copy across any more --
        only the canvas's own size to recompute and the two widgets to repaint.
        """
        self.canvas.recompute_size()
        self.keys.update()
        self.canvas.update()
        self.ruler.update()

    def _scrolled(self, value: int) -> None:
        self.keys.offset = value
        self.keys.update()
        self._publish_view()

    # -- the pitch range in view, shared with the Pitch editor (ui/piano_keys.py) ---------------------
    pitch_view = None
    _following = False

    def set_pitch_view(self, view) -> None:
        """Share the pitch range in view with the other editors: scrolling here moves theirs, and theirs
        moves this one, so switching between Notes and Pitch keeps the same notes in view."""
        self.pitch_view = view
        view.changed.connect(self._follow_view)

    def view_centre(self) -> float:
        """The pitch at the middle of the visible rows."""
        row_h = max(1, self.canvas.row_height())
        middle = self.scroll.verticalScrollBar().value() + self.scroll.viewport().height() / 2
        return self.canvas.highest + 0.5 - middle / row_h

    def _publish_view(self) -> None:
        if self.pitch_view is not None and not self._following and self.isVisible():
            self.pitch_view.publish(self.view_centre(), self.canvas.row_height(), self)

    def _follow_view(self, centre: float, _row_height: float, source) -> None:
        if source is self:
            return
        row_h = max(1, self.canvas.row_height())
        target = (self.canvas.highest + 0.5 - float(centre)) * row_h - self.scroll.viewport().height() / 2
        self._following = True
        try:
            self.scroll.verticalScrollBar().setValue(int(round(target)))
        finally:
            self._following = False

    def _scrolled_h(self, value: int) -> None:
        if hasattr(self, "lanes"):
            self.lanes.lane.offset = value
            self.lanes.lane.update()
        self.ruler.offset = value
        self.ruler.update()

    def _seek(self, beat: float) -> None:
        """Move the playhead from the Notes tab: the song's, or -- with a pattern open --
        the pattern's own (its beats, not the song's)."""
        beat = max(0.0, float(beat))
        if self.canvas.pattern is not None:
            self._pattern_scrub(beat, listen=False)
            self.set_playhead(beat)
            return
        self.studio.playback.locate(beat)
        self.set_playhead(beat)

    # -- a pattern plays on its own ------------------------------------------------
    def _pattern_source(self):
        """The open pattern's sound (through the instrument of a track it is painted on),
        loaded as the playback model's source: its own playhead, looping."""
        pattern = self.canvas.pattern
        if pattern is None:
            return None
        playback = self.studio.playback
        key = (pattern.id, tuple((n.start_beat, n.end_beat, n.pitch, n.velocity) for n in pattern.notes),
               pattern.length_beats)
        src = playback.source
        if src is not None and src.meta.get("pattern_key") == key:
            return src
        tm = self.studio.project.score.tempo_map
        seconds = tm.beat_to_time(pattern.length_beats) - tm.beat_to_time(0.0)
        if getattr(pattern, "kind", "notes") == "kit":
            # A step pattern's beatbox rows: the kit plays them, not an instrument.
            from ..core.model import PatternClip
            from ..dsp.patterns import render_clip

            sr = self.studio.renderer.sample_rate
            audio = render_clip(pattern, PatternClip(pattern_id=pattern.id, length_beats=pattern.length_beats),
                                tm, sr, 0, max(1, int(seconds * sr)), self.studio.renderer.pattern_voices(pattern))
        else:
            track = self.studio.track_for_part(pattern.id)
            audio = self.studio.render_notes(
                track, [(n.start_beat, n.end_beat, n.pitch, n.velocity) for n in pattern.notes], seconds)
        return playback.load_source(pattern.name, audio, self.studio.renderer.sample_rate, loop=True,
                                    units_per_second=pattern.length_beats / max(1e-6, seconds),
                                    pattern_key=key, pattern_id=pattern.id)

    def play_pattern(self, from_beat: float | None = None) -> None:
        """Space with a pattern open: it plays (and loops) on its own, from its playhead."""
        playback = self.studio.playback
        if playback.source is not None and playback.source.playing:
            playback.stop()
            return
        if self._pattern_source() is None:
            return
        playback.play_source(from_beat)

    def _pattern_scrub(self, beat: float, listen: bool = True) -> None:
        if self._pattern_source() is None:
            return
        if listen:
            self.studio.playback.scrub_source(beat)
        else:
            self.studio.playback.seek_source(beat)

    def refresh(self) -> None:
        project = self.studio.project
        self.scale_toggle.setText(f"Shade the song's key ({self._scale_name()})")   # follows a change of key
        current = self.part_combo.currentData()
        self.part_combo.blockSignals(True)
        self.part_combo.clear()
        for track in project.tracks:
            part = project.part_for_track(track)
            if part is not None:
                self.part_combo.addItem(track.name, part.id)
        for pattern in project.patterns:
            if getattr(pattern, "kind", "drums") in ("notes", "kit"):
                self.part_combo.addItem(f"♪ Pattern: {pattern.name}", pattern.id)
        index = self.part_combo.findData(current)
        if index >= 0:
            self.part_combo.setCurrentIndex(index)
        self.part_combo.blockSignals(False)

        part_id = self.part_combo.currentData()
        if part_id and part_id != self.canvas.part_id:
            self._load(part_id)
        else:
            if self.canvas.prune_selection():          # an undo took selected notes away
                self.canvas.selectionChanged.emit()
            self.canvas.reframe()
            self.canvas.recompute_size()
            self.canvas.update()
            self._keep_notes_in_view()
        self._update_status()
        if getattr(self, "cowriter", None) is not None:
            self.cowriter.refresh()

    def show_track(self, track_id: str) -> None:
        track = self.studio.project.track_by_id(track_id)
        part = self.studio.project.part_for_track(track) if track else None
        if part is None:
            return
        index = self.part_combo.findData(part.id)
        if index >= 0 and index != self.part_combo.currentIndex():
            self.part_combo.setCurrentIndex(index)
        elif part.id != self.canvas.part_id:
            self._load(part.id)

    def _load(self, part_id: str) -> None:
        if getattr(self, "cowriter", None) is not None:
            self.cowriter.part_changed()               # ideas belonged to the other part
        self.canvas.set_part(part_id)
        if hasattr(self, "lanes"):
            owner = next((t for t in self.studio.project.tracks if t.part_id == part_id), None)
            self.lanes.set_instrument(owner is None or owner.kind == "instrument")
        if hasattr(self, "pattern_bars"):
            self._show_pattern_controls()
        self._sync_rows()
        self._update_status()
        # Every note on screen when a part opens: zoomed out to the whole part, rows fitted to its
        # range. (It used to keep the last zoom and only centre the rows, so a long song opened
        # showing its first few bars, and a wide part had notes off the bottom of the roll.)
        self._fit_pending = True
        QTimer.singleShot(0, self._fit_if_pending)

    _fit_pending = False

    def request_fit(self) -> None:
        """Fit the part to the roll as soon as the roll is on screen with a size."""
        self._fit_pending = True
        QTimer.singleShot(0, self._fit_if_pending)

    def _fit_if_pending(self) -> None:
        """Run the fit owed since the part opened, once the roll has a real size to fit into."""
        if not self._fit_pending:
            return
        viewport = self.scroll.viewport()
        if not self.isVisible() or viewport.width() < 80 or viewport.height() < 40:
            return                       # showEvent / resizeEvent try again with a real size
        self._fit_pending = False
        self.fit_part()

    def note_span(self) -> tuple[float, float] | None:
        """(first note's start, last note's end) of the open part, in beats."""
        part = self.canvas.part
        if part is None or not part.notes:
            return None
        return min(n.start_beat for n in part.notes), max(n.end_beat for n in part.notes)

    def fit_part(self) -> None:
        """Zoom and scroll so every note of the part is on screen (F, or More > Show all notes).

        Across: the zoom that puts the first note to the last across the roll (no closer than
        FIT_MAX_PX_PER_BEAT; a song longer than the widest zoom shows from its first note). Down:
        the rows framed on the part's range, short enough to all fit (see NoteCanvas.row_height).
        """
        self._fit_pending = False
        span = self.note_span()
        if span is None:
            return
        canvas = self.canvas
        canvas.frame_part()
        viewport = self.scroll.viewport()
        first, last = span
        pad_px = 16
        usable = max(40, viewport.width() - 2 * pad_px)
        canvas.set_zoom(min(FIT_MAX_PX_PER_BEAT, usable / max(0.25, last - first)))
        self._sync_rows()
        self.scroll.horizontalScrollBar().setValue(max(0, canvas.x_of(first) - pad_px))
        self._centre_on_part()

    def _centre_on_part(self) -> None:
        """Open with the part's notes in the middle of the roll; they used to sit at its bottom edge."""
        part = self.canvas.part
        if part is None or not part.notes:
            return
        low, high = part.pitch_range()
        middle = (self.canvas.y_of(low) + self.canvas.y_of(high)) // 2
        bar = self.scroll.verticalScrollBar()
        bar.setValue(max(0, middle - self.scroll.viewport().height() // 2))

    def score_changed(self) -> None:
        """A score edit landed from somewhere else: re-frame and repaint.

        Called by MainWindow on a "score" event. A transpose made in another
        panel moves the notes further than the framed rows' margin, and the
        roll would otherwise draw them outside itself with nothing for the
        scroll bar to reach.
        """
        self.canvas.reframe()
        self._sync_rows()
        self._update_status()
        self._keep_notes_in_view()

    def _keep_notes_in_view(self) -> None:
        """If no note of the part is in the rows on screen, bring them back. "+12" widened the rows to
        follow the notes up; Undo put the notes back down, out of sight under an empty roll."""
        part = self.canvas.part
        if part is None or not part.notes or not self.isVisible():
            return
        bar = self.scroll.verticalScrollBar()
        top, bottom = bar.value(), bar.value() + self.scroll.viewport().height()
        row = self.canvas.row_height()
        if any(top <= self.canvas.y_of(n.pitch) + row // 2 <= bottom for n in part.notes):
            return
        self._centre_on_part()

    def _part_chosen(self, _index: int) -> None:
        part_id = self.part_combo.currentData()
        if part_id:
            self._load(part_id)

    def _snap_chosen(self, _index: int) -> None:
        self.canvas.snap_beats = self.snap.currentData()

    def _audition(self, pitch: int) -> None:
        """A note clicked, drawn, dragged or moved with the arrow keys: heard as its part
        plays it (its instrument; the guide tone for a sung part)."""
        if not self.mute_preview_action.isChecked():
            self.studio.playback.audition([int(pitch)], part_id=self.canvas.part_id)

    def _after_edit(self) -> None:
        # An edit can move notes outside the framed rows -- "+12" moves them
        # further than the margin -- so widen the rows before re-sizing to them.
        self.canvas.reframe()
        self._sync_rows()
        self._update_status()
        self._keep_notes_in_view()
        self.changed.emit()
        if getattr(self, "cowriter", None) is not None:
            self.cowriter.notes_edited()
        if hasattr(self, "lanes"):
            self.lanes.lane.update()
        self.canvas.update()

    def show_pattern(self, pattern_id: str) -> None:
        """Open a melodic pattern in the roll (what double-clicking its block does)."""
        index = self.part_combo.findData(pattern_id)
        if index < 0:
            self.refresh()
            index = self.part_combo.findData(pattern_id)
        if index >= 0 and index != self.part_combo.currentIndex():
            self.part_combo.setCurrentIndex(index)
        elif pattern_id != self.canvas.part_id:
            self._load(pattern_id)
        self._show_pattern_controls()

    def _show_pattern_controls(self) -> None:
        pattern = self.canvas.pattern
        for w in (self.pattern_bars_label, self.pattern_bars):
            w.setVisible(pattern is not None)
        if pattern is not None:
            self.pattern_bars.blockSignals(True)
            self.pattern_bars.setValue(int(pattern.bars))
            self.pattern_bars.blockSignals(False)

    def _pattern_bars_changed(self, bars: int) -> None:
        pattern = self.canvas.pattern
        if pattern is not None and self.studio.set_pattern_bars(pattern.id, bars):
            self.canvas.recompute_size()
            self.canvas.update()
            self.ruler.update()

    #: How tall the lane opens when it is unfolded.
    LANE_OPEN = 96

    @property
    def LANE_TABS(self) -> int:  # noqa: N802 - reads as the constant it replaced
        """The lane's tab row (Velocity, Glide...): all the divider shows of a folded lane, measured --
        a fixed 26 px left a blank band above the tabs at 150%."""
        item = self.lanes.layout().itemAt(0) if self.lanes.layout() is not None else None
        tabs = item.widget() if item is not None else None
        margins = self.lanes.layout().contentsMargins() if self.lanes.layout() is not None else None
        extra = (margins.top() + margins.bottom()) if margins is not None else 0
        return (tabs.sizeHint().height() + extra) if tabs is not None else 26

    def _lanes_folded(self, shown: bool) -> None:
        sizes = self.roll_split.sizes()
        if len(sizes) != 2 or sum(sizes) <= 0:
            return
        total = sum(sizes)
        want = max(self.LANE_OPEN, sizes[1]) if shown else self.LANE_TABS
        want = min(want, total // 2) if shown else want
        self.roll_split.setSizes([total - want, want])

    def _clamp_folded_lane(self) -> None:
        """A remembered divider (restored after the lane folded) left a blank band above the tabs."""
        sizes = self.roll_split.sizes()
        if not self.lanes.fold.isChecked() and len(sizes) == 2 and sizes[1] not in (0, self.LANE_TABS):
            self._lanes_folded(False)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().showEvent(event)
        QTimer.singleShot(0, self._clamp_folded_lane)
        if self._fit_pending:
            QTimer.singleShot(0, self._fit_if_pending)

    def _lanes_dragged(self) -> None:
        height = self.roll_split.sizes()[-1]
        fold = self.lanes.fold
        if not fold.isChecked() and height > self.LANE_TABS + 16:
            fold.setChecked(True)                    # dragged open: show the lane
        elif fold.isChecked() and height <= self.LANE_TABS + 2:
            fold.setChecked(False)                   # dragged shut: fold it
        elif not fold.isChecked() and height != self.LANE_TABS:
            self._lanes_folded(False)

    def _transpose(self, semitones: int) -> None:
        part = self.canvas.part
        if part is None:
            return
        ids = list(self.canvas.selected) or None
        self.studio.transpose_part(part.id, semitones, ids)
        first = self.canvas._first_selected()
        if first is not None:
            self._audition(first.pitch)
        self._after_edit()
        self.canvas.update()

    def _lyrics_shown(self, on: bool) -> None:
        self.canvas.show_lyrics = bool(on)
        self.canvas.update()

    def _type_lyrics(self) -> None:
        """Type a part's words in one go, MuseScore-style: one syllable per note from the selected note
        (or the first note) on; hyphens split a word into syllables; _ leaves a note without one."""
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QPlainTextEdit

        part = self.canvas.part
        if part is None or not part.notes:
            return
        notes = sorted(part.notes, key=lambda n: n.start_beat)
        chosen = [i for i, n in enumerate(notes) if n.id in self.canvas.selected]
        first = min(chosen) if chosen else 0
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Lyrics for {part.name}")
        dlg.setMinimumSize(640, 420)
        lay = QVBoxLayout(dlg)
        info = QLabel(
            f"One syllable per note, starting at note {first + 1} of {len(notes)} "
            f"({note_name(notes[first].pitch)} in bar {self._bar_of(notes[first].start_beat)}). "
            "Spaces or hyphens separate syllables (Ma-ry did you know); _ means a note with no syllable "
            "(it holds the previous one). Each line is a phrase (a new line where the part rests) -- "
            "line breaks are only for reading. Fewer syllables than notes leaves the rest unchanged."
        )
        info.setWordWrap(True)
        lay.addWidget(info)
        edit = QPlainTextEdit(lyrics_text(notes[first:]))
        edit.setFont(QFont("Consolas", 10))
        lay.addWidget(edit, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip('Apply these choices and close')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        tokens = parse_lyric_tokens(edit.toPlainText())
        target = notes[first:]
        if len(tokens) > len(target):
            QMessageBox.information(self, "Lyrics", f"{len(tokens) - len(target)} syllable(s) more than there "
                                                    "are notes; the extra ones were left out.")
        mapping = {n.id: t for n, t in zip(target, tokens)}
        if self.studio.set_score_lyrics(self.canvas.part_id, mapping):
            self._after_edit()
        self.canvas.update()

    def _bar_of(self, beat: float) -> int:
        try:
            return int(self.studio.project.score.tempo_map.beat_to_bar(beat)[0]) + 1
        except Exception:  # noqa: BLE001
            return int(beat // 4) + 1

    def attach_cowriter(self, opener) -> None:
        """The window's one Co-writer: ``opener(intent)`` shows it on these notes. Without one (the editor
        inside Arrange my melody) the Co-writer and Harmonize buttons stay hidden."""
        self._open_cowriter = opener
        if self.drawer is None:
            from .sections_layout import SidePanel

            self.drawer = SidePanel("right")
            self.drawer.setObjectName("notes_drawer")
            self.drawer.add_page("cowriter", "Co-writer", "sparkles",
                                 "Co-writer: ideas for the selected notes, or parts for a whole section, as "
                                 "ghost notes to hear before you keep one",
                                 opener=lambda: self.open_cowriter())
            self.drawer_split.addWidget(self.drawer)
            self.drawer_split.setStretchFactor(1, 0)
            self.drawer._apply_fold()
        if getattr(self, "harmonize_action", None) is not None:
            self.harmonize_action.setVisible(True)

    def connect_cowriter(self, panel) -> None:
        """The panel, once the window has made it: Tab keeps its ghost notes, selecting notes retargets it."""
        self.cowriter = panel
        self.canvas.ghostAccepted.connect(panel.accept_ghost)
        self.canvas.selectionChanged.connect(panel.selection_changed)

    def open_cowriter(self, intent: str | None = None) -> None:
        """Show the Co-writer on this track's selected notes, and ask it for ``intent`` (e.g. "harmonize")."""
        if self._open_cowriter is not None:
            self._open_cowriter(intent if (self.canvas.part is not None and self.canvas.pattern is None) else None)

    def _harmonize(self) -> None:
        """Harmonize the selection: the co-writer's Harmonize ideas (the old dialog is retired)."""
        self.open_cowriter("harmonize")

    def _quantize(self) -> None:
        part = self.canvas.part
        if part is None:
            return
        snap = self.canvas.snap_beats
        if snap == 0.0:
            # Off is "no grid": quantizing to a hidden eighth-note grid would surprise.
            self.status.setText("Choose a Snap grid first: Quantize lines the notes up to it.")
            return
        if snap < 0:                                 # Bar: the bar's own length, not a quarter note
            beats = float(self.studio.project.score.tempo_map.beats_per_bar(0))
        else:
            beats = snap
        # A float division: a triplet or a 3/4 bar is not a whole number of steps per whole note.
        division = 4.0 / beats
        self.studio.quantize_score_notes(part.id, list(self.canvas.selected), division)
        self._after_edit()
        self.canvas.update()

    # -- velocity ----------------------------------------------------------------
    def _velocity_ids(self):
        return list(self.canvas.selected) or None

    def _sync_velocity_box(self) -> None:
        part = self.canvas.part
        if part is None:
            return
        chosen = [n for n in part.notes if n.id in self.canvas.selected]
        if chosen:
            self.velocity.blockSignals(True)
            self.velocity.setValue(int(round(sum(n.velocity for n in chosen) / len(chosen))))
            self.velocity.blockSignals(False)
            self._velocity_shown = self.velocity.value()

    def _velocity_typed(self) -> None:
        part = self.canvas.part
        if part is None or not self.canvas.selected:
            return
        # editingFinished also fires when the box just loses focus: unchanged, the shown
        # average must not be written over notes of different velocities.
        if self.velocity.value() == getattr(self, "_velocity_shown", None):
            return
        self._velocity_shown = self.velocity.value()
        self.studio.set_velocity(part.id, self._velocity_ids(), self.velocity.value())
        self._after_edit()

    def _velocity_menu(self, anchor) -> None:
        from PySide6.QtWidgets import QInputDialog, QMenu

        part = self.canvas.part
        if part is None:
            return
        which = "the selected notes" if self.canvas.selected else "every note"
        menu = QMenu(self)
        set_a = menu.addAction(f"Set velocity of {which}...")
        scale_a = menu.addAction(f"Scale velocity of {which}...")
        human_a = menu.addAction(f"Humanize velocity of {which}...")
        chosen = menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))
        if chosen is set_a:
            value, ok = QInputDialog.getInt(self, "Set velocity", "Velocity (1-127):", self.velocity.value(), 1, 127)
            if ok:
                self.studio.set_velocity(part.id, self._velocity_ids(), value)
        elif chosen is scale_a:
            value, ok = QInputDialog.getInt(self, "Scale velocity",
                                            "Percent (50 = half as hard, 120 = a fifth harder):", 100, 1, 400)
            if ok:
                self.studio.scale_velocity(part.id, self._velocity_ids(), value)
        elif chosen is human_a:
            value, ok = QInputDialog.getInt(self, "Humanize velocity",
                                            "Nudge each note by up to +/-:", 10, 1, 64)
            if ok:
                self.studio.humanize_velocity(part.id, self._velocity_ids(), value)
        else:
            return
        self._after_edit()

    def _update_status(self) -> None:
        part = self.canvas.part
        # An empty song: drawing tips and "No part selected" describe a roll there is nothing to draw in.
        empty = not self.studio.project.tracks
        if hasattr(self, "hint"):
            self.hint.setText("Add a track to begin" if empty else self.HINT)
        if part is None:
            self.status.setText("" if empty else "No part selected")
            return
        low, high = part.pitch_range()
        chosen = len(self.canvas.selected)
        self.status.setText(
            f"{len(part.notes)} notes · {note_name(low)}–{note_name(high)}"
            + (f" · {chosen} selected" if chosen else "")
        )

    def set_playhead(self, beat: float) -> None:
        """The song's playhead -- or, with a pattern open, the pattern's own."""
        if self.canvas.pattern is not None:
            src = self.studio.playback.source
            mine = src is not None and src.meta.get("pattern_id") == self.canvas.pattern.id
            beat = self.studio.playback.source_position() if mine else 0.0
        self.canvas.set_playhead(beat)
        self.ruler.set_playhead(beat)
        playback = getattr(self.studio, "playback", None)
        if playback is not None and playback.follow and playback.playing and self.isVisible():
            # Keep the playhead in sight (the Follow setting), a page at a time.
            bar = self.scroll.horizontalScrollBar()
            x = self.canvas.x_of(beat)
            width = self.scroll.viewport().width()
            if not (bar.value() <= x < bar.value() + width - 20):
                bar.setValue(max(0, x - width // 6))
