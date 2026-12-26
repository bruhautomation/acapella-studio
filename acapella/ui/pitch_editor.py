"""The pitch editor: one take's notes, to be moved, split, stretched and tuned.

What is on screen, each with one style (the legend under the toolbar names them):

* **Notes** -- teal blobs, as thick as the singing is loud. Selected notes are violet.
* **Pitch you will hear** -- the bright line over the blobs.
* **Pitch as sung** -- a faint dashed line, only where an edit has moved it.
* **Target** -- an amber box on the written note's row: what the note should match.
* **S / breath** -- a grey hatch over sounds with no pitch, which are left alone.
* **Other parts** -- faint bars in their own colours, behind.
* **Cents readout** -- under the note the pointer is on (and the one being dragged):
  the nearest note name and how far off it is in cents, green within 10, amber to 30,
  red beyond; the written note if it is a different one; what you will hear if auto-tune
  or an edit changes it. The selected note's numbers are in the side panel too.

Three tools, picked on the toolbar ("Tool:") or with the keys 1, 2 and 3:

* **Move pitch** -- click a note to select it (Shift adds), drag in empty space to
  select several. Drag them up or down: they snap to semitones, Alt drags fine.
  The arrow keys transpose the selection (Shift: an octave, Alt: 10 cents).
* **Move time** -- drag a note sideways to slide it; drag its start or end edge to
  stretch or shorten it (the audio is time-stretched there).
* **Split** -- click a note where it should be cut in two (double-click does it
  in any tool). Ctrl+J merges the selected notes; "Merge with previous" in the
  side panel joins a note to the one before it.

Everything that is set rather than dragged is in the panel on the right, as tall
as the editor so the notes keep the full width: the selected note's sliders
(vibrato, drift, pitch centre, vowel, level), Quantize, Auto-tune for the whole
take, and the clip's Timing and level (the same controls as the Clip panel).
Delete cuts a note (silenced with short fades, still drawn so it can be brought
back); Q quantizes pitch and Shift+Q timing. Every edit is one undo step.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..audio.engine import TransportState
from ..core.model import Clip, NoteEdit, track_type
from ..core.studio import Studio
from ..dsp import correct as co
from . import theme
from .beats_view import BeatsView
from .correction_panel import CorrectionPanel
from .piano_keys import PianoKeys
from .widgets import ParamSlider, ToolStrip

pg.setConfigOptions(antialias=True, background=theme.BG_DEEP, foreground=theme.TEXT_DIM)

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BLACK_KEYS = {1, 3, 6, 8, 10}

#: Don't re-audition faster than this while dragging.
AUDITION_INTERVAL = 0.08
#: How far a note may be slid in time by hand, either way, in seconds.
MAX_SLIDE = 0.5
#: How far a note may be stretched: the renderer's time map keeps any stretch
#: inside this ratio (dsp.quantize.MAX_LOCAL_RATIO), so the editor does too.
MAX_STRETCH = 1.8

#: A drag has to travel this far before it moves anything at all...
DRAG_START_PX = 5
#: ...and this far sideways before it moves the note in *time*.
TIME_DEADZONE_PX = 12
#: A click this close to a note still grabs it. A note can be a sliver.
GRAB_PX = 5
#: With the Time tool, this close to a note's start or end edge stretches it.
EDGE_PX = 8
#: Alt held: pitch drags move in these steps (semitones) instead of whole ones.
FINE_STEP = 0.01

VIEW_MARGIN_SEMITONES = 18.0
VIEW_MARGIN_SECONDS = 1.0
MIN_SPAN_SECONDS = 0.05
MIN_SPAN_SEMITONES = 12.0       # never less than an octave of keys on screen
#: Room above the highest note and below the lowest when a take is framed.
FRAME_PAD_SEMITONES = 2.0

#: The right-hand panel's width: the sliders' names, a usable slider and their readouts.
SIDE_PANEL_WIDTH = 320

#: How long the note sliders wait for the hand to stop before committing.
SETTLE_MS = 350

# -- the one style of each thing drawn ------------------------------------------
BLOB = theme.PLAY                    # a note
BLOB_SELECTED = theme.ACCENT         # a selected note
HEARD = theme.TEXT                   # the pitch line you will hear
SUNG = theme.TEXT_FAINT              # the pitch as sung, where an edit moved it
TARGET = theme.WARN                  # the written note to match
UNPITCHED = theme.TEXT_DIM           # "s" sounds and breaths
IN_TUNE = theme.PLAY                 # a note within IN_TUNE_CENTS of its semitone

#: The cents readout's colour bands: within IN_TUNE_CENTS of a semitone reads in tune (green),
#: within NEAR_CENTS close (amber), beyond that off (red).
IN_TUNE_CENTS = 10.0
NEAR_CENTS = 30.0
MINUS = "\u2212"                     # a real minus sign: "-23" reads as a dash beside a note name


def cents_colour(cents: float) -> str:
    """The readout's colour for a note this many cents off its nearest semitone."""
    off = abs(float(cents))
    if off <= IN_TUNE_CENTS:
        return IN_TUNE
    return theme.WARN if off <= NEAR_CENTS else theme.RECORD


def cents_text(cents: float) -> str:
    """"+12 ¢", "−23 ¢", "0 ¢"."""
    whole = int(round(float(cents)))
    if whole == 0:
        return "0 ¢"
    return f"{'+' if whole > 0 else MINUS}{abs(whole)} ¢"


@dataclass
class PitchReadout:
    """How far a note is from in tune, as the readout shows it."""

    pitch: float                  # the note's centre where it is (or is being dragged to), MIDI
    name: str                     # the nearest note, "E4"
    cents: float                  # off that note, + sharp
    written: str = ""             # the written note, when it is a different one
    written_cents: float = 0.0    # off the written note, + sharp
    heard: float | None = None    # the centre you will hear, when auto-tune or an edit moves it
    cut: bool = False

    @property
    def colour(self) -> str:
        return cents_colour(self.cents)

    @property
    def text(self) -> str:
        bits = [f"{self.name}  {cents_text(self.cents)}"]
        if self.written:
            off = abs(self.written_cents) / 100.0
            bits.append(f"written {self.written} ({off:.1f} st {'sharp' if self.written_cents > 0 else 'flat'})")
        if self.heard is not None:
            near = int(round(self.heard))
            heard_cents = (self.heard - near) * 100.0
            same = near == int(round(self.pitch))
            bits.append(f"heard {cents_text(heard_cents)}" if same
                        else f"heard {note_name(near)} {cents_text(heard_cents)}")
        if self.cut:
            bits.append("cut")
        return "  ·  ".join(bits)

    def html(self) -> str:
        """The text with the cents in their colour and the rest quieter."""
        head = (f"<span style='color:{theme.TEXT}; font-weight:600'>{self.name}</span>&nbsp;&nbsp;"
                f"<span style='color:{self.colour}; font-weight:600'>{cents_text(self.cents)}</span>")
        rest = self.text.split("  ·  ", 1)[1:]
        if rest:
            head += f"<span style='color:{theme.TEXT_DIM}'>&nbsp;&nbsp;·&nbsp;&nbsp;" \
                    f"{rest[0].replace('  ·  ', '&nbsp;&nbsp;·&nbsp;&nbsp;')}</span>"
        return head


#: The selected note's sliders: (field, label, low, high, unit, scale, decimals, tip).
#: ``scale`` turns the stored value into what the slider shows -- except Drift,
#: which shows 100 % for "as sung" and is stored as how hard it is pulled flat
#: (see _shown / _stored).
NOTE_SLIDERS = (
    ("vibrato", "Vibrato", 0.0, 200.0, "%", 100.0, 0,
     "Vibrato (pitch modulation): 0% dead straight, 100% as sung, above 100% exaggerated"),
    ("drift", "Drift", 0.0, 200.0, "%", 100.0, 0,
     "Pitch drift, the slow slide sharp or flat while a note is held: 0% flat, 100% as sung, "
     "above 100% exaggerated"),
    ("centre", "Centre", 0.0, 100.0, "%", 100.0, 0,
     "Pitch centre: how far the note's average pitch is pulled onto the exact semitone "
     "(100% = right on it). Q does this to the selection"),
    ("formant", "Vowel", -12.0, 12.0, " st", 1.0, 1,
     "Formant: darker and bigger below zero, brighter and smaller above, pitch unchanged"),
    ("gain_db", "Level", -24.0, 12.0, " dB", 1.0, 1,
     "This note's own volume -- the gentlest de-esser there is, on an 's'"),
)

SLIDER_SCALE = {n[0]: n[5] for n in NOTE_SLIDERS}

#: name: (button label, shortcut key, tooltip). The buttons say what a drag does; the key is in
#: the tip, not on the button -- "Time  2" and "Split  3" read as hotkeys, not as tools.
TOOLS = {
    "pitch": ("↕ Move pitch", "1",
              "Move pitch tool (shortcut: 1). Drag notes up or down to retune them (whole semitones; "
              "hold Alt for fine). Click a note to select it, Shift+click to add, drag in empty space "
              "to select several. Arrows transpose the selection: Up/Down a semitone, Shift an octave, "
              "Alt 10 cents."),
    "time": ("↔ Move time", "2",
             "Move time tool (shortcut: 2). Drag a note sideways to slide it earlier or later; drag "
             "its start or end edge to stretch or shorten it (the audio is time-stretched). "
             "Left/Right nudge 10 ms."),
    "split": ("✂ Split", "3",
              "Split tool (shortcut: 3). Click a note where it should be cut in two. Double-click "
              "splits with any tool. Ctrl+J merges the selected notes."),
}

HINTS = {
    "pitch": "Drag notes up/down (Alt: fine) · arrows transpose · drag empty space to select · "
             "Delete cuts · Q quantize pitch · Ctrl+J merge · wheel scrolls, Ctrl+wheel zooms",
    "time": "Drag a note to slide it · drag its edge to stretch it · Shift+Q quantize timing",
    "split": "Click a note to split it there · Ctrl+J merges the selected notes",
}
HINT = HINTS["pitch"]

#: (kind, label, tooltip) -- the legend's entries, in drawing order.
LEGEND = (
    ("blob", "Note", "A sung note. Its thickness follows how loud it is; selected notes are violet."),
    ("heard", "Pitch you'll hear", "The pitch line after your edits and any auto-tune."),
    ("sung", "As sung", "The pitch as it was sung, drawn only where an edit has moved it."),
    ("target", "Target", "The written note (MIDI) this part should match: put the note inside the box."),
    ("hatch", "S / breath", "A sound with no pitch (“s”, “t”, a breath). It is left alone."),
    ("ghost", "Other parts", "What the other parts sing here, faintly. Click one to edit it."),
)


def menu_button(menu: QMenu, tip: str) -> QToolButton:
    """A "⋯" button that opens ``menu`` -- where the rarely used things live."""
    button = QToolButton()
    button.setText("⋯")
    button.setToolTip(tip)
    button.setMenu(menu)
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    button.setStyleSheet(
        "QToolButton { padding: 2px 10px; font-size: 15px; }"
        "QToolButton::menu-indicator { image: none; width: 0px; }"
    )
    return button


from .piano_keys import note_name  # noqa: E402,F401 - the one octave convention (60 = C4)


def _modifiers(event):
    """An event's modifier keys (a synthetic event without them: the keyboard's)."""
    get = getattr(event, "modifiers", None)
    return get() if callable(get) else QApplication.keyboardModifiers()


def _pen(colour, width: float = 1.0, style=Qt.PenStyle.SolidLine, alpha: int = 255) -> QPen:
    c = QColor(colour)
    c.setAlpha(alpha)
    pen = QPen(c, width)
    pen.setStyle(style)
    pen.setCosmetic(True)
    return pen


@dataclass(frozen=True)
class Ghost:
    """One note another part sang here, in *this* clip's time frame."""

    name: str
    colour: str
    start: float
    end: float
    midi: float
    clip_id: str
    key: str
    shift: float


class _Analysis(QObject):
    done = Signal(object, object)
    ghosts = Signal(str, object)
    failed = Signal(str, str)              # clip id, message


class RowShading(pg.GraphicsObject):
    """The piano roll behind the notes: black-key rows shaded, a line at every C."""

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt naming
        box = self.getViewBox()
        if box is None:
            return QRectF(0, 0, 1, 128)
        (x0, x1), _ys = box.viewRange()
        return QRectF(x0 - 1, -1, (x1 - x0) + 2, 130)

    def paint(self, painter: QPainter, *_args) -> None:
        box = self.getViewBox()
        if box is None:
            return
        (x0, x1), (y0, y1) = box.viewRange()
        dark = QColor(theme.BG)
        painter.setPen(Qt.PenStyle.NoPen)
        for p in range(max(0, int(y0) - 1), min(128, int(y1) + 2)):
            if p % 12 in BLACK_KEYS:
                painter.fillRect(QRectF(x0 - 1, p - 0.5, (x1 - x0) + 2, 1.0), dark)
        painter.setPen(_pen(theme.GRID_BAR, 1))
        for p in range(max(0, int(y0) - 1), min(128, int(y1) + 2)):
            if p % 12 == 0:
                painter.drawLine(QPointF(x0 - 1, p - 0.5), QPointF(x1 + 1, p - 0.5))


class BarAxis(pg.AxisItem):
    """The time axis in the song's bars and beats, as Notes and the arrangement count.

    The plot's x is seconds into the clip (what the analysis is in); the ticks sit on
    the song's bar and beat lines through the tempo map, so switching between Notes
    and Pitch keeps your place."""

    def __init__(self, editor, **kw) -> None:
        super().__init__(**kw)
        self.editor = editor

    def _map(self):
        studio = self.editor.studio
        return studio.project.score.tempo_map, self.editor.clip_origin_seconds()

    def tickValues(self, minVal, maxVal, size):  # noqa: N802 - pyqtgraph naming
        try:
            tm, origin = self._map()
            b0 = tm.time_to_beat(max(0.0, origin + float(minVal)))
            b1 = tm.time_to_beat(max(0.0, origin + float(maxVal)))
        except Exception:  # noqa: BLE001
            return super().tickValues(minVal, maxVal, size)
        if b1 <= b0:
            return []
        px_per_beat = size / max(1e-6, b1 - b0)
        bar0, _ = tm.beat_to_bar(b0)
        bar1, _ = tm.beat_to_bar(b1)
        step = 1 if px_per_beat * 4 >= 40 else max(1, int(np.ceil(40 / max(1e-6, px_per_beat * 4))))
        bars, beats = [], []
        for bar in range(bar0, bar1 + 2):
            start = tm.bar_to_beat(bar)
            if (bar % step) == 0 and b0 - 1e-6 <= start <= b1 + 1e-6:
                bars.append(tm.beat_to_time(start) - origin)
            if px_per_beat >= 14:
                n = int(round(tm.beats_per_bar(bar)))
                for k in range(1, n):
                    beat = start + k
                    if b0 <= beat <= b1:
                        beats.append(tm.beat_to_time(beat) - origin)
        out = [(1.0, bars)]
        if beats:
            out.append((0.25, beats))
        return out

    def tickStrings(self, values, scale, spacing):  # noqa: N802 - pyqtgraph naming
        try:
            tm, origin = self._map()
        except Exception:  # noqa: BLE001
            return super().tickStrings(values, scale, spacing)
        out = []
        for v in values:
            bar, offset = tm.beat_to_bar(tm.time_to_beat(max(0.0, origin + float(v))))
            whole = int(round(offset))
            out.append(f"{bar + 1}" if whole == 0 else f"{bar + 1}.{whole + 1}")
        return out


class HatchBands(pg.GraphicsObject):
    """Unpitched sounds: a diagonal hatch over their whole height, the same on screen at any zoom."""

    def __init__(self, spans) -> None:
        super().__init__()
        self.spans = [(float(a), float(b)) for a, b in spans]

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt naming
        if not self.spans:
            return QRectF()
        lo = min(a for a, _b in self.spans)
        hi = max(b for _a, b in self.spans)
        return QRectF(lo, -1, hi - lo, 130)

    def paint(self, painter: QPainter, *_args) -> None:
        inverse, ok = painter.transform().inverted()
        fill = QColor(UNPITCHED)
        fill.setAlpha(22)
        lines = QColor(UNPITCHED)
        lines.setAlpha(70)
        hatch = QBrush(lines, Qt.BrushStyle.BDiagPattern)
        if ok:
            hatch.setTransform(inverse)          # the hatch in screen pixels, not seconds x semitones
        painter.setPen(Qt.PenStyle.NoPen)
        for a, b in self.spans:
            rect = QRectF(a, -1, max(1e-4, b - a), 130)
            painter.fillRect(rect, fill)
            painter.fillRect(rect, hatch)

    def span_at(self, x: float):
        return next(((a, b) for a, b in self.spans if a <= x <= b), None)


class Legend(QWidget):
    """One small swatch and name per thing drawn in the editor."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(18)
        self.setToolTip("What each mark in the editor is:\n" + "\n".join(
            f"• {label}: {tip}" for _k, label, tip in LEGEND))
        self._boxes: list[tuple[QRectF, str]] = []

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setFont(self.font())
        fm = p.fontMetrics()
        x = 2.0
        mid = self.height() / 2.0
        self._boxes = []
        for kind, label, _tip in LEGEND:
            sw = QRectF(x, mid - 5, 22, 10)
            if kind == "blob":
                path = QPainterPath()
                path.moveTo(sw.left(), mid)
                path.cubicTo(sw.left() + 6, mid - 6, sw.right() - 6, mid - 4, sw.right(), mid)
                path.cubicTo(sw.right() - 6, mid + 4, sw.left() + 6, mid + 6, sw.left(), mid)
                c = QColor(BLOB)
                c.setAlpha(150)
                p.setBrush(c)
                p.setPen(_pen(BLOB, 1))
                p.drawPath(path)
            elif kind == "heard":
                p.setPen(_pen(HEARD, 1.6))
                p.drawLine(QPointF(sw.left(), mid + 2), QPointF(sw.right(), mid - 2))
            elif kind == "sung":
                p.setPen(_pen(SUNG, 1.2, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(sw.left(), mid + 2), QPointF(sw.right(), mid - 2))
            elif kind == "target":
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(_pen(TARGET, 1.4))
                p.drawRect(sw.adjusted(0, 1, 0, -1))
            elif kind == "hatch":
                lines = QColor(UNPITCHED)
                lines.setAlpha(110)
                p.fillRect(sw, QBrush(lines, Qt.BrushStyle.BDiagPattern))
            elif kind == "ghost":
                c = QColor(theme.TEXT_DIM)
                c.setAlpha(70)
                p.fillRect(QRectF(sw.left(), mid - 2, sw.width(), 4), c)
            p.setPen(QColor(theme.TEXT_DIM))
            width = fm.horizontalAdvance(label)
            p.drawText(QPointF(x + 27, mid + fm.ascent() / 2 - 1), label)
            self._boxes.append((QRectF(x, 0, 27 + width, self.height()), kind))
            x += 27 + width + 14
        p.end()

    def event(self, e) -> bool:
        if e.type() == QEvent.Type.ToolTip:
            for rect, kind in self._boxes:
                if rect.contains(e.position() if hasattr(e, "position") else QPointF(e.pos())):
                    tip = next(t for k, _l, t in LEGEND if k == kind)
                    QToolTip.showText(e.globalPos(), tip, self)
                    return True
        return super().event(e)


class SidePanel(QScrollArea):
    """The pitch editor's right-hand column: SIDE_PANEL_WIDTH wide where there is room, narrower
    (scrolling sideways) on a small window, so it never sets the window's minimum width."""

    LEAST = 160

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Expanding)

    def sizeHint(self):  # noqa: N802 - Qt naming
        hint = super().sizeHint()
        hint.setWidth(SIDE_PANEL_WIDTH)
        return hint

    def minimumSizeHint(self):  # noqa: N802 - Qt naming
        hint = super().minimumSizeHint()
        hint.setWidth(self.LEAST)
        return hint


class PitchEditor(QWidget):
    """Per-note editing for one clip, with the audio under your fingers."""

    EMPTY_TEXT = ("Nothing to tune yet. Record a take (press R) or drag a recording onto a track, "
                  "then click its clip.")
    EMPTY_HELP = ("Select a clip in the arrangement to see its notes here: teal blobs with the pitch "
                  "line over them and the written note as an amber box. Drag notes into the boxes.")

    changed = Signal()
    seekRequested = Signal(float)          # song beats
    playRequested = Signal(float)          # song beats
    openBeatBox = Signal(str)

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.clip_id = ""
        self.analysis = None
        self.correction = None
        self.reference: list[co.RefNote] = []
        self.ghosts: list[Ghost] = []
        #: The primary selected note (the one the panel shows) and its clip.
        self.selected_key = ""
        self.selected_clip_id = ""
        #: Every selected note of *this* clip (the primary included).
        self.selected_keys: set[str] = set()
        self._framed = False
        self.view_mode = "notes"
        self.tool = "pitch"
        self.pitch_view = None
        self._following_view = False
        self._pending_view = None

        self._clear_drag()
        self._scrubbing = False
        self._last_audition = 0.0
        self._loading_panel = False
        self._pending: tuple[str, tuple[str, ...], dict] | None = None
        self._pending_project = None
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.setInterval(SETTLE_MS)
        self._settle.timeout.connect(self._flush_sliders)
        self._analysing = ""
        self._ghosting = ""
        self._hover_text = ""
        #: The note the pointer is on (this clip's), whose cents the canvas readout shows.
        self._hover_key = ""
        self._singing = None
        self._singing_for = None
        self._signals = _Analysis()
        self._signals.done.connect(self._analysis_ready)
        self._signals.ghosts.connect(self._ghosts_ready)
        self._signals.failed.connect(self._analysis_failed)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(4)

        # -- toolbar -------------------------------------------------------------
        bar = ToolStrip(least=240, spacing=6)
        self.tools = bar
        self.title = QLabel("Pitch")
        self.title.setToolTip("Fix one take note by note: see the pitch you sang against the written "
                              "notes and move notes into tune. Double-click a clip to open it here.")
        self.title.setProperty("role", "title")
        bar.addWidget(self.title)
        bar.addSpacing(8)

        self.view_buttons = QButtonGroup(self)
        self.view_buttons.setExclusive(True)
        # How the take is drawn (not a second set of editor tabs): as sung notes, or as beatbox hits.
        self.notes_button = QPushButton("Melody")
        self.beats_button = QPushButton("Beatbox hits")
        for button, mode, tip in (
            (self.notes_button, "notes", "Show the take as sung notes you can retune and move"),
            (self.beats_button, "beats", "Show a beatbox take as drum hits you can move in time"),
        ):
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setProperty("role", "segment-left" if mode == "notes" else "segment-right")
            button.clicked.connect(lambda _on=False, m=mode: self.set_view(m))
            self.view_buttons.addButton(button)
            bar.addWidget(button)
            if mode == "notes":
                bar.addSpacing(0)
        self.notes_button.setChecked(True)
        self._show_view_switch(False)
        bar.addSpacing(10)

        tool_caption = QLabel("Tool:")
        tool_caption.setProperty("role", "dim")
        tool_caption.setToolTip("What a drag on a note does. Keys 1, 2 and 3 switch between them")
        bar.addWidget(tool_caption)
        self.tool_buttons: dict[str, QPushButton] = {}
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        for name, (label, _key, tip) in TOOLS.items():
            button = QPushButton(label)
            button.setCheckable(True)
            button.setToolTip(tip)
            button.clicked.connect(lambda _on=False, n=name: self.set_tool(n))
            self.tool_group.addButton(button)
            self.tool_buttons[name] = button
            bar.addWidget(button)
        self.tool_buttons["pitch"].setChecked(True)

        bar.addStretch(1)
        self.play_button = QPushButton("▶  Play")
        self.play_button.setToolTip("Play from the playhead  (Space)")
        self.play_button.clicked.connect(self._play_from_playhead)
        bar.addWidget(self.play_button)
        self.fit_button = QPushButton("Fit")
        self.fit_button.setToolTip("Put the whole take back on screen  (F)")
        self.fit_button.clicked.connect(self.fit)
        bar.addWidget(self.fit_button)
        self.panel_button = QPushButton("Tools")
        self.panel_button.setCheckable(True)
        self.panel_button.setChecked(True)
        self.panel_button.setToolTip("Show or hide the Pitch tools at the right edge: the selected note, "
                                     "quantize, auto-tune, timing and the clip's level")
        self.panel_button.toggled.connect(self._show_side_panel)
        #: The old name: the auto-tune controls are in the panel now.
        self.autotune_button = self.panel_button
        # The drawer's own rail at the right edge opens and folds it: no second button in the toolbar.
        self.panel_button.hide()
        self.more_menu = self._build_menu()
        self.more_button = menu_button(
            self.more_menu,
            "More: even out the loudness, soften “s” sounds, and other options")
        bar.addWidget(self.more_button)
        root.addWidget(bar)

        # -- the two views ---------------------------------------------------------
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)

        notes = QWidget()
        notes_row = QHBoxLayout(notes)
        notes_row.setContentsMargins(0, 0, 0, 0)
        notes_row.setSpacing(6)
        roll_column = QWidget()
        notes_layout = QVBoxLayout(roll_column)
        notes_layout.setContentsMargins(0, 0, 0, 0)
        notes_layout.setSpacing(4)
        from .sections_layout import GripSplitter

        self.drawer_split = GripSplitter(Qt.Orientation.Horizontal)
        self.drawer_split.addWidget(roll_column)
        self.drawer_split.setChildrenCollapsible(False)
        notes_row.addWidget(self.drawer_split, 1)
        self.legend = Legend()
        notes_layout.addWidget(self.legend)

        self.time_axis = BarAxis(self, orientation="bottom")
        self.plot = pg.PlotWidget(axisItems={"bottom": self.time_axis})
        self.plot.setMenuEnabled(False)
        self.plot.showGrid(x=True, y=False, alpha=0.16)
        self.plot.setLabel("bottom", "bar . beat")
        self.plot.hideAxis("left")                    # the piano keys are the pitch axis
        self.plot.viewport().installEventFilter(self)
        self.plot.viewport().setMouseTracking(True)
        self.plot.setToolTip("")
        self._rows = RowShading()
        self._rows.setZValue(-50)
        self.plot.addItem(self._rows)
        box = self.plot.plotItem.vb
        box.sigRangeChanged.connect(self._range_changed)

        self.keys = PianoKeys(self._key_y, self._key_pitch)
        self.keys.pitchPressed.connect(self._play_key)

        self.empty_hint = QLabel(self.EMPTY_TEXT)
        self.empty_hint.setToolTip(self.EMPTY_HELP)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setProperty("role", "dim")
        roll = QWidget()
        roll_row = QHBoxLayout(roll)
        roll_row.setContentsMargins(0, 0, 0, 0)
        roll_row.setSpacing(0)
        roll_row.addWidget(self.keys)
        roll_row.addWidget(self.plot, 1)
        self.plot_stack = QStackedWidget()
        self.plot_stack.addWidget(roll)
        self.plot_stack.addWidget(self.empty_hint)
        self.plot_stack.setCurrentWidget(self.empty_hint)
        self._roll = roll
        notes_layout.addWidget(self.plot_stack, 1)
        self.side_panel = self._build_side_panel(studio)
        # The settings sit in a drawer at the roll's right edge, the same kind of drawer as the Notes
        # editor's Co-writer: an icon rail that is always there, and the page beside it.
        from .sections_layout import SidePanel as Drawer

        self.drawer = Drawer("right")
        self.drawer.setObjectName("pitch_drawer")
        self.drawer.add_page("tools", "Pitch tools", "sliders",
                             "Pitch tools: the selected note, quantize, auto-tune, timing and the clip's level",
                             widget=self.side_panel)
        self.drawer.changed.connect(self._drawer_changed)
        self.drawer_split.addWidget(self.drawer)
        self.drawer_split.setStretchFactor(0, 1)
        self.drawer_split.setStretchFactor(1, 0)
        self.drawer.open_width = 300
        self.drawer.open("tools")
        self.stack.addWidget(notes)

        self.beats = BeatsView(studio)
        self.beats.listen = lambda: self.listen.isChecked()
        self.beats.seekRequested.connect(self._seek_to)
        self.beats.sliceRequested.connect(self._slice_to_pattern)
        self.beats.edited.connect(self.changed.emit)
        self.stack.addWidget(self.beats)

        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.status = QLabel("Select a clip in the arrangement.")
        self.status.setProperty("role", "dim")
        self.status.setToolTip("What is loaded, how many notes were found and edited, and how to edit them")
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(1)
        root.addWidget(self.status)

        self._reference_items: list = []
        self._note_items: list = []
        self._ghost_items: list = []
        self._sibilant_items: list = []
        self._drag_items: list = []
        self._items_by_key: dict[tuple[str, str], tuple] = {}
        self._hidden_items: list = []
        self._curve_corrected = None
        self._display_x = None
        self._original = self.plot.plot(pen=_pen(SUNG, 1.2, Qt.PenStyle.DashLine))
        self._original.setZValue(4)
        self._corrected = self.plot.plot(pen=_pen(HEARD, 1.6))
        self._corrected.setZValue(6)
        self._playhead = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(theme.PLAYHEAD, width=1))
        self._playhead.setZValue(20)
        self.plot.addItem(self._playhead)
        self._marquee = pg.QtWidgets.QGraphicsRectItem(0, 0, 0, 0)
        self._marquee.setPen(_pen(theme.ACCENT, 1, Qt.PenStyle.DashLine))
        fill = QColor(theme.ACCENT)
        fill.setAlpha(30)
        self._marquee.setBrush(fill)
        self._marquee.setZValue(30)
        self._marquee.setVisible(False)
        self.plot.addItem(self._marquee)
        #: The cents readout under the hovered or dragged note: drawn on the canvas, not a tooltip.
        back = QColor(theme.BG_RAISED)
        back.setAlpha(235)
        self._readout = pg.TextItem("", anchor=(0, 0), fill=pg.mkBrush(back), border=_pen(theme.LINE))
        self._readout.setZValue(40)
        self._readout.setVisible(False)
        self.plot.addItem(self._readout)
        self._sync_panel()
        self.status.setText("")
        self._set_loaded(False)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def _build_menu(self) -> QMenu:
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.listen = QAction("Hear notes as I drag them", self, checkable=True)
        self.listen.setToolTip("Play each note's pitch while you drag it, so you can hear where it lands")
        self.listen.setChecked(True)
        menu.addAction(self.listen)
        self.others = QAction("Show the other parts", self, checkable=True)
        # Off at every start, and its own switch: it used to follow the Notes tab's "Other parts", so
        # turning that on there filled Pitch with other tracks' notes, and Pitch is this track's alone.
        self.others.setChecked(False)
        self.others.setToolTip("Show the other parts' notes faintly behind this one, to check how they fit. "
                               "Off each time Acapella Studio starts: Pitch shows this track's singing")
        self.others.toggled.connect(self._others_toggled)
        menu.addAction(self.others)
        menu.addSeparator()

        # Harmonies are new vocal tracks, made in the Co-writer (Harmonize -> new tracks), not voices
        # stacked inside one take. Only the way out stays, for songs that already have them.
        self.clear_harmonies_action = menu.addAction("Take the old in-take harmonies off", self._clear_harmonies)
        self.clear_harmonies_action.setToolTip(
            "This take has harmony voices added inside it the old way: remove them. New harmonies are "
            "new tracks: Co-writer > Harmonize")
        self.clear_harmonies_action.setVisible(False)
        menu.aboutToShow.connect(self._sync_clear_harmonies)
        menu.addAction("Even out the loudness", self._level_out).setToolTip(
            "Make loud and quiet notes more alike (the selected notes, or all of them)")
        menu.addAction("Soften the “s” sounds", self._de_ess).setToolTip(
            "Turn down harsh “s” and “sh” sounds in this take")
        menu.addSeparator()
        self.analyse_action = menu.addAction("Listen to the take again",
                                             lambda: self.load(self.clip_id, force=True))
        self.analyse_action.setToolTip("Analyse the recording again from scratch, if the notes look wrong")
        menu.addAction("Undo every note edit on this take", self._reset).setToolTip(
            "Put every note on this take back exactly as it was sung")
        return menu

    def _others_toggled(self, _on: bool) -> None:
        self.load(self.clip_id)

    def _build_side_panel(self, studio) -> QScrollArea:
        """Everything that is set rather than dragged, in one column on the right: the selected
        note, quantize, auto-tune, the clip's timing and its level. As tall as the editor and
        scrolling inside itself, so the notes get the full width and height of the tab -- these
        used to be a toolbar row, a slider strip and a slide-out stacked under the notes, with
        the timing and the level off in the Clip panel."""
        panel = SidePanel()
        panel.setObjectName("pitchSidePanel")
        body = QWidget()
        body.setObjectName("pitchSidePanelBody")
        column = QVBoxLayout(body)
        column.setContentsMargins(4, 0, 6, 6)
        column.setSpacing(6)
        panel.setWidget(body)
        self.side_sections: dict[str, QWidget] = {}

        # -- the selected note ---------------------------------------------------------
        notes = QWidget()
        self.note_panel = notes
        rows = QVBoxLayout(notes)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(2)
        self.note_label = QLabel("")
        self.note_label.setProperty("role", "dim")
        self.note_label.setWordWrap(True)
        self.note_label.setToolTip("The note you have selected. Click a note to select it.")
        rows.addWidget(self.note_label)
        self.cents_label = QLabel("")
        self.cents_label.setTextFormat(Qt.TextFormat.RichText)
        self.cents_label.setWordWrap(True)
        self.cents_label.setToolTip("How far the selected note is from in tune: the nearest note and how "
                                    "many cents off it (100 cents = a semitone; green within 10, amber "
                                    "to 30, red beyond), the written note if it is a different one, "
                                    "and what you will hear if auto-tune or an edit changes it")
        self.cents_label.setVisible(False)
        rows.addWidget(self.cents_label)
        self.sliders: dict[str, tuple[ParamSlider, float]] = {}
        for field, label, low, high, unit, scale, decimals, tip in NOTE_SLIDERS:
            slider = ParamSlider(label, low, high, low, unit, decimals)
            slider.name.setMinimumWidth(60)
            slider.readout.setMinimumWidth(48)
            slider.setToolTip(tip)
            slider.valueChanged.connect(lambda value, f=field: self._slider_moved(f, self._stored(f, value)))
            rows.addWidget(slider)
            self.sliders[field] = (slider, scale)
        buttons = QGridLayout()
        buttons.setSpacing(4)
        self.merge_button = QPushButton("Merge")
        self.merge_button.setToolTip("Merge the selected notes into one  (Ctrl+J). With one note "
                                     "selected, merges it with the next.")
        self.merge_button.clicked.connect(self.merge_selected)
        self.merge_previous_button = QPushButton("Merge with previous")
        self.merge_previous_button.setToolTip("Join this note to the one before it, as one note")
        self.merge_previous_button.clicked.connect(self.merge_with_previous)
        self.reset_note_button = QPushButton("Reset note")
        self.reset_note_button.setToolTip("Put the selected notes back exactly as they were sung")
        self.reset_note_button.clicked.connect(self._reset_note)
        buttons.addWidget(self.merge_button, 0, 0)
        buttons.addWidget(self.reset_note_button, 0, 1)
        buttons.addWidget(self.merge_previous_button, 1, 0, 1, 2)
        rows.addLayout(buttons)
        column.addWidget(self._side_section("note", "NOTE", notes,
                                            "Shape the selected notes: vibrato, drift, pitch centre, vowel "
                                            "and level"))

        # -- transpose: higher moves at the top, lower at the bottom ------------------
        transpose = QWidget()
        t_grid = QGridLayout(transpose)
        t_grid.setContentsMargins(0, 0, 0, 0)
        t_grid.setSpacing(4)
        self.transpose_buttons: dict[int, QPushButton] = {}
        for row, (step, text, tip) in enumerate((
            (12, "▲▲  Up an octave", "Move the selected notes (or every note) up an octave  (Shift+Up)"),
            (1, "▲  Up a semitone", "Move the selected notes (or every note) up a semitone  (Up)"),
            (-1, "▼  Down a semitone", "Move the selected notes (or every note) down a semitone  (Down)"),
            (-12, "▼▼  Down an octave", "Move the selected notes (or every note) down an octave  (Shift+Down)"),
        )):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setStyleSheet("text-align:left;padding-left:10px;")
            b.clicked.connect(lambda _c=False, st=step: self.transpose_selection_or_all(st))
            t_grid.addWidget(b, row, 0)
            self.transpose_buttons[step] = b
        column.addWidget(self._side_section("transpose", "TRANSPOSE", transpose,
                                            "Move the selected notes (or every note when none is "
                                            "selected) up or down. Higher is at the top."))

        # -- quantize ------------------------------------------------------------------
        quantize = QWidget()
        q_row = QHBoxLayout(quantize)
        q_row.setContentsMargins(0, 0, 0, 0)
        q_row.setSpacing(4)
        self.quantize_pitch_button = QPushButton("Pitch (Q)")
        self.quantize_pitch_button.setToolTip("Quantize pitch: put the selected notes (or every note) right "
                                              "on their semitones -- pitch centre 100%  (Q)")
        self.quantize_pitch_button.clicked.connect(self.quantize_pitch)
        self.quantize_time_button = QPushButton("Time (Shift+Q)")
        self.quantize_time_button.setToolTip("Quantize time: slide the selected notes (or every note) so "
                                             "they start on the beat grid of the Timing settings below  "
                                             "(Shift+Q)")
        self.quantize_time_button.clicked.connect(self.quantize_time)
        q_row.addWidget(self.quantize_pitch_button, 1)
        q_row.addWidget(self.quantize_time_button, 1)
        column.addWidget(self._side_section("quantize", "QUANTIZE", quantize,
                                            "One-off moves on the selected notes (or every note when none "
                                            "is selected), each one undo step"))

        # -- auto-tune -----------------------------------------------------------------
        self.correction_panel = CorrectionPanel(studio)
        self.correction_panel.changed.connect(self._correction_changed)
        column.addWidget(self._side_section("autotune", "AUTO-TUNE", self.correction_panel,
                                            self.correction_panel.toolTip()))

        # -- the clip's timing and level (the same controls as the Clip panel) -----------
        from .inspector import ClipInspector

        self.clip_settings = ClipInspector(studio, self)
        self.clip_settings.hide()                     # only its two groups are shown, here
        self.clip_settings.changed.connect(self.changed.emit)
        for key, group, tip in (("timing", self.clip_settings.time_group,
                                 "Fix timing for the whole take: line notes up with the written part "
                                 "or a grid"),
                                ("clip", self.clip_settings.level_group,
                                 "This clip's own volume and fades")):
            group.setTitle("")
            column.addWidget(self._side_section(key, "TIMING" if key == "timing" else "CLIP AUDIO", group, tip))
        column.addStretch(1)
        for label in body.findChildren(QLabel):
            if label.minimumWidth() > 84:         # the inspector's and auto-tune's 104 px name column
                label.setMinimumWidth(84)
        for slider in body.findChildren(ParamSlider):
            slider.readout.setMinimumWidth(52)
        for combo in body.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(3)
        return panel

    def _side_section(self, key: str, title: str, content: QWidget, tip: str) -> QWidget:
        """A heading that folds its controls away, over the controls."""
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        head = QToolButton()
        head.setText(title)
        head.setCheckable(True)
        head.setChecked(True)
        head.setAutoRaise(True)
        head.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        head.setArrowType(Qt.ArrowType.DownArrow)
        head.setToolTip(tip + " -- click to fold away")
        # A heading, not a button that looks pressed: no fill when open, the arrow says it folds.
        head.setStyleSheet(
            f"QToolButton {{ border: none; background: transparent; color: {theme.TEXT_DIM};"
            " font-weight: 600; letter-spacing: 1px; padding: 4px 0px; }"
            f"QToolButton:hover {{ color: {theme.TEXT}; }}")

        def fold(on: bool) -> None:
            content.setVisible(on)
            head.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

        head.toggled.connect(fold)
        layout.addWidget(head)
        layout.addWidget(content)
        box.setToolTip(tip)
        self.side_sections[key] = head
        return box

    @staticmethod
    def _shown(field: str, stored: float) -> float:
        if field == "drift":
            return (1.0 - float(stored)) * 100.0       # pull 1 = flat = 0 %; pull 0 = as sung = 100 %
        return float(stored) * SLIDER_SCALE[field]

    @staticmethod
    def _stored(field: str, shown: float) -> float:
        if field == "drift":
            return 1.0 - float(shown) / 100.0
        return float(shown) / SLIDER_SCALE[field]

    # ------------------------------------------------------------------
    # Tools and views
    # ------------------------------------------------------------------
    def set_tool(self, tool: str) -> None:
        self.tool = tool if tool in TOOLS else "pitch"
        self.tool_buttons[self.tool].setChecked(True)
        cursor = {"pitch": Qt.CursorShape.ArrowCursor, "time": Qt.CursorShape.SizeHorCursor,
                  "split": Qt.CursorShape.SplitHCursor}[self.tool]
        self.plot.viewport().setCursor(cursor)
        self._update_status()

    def _show_view_switch(self, shown: bool) -> None:
        """Melody | Beatbox hits: only on a vocal percussion track. A singer has no use for drum hits."""
        self.notes_button.setVisible(shown)
        self.beats_button.setVisible(shown)

    def set_view(self, mode: str) -> None:
        self.view_mode = "beats" if mode == "beats" else "notes"
        (self.beats_button if self.view_mode == "beats" else self.notes_button).setChecked(True)
        self.stack.setCurrentIndex(1 if self.view_mode == "beats" else 0)
        for button in self.tool_buttons.values():
            button.setVisible(self.view_mode == "notes")
        if self.view_mode == "beats":
            self.beats.load(self.clip_id)
        self._update_status()

    def _show_side_panel(self, on: bool) -> None:
        self.side_panel.setVisible(bool(on))
        drawer = getattr(self, "drawer", None)
        if drawer is not None and drawer.folded == bool(on):
            drawer.open("tools") if on else drawer.fold()
        if on:
            self.correction_panel.set_clip(self.clip_id)

    def _drawer_changed(self) -> None:
        """The drawer's own rail folded or opened it: the Tools button says so."""
        on = not self.drawer.folded
        self.side_panel.setVisible(on)
        if self.panel_button.isChecked() != on:
            self.panel_button.setChecked(on)

    def _correction_changed(self) -> None:
        # A preset sets the timing too (Standard, Tight and Hard switch Fix timing on): the
        # TIMING section just below showed the old settings until the clip was opened again.
        self.clip_settings.set_clip(self.clip_settings.clip_id)
        self.changed.emit()
        if self.clip is not None:
            self._refresh_curves()

    def refresh_beats(self) -> None:
        if self.clip_id:
            self.beats.refresh()
            if self.view_mode == "beats":
                self._update_status()

    def _slice_to_pattern(self) -> None:
        if not self.clip_id:
            return
        made = self.studio.convert_clip_to_beatbox(self.clip_id)
        self.beats.refresh()
        self.changed.emit()
        if made:
            pattern, _placement = made
            self.status.setText(f"Sliced into “{pattern.name}”, with your own sounds as the kit — "
                                f"it is in the Beat Box tab")
            self.openBeatBox.emit(pattern.id)
        else:
            self.status.setText("No drum sounds were heard in this take")

    # -- the shared keyboard and pitch range -------------------------------------
    def _key_y(self, midi: float) -> float:
        box = self.plot.plotItem.vb
        scene = box.mapViewToScene(QPointF(0.0, float(midi)))
        local = self.plot.mapFromScene(scene)
        return float(self.plot.mapTo(self._roll, local).y() - self.keys.y())

    def _key_pitch(self, y: float) -> float:
        box = self.plot.plotItem.vb
        point = self.keys.mapTo(self._roll, QPointF(0.0, float(y)).toPoint())
        local = self.plot.mapFrom(self._roll, point)
        return float(box.mapSceneToView(self.plot.mapToScene(local)).y())

    def _play_key(self, pitch: int) -> None:
        audition = getattr(self.studio, "audition_pitch", None)
        if audition is not None:
            audition(int(pitch))

    def set_pitch_view(self, view) -> None:
        """Share the pitch range in view with the Notes editor (MainWindow calls this)."""
        self.pitch_view = view
        view.changed.connect(self._follow_view)

    def _row_height(self) -> float:
        box = self.plot.plotItem.vb
        (_x0, _x1), (y0, y1) = box.viewRange()
        return max(1.0, box.height() / max(1e-6, y1 - y0))

    def _range_changed(self, *_args) -> None:
        self.keys.update()
        if self.pitch_view is None or self._following_view or not self.isVisible() or self.analysis is None:
            return
        (_x0, _x1), (y0, y1) = self.plot.plotItem.vb.viewRange()
        self.pitch_view.publish((y0 + y1) / 2.0, self._row_height(), self)

    def _follow_view(self, centre: float, row_height: float, source) -> None:
        if source is self:
            return
        self._pending_view = (float(centre), float(row_height))
        if self.isVisible() and self.analysis is not None:
            self._apply_pending_view()

    def _apply_pending_view(self) -> None:
        if self._pending_view is None:
            return
        centre, row_height = self._pending_view
        self._pending_view = None
        box = self.plot.plotItem.vb
        half = box.height() / max(1.0, row_height) / 2.0 if box.height() > 10 else 12.0
        half = max(half, MIN_SPAN_SEMITONES / 2.0)
        notes = self._note_range()
        if notes is not None and (centre + half < notes[0] or centre - half > notes[1]):
            # The Notes tab was looking somewhere this take never sings: frame its own notes.
            self._frame_pitch()
            return
        self._following_view = True
        try:
            self.plot.setYRange(centre - half, centre + half, padding=0.0)
        finally:
            self._following_view = False

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().showEvent(event)
        if self.analysis is not None:
            QTimer.singleShot(0, self._apply_pending_view)
            if self._timeline_pending:
                QTimer.singleShot(0, lambda: self.follow_timeline_zoom(self._timeline_px_per_beat))

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @property
    def clip(self) -> Clip | None:
        return self.studio.project.clip_by_id(self.clip_id) if self.clip_id else None

    def clip_origin_seconds(self) -> float:
        clip = self.clip
        if clip is None:
            return 0.0
        return self.studio.project.score.tempo_map.beat_to_time(clip.start_beat)

    NO_CLIP_TIP = "  — Select a recorded clip first"

    def _set_loaded(self, loaded: bool) -> None:
        tip = "" if loaded else self.NO_CLIP_TIP
        for button in (self.play_button, self.fit_button, self.more_button, self.merge_button,
                       self.quantize_pitch_button, self.quantize_time_button,
                       *self.tool_buttons.values()):
            button.setEnabled(loaded)
            # A disabled tool says why, so a newcomer knows what to do first.
            base = button.property("baseTip")
            if base is None:
                base = button.toolTip()
                button.setProperty("baseTip", base)
            button.setToolTip(base + tip if base else tip.strip(" —"))
        self.note_label.setVisible(loaded)
        self.play_button.setToolTip("Play from the playhead  (Space)" + tip)
        self.fit_button.setToolTip("Put the whole take back on screen  (F)" + tip)

    def load(self, clip_id: str, force: bool = False, empty_text: str = "") -> None:
        """Open a clip's notes; "" shows nothing (``empty_text`` says why, if given)."""
        self._drop_stale_pending()
        if clip_id != self.clip_id:
            self._flush_sliders()
            self.selected_key = ""
            self.selected_clip_id = ""
            self.selected_keys = set()
            self._hover_key = ""
            self._framed = False
            opening = self.studio.project.clip_by_id(clip_id) if clip_id else None
            track = self.studio.project.track_by_id(opening.track_id) if opening is not None else None
            if track is not None and track_type(track) == "percussion":
                self.view_mode = "beats"
            elif opening is not None:
                # A sung take opens as notes: after a beatbox take (or a look at "Beatbox hits"),
                # the next clip opened -- the lead's -- was shown as drum hits.
                self.view_mode = "notes"
        self.clip_id = clip_id
        clip = self.clip
        owner = self.studio.project.track_by_id(clip.track_id) if clip is not None else None
        percussion = owner is not None and track_type(owner) == "percussion"
        self._show_view_switch(percussion)
        if not percussion:
            self.view_mode = "notes"             # also when the track's type was just changed to singing
        self.correction_panel.set_clip(self.clip_id if clip is not None else "")
        self.clip_settings.set_clip(self.clip_id if clip is not None else "")
        if clip is None:
            self.clip_id = ""
            self.analysis = None
            self.correction = None
            self.reference = []
            self.ghosts = []
            self.title.setText("Pitch")
            self.empty_hint.setText(empty_text or self.EMPTY_TEXT)
            self.plot_stack.setCurrentWidget(self.empty_hint)
            self.status.setText("")
            self._clear_items()
            self.beats.load("")
            self._sync_panel()
            self._set_loaded(False)
            return
        self._set_loaded(True)

        self.empty_hint.setText("Listening to the take...")
        self.plot_stack.setCurrentWidget(self.empty_hint)
        track = self.studio.project.track_by_id(clip.track_id)
        self.title.setText(track.name if track else "Pitch")
        self.set_view(self.view_mode)
        self._sync_panel()
        if self.view_mode == "notes":
            self.status.setText("Listening to the take...")
        self.analyse_action.setEnabled(False)

        renderer = self.studio.renderer
        key = renderer._analysis_key(clip)
        if force:
            # "Listen again" must not get the cached notes straight back: the worker's
            # renderer.analyse() checks the same cache, so drop the clip's and the take's entries.
            with renderer._lock:
                for stale in (key, renderer._take_analysis_key(clip.take_id),
                              renderer._raw_take_key(clip.take_id)):
                    renderer._analysis.pop(stale, None)
        cached = None if force else renderer._analysis.get(key)
        if cached is not None:
            self._compute(cached)
            return
        if not force and self._analysing == key:
            return

        self._analysing = key
        show_others = self.others.isChecked()
        clip_id = clip.id

        def work() -> None:
            try:
                analysis = renderer.analyse(clip)
                reference = renderer.reference_notes(clip)
                result = co.build_ratio_curve(analysis, renderer._correction_for(clip), reference, clip.note_edits)
                ghosts = self._gather_ghosts(clip, renderer.analyse)[0] if show_others else []
                self._emit("done", analysis, (result, reference, ghosts, clip_id))
            except Exception as exc:  # noqa: BLE001 - shown in the status line
                self._emit("failed", clip_id, str(exc))

        threading.Thread(target=work, name="acapella-analyse", daemon=True).start()

    def _emit(self, name: str, *args) -> None:
        """From a worker: hand a result to the GUI thread -- unless the editor has gone
        meanwhile (a window closed or a song switched mid-analysis): then drop it."""
        try:
            getattr(self._signals, name).emit(*args)
        except RuntimeError:
            pass

    def _settings(self, clip):
        """The correction the render uses: the clip's, with the song's key resolved.
        Drawn from ``clip.correction`` itself, the line you hear sat on C major while
        a Scale-mode clip in another key was rendered to that key."""
        return self.studio.renderer._correction_for(clip)

    def _analysed_or_none(self, clip):
        renderer = self.studio.renderer
        return renderer._analysis.get(renderer._analysis_key(clip))

    def _gather_ghosts(self, clip, analyse) -> tuple[list[Ghost], bool]:
        """What the other parts sang here, in this clip's own time frame."""
        project = self.studio.project
        tm = project.score.tempo_map
        origin = tm.beat_to_time(clip.start_beat)
        take = project.take_by_id(clip.take_id)
        span = clip.source_duration(take.duration) if take is not None else 0.0
        if span <= 0:
            return [], False
        out: list[Ghost] = []
        missing = False
        for other in project.clips:
            if other.id == clip.id or other.mute or other.track_id == clip.track_id:
                continue
            other_origin = tm.beat_to_time(other.start_beat)
            other_take = project.take_by_id(other.take_id)
            if other_take is None:
                continue
            other_span = other.source_duration(other_take.duration)
            if other_origin + other_span <= origin or other_origin >= origin + span:
                continue
            track = project.track_by_id(other.track_id)
            shift = other_origin - origin
            other_analysis = analyse(other)
            if other_analysis is None:
                missing = True
                continue
            for note in other_analysis.notes:
                start, end = note.start + shift, note.end + shift
                if end <= 0.0 or start >= span:
                    continue
                out.append(Ghost(
                    name=track.name if track else "", colour=track.color if track else "#7a8699",
                    start=start, end=end, midi=note.midi, clip_id=other.id,
                    key=co.note_key_for(other_analysis, note), shift=shift,
                ))
        return out, missing

    def _start_ghost_worker(self, clip) -> None:
        if self._ghosting == clip.id:
            return
        self._ghosting = clip.id
        renderer = self.studio.renderer
        clip_id = clip.id

        def work() -> None:
            try:
                ghosts, _missing = self._gather_ghosts(clip, renderer.analyse)
                self._emit("ghosts", clip_id, ghosts)
            except Exception as exc:  # noqa: BLE001
                self._emit("failed", clip_id, str(exc))

        threading.Thread(target=work, name="acapella-ghosts", daemon=True).start()

    def _ghosts_ready(self, clip_id: str, ghosts) -> None:
        self._ghosting = ""
        if clip_id != self.clip_id or not self.others.isChecked():
            return
        self.ghosts = ghosts
        self._redraw()

    def _compute(self, analysis) -> None:
        clip = self.clip
        if clip is None:
            return
        reference = self.studio.renderer.reference_notes(clip)
        result = co.build_ratio_curve(analysis, self._settings(clip), reference, clip.note_edits)
        ghosts, missing = ([], False)
        if self.others.isChecked():
            ghosts, missing = self._gather_ghosts(clip, self._analysed_or_none)
        self._analysis_ready(analysis, (result, reference, ghosts))
        if missing:
            self._start_ghost_worker(clip)

    def _analysis_ready(self, analysis, payload) -> None:
        result, reference, ghosts = payload[:3]
        if len(payload) > 3:
            self._analysing = ""
            clip = self.clip
            if clip is None or payload[3] != clip.id:
                return
            result = co.build_ratio_curve(analysis, self._settings(clip), reference, clip.note_edits)
        self.analysis = analysis
        self.plot_stack.setCurrentWidget(self._roll)
        self.correction = result
        self.reference = reference
        self.ghosts = ghosts
        if self.selected_clip_id and self.selected_clip_id != self.clip_id:
            if self._ghost_for(self.selected_clip_id, self.selected_key) is None:
                self.selected_key = ""
                self.selected_clip_id = ""
        known = {co.note_key_for(analysis, n) for n in analysis.notes}
        self.selected_keys &= known
        self.analyse_action.setEnabled(True)
        self._redraw()
        self._sync_panel()
        if self.isVisible():
            QTimer.singleShot(0, self._apply_pending_view)

    def _analysis_failed(self, clip_id: str, message: str) -> None:
        self._analysing = ""
        self._ghosting = ""
        # A worker for a clip that is no longer open must not overwrite this clip's status.
        if clip_id != self.clip_id:
            return
        self.analyse_action.setEnabled(True)
        text = "Could not read the notes of this take. Choose “Listen to the take again” to retry."
        self.status.setText(f"{text} ({message})" if message else text)
        if self.plot_stack.currentWidget() is self.empty_hint:
            self.empty_hint.setText(text)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------
    def _owner(self) -> str:
        return self.selected_clip_id or self.clip_id

    def selection(self) -> list[str]:
        """The selected notes' keys, in time order: this clip's, or the one ghost picked."""
        if not self.selected_key and not self.selected_keys:
            return []
        if self._owner() != self.clip_id:
            return [self.selected_key] if self.selected_key else []
        keys = set(self.selected_keys)
        if self.selected_key:
            keys.add(self.selected_key)
        if self.analysis is None:
            return sorted(keys)
        order = [co.note_key_for(self.analysis, n) for n in self.analysis.notes]
        return [k for k in order if k in keys]

    def _select(self, owner: str, keys, primary: str = "") -> None:
        was = self._selected_pairs()
        self.selected_clip_id = owner
        self.selected_keys = set(keys) if owner == self.clip_id else set()
        self.selected_key = primary or (sorted(self.selected_keys)[0] if self.selected_keys else "")
        if owner != self.clip_id and primary:
            self.selected_key = primary
        self._restyle(was | self._selected_pairs())
        self._sync_panel()

    def _selected_pairs(self) -> set[tuple[str, str]]:
        owner = self._owner()
        return {(owner, k) for k in self.selection()}

    def select_all(self) -> None:
        if self.analysis is None:
            return
        keys = [co.note_key_for(self.analysis, n) for n in self.analysis.notes]
        self._select(self.clip_id, keys, keys[0] if keys else "")

    # ------------------------------------------------------------------
    # The selected notes' sliders
    # ------------------------------------------------------------------
    def _selected_edit(self):
        clip = self._target_clip(self.selected_clip_id)
        if clip is None or not self.selected_key:
            return clip, None
        return clip, clip.note_edits.get(self.selected_key)

    def _selected_midi(self) -> float | None:
        if not self.selected_key:
            return None
        if self._owner() == self.clip_id:
            note = self._detected(self.selected_key)
            return note.midi if note is not None else None
        ghost = self._ghost_for(self.selected_clip_id, self.selected_key)
        return ghost.midi if ghost is not None else None

    def note_value(self, field: str, edit, clip) -> float:
        """What a slider reads on a note: its own setting, else what you hear."""
        if field == "vibrato":
            if edit is not None and edit.vibrato is not None:
                return float(edit.vibrato)
            # Auto-tune off: the note keeps all its vibrato, so that is what it reads.
            return float(clip.correction.vibrato_retain) if (clip and clip.correction.enabled) else 1.0
        if field == "drift":
            if edit is not None and edit.drift is not None:
                return float(edit.drift)
            return float(clip.correction.drift_correction) if (clip and clip.correction.enabled) else 0.0
        if field == "centre":
            return float(edit.centre) if (edit is not None and edit.centre is not None) else 0.0
        if edit is None:
            return 0.0
        return float(getattr(edit, field))

    def _sync_panel(self) -> None:
        clip, edit = self._selected_edit()
        midi = self._selected_midi()
        chosen = clip is not None and midi is not None
        self._loading_panel = True
        for field, (slider, _scale) in self.sliders.items():
            slider.setEnabled(chosen)
            slider.setVisible(chosen)
            if chosen:
                slider.set_value(self._shown(field, self.note_value(field, edit, clip)))
        self._loading_panel = False
        self.reset_note_button.setVisible(chosen)
        self.reset_note_button.setEnabled(bool(chosen and any(
            k in (clip.note_edits if clip else {}) for k in self.selection())))
        # Merge sat live under "Click a note to shape it" and did nothing when pressed.
        self.merge_button.setEnabled(bool(self.clip_id) and self._owner() == self.clip_id
                                     and bool(self.selection()))
        self.merge_previous_button.setVisible(chosen and self._owner() == self.clip_id)
        self.merge_previous_button.setEnabled(chosen and self._previous_boundary() is not None)
        if chosen:
            shift = edit.pitch if edit is not None else 0.0
            name = note_name(midi + shift)
            where = "" if self._owner() == self.clip_id else \
                f" ({self._ghost_for(self.selected_clip_id, self.selected_key).name})"
            count = len(self.selection())
            self.note_label.setText(f"Note {name}{where}" if count <= 1 else f"{count} notes (from {name})")
        else:
            self.note_label.setText("Click a note to shape it")
        self._sync_cents_label()
        self.keys.lit = {int(round(m)) for m in self._selected_pitches()}
        self.keys.update()

    # ------------------------------------------------------------------
    # How far off: the cents readout
    # ------------------------------------------------------------------
    def _singing_line(self):
        """The take's vibrato-free line, worked out once per analysis."""
        if self.analysis is None:
            return None
        if self._singing_for is not self.analysis:
            self._singing = co.sung_line(self.analysis.f0)
            self._singing_for = self.analysis
        return self._singing

    def pitch_readout(self, key: str, semitones: float = 0.0) -> PitchReadout | None:
        """How far this clip's note ``key`` is from in tune -- moved ``semitones`` more while it
        is being dragged. Its centre is the one the Pitch centre edit and the drift are worked
        out from (co.note_centre); what you will hear is the render's own curve, with a drag in
        it while there is one."""
        clip = self.clip
        note = self._detected(key)
        if clip is None or note is None or self.correction is None:
            return None
        edit = clip.note_edits.get(key)
        pitch = co.note_centre(self.analysis, note, self._singing_line()) \
            + (edit.pitch if edit else 0.0) + float(semitones)
        near = int(round(pitch))
        out = PitchReadout(pitch=pitch, name=note_name(near), cents=(pitch - near) * 100.0,
                           cut=bool(edit and edit.mute))
        if self.reference:
            ref = co.match_notes([note], self.reference, shared=True)[0][1]
            if ref is not None and int(ref.midi) != near:
                out.written = note_name(int(ref.midi))
                out.written_cents = (pitch - int(ref.midi)) * 100.0
        curve = self.correction.corrected_midi
        if abs(semitones) > 1e-9:
            preview = getattr(self, "_drag_preview", None)
            curve = preview if (preview is not None and len(preview) == len(curve)) else None
        if curve is not None:
            times = self.correction.times
            lo = int(np.searchsorted(times, note.start))
            hi = int(np.searchsorted(times, note.end))
            voiced = np.asarray(self.analysis.f0.voiced[lo:hi], dtype=bool)
            heard = np.asarray(curve[lo:hi], dtype=float)
            heard = heard[voiced] if voiced.any() else heard
            heard = heard[np.isfinite(heard)]
            if heard.size:
                centre = float(np.median(heard))
                if abs(centre - pitch) >= 0.03:          # 3 cents: auto-tune or an edit moves it
                    out.heard = centre
        return out

    def _readout_target(self) -> tuple[str, float]:
        """The note the readout is about and the drag on it: the note being dragged, else the
        one under the pointer."""
        if self._drag_key and (self._drag_clip_id or self.clip_id) == self.clip_id:
            moving = self._drag_mode in ("", "move")
            return self._drag_key, float(self._drag_semitones) if moving else 0.0
        return self._hover_key, 0.0

    def _place_readout(self) -> None:
        """Show the cents readout just under the hovered or dragged note, or hide it."""
        item = self._readout
        key, semis = self._readout_target()
        readout = self.pitch_readout(key, semis) if (key and self.view_mode == "notes") else None
        note = self._detected(key) if readout is not None else None
        if readout is None or note is None:
            item.setVisible(False)
            self._sync_cents_label()
            return
        edit = self.clip.note_edits.get(key)
        if self._drag_key == key:
            pitch, moved, _longer = self._drag_geometry(edit)
            start, row = note.start + moved, note.midi + pitch
        else:
            start, _end = self._note_span(note, edit)
            row = note.midi + (edit.pitch if edit else 0.0)
        item.setHtml(readout.html())
        item.border = _pen(readout.colour, 1, alpha=200)
        (_x0, _x1), (y0, _y1) = self.plot.plotItem.vb.viewRange()
        # Under the blob; over it when the blob is at the bottom of the view.
        if row - 0.5 - 1.5 < y0:
            item.setAnchor((0, 1))
            item.setPos(start, row + 0.55 + (0.9 if self._change_text(edit) or self._drag_key == key else 0.0))
        else:
            item.setAnchor((0, 0))
            item.setPos(start, row - 0.5)
        item.setVisible(True)
        item.update()
        self._sync_cents_label()

    def _sync_cents_label(self) -> None:
        """The selected note's numbers in the side panel, live while it is dragged."""
        label = getattr(self, "cents_label", None)
        if label is None:
            return
        keys = self.selection() if self._owner() == self.clip_id else []
        readout = None
        if len(keys) == 1:
            dragging = self._drag_key == keys[0] and self._drag_mode in ("", "move")
            readout = self.pitch_readout(keys[0], float(self._drag_semitones) if dragging else 0.0)
        if readout is None:
            label.setVisible(False)
            label.setText("")
            return
        label.setText(readout.html())
        label.setVisible(True)

    def _selected_pitches(self) -> list[float]:
        out = []
        if self._owner() != self.clip_id:
            midi = self._selected_midi()
            return [midi] if midi is not None else []
        clip = self.clip
        for key in self.selection():
            note = self._detected(key)
            if note is None:
                continue
            edit = clip.note_edits.get(key) if clip else None
            out.append(note.midi + (edit.pitch if edit else 0.0))
        return out

    def _slider_moved(self, field: str, value: float) -> None:
        if self._loading_panel or not self.selected_key:
            return
        owner = self._owner()
        keys = tuple(self.selection())
        if self._pending is not None and self._pending[:2] != (owner, keys):
            self._flush_sliders()
        if self._pending is None:
            self._pending = (owner, keys, {})
        self._pending[2][field] = round(float(value), 3)
        self._pending_project = self.studio.project
        self._settle.start()

    def cancel_pending(self) -> None:
        self._settle.stop()
        self._pending = None
        self._pending_project = None

    def _drop_stale_pending(self) -> bool:
        if self._pending is None or self._pending_project is None:
            return False
        if self._pending_project is self.studio.project:
            return False
        self.cancel_pending()
        return True

    def _flush_sliders(self) -> None:
        if self._drop_stale_pending():
            return
        self._settle.stop()
        pending, self._pending = self._pending, None
        self._pending_project = None
        if pending is None:
            return
        owner, keys, fields = pending
        self._set_notes_fields(owner, keys, fields)

    def _reset_note(self) -> None:
        self._flush_sliders()
        clip = self._target_clip(self.selected_clip_id)
        keys = [k for k in self.selection() if clip is not None and k in clip.note_edits]
        if not keys:
            return
        self.studio.session.begin("reset note")
        for key in keys:
            del clip.note_edits[key]
        self.studio.session.commit("reset note")
        self._after_edit(clip.id)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _clear_items(self) -> None:
        for item in (self._reference_items + self._note_items + self._ghost_items
                     + self._sibilant_items + self._drag_items):
            self.plot.removeItem(item)
        for bucket in (self._reference_items, self._note_items, self._ghost_items,
                       self._sibilant_items, self._drag_items):
            bucket.clear()
        self._items_by_key.clear()
        self._hidden_items = []
        if hasattr(self, "_readout"):
            self._readout.setVisible(False)
        self._original.setData([], [])
        self._corrected.setData([], [])

    def _drag_offsets(self, base_time: float) -> tuple[float, float]:
        """How far a note being dragged is shown moved: (semitones, seconds)."""
        seconds = base_time + self._drag_seconds if self._drag_time_live else base_time
        return self._drag_semitones, seconds

    def _style_ghost(self, item, ghost, edit, chosen: bool | None = None) -> None:
        if chosen is None:
            chosen = ghost.key == self.selected_key and ghost.clip_id == self.selected_clip_id
        tint = QColor(ghost.colour)
        tint.setAlpha(25 if (edit and edit.mute) else (120 if chosen else 55))
        item.setBrush(pg.mkBrush(tint))
        item.setPen(_pen(theme.ACCENT if chosen else ghost.colour, 2 if chosen else 1,
                         Qt.PenStyle.DashLine if (edit and edit.mute) else Qt.PenStyle.SolidLine))

    def _is_selected(self, key: str) -> bool:
        return self._owner() == self.clip_id and (key == self.selected_key or key in self.selected_keys)

    def _style_note(self, item, key: str, edit) -> None:
        chosen = self._is_selected(key)
        deleted = bool(edit and edit.mute)
        if deleted:
            item.setBrush(pg.mkBrush(None))
        else:
            colour = QColor(BLOB_SELECTED if chosen else BLOB)
            colour.setAlpha(170 if chosen else 120)
            item.setBrush(pg.mkBrush(colour))
        edge = BLOB_SELECTED if chosen else (theme.TEXT_FAINT if deleted else BLOB)
        item.setPen(_pen(edge, 2 if chosen else 1,
                         Qt.PenStyle.DashLine if deleted else Qt.PenStyle.SolidLine,
                         alpha=255 if (chosen or deleted) else 200))

    def _restyle(self, pairs) -> None:
        project = self.studio.project
        for clip_id, key in pairs:
            held = self._items_by_key.get((clip_id, key))
            if held is None:
                continue
            item, ghost = held
            owner = project.clip_by_id(clip_id)
            edit = owner.note_edits.get(key) if owner else None
            if ghost is not None:
                self._style_ghost(item, ghost, edit)
            else:
                self._style_note(item, key, edit)

    def _restyle_selection(self, was: tuple[str, str]) -> None:
        self._restyle({was} | self._selected_pairs())

    def _note_span(self, note, edit) -> tuple[float, float]:
        """Where a note is now, in clip seconds: slid by ``time``, its end moved by ``length``."""
        moved = edit.time if edit else 0.0
        longer = getattr(edit, "length", 0.0) if edit else 0.0
        return note.start + moved, note.end + moved + longer

    def _warp_times(self, times: np.ndarray) -> np.ndarray:
        """The curve's time axis with every slid or stretched note carried along, for drawing."""
        clip = self.clip
        out = np.asarray(times, dtype=float).copy()
        if clip is None or self.analysis is None:
            return out
        for note in self.analysis.notes:
            edit = clip.note_edits.get(co.note_key_for(self.analysis, note))
            if edit is None or not edit.moves_time():
                continue
            lo = int(np.searchsorted(times, note.start))
            hi = int(np.searchsorted(times, note.end))
            if hi <= lo:
                continue
            start, end = self._note_span(note, edit)
            scale = (end - start) / max(1e-6, note.end - note.start)
            out[lo:hi] = start + (times[lo:hi] - note.start) * scale
        return out

    def _redraw(self) -> None:
        """Rebuild every plot item from the model (never on a drag frame)."""
        clip = self.clip
        if clip is None or self.analysis is None or self.correction is None:
            return
        self._clear_items()

        times = self.correction.times
        original = self.correction.original_midi.copy()
        corrected = self.correction.corrected_midi.copy()
        voiced = self.analysis.f0.voiced
        original[~voiced] = np.nan
        corrected[~voiced] = np.nan
        # "As sung" only where the edit moved it, so it reads as a before, not a second line.
        moved = np.abs(np.nan_to_num(corrected - original, nan=0.0)) > 0.05
        moved = np.convolve(moved.astype(float), np.ones(5), mode="same") > 0
        original[~moved] = np.nan
        self._curve_corrected = corrected
        self._display_x = self._warp_times(times)

        spans = list(getattr(self.analysis, "sibilants", []) or [])
        if spans:
            band = HatchBands(spans)
            band.setZValue(-30)
            self.plot.addItem(band)
            self._sibilant_items.append(band)

        project = self.studio.project
        for ghost in self.ghosts:
            owner = project.clip_by_id(ghost.clip_id)
            edit = owner.note_edits.get(ghost.key) if owner else None
            midi = ghost.midi + (edit.pitch if edit else 0.0)
            moved_t = edit.time if edit else 0.0
            start, end = ghost.start + moved_t, ghost.end + moved_t
            item = pg.QtWidgets.QGraphicsRectItem(start, midi - 0.22, max(0.02, end - start), 0.44)
            self._style_ghost(item, ghost, edit)
            item.setZValue(-20)
            item.setData(0, ghost.key)
            item.setData(1, (start, end, midi - 0.22, midi + 0.22))
            item.setData(2, ghost.clip_id)
            self.plot.addItem(item)
            self._ghost_items.append(item)
            self._items_by_key[(ghost.clip_id, ghost.key)] = (item, ghost)

        # The target: the written note's whole row, outlined -- "put the note in the box".
        for ref in self.reference:
            rect = pg.QtWidgets.QGraphicsRectItem(ref.start, ref.midi - 0.5, max(0.02, ref.end - ref.start), 1.0)
            fill = QColor(TARGET)
            fill.setAlpha(18)
            rect.setBrush(pg.mkBrush(fill))
            rect.setPen(_pen(TARGET, 1.4, alpha=200))
            rect.setZValue(-10)
            rect.setData(3, ("target", ref.midi))
            self.plot.addItem(rect)
            self._reference_items.append(rect)

        for note in self.analysis.notes:
            key = co.note_key_for(self.analysis, note)
            edit = clip.note_edits.get(key)
            shown = note.midi + (edit.pitch if edit else 0.0)
            start, end = self._note_span(note, edit)
            item = self._note_shape(note, shown, start - note.start, end - start - (note.end - note.start))
            self._style_note(item, key, edit)
            item.setZValue(0)
            item.setData(0, key)
            item.setData(1, (start, end, shown - 0.45, shown + 0.45))
            self.plot.addItem(item)
            self._note_items.append(item)
            self._items_by_key[(self.clip_id, key)] = (item, None)
            text = self._change_text(edit)
            if text:
                label = pg.TextItem(text, color=theme.WARN, anchor=(0, 1))
                label.setPos(start, shown + 0.55)
                label.setZValue(12)
                self.plot.addItem(label)
                self._note_items.append(label)

        self._original.setData(self._display_x, original, connect="finite")

        finite = corrected[np.isfinite(corrected)]
        if not finite.size:
            finite = self.correction.original_midi[np.isfinite(self.correction.original_midi)]
        if finite.size:
            if not self._drag_key:
                self._set_scroll_limits(times, finite)
            if not self._framed:
                # A take opened afresh is framed on its own notes; the range shared
                # with Notes is followed from then on (on a tab switch, say).
                self._frame_view(times, finite)
                self._framed = True
                self._pending_view = None
        self._redraw_drag()
        self._update_status()
        self.keys.update()

    # -- what a drag moves ------------------------------------------------------
    def _redraw_drag(self) -> None:
        for item in self._drag_items:
            self.plot.removeItem(item)
        self._drag_items.clear()
        for item in self._hidden_items:
            item.setVisible(True)
        self._hidden_items = []
        if self.correction is None or self._curve_corrected is None:
            return
        corrected = self._curve_corrected
        self._drag_preview = None
        if self._drag_key and self._drag_mode in ("", "move", "slide", "stretch_start", "stretch_end"):
            owner = self._drag_clip_id or self.clip_id
            if owner == self.clip_id and self._drag_mode in ("", "move") and abs(self._drag_semitones) > 1e-9:
                self._drag_preview = self._preview_pitch()
            for key in self._drag_keys or [self._drag_key]:
                held = self._items_by_key.get((owner, key))
                if held is None:
                    continue
                item, ghost = held
                item.setVisible(False)
                self._hidden_items.append(item)
                if ghost is not None:
                    self._draw_dragged_ghost(ghost)
                else:
                    corrected = self._draw_dragged_note(key, corrected)
        x = self._display_x if self._display_x is not None else self.correction.times
        self._corrected.setData(x, corrected, connect="finite")
        self._place_readout()

    def _drag_geometry(self, edit) -> tuple[float, float, float]:
        """(pitch offset, time, length) a dragged note is shown at."""
        base_pitch = edit.pitch if edit else 0.0
        base_time = edit.time if edit else 0.0
        base_len = getattr(edit, "length", 0.0) if edit else 0.0
        if self._drag_mode in ("", "move"):
            semis, moved = self._drag_offsets(base_time)
            return base_pitch + semis, moved, base_len
        if self._drag_mode == "slide":
            return base_pitch, base_time + self._drag_seconds, base_len
        if self._drag_mode == "stretch_end":
            return base_pitch, base_time, base_len + self._drag_length
        if self._drag_mode == "stretch_start":
            return base_pitch, base_time + self._drag_seconds, base_len - self._drag_seconds
        return base_pitch, base_time, base_len

    def _draw_dragged_note(self, key: str, corrected):
        clip = self.clip
        note = self._detected(key)
        if clip is None or note is None:
            return corrected
        edit = clip.note_edits.get(key)
        start0, end0 = self._note_span(note, edit)
        pitch, moved, longer = self._drag_geometry(edit)
        self._add_outline(start0, end0, note.midi + (edit.pitch if edit else 0.0), 5)
        self._add_drag_curve(note, pitch - (edit.pitch if edit else 0.0), moved, longer, edit)
        item = self._note_shape(note, note.midi + pitch, moved, longer)
        fill = QColor(BLOB_SELECTED)
        fill.setAlpha(0 if (edit and edit.mute) else 110)
        item.setBrush(pg.mkBrush(fill))
        item.setPen(_pen(BLOB_SELECTED, 2, Qt.PenStyle.DashLine if (edit and edit.mute) else Qt.PenStyle.SolidLine))
        item.setZValue(10)
        self.plot.addItem(item)
        self._drag_items.append(item)
        semis = pitch - (edit.pitch if edit else 0.0)
        text = self._change_text(edit, semis, moved) if self._drag_mode in ("", "move") else (
            f"{(note.end - note.start + longer) / max(1e-6, note.end - note.start) * 100:.0f}% long"
            if self._drag_mode.startswith("stretch") else f"{moved * 1000:+.0f} ms")
        if text:
            label = pg.TextItem(text, color=theme.ACCENT, anchor=(0, 1))
            label.setPos(note.start + moved, note.midi + pitch + 0.55)
            label.setZValue(12)
            self.plot.addItem(label)
            self._drag_items.append(label)
        times = self.correction.times
        lo = int(np.searchsorted(times, note.start))
        hi = int(np.searchsorted(times, note.end))
        blanked = corrected.copy()
        blanked[lo:hi] = np.nan
        return blanked

    def _draw_dragged_ghost(self, ghost) -> None:
        owner = self.studio.project.clip_by_id(ghost.clip_id)
        edit = owner.note_edits.get(ghost.key) if owner else None
        base_pitch = edit.pitch if edit else 0.0
        base_time = edit.time if edit else 0.0
        self._add_outline(ghost.start + base_time, ghost.end + base_time, ghost.midi + base_pitch, -19)
        semis, moved = self._drag_offsets(base_time)
        if self._drag_mode not in ("", "move"):
            semis = 0.0
        midi = ghost.midi + base_pitch + semis
        start, end = ghost.start + moved, ghost.end + moved
        item = pg.QtWidgets.QGraphicsRectItem(start, midi - 0.22, max(0.02, end - start), 0.44)
        self._style_ghost(item, ghost, edit, chosen=True)
        item.setZValue(-20)
        self.plot.addItem(item)
        self._drag_items.append(item)

    def _change_text(self, edit, semis=None, seconds=None) -> str:
        """The label beside a note: where it is going, or where it has been put."""
        pitch = semis if semis is not None else (edit.pitch if edit else 0.0)
        if semis is not None and edit is not None:
            pitch += edit.pitch
        moved = seconds if seconds is not None else (edit.time if edit else 0.0)
        bits = []
        if abs(pitch) > 1e-6:
            whole = abs(pitch - round(pitch)) < 1e-6
            bits.append(f"{pitch:+.0f} st" if whole else f"{pitch * 100:+.0f} ct")
        if abs(moved) > 5e-4:
            bits.append(f"{moved * 1000:+.0f} ms")
        longer = getattr(edit, "length", 0.0) if edit is not None else 0.0
        if semis is None and abs(longer) > 5e-4:
            bits.append(f"{longer * 1000:+.0f} ms long")
        if edit is not None and edit.mute and semis is None:
            bits.append("cut")
        return " · ".join(bits)

    def _add_outline(self, start: float, end: float, midi: float, z: float) -> None:
        box = pg.QtWidgets.QGraphicsRectItem(start, midi - 0.45, max(0.02, end - start), 0.9)
        box.setBrush(pg.mkBrush(None))
        box.setPen(_pen(theme.TEXT_DIM, 1, Qt.PenStyle.DashLine))
        box.setZValue(z)
        self.plot.addItem(box)
        self._drag_items.append(box)

    def _preview_pitch(self):
        """The pitch the dragged notes will be heard at if dropped here: the render's own curve with
        the move in it. Adding the move to the line as it is now was wrong with auto-tune on -- a note
        sung 2 st flat sits on its target, and dragged up 2 the line showed 2 st sharp of the box
        while the blob sat in it; the drop then lands where the render puts it (round(sung + move))."""
        clip = self.clip
        if clip is None or self.analysis is None:
            return None
        import copy

        edits = dict(clip.note_edits)
        for key in self._drag_keys or [self._drag_key]:
            moved = copy.copy(edits[key]) if key in edits else NoteEdit()
            moved.pitch = float(moved.pitch) + float(self._drag_semitones)
            edits[key] = moved
        try:
            return co.build_ratio_curve(self.analysis, self._settings(clip), self.reference, edits).corrected_midi
        except Exception:  # noqa: BLE001 - a preview is never worth an error
            return None

    def _add_drag_curve(self, note, semis: float, moved: float, longer: float = 0.0, edit=None) -> None:
        times = self.correction.times
        lo = int(np.searchsorted(times, note.start))
        hi = int(np.searchsorted(times, note.end))
        if hi - lo < 2:
            return
        preview = getattr(self, "_drag_preview", None)
        if preview is not None and len(preview) == len(times):
            ys = np.asarray(preview[lo:hi], dtype=float).copy()
        else:
            ys = self.correction.corrected_midi[lo:hi].astype(float) + semis
        ys[~self.analysis.f0.voiced[lo:hi]] = np.nan
        scale = (note.end - note.start + longer) / max(1e-6, note.end - note.start)
        xs = note.start + moved + (times[lo:hi] - note.start) * scale
        curve = pg.PlotDataItem(xs, ys, pen=_pen(HEARD, 1.6), connect="finite")
        curve.setZValue(11)
        self.plot.addItem(curve)
        self._drag_items.append(curve)

    def _update_status(self) -> None:
        if self.view_mode == "beats":
            self.status.setText("")
            return
        if self.analysis is None or self.correction is None:
            return
        clip = self.clip
        deleted = sum(1 for e in clip.note_edits.values() if e.mute) if clip else 0
        bits = [f"{len(self.analysis.notes)} notes"]
        moved = getattr(self.correction, "moved_notes", 0)
        if moved:
            bits.append(f"{moved} moved")
        if deleted:
            bits.append(f"{deleted} cut")
        picked = len(self.selection())
        if picked > 1:
            bits.append(f"{picked} selected")
        self.status.setText(" · ".join(bits) + " · " + HINTS.get(self.tool, HINT))

    def _view_bounds(self, times, finite) -> tuple[float, float, float, float]:
        if times is not None and len(times):
            x0, x1 = float(times[0]), float(times[-1])
        else:
            x0 = 0.0
            x1 = max(1.0, float(getattr(self.analysis, "duration", 1.0)))
        return x0, x1, float(np.min(finite)), float(np.max(finite))

    def _set_scroll_limits(self, times, finite) -> None:
        x0, x1, y0, y1 = self._view_bounds(times, finite)
        self.plot.setLimits(
            xMin=x0 - VIEW_MARGIN_SECONDS, xMax=x1 + VIEW_MARGIN_SECONDS,
            yMin=y0 - VIEW_MARGIN_SEMITONES, yMax=y1 + VIEW_MARGIN_SEMITONES,
            minXRange=MIN_SPAN_SECONDS, minYRange=MIN_SPAN_SEMITONES,
            maxXRange=(x1 - x0) + 2 * VIEW_MARGIN_SECONDS,
            maxYRange=(y1 - y0) + 2 * VIEW_MARGIN_SEMITONES,
        )

    def _note_range(self, finite=None) -> tuple[float, float] | None:
        """The lowest and highest pitch actually sung (as edited): the take's notes, not the raw
        curve, whose breaths and octave slips reach far past them. Falls back to the curve's 5th
        to 95th percentile when the take has no notes."""
        analysis = self.analysis
        clip = self.clip
        pitches = []
        if analysis is not None and clip is not None:
            for note in getattr(analysis, "notes", []) or []:
                midi = float(getattr(note, "midi", float("nan")))
                if not np.isfinite(midi):
                    continue
                edit = clip.note_edits.get(co.note_key_for(analysis, note))
                pitches.append(midi + (edit.pitch if edit else 0.0))
        if pitches:
            return float(min(pitches)), float(max(pitches))
        if finite is not None and len(finite):
            return float(np.percentile(finite, 5)), float(np.percentile(finite, 95))
        return None

    def _frame_pitch(self, finite=None) -> None:
        """Frame the y axis on the notes sung: all of them, padded, and never less than an octave."""
        span = self._note_range(finite)
        if span is None:
            return
        lo, hi = span[0] - FRAME_PAD_SEMITONES, span[1] + FRAME_PAD_SEMITONES
        if hi - lo < MIN_SPAN_SEMITONES:
            centre = (lo + hi) / 2.0
            lo, hi = centre - MIN_SPAN_SEMITONES / 2.0, centre + MIN_SPAN_SEMITONES / 2.0
        self.plot.setYRange(lo, hi, padding=0.0)

    def _frame_view(self, times=None, finite=None) -> None:
        if finite is None:
            if self.correction is None:
                return
            times = self.correction.times
            corrected = self.correction.corrected_midi
            finite = corrected[np.isfinite(corrected)]
        if finite is None or not len(finite):
            return
        x0, x1, _y0, _y1 = self._view_bounds(times, finite)
        self.plot.setXRange(x0, x1, padding=0.02)
        self._frame_pitch(finite)
        if self._timeline_px_per_beat:
            self.follow_timeline_zoom(self._timeline_px_per_beat)

    # -- the timeline's zoom ---------------------------------------------------------
    #: The arrangement's horizontal zoom (pixels per beat), once it has been zoomed; 0 = never.
    _timeline_px_per_beat = 0.0
    _timeline_pending = False

    def follow_timeline_zoom(self, px_per_beat: float) -> None:
        """Zoom in time to the timeline's scale, so a second is as wide here as up there.

        Keeps the middle of what is on screen (or the playhead, when it is in the take and on
        screen) where it is; the pitch range is left alone."""
        self._timeline_px_per_beat = float(px_per_beat or 0.0)
        if not self._timeline_px_per_beat or self.analysis is None or self.view_mode == "beats":
            return
        box = self.plot.plotItem.vb
        width = float(box.width())
        if not self.isVisible() or width < 20:
            self._timeline_pending = True            # applied when the tab is next shown, at its real width
            return
        self._timeline_pending = False
        clip = self.clip
        tm = self.studio.project.score.tempo_map
        beat = float(clip.start_beat) if clip is not None else 0.0
        seconds_per_beat = max(1e-6, tm.beat_to_time(beat + 1.0) - tm.beat_to_time(beat))
        span = width / (self._timeline_px_per_beat / seconds_per_beat)
        (x0, x1), _y = box.viewRange()
        centre = (x0 + x1) / 2.0
        head = float(self._playhead.value()) if hasattr(self._playhead, "value") else None
        if head is not None and x0 <= head <= x1:
            # Zoom about the playhead, holding it at the same place on screen.
            frac = (head - x0) / max(1e-9, x1 - x0)
            self.plot.setXRange(head - frac * span, head + (1.0 - frac) * span, padding=0.0)
        else:
            self.plot.setXRange(centre - span / 2.0, centre + span / 2.0, padding=0.0)

    def fit(self) -> None:
        if self.view_mode == "beats":
            self.beats.fit()
            return
        self._frame_view()
        self._framed = True

    def _refresh_curves(self) -> None:
        clip = self.clip
        if clip is None or self.analysis is None:
            return
        self.reference = self.studio.renderer.reference_notes(clip)
        self.correction = co.build_ratio_curve(self.analysis, self._settings(clip), self.reference,
                                                 clip.note_edits)
        self._redraw()

    def refresh_reference(self) -> None:
        self._refresh_curves()

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------
    def _view_point(self, pos):
        scene = self.plot.mapToScene(pos)
        return self.plot.plotItem.vb.mapSceneToView(scene)

    def _note_shape(self, note, midi: float, moved: float, longer: float = 0.0):
        """A note drawn as its own loudness, so the word can be found at a glance."""
        analysis = self.analysis
        level = np.asarray(getattr(analysis, "level", np.zeros(0)), dtype=float)
        times = analysis.f0.times if analysis is not None else np.zeros(0)
        lo = int(np.searchsorted(times, note.start))
        hi = int(np.searchsorted(times, note.end))
        duration = max(1e-6, note.end - note.start)
        if level.size < hi or hi - lo < 3:
            return pg.QtWidgets.QGraphicsRectItem(note.start + moved, midi - 0.45,
                                                  max(0.02, duration + longer), 0.9)
        # Against the take's loud end (95th percentile), not its single loudest
        # frame: one shout made every other note a hairline.
        peak = self._loud_level()
        loudness = level[lo:hi] / peak if peak > 1e-9 else np.zeros(hi - lo)
        half = 0.16 + 0.30 * np.clip(loudness, 0.0, 1.0)
        scale = (duration + longer) / duration
        xs = note.start + moved + (np.asarray(times[lo:hi], dtype=float) - note.start) * scale
        path = QPainterPath()
        path.moveTo(float(xs[0]), float(midi + half[0]))
        for x, h in zip(xs[1:], half[1:]):
            path.lineTo(float(x), float(midi + h))
        for x, h in zip(xs[::-1], half[::-1]):
            path.lineTo(float(x), float(midi - h))
        path.closeSubpath()
        return pg.QtWidgets.QGraphicsPathItem(path)

    def _loud_level(self) -> float:
        analysis = self.analysis
        cached = getattr(self, "_loud_cache", None)
        if cached is not None and cached[0] is analysis:
            return cached[1]
        level = np.asarray(getattr(analysis, "level", np.zeros(0)), dtype=float)
        loud = float(np.percentile(level, 95)) if level.size else 0.0
        self._loud_cache = (analysis, loud)
        return loud

    def _grab_tolerance(self) -> tuple[float, float]:
        try:
            px, py = self.plot.plotItem.vb.viewPixelSize()
        except Exception:  # noqa: BLE001 - an unlaid-out view has no pixel size
            return 0.0, 0.0
        px, py = abs(float(px)), abs(float(py))
        if not (np.isfinite(px) and np.isfinite(py)):
            return 0.0, 0.0
        return min(px * GRAB_PX, 0.05), min(py * GRAB_PX, 0.3)

    def _pick(self, items, point):
        best, best_area = None, 1e18
        x, y = float(point.x()), float(point.y())
        tx, ty = self._grab_tolerance()
        for item in items:
            bounds = item.data(1)
            if not bounds:
                continue
            left, right, bottom, top = bounds
            if left - tx <= x <= right + tx and bottom - ty <= y <= top + ty:
                area = max(1e-9, (right - left) * (top - bottom))
                if area < best_area:
                    best, best_area = item, area
        return best

    def _note_at(self, point) -> tuple[str, str]:
        item = self._pick(self._note_items, point)
        if item is not None:
            return self.clip_id, item.data(0) or ""
        item = self._pick(self._ghost_items, point)
        if item is not None:
            return item.data(2) or "", item.data(0) or ""
        return "", ""

    def _note_key_at(self, point) -> str:
        return self._note_at(point)[1]

    def _edge_at(self, key: str, point) -> str:
        """"start", "end" or "" -- is the point on one of a note's edges (Time tool)?"""
        held = self._items_by_key.get((self.clip_id, key))
        if held is None:
            return ""
        left, right, _b, _t = held[0].data(1)
        try:
            px = abs(float(self.plot.plotItem.vb.viewPixelSize()[0]))
        except Exception:  # noqa: BLE001
            return ""
        reach = min(EDGE_PX * px, (right - left) / 3.0)
        x = float(point.x())
        if abs(x - right) <= reach:
            return "end"
        if abs(x - left) <= reach:
            return "start"
        return ""

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt naming
        if watched is not self.plot.viewport():
            return super().eventFilter(watched, event)
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress:
            return self._on_press(event)
        if kind == QEvent.Type.MouseMove:
            return self._on_move(event)
        if kind == QEvent.Type.MouseButtonRelease:
            return self._on_release(event)
        if kind == QEvent.Type.MouseButtonDblClick:
            return self._on_double_click(event)
        if kind == QEvent.Type.Wheel:
            return self._on_wheel(event)
        if kind == QEvent.Type.Leave and self._hover_key:
            self._hover_key = ""
            self._place_readout()
        return super().eventFilter(watched, event)

    def _on_wheel(self, event) -> bool:
        """Plain wheel scrolls in time, Shift in pitch, Ctrl+wheel zooms."""
        steps = event.angleDelta().y() / 120.0
        if not steps:
            return False
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return False
        box = self.plot.plotItem.vb
        (x0, x1), (y0, y1) = box.viewRange()
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            shift = steps * (y1 - y0) * 0.15
            box.setYRange(y0 + shift, y1 + shift, padding=0)
        else:
            shift = -steps * (x1 - x0) * 0.15
            box.setXRange(x0 + shift, x1 + shift, padding=0)
        event.accept()
        return True

    def _clear_drag(self) -> None:
        self._drag_key = ""
        self._drag_keys: list[str] = []
        self._drag_clip_id = ""
        self._drag_mode = ""
        self._drag_press = None
        self._drag_origin_midi = 0.0
        self._drag_origin_seconds = 0.0
        self._drag_base_offset = 0.0
        self._drag_base_time = 0.0
        self._drag_semitones = 0
        self._drag_seconds = 0.0
        self._drag_length = 0.0
        self._drag_live = False
        self._drag_time_live = False
        self._marquee_from = None

    def _on_press(self, event) -> bool:
        if self.analysis is None:
            return False
        self.setFocus()
        self._flush_sliders()
        point = self._view_point(event.position().toPoint())
        owner_id, key = self._note_at(point)
        mods = _modifiers(event)

        if event.button() == Qt.MouseButton.RightButton:
            if key:
                if not self._is_selected(key) or owner_id != self.clip_id:
                    self._select(owner_id, [key] if owner_id == self.clip_id else [], key)
                self.cut_selected() if owner_id == self.clip_id else self._toggle_delete(owner_id, key)
            return True
        if event.button() != Qt.MouseButton.LeftButton:
            return False

        if key and self.tool == "split" and owner_id == self.clip_id:
            self._split_at(float(point.x()))
            return True

        if key:
            additive = bool(mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier))
            if owner_id == self.clip_id:
                current = set(self.selection()) if self._owner() == self.clip_id else set()
                if additive:
                    keys = current ^ {key} if key in current else current | {key}
                    self._select(self.clip_id, keys, key if key in keys else (sorted(keys)[0] if keys else ""))
                    if key not in keys:
                        return True
                elif key not in current:
                    self._select(self.clip_id, [key], key)
                else:
                    self.selected_key = key
                    self._sync_panel()
            else:
                self._select(owner_id, [], key)
            clip = self._target_clip(owner_id)
            held = clip.note_edits.get(key) if clip else None
            keys = self.selection() if owner_id == self.clip_id else [key]
            self._clear_drag()
            self._drag_key = key
            self._drag_keys = keys
            self._drag_clip_id = owner_id
            self._drag_press = event.position().toPoint()
            self._drag_origin_midi = float(point.y())
            self._drag_origin_seconds = float(point.x())
            self._drag_base_offset = float(held.pitch if held else 0.0)
            self._drag_base_time = float(held.time if held else 0.0)
            if self.tool == "time" and owner_id == self.clip_id:
                edge = self._edge_at(key, point)
                self._drag_mode = f"stretch_{edge}" if edge else "slide"
                if edge:
                    self._drag_keys = [key]          # one note is stretched at a time
            else:
                self._drag_mode = "move"
            self._audition_note(owner_id, key, 0)
            self._redraw_drag()
            return True

        # Empty space: the playhead goes there; a drag from here selects a box of notes.
        if not (mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)):
            self._select(self.clip_id, [], "")
        self._clear_drag()
        self._drag_press = event.position().toPoint()
        self._marquee_from = QPointF(point.x(), point.y())
        self._scrubbing = True
        self._seek_to(float(point.x()))
        return True

    def _on_move(self, event) -> bool:
        if not (QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
            self._hover(event)
            return False
        point = self._view_point(event.position().toPoint())

        if self._marquee_from is not None:
            travel = event.position().toPoint() - self._drag_press
            if self._scrubbing and travel.manhattanLength() >= DRAG_START_PX:
                self._scrubbing = False
                self.studio.playback.scrub_end(self)
                self._drag_mode = "marquee"
            if self._drag_mode == "marquee":
                a = self._marquee_from
                self._marquee.setRect(QRectF(QPointF(min(a.x(), point.x()), min(a.y(), point.y())),
                                             QPointF(max(a.x(), point.x()), max(a.y(), point.y()))))
                self._marquee.setVisible(True)
                return True
            if self._scrubbing:
                self._seek_to(float(point.x()), scrub=True)
            return True
        if self._scrubbing:
            self._seek_to(float(point.x()), scrub=True)
            return True
        if not self._drag_key:
            return False

        travel = event.position().toPoint() - self._drag_press
        if not self._drag_live:
            if travel.manhattanLength() < DRAG_START_PX:
                return True
            self._drag_live = True
        changed = False
        dx = float(point.x()) - self._drag_origin_seconds
        if self._drag_mode == "move":
            if abs(travel.x()) >= TIME_DEADZONE_PX:
                self._drag_time_live = True
            raw = float(point.y()) - self._drag_origin_midi
            fine = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)
            delta = round(raw / FINE_STEP) * FINE_STEP if fine else int(round(raw))
            if abs(delta - self._drag_semitones) > 1e-9:
                self._drag_semitones = delta
                self._audition_note(self._drag_clip_id, self._drag_key, delta)
                changed = True
            if self._drag_time_live:
                seconds = max(-MAX_SLIDE - self._drag_base_time, min(MAX_SLIDE - self._drag_base_time, dx))
                if abs(seconds - self._drag_seconds) > 0.001:
                    self._drag_seconds = seconds
                    changed = True
        else:
            note = self._detected(self._drag_key)
            edit = self.clip.note_edits.get(self._drag_key) if self.clip else None
            if note is not None:
                dur = note.end - note.start
                base_len = getattr(edit, "length", 0.0) if edit else 0.0
                base_time = edit.time if edit else 0.0
                lo_len, hi_len = dur / MAX_STRETCH - dur, dur * (MAX_STRETCH - 1.0)
                if self._drag_mode == "slide":
                    self._drag_time_live = True
                    seconds = max(-MAX_SLIDE - base_time, min(MAX_SLIDE - base_time, dx))
                    changed = abs(seconds - self._drag_seconds) > 0.001
                    self._drag_seconds = seconds
                elif self._drag_mode == "stretch_end":
                    length = max(lo_len - base_len, min(hi_len - base_len, dx))
                    changed = abs(length - self._drag_length) > 0.001
                    self._drag_length = length
                elif self._drag_mode == "stretch_start":
                    # The start moves, the end stays: time and length change together.
                    d = max(base_len - hi_len, min(base_len - lo_len, dx))
                    d = max(-MAX_SLIDE - base_time, min(MAX_SLIDE - base_time, d))
                    changed = abs(d - self._drag_seconds) > 0.001
                    self._drag_seconds = d
                    self._drag_time_live = True
        if changed:
            self._redraw_drag()
        return True

    def _on_release(self, event) -> bool:
        if self._marquee_from is not None:
            was_marquee = self._drag_mode == "marquee"
            if self._scrubbing:
                self._scrubbing = False
                self.studio.playback.scrub_end(self)
            if was_marquee:
                rect = self._marquee.rect()
                self._marquee.setVisible(False)
                keep = set(self.selection()) if (_modifiers(event) & (
                    Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier)) else set()
                for item in self._note_items:
                    bounds = item.data(1)
                    if not bounds:
                        continue
                    left, right, bottom, top = bounds
                    if right >= rect.left() and left <= rect.right() and top >= rect.top() and bottom <= rect.bottom():
                        keep.add(item.data(0))
                order = self.selection() if keep else []
                self._select(self.clip_id, keep, order[0] if order else (sorted(keep)[0] if keep else ""))
            self._clear_drag()
            self._update_status()
            return True
        if self._scrubbing:
            self._scrubbing = False
            self.studio.playback.scrub_end(self)
            return True
        if not self._drag_key:
            return False
        mode, keys, owner_id = self._drag_mode, list(self._drag_keys), self._drag_clip_id
        semis = self._drag_semitones
        seconds = self._drag_seconds if self._drag_time_live else 0.0
        length = self._drag_length
        self._clear_drag()
        if mode == "move":
            if abs(semis) > 1e-9 or abs(seconds) > 0.002:
                self._move_notes(owner_id, keys, semitones=semis, seconds=seconds)
            else:
                self._redraw_drag()
        elif mode == "slide":
            if abs(seconds) > 0.002:
                self._move_notes(owner_id, keys, semitones=0.0, seconds=seconds)
            else:
                self._redraw_drag()
        elif mode in ("stretch_end", "stretch_start"):
            key = keys[0]
            clip = self.clip
            edit = clip.note_edits.get(key) if clip else None
            base_time = edit.time if edit else 0.0
            base_len = getattr(edit, "length", 0.0) if edit else 0.0
            if mode == "stretch_end" and abs(length) > 0.002:
                self._stretch_note(key, base_time, base_len + length)
            elif mode == "stretch_start" and abs(seconds) > 0.002:
                self._stretch_note(key, base_time + seconds, base_len - seconds)
            else:
                self._redraw_drag()
        self._sync_panel()
        return True

    def _on_double_click(self, event) -> bool:
        if self.analysis is None or event.button() != Qt.MouseButton.LeftButton:
            return False
        point = self._view_point(event.position().toPoint())
        self._split_at(float(point.x()))
        return True

    def _hover(self, event) -> None:
        """Name whatever is under the pointer, and show what a press would do there."""
        if self.analysis is None:
            return
        point = self._view_point(event.position().toPoint())
        owner_id, key = self._note_at(point)
        text = ""
        cursor = {"pitch": Qt.CursorShape.ArrowCursor, "time": Qt.CursorShape.SizeHorCursor,
                  "split": Qt.CursorShape.SplitHCursor}[self.tool]
        hovered = key if (key and owner_id == self.clip_id) else ""
        if hovered != self._hover_key:
            self._hover_key = hovered
            self._place_readout()
        if key and owner_id == self.clip_id:
            # Its name and cents are on the canvas under it (the readout), not in a tooltip.
            if self._detected(key) is not None:
                if self.tool == "pitch":
                    cursor = Qt.CursorShape.OpenHandCursor
                elif self.tool == "time" and self._edge_at(key, point):
                    cursor = Qt.CursorShape.SplitHCursor
        elif key:
            ghost = self._ghost_for(owner_id, key)
            text = f"Other part: {ghost.name} — click to edit its note" if ghost else ""
        else:
            for item in self._reference_items:
                r = item.rect()
                if r.left() <= point.x() <= r.right() and r.top() <= point.y() <= r.bottom():
                    text = f"Target: {note_name(r.center().y())}, the written note — put the note in this box"
                    break
            if not text and self._sibilant_items:
                if self._sibilant_items[0].span_at(float(point.x())) is not None:
                    text = "S / breath: no pitch here, so it is left alone"
        self.plot.viewport().setCursor(cursor)
        if text != self._hover_text:
            self._hover_text = text
            if text:
                QToolTip.showText(event.globalPosition().toPoint(), text, self.plot.viewport())
            else:
                QToolTip.hideText()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        key, mods = event.key(), event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        if key == Qt.Key.Key_Space:
            self._play_from_playhead()
        elif key == Qt.Key.Key_Escape:
            self.studio.stop()
        elif key == Qt.Key.Key_F and not ctrl:
            self.fit()
        elif self.view_mode != "notes":
            super().keyPressEvent(event)
            return
        elif key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3) and not ctrl:
            self.set_tool({Qt.Key.Key_1: "pitch", Qt.Key.Key_2: "time", Qt.Key.Key_3: "split"}[key])
        elif key == Qt.Key.Key_A and ctrl:
            self.select_all()
        elif key == Qt.Key.Key_J and ctrl:
            self.merge_selected()
        elif key == Qt.Key.Key_Q and not ctrl:
            self.quantize_time() if shift else self.quantize_pitch()
        elif self.selected_key and key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = 1.0 if key == Qt.Key.Key_Up else -1.0
            if shift:
                step *= 12.0
            elif alt:
                step *= 0.1
            self.transpose(step)
        elif self.selected_key and key in (Qt.Key.Key_M, Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._owner() == self.clip_id:
                self.cut_selected()
            else:
                self._toggle_delete(self._owner(), self.selected_key)
        elif self.selected_key and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = (0.05 if shift else 0.01) * (1 if key == Qt.Key.Key_Right else -1)
            self.nudge_time(step)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # ------------------------------------------------------------------
    # Sounding things
    # ------------------------------------------------------------------
    def _detected(self, key: str):
        if self.analysis is None:
            return None
        for note in self.analysis.notes:
            if co.note_key_for(self.analysis, note) == key:
                return note
        return None

    def _audition_note(self, clip_id: str, key: str, extra_semitones: float) -> None:
        if not self.listen.isChecked():
            return
        now = time.monotonic()
        if now - self._last_audition < AUDITION_INTERVAL:
            return
        self._last_audition = now
        clip_id = clip_id or self.clip_id
        if clip_id == self.clip_id:
            note = self._detected(key)
            if note is None:
                return
            start, end = note.start, note.end
        else:
            ghost = self._ghost_for(clip_id, key)
            if ghost is None:
                return
            start, end = ghost.start - ghost.shift, ghost.end - ghost.shift
        if self._target_clip(clip_id) is None:
            return
        self.studio.audition_clip_note(clip_id, start, end, semitones=float(extra_semitones), note_key=key)

    def _ghost_for(self, clip_id: str, key: str) -> Ghost | None:
        for ghost in self.ghosts:
            if ghost.clip_id == clip_id and ghost.key == key:
                return ghost
        return None

    def _seek_to(self, clip_seconds: float, scrub: bool = False) -> None:
        tm = self.studio.project.score.tempo_map
        song_seconds = max(0.0, self.clip_origin_seconds() + max(0.0, clip_seconds))
        beat = tm.time_to_beat(song_seconds)
        self.seekRequested.emit(beat)
        if scrub:
            self.studio.playback.scrub_to(beat, owner=self, listen=self.listen.isChecked())

    def _play_from_playhead(self) -> None:
        if self.studio.engine.state is not TransportState.STOPPED:
            self.studio.stop()
            return
        self.playRequested.emit(self.studio.position_beat)

    def set_playhead(self, song_beat: float) -> None:
        tm = self.studio.project.score.tempo_map
        seconds = tm.beat_to_time(song_beat) - self.clip_origin_seconds()
        self._playhead.setPos(seconds)
        if self.view_mode == "beats":
            self.beats.set_playhead(seconds)

    # ------------------------------------------------------------------
    # Edits
    # ------------------------------------------------------------------
    def _target_clip(self, clip_id: str = "") -> Clip | None:
        wanted = clip_id or self.clip_id
        return self.studio.project.clip_by_id(wanted) if wanted else None

    def _after_edit(self, clip_id: str) -> None:
        self.studio.invalidate_clip(clip_id)
        self.changed.emit()
        if clip_id == self.clip_id:
            self._refresh_curves()
        else:
            self._redraw()
        self._sync_panel()

    def _move_notes(self, clip_id: str, keys, *, semitones: float = 0.0, seconds: float = 0.0) -> None:
        """Move notes together, by the same amount: one undo step."""
        clip = self._target_clip(clip_id)
        if clip is None or not keys:
            return
        self.studio.session.begin("move notes" if len(keys) > 1 else "move note")
        for key in keys:
            edit = clip.note_edit(key)
            if abs(semitones) > 1e-9:
                pitch = edit.pitch + float(semitones)
                edit.pitch = 0.0 if abs(pitch) < 1e-6 else round(pitch, 4)
            if abs(seconds) > 1e-9:
                moved = max(-MAX_SLIDE, min(MAX_SLIDE, edit.time + float(seconds)))
                edit.time = 0.0 if abs(moved) < 5e-4 else round(moved, 4)
        clip.prune_note_edits()
        self.studio.session.commit("move note")
        self._after_edit(clip.id)

    def _move_note(self, clip_id: str, key: str, *, pitch: float | None = None,
                   seconds: float | None = None) -> None:
        """Put one note at an absolute pitch offset and time: one undo step."""
        clip = self._target_clip(clip_id)
        if clip is None:
            return
        self.studio.session.begin("move note")
        edit = clip.note_edit(key)
        if pitch is not None:
            edit.pitch = 0.0 if abs(pitch) < 1e-6 else float(pitch)
        if seconds is not None:
            seconds = max(-MAX_SLIDE, min(MAX_SLIDE, float(seconds)))
            edit.time = 0.0 if abs(seconds) < 5e-4 else round(seconds, 4)
        clip.prune_note_edits()
        self.studio.session.commit("move note")
        self._after_edit(clip.id)

    def _stretch_note(self, key: str, time_offset: float, length: float) -> None:
        clip = self.clip
        note = self._detected(key)
        if clip is None or note is None:
            return
        dur = note.end - note.start
        length = max(dur / MAX_STRETCH - dur, min(dur * (MAX_STRETCH - 1.0), float(length)))
        self.studio.session.begin("stretch note")
        edit = clip.note_edit(key)
        edit.time = 0.0 if abs(time_offset) < 5e-4 else round(max(-MAX_SLIDE, min(MAX_SLIDE, time_offset)), 4)
        edit.length = 0.0 if abs(length) < 5e-4 else round(length, 4)
        clip.prune_note_edits()
        self.studio.session.commit("stretch note")
        self._after_edit(clip.id)

    def transpose(self, semitones: float) -> None:
        """Move the selected notes up or down (arrow keys)."""
        keys = self.selection()
        if not keys:
            return
        self._move_notes(self._owner(), keys, semitones=semitones)
        self._last_audition = 0.0
        self._audition_note(self._owner(), self.selected_key, 0)

    def transpose_selection_or_all(self, semitones: float) -> None:
        """The side panel's Transpose buttons: the selected notes, or every note when none is."""
        if not self.selection():
            self.select_all()
        self.transpose(semitones)

    def nudge_time(self, seconds: float) -> None:
        keys = self.selection()
        if keys:
            self._move_notes(self._owner(), keys, seconds=seconds)

    def _set_offset(self, clip_id: str, key: str, offset: float) -> None:
        clip = self._target_clip(clip_id)
        if clip is None:
            return
        self.studio.session.begin("note offset")
        clip.note_edit(key).pitch = 0.0 if abs(offset) < 1e-6 else float(offset)
        clip.prune_note_edits()
        self.studio.session.commit("note offset")
        self._after_edit(clip.id)

    def _set_time_offset(self, clip_id: str, key: str, seconds: float) -> None:
        clip = self._target_clip(clip_id)
        if clip is None:
            return
        self.studio.session.begin("note timing")
        clip.note_edit(key).time = 0.0 if abs(seconds) < 5e-4 else round(float(seconds), 4)
        clip.prune_note_edits()
        self.studio.session.commit("note timing")
        self._after_edit(clip.id)

    # -- split and merge --------------------------------------------------------
    def _split_at(self, clip_seconds: float) -> bool:
        """Cut the note under ``clip_seconds`` in two; the new half keeps the note's edits."""
        clip = self.clip
        if clip is None or self.analysis is None:
            return False
        origin = float(getattr(self.analysis, "origin", 0.0))
        # The click is in displayed time: a note slid by the Time tool (or stretched) is drawn at
        # its edited span, so find it there and map the click back into the take's own time.
        from ..dsp.analysis import SEPARATION_TOLERANCE

        note = None
        too_near = False
        for n in self.analysis.notes:
            start, end = self._note_span(n, clip.note_edits.get(co.note_key_for(self.analysis, n)))
            if end > start and start <= clip_seconds <= end:
                raw = n.start + (clip_seconds - start) * (n.end - n.start) / (end - start)
                # The analyser only cuts this far inside a note (analysis.resegment): nearer the
                # edge, a split was stored and an undo step made, and the note stayed whole.
                if n.start + SEPARATION_TOLERANCE < raw < n.end - SEPARATION_TOLERANCE:
                    note, clip_seconds = n, raw
                    break
                too_near = True
        if note is None:
            if too_near:
                self.status.setText("Too near the note's start or end to split there: click further in "
                                    "(a very short note can't be split)")
            return False
        before = clip.note_edits.get(co.note_key_for(self.analysis, note))
        with self.studio.session.group("split note"):
            if not self.studio.split_note(clip.take_id, origin + clip_seconds):
                return False
            analysis = self.studio.renderer.analyse(clip)
            right = next((n for n in analysis.notes if n.start <= clip_seconds + 0.02 < n.end), None)
            if before is not None and right is not None:
                key = co.note_key_for(analysis, right)
                if key not in clip.note_edits:
                    import copy

                    copied = copy.deepcopy(before)
                    copied.length = 0.0
                    clip.note_edits[key] = copied
                    self.studio.invalidate_clip(clip.id)
        self._resegmented()
        return True

    def _boundaries(self, keys) -> list[float]:
        """Take times of the boundaries between consecutive notes that are both in ``keys``."""
        if self.analysis is None:
            return []
        origin = float(getattr(self.analysis, "origin", 0.0))
        notes = self.analysis.notes
        chosen = set(keys)
        return [origin + (a.end + b.start) / 2.0 for a, b in zip(notes, notes[1:])
                if co.note_key_for(self.analysis, a) in chosen and co.note_key_for(self.analysis, b) in chosen]

    def _previous_boundary(self) -> float | None:
        if self.analysis is None or not self.selected_key or self._owner() != self.clip_id:
            return None
        notes = self.analysis.notes
        origin = float(getattr(self.analysis, "origin", 0.0))
        for a, b in zip(notes, notes[1:]):
            if co.note_key_for(self.analysis, b) == self.selected_key:
                return origin + (a.end + b.start) / 2.0
        return None

    def _join(self, boundaries: list[float], label: str) -> bool:
        clip = self.clip
        if clip is None or not boundaries:
            return False
        done = 0
        with self.studio.session.group(label):
            for seconds in boundaries:
                done += bool(self.studio.join_notes(clip.take_id, seconds))
        if done:
            self._resegmented()
        return bool(done)

    def merge_selected(self) -> bool:
        """Ctrl+J: the selected notes become one (one selected note: it and the next)."""
        keys = self.selection()
        if self._owner() != self.clip_id or not keys or self.analysis is None:
            return False
        if len(keys) == 1:
            notes = self.analysis.notes
            order = [co.note_key_for(self.analysis, n) for n in notes]
            i = order.index(keys[0]) if keys[0] in order else -1
            if 0 <= i < len(order) - 1:
                keys = [keys[0], order[i + 1]]
        return self._join(self._boundaries(keys), "merge notes")

    def merge_with_previous(self) -> bool:
        boundary = self._previous_boundary()
        return self._join([boundary] if boundary is not None else [], "merge with previous")

    def _resegmented(self) -> None:
        clip = self.clip
        if clip is None:
            return
        self.selected_key = ""
        self.selected_clip_id = ""
        self.selected_keys = set()
        self._compute(self.studio.renderer.analyse(clip))
        self.changed.emit()

    # -- note settings -------------------------------------------------------------
    def _set_note_field(self, clip_id: str, key: str, field: str, value) -> None:
        self._set_note_fields(clip_id, key, {field: value})

    def _set_note_fields(self, clip_id: str, key: str, fields: dict) -> None:
        self._set_notes_fields(clip_id, (key,), fields)

    def _set_notes_fields(self, clip_id: str, keys, fields: dict) -> None:
        """Write some settings to several notes, as one undo step."""
        clip = self._target_clip(clip_id)
        keys = [k for k in keys if k]
        if clip is None or not keys or not fields:
            return
        label = "note " + ", ".join(sorted(fields))
        self.studio.session.begin(label)
        for key in keys:
            edit = clip.note_edit(key)
            for field, value in fields.items():
                setattr(edit, field, value)
        clip.prune_note_edits()
        self.studio.session.commit(label)
        self._after_edit(clip.id)

    def _toggle_delete(self, clip_id: str, key: str) -> None:
        """Cut a note -- silence it, with short fades -- or bring a cut one back."""
        clip = self._target_clip(clip_id)
        if clip is None or not key:
            return
        held = clip.note_edits.get(key)
        self._set_note_field(clip.id, key, "mute", not (held.mute if held else False))

    def cut_selected(self) -> None:
        """Delete: cut the selected notes (all back again if they were all cut)."""
        keys = self.selection()
        clip = self.clip
        if clip is None or not keys:
            return
        every = all(clip.note_edits.get(k) is not None and clip.note_edits[k].mute for k in keys)
        self._set_notes_fields(clip.id, keys, {"mute": not every})

    def _toggle_bypass(self, clip_id: str, key: str) -> None:
        clip = self._target_clip(clip_id)
        if clip is None:
            return
        self.studio.session.begin("note bypass")
        edit = clip.note_edit(key)
        edit.bypass = not edit.bypass
        clip.prune_note_edits()
        self.studio.session.commit("note bypass")
        self._after_edit(clip.id)

    # -- quantize ------------------------------------------------------------------
    def _keys_or_all(self) -> list[str]:
        keys = self.selection() if self._owner() == self.clip_id else []
        if not keys and self.analysis is not None:
            keys = [co.note_key_for(self.analysis, n) for n in self.analysis.notes]
        return keys

    def quantize_pitch(self) -> None:
        """Q: the selected notes (or all) right on their semitones -- pitch centre 100 %."""
        clip = self.clip
        keys = self._keys_or_all()
        if clip is None or not keys:
            return
        self._set_notes_fields(clip.id, keys, {"centre": 1.0})
        self.status.setText(f"Quantized the pitch of {len(keys)} note(s) to the nearest semitone")

    def quantize_time(self) -> None:
        """Shift+Q: slide the selected notes (or all) so each starts on the nearest grid line."""
        from ..dsp.quantize import grid_times

        clip = self.clip
        keys = set(self._keys_or_all())
        if clip is None or self.analysis is None or not keys:
            return
        tm = self.studio.project.score.tempo_map
        lines = grid_times(tm, clip.start_beat, float(self.analysis.duration) + 1.0,
                           int(getattr(clip.quantize, "grid_division", 8) or 8),
                           float(getattr(clip.quantize, "swing", 0.0) or 0.0))
        if not len(lines):
            return
        moves = {}
        for note in self.analysis.notes:
            key = co.note_key_for(self.analysis, note)
            if key not in keys:
                continue
            nearest = float(lines[int(np.argmin(np.abs(lines - note.start)))])
            shift = nearest - note.start
            if abs(shift) <= MAX_SLIDE:
                moves[key] = 0.0 if abs(shift) < 5e-4 else round(shift, 4)
        if not moves:
            return
        self.studio.session.begin("quantize timing")
        for key, shift in moves.items():
            clip.note_edit(key).time = shift
        clip.prune_note_edits()
        self.studio.session.commit("quantize timing")
        self._after_edit(clip.id)
        self.status.setText(f"Lined up {len(moves)} note(s) with the grid")

    # -- whole-take tools ----------------------------------------------------------
    def _level_out(self) -> None:
        clip = self._target_clip(self.selected_clip_id)
        if clip is None or self.analysis is None:
            return
        keys = self.selection() or None
        moved = self.studio.level_notes(clip.id, keys=keys)
        if moved:
            self._after_edit(clip.id)
            self.status.setText(f"Evened out {moved} notes")

    def _sync_clear_harmonies(self) -> None:
        """Offer the way out only on a take that has in-take harmonies (from before they were tracks)."""
        clip = self._target_clip(self.selected_clip_id)
        has = bool(clip is not None and any(e.harmonies for e in clip.note_edits.values()))
        self.clear_harmonies_action.setVisible(has)

    def _clear_harmonies(self) -> None:
        clip = self._target_clip(self.selected_clip_id)
        if clip is None:
            return
        keys = self.selection() or None
        removed = self.studio.clear_harmonies(clip.id, keys)
        if removed:
            self._after_edit(clip.id)
        self.status.setText(f"Removed the harmonies from {removed} note(s)" if removed
                            else "No harmonies to remove")

    def _de_ess(self) -> None:
        clip = self.clip
        if clip is None or self.analysis is None:
            return
        moved = self.studio.de_ess(clip.id)
        if moved:
            self._after_edit(clip.id)
        self.status.setText(f"Softened {moved} “s” sound(s)" if moved else "No harsh “s” sounds found")

    def _reset(self) -> None:
        clip = self.clip
        if clip is None:
            return
        self.cancel_pending()
        self.studio.session.begin("reset note edits")
        clip.note_edits.clear()
        self.studio.session.commit("reset")
        self.studio.invalidate_clip(clip.id)
        self.changed.emit()
        self._refresh_curves()
        self._sync_panel()
