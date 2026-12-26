"""The arrangement: bar ruler, section ribbon, track headers and clip lanes."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLine, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygon
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QColorDialog,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import time
from pathlib import Path

from ..audio.engine import TransportState
from ..core import clip_edit
from ..core import warp as warp_mod
from ..core import sections as sections_mod
from ..core.model import AUTOMATION_PARAMS, Clip, PartRole, Project, Section, Track
from ..core.studio import Studio
from . import theme
from .controls import BIG_FADER_STYLE, PAN_STYLE, plugin_open_button
from .widgets import LevelMeter, claim_return, waveform_peaks

RULER_HEIGHT = 48
#: 242, not 232: the input selector needs 82 px to show "Mic" and "In 1"
#: without eliding them, 10 more than the 72 it used to be given, and the
#: fader keeps the 52 px it had.
HEADER_WIDTH = 340    # badge + readable name, and a volume fader you can actually use
#: The narrow track list (the chevron by "+ Add track"): name, meter and M / S / record only, so the
#: arrangement gets the room on a small screen. Hover or select still can't open the detail rows there.
COMPACT_HEADER_WIDTH = 200
#: A row's usual height: three rows of comfortable controls (name; input, guide, takes; fader).
MIN_LANE_HEIGHT = 92
DEFAULT_LANE_HEIGHT = MIN_LANE_HEIGHT
#: Track heights, Ableton / FL style: drag a header's bottom edge, Alt+drag sizes every track, a
#: double-click on the edge collapses or expands. Collapsed is the name and M / S / record only.
COLLAPSED_LANE_HEIGHT = 34
MAX_LANE_HEIGHT = 420
#: What Track.height held by default before rows could be resized; it always showed as the default.
LEGACY_DEFAULT_HEIGHT = 64
#: How close to a row's bottom edge counts as grabbing it.
HEIGHT_GRAB = 4

MIN_PX_PER_BEAT = 4.0
MAX_PX_PER_BEAT = 260.0
#: Height of one take lane under a part, when its takes are showing.
TAKE_LANE_HEIGHT = 30
#: How close to a clip edge counts as grabbing it, in pixels.
EDGE_GRAB = 6
#: Fade shapes, in the renderer's names (core.clip_edit.FADE_SHAPES), as the menus say them.
FADE_SHAPE_NAMES = (("linear", "Linear"), ("power", "Equal power"), ("exp", "Exponential (slow start)"),
                    ("log", "Logarithmic (fast start)"), ("scurve", "S-curve"))
FADE_SHAPE_TIPS = {
    "linear": "A straight line: right for a fade between two copies of the same sound",
    "power": "Equal power: no dip in loudness between two different sounds (crossfades)",
    "exp": "Starts slowly, finishes fast: a natural-sounding fade-in",
    "log": "Starts fast, finishes slowly: a natural-sounding fade-out",
    "scurve": "Gentle at both ends: smooth for long fades",
}

#: Half-size of the fade handles on a clip's top corners, in pixels.
FADE_GRAB = 5
#: Height of the warp-marker strip along a clip's bottom edge (px): double-click
#: there to add a marker, drag one to move that moment of the audio.
WARP_STRIP = 11
#: A press has to travel this far before it counts as a drag.
DRAG_THRESHOLD = 4


from ..core import comping  # noqa: E402
from ..core.comping import source_colours as comping_colours  # noqa: E402


def automation_targets(project: Project, track: Track) -> list[tuple[str, str]]:
    """Everything on ``track`` that can be automated: (key, label) -- volume, pan, each
    send's level, each numeric parameter of each built-in effect, and the parameters
    of its plug-ins that have been learned or automated before (any plug-in parameter
    can be chosen from the plug-in's own list: "Plug-in parameter...")."""
    from ..fx import builtins as bi

    out = [("volume", "Volume"), ("pan", "Pan")]
    for send in getattr(track, "sends", []) or []:
        bus = project.bus_by_id(send.target)
        if bus is not None:
            out.append((f"send:{bus.id}", f"Send to {bus.name}"))
    for index, slot in enumerate(track.fx.slots, 1):
        if slot.kind != "builtin":
            continue
        spec = bi.get(slot.name)
        for param in getattr(spec, "params", []) or []:
            if getattr(param, "unit", "") == "file" or getattr(param, "choices", ()):
                continue
            key = f"fx:{slot.id}:{slot.name}:{param.key}"
            if key in AUTOMATION_PARAMS:
                out.append((key, f"{getattr(spec, 'label', slot.name)} {index}: {param.label}"))
    slots = {s.id: (i, s) for i, s in enumerate(track.fx.slots, 1) if s.kind == "vst3"}
    for key in (track.automation or {}):
        if key.startswith("plugin:") and key not in [k for k, _l in out]:
            _p, instance, index = (key.split(":") + ["", ""])[:3]
            where = slots.get(instance)
            name = (f"{getattr(where[1], 'name', '') or 'Plug-in'} {where[0]}: " if where else "Plug-in ")
            out.append((key, f"{name}parameter {index}"))
    return out


def automation_label(project: Project, track: Track, key: str) -> str:
    return dict(automation_targets(project, track)).get(key, key)


def lane_height(track: Track) -> int:
    """A track's own lane (no take lanes), as the user sized it: from collapsed to very tall."""
    height = int(track.height)
    if height == LEGACY_DEFAULT_HEIGHT:
        height = DEFAULT_LANE_HEIGHT
    return max(COLLAPSED_LANE_HEIGHT, min(MAX_LANE_HEIGHT, height))


def is_collapsed(track: Track) -> bool:
    """Too short for the header's detail rows: the name and M / S / record only."""
    return lane_height(track) < DEFAULT_LANE_HEIGHT


def harmonize_to_new_tracks(window, track_id: str, beat) -> None:
    """A clip's or track's "Harmonize -> new tracks...": the window's Co-writer, on that part."""
    act = getattr(window, "_harmonize_to_new_tracks", None)
    if callable(act):
        act(track_id, beat)


def full_take_lane_height(track: Track) -> int:
    """Take lanes grow with their track; never below the readable default (name over stars)."""
    return max(TAKE_LANE_HEIGHT, min(60, round(lane_height(track) * 0.33)))


def take_lane_height(track: Track) -> int:
    """A take lane's height now: its full height, times how far its track's lanes are open (they grow
    open over ~120 ms when the track is selected, and shut again when it is not)."""
    fraction = takes_fraction(track)
    full = full_take_lane_height(track)
    return full if fraction >= 1.0 else max(1, round(full * fraction))


#: Take lanes open because their track is selected rather than pinned (Track.show_takes is the pin, the
#: header's takes button): track id -> how far open, 0..1, while the open/shut animation runs.
AUTO_OPEN: dict[str, float] = {}
#: Tracks being recorded right now -> the name of the take going in ("Take 4"): its lane shows at once.
RECORDING_TAKES: dict[str, str] = {}


def takes_fraction(track: Track) -> float:
    if getattr(track, "show_takes", False) or track.id in RECORDING_TAKES:
        return 1.0
    return max(0.0, min(1.0, AUTO_OPEN.get(track.id, 0.0)))


def takes_shown(track: Track) -> bool:
    """Are this track's take lanes on screen: pinned open, its track selected, or a take going in."""
    return takes_fraction(track) > 0.0


#: Which pass each open take folder shows, by folder name (the lanes' own state).
FOLDER_SHOWN: dict[str, str] = {}


def lane_takes(project: Project, track: Track) -> list[tuple[object, list]]:
    """The take lanes under a track: (take shown, the folder's takes or []).

    The passes of one loop recording share a folder and get one lane between
    them -- eight passes were eight lanes -- showing the pass the comp uses
    (else the last); the lane's header steps through the others.
    """
    out, folders = [], {}
    keep = getattr(track, "take_filter", "all") or "all"
    for take in project.takes_for(track.id):
        if not comping.passes_filter(take, keep):
            continue                              # the lanes' "★3+" / "flagged" filter
        folder = getattr(take, "folder", "")
        if not folder:
            out.append((take, []))
            continue
        if folder not in folders:
            folders[folder] = []
            out.append((folder, folders[folder]))
        folders[folder].append(take)
    lanes = []
    used = {c.take_id for c in project.clips_on(track.id) if not c.mute}
    for item, members in out:
        if not members:
            lanes.append((item, []))
            continue
        shown = next((t for t in members if t.id == FOLDER_SHOWN.get(item)), None)
        shown = shown or next((t for t in reversed(members) if t.id in used), members[-1])
        lanes.append((shown, members))
    return lanes


def take_lane_count(project: Project, track: Track) -> int:
    """How many take lanes the track shows: its takes, plus the one being recorded."""
    if not takes_shown(track):
        return 0
    return len(lane_takes(project, track)) + (1 if track.id in RECORDING_TAKES else 0)


def row_height(project: Project, track: Track) -> int:
    """A track's full height in the arrangement: its own lane plus take lanes."""
    return lane_height(track) + take_lane_count(project, track) * take_lane_height(track)


# ==========================================================================
# Track headers
# ==========================================================================
#: What kind of track a header is, shown even on an empty one: icon, label, colour, tip.
#: The icon for each kind of track (icons.py names).
KIND_ICONS = {"voice": "mic", "instrument": "piano", "beat": "drum"}

TRACK_KINDS = {
    "voice": ("🎤", "VOCAL", "#37c7b0",
              "A vocal track: sing into it. Arm it (R) and record; takes appear on its lane. "
              "Its written notes (Notes tab) are the guide you sing against."),
    "instrument": ("🎹", "INSTRUMENT", "#9b7bff",
                   "An instrument track: it plays notes through a synth or VST3. Write notes in the "
                   "Notes tab, paint patterns from the PATTERNS bar onto its lane, or play a MIDI keyboard."),
    "beat": ("🥁", "BEAT", "#f2a93b",
             "A beat track: drum patterns from the Beat Box, painted onto its lane, or a beatbox "
             "recording."),
}


def kind_of(track) -> str:
    kind = getattr(track, "kind", "voice")
    return kind if kind in TRACK_KINDS else "voice"


class TrackHeader(QFrame):
    """One row of controls on the left of the arrangement."""

    changed = Signal()
    selected = Signal(str)
    editNotes = Signal(str)
    #: Rows are being resized by a drag on this header's bottom edge: relayout, live.
    heightsDragged = Signal()

    def __init__(self, studio: Studio, track: Track, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.track_id = track.id
        self.setFixedHeight(row_height(studio.project, track))
        self.setMouseTracking(True)                 # the resize cursor on the bottom edge
        self._height_drag: dict | None = None
        from .take_lane_header import TakeLaneHeaders

        self.lane_headers = TakeLaneHeaders(studio, track.id, self)    # rate / listen / delete takes
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAutoFillBackground(True)
        self._apply_background(False)
        self.setToolTip(self.TIP)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 6, 0)
        root.setSpacing(6)

        self.stripe = QWidget()
        self.stripe.setFixedWidth(4)
        self.stripe.setStyleSheet(f"background:{track.color};")
        self.stripe.setToolTip("This track's colour. Right-click the part to change it.")
        root.addWidget(self.stripe)

        body = QVBoxLayout()
        body.setContentsMargins(0, 5, 0, 5)
        body.setSpacing(3)
        root.addLayout(body, 1)

        top = QHBoxLayout()
        top.setSpacing(4)
        _glyph, label, colour, tip = TRACK_KINDS[kind_of(track)]
        from .icons import icon as _icon

        self.kind_badge = QLabel()
        self.kind_badge.setPixmap(_icon(KIND_ICONS[kind_of(track)], theme.TEXT_DIM).pixmap(QSize(14, 14)))
        self.kind_badge.setAccessibleName(label)
        self.kind_badge.setToolTip(f"{label.title()} track. {tip}")
        self.kind_badge.setFixedSize(18, 18)
        top.addWidget(self.kind_badge)
        self.name = QLineEdit(track.name)
        self.name.setFrame(False)
        # Plain text until you rename it: a bordered box on every row read as a form to fill in.
        self.name.setStyleSheet(
            f"QLineEdit{{background:transparent; color:{theme.TEXT}; font-weight:600; padding:0; border:none;}}"
            f"QLineEdit:focus{{background:{theme.BG_DEEP}; border:1px solid {theme.ACCENT}; "
            f"border-radius:{theme.RADIUS_CONTROL}px; padding:0 2px;}}"
        )
        self.name.setToolTip(
            "The track's name. Double-click to rename it, then press Enter."
        )
        self.name.setReadOnly(True)
        # Single clicks go through to the header (selecting the track); a double-click renames.
        self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.name.installEventFilter(self)
        self.name.editingFinished.connect(self._rename)
        claim_return(self.name)      # or Stop's Return shortcut eats the Enter
        top.addWidget(self.name, 1)

        self.guide = self._pill(
            "G", "Play this track's written notes to sing against", theme.PLAY
        )
        self.guide.toggled.connect(self._set_guide)

        self.arm = self._pill(
            "R", "Record on this track: Record puts your next take here (R)", theme.RECORD
        )
        # A record dot, not a letter: grey when off, white on red when armed.
        self.arm.setText("")
        self.arm.setAccessibleName("Arm")
        self.arm.setIcon(_icon("record", theme.TEXT_DIM, active=theme.TEXT))
        self.arm.setIconSize(QSize(10, 10))
        self.arm.toggled.connect(self._set_armed)
        self.mute = self._pill("M", "Mute this track", theme.WARN)
        self.mute.toggled.connect(self._set_mute)
        self.solo = self._pill(
            "S", "Solo: hear only this track (and any other soloed one)", theme.TEXT
        )
        self.solo.toggled.connect(self._set_solo)
        for button in (self.mute, self.solo, self.arm):
            top.addWidget(button)
        body.addLayout(top)
        self._top = top

        # Everything else -- guide, input or instrument, automation, takes, the fader and pan -- shows for
        # the selected track and while the pointer is over a header (FL / Ableton style): one quiet row
        # per track otherwise. The controls keep their full size when shown.
        self.details = QWidget()
        self.details.setProperty("role", "header-details")
        details = QVBoxLayout(self.details)
        details.setContentsMargins(0, 0, 0, 0)
        details.setSpacing(3)
        body.addWidget(self.details)
        self._selected = False
        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.setInterval(250)
        self._hide_timer.timeout.connect(self._maybe_hide_details)

        for pill, glyph, name in ((self.guide, "music", "Guide"),):
            self._iconify(pill, glyph, name)
        row = QHBoxLayout()
        row.setSpacing(5)
        row.addWidget(self.guide)
        self.input = QComboBox()
        self.input.setToolTip(
            "Which input this track records from. \"Mic\" follows the input "
            "chosen in Audio settings, so one microphone works everywhere. Pick "
            "a specific input to break this track out -- two parts can then be "
            "recorded at once on different inputs."
        )
        self.input.setAccessibleName("Track recording input")
        self.input.currentIndexChanged.connect(self._set_input)
        row.addWidget(self.input)
        self.input.setVisible(False)             # refresh() shows it where there is a choice to make
        # An instrument part has no microphone input: it shows (and changes) its
        # instrument here instead.
        self.instrument_button = QPushButton("")
        self.instrument_button.setProperty("role", "tiny")
        self.instrument_button.setToolTip("This track's instrument: click to change it (built-in synth or a VST3). "
                                          "Right-click: MPE (each note on its own channel)")
        self.instrument_button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.instrument_button.customContextMenuRequested.connect(self._instrument_menu)
        self.instrument_button.clicked.connect(self._choose_instrument)
        self.instrument_button.setVisible(False)
        self.instrument_button.installEventFilter(self)       # double-click: open its window
        row.addWidget(self.instrument_button)
        self.plugin_button = plugin_open_button()
        self.plugin_button.setToolTip("Open the instrument's own window (its knobs and sounds). "
                                      "What you change there is saved with the song. Right-click: "
                                      "MIDI learn its knobs, and its own MPE switch.")
        self.plugin_button.clicked.connect(self._open_plugin_window)
        self.plugin_button.setVisible(False)
        self._plugin_text, self._plugin_tip = self.plugin_button.text(), self.plugin_button.toolTip()
        from .controls import attach_plugin_menu

        attach_plugin_menu(self.plugin_button, studio, lambda: (
            self.track.instrument.id or f"inst-{self.track_id}") if self.track is not None else "")
        row.addWidget(self.plugin_button)
        # A VST3 instrument that makes no sound (a sample player with nothing loaded):
        # said right here, with its window one click away.
        self.no_sound = QPushButton("⚠ No sound loaded — Open plug-in")
        self.no_sound.setToolTip("This instrument made no sound with a test chord: open its window "
                                 "and pick a patch or library")
        self.no_sound.setProperty("role", "tiny")
        self.no_sound.setMinimumHeight(22)
        self.no_sound.setStyleSheet(f"color: {theme.WARN};")
        self.no_sound.clicked.connect(self._open_plugin_window)
        self.no_sound.setVisible(False)
        row.addWidget(self.no_sound)
        # MPE: each note on its own channel with its own glide, slide and press (an MPE
        # controller's expression reaches the instrument note by note). Off: plain MIDI.
        self.mpe = QPushButton("MPE")
        self.mpe.setCheckable(True)
        self.mpe.setFixedSize(38, 22)
        self.mpe.setToolTip("MPE: send each note on its own channel, with its own glide, slide and press "
                            "(for MPE instruments: Surge XT, Vital, the built-in synth...). Off: plain MIDI, "
                            "the newest note's glide merged in.")
        self.mpe.setStyleSheet(
            f"QPushButton{{background:{theme.BG_RAISED};border:1px solid {theme.LINE};border-radius:4px;"
            f"font-size:9px;font-weight:800;color:{theme.TEXT_DIM};}}"
            f"QPushButton:checked{{background:{theme.PLAY};color:#10131a;border-color:{theme.PLAY};}}")
        self.mpe.toggled.connect(lambda on: self.studio.set_track_mpe(self.track_id, bool(on)))
        self.mpe.setVisible(False)
        row.addWidget(self.mpe)
        # Which MIDI keyboard this instrument track plays from.
        self.midi_input = QComboBox()
        self.midi_input.setToolTip(
            "Plays from: the MIDI keyboard this track listens to. \"⌨ Default\" uses the one chosen "
            "in Audio > MIDI keyboard. The keyboard plays the record-armed instrument track, or the "
            "selected one.")
        self.midi_input.setAccessibleName("Track MIDI keyboard")
        self.midi_input.setMinimumWidth(92)
        self.midi_input.setMaximumWidth(120)
        self.midi_input.currentIndexChanged.connect(self._set_midi_input)
        self.midi_input.setVisible(False)
        row.addWidget(self.midi_input)

        self.automation = self._pill(
            "A", "Automation: draw volume or pan changes over time on this track",
            theme.WARN,
        )
        self.automation.clicked.connect(self._automation_menu)
        self._iconify(self.automation, "automation", "Automation")
        row.addWidget(self.automation)
        self.takes_pill = self._pill(
            "T", "Keep this track's take lanes open (they open by themselves while the track is "
            "selected). Drag across a take to use that stretch of it (comping)", theme.PLAY,
        )
        self.takes_pill.toggled.connect(self._set_show_takes)
        self._iconify(self.takes_pill, "layers", "Take lanes")
        row.addWidget(self.takes_pill)
        row.addStretch(1)
        details.addLayout(row)

        row = QHBoxLayout()            # volume, its readout, pan (the meter is on the first row)
        row.setSpacing(5)
        vol = QLabel("VOL")
        vol.setProperty("role", "group-caption")
        row.addWidget(vol)
        self.fader = QSlider(Qt.Orientation.Horizontal)
        self.fader.setRange(-600, 120)
        self.fader.setMinimumWidth(130)
        self.fader.setFixedHeight(22)
        self.fader.setStyleSheet(BIG_FADER_STYLE)
        self.fader.setPageStep(30)
        self.fader.setToolTip("Volume of this track in the mix. Drag, or scroll over it; "
                              "double-click to go back to 0 dB.")
        self.fader.installEventFilter(self)
        self.fader.setAccessibleName("Track volume")
        self.fader.valueChanged.connect(self._set_gain)
        self.fader.sliderReleased.connect(self._gain_settled)
        # A drag applies the level on every step but only tells the rest of the
        # window once it settles: `changed` rebuilds the workflow board, the
        # section list and every header, which was 120-214 ms per slider step.
        self._gain_timer = QTimer(self)
        self._gain_timer.setSingleShot(True)
        self._gain_timer.setInterval(350)
        self._gain_timer.timeout.connect(self._gain_settled)
        row.addWidget(self.fader, 1)
        self.gain_readout = QLabel("+0.0 dB")
        self.gain_readout.setProperty("role", "readout-small")
        self.gain_readout.setFixedWidth(50)
        self.gain_readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.gain_readout.setToolTip("The volume setting in decibels; 0.0 dB is unchanged")
        row.addWidget(self.gain_readout)

        self.meter = LevelMeter(1, horizontal=False)
        self.meter.setFixedSize(11, 20)
        self.meter.setToolTip(
            "How loud this track is right now. Red at the end means it got too "
            "loud; click to clear it."
        )
        self._top.insertWidget(self._top.count() - 3, self.meter)     # on the first row, before M S R
        self.pan = QSlider(Qt.Orientation.Horizontal)
        self.pan.setRange(-100, 100)
        self.pan.setFixedSize(52, 22)
        self.pan.setStyleSheet(PAN_STYLE)
        self.pan.setToolTip("Pan: left or right between the speakers. Double-click to centre.")
        self.pan.valueChanged.connect(self._set_pan)
        self.pan.installEventFilter(self)
        self.pan.setAccessibleName("Track pan")
        pan_caption = QLabel("PAN")                 # as the volume has "VOL": a bare slider said nothing
        pan_caption.setProperty("role", "group-caption")
        row.addWidget(pan_caption)
        row.addWidget(self.pan)
        details.addLayout(row)
        body.addStretch(1)
        self.details.setVisible(False)

        self.refresh()

    def _pill(self, text: str, tip: str, colour: str) -> QPushButton:
        button = QPushButton(text)
        button.setCheckable(True)
        button.setToolTip(tip)
        button.setFixedSize(26, 22)
        button.setProperty("role", "tiny")
        # Neutral when off -- a row of coloured letters on every track was the noisiest thing in the
        # window -- and in its colour only when on.
        button.setStyleSheet(
            f"QPushButton{{background:transparent;border:1px solid {theme.LINE};"
            f"border-radius:{theme.RADIUS_CONTROL}px;font-size:11px;font-weight:700;color:{theme.TEXT_DIM};}}"
            f"QPushButton:hover{{border-color:{theme.TEXT_FAINT};color:{theme.TEXT};}}"
            f"QPushButton:checked{{background:{colour};color:#10131a;border-color:{colour};}}"
        )
        return button

    @staticmethod
    def _iconify(pill: QPushButton, glyph: str, name: str) -> None:
        """A pill with an icon instead of a letter: G, A and T meant nothing until hovered."""
        from .icons import icon as _icon

        pill.setText("")
        pill.setAccessibleName(name)
        pill.setIcon(_icon(glyph, theme.TEXT_DIM, active="#10131a"))
        pill.setIconSize(QSize(14, 14))

    # -- the detail rows: shown for the selected track and on hover ------------------------
    #: In the narrow track list the detail rows stay folded (the fader would not fit).
    compact = False
    TIP = ("One part of your arrangement. Click to select it; right-click for more (edit its notes, colour, "
           "voice, move or delete it). Drag its bottom edge to make it taller or shorter.")

    def set_compact(self, on: bool) -> None:
        self.compact = bool(on)
        if on:
            self.details.setVisible(False)
        elif self._selected or self.underMouse():
            self.details.setVisible(True)            # widened again: the selected row shows its controls
        from PySide6.QtCore import QTimer

        # The start of the name, not its last letters, once the row has its new width.
        QTimer.singleShot(0, lambda: self.name.setCursorPosition(0) if not self.name.hasFocus() else None)

    def _show_details(self, shown: bool) -> None:
        if shown and (self.compact or (self.track is not None and is_collapsed(self.track))):
            return                                   # no room: name and M / S / record only
        if self.details.isHidden() == shown:
            self.details.setVisible(shown)

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hide_timer.stop()
        self._show_details(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hide_timer.start()
        if getattr(self, "_edge_hot", False):
            self._edge_hot = False
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """The row's bottom edge carries a grip, always: the row can be dragged taller or shorter."""
        super().paintEvent(event)
        track = self.track
        if track is None:
            return
        from .sections_layout import paint_grip

        edge = lane_height(track)
        hot = getattr(self, "_edge_hot", False) or self._height_drag is not None
        painter = QPainter(self)
        if hot:
            painter.fillRect(0, edge - 2, self.width(), 2, theme.c(theme.ACCENT, 200))
        paint_grip(painter, QRect(0, edge - 9, self.width(), 8), False, hot, dots=3)
        painter.end()

    def _maybe_hide_details(self) -> None:
        """Hide again once the pointer has really gone: not while a drop-down from this header is open,
        a slider is being dragged or something in it is being typed in."""
        from PySide6.QtWidgets import QApplication

        if self._selected or self.underMouse():
            return
        popup = QApplication.activePopupWidget()
        focus = QApplication.focusWidget()
        if popup is not None or (focus is not None and self.isAncestorOf(focus)) \
                or self.fader.isSliderDown() or self.pan.isSliderDown():
            self._hide_timer.start()
            return
        self._show_details(False)

    def _apply_background(self, selected: bool) -> None:
        colour = theme.BG_RAISED if selected else theme.BG
        track = self.studio.project.track_by_id(self.track_id) if hasattr(self, "track_id") else None
        tint = TRACK_KINDS[kind_of(track)][2] if track is not None else theme.LINE
        # The kind's colour down the left edge, so vocal and instrument rows differ at a glance.
        self.setStyleSheet(
            f"TrackHeader{{background:{colour};border-bottom:1px solid {theme.LINE_SOFT};"
            f"border-left:3px solid {tint};}}"
        )

    def begin_rename(self) -> None:
        self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.name.setReadOnly(False)
        self.name.setFocus(Qt.FocusReason.MouseFocusReason)
        self.name.selectAll()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._on_edge(event.position().toPoint()):
            self.toggle_collapsed(bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
            return
        if self.name.geometry().adjusted(-4, -4, 4, 4).contains(
                self.name.parentWidget().mapFrom(self, event.position().toPoint())):
            self.begin_rename()
            return
        super().mouseDoubleClickEvent(event)

    def _instrument_menu(self, _pos=None) -> None:
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        choose = menu.addAction("Choose the instrument...")
        choose.triggered.connect(self._choose_instrument)
        mpe = menu.addAction("MPE: each note on its own channel")
        mpe.setCheckable(True)
        mpe.setChecked(self.mpe.isChecked())
        mpe.setToolTip(self.mpe.toolTip())
        mpe.toggled.connect(self.mpe.setChecked)
        menu.exec(QCursor.pos())

    def eventFilter(self, obj, event) -> bool:
        from PySide6.QtCore import QEvent

        if obj is getattr(self, "name", None):
            # Typing in it (focused from the keyboard or by a double-click): editable; done: plain again.
            if event.type() == QEvent.Type.FocusIn:
                self.name.setReadOnly(False)
                self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
            elif event.type() == QEvent.Type.FocusOut and event.reason() not in (
                    Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.PopupFocusReason):
                # Switching to another window (or a popup) leaves the name open, as any text box
                # does; it closes when focus moves to something else in Acapella Studio.
                self.name.setReadOnly(True)
                self.name.deselect()
                self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            return False

        if obj is self.instrument_button and event.type() == QEvent.Type.MouseButtonDblClick:
            self._open_plugin_window()
            return True
        if event.type() == QEvent.Type.MouseButtonDblClick and obj in (getattr(self, "fader", None),
                                                                        getattr(self, "pan", None)):
            obj.setValue(0)                     # back to 0 dB / centre
            self._gain_settled()
            return True
        return super().eventFilter(obj, event)

    def _open_plugin_window(self) -> None:
        why = self.studio.open_plugin_window(self.track_id)
        if why:
            QMessageBox.information(self, "Instrument window", why)

    def _set_midi_input(self, _index: int) -> None:
        if getattr(self, "_loading_midi", False):
            return
        self.studio.set_track_midi_input(self.track_id, self.midi_input.currentData() or "")

    # -- model sync --------------------------------------------------------
    @property
    def track(self) -> Track | None:
        return self.studio.project.track_by_id(self.track_id)

    def refresh(self) -> None:
        track = self.track
        if track is None:
            return
        pills = (self.guide, self.arm, self.mute, self.solo, self.fader, self.pan, self.input,
                 self.automation, self.takes_pill)
        for widget in pills:
            widget.blockSignals(True)
        self.guide.setChecked(track.guide_enabled)
        kind = getattr(track, "kind", "voice")
        # A track with no written part (the original recording, kept to compare against) has no guide
        # tone to switch: its lit "G" was a control that did nothing. Nor does an instrument (it plays
        # its notes itself) or a beat track.
        self.guide.setVisible(bool(track.part_id) and kind == "voice")
        # Only what this kind of part uses: an instrument has no mic input and no takes to comp.
        # An input only where there is more than one to choose from (or one was chosen): a USB microphone
        # is one input, and "In 1 / In 2" beside it meant nothing.
        choices = self.studio.input_choices()
        own_input = not getattr(track, "use_default_input", True)
        self.input.setVisible(kind != "instrument" and (choices > 1 or own_input))
        advanced = bool(getattr(self.studio.prefs, "advanced_mode", False))
        takes = len(self.studio.project.takes_for(track.id))
        self.takes_pill.setVisible(kind != "instrument" and (takes > 0 or track.show_takes))
        self.automation.setVisible(advanced or bool(track.automation_view))
        self.instrument_button.setVisible(kind == "instrument")
        # Which keyboard it plays from only matters with more than one plugged in (or one chosen that is
        # unplugged): otherwise a "⌨ Default" chip on every instrument track was a riddle.
        names_now = list(getattr(self.studio, "midi_device_names", []) or [])
        self.midi_input.setVisible(kind == "instrument" and (
            len(names_now) > 1 or bool(getattr(track, "midi_input", ""))))
        is_vst = kind == "instrument" and track.instrument.kind == "vst3" and bool(track.instrument.plugin_path)
        self.plugin_button.setVisible(is_vst or (kind == "instrument" and track.instrument.kind == "sampler"))
        # A sampler is not a plug-in to a beginner: its button opens the slices and pads.
        is_sampler = kind == "instrument" and track.instrument.kind == "sampler"
        if self.plugin_button.property("sampler") != is_sampler:
            self.plugin_button.setProperty("sampler", is_sampler)
            if is_sampler:
                self.plugin_button.setText("Edit")
                self.plugin_button.setToolTip("Open the sampler: its slices, knobs and a pad for each slice")
            else:
                self.plugin_button.setText(self._plugin_text)
                self.plugin_button.setToolTip(self._plugin_tip)
        silent = ""
        if is_vst and hasattr(self.studio, "instrument_silent"):
            self.studio.check_instrument(self.track_id)          # once per plug-in + sound
            silent = self.studio.instrument_silent(self.track_id)
        self.no_sound.setVisible(bool(silent))
        self.no_sound.setToolTip(silent + " Click to open its window.")
        self.mpe.blockSignals(True)
        self.mpe.setChecked(bool(getattr(track, "mpe", False)))
        self.mpe.blockSignals(False)
        own = getattr(track.instrument, "mpe", None)
        self.mpe.setToolTip(
            "This track's MPE default: send each note on its own channel, with its own glide, slide and "
            "press. Off: plain MIDI, the newest note's glide merged in."
            + ("" if own is None else f" Its plug-in overrides it: MPE {'on' if own else 'off'} "
                                      f"(right-click the Plugin button)."))
        # MPE is for MPE controllers and synths: it lives in the instrument button's right-click menu,
        # not as a cryptic chip on every instrument track.
        self.mpe.setVisible(False)
        if kind == "instrument":
            self._loading_midi = True
            want = getattr(track, "midi_input", "")
            names = list(getattr(self.studio, "midi_device_names", []) or [])
            items = [("⌨ Default", "")] + [(f"⌨ {n}", n) for n in names]
            if want and want not in names:
                items.append((f"⌨ {want} (unplugged)", want))
            if [self.midi_input.itemData(i) for i in range(self.midi_input.count())] != [d for _t, d in items]:
                self.midi_input.clear()
                for text, data in items:
                    self.midi_input.addItem(text, data)
            self.midi_input.setCurrentIndex(max(0, self.midi_input.findData(want)))
            self._loading_midi = False
            inst = track.instrument
            name = ((inst.plugin_name or Path(inst.plugin_path).stem) if inst.kind == "vst3"
                    else "Sampler" if inst.kind == "sampler" else inst.preset.title())
            self.instrument_button.setText(("🎹 " + (name or "Synth"))[:14])
        self.arm.setChecked(track.armed)
        self.mute.setChecked(track.mute)
        self.solo.setChecked(track.solo)
        self.automation.setChecked(bool(track.automation_view))
        self.takes_pill.setChecked(track.show_takes)
        self.takes_pill.setToolTip(
            "No takes yet: record one first" if not takes else
            f"Show all {takes} take{'s' if takes != 1 else ''} underneath. Drag across one "
            "to use that stretch of it."
        )
        self.fader.setValue(int(track.gain_db * 10))
        self.gain_readout.setText(f"{track.gain_db:+.1f} dB")
        self.pan.setValue(int(round(getattr(track, 'pan', 0.0) * 100)))

        channels = max(choices, track.input_channel + 1 if own_input else 1)
        # "Mic" (it was "Def"), not "Default": at a fixed 72 px the combo had a 40 px text
        # rect, so every item was drawn elided -- "De..." and "In..." look the
        # same, which is exactly the distinction this control exists to show.
        # Short labels plus a width taken from the items themselves fit
        # HEADER_WIDTH and leave the fader the room it had.
        labels = ["Mic"] + [f"In {i + 1}" for i in range(channels)]
        if [self.input.itemText(i) for i in range(self.input.count())] != labels:
            self.input.clear()
            self.input.addItems(labels)
            self.input.setMinimumWidth(self.input.sizeHint().width())
        default = self.studio.project.settings.default_input_channel
        self.input.setItemData(
            0, f"The default input (In {default + 1}), set in Audio settings",
            Qt.ItemDataRole.ToolTipRole,
        )
        if getattr(track, "use_default_input", True):
            self.input.setCurrentIndex(0)
        else:
            self.input.setCurrentIndex(min(track.input_channel, channels - 1) + 1)
        for widget in pills:
            widget.blockSignals(False)

        # Once a part is recorded its guide has nothing left to do, so show that.
        recorded = bool(self.studio.renderer.recorded_spans(track.id))
        auto = self.studio.project.settings.guide_mode != "always"
        self.guide.setToolTip(
            "This track is recorded, so its guide stays quiet"
            if (recorded and auto and track.guide_enabled)
            else "Play this track's written notes to sing against"
        )

        if self.name.text() != track.name and not self.name.hasFocus():
            self.name.setText(track.name)
            self.name.setCursorPosition(0)
        self.stripe.setStyleSheet(f"background:{track.color};")
        self.setFixedHeight(row_height(self.studio.project, track))
        self.lane_headers.sync()

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self._apply_background(selected)
        if selected:
            self._show_details(True)
        elif not self.underMouse():
            self._show_details(False)

    # -- edits -------------------------------------------------------------
    def _edit(self, apply, control: str = "", quiet: bool = False) -> None:
        track = self.track
        if track is None:
            return
        self.studio.session.begin(f"track {track.id} {control}", merge=bool(control))
        apply(track)
        self.studio.session.commit("tracks")
        if not quiet:
            self.changed.emit()

    def _rename(self) -> None:
        self._edit(lambda t: setattr(t, "name", self.name.text().strip() or t.name))

    def _set_guide(self, value: bool) -> None:
        self._edit(lambda t: setattr(t, "guide_enabled", value))
        self.studio.request_render("guide")

    def _set_armed(self, value: bool) -> None:
        self._edit(lambda t: setattr(t, "armed", value))

    def _set_mute(self, value: bool) -> None:
        self._edit(lambda t: setattr(t, "mute", value))
        self.studio.request_render("mute")

    def _set_solo(self, value: bool) -> None:
        self._edit(lambda t: setattr(t, "solo", value))
        self.studio.request_render("solo")

    def _set_input(self, index: int) -> None:
        if index >= 0:
            self._choose_input(None if index == 0 else index - 1)

    def _choose_input(self, channel: int | None) -> None:
        if self.studio.set_track_input(self.track_id, channel):
            self.changed.emit()

    def _set_pan(self, value: int) -> None:
        self._edit(lambda t: setattr(t, "pan", value / 100.0), "pan", quiet=True)
        self.studio.request_render("pan")
        self._gain_timer.start()

    def sync_levels(self) -> None:
        """The mixer moved this track's fader or pan: follow it, without echoing the change back."""
        track = self.track
        if track is None:
            return
        for widget, value in ((self.fader, int(track.gain_db * 10)),
                              (self.pan, int(round(getattr(track, "pan", 0.0) * 100)))):
            if widget.value() != value:
                widget.blockSignals(True)
                widget.setValue(value)
                widget.blockSignals(False)
        self.gain_readout.setText(f"{track.gain_db:+.1f} dB")

    def _set_gain(self, value: int) -> None:
        self.gain_readout.setText(f"{value / 10.0:+.1f} dB")
        self._edit(lambda t: setattr(t, "gain_db", value / 10.0), "gain", quiet=True)
        self.studio.request_render("gain")
        self._gain_timer.start()

    def _gain_settled(self) -> None:
        """The drag is over (or the keyboard has stopped): refresh the rest."""
        self._gain_timer.stop()
        self.changed.emit()

    def _set_show_takes(self, value: bool) -> None:
        self.studio.set_show_takes(self.track_id, value)
        self.changed.emit()

    def _automation_menu(self) -> None:
        track = self.track
        if track is None:
            return
        menu = self._automation_actions(QMenu(self), track)
        menu.exec(self.automation.mapToGlobal(self.automation.rect().bottomLeft()))
        self.refresh()

    def _automation_actions(self, menu: QMenu, track: Track) -> QMenu:
        """Which parameter's lane to draw: volume, pan, a send, an effect's parameter."""
        off = menu.addAction("Off", lambda: self._show_automation(""))
        off.setCheckable(True)
        off.setChecked(not track.automation_view)
        targets = automation_targets(self.studio.project, track)
        groups: dict[str, QMenu] = {}
        for key, label in targets:
            where = menu
            if key.startswith("send:"):
                where = groups.get("send") or groups.setdefault("send", menu.addMenu("Sends"))
            elif key.startswith("fx:"):
                where = groups.get("fx") or groups.setdefault("fx", menu.addMenu("Effects"))
            elif key.startswith("plugin:"):
                where = groups.get("plugin") or groups.setdefault("plugin", menu.addMenu("Plug-ins"))
            count = len(track.automation.get(key, []))
            action = where.addAction(label + (f"  ({count})" if count else ""),
                                     lambda p=key: self._show_automation(p))
            action.setCheckable(True)
            action.setChecked(track.automation_view == key)
        inst_id = getattr(getattr(track, "instrument", None), "id", "") if getattr(track, "kind", "voice") == "instrument" else ""
        if inst_id and getattr(self.studio, "realtime", False):
            menu.addAction("Plug-in parameter...", lambda: self._pick_plugin_param(inst_id))
        # A VST3 effect's parameters: both engines play them.
        for index, slot in enumerate(track.fx.slots, 1):
            if slot.kind == "vst3" and slot.plugin_path:
                menu.addAction(f"{slot.name or 'Plug-in'} {index}: parameter...",
                               lambda sid=slot.id: self._pick_plugin_param(sid))
        menu.addSeparator()
        for key, label in targets:
            count = len(track.automation.get(key, []))
            if count:
                menu.addAction(f"Clear {label}  ({count} points)",
                               lambda p=key: self.studio.clear_automation(self.track_id, p))
        return menu

    def _pick_plugin_param(self, instance_id: str) -> None:
        from .plugin_params import ParameterPicker

        picker = ParameterPicker(self.studio, instance_id, self)
        picker.setWindowTitle("Automate a plug-in parameter")
        if picker.exec() and picker.chosen is not None:
            self._show_automation(f"plugin:{instance_id}:{int(picker.chosen['index'])}")

    def _show_automation(self, param: str) -> None:
        self.studio.set_automation_view(self.track_id, param)
        self.changed.emit()

    def _move(self, delta: int) -> None:
        if self.studio.move_track(self.track_id, delta):
            self.changed.emit()

    def _choose_colour(self) -> None:
        track = self.track
        if track is None:
            return
        colour = QColorDialog.getColor(QColor(track.color), self, "Part colour")
        if colour.isValid():
            self.studio.set_track_color(self.track_id, colour.name())
            self.changed.emit()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._on_edge(event.position().toPoint()):
            self._begin_height_drag(event)
            return
        self.selected.emit(self.track_id)
        super().mousePressEvent(event)

    # -- resizing the row: drag the bottom edge (Alt: every track), double-click it to collapse --------
    def _on_edge(self, pos) -> bool:
        track = self.track
        return track is not None and abs(pos.y() - lane_height(track)) <= HEIGHT_GRAB

    def _targets(self, every: bool) -> list:
        project = self.studio.project
        return list(project.tracks) if every else [t for t in (self.track,) if t is not None]

    def _begin_height_drag(self, event) -> None:
        self.start_height_drag(event.globalPosition().y(),
                               bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))

    def start_height_drag(self, global_y: float, every: bool) -> None:
        """Start resizing this row (every row with Alt) from a press at this screen height."""
        targets = self._targets(every)
        self._height_drag = {
            "y": global_y,
            "base": lane_height(self.track),
            "ids": [t.id for t in targets],
            "before": {t.id: t.height for t in targets},
        }

    def drag_height_to(self, global_y: float) -> None:
        drag = self._height_drag
        if drag is None:
            return
        height = round(drag["base"] + global_y - drag["y"])
        height = max(COLLAPSED_LANE_HEIGHT, min(MAX_LANE_HEIGHT, height))
        if height == LEGACY_DEFAULT_HEIGHT:
            height += 1                              # that number means "the default"
        for track_id in drag["ids"]:
            track = self.studio.project.track_by_id(track_id)
            if track is not None:
                track.height = height                # live; recorded as one step on release
        self.heightsDragged.emit()

    def end_height_drag(self) -> None:
        drag, self._height_drag = self._height_drag, None
        if drag is None:
            return
        after = {}
        for track_id in drag["ids"]:
            track = self.studio.project.track_by_id(track_id)
            if track is not None:
                after[track_id] = track.height
                track.height = drag["before"][track_id]     # back, so the undo step has the "before"
        self._commit_heights(after, "Resize track")

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._height_drag is not None:
            self.drag_height_to(event.globalPosition().y())
            return
        if event.buttons() == Qt.MouseButton.NoButton:
            on_edge = self._on_edge(event.position().toPoint())
            if on_edge != getattr(self, "_edge_hot", False):
                self._edge_hot = on_edge
                self.update()
            if on_edge:
                self.setCursor(Qt.CursorShape.SizeVerCursor)
                self.setToolTip("Drag to resize this track (Alt: every track). Double-click to "
                                + ("expand." if is_collapsed(self.track) else "collapse."))
            else:
                self.unsetCursor()
                self.setToolTip(self.TIP)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._height_drag is None:
            super().mouseReleaseEvent(event)
            return
        self.end_height_drag()

    def _commit_heights(self, heights: dict, label: str) -> None:
        project = self.studio.project
        if all(project.track_by_id(i) is None or project.track_by_id(i).height == h for i, h in heights.items()):
            self.heightsDragged.emit()
            return
        self.studio.session.begin(label)
        for track_id, height in heights.items():
            track = project.track_by_id(track_id)
            if track is not None:
                track.height = height
        self.studio.session.commit("tracks")
        self.heightsDragged.emit()
        self.changed.emit()

    def toggle_collapsed(self, every: bool = False) -> None:
        track = self.track
        if track is None:
            return
        height = DEFAULT_LANE_HEIGHT if is_collapsed(track) else COLLAPSED_LANE_HEIGHT
        self._commit_heights({t.id: height for t in self._targets(every)},
                             "Expand track" if height == DEFAULT_LANE_HEIGHT else "Collapse track")

    def _choose_instrument(self) -> None:
        from .instrument_picker import InstrumentPicker

        InstrumentPicker(self.studio, self.track_id, self).exec()

    def _key(self, command: str) -> str:
        """The key the window's menu command has right now (whatever the shortcut scheme), as a menu's
        right-hand column ("\tCtrl+M"); "" if it has none. Shown so the menu teaches the shortcut."""
        entry = getattr(self.window(), "_commands", {}).get(command)
        keys = entry[0].shortcut().toString() if entry else ""
        return f"\t{keys}" if keys else ""

    def contextMenuEvent(self, event) -> None:
        track = self.track
        if track is None:
            return
        menu = QMenu(self)
        menu.addAction("Edit this track's notes" + self._key("Tracks > Edit this track's notes"),
                       lambda: self.editNotes.emit(self.track_id))
        if getattr(track, "kind", "voice") == "instrument":
            menu.addAction("Instrument...", self._choose_instrument)
        else:
            # A vocal track sings or beatboxes: that decides its editors (Notes / Pitch, or Beat Box / Steps).
            from ..core.model import track_type

            if track_type(track) == "singing":
                harmonize = menu.addAction(
                    "Harmonize → new tracks…",
                    lambda: harmonize_to_new_tracks(self.window(), self.track_id, None))
                harmonize.setToolTip("Open the Co-writer on this part: three harmony ideas to hear, and Accept "
                                     "puts the one you choose on new vocal tracks")
            kinds = menu.addMenu("Track type")
            kinds.setToolTipsVisible(True)
            now = track_type(track)
            for kind, label, tip in (
                    ("singing", "Singing", "Notes and Pitch: write what to sing, tune what was sung"),
                    ("percussion", "Vocal percussion (beatbox)", "Beat Box and Steps: beatbox patterns")):
                action = kinds.addAction(label, lambda k=kind: self.studio.set_track_type(self.track_id, k))
                action.setCheckable(True)
                action.setChecked(now == kind)
                why = self.studio.can_set_track_type(self.track_id, kind)
                action.setEnabled(not why)
                action.setToolTip(why or tip)
            # The way back for an interface that was taken for a single microphone.
            count = self.studio.input_choices(every=True)
            if getattr(self.studio.prefs, "advanced_mode", False) and count > 1:
                inputs = menu.addMenu("Record from")
                own = None if getattr(track, "use_default_input", True) else track.input_channel
                for channel in (None, *range(count)):
                    action = inputs.addAction(
                        "The input in Audio settings" if channel is None else f"In {channel + 1}",
                        lambda c=channel: self._choose_input(c))
                    action.setCheckable(True)
                    action.setChecked(own == channel)
        menu.addAction("Duplicate track" + self._key("Tracks > Duplicate this track"), self._duplicate)
        order = [t.id for t in self.studio.project.tracks]
        index = order.index(self.track_id) if self.track_id in order else 0
        up = menu.addAction("Move up" + self._key("Tracks > Move track up"), lambda: self._move(-1))
        up.setEnabled(index > 0)
        down = menu.addAction("Move down" + self._key("Tracks > Move track down"), lambda: self._move(1))
        down.setEnabled(index < len(order) - 1)
        menu.addAction("Colour...", self._choose_colour)
        size = menu.addAction(("Expand track" if is_collapsed(track) else "Collapse track") + "\tDouble-click edge",
                              self.toggle_collapsed)
        size.setToolTip("Collapsed: the name and Mute / Solo / Record only. Drag the bottom edge for any height.")
        audible = [c for c in self.studio.project.clips_on(self.track_id) if not c.mute]
        from ..core.model import track_type as _track_type

        if _track_type(track) == "percussion":       # a singing track has no beatboxing to turn into drums
            convert = menu.addAction("Convert to beatbox", self._convert_to_beatbox)
            convert.setToolTip("Turn the beatboxing recorded on this track into drum patterns")
            convert.setEnabled(bool(audible))
        menu.addSeparator()
        takes = len(self.studio.project.takes_for(self.track_id))
        lanes = menu.addAction(
            ("Hide take lanes" if track.show_takes else "Show take lanes for comping")
            + f"   ({takes})",
            lambda: self._set_show_takes(not track.show_takes),
        )
        lanes.setEnabled(takes > 0 or track.show_takes)
        if getattr(self.studio.prefs, "advanced_mode", False) or track.automation_view:
            self._automation_actions(menu.addMenu("Automation"), track)
        menu.addSeparator()
        roles = menu.addMenu("Voice")
        for role in PartRole:
            action = roles.addAction(role.value.replace("_", " ").title())
            action.setCheckable(True)
            action.setChecked(role is track.role)
            action.triggered.connect(
                lambda _c=False, r=role: self._set_role(r)
            )
        menu.addSeparator()
        menu.addAction("Delete track...", self._delete)
        menu.exec(event.globalPos())

    def _convert_to_beatbox(self) -> None:
        made = self.studio.convert_track_to_beatbox(self.track_id)
        clips = self.studio.project.clips_on(self.track_id)
        if not made and clips and all(c.mute or self.studio.converted_from(c) for c in clips):
            # Nothing left to convert is not "no hits were heard".
            QMessageBox.information(
                self, "Convert to beatbox",
                "Everything on this track has already been converted: its drums are the "
                "blocks on the track. Undo the conversion to make it again.",
            )
        elif not made:
            QMessageBox.information(
                self, "Convert to beatbox",
                "No beatbox hits were heard on this track. The recording may be "
                "too quiet, or the sounds too soft to stand out from the room.",
            )
        self.changed.emit()

    def _duplicate(self) -> None:
        self.studio.duplicate_track(self.track_id)
        self.changed.emit()

    def _set_role(self, role) -> None:
        self.studio.set_track_role(self.track_id, role)
        self.changed.emit()

    def _delete(self) -> None:
        track = self.track
        if track is None:
            return
        takes = len(self.studio.project.takes_for(self.track_id))
        answer = QMessageBox.question(
            self, "Delete track",
            f"Delete '{track.name}' and its written notes?"
            + (f"\n\n{takes} recorded take(s) will be removed from the song. "
               "The audio files stay in the project folder." if takes else ""),
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.studio.delete_track(self.track_id)
            self.changed.emit()


class TrackHeaderPanel(QScrollArea):
    changed = Signal()
    heightsDragged = Signal()
    trackSelected = Signal(str)
    editNotes = Signal(str)

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedWidth(HEADER_WIDTH)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setToolTip(
            "Your parts, one row each. Click one to select it; right-click for more. "
            "Use + above to add a track."
        )

        self._body = QWidget()
        self._layout = QVBoxLayout(self._body)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self._layout.addStretch(1)
        self.setWidget(self._body)
        self.headers: dict[str, TrackHeader] = {}
        #: The part shown as selected, so a rebuild can put the highlight back.
        self.selected_id = ""
        self.compact = False

    def set_compact(self, on: bool) -> None:
        """Narrow (name, meter, M / S / record) or full (with input, guide, fader and pan)."""
        self.compact = bool(on)
        self.setFixedWidth(COMPACT_HEADER_WIDTH if on else HEADER_WIDTH)
        for header in self.headers.values():
            header.set_compact(on)

    def rebuild(self) -> None:
        for header in self.headers.values():
            header.setParent(None)
            header.deleteLater()
        self.headers.clear()
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for track in self.studio.project.tracks:
            header = TrackHeader(self.studio, track)
            header.changed.connect(self.changed.emit)
            header.heightsDragged.connect(self.heightsDragged.emit)
            header.selected.connect(self.trackSelected.emit)
            header.editNotes.connect(self.editNotes.emit)
            self._layout.insertWidget(self._layout.count() - 1, header)
            self.headers[track.id] = header
            header.set_compact(self.compact)
        self.set_selected(self.selected_id)      # the new rows start unlit

    def refresh(self) -> None:
        if set(self.headers) != {t.id for t in self.studio.project.tracks}:
            self.rebuild()
            return
        for header in self.headers.values():
            header.refresh()

    def set_selected(self, track_id: str) -> None:
        self.selected_id = track_id
        for tid, header in self.headers.items():
            header.set_selected(tid == track_id)

    def update_meters(self) -> None:
        """Feed every track's header meter, the way the mixer feeds its strips.

        Nothing ever called `set_levels` on these, so each one sat at zero
        while the tooltip promised it showed how loud the part was -- and a
        part that was clipping could only be spotted on the Mixer tab.
        """
        result = self.studio.render_state.last_result
        if result is None:
            return
        frame = self.studio.engine.position
        playing = self.studio.engine.state is not TransportState.STOPPED
        for track_id, header in self.headers.items():
            header.meter.set_levels(
                [result.level_at(track_id, frame) if playing else 0.0]
            )

    def set_bottom_padding(self, pixels: int) -> None:
        """Pad the bottom so this column scrolls exactly as far as the lanes."""
        left, top, right, bottom = self._layout.getContentsMargins()
        if bottom != pixels:
            self._layout.setContentsMargins(left, top, right, pixels)


# ==========================================================================
# Ruler
# ==========================================================================
class RulerCanvas(QWidget):
    """Bar numbers on top, the section ribbon underneath.

    A click moves the playhead; a drag chooses a stretch of the song, to record over, loop or play
    (``rangeChosen``). Alt+drag scrubs. A click on a section's name chooses that section's stretch.

    The ribbon is editable: drag the line between two sections to move it, and
    right-click for everything else. A drag only previews until the button is
    released, so one drag becomes one undo step rather than a hundred.
    """

    seek = Signal(float)
    sectionClicked = Signal(str)
    sectionDoubleClicked = Signal(str)
    sectionsChanged = Signal()
    #: A stretch dragged out: start and end beat.
    rangeChosen = Signal(float, float)
    #: A click: whatever stretch was chosen is let go.
    rangeCleared = Signal()

    #: The chosen stretch (set by ArrangementView), or None.
    time_range: tuple[float, float] | None = None
    #: How close to a boundary counts as grabbing it, in pixels.
    GRAB = 5
    #: Don't fire scrub grains faster than this while dragging.
    SCRUB_INTERVAL = 0.07

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.px_per_beat = 28.0
        self.offset = 0
        self.playhead_beat = 0.0
        self.selected_section = ""
        self.setFixedHeight(RULER_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

        self._drag = None            # (section id, edge) while dragging
        self._punch_drag = None      # ("in" | "out", beat) while dragging a punch marker
        #: {"x", "beat", "now", "section"} from a press on the ruler until it turns out a click or a drag.
        self._range_drag: dict | None = None
        #: (kind, origin beat, (a, b) at the press, beat now) while dragging the loop brace.
        self._brace_drag = None
        pb = getattr(studio, "playback", None)
        if pb is not None and hasattr(pb, "subscribe"):
            # Ctrl+L or a dialog changing the loop moves the brace too -- and the
            # subscription goes with the ruler, or a later "loop" would call into
            # a deleted widget.
            def on_playback(kind, ruler=self):
                if kind == "loop":
                    try:
                        ruler.update()
                    except RuntimeError:            # already deleted on the C++ side
                        pass

            pb.subscribe(on_playback)
            self.destroyed.connect(lambda *_a, pb=pb, fn=on_playback: pb.unsubscribe(fn))
        self._drag_beat = 0.0
        self._drag_fine = False      # Alt: put the edge exactly where the mouse is
        self._scrubbing = False
        self._last_scrub = 0.0
        self.setToolTip(
            "Click to move the playhead. Drag to choose a part of the song, to record over or loop. "
            "Alt+drag scrubs: you hear the song go past. "
            "The strip below is the song's sections: click one to choose it, drag the lines between "
            "them to resize, right-click for more."
        )

    def beat_at(self, x: int) -> float:
        return max(0.0, (x + self.offset) / self.px_per_beat)

    def x_of(self, beat: float) -> int:
        return int(beat * self.px_per_beat) - self.offset

    def snap_division(self) -> int:
        """What section edges snap to at this zoom: bar, beat or finer.

        Sections used to snap to whole bars only, which cannot express a
        chorus that starts on beat 3 or a half-bar turnaround. Zoomed out it
        is still bars, because that is all you can aim at from there.
        """
        if self.px_per_beat >= 90:
            return 16
        if self.px_per_beat >= 40:
            return 8
        if self.px_per_beat >= 14:
            return 4
        return 0

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), theme.c(theme.BG_DEEP))
        project = self.studio.project
        tm = project.score.tempo_map
        width = self.width()
        ribbon_top = RULER_HEIGHT - 20

        # -- sections ------------------------------------------------------
        for section in project.ordered_sections():
            x0 = self.x_of(section.start_beat)
            x1 = self.x_of(section.end_beat)
            if x1 < 0 or x0 > width:
                continue
            rect = QRect(x0, ribbon_top, max(2, x1 - x0), 19)
            chosen = section.id == self.selected_section
            painter.fillRect(rect, theme.c(section.color, 255 if chosen else 190))
            painter.setPen(QPen(theme.c(theme.ACCENT if chosen else theme.LINE), 1))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
            painter.setPen(theme.c(theme.TEXT if chosen else theme.TEXT_DIM))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
            painter.drawText(
                rect.adjusted(6, 0, -4, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                section.name,
            )

        # -- bars ----------------------------------------------------------
        painter.setFont(theme.mono_font(8))
        bar = max(0, tm.beat_to_bar(self.beat_at(0))[0])
        while True:
            beat = tm.bar_to_beat(bar)
            x = self.x_of(beat)
            if x > width:
                break
            if x >= -60:
                painter.setPen(QPen(theme.c(theme.GRID_BAR), 1))
                painter.drawLine(x, 14, x, ribbon_top - 2)
                painter.setPen(theme.c(theme.TEXT_DIM))
                painter.drawText(x + 3, 12, str(bar + 1))
                if self.px_per_beat > 16:
                    # The notated beat, so 6/8 gets six eighths and not three
                    # quarter-note ticks in the wrong places.
                    sig = tm.signature_at_bar(bar)
                    per_bar = max(1, sig.numerator)
                    unit = 4.0 / max(1, sig.denominator)
                    for sub in range(1, per_bar):
                        sx = self.x_of(beat + sub * unit)
                        painter.setPen(QPen(theme.c(theme.GRID), 1))
                        painter.drawLine(sx, ribbon_top - 8, sx, ribbon_top - 2)
            bar += 1
            if bar > 20000:
                break

        if self._drag is not None:
            # Exactly where it will land, Alt included. The preview used to
            # show the bar line even while Alt put the edge somewhere else.
            preview = (
                self._drag_beat if self._drag_fine
                else sections_mod.snap_beat(tm, self._drag_beat, self.snap_division())
            )
            x = self.x_of(preview)
            painter.setPen(QPen(theme.c(theme.ACCENT), 2))
            painter.drawLine(x, 0, x, RULER_HEIGHT)

        self._draw_range(painter)
        self._draw_loop_band(painter)
        self._draw_punch(painter)
        self._draw_playhead(painter)
        painter.end()

    def _range_preview(self) -> tuple[float, float] | None:
        """The stretch being dragged out, on the grid; None while it is still a click."""
        drag = self._range_drag
        if drag is None or not drag["moved"]:
            return None
        tm = self.studio.project.score.tempo_map
        a, b = sorted(sections_mod.snap_beat(tm, v, self.snap_division()) for v in (drag["beat"], drag["now"]))
        return (a, b) if b - a >= 1e-3 else None

    def _draw_range(self, painter: QPainter) -> None:
        span = self._range_preview() or self.time_range
        if span is None:
            return
        x0, x1 = self.x_of(span[0]), self.x_of(span[1])
        painter.fillRect(x0, 0, max(2, x1 - x0), RULER_HEIGHT - 20, theme.c(theme.TOGGLE_ON, 90))
        for x in (x0, x1 - 1):
            painter.fillRect(x, 0, 2, RULER_HEIGHT, theme.c(theme.TOGGLE_ON))

    #: The strip at the very top where the punch markers sit and are dragged.
    PUNCH_STRIP = 6

    def _draw_punch(self, painter: QPainter) -> None:
        """The punch range: a red bar along the top with a flag at each end."""
        st = self.studio.project.settings
        a, b = float(getattr(st, "punch_in_beat", 0.0)), float(getattr(st, "punch_out_beat", 0.0))
        # Only while Punch is on: faint markers with Punch off read as "this will cut my take short".
        if b - a < 1e-3 or not getattr(st, "punch_enabled", False):
            return
        colour = theme.c("#e5484d", 235)
        x0, x1 = self.x_of(a), self.x_of(b)
        if self._punch_drag is not None:
            edge, beat = self._punch_drag
            x0, x1 = (self.x_of(beat), x1) if edge == "in" else (x0, self.x_of(beat))
        painter.fillRect(x0, 0, max(2, x1 - x0), 4, colour)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(colour))
        for x, d in ((x0, 1), (x1, -1)):
            painter.drawPolygon(QPolygon([QPoint(x, 0), QPoint(x + 7 * d, 0), QPoint(x, 10)]))
            painter.fillRect(x - (1 if d > 0 else 0), 0, 1, RULER_HEIGHT - 20, colour)

    def punch_edge_at(self, x: int, y: float):
        """"in" or "out" when the mouse is on a punch marker's flag, else None."""
        st = self.studio.project.settings
        a, b = float(getattr(st, "punch_in_beat", 0.0)), float(getattr(st, "punch_out_beat", 0.0))
        if b - a < 1e-3 or y > 12 or not getattr(st, "punch_enabled", False):
            return None
        if abs(self.x_of(a) - x) <= self.GRAB + 2:
            return "in"
        if abs(self.x_of(b) - x) <= self.GRAB + 2:
            return "out"
        return None

    #: The loop brace's band along the bottom of the ruler, in pixels.
    BRACE_BAND = 8

    def loop_span(self) -> tuple[float, float] | None:
        """What the brace shows: the playback loop when one is set, else (in Loop
        mode) the section under the playhead -- what Loop and loop-record repeat."""
        pb = getattr(self.studio, "playback", None)
        rng = getattr(pb, "loop_range", None)
        if rng is not None:
            return rng
        if getattr(self.studio.project.settings, "play_mode", "song") != "loop":
            return None
        section = (self.studio.project.section_by_id(self.selected_section) if self.selected_section
                   else self.studio.project.section_at(self.playhead_beat))
        return (section.start_beat, section.end_beat) if section is not None else None

    def _on_brace_band(self, y: float) -> bool:
        return (y >= self.height() - self.BRACE_BAND
                and getattr(self.studio.project.settings, "play_mode", "song") == "loop")

    def _brace_hit(self, x: int):
        """"start" / "end" on an edge of the brace, "move" inside it, else None."""
        span = self.loop_span()
        if span is None:
            return None
        x0, x1 = self.x_of(span[0]), self.x_of(span[1])
        if abs(x - x0) <= self.GRAB:
            return "start"
        if abs(x - x1) <= self.GRAB:
            return "end"
        if x0 < x < x1:
            return "move"
        return None

    def _brace_preview(self) -> tuple[float, float] | None:
        if self._brace_drag is None:
            return None
        kind, origin, (a, b), now = self._brace_drag
        tm = self.studio.project.score.tempo_map
        snap = lambda v: sections_mod.snap_beat(tm, max(0.0, v), self.snap_division())  # noqa: E731
        if kind == "start":
            a = snap(now)
        elif kind == "end":
            b = snap(now)
        elif kind == "move":
            delta = snap(a + (now - origin)) - a
            a, b = a + delta, b + delta
        else:                                          # "new": drawn from origin to here
            a, b = snap(origin), snap(now)
        a, b = sorted((max(0.0, a), max(0.0, b)))
        return (a, b) if b - a >= 1e-3 else None

    def _draw_loop_band(self, painter: QPainter) -> None:
        """The loop brace: an orange band over what Loop repeats. In Loop mode,
        drag its ends to resize it, its middle to move it, and the empty band (or
        Shift+drag anywhere on it) to draw a new one."""
        span = self._brace_preview() or self.loop_span()
        if span is None:
            return
        x0, x1 = self.x_of(span[0]), self.x_of(span[1])
        on = getattr(self.studio.project.settings, "play_mode", "song") == "loop"
        painter.fillRect(x0, self.height() - 7, max(2, x1 - x0), 6, theme.c("#f2a93b", 230 if on else 90))
        painter.fillRect(x0, self.height() - 9, 2, 9, theme.c("#f2a93b", 230 if on else 90))
        painter.fillRect(max(x0, x1 - 2), self.height() - 9, 2, 9, theme.c("#f2a93b", 230 if on else 90))
        painter.setPen(theme.c("#10131a"))
        painter.setFont(QFont("Segoe UI", 6, QFont.Weight.Bold))
        painter.drawText(QRect(x0 + 4, self.height() - 8, max(2, x1 - x0 - 8), 8),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "⟳ LOOP")

    def _draw_playhead(self, painter: QPainter) -> None:
        x = self.x_of(self.playhead_beat)
        if -8 <= x <= self.width() + 8:
            painter.setPen(QPen(theme.c(theme.PLAYHEAD), 1))
            painter.drawLine(x, 0, x, RULER_HEIGHT)
            head = QPolygon([QPoint(x - 5, 0), QPoint(x + 5, 0), QPoint(x, 8)])
            painter.setBrush(QBrush(theme.c(theme.PLAYHEAD)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(head)

    # -- section editing ---------------------------------------------------
    def _on_ribbon(self, y: float) -> bool:
        return y >= RULER_HEIGHT - 20

    def boundary_at(self, x: int):
        """The section edge under the cursor, as (section id, edge), or None."""
        items = self.studio.project.ordered_sections()
        for index, section in enumerate(items):
            if abs(self.x_of(section.end_beat) - x) <= self.GRAB:
                return (section.id, "end")
            # Only the first section offers a start edge. Every other start is
            # the previous section end, and moving one moves both regardless.
            if index == 0 and abs(self.x_of(section.start_beat) - x) <= self.GRAB:
                return (section.id, "start")
        return None

    def mousePressEvent(self, event) -> None:
        x = int(event.position().x())
        beat = self.beat_at(x)
        on_ribbon = self._on_ribbon(event.position().y())
        edge = self.punch_edge_at(x, event.position().y())
        if event.button() == Qt.MouseButton.LeftButton and edge is not None:
            self._punch_drag = (edge, beat)
            self.update()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._on_brace_band(event.position().y()):
            span = self.loop_span() or (beat, beat)
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            kind = "new" if shift else (self._brace_hit(x) or "new")    # Shift: draw a fresh one
            self._brace_drag = (kind, beat, span, beat)
            self.update()
            return
        if event.button() == Qt.MouseButton.LeftButton and on_ribbon:
            grabbed = self.boundary_at(x)
            if grabbed is not None:
                self._drag = grabbed
                self._drag_beat = beat
                self.update()
                return
            section = self.studio.project.section_at(beat)
            if section is not None:
                self.sectionClicked.emit(section.id)
                self._range_drag = {"x": x, "beat": beat, "now": beat, "moved": False, "section": section.id}
                return

        if event.button() != Qt.MouseButton.LeftButton:
            self._scrub_to(beat)
            return
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self._scrubbing = True
            self._scrub_to(beat)
            return
        # A click or a drag: which one shows only once the mouse moves, so the playhead waits for that.
        self._range_drag = {"x": x, "beat": beat, "now": beat, "moved": False, "section": ""}

    def _scrub_to(self, beat: float) -> None:
        """Move the playhead, and sound what is under it.

        Only while stopped: scrubbing over the top of playback is a muddle,
        and the seek alone is what you want if the song is already running.
        """
        self.seek.emit(beat)
        if not self._scrubbing:
            return
        # Heard either way: a grain while stopped, play on from there while playing.
        self.studio.playback.scrub_to(beat, owner=self)

    def mouseMoveEvent(self, event) -> None:
        x = int(event.position().x())
        if self._punch_drag is not None:
            self._punch_drag = (self._punch_drag[0], self.beat_at(x))
            self.update()
            return
        if self._brace_drag is not None:
            kind, origin, span, _now = self._brace_drag
            self._brace_drag = (kind, origin, span, self.beat_at(x))
            self.update()
            return
        if self._range_drag is not None:
            drag = self._range_drag
            drag["now"] = self.beat_at(x)
            drag["moved"] = drag["moved"] or abs(x - drag["x"]) >= DRAG_THRESHOLD
            self.update()
            return
        # A drag or scrub in progress comes before the hover cursors: the pointer dipping
        # into the brace band or onto a punch flag must not freeze it.
        if self._drag is not None:
            self._drag_beat = self.beat_at(x)
            self._drag_fine = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            self.update()
            return
        if self._scrubbing and (event.buttons() & Qt.MouseButton.LeftButton):
            self._scrub_to(self.beat_at(x))
            return
        if self._on_brace_band(event.position().y()):
            hit = self._brace_hit(x)
            self.setCursor(Qt.CursorShape.SplitHCursor if hit in ("start", "end")
                           else Qt.CursorShape.OpenHandCursor if hit == "move"
                           else Qt.CursorShape.CrossCursor)
            return
        if self.punch_edge_at(x, event.position().y()) is not None:
            self.setCursor(Qt.CursorShape.SplitHCursor)
            return
        on_ribbon = self._on_ribbon(event.position().y())
        if on_ribbon and self.boundary_at(x) is not None:
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif on_ribbon:
            self.unsetCursor()               # the ribbon body selects sections
        else:
            self.setCursor(Qt.CursorShape.IBeamCursor)     # drag to choose a stretch

    def mouseReleaseEvent(self, event) -> None:
        if self._brace_drag is not None:
            span = self._brace_preview()
            self._brace_drag = None
            if span is not None and getattr(self.studio, "playback", None) is not None:
                self.studio.playback.loop(*span)          # the single source of truth
            self.update()
            return
        if self._punch_drag is not None:
            edge, beat = self._punch_drag
            self._punch_drag = None
            st = self.studio.project.settings
            fine = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
            if not fine:
                beat = sections_mod.snap_beat(self.studio.project.score.tempo_map, beat,
                                              self.snap_division())
            a, b = (beat, st.punch_out_beat) if edge == "in" else (st.punch_in_beat, beat)
            self.studio.set_punch_range(a, b, enabled=True)
            self.update()
            return
        if self._range_drag is not None:
            self._finish_range_drag()
            return
        if self._scrubbing:
            self._scrubbing = False
            self.studio.playback.scrub_end(self)
            return
        if self._drag is None:
            return
        section_id, edge = self._drag
        self._drag = None
        self.unsetCursor()
        fine = self._drag_fine or bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        self._drag_fine = False
        if self.studio.move_section_boundary(
            section_id, edge, self._drag_beat,
            snap=not fine, division=self.snap_division(),
        ):
            self.sectionsChanged.emit()
        self.update()

    def _finish_range_drag(self) -> None:
        drag, span = self._range_drag, self._range_preview()
        self._range_drag = None
        if span is not None:
            self.rangeChosen.emit(*span)
        elif drag["section"]:
            section = self.studio.project.section_by_id(drag["section"])
            if section is not None:
                self.rangeChosen.emit(section.start_beat, section.end_beat)
        else:
            self.rangeCleared.emit()
            self.seek.emit(drag["beat"])
            # While playing, play on from there. Silent while stopped: a click is not a scrub.
            self.studio.playback.scrub_to(drag["beat"], owner=self, listen=False)
            self.studio.playback.scrub_end(self)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        beat = self.beat_at(int(event.position().x()))
        section = self.studio.project.section_at(beat)
        if section is not None:
            self.sectionDoubleClicked.emit(section.id)

    def contextMenuEvent(self, event) -> None:
        beat = self.beat_at(int(event.pos().x()))
        project = self.studio.project
        section = project.section_at(beat)
        menu = QMenu(self)

        if section is not None:
            menu.addAction("Rename...", lambda: self._rename(section.id))
            menu.addAction(
                "Split here",
                lambda: self._act(
                    self.studio.split_section, section.id, beat, True,
                    self.snap_division(),
                ),
            )
            menu.addAction(
                "Bar 1 starts here",
                lambda: self._act(self.studio.set_bar_origin, beat),
            )
            merge = menu.addAction(
                "Merge with the next one",
                lambda: self._act(self.studio.merge_section, section.id),
            )
            merge.setEnabled(sections_mod.neighbours(project, section)[1] is not None)
            menu.addSeparator()
            menu.addAction(
                "Add a section after this",
                lambda: self._act(self.studio.add_section, section.id),
            )
            menu.addAction(
                "Delete",
                lambda: self._act(self.studio.delete_section, section.id),
            )
        else:
            menu.addAction(
                "Add a section", lambda: self._act(self.studio.add_section, None)
            )
        menu.addSeparator()
        st = project.settings
        punch_in = menu.addAction("Punch in here", lambda: self._set_punch(beat, None))
        punch_in.setToolTip("Recording with Punch on starts here (after the count-in)")
        punch_out = menu.addAction("Punch out here", lambda: self._set_punch(None, beat))
        punch_out.setToolTip("Recording with Punch on stops here by itself")
        if section is not None:
            whole = menu.addAction("Punch this section",
                                   lambda: self.studio.set_punch_range(section.start_beat, section.end_beat))
            whole.setToolTip("Record only this section when Punch is on")
        if getattr(st, "punch_enabled", False):
            off = menu.addAction("Punch off", lambda: self.studio.set_punch_enabled(False))
            off.setToolTip("Record from the playhead again (Shift+P)")
        pb = getattr(self.studio, "playback", None)
        if pb is not None:
            menu.addSeparator()
            if section is not None:
                lp = menu.addAction("Loop this section", lambda: pb.loop(section.start_beat, section.end_beat))
                lp.setToolTip("Set the loop brace to this section and switch to Loop")
            if pb.loop_range is not None:
                clear = menu.addAction("Clear the loop brace", lambda: (pb.clear_loop(), self.update()))
                clear.setToolTip("Loop follows the section under the playhead again")
        menu.setToolTipsVisible(True)
        menu.exec(event.globalPos())

    def _set_punch(self, start, end) -> None:
        st = self.studio.project.settings
        tm = self.studio.project.score.tempo_map
        a = st.punch_in_beat if start is None else sections_mod.snap_beat(tm, start, self.snap_division())
        b = st.punch_out_beat if end is None else sections_mod.snap_beat(tm, end, self.snap_division())
        if b <= a:                                   # one marker placed past the other: a bar's range
            bar = tm.beats_per_bar(0)
            a, b = (a, a + bar) if end is None else (b - bar, b)
        self.studio.set_punch_range(a, b)
        self.update()

    def _act(self, fn, *args) -> None:
        if fn(*args):
            self.sectionsChanged.emit()
        self.update()

    def _rename(self, section_id: str) -> None:
        section = self.studio.project.section_by_id(section_id)
        if section is None:
            return
        name, ok = QInputDialog.getText(
            self, "Rename section", "Name:", text=section.name
        )
        if ok and self.studio.rename_section(section_id, name):
            self.sectionsChanged.emit()
            self.update()


# ==========================================================================
# Lanes
# ==========================================================================
class LanesCanvas(QWidget):
    """Clip rectangles with waveforms, one lane per track -- and every gesture
    that edits them.

    Drag a clip to move it (onto another part too), drag its edges to trim,
    drag the small squares on its top corners to fade it. Ctrl-drag copies,
    Alt turns snapping off. With a track's take lanes open, drag across a take
    to use that stretch of it; with automation showing, click to add points
    and drag them about. Every gesture previews while the button is down and
    commits once on release, so one gesture is one undo step.
    """

    seek = Signal(float)
    clipSelected = Signal(str)
    clipActivated = Signal(str)
    #: Right-click > Clip settings...: open the Clip panel for this clip.
    clipSettingsRequested = Signal(str)
    arrangeRequested = Signal(str)           # a take's clip: Arrange my melody from it
    zoomRequested = Signal(float, float)     # factor, anchor beat
    heightZoomRequested = Signal(float)      # every track's height, by this factor
    #: The bottom edge of a track's lane was grabbed / dragged / let go: (track id, screen y, Alt held).
    heightEdgePressed = Signal(str, float, bool)
    heightEdgeMoved = Signal(float)
    heightEdgeReleased = Signal()
    #: The left button was let go after a press on the lanes (take lanes held still until then).
    pressReleased = Signal()
    #: Double-click on that edge: collapse or expand the track (Alt: every track).
    heightEdgeToggled = Signal(str, bool)
    #: A press landed on a different part's lane. Setting `selected_track`
    #: alone moved what the Parts menu and Split act on while the header
    #: highlight, the Takes panel and the FX rack stayed on the old part.
    trackSelected = Signal(str)
    #: A pattern block was picked up (pattern id) / double-clicked to edit.
    patternSelected = Signal(str)
    patternActivated = Signal(str)
    #: A step pattern dragged from the Steps tab and let go here: (rack id, beat).
    stepPatternDropped = Signal(str, float)
    #: Dragging across empty space chose a stretch of the song / a press let it go.
    rangeChosen = Signal(float, float)
    rangeCleared = Signal()
    #: The chosen stretch (set by ArrangementView), or None.
    time_range: tuple[float, float] | None = None
    #: Audio files dragged in from outside: (paths, the lane's track id or "", beat).
    audioFilesDropped = Signal(list, str, float)

    TIPS = {
        "warp": "Warp marker: drag to move this moment of the audio (the audio either side stretches) "
                "· right-click to remove it",
        "warp_strip": "Warp strip: double-click to add a marker here",
        "body": "Drag to move, onto another part too · Ctrl-drag to copy · hold Alt once moving: no "
                "snapping · Alt-drag from the start: slide the audio inside the clip · double-click to "
                "tune · right-click for more",
        "start": "Drag to trim the start of this clip",
        "end": "Drag to trim the end of this clip",
        "fade_in": "Drag to set the fade-in",
        "fade_out": "Drag to set the fade-out",
        "take": "Drag across this take to use that stretch of it in the song · click to use it "
                "for the piece of the comp you clicked · double-click to use all of it",
        "auto": "Click to add a point · drag points to move them (Shift: up and "
                "down only) · right-click a point to delete it",
        "pattern": "Drag to move · drag the right edge to loop it for longer · "
                   "double-click to edit it in Beat Box · right-click for more",
        "pattern_end": "Drag to make this block loop for longer, or cut it short",
        "paint": "Click to paint the chosen pattern here",
        "height": "Drag to resize this track (Alt: every track). Double-click to collapse.",
        "": "Click to move the playhead · drag to choose a part of the song, and the clips in it",
    }

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.px_per_beat = 28.0
        self.playhead_beat = 0.0
        self.selected: set[str] = set()
        self._primary = ""
        self.selected_track = ""
        self.selected_section = ""
        self._peaks: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._drag: dict | None = None
        self._hover = None
        #: The pattern a click on a beat track paints -- FL's playlist brush.
        self.brush_pattern = ""
        #: Selected pattern blocks, kept apart from the audio selection on
        #: purpose: selected_ids() filters against project.clips, so it would
        #: silently drop them and every audio gesture would then ignore them.
        self.selected_patterns: set[str] = set()
        self.setMouseTracking(True)
        # Replaced as the mouse moves over clips, edges and fades.
        self.setToolTip(self.TIPS[""])
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)                 # step patterns from the Steps tab

    # -- step patterns dropped from the Steps tab ------------------------------
    STEP_MIME = "application/x-strata-step-pattern"

    def _accepts(self, data) -> bool:
        from .audio_import import audio_paths

        return data.hasFormat(self.STEP_MIME) or bool(audio_paths(data))

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._accepts(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if self._accepts(event.mimeData()):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def track_at_y(self, y: int) -> str:
        for track, top, height in self.lane_rects():
            if top <= y < top + height:
                return track.id
        return ""

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt naming
        data = event.mimeData()
        if not data.hasFormat(self.STEP_MIME):
            from .audio_import import audio_paths

            files = audio_paths(data)
            if not files:
                return super().dropEvent(event)
            # WAVs from Explorer: onto the lane under the mouse, at the beat under it.
            pos = event.position()
            self.audioFilesDropped.emit([str(p) for p in files], self.track_at_y(int(pos.y())),
                                        self.snap(self.beat_at(int(pos.x()))))
            event.acceptProposedAction()
            return
        rack_id = bytes(data.data(self.STEP_MIME)).decode()
        self.stepPatternDropped.emit(rack_id, self.snap(self.beat_at(int(event.position().x()))))
        event.acceptProposedAction()

    # -- selection ---------------------------------------------------------
    @property
    def selected_clip(self) -> str:
        """The clip the inspector and pitch editor are showing."""
        return self._primary

    @selected_clip.setter
    def selected_clip(self, clip_id: str) -> None:
        self._primary = clip_id or ""
        if not clip_id:
            self.selected = set()
        elif clip_id not in self.selected:
            self.selected = {clip_id}

    def selected_ids(self) -> list[str]:
        """The selection in song order, minus anything that no longer exists."""
        clips = [c for c in self.studio.project.clips if c.id in self.selected]
        self.selected = {c.id for c in clips}
        if self._primary not in self.selected:
            self._primary = clips[0].id if clips else ""
        return [c.id for c in sorted(clips, key=lambda c: c.start_beat)]

    def select(self, clip_ids, primary: str = "") -> None:
        ids = list(clip_ids)
        had = bool(self.selected)
        self.selected = set(ids)
        self._primary = primary if primary in self.selected else (ids[0] if ids else "")
        # Clearing a selection is announced too (as ""), so the Clip drawer can close.
        if self._primary or had:
            self.clipSelected.emit(self._primary)
        self.update()

    # -- geometry ----------------------------------------------------------
    def total_beats(self) -> float:
        return max(16.0, self.studio.project.end_beat() + 32.0)

    def lane_rects(self) -> list[tuple[Track, int, int]]:
        """(part, top, height of its own lane) -- take lanes sit underneath."""
        out, y = [], 0
        project = self.studio.project
        for track in project.tracks:
            out.append((track, y, lane_height(track)))
            y += row_height(project, track)
        return out

    def take_lanes(self) -> list[tuple[Track, object, int]]:
        """(part, take, top) for every take lane that is open."""
        out, y = [], 0
        project = self.studio.project
        for track in project.tracks:
            lane_y = y + lane_height(track)
            if takes_shown(track):
                for take, _folder in lane_takes(project, track):
                    out.append((track, take, lane_y))
                    lane_y += take_lane_height(track)
            y += row_height(project, track)
        return out

    def lane_of(self, track_id: str):
        for track, top, height in self.lane_rects():
            if track.id == track_id:
                return top, height
        return None

    def recording_lane_of(self, track_id: str):
        """(top, height) of the lane the take being recorded on this track fills: a new take lane under
        the track's others ("Take 4"), there from the first moment. Else the track's own lane."""
        project = self.studio.project
        for track, top, height in self.lane_rects():
            if track.id != track_id:
                continue
            if track_id not in RECORDING_TAKES:
                return top, height
            lane_h = take_lane_height(track)
            return top + height + len(lane_takes(project, track)) * lane_h, lane_h
        return None

    def height_edge_at(self, y: int):
        """The track whose lane's bottom edge is under this height (a resize handle), or None.

        Only the gap between two rows' clips counts (clip_rect leaves 4 px under a clip and 2 px over the
        next): a wider band took the bottom of the warp-marker strip and the fade squares on the next
        track's clips."""
        for track, top, height in self.lane_rects():
            edge = top + height
            if edge - 3 <= y <= edge + 1:
                return track
        return None

    def row_at(self, y: int):
        """(part, take) under a height; take is None on the track's own lane."""
        for track, take, top in self.take_lanes():
            if top <= y < top + take_lane_height(track):
                return track, take
        for track, top, height in self.lane_rects():
            if top <= y < top + height:
                return track, None
        return None, None

    def _paint_song_end(self, painter, visible) -> None:
        """A quiet line where the song ends; past it the lanes go on, a little darker."""
        end = self.studio.project.end_beat()
        if end <= 0:
            return
        x = self.x_of(end)
        if x > visible.right():
            return
        if x < visible.right():
            painter.fillRect(max(x, visible.left()), visible.top(), visible.right() - max(x, visible.left()) + 1,
                             visible.height(), theme.c(theme.BG_DEEP, 110))
        pen = QPen(theme.c(theme.TEXT_FAINT, 120), 1, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(x, visible.top(), x, visible.bottom())

    def recompute_size(self) -> None:
        project = self.studio.project
        height = sum(row_height(project, t) for t in project.tracks) or 120
        self.setMinimumSize(int(self.total_beats() * self.px_per_beat) + 40, height)
        # At least as wide as the view: the lanes used to stop short of the window's edge, leaving a
        # darker band to the right of a short song.
        view = self.parentWidget()
        width = max(self.minimumWidth(), view.width() if view is not None else 0)
        self.resize(width, self.minimumHeight())

    def x_of(self, beat: float) -> int:
        return int(beat * self.px_per_beat)

    def beat_at(self, x: int) -> float:
        return max(0.0, x / self.px_per_beat)

    def clip_rect(self, clip: Clip, track: Track, y: int, height: int) -> QRect:
        project = self.studio.project
        x0 = self.x_of(clip.start_beat)
        x1 = self.x_of(project.clip_end_beat(clip))
        return QRect(x0, y + 2, max(3, x1 - x0), height - 5)

    def rect_of(self, clip: Clip) -> QRect | None:
        lane = self.lane_of(clip.track_id)
        track = self.studio.project.track_by_id(clip.track_id)
        if lane is None or track is None:
            return None
        return self.clip_rect(clip, track, *lane)

    def pattern_rect(self, placement, y: int, height: int) -> QRect:
        x0 = self.x_of(placement.start_beat)
        x1 = self.x_of(placement.end_beat)
        return QRect(x0, y + 2, max(3, x1 - x0), height - 5)

    def pattern_rect_of(self, placement) -> QRect | None:
        lane = self.lane_of(placement.track_id)
        return None if lane is None else self.pattern_rect(placement, *lane)

    def pattern_clip_at(self, point: QPoint):
        """(placement, track) under the point; placement is None on an empty lane."""
        for track, y, height in self.lane_rects():
            if not (y <= point.y() < y + height):
                continue
            for placement in reversed(self.studio.project.pattern_clips_on(track.id)):
                if self.pattern_rect(placement, y, height).contains(point):
                    return placement, track
            return None, track
        return None, None

    def pattern_zone(self, rect: QRect, point: QPoint) -> str:
        grab = max(2, min(EDGE_GRAB, rect.width() // 4))
        return "pattern_end" if abs(point.x() - rect.right()) <= grab else "pattern"

    def beat_unit(self, beat: float = 0.0) -> float:
        """The notated beat at this point of the song, in quarter-note beats.

        The same arithmetic the ruler draws its ticks with, so 6/8 is six
        eighths and 2/2 is two halves. Everything the lanes draw and snap to
        is built from this, or the grid, the ruler and the snap targets end up
        in three different places (they did in 6/8, 7/8, 12/8 and 2/2).
        """
        tm = self.studio.project.score.tempo_map
        sig = tm.signature_at_bar(tm.beat_to_bar(max(0.0, beat))[0])
        return 4.0 / max(1, sig.denominator)

    def grid_step(self, beat: float = 0.0) -> float:
        """Snap resolution in beats. It follows the zoom, like a DAW's grid."""
        unit = self.beat_unit(beat)
        if self.px_per_beat >= 90:
            return unit / 4.0
        if self.px_per_beat >= 40:
            return unit / 2.0
        if self.px_per_beat >= 14:
            return unit
        return 0.0                                  # whole bars

    def snap(self, beat: float, free: bool = False) -> float:
        if free:
            return max(0.0, beat)
        step = self.grid_step(beat)
        if step == 0.0:
            return sections_mod.snap_beat(self.studio.project.score.tempo_map, beat, 0)
        return max(0.0, round(beat / step) * step)

    @staticmethod
    def fade_curve_points(x0: int, x1: int, top: int, bottom: int, shape: str, rising: bool,
                          steps: int = 24) -> list[QPoint]:
        """The fade's gain curve across x0..x1 (gain 1 at ``top``), from the renderer's own ramp, so what
        is drawn is what is heard."""
        from ..dsp.render import _ramp

        curve = _ramp(max(2, steps), shape or "linear", rising)
        span = max(1, x1 - x0)
        height = bottom - top
        return [QPoint(int(x0 + span * i / (len(curve) - 1)), int(bottom - height * float(g)))
                for i, g in enumerate(curve)]

    def _paint_fade_curve(self, painter: QPainter, x0: int, x1: int, rect: QRect, shape: str,
                          rising: bool) -> None:
        from PySide6.QtGui import QPolygon

        points = self.fade_curve_points(x0, x1, rect.top(), rect.bottom(), shape, rising)
        quiet = QPolygon([QPoint(x0, rect.top()), *points, QPoint(x1, rect.top())])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(theme.c(theme.BG_DEEP, 120))
        painter.drawPolygon(quiet)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(theme.c(theme.TEXT, 170), 1))
        painter.drawPolyline(QPolygon(points))

    def _paint_crossfades(self, painter: QPainter, track: Track, y: int, height: int, visible: QRect) -> None:
        """Where two audible clips on a lane overlap: an X of their two fade curves over the overlap."""
        project = self.studio.project
        clips = sorted((c for c in project.clips_on(track.id) if not c.mute), key=lambda c: c.start_beat)
        for left, right in zip(clips, clips[1:]):
            end = project.clip_end_beat(left)
            if right.start_beat >= end or project.clip_end_beat(right) <= end:
                continue                       # no overlap, or a layer inside the other
            x0, x1 = self.x_of(right.start_beat), self.x_of(end)
            if x1 - x0 < 4 or x1 < visible.left() or x0 > visible.right():
                continue
            band = QRect(x0, y + 2, x1 - x0, height - 5)
            painter.fillRect(band, theme.c(theme.BG_DEEP, 90))
            from PySide6.QtGui import QPolygon

            out = self.fade_curve_points(x0, x1, band.top(), band.bottom(),
                                         getattr(left, "fade_out_shape", "linear"), rising=False)
            into = self.fade_curve_points(x0, x1, band.top(), band.bottom(),
                                          getattr(right, "fade_in_shape", "linear"), rising=True)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(theme.c(theme.TEXT, 210), 1))
            painter.drawPolyline(QPolygon(out))
            painter.drawPolyline(QPolygon(into))

    def _fade_x(self, clip: Clip) -> tuple[int, int]:
        tm = self.studio.project.score.tempo_map
        start_t, end_t = clip_edit.span_seconds(self.studio.project, clip)
        return (self.x_of(tm.time_to_beat(start_t + clip.fade_in)),
                self.x_of(tm.time_to_beat(max(start_t, end_t - clip.fade_out))))

    def _handles(self, clip: Clip, rect: QRect) -> tuple[int, int]:
        fade_in_x, fade_out_x = self._fade_x(clip)
        return (max(fade_in_x, rect.left() + 4), min(fade_out_x, rect.right() - 4))

    def clip_zone(self, clip: Clip, rect: QRect, point: QPoint) -> str:
        """Which part of a clip the mouse is on: fades, edges or the body."""
        if rect.width() > 4 * FADE_GRAB and point.y() <= rect.top() + FADE_GRAB + 3:
            hx_in, hx_out = self._handles(clip, rect)
            if abs(point.x() - hx_in) <= FADE_GRAB:
                return "fade_in"
            if abs(point.x() - hx_out) <= FADE_GRAB:
                return "fade_out"
        grab = max(2, min(EDGE_GRAB, rect.width() // 4))
        if abs(point.x() - rect.left()) <= grab:
            return "start"
        if abs(point.x() - rect.right()) <= grab:
            return "end"
        return "body"

    # -- automation geometry -------------------------------------------------
    @staticmethod
    def auto_y(param: str, value: float, top: int, height: int) -> int:
        low, high, _ = AUTOMATION_PARAMS[param]
        frac = (value - low) / (high - low)
        return int(top + 4 + (1.0 - frac) * (height - 9))

    @staticmethod
    def auto_value(param: str, y: int, top: int, height: int) -> float:
        low, high, _ = AUTOMATION_PARAMS[param]
        frac = 1.0 - (y - top - 4) / max(1.0, height - 9.0)
        return low + min(max(frac, 0.0), 1.0) * (high - low)

    def auto_point_at(self, track: Track, top: int, height: int, point: QPoint) -> int:
        param = track.automation_view
        if param not in AUTOMATION_PARAMS:
            return -1
        for index, p in enumerate(track.automation.get(param, [])):
            if (abs(self.x_of(p.beat) - point.x()) <= 5
                    and abs(self.auto_y(param, p.value, top, height) - point.y()) <= 5):
                return index
        return -1

    # -- painting ----------------------------------------------------------
    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), theme.c(theme.BG_DEEP))
        project = self.studio.project
        tm = project.score.tempo_map
        visible = event.rect()

        self._paint_sections(painter, visible)
        self._paint_grid(painter, visible, tm)
        self._paint_song_end(painter, visible)

        for track, y, height in self.lane_rects():
            full = row_height(project, track)
            if y + full < visible.top() or y > visible.bottom():
                continue
            if track.id == self.selected_track:
                painter.fillRect(0, y, self.width(), height, theme.c(theme.BG, 120))
            painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
            painter.drawLine(0, y + height - 1, self.width(), y + height - 1)
            self._paint_reference(painter, track, y, height, visible)
            # Muted clips first, so the clips you hear are drawn over them: a take that recording
            # muted under a newer one showed its "MUTED" label through the audible clip on top.
            for clip in sorted(project.clips_on(track.id), key=lambda c: not c.mute):
                self._paint_clip(painter, clip, track, y, height, visible)
            self._paint_crossfades(painter, track, y, height, visible)
            for placement in project.pattern_clips_on(track.id):
                self._paint_pattern_clip(painter, placement, track, y, height, visible)
            if track.automation_view in AUTOMATION_PARAMS:
                self._paint_automation(painter, track, y, height)
            self._paint_empty_hint(painter, track, y, height, visible)

        for track, take, top in self.take_lanes():
            if top + take_lane_height(track) < visible.top() or top > visible.bottom():
                continue
            self._paint_take_lane(painter, track, take, top, visible)

        if self.time_range is not None:
            x0, x1 = self.x_of(self.time_range[0]), self.x_of(self.time_range[1])
            painter.fillRect(x0, 0, max(2, x1 - x0), self.height(), theme.c(theme.TOGGLE_ON, 30))
            for x in (x0, x1 - 1):
                painter.fillRect(x, 0, 1, self.height(), theme.c(theme.TOGGLE_ON, 170))
        self._paint_ghosts(painter, visible)
        self._paint_drag(painter)
        self._paint_recording(painter, visible)
        self._paint_playhead(painter)
        painter.end()

    # -- the co-writer's ideas, before they are kept ---------------------------
    #: [{"track_id", "label", "colour", "notes": [(start, end, pitch)]}] (ui/arrange_cowriter.py).
    ghost_items: list = []

    def set_ghost(self, items) -> None:
        self.ghost_items = list(items or [])
        self.update()

    def _paint_ghosts(self, painter, visible) -> None:
        """Each idea drawn on the track it would land on: translucent notes with a dashed
        edge, scaled to that lane's height, and a label for one that makes a new track."""
        if not self.ghost_items:
            return
        for k, item in enumerate(self.ghost_items):
            where = self.lane_of(item.get("track_id", ""))
            notes = item.get("notes") or []
            if where is None or not notes:
                continue
            top, height = where
            pitches = [p for _a, _b, p in notes]
            lo, hi = min(pitches) - 1, max(pitches) + 1
            band = max(8, height - 22)
            colour = QColor(item.get("colour") or theme.ACCENT)
            fill = QColor(colour)
            fill.setAlpha(150)
            row_h = max(2, min(6, band // max(1, hi - lo)))
            first_x = None
            for a, b, p in notes:
                x0, x1 = self.x_of(a), self.x_of(b)
                if x1 < visible.left() or x0 > visible.right():
                    continue
                y = top + 14 + int((hi - p) / max(1, hi - lo) * (band - row_h))
                rect = QRect(x0, y, max(3, x1 - x0 - 1), row_h)
                painter.fillRect(rect, fill)
                painter.setPen(QPen(colour, 1, Qt.PenStyle.DashLine))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
                first_x = x0 if first_x is None else min(first_x, x0)
            label = item.get("label", "")
            if label and first_x is not None:
                # Stacked, one line per idea on this lane, on a dark chip so notes never hide it.
                line = sum(1 for other in self.ghost_items[:k]
                           if other.get("label") and other.get("track_id") == item.get("track_id"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
                width = painter.fontMetrics().horizontalAdvance(label) + 8
                chip = QRect(first_x + 2, top + 3 + 14 * line, width, 13)
                painter.fillRect(chip, theme.c(theme.BG_DEEP, 220))
                painter.setPen(colour)
                painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, label)

    EMPTY_HINTS = {
        "voice": "🎤  Press ● to record your first take",
        "instrument": "🎹  Write notes in the Notes tab, or play your keyboard",
        "beat": "🥁  Pick a drum pattern, then click here",
    }

    def _paint_empty_hint(self, painter: QPainter, track: Track, y: int, height: int, visible: QRect) -> None:
        """An empty lane says what goes on it -- vocal and instrument tracks look different from the start."""
        project = self.studio.project
        if project.clips_on(track.id) or project.pattern_clips_on(track.id):
            return
        if getattr(self.studio, "recording", False):
            return                  # "press record" under the take being recorded reads as a glitch
        part = project.part_for_track(track)
        if getattr(track, "kind", "voice") != "beat" and part is not None and part.notes:
            return                  # the written notes already fill the lane: no text over them
        text = self.EMPTY_HINTS.get(getattr(track, "kind", "voice"), "")
        if not text:
            return
        x = max(visible.left(), 0) + 10
        painter.setPen(theme.c(theme.TEXT_FAINT if hasattr(theme, "TEXT_FAINT") else theme.TEXT_DIM))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(QRect(x, y + 4, max(200, visible.width() - 20), height - 8),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    @staticmethod
    def _hidden(rect: QRect, visible: QRect) -> bool:
        """Whether a rectangle falls outside the strip Qt asked us to repaint.

        The canvas is the whole song's pixel width inside a scroll area, so the
        old test against self.width() rejected nothing: the 30 Hz playhead tick
        asks for a 7 px strip and still repainted every clip's waveform across
        the whole song (measured 28 ms a tick at 28 px/beat, 82 ms at 120,
        against a 33 ms timer).
        """
        return rect.right() < visible.left() or rect.left() > visible.right()

    def _paint_sections(self, painter: QPainter, visible: QRect) -> None:
        for section in self.studio.project.ordered_sections():
            x0, x1 = self.x_of(section.start_beat), self.x_of(section.end_beat)
            if x1 < visible.left() or x0 > visible.right():
                continue
            if section.id == self.selected_section:
                painter.fillRect(x0, 0, x1 - x0, self.height(), theme.c(section.color, 46))
                if getattr(self.studio.project.settings, "play_mode", "song") == "loop":
                    # The loop: what Play repeats, plainly marked over every lane.
                    painter.fillRect(x0, 0, x1 - x0, self.height(), theme.c("#f2a93b", 22))
                    painter.setPen(QPen(theme.c("#f2a93b", 220), 2))
                    painter.drawLine(x0, 0, x0, self.height())
                    painter.drawLine(x1, 0, x1, self.height())
            painter.setPen(QPen(theme.c(section.color, 150), 1))
            painter.drawLine(x0, 0, x0, self.height())

    def _paint_grid(self, painter: QPainter, visible: QRect, tm) -> None:
        bar = max(0, tm.beat_to_bar(self.beat_at(visible.left()))[0])
        while True:
            beat = tm.bar_to_beat(bar)
            x = self.x_of(beat)
            if x > visible.right():
                break
            painter.setPen(QPen(theme.c(theme.GRID_BAR), 1))
            painter.drawLine(x, 0, x, self.height())
            if self.px_per_beat > 14:
                # The notated beat, the same as the ruler's ticks: in 7/8 the
                # old quarter-note arithmetic drew int(3.5) = 3 lines a bar, at
                # positions no ruler tick and no snap step could ever land on.
                sig = tm.signature_at_bar(bar)
                per_bar = max(1, sig.numerator)
                unit = 4.0 / max(1, sig.denominator)
                painter.setPen(QPen(theme.c(theme.GRID), 1))
                for sub in range(1, per_bar):
                    sx = self.x_of(beat + sub * unit)
                    painter.drawLine(sx, 0, sx, self.height())
            bar += 1
            if bar > 20000:
                break

    def _paint_reference(self, painter: QPainter, track: Track, y: int, height: int,
                         visible: QRect) -> None:
        """Ghost the written part behind the audio, so gaps are obvious."""
        part = self.studio.project.part_for_track(track)
        if part is None or not part.notes:
            return
        lo, hi = part.pitch_range()
        span = max(4, hi - lo)
        # Test in beats: two float compares per note, against the x_of() pair
        # and drawRect this used to do for every note of every written part.
        first_beat = self.beat_at(visible.left())
        last_beat = self.beat_at(visible.right())
        # Written notes are drawn solid, in a light tint of the track's colour so a dark or grey track
        # still reads: an instrument track's notes are what it plays; a sung part's are the part to
        # sing (its recording, when there is one, is drawn over them).
        played = getattr(track, "kind", "voice") == "instrument"
        painter.setPen(Qt.PenStyle.NoPen)
        colour = theme.legible(track.color, 185 if played else 170)
        colour.setAlpha(235 if played else 215)
        painter.setBrush(QBrush(colour))
        bar = 4
        for note in part.notes:
            if note.end_beat < first_beat or note.start_beat > last_beat:
                continue
            x0 = self.x_of(note.start_beat)
            x1 = self.x_of(note.end_beat)
            rel = (note.pitch - lo) / span
            ny = y + height - 6 - int(rel * (height - 14))
            painter.drawRoundedRect(x0, ny - 1, max(3, x1 - x0 - 1), bar, 1.5, 1.5)

    def _paint_breaths(self, painter: QPainter, clip: Clip, rect: QRect) -> None:
        """Breaths found in the clip (Vocal tools > Breaths): a mark under each, dim
        where turned down, crossed out where removed."""
        cache = getattr(self.studio, "_breath_cache", None)
        if not cache or rect.width() < 12:
            return
        key = self.studio.renderer._analysis_key(clip) if hasattr(self.studio.renderer, "_analysis_key") else clip.id
        found = cache.get(key)
        if not found:
            return
        tm = self.studio.project.score.tempo_map
        start_s = tm.beat_to_time(clip.start_beat)
        edits = getattr(clip, "breath_edits", {}) or {}
        for b in found:
            x0 = self.x_of(tm.time_to_beat(start_s + b.start))
            x1 = self.x_of(tm.time_to_beat(start_s + b.end))
            if x1 < rect.left() or x0 > rect.right():
                continue
            edit = edits.get(b.key)
            colour = theme.WARN if edit is None else theme.TEXT_FAINT
            band = QRect(max(rect.left(), x0), rect.bottom() - 9, max(2, min(rect.right(), x1) - max(rect.left(), x0)), 5)
            painter.fillRect(band, theme.c(colour, 200 if edit is None else 110))
            if edit is not None and float(edit.get("gain_db", 0.0)) <= -90.0:
                painter.setPen(QPen(theme.c(theme.TEXT, 160), 1))
                painter.drawLine(band.topLeft(), band.bottomRight())

    def _paint_clip(self, painter: QPainter, clip: Clip, track: Track,
                    y: int, height: int, visible: QRect) -> None:
        rect = self.clip_rect(clip, track, y, height)
        if self._hidden(rect, visible):
            return
        hidden_under = clip.mute and clip.id not in self.selected and self._under_audible(clip)
        if hidden_under == "all":
            return              # an older take wholly under the comp: its take lane shows it

        chosen = clip.id in self.selected
        base = QColor(track.color)
        if clip.mute:
            base = base.darker(190)
        painter.fillRect(rect, theme.c(base.name(), 60 if clip.mute else 92))
        painter.setPen(QPen(theme.c(theme.ACCENT if chosen else base.name(),
                                    255 if chosen else 190), 2 if chosen else 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        self._paint_waveform(painter, clip, rect, base, clip.mute, visible)
        if takes_shown(track) and not clip.mute and clip.take_id:
            # The comp row says where each stretch came from: its take's colour,
            # the same as that take lane's header.
            colour = comping_colours(self.studio.project, track.id).get(clip.take_id)
            if colour:
                painter.fillRect(rect.left() + 1, rect.bottom() - 4, max(1, rect.width() - 2), 4,
                                 theme.c(colour, 230))

        self._paint_breaths(painter, clip, rect)
        self._paint_warp(painter, clip, rect, chosen)

        # Fades as their real curves (the renderer's own), the quiet side shaded, a grab square on each.
        if rect.width() > 16:
            fade_in_x, fade_out_x = self._fade_x(clip)
            if fade_in_x > rect.left() + 1:
                self._paint_fade_curve(painter, rect.left(), fade_in_x, rect,
                                       getattr(clip, "fade_in_shape", "linear"), rising=True)
            if fade_out_x < rect.right() - 1:
                self._paint_fade_curve(painter, fade_out_x, rect.right(), rect,
                                       getattr(clip, "fade_out_shape", "linear"), rising=False)
            if rect.width() > 4 * FADE_GRAB:
                shade = 230 if chosen else 110
                for hx in self._handles(clip, rect):
                    painter.fillRect(hx - 3, rect.top() + 1, 7, 7, theme.c(theme.TEXT, shade))

        if hidden_under == "start":
            return              # its label would be written through the audible clip on top
        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(theme.c(theme.TEXT if not clip.mute else theme.TEXT_FAINT))
        label = clip.name or "take"
        badges = []
        if clip.correction.enabled:
            badges.append("PITCH")
        if clip.quantize.enabled:
            badges.append("TIME")
        if getattr(clip, "align_anchors", None):
            badges.append("ALIGNED")
        if warp_mod.warped(clip):
            badges.append("WARP")
        if clip.mute:
            badges.append("MUTED")
        if badges:
            label = f"{label}  ·  {' '.join(badges)}"
        painter.drawText(rect.adjusted(9, 1, -3, 0),
                         Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, label)

    def _under_audible(self, clip: Clip) -> str:
        """For a muted clip: "all" if audible clips on its track cover it, "start" if one covers its
        first beat, else ""."""
        project = self.studio.project
        a, b = clip.start_beat, project.clip_end_beat(clip)
        spans = sorted((c.start_beat, project.clip_end_beat(c)) for c in project.clips_on(clip.track_id)
                       if not c.mute and c.id != clip.id)
        x, start_covered = a, False
        for s0, s1 in spans:
            if s0 <= a + 1e-3 and s1 > a + 1e-3:
                start_covered = True
            if s0 <= x + 1e-3 and s1 > x:
                x = s1
        if x >= b - 1e-3:
            return "all"
        return "start" if start_covered else ""

    def _paint_pattern_clip(self, painter: QPainter, placement, track: Track,
                            y: int, height: int, visible: QRect) -> None:
        """A pattern block, with its hits drawn in miniature and repeats marked.

        Drawn from the pattern itself, so editing a pattern redraws every block
        of it at once -- the shared model, made visible.
        """
        from ..dsp.patterns import positions

        pattern = self.studio.project.pattern_by_id(placement.pattern_id)
        start, length = placement.start_beat, placement.length_beats
        drag = self._drag
        if drag and drag["kind"] == "pmove" and drag["moved"] and placement.id in drag["ids"]:
            start = max(0.0, start + drag["delta"])
            if drag["single"] and drag["target"] != placement.track_id:
                lane = self.lane_of(drag["target"])
                if lane is not None:
                    y, height = lane
        elif drag and drag["kind"] == "presize" and drag["moved"] and drag["clip"] == placement.id:
            length = drag["length"]

        x0, x1 = self.x_of(start), self.x_of(start + length)
        rect = QRect(x0, y + 2, max(3, x1 - x0), height - 5)
        if self._hidden(rect, visible):
            return

        chosen = placement.id in self.selected_patterns
        base = QColor(pattern.color if pattern is not None else track.color)
        if placement.mute:
            base = base.darker(190)
        painter.fillRect(rect, theme.c(base.name(), 50 if placement.mute else 85))
        painter.setPen(QPen(theme.c(theme.ACCENT if chosen else base.name(),
                                    255 if chosen else 200), 2 if chosen else 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        if pattern is not None:
            # Where the pattern loops back round inside a stretched block.
            painter.setPen(QPen(theme.c(theme.TEXT, 70), 1, Qt.PenStyle.DashLine))
            repeat, n = pattern.length_beats, 1
            while repeat > 0 and n * repeat < length - 1e-6:
                x = self.x_of(start + n * repeat)
                painter.drawLine(x, rect.top() + 1, x, rect.bottom() - 1)
                n += 1

            top = rect.top() + 12
            if getattr(pattern, "kind", "drums") == "notes":
                from ..dsp.patterns import note_positions

                played = note_positions(pattern, length)
                if played:
                    lo = min(n[2] for n in played)
                    hi = max(n[2] for n in played)
                    span = max(1, hi - lo)
                    usable = max(4, rect.bottom() - 3 - top)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(theme.c(base.lighter(170).name(), 110 if placement.mute else 230))
                    for a, b, pitch, _vel in played:
                        xa, xb = self.x_of(start + a), self.x_of(start + b)
                        if xb < rect.left() or xa > rect.right():
                            continue
                        y_note = int(top + (hi - pitch) / span * (usable - 3))
                        painter.drawRect(max(rect.left(), xa), y_note, max(2, min(xb, rect.right()) - xa - 1), 3)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                rows = {lane: i for i, lane in enumerate(pattern.lane_ids())}
                row = max(2.0, (rect.bottom() - 3 - top) / max(1, len(rows)))
                painter.setPen(QPen(theme.c(base.lighter(170).name(),
                                            110 if placement.mute else 230), 2))
                for beat, lane, _velocity in positions(pattern, length):
                    x = self.x_of(start + beat)
                    if rect.left() <= x <= rect.right() and lane in rows:
                        mid = int(top + rows[lane] * row + row / 2)
                        painter.drawLine(x, mid - 2, x, mid + 2)

        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(theme.c(theme.TEXT if not placement.mute else theme.TEXT_FAINT))
        label = pattern.name if pattern is not None else "missing pattern"
        if placement.mute:
            label += "  ·  MUTED"
        painter.drawText(rect.adjusted(5, 1, -3, 0),
                         Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, label)

    # -- warp markers (audio follows tempo: core/warp.py) ---------------------
    def warp_marker_xs(self, clip: Clip) -> list[int]:
        """x of each warp marker on screen, in the clip's marker order."""
        if not warp_mod.warped(clip):
            return []
        drag = self._drag
        pins = warp_mod.markers(clip)
        out = []
        for i in self.warp_marker_indexes(clip):
            beat = float(warp_mod.song_beat(clip, pins[i][0]))
            if drag and drag.get("kind") == "warp" and drag["clip"] == clip.id and drag["index"] == i:
                beat = drag["beat"]
            out.append(self.x_of(beat))
        return out

    def warp_marker_indexes(self, clip: Clip) -> list[int]:
        """The markers shown (not the two pinning the take's ends), as marker indexes."""
        return warp_mod.user_markers(clip, clip_edit.take_length(self.studio.project, clip))

    def warp_marker_at(self, clip: Clip, rect: QRect, point: QPoint) -> int:
        if not warp_mod.warped(clip) or point.y() < rect.bottom() - WARP_STRIP:
            return -1
        best, index = 6, -1
        for i, x in zip(self.warp_marker_indexes(clip), self.warp_marker_xs(clip)):
            if abs(x - point.x()) < best:
                best, index = abs(x - point.x()), i
        return index

    def _paint_warp(self, painter: QPainter, clip: Clip, rect: QRect, chosen: bool) -> None:
        if not warp_mod.warped(clip) or rect.height() < 2 * WARP_STRIP:
            return
        strip = QRect(rect.left() + 1, rect.bottom() - WARP_STRIP, rect.width() - 2, WARP_STRIP)
        painter.fillRect(strip, theme.c(theme.BG, 70))
        painter.setPen(Qt.PenStyle.NoPen)
        colour = theme.ACCENT if chosen else theme.TEXT
        painter.setBrush(theme.c(colour, 235 if chosen else 170))
        for x in self.warp_marker_xs(clip):
            if rect.left() - 4 <= x <= rect.right() + 4:
                painter.drawPolygon(QPolygon([QPoint(x - 4, strip.top() + 1), QPoint(x + 4, strip.top() + 1),
                                              QPoint(x, strip.bottom())]))
                painter.fillRect(x, rect.top() + 9, 1, max(0, strip.top() - rect.top() - 9),
                                 theme.c(colour, 60))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_waveform(self, painter: QPainter, clip: Clip, rect: QRect,
                        base: QColor, dimmed: bool,
                        visible: QRect | None = None) -> None:
        buckets = max(1, min(rect.width(), 4000))
        # The source window is part of the key: a trimmed clip must redraw. So is the take:
        # reversing swaps clip.take_id in place and "clips" events do not drop the peaks.
        key = (clip.id, buckets, round(clip.source_start, 4), round(clip.source_end, 4),
               getattr(clip, "take_id", ""))
        peaks = self._peaks.get(key)
        if peaks is None:
            audio = self.studio.renderer.clip_source(clip)
            if audio.size == 0:
                return
            peaks = waveform_peaks(audio, buckets)
            if len(self._peaks) > 400:
                self._peaks.clear()
            self._peaks[key] = peaks
        lows, highs = peaks
        if lows.size == 0:
            return

        mid = rect.center().y() + 4
        half = (rect.height() - 14) / 2.0
        scale = half / max(0.05, float(np.max(np.abs(np.concatenate([lows, highs])))))
        painter.setPen(QPen(theme.c(base.lighter(160).name(), 90 if dimmed else 210), 1))
        left, width = rect.left(), rect.width()
        step = max(1, lows.size // max(1, width))
        first, last = self._bucket_span(lows.size, rect, visible, step)
        if first >= last:
            return
        # numpy does the arithmetic and one drawLines does the drawing: this
        # loop used to be up to 4000 Python-level Qt calls per clip per paint.
        # Integer floor division and truncating astype(int) keep the columns
        # pixel-for-pixel where the per-bucket loop put them.
        index = np.arange(first, last, step)
        xs = (left + index * width // lows.size).tolist()
        if warp_mod.warped(clip) and warp_mod.markers(clip):
            # Drawn along its beat map, so a dragged marker visibly moves its note.
            project = self.studio.project
            take = project.take_by_id(clip.take_id)
            dur = clip.source_duration(take.duration) if take else 0.0
            secs = clip.source_start + (index + 0.5) / lows.size * dur
            beats = np.asarray(warp_mod.song_beat(clip, secs), dtype=np.float64)
            span = max(1e-9, project.clip_end_beat(clip) - clip.start_beat)
            xs = (left + (beats - clip.start_beat) / span * width).astype(int).tolist()
        tops = (mid - highs[index] * scale).astype(int).tolist()
        bottoms = (mid - lows[index] * scale).astype(int).tolist()
        painter.drawLines([QLine(x, top, x, bottom)
                           for x, top, bottom in zip(xs, tops, bottoms)])

    @staticmethod
    def _bucket_span(size: int, rect: QRect, visible: QRect | None,
                     step: int) -> tuple[int, int]:
        """Which peak buckets of `rect` land inside the exposed strip.

        `first` is rounded down to a whole `step` so the columns drawn for a
        narrow repaint are the same ones a full repaint draws -- otherwise the
        waveform shimmered by a pixel as the playhead band swept over it.
        """
        if visible is None:
            return 0, size
        per_pixel = size / max(1, rect.width())
        first = max(0, int((visible.left() - 1 - rect.left()) * per_pixel))
        last = min(size, int((visible.right() + 1 - rect.left()) * per_pixel) + 1)
        return first - first % step, last

    def _paint_take_lane(self, painter: QPainter, track: Track, take, top: int,
                         visible: QRect) -> None:
        """One take, whole, with the stretches the song is using lit up."""
        project = self.studio.project
        tm = project.score.tempo_map
        lane_h = take_lane_height(track)
        painter.fillRect(0, top, self.width(), lane_h, theme.c(theme.BG, 170))
        painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
        painter.drawLine(0, top + lane_h - 1, self.width(), top + lane_h - 1)

        lo_t, hi_t = clip_edit.take_span_seconds(project, take.id)
        x0 = self.x_of(tm.time_to_beat(lo_t))
        x1 = self.x_of(tm.time_to_beat(hi_t))
        rect = QRect(x0, top + 2, max(3, x1 - x0), lane_h - 5)
        base = QColor(comping_colours(project, track.id).get(take.id) or track.color)
        painter.fillRect(rect, theme.c(base.name(), 34))
        # The used spans are song positions, so a clip dragged away from where
        # its take was recorded lights up outside the take's own rectangle --
        # they are cheap fills and are drawn whether or not the take body is.
        for a, b in clip_edit.used_spans(project, track.id, take.id):
            ux0, ux1 = self.x_of(a), self.x_of(b)
            painter.fillRect(QRect(ux0, rect.top(), max(2, ux1 - ux0), rect.height()),
                             theme.c(base.name(), 115))
        if self._hidden(rect, visible):
            return

        latency = take.latency_samples / float(take.sample_rate or 1)
        preroll = float(getattr(take, "preroll", 0.0) or 0.0)
        whole = Clip(id=f"lane:{take.id}", track_id=track.id, take_id=take.id,
                     start_beat=tm.time_to_beat(lo_t), source_start=latency + preroll)
        self._paint_waveform(painter, whole, rect, base, False, visible)

        painter.setPen(QPen(theme.c(base.name(), 170), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect.adjusted(0, 0, -1, -1))
        painter.setFont(QFont("Segoe UI", 7))
        painter.setPen(theme.c(theme.TEXT_DIM))
        painter.drawText(rect.adjusted(4, 0, -2, 0),
                         Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft, take.name)
        # Its rating and flag on the block too, so a good take is spotted along the lane.
        rating = int(getattr(take, "rating", 0) or 0)
        if (rating or getattr(take, "flagged", False)) and rect.width() > 80:
            from . import icons
            from .take_lane_header import STAR

            x = rect.right() - 6
            if getattr(take, "flagged", False):
                x -= 10
                icons.paint(painter, QRect(x, rect.top() + 2, 9, 9), "flag", theme.WARN, filled=True)
            for _k in range(rating):
                x -= 10
                icons.paint(painter, QRect(x, rect.top() + 2, 9, 9), "star", STAR, filled=True)

    def _paint_automation(self, painter: QPainter, track: Track, top: int, height: int) -> None:
        param = track.automation_view
        low, high, neutral = AUTOMATION_PARAMS[param]
        painter.fillRect(0, top, self.width(), height, theme.c(theme.BG_DEEP, 120))
        ny = self.auto_y(param, neutral, top, height)
        painter.setPen(QPen(theme.c(theme.LINE), 1, Qt.PenStyle.DashLine))
        painter.drawLine(0, ny, self.width(), ny)

        points = [(p.beat, p.value) for p in track.automation.get(param, [])]
        live = None
        drag = self._drag
        if (drag and drag["kind"] == "auto" and drag["track"] == track.id
                and drag["param"] == param and 0 <= drag["index"] < len(points)):
            live = (drag["beat"], drag["value"])
            points[drag["index"]] = live
        points.sort()

        colour = theme.WARN if param == "volume" else theme.ACCENT
        painter.setFont(QFont("Segoe UI", 7, QFont.Weight.DemiBold))
        painter.setPen(theme.c(colour))
        # The readable name ("Compressor 1: Threshold"), not the raw key ("fx:slot-...").
        caption = f"{automation_label(self.studio.project, track, param).upper()} AUTOMATION"
        if not points:
            caption += "  ·  click to add a point"
        painter.drawText(QRect(8, top + 2, 400, 14),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, caption)
        if not points:
            return

        coords = [(self.x_of(b), self.auto_y(param, v, top, height)) for b, v in points]
        painter.setPen(QPen(theme.c(colour), 2))
        painter.drawLine(0, coords[0][1], coords[0][0], coords[0][1])
        for (xa, ya), (xb, yb) in zip(coords, coords[1:]):
            painter.drawLine(xa, ya, xb, yb)
        painter.drawLine(coords[-1][0], coords[-1][1], self.width(), coords[-1][1])
        painter.setBrush(QBrush(theme.c(colour)))
        for x, y in coords:
            painter.drawEllipse(QPoint(x, y), 4, 4)
        if live is not None:
            x, y = self.x_of(live[0]), self.auto_y(param, live[1], top, height)
            painter.setPen(theme.c(theme.TEXT))
            painter.drawText(x + 7, max(top + 12, y - 6), _format_automation(param, live[1]))

    def _paint_recording(self, painter: QPainter, visible: QRect) -> None:
        """The take being recorded, drawn as it comes in, on its own new lane under the track.

        Before this nothing appeared until the take ended, so there was no way
        to see the input working -- or to notice a phrase being cut off. Each
        pixel column shows the loudest block landing in it at its true level,
        not stretched to fill the lane, so a too-quiet input looks too quiet.
        The red block grows to the playhead even before (or without) any input
        level arriving: you see the take going in, and a silent one looks silent.
        """
        view = self.studio.recording_view()
        if not view:
            return
        peaks = np.asarray(view["peaks"] or [], dtype=np.float32)
        x0, x1 = self._recording_span(view)
        width = max(1, x1 - x0)
        columns = np.zeros(width, dtype=np.float32)
        if peaks.size and view["frames_per_peak"] > 0:
            px0, px1 = self._peaks_span(view)
            span = max(1, px1 - px0)
            slots = np.minimum(span - 1, np.arange(peaks.size) * span // peaks.size) + (px0 - x0)
            keep = (slots >= 0) & (slots < width)
            np.maximum.at(columns, slots[keep], peaks[keep])

        for track_id in view["tracks"]:
            lane = self.recording_lane_of(track_id)
            if lane is None:
                continue
            top, height = lane
            if track_id in RECORDING_TAKES:
                # The new take's lane, like the others: a strip across.
                painter.fillRect(QRect(visible.left(), top, visible.width(), height), theme.c(theme.BG, 170))
                painter.setPen(QPen(theme.c(theme.LINE_SOFT), 1))
                painter.drawLine(visible.left(), top + height - 1, visible.right(), top + height - 1)
            rect = QRect(x0, top + 2, width, height - 5)
            painter.fillRect(rect, theme.c(theme.RECORD, 50))
            painter.setPen(QPen(theme.c(theme.RECORD), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
            if track_id in RECORDING_TAKES and rect.width() > 40:
                painter.setFont(QFont("Segoe UI", 7))
                painter.setPen(theme.c(theme.TEXT_DIM))
                painter.drawText(rect.adjusted(4, 0, -2, 0), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                                 RECORDING_TAKES[track_id])
            mid = rect.center().y()
            half = max(1.0, (rect.height() - 6) / 2.0)
            painter.setPen(QPen(theme.c(theme.TEXT, 210), 1))
            for x in range(max(visible.left(), x0), min(visible.right(), x0 + width - 1) + 1):
                reach = int(min(1.0, float(columns[x - x0])) * half)
                if reach:
                    painter.drawLine(x, mid - reach, x, mid + reach)

    def _peaks_span(self, view: dict) -> tuple[int, int]:
        """The x range the input levels received so far cover."""
        tm = self.studio.project.score.tempo_map
        seconds = (len(view["peaks"]) * view["frames_per_peak"]
                   / max(1, view["sample_rate"]))
        start_beat = view["start_beat"]
        end_beat = tm.time_to_beat(tm.beat_to_time(start_beat) + seconds)
        return self.x_of(start_beat), self.x_of(end_beat)

    def _recording_span(self, view: dict) -> tuple[int, int]:
        """The x range the take being recorded covers: from where it started to the playhead (or as far
        as its levels reach, if they are ahead of the playhead's last tick)."""
        x0, x1 = self._peaks_span(view)
        start = float(view["start_beat"])
        now = float(getattr(self.studio, "position_beat", start) or start)
        if now > start:
            x1 = max(x1, self.x_of(now))
        return x0, max(x0 + 1, x1)

    def update_recording(self) -> None:
        """Repaint the take being recorded, and nothing else.

        The window ticks this thirty times a second while a take is running,
        and a whole-canvas update() repaints every other track's clips, ghost
        notes and waveforms behind it (36 ms a tick, against a 33 ms timer).
        """
        view = self.studio.recording_view()
        if not view:
            return
        x0, x1 = self._recording_span(view)
        for track_id in view["tracks"]:
            lane = self.recording_lane_of(track_id)
            if lane is not None:
                top, height = lane
                self.update(QRect(x0, top, max(1, x1 - x0) + 1, height))

    def _paint_drag(self, painter: QPainter) -> None:
        drag = self._drag
        if drag is None:
            return
        project = self.studio.project
        kind = drag["kind"]
        accent = theme.ACCENT
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if kind == "band":
            painter.setPen(QPen(theme.c(accent), 1, Qt.PenStyle.DashLine))
            painter.fillRect(drag["rect"], theme.c(accent, 36))
            painter.drawRect(drag["rect"])
        elif kind == "comp":
            for lane_track, take, top in self.take_lanes():
                if take.id != drag["take"]:
                    continue
                a = self.x_of(self.snap(min(drag["a"], drag["b"]), drag.get("free", False)))
                b = self.x_of(self.snap(max(drag["a"], drag["b"]), drag.get("free", False)))
                band = QRect(a, top + 1, max(2, b - a), take_lane_height(lane_track) - 3)
                painter.fillRect(band, theme.c(accent, 80))
                painter.setPen(QPen(theme.c(accent), 1))
                painter.drawRect(band)
        elif kind == "move" and drag["moved"]:
            lanes = {t.id: (top, h) for t, top, h in self.lane_rects()}
            for clip_id in drag["ids"]:
                clip = project.clip_by_id(clip_id)
                if clip is None:
                    continue
                track_id = drag["target"] if drag["single"] else clip.track_id
                top, height = lanes.get(track_id, lanes.get(clip.track_id, (0, 40)))
                width = self.x_of(project.clip_end_beat(clip)) - self.x_of(clip.start_beat)
                rect = QRect(self.x_of(clip.start_beat + drag["delta"]), top + 2,
                             max(3, width), height - 5)
                painter.fillRect(rect, theme.c(accent, 50))
                painter.setPen(QPen(theme.c(accent), 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
            first = project.clip_by_id(drag["clip"])
            if first is not None:
                tm = project.score.tempo_map
                top, _h = lanes.get(drag["target"] if drag["single"] else first.track_id, (0, 0))
                painter.setPen(theme.c(theme.TEXT))
                painter.setFont(theme.mono_font(8))
                painter.drawText(self.x_of(first.start_beat + drag["delta"]) + 3, top + 24,
                                 ("copy to " if drag["copy"] else "")
                                 + tm.format_position(first.start_beat + drag["delta"]))
        elif kind == "trim" and drag["moved"]:
            clip = project.clip_by_id(drag["clip"])
            rect = self.rect_of(clip) if clip else None
            if rect is not None:
                x = self.x_of(drag["beat"])
                if drag["edge"] == "start":
                    x = min(x, rect.right() - 3)
                    new = QRect(x, rect.top(), rect.right() - x, rect.height())
                else:
                    x = max(x, rect.left() + 3)
                    new = QRect(rect.left(), rect.top(), x - rect.left(), rect.height())
                painter.setPen(QPen(theme.c(accent), 2))
                painter.drawRect(new)
        elif kind == "fade" and drag["moved"]:
            clip = project.clip_by_id(drag["clip"])
            rect = self.rect_of(clip) if clip else None
            if rect is not None:
                tm = project.score.tempo_map
                start_t, end_t = clip_edit.span_seconds(project, clip)
                painter.setPen(QPen(theme.c(accent), 2))
                if drag["edge"] == "fade_in":
                    x = self.x_of(tm.time_to_beat(start_t + drag["value"]))
                    painter.drawLine(rect.left(), rect.bottom(), x, rect.top())
                else:
                    x = self.x_of(tm.time_to_beat(end_t - drag["value"]))
                    painter.drawLine(x, rect.top(), rect.right(), rect.bottom())
                painter.setPen(theme.c(theme.TEXT))
                painter.drawText(x + 4, rect.top() + 20, f"{drag['value'] * 1000:.0f} ms")

    def _paint_playhead(self, painter: QPainter) -> None:
        x = self.x_of(self.playhead_beat)
        painter.setPen(QPen(theme.c(theme.PLAYHEAD), 1))
        painter.drawLine(x, 0, x, self.height())

    def invalidate_peaks(self, clip_id: str | None = None) -> None:
        if clip_id is None:
            self._peaks.clear()
        else:
            for key in [k for k in self._peaks if k[0] == clip_id]:
                self._peaks.pop(key, None)
        self.update()

    # -- interaction -------------------------------------------------------
    def clip_at(self, point: QPoint) -> tuple[Clip | None, Track | None]:
        for track, y, height in self.lane_rects():
            if not (y <= point.y() < y + height):
                continue
            # The clip drawn on top: audible clips are painted over muted ones, so a click on a
            # punch-in hit the muted piece of the old take under it (it came later in the list).
            for clip in sorted(reversed(self.studio.project.clips_on(track.id)), key=lambda c: c.mute):
                if self.clip_rect(clip, track, y, height).contains(point):
                    return clip, track
            return None, track
        return None, None

    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        self.setFocus()
        if event.button() != Qt.MouseButton.LeftButton:
            return                              # right-click: contextMenuEvent
        # Selecting another track opens / shuts take lanes, which moves every row below; while
        # the button is down the view waits (see ArrangementView._auto_expand), or a drag that
        # started on track B would drop on track C.
        self._pressed = True
        mods = event.modifiers()
        edge = self.height_edge_at(point.y())
        if edge is None and self.time_range is not None:
            self.rangeCleared.emit()               # any press on the tracks starts something new
        if edge is not None and not mods & Qt.KeyboardModifier.ControlModifier:
            self._drag = {"kind": "height", "track": edge.id}
            self.heightEdgePressed.emit(edge.id, event.globalPosition().y(),
                                        bool(mods & Qt.KeyboardModifier.AltModifier))
            return
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        beat = self.beat_at(point.x())
        track, take = self.row_at(point.y())
        if track is not None and track.id != self.selected_track:
            self.selected_track = track.id
            self.trackSelected.emit(track.id)

        if take is not None:
            self._drag = {"kind": "comp", "track": track.id, "take": take.id,
                          "anchor": point, "a": beat, "b": beat, "free": False}
            self.update()
            return

        if track is not None and track.automation_view in AUTOMATION_PARAMS:
            self._press_automation(track, point, mods)
            return

        if track is not None and mods & Qt.KeyboardModifier.AltModifier:
            # Alt on a comp seam: drag out its crossfade.
            seam = comping.seam_at(self.studio.project, track.id, beat,
                                   tolerance_beats=max(0.25, 8.0 / self.px_per_beat))
            if seam is not None:
                self._drag = {"kind": "seam", "track": track.id, "seam": seam[2],
                              "beat": beat, "anchor": point}
                return
            slipped, _t = self.clip_at(point)
            if slipped is not None and not slipped.mute:
                # Alt on a clip's body: slip -- the audio moves, the clip stays.
                self.select([slipped.id])
                self._drag = {"kind": "slip", "clip": slipped.id, "anchor": point,
                              "a": beat, "b": beat}
                self.setCursor(Qt.CursorShape.SizeHorCursor)
                return

        # Drum blocks can sit on any track -- converting a recording puts them
        # on the track it came from -- so they are picked up wherever they are.
        # Painting by clicking empty space stays a beat-track gesture, so a
        # click on an empty singing lane still just moves the playhead.
        if track is not None:
            placement, _lane = self.pattern_clip_at(point)
            if placement is not None or track.kind == "beat" or (
                    track.kind == "instrument" and self._brush_kind() == "notes") or (
                    self._brush_kind() and track.kind in ("voice", "instrument")):
                if self._press_pattern_lane(track, point, beat, ctrl, shift):
                    return
                if not (ctrl or shift):
                    self.selected_patterns = set()
            elif not (ctrl or shift):
                self.selected_patterns = set()

        clip, _track = self.clip_at(point)
        if clip is None:
            base = set(self.selected) if (ctrl or shift) else set()
            if not base:
                self.selected = set()
            self._drag = {"kind": "band", "anchor": point,
                          "rect": QRect(point, point), "base": base}
            self.seek.emit(beat)
            self.update()
            return

        toggle_off = False
        if ctrl or shift:
            if clip.id in self.selected:
                toggle_off = ctrl
            else:
                self.selected.add(clip.id)
        elif clip.id not in self.selected:
            self.selected = {clip.id}
        self._primary = clip.id
        self.clipSelected.emit(clip.id)

        rect = self.clip_rect(clip, track, *self.lane_of(track.id))
        marker = self.warp_marker_at(clip, rect, point)
        if marker >= 0:
            self._drag = {"kind": "warp", "clip": clip.id, "index": marker, "moved": False,
                          "anchor": point,
                          "beat": float(warp_mod.song_beat(clip, warp_mod.markers(clip)[marker][0]))}
            self.setCursor(Qt.CursorShape.SizeHorCursor)
            self.update()
            return
        zone = self.clip_zone(clip, rect, point)
        if zone in ("start", "end"):
            edge_beat = clip.start_beat if zone == "start" else self.studio.project.clip_end_beat(clip)
            self._drag = {"kind": "trim", "clip": clip.id, "edge": zone,
                          "beat": edge_beat, "moved": False, "anchor": point}
        elif zone in ("fade_in", "fade_out"):
            value = clip.fade_in if zone == "fade_in" else clip.fade_out
            self._drag = {"kind": "fade", "clip": clip.id, "edge": zone,
                          "value": value, "moved": False, "anchor": point}
        else:
            ids = self.selected_ids()
            clips = [c for c in self.studio.project.clips if c.id in set(ids)]
            self._drag = {
                "kind": "move", "clip": clip.id, "ids": ids, "anchor": point,
                "origin_start": clip.start_beat,
                "earliest": min(c.start_beat for c in clips),
                "origin_track": clip.track_id, "target": clip.track_id,
                "single": len({c.track_id for c in clips}) == 1,
                "delta": 0.0, "moved": False, "copy": ctrl, "toggle_off": toggle_off,
            }
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def _brush_kind(self) -> str:
        brush = self.studio.project.pattern_by_id(self.brush_pattern) if self.brush_pattern else None
        return getattr(brush, "kind", "drums") if brush is not None else ""

    def _press_pattern_lane(self, track: Track, point: QPoint, beat: float,
                            ctrl: bool, shift: bool) -> bool:
        """A press on a beat track: pick up a block, or paint with the brush.

        Returns False to let an empty lane with nothing to paint fall through
        to the ordinary behaviour -- move the playhead, drag to select -- so a
        beat track never becomes a dead zone.
        """
        project = self.studio.project
        placement, _lane = self.pattern_clip_at(point)
        if placement is None:
            brush = project.pattern_by_id(self.brush_pattern) if self.brush_pattern else None
            if brush is None:
                return False
            kind = getattr(brush, "kind", "drums")
            fits = track.kind == ("instrument" if kind == "notes" else "beat")
            if not fits:
                # Say so where the click was, rather than doing nothing.
                from PySide6.QtWidgets import QToolTip

                where = ("a 🎹 instrument track" if kind == "notes" else "a 🥁 beat track")
                QToolTip.showText(self.mapToGlobal(point),
                                  f"“{brush.name}” goes on {where}. {track.name} is a "
                                  f"{ {'voice': 'vocal', 'beat': 'beat', 'instrument': 'instrument'}.get(track.kind, 'vocal') } "
                                  f"track. Add one with + Add track.", self)
                return False                     # a melody plays on an instrument, drums on a beat track
            made = self.studio.paint_pattern(track.id, brush.id, self.snap(beat))
            if made is not None:
                self.select([])
                self.selected_patterns = {made.id}
                self.patternSelected.emit(made.pattern_id)
            self.update()
            return True

        self.selected = set()
        self._primary = ""
        if ctrl or shift:
            if placement.id in self.selected_patterns and ctrl:
                self.selected_patterns.discard(placement.id)
            else:
                self.selected_patterns.add(placement.id)
        elif placement.id not in self.selected_patterns:
            self.selected_patterns = {placement.id}
        self.patternSelected.emit(placement.pattern_id)

        rect = self.pattern_rect_of(placement)
        if rect is not None and self.pattern_zone(rect, point) == "pattern_end":
            self._drag = {"kind": "presize", "clip": placement.id, "anchor": point,
                          "length": placement.length_beats, "moved": False}
        else:
            chosen = [c for c in project.pattern_clips if c.id in self.selected_patterns]
            if not chosen:
                self.update()
                return True
            self._drag = {
                "kind": "pmove", "ids": [c.id for c in chosen], "anchor": point,
                "origin_start": placement.start_beat,
                "earliest": min(c.start_beat for c in chosen),
                "origin_track": placement.track_id, "target": placement.track_id,
                "single": len({c.track_id for c in chosen}) == 1,
                "delta": 0.0, "moved": False,
            }
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()
        return True

    def _convert_to_beatbox(self, clip_ids) -> None:
        made = self.studio.convert_clips_to_beatbox(list(clip_ids))
        chosen = [self.studio.project.clip_by_id(i) for i in clip_ids]
        if not made and chosen and all(c is not None and self.studio.converted_from(c) for c in chosen):
            # Converting it again stacked a second copy of the drums on the first.
            QMessageBox.information(
                self, "Convert to beatbox",
                "That recording has already been converted: its drums are the block on "
                "the track. Undo the conversion to make it again.",
            )
        elif not made:
            QMessageBox.information(
                self, "Convert to beatbox",
                "No beatbox hits were heard in that clip. The recording may be too "
                "quiet, or the sounds too soft to stand out from the room.",
            )
        self.select([])
        self.update()

    def _add_drums(self, track_id: str, pattern_id: str, beat: float) -> None:
        """Drop drums onto any track: an existing pattern, or a new empty one."""
        fresh = not pattern_id
        if fresh:
            pattern_id = self.studio.create_pattern().id
        made = self.studio.paint_pattern(track_id, pattern_id, self.snap(beat))
        if made is not None:
            self.select([])
            self.selected_patterns = {made.id}
            self.patternSelected.emit(pattern_id)
            if fresh:
                self.patternActivated.emit(pattern_id)   # an empty one wants filling in
        self.update()

    def _act_pattern(self, action, *args) -> None:
        action(*args)
        self.update()

    #: Asks of the drum co-writer so far, so asking again gives another idea.
    _cowrite_asks = 0

    def _drum_cowriter_menu(self, menu, placement) -> None:
        """Co-writer ideas for a block of drums, placed where they belong."""
        pattern = self.studio.project.pattern_by_id(placement.pattern_id)
        if pattern is None or pattern.kind != "drums":
            return
        ideas = menu.addMenu("Co-writer")
        ideas.setToolTipsVisible(True)
        following = self.studio._next_block(placement)
        choices = (
            ("variant", "Variant after this", "The same groove with new details, after this block"),
            ("busier", "Busier variant after this", "More hats, kicks and ghost notes, after this block"),
            ("halftime", "Half-time after this", "The backbeat on three, after this block"),
            ("fill", "Fill at the end of this", "This block's last bar, ending in a fill"),
            ("transition", "Lead into the next block" if following is not None else "Transition after this",
             "The bar that gets from this groove to the next: a fill, a build-up or a thinning out, "
             "whichever the next block needs"),
            ("buildup", "Build-up after this", "Rising to a drop on this block's sounds: two bars (one after a one-bar pattern)"),
            ("breakdown", "Break-down after this", "The groove taken right down, after this block"),
        )
        for kind, label, tip in choices:
            action = ideas.addAction(label, lambda k=kind: self._cowrite(placement.id, k))
            action.setToolTip(tip + ". Ask again for another idea; Undo takes it back.")

    def _cowrite(self, clip_id: str, kind: str) -> None:
        type(self)._cowrite_asks += 1
        made = self.studio.cowrite_after_clip(clip_id, kind, seed=self._cowrite_asks)
        if made is not None and made[1] is not None:
            self.selected_patterns = {made[1].id}
        self.update()

    def _delete_patterns(self, ids) -> None:
        self.studio.delete_pattern_clips(list(ids))
        self.selected_patterns -= set(ids)
        self.update()

    def _press_automation(self, track: Track, point: QPoint, mods) -> None:
        param = track.automation_view
        top, height = self.lane_of(track.id)
        index = self.auto_point_at(track, top, height, point)
        if index < 0:
            free = bool(mods & Qt.KeyboardModifier.AltModifier)
            index = self.studio.add_automation_point(
                track.id, param, self.snap(self.beat_at(point.x()), free),
                self.auto_value(param, point.y(), top, height),
            )
            if index is None:
                return
        p = track.automation[param][index]
        self._drag = {"kind": "auto", "track": track.id, "param": param, "index": index,
                      "beat": p.beat, "value": p.value, "top": top, "height": height,
                      "moved": False, "anchor": point}
        self.update()

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        drag = self._drag
        if drag is None:
            self._hover_at(point)
            return
        if drag["kind"] == "height":
            self.heightEdgeMoved.emit(event.globalPosition().y())
            return
        mods = event.modifiers()
        free = bool(mods & Qt.KeyboardModifier.AltModifier)
        kind = drag["kind"]
        project = self.studio.project

        if kind == "band":
            drag["rect"] = QRect(drag["anchor"], point).normalized()
        elif kind == "warp":
            if abs(point.x() - drag["anchor"].x()) >= DRAG_THRESHOLD or drag["moved"]:
                drag["moved"] = True
                drag["beat"] = self.snap(self.beat_at(point.x()), free)
        elif kind == "comp":
            drag["b"] = self.beat_at(point.x())
            drag["free"] = free
        elif kind == "seam":
            drag["beat"] = self.beat_at(point.x())
            self.update()
        elif kind == "slip":
            drag["b"] = self.beat_at(point.x())
        else:
            if not drag["moved"] and (point - drag["anchor"]).manhattanLength() < DRAG_THRESHOLD:
                return
            drag["moved"] = True
            if kind == "pmove":
                raw = self.beat_at(point.x()) - self.beat_at(drag["anchor"].x())
                delta = self.snap(drag["origin_start"] + raw, free) - drag["origin_start"]
                drag["delta"] = max(delta, -drag["earliest"])
                target, take = self.row_at(point.y())
                # Drums can go on any track.
                if drag["single"] and target is not None and take is None:
                    drag["target"] = target.id
            elif kind == "presize":
                placement = project.pattern_clip_by_id(drag["clip"])
                if placement is not None:
                    end = self.snap(self.beat_at(point.x()), free)
                    shortest = self.grid_step() or 1.0
                    drag["length"] = max(shortest, end - placement.start_beat)
            elif kind == "move":
                raw = self.beat_at(point.x()) - self.beat_at(drag["anchor"].x())
                delta = self.snap(drag["origin_start"] + raw, free) - drag["origin_start"]
                drag["delta"] = max(delta, -drag["earliest"])
                target, take = self.row_at(point.y())
                if drag["single"] and target is not None and take is None:
                    drag["target"] = target.id
            elif kind == "trim":
                drag["beat"] = self.snap(self.beat_at(point.x()), free)
            elif kind == "fade":
                clip = project.clip_by_id(drag["clip"])
                if clip is not None:
                    tm = project.score.tempo_map
                    start_t, end_t = clip_edit.span_seconds(project, clip)
                    t = tm.beat_to_time(self.beat_at(point.x()))
                    value = t - start_t if drag["edge"] == "fade_in" else end_t - t
                    drag["value"] = min(max(0.0, value), (end_t - start_t) / 2.0)
            elif kind == "auto":
                if not (mods & Qt.KeyboardModifier.ShiftModifier):
                    drag["beat"] = self.snap(self.beat_at(point.x()), free)
                drag["value"] = self.auto_value(drag["param"], point.y(),
                                                drag["top"], drag["height"])
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        drag, self._drag = self._drag, None
        self._hover = None
        self._hover_at(event.position().toPoint())
        if getattr(self, "_pressed", False) and event.button() == Qt.MouseButton.LeftButton:
            self._pressed = False
            # After the gesture's own release work, so the drop used the rows it started on.
            QTimer.singleShot(0, self.pressReleased.emit)
        if drag is None:
            return
        studio = self.studio
        kind = drag["kind"]

        if kind == "height":
            self.heightEdgeReleased.emit()
            return
        if kind == "comp":
            from . import hints

            hints.used("takes")
        if kind == "warp":
            self.unsetCursor()
            if drag["moved"]:
                studio.move_warp_marker(drag["clip"], drag["index"], drag["beat"])
            self.update()
            return
        if kind == "band":
            rect = drag["rect"]
            if rect.width() > DRAG_THRESHOLD or rect.height() > DRAG_THRESHOLD:
                hits = []
                for track, top, height in self.lane_rects():
                    for clip in studio.project.clips_on(track.id):
                        if clip.mute and self._under_audible(clip) == "all":
                            continue                    # not drawn: an older take under the comp
                        if self.clip_rect(clip, track, top, height).intersects(rect):
                            hits.append(clip.id)
                self.select(list(drag["base"]) + hits, hits[0] if hits else "")
                a, b = self.snap(self.beat_at(rect.left())), self.snap(self.beat_at(rect.right()))
                if rect.width() > DRAG_THRESHOLD and b - a >= 1e-3:
                    self.rangeChosen.emit(a, b)     # the same drag chooses the stretch, as on the ruler
        elif kind == "comp":
            a, b = sorted((drag["a"], drag["b"]))
            a, b = self.snap(a, drag["free"]), self.snap(b, drag["free"])
            if self.x_of(b) - self.x_of(a) >= DRAG_THRESHOLD and b > a:
                new = studio.comp_take(drag["track"], drag["take"], a, b)
                if new is not None:
                    self.select([new.id])
            else:
                # A click, not a swipe: this take plays over the comp segment there.
                new = studio.promote_take(drag["track"], drag["take"], drag["a"])
                if new is not None:
                    self.select([new.id])
                    # Remembered, so the double-click this click may be the start of
                    # folds it into its own undo step (see mouseDoubleClickEvent).
                    self._click_promoted = (drag["take"], time.monotonic())
        elif kind == "seam":
            tm = studio.project.score.tempo_map
            seconds = 2.0 * abs(tm.beat_to_time(drag["beat"]) - drag["seam"])
            studio.set_seam_crossfade(drag["track"], tm.time_to_beat(drag["seam"]), seconds)
        elif kind == "slip":
            self.unsetCursor()
            tm = studio.project.score.tempo_map
            moved = tm.beat_to_time(drag["b"]) - tm.beat_to_time(drag["a"])
            if abs(moved) > 1e-4:
                studio.slip_clip(drag["clip"], -moved)   # dragged right: earlier audio here
        elif kind == "move":
            if not drag["moved"]:
                if drag["toggle_off"]:
                    self.selected.discard(drag["clip"])
                    self.selected_ids()
            else:
                to_track = (drag["target"]
                            if drag["single"] and drag["target"] != drag["origin_track"]
                            else None)
                if drag["copy"]:
                    # One call, so the copy lands on the part it was dropped on
                    # inside a single undo step: duplicate-then-move made one
                    # Ctrl+Z leave a copy behind on the part it came from.
                    copies = studio.duplicate_clips(
                        drag["ids"], at_beat=drag["earliest"] + drag["delta"],
                        to_track_id=to_track,
                    )
                    self.select([c.id for c in copies])
                else:
                    studio.move_clips(drag["ids"], drag["delta"], to_track)
        elif kind == "pmove" and drag["moved"]:
            to_track = (drag["target"]
                        if drag["single"] and drag["target"] != drag["origin_track"]
                        else None)
            studio.move_pattern_clips(drag["ids"], drag["delta"], to_track)
        elif kind == "presize" and drag["moved"]:
            studio.resize_pattern_clip(drag["clip"], drag["length"])
        elif kind == "trim" and drag["moved"]:
            studio.trim_clip(drag["clip"], drag["edge"], drag["beat"])
        elif kind == "fade" and drag["moved"]:
            if drag["edge"] == "fade_in":
                studio.set_clip_fades(drag["clip"], fade_in=drag["value"])
            else:
                studio.set_clip_fades(drag["clip"], fade_out=drag["value"])
        elif kind == "auto" and drag["moved"]:
            studio.move_automation_point(drag["track"], drag["param"], drag["index"],
                                         drag["beat"], drag["value"])
        self.update()

    def _hover_at(self, point: QPoint) -> None:
        track, take = self.row_at(point.y())
        zone = ""
        if self.height_edge_at(point.y()) is not None:
            zone = "height"
        elif take is not None:
            zone = "take"
        elif track is not None and track.automation_view in AUTOMATION_PARAMS:
            zone = "auto"
        else:
            placement, _lane = self.pattern_clip_at(point) if track is not None else (None, None)
            clip, _track = (None, None) if placement is not None else self.clip_at(point)
            if placement is not None:
                zone = self.pattern_zone(self.pattern_rect_of(placement), point)
            elif clip is not None:
                rect = self.rect_of(clip)
                if rect is not None and self.warp_marker_at(clip, rect, point) >= 0:
                    zone = "warp"
                elif rect is not None and warp_mod.warped(clip) and point.y() >= rect.bottom() - WARP_STRIP:
                    zone = "warp_strip"
                else:
                    zone = self.clip_zone(clip, rect, point)
            elif track is not None and track.kind == "beat" and self.brush_pattern:
                zone = "paint"
        if zone == self._hover:
            return
        self._hover = zone
        cursors = {
            "start": Qt.CursorShape.SizeHorCursor, "end": Qt.CursorShape.SizeHorCursor,
            "fade_in": Qt.CursorShape.PointingHandCursor,
            "fade_out": Qt.CursorShape.PointingHandCursor,
            "body": Qt.CursorShape.OpenHandCursor, "take": Qt.CursorShape.IBeamCursor,
            "auto": Qt.CursorShape.CrossCursor,
            "pattern": Qt.CursorShape.OpenHandCursor,
            "pattern_end": Qt.CursorShape.SizeHorCursor,
            "paint": Qt.CursorShape.CrossCursor,
            "height": Qt.CursorShape.SizeVerCursor,
            "warp": Qt.CursorShape.SizeHorCursor,
            "warp_strip": Qt.CursorShape.PointingHandCursor,
        }
        if zone in cursors:
            self.setCursor(cursors[zone])
        else:
            self.unsetCursor()
        tip = self.TIPS.get(zone, "")
        if zone == "height":
            edge = self.height_edge_at(point.y())
            if edge is not None and is_collapsed(edge):
                tip = tip.replace("collapse.", "expand.")
        self.setToolTip(tip)

    def leaveEvent(self, _event) -> None:
        self._hover = None

    def mouseDoubleClickEvent(self, event) -> None:
        point = event.position().toPoint()
        edge = self.height_edge_at(point.y())
        if edge is not None:
            self.heightEdgeToggled.emit(edge.id, bool(event.modifiers() & Qt.KeyboardModifier.AltModifier))
            return
        track, take = self.row_at(point.y())
        if take is not None:
            from . import hints

            hints.used("takes")
            # A double-click's first click already promoted this take over the
            # segment it hit: take that back, so the double-click is one undo
            # step (one Ctrl+Z used to leave half a comp behind).
            promoted = getattr(self, "_click_promoted", None)
            self._click_promoted = None
            history = self.studio.session.history()[0]
            if (promoted and promoted[0] == take.id and history and history[-1] == "promote take"
                    and time.monotonic() - promoted[1] < 2.0):
                self.studio.undo()
            new = self.studio.comp_whole_take(track.id, take.id)    # the whole take plays
            if new is not None:
                self.select([new.id])
            return
        if track is not None and track.automation_view in AUTOMATION_PARAMS:
            return
        if track is not None:
            placement, _lane = self.pattern_clip_at(point)
            if placement is not None:
                self.patternActivated.emit(placement.pattern_id)
                return
        clip, ctrack = self.clip_at(point)
        if clip is not None:
            lane = self.lane_of(ctrack.id) if ctrack is not None else None
            rect = self.clip_rect(clip, ctrack, *lane) if lane is not None else None
            if rect is not None and point.y() >= rect.bottom() - WARP_STRIP:
                # The warp strip: a marker here (the clip follows tempo from now on).
                self.studio.add_warp_marker(clip.id, self.beat_at(point.x()))
                self.update()
                return
            self.clipActivated.emit(clip.id)

    def _send_to_sampler(self, clip_id: str, mode: str, slice_by: str) -> None:
        """The clip (as heard) becomes a built-in sampler on a new instrument track."""
        from PySide6.QtWidgets import QApplication

        window = self.window()
        bar = window.statusBar() if hasattr(window, "statusBar") else None
        if bar is not None:
            bar.showMessage("Making a sampler from this clip: finding its sounds...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            track = self.studio.send_to_sampler(clip_id, mode=mode, slice_by=slice_by)
        finally:
            QApplication.restoreOverrideCursor()
        if track is None:
            if bar is not None:
                bar.clearMessage()
            QMessageBox.information(self, "Send to sampler",
                                    "That clip has no audio to sample (save the song first if it is new).")
            return
        pads = len(self.studio.sampler_pads(track.id))
        if bar is not None:
            bar.showMessage(f"New sampler track \u201c{track.name}\u201d: {pads} pad(s).", 6000)
        self.trackSelected.emit(track.id)
        view = getattr(window, "arrangement", None)
        if view is not None and hasattr(view, "reveal_track"):
            view.reveal_track(track.id)
        opener = getattr(self.studio, "sampler_editor_opener", None)
        if opener is not None:
            opener(track.id)

    def _warp_menu(self, menu: QMenu, clip: Clip, ids: list, point: QPoint | None) -> None:
        """Follow tempo, and the warp markers of the clip under the mouse."""
        studio = self.studio
        chosen = [c for c in (studio.project.clip_by_id(i) for i in ids) if c is not None]
        following = bool(chosen) and all(warp_mod.warped(c) for c in chosen)
        menu.addSeparator()
        menu.setToolTipsVisible(True)
        follow = menu.addAction("Follow tempo")
        follow.setCheckable(True)
        follow.setChecked(following)
        follow.setToolTip("Pin this audio to the beat: changing the tempo stretches it (pitch kept) "
                          "so it stays in time. On by default for recordings, off for one-shots.")
        follow.triggered.connect(lambda on: studio.set_follow_tempo(ids, bool(on)))
        warp_menu = menu.addMenu("Warp markers")
        warp_menu.setToolTipsVisible(True)
        onsets = warp_menu.addAction("Add a marker at each sound",
                                     lambda: studio.auto_warp_markers(clip.id))
        onsets.setToolTip("A marker on every note start in this clip. Drag a marker (in the strip along "
                          "the clip's bottom edge) to move that moment of the audio")
        index = -1
        if point is not None:                       # "here": where the menu was opened on the clip
            add = warp_menu.addAction("Add one here",
                                      lambda: studio.add_warp_marker(clip.id, self.beat_at(point.x())))
            add.setToolTip("Or double-click in the strip along the clip's bottom edge")
            track = studio.project.track_by_id(clip.track_id)
            lane = self.lane_of(track.id) if track is not None else None
            rect = self.clip_rect(clip, track, *lane) if lane is not None else None
            index = self.warp_marker_at(clip, rect, point) if rect is not None else -1
        if index >= 0:
            warp_menu.addAction("Remove this marker", lambda: studio.remove_warp_marker(clip.id, index))
        clear = warp_menu.addAction("Remove all markers", lambda: studio.clear_warp_markers(clip.id))
        clear.setEnabled(bool(warp_mod.markers(clip)))

    def copy_or_cut(self, ids: list[str], cut: bool = False) -> int:
        """Copy (or cut: copy, then delete in one undo step) these clips to the clip clipboard."""
        count = (self.studio.cut_clips if cut else self.studio.copy_clips)(ids)
        if count and cut:
            self.select([])
        verb = "cut" if cut else "copy"
        if not count:
            self.show_status(f"Select a clip to {verb} first")
        else:
            plural = count != 1
            self.show_status(f"{'Cut' if cut else 'Copied'} {count} clip{'s' if plural else ''}: Ctrl+V puts "
                             f"{'them' if plural else 'it'} at the playhead on the selected track")
        return count

    def _paste_here_action(self, menu: QMenu, track_id: str, beat: float) -> None:
        """The menu's Paste here: the clip clipboard at the clicked (snapped) beat, on this track."""
        menu.addAction("Paste here", lambda: self.paste_at(self.snap(beat), track_id))

    def show_status(self, text: str, ms: int = 4000) -> None:
        """A line in the window's status bar (nothing when the canvas is not in a main window)."""
        bar = getattr(self.window(), "statusBar", None)
        if callable(bar):
            bar().showMessage(text, ms)

    def paste_at(self, beat: float, track_id: str | None = None) -> list:
        """Paste the clip clipboard at ``beat`` (on ``track_id`` when the copy was from one
        track); the pasted clips become the selection."""
        if not self.studio.has_clip_clipboard():
            self.show_status("Nothing to paste: select a clip and press Ctrl+C (copy) or Ctrl+X (cut) first")
            return []
        copies = self.studio.paste_clips(beat, track_id)
        if copies:
            self.select([c.id for c in copies])
            self.show_status(f"Pasted {len(copies)} clip{'s' if len(copies) != 1 else ''} (Ctrl+Z to undo)")
        return copies

    def _set_fade_shape(self, ids, key: str, shape: str) -> None:
        self.studio.set_fade_shapes(ids, **{key: shape})
        self.update()

    def contextMenuEvent(self, event) -> None:
        point = event.pos()
        beat = self.beat_at(point.x())
        project = self.studio.project
        studio = self.studio
        track, take = self.row_at(point.y())
        menu = QMenu(self)

        if take is not None:
            section = project.section_at(beat)
            if section is not None:
                menu.addAction(
                    f"Use this take for {section.name}",
                    lambda: self._use_take(take.id, section.id),
                )
            lo, hi = clip_edit.take_span_seconds(project, take.id)
            tm = project.score.tempo_map
            menu.addAction(
                "Use all of this take",
                lambda: self._comp(track.id, take.id, tm.time_to_beat(lo), tm.time_to_beat(hi)),
            )
            # What the old Takes tab's Merge button did, here where the takes are.
            if section is not None:
                merge = menu.addAction(f"Merge the comp of {section.name} into one clip",
                                       lambda: studio.flatten_comp(track.id, section.id))
                merge.setToolTip("Bounce the chosen stretches of every take in this section to a single clip "
                                 "(the takes stay in their lanes; Undo puts the pieces back)")
            merge_all = menu.addAction("Merge the whole comp into one clip",
                                       lambda: studio.flatten_comp(track.id, None))
            merge_all.setToolTip("Bounce the chosen stretches of every take to a single clip for the track "
                                 "(the takes stay in their lanes; Undo puts the pieces back)")
            menu.setToolTipsVisible(True)
            menu.addSeparator()
            menu.addAction("Hide take lanes", lambda: studio.set_show_takes(track.id, False))
            menu.exec(event.globalPos())
            return

        if track is not None:
            placement, _lane = self.pattern_clip_at(point)
            if placement is not None:
                if placement.id not in self.selected_patterns:
                    self.selected_patterns = {placement.id}
                    self.update()
                ids = list(self.selected_patterns)
                menu.addAction("Edit in Beat Box",
                               lambda: self.patternActivated.emit(placement.pattern_id))
                menu.addAction(
                    "Make unique  (edit this block on its own)",
                    lambda: self._act_pattern(studio.make_pattern_unique, placement.id),
                )
                self._drum_cowriter_menu(menu, placement)
                menu.addAction(
                    "Unmute" if placement.mute else "Mute",
                    lambda: self._act_pattern(studio.mute_pattern_clips, ids, not placement.mute),
                )
                menu.addSeparator()
                menu.addAction("Delete", lambda: self._delete_patterns(ids))
                menu.exec(event.globalPos())
                return

        if track is not None and track.automation_view in AUTOMATION_PARAMS:
            param = track.automation_view
            top, height = self.lane_of(track.id)
            index = self.auto_point_at(track, top, height, point)
            if index >= 0:
                studio.remove_automation_point(track.id, param, index)
                return
            name = param if param in ("volume", "pan") else automation_label(project, track, param)
            clear = menu.addAction(f"Clear all {name} points",
                                   lambda: studio.clear_automation(track.id, param))
            clear.setEnabled(bool(track.automation.get(param)))
            menu.addAction("Hide automation", lambda: studio.set_automation_view(track.id, ""))
            menu.exec(event.globalPos())
            return

        clip, _track = self.clip_at(point)
        if clip is not None:
            self.clip_actions(menu, clip, point)
        else:
            if track is not None:
                self._paste_here_action(menu, track.id, beat)
                menu.addSeparator()
            menu.addAction(
                "Split every track at the playhead",
                lambda: studio.split_at(studio.position_beat),
            )
            if track is not None:
                drums = menu.addMenu("Add drums here")
                # Drum patterns only: a melody listed here was painted as "drums" on a vocal lane.
                kit = [p for p in project.patterns if getattr(p, "kind", "drums") == "drums"]
                for pattern in kit:
                    drums.addAction(
                        pattern.name, lambda p=pattern.id: self._add_drums(track.id, p, beat)
                    )
                if kit:
                    drums.addSeparator()
                drums.addAction("New drum pattern", lambda: self._add_drums(track.id, "", beat))
        if track is not None:
            menu.addSeparator()
            takes = len(project.takes_for(track.id))
            show = menu.addAction(
                ("Hide take lanes" if track.show_takes else "Show take lanes for comping")
                + f"   ({takes})",
                lambda: studio.set_show_takes(track.id, not track.show_takes),
            )
            show.setEnabled(takes > 0 or track.show_takes)
            auto = menu.addMenu("Automation")
            for key, label in automation_targets(project, track):
                action = auto.addAction(label, lambda p=key: studio.set_automation_view(track.id, p))
                action.setCheckable(True)
                action.setChecked(track.automation_view == key)
        menu.exec(event.globalPos())

    def clip_actions(self, menu: QMenu, clip: Clip, point: QPoint | None = None) -> None:
        """The clip's own commands, into ``menu``: its right-click menu, and the Clip panel's "Clip
        actions" button (one builder, so the two never differ). ``point`` is where the mouse was; without
        it (the panel) the items that need a spot on the clip -- Split here, a warp marker here -- are left
        out."""
        project, studio = self.studio.project, self.studio
        beat = self.beat_at(point.x()) if point is not None else None
        if clip.id not in self.selected:
            self.select([clip.id])
        ids = self.selected_ids()
        clips = [project.clip_by_id(i) for i in ids]
        if beat is not None:
            menu.addAction("Split here", lambda: studio.split_at(self.snap(beat), ids))
        menu.addAction("Split at the playhead\tS",
                       lambda: studio.split_at(studio.position_beat, ids))
        menu.addAction("Duplicate\tCtrl+D", lambda: self.select(
            [c.id for c in studio.duplicate_clips(ids)]))
        menu.addAction("Copy\tCtrl+C", lambda: self.copy_or_cut(ids))
        menu.addAction("Cut\tCtrl+X", lambda: self.copy_or_cut(ids, cut=True))
        if beat is not None:
            self._paste_here_action(menu, clip.track_id, beat)
        muted = all(c.mute for c in clips if c is not None)
        menu.addAction("Unmute\tM" if muted else "Mute\tM",
                       lambda: studio.set_clips_mute(ids, not muted))
        menu.addAction("Delete\tDel", lambda: (studio.delete_clips(ids), self.select([])))
        self._warp_menu(menu, clip, ids, point)
        fades = menu.addMenu("Fades")
        for label, seconds in (("None", 0.0), ("Short   10 ms", 0.01),
                               ("Medium   50 ms", 0.05), ("Long   250 ms", 0.25)):
            fades.addAction(label, lambda s=seconds: self._set_fades(ids, s))
        fades.addSeparator()
        for side, attr, key in (("Fade-in shape", "fade_in_shape", "in_shape"),
                                ("Fade-out shape", "fade_out_shape", "out_shape")):
            shapes = fades.addMenu(side)
            current = getattr(clip, attr, "linear")
            for shape, name in FADE_SHAPE_NAMES:
                action = shapes.addAction(name)
                action.setCheckable(True)
                action.setChecked(shape == current)
                action.setToolTip(FADE_SHAPE_TIPS[shape])
                action.triggered.connect(lambda _c=False, sh=shape, k=key: self._set_fade_shape(ids, k, sh))
            shapes.setToolTipsVisible(True)
        menu.addSeparator()
        menu.addAction("Tune in the pitch editor", lambda: self.clipActivated.emit(clip.id))
        # Harmonies are new vocal tracks, written by the Co-writer (not voices stacked inside the take).
        harmonize = menu.addAction(
            "Harmonize → new tracks…",
            lambda: harmonize_to_new_tracks(self.window(), clip.track_id, clip.start_beat))
        harmonize.setToolTip("Open the Co-writer on this part's section: hear three harmony ideas, and Accept "
                             "puts the one you choose on new vocal tracks")
        settings = menu.addAction("Clip settings...", lambda: self.clipSettingsRequested.emit(clip.id))
        settings.setToolTip("Open this clip in the Pitch editor with its Tools: tuning, timing, gain and fades")
        arrange = menu.addAction("Arrange this melody...", lambda: self.arrangeRequested.emit(clip.id))
        arrange.setToolTip("Turn this take into notes, choose an a cappella style, and Acapella Studio writes the other "
                           "parts at once, on this computer; then they are sung in an AI copy of your voice")
        from ..core.model import track_type

        owner = self.studio.project.track_by_id(clip.track_id)
        if owner is not None and track_type(owner) == "percussion":
            menu.addAction("Convert to beatbox", lambda: self._convert_to_beatbox(ids))
        send = QMenu("Send to sampler", menu)
        if getattr(self.studio.prefs, "advanced_mode", False):
            menu.addMenu(send)
        send.setToolTipsVisible(True)
        for label, mode, by, tip in (
                ("Chop at each sound (vocal chops, a beatbox kit)", "slice", "onsets",
                 "Cut it at every note or hit: each slice is a pad (C1 up), and the new track plays them back as sung"),
                ("Chop on the beat grid", "slice", "grid",
                 "Cut it every eighth note: each slice is a pad"),
                ("Play it up and down the keyboard", "classic", "onsets",
                 "Play the sound up and down the keyboard from C3"),
                ("One-shot (one pad, the whole sound)", "oneshot", "onsets",
                 "Any key fires the whole sound at its own pitch")):
            action = send.addAction(label, lambda m=mode, b=by: self._send_to_sampler(clip.id, m, b))
            action.setToolTip(tip)
        self._vocal_tools_menu(menu, clip, ids)

    def _vocal_tools_menu(self, menu: QMenu, clip: Clip, ids: list[str]) -> None:
        """Align to another take, double, breaths -- for the clicked clip(s)."""
        studio, project = self.studio, self.studio.project
        tools = menu.addMenu("Vocal tools")
        tools.setToolTipsVisible(True)
        # Align to: another clip that overlaps this one in time (a guide take, the lead).
        tm = project.score.tempo_map

        def span(c):
            take = project.take_by_id(c.take_id)
            seconds = c.source_duration(take.duration) if take is not None else 0.0
            start = tm.beat_to_time(c.start_beat)
            return start, start + seconds

        a0, a1 = span(clip)
        align = tools.addMenu("Align to")
        align.setToolTipsVisible(True)
        candidates = []
        for c in project.clips:
            if c.id in ids or c.mute or c.track_id == clip.track_id or not c.take_id:
                continue
            b0, b1 = span(c)
            if min(a1, b1) - max(a0, b0) > 0.5:          # they overlap: something to follow
                candidates.append(c)
        for ref in candidates[:24]:
            owner = project.track_by_id(ref.track_id)
            act = align.addAction(f"{owner.name if owner else '?'}: {ref.name or 'take'}",
                                  lambda r=ref.id: self._align(ids, r))
            act.setToolTip("Move this take's onsets onto that take's timing (dynamic time warping on "
                           "onsets and timbre); undo with Ctrl+Z")
        align.setEnabled(bool(candidates))
        if getattr(clip, "align_anchors", None):
            strength = tools.addMenu("Alignment strength")
            for pct in (100, 75, 50, 25):
                act = strength.addAction(f"{pct} %", lambda v=pct: studio.set_align_strength(clip.id, v / 100.0))
                act.setCheckable(True)
                act.setChecked(abs(clip.align_strength * 100 - pct) < 1)
            tools.addAction("Remove alignment", lambda: studio.clear_alignment(clip.id))
        tools.addSeparator()
        double = tools.addAction("Double (ADT)", lambda: self._double(clip.track_id, "adt", "", ids))
        double.setToolTip("A new track: a copy of this singing a little late, detuned note by note, "
                          "formants nudged -- the classic double-tracked sound")
        # Only takes sung over this clip: one from another section has nothing to double it with.
        others = [t for t in project.takes_for(clip.track_id) if t.id != clip.take_id
                  and min(a1, clip_edit.take_span_seconds(project, t.id)[1])
                  - max(a0, clip_edit.take_span_seconds(project, t.id)[0]) > 0.5]
        from_take = tools.addMenu("Double from another take")
        for take in others[:16]:
            from_take.addAction(take.name or "take", lambda t=take.id: self._double(clip.track_id, "take", t, ids))
        from_take.setEnabled(bool(others))
        tools.addSeparator()
        # Only what "Find breaths" already found: computing here ran a full pitch analysis
        # on the GUI thread on every right-click.
        cache = getattr(studio, "_breath_cache", None)
        found = None
        if cache:
            renderer = getattr(studio, "renderer", None)
            key = renderer._analysis_key(clip) if hasattr(renderer, "_analysis_key") else clip.id
            found = cache.get(key)
        breaths = tools.addMenu(f"Breaths ({len(found)})" if found is not None else "Breaths")
        breaths.addAction("Find breaths", lambda: self._breaths(clip.id, None))
        for label, db in (("Turn breaths down  -8 dB", -8.0), ("Turn breaths down  -16 dB", -16.0),
                          ("Remove breaths", -100.0), ("Restore breaths", 0.0)):
            breaths.addAction(label, lambda d=db: self._breaths(clip.id, d, ids))

    def _align(self, ids: list[str], reference_id: str) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            done = self.studio.align_clips(ids, reference_id)
        finally:
            QApplication.restoreOverrideCursor()
        if not done:
            QMessageBox.information(self, "Align", "Nothing to align: the takes do not overlap in time, or one of them is silent.")
        self.update()

    def _double(self, track_id: str, mode: str, take_id: str, ids: list[str]) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            made = self.studio.add_double(track_id, mode=mode, take_id=take_id, clip_ids=ids)
        finally:
            QApplication.restoreOverrideCursor()
        if made is None:
            QMessageBox.information(self, "Double", "Could not make a double of this.")
        self.update()

    def _breaths(self, clip_id: str, gain_db: float | None, ids: list[str] | None = None) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if gain_db is None:
                n = len(self.studio.find_breaths(clip_id))
                self.studio.note_message(f"{n} breath(s) found: marked under the clip")
            else:
                for cid in ids or [clip_id]:
                    self.studio.set_breath_gain(cid, gain_db)
        finally:
            QApplication.restoreOverrideCursor()
        self.update()

    def _use_take(self, take_id: str, section_id: str) -> None:
        new = self.studio.use_take_for_section(take_id, section_id)
        if new is not None:
            self.select([new.id])

    def _comp(self, track_id: str, take_id: str, start: float, end: float) -> None:
        new = self.studio.comp_take(track_id, take_id, start, end)
        if new is not None:
            self.select([new.id])

    def _set_fades(self, clip_ids, seconds: float) -> None:
        # One menu choice is one undo step, however many clips are selected.
        self.studio.set_clips_fades(clip_ids, fade_in=seconds, fade_out=seconds)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down) and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            # Ctrl+Up / Ctrl+Down: the take playing under the playhead (or the
            # selected clip) switches to the previous / next take there.
            track_id = self.selected_track
            beat = self.playhead_beat
            chosen = [c for c in self.studio.project.clips if c.id in self.selected]
            if chosen:
                track_id = chosen[0].track_id
                beat = (chosen[0].start_beat + self.studio.project.clip_end_beat(chosen[0])) / 2.0
            if track_id:
                new = self.studio.cycle_take(track_id, beat, -1 if key == Qt.Key.Key_Up else 1)
                if new is not None:
                    self.select([new.id])
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.selected:
            tm = self.studio.project.score.tempo_map
            step = self.grid_step() or tm.beats_per_bar(0)
            self.studio.move_clips(self.selected_ids(), -step if key == Qt.Key.Key_Left else step)
            event.accept()
            return
        if key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and self.selected_patterns:
            self._delete_patterns(list(self.selected_patterns))
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and self.selected_patterns:
            tm = self.studio.project.score.tempo_map
            step = self.grid_step() or tm.beats_per_bar(0)
            self.studio.move_pattern_clips(
                list(self.selected_patterns), -step if key == Qt.Key.Key_Left else step
            )
            event.accept()
            return
        if key == Qt.Key.Key_Backspace and self.selected:
            self.studio.delete_clips(self.selected_ids())
            self.select([])
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self.select([])
            self.rangeCleared.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.ControlModifier and mods & Qt.KeyboardModifier.AltModifier:
            delta = event.angleDelta().y() or event.angleDelta().x()
            self.heightZoomRequested.emit(1.15 if delta > 0 else 1 / 1.15)    # every track taller / shorter
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
            self.zoomRequested.emit(factor, self.beat_at(event.position().toPoint().x()))
            event.accept()
            return
        event.ignore()


def _format_automation(param: str, value: float) -> str:
    if param == "volume" or param.startswith("send:"):
        return f"{value:+.1f} dB"
    if param.startswith("plugin:"):
        return f"{value * 100:.0f} %"
    if param.startswith("fx:"):
        # A built-in effect's parameter in its own unit (dB, Hz, ms, %...).
        unit = ""
        try:
            from ..fx import builtins as bi

            _fx, _slot, effect, key = param.split(":")
            spec = bi.get(effect)
            for p in getattr(spec, "params", []) or []:
                if getattr(p, "key", "") == key:
                    unit = getattr(p, "unit", "") or ""
                    break
        except Exception:  # noqa: BLE001 - only a read-out
            pass
        text = f"{value:.0f}" if abs(value) >= 100 else f"{value:.2f}".rstrip("0").rstrip(".")
        return f"{text} {unit}".strip()
    if abs(value) < 0.02:
        return "centre"
    return f"{'L' if value < 0 else 'R'} {abs(value) * 100:.0f}"


# ==========================================================================
# Composite
# ==========================================================================
class ArrangementView(QWidget):
    """Headers + ruler + lanes, with their scrolling kept in step."""

    seek = Signal(float)
    clipSelected = Signal(str)
    clipActivated = Signal(str)
    #: Right-click > Clip settings...: open the Clip panel for this clip.
    clipSettingsRequested = Signal(str)
    arrangeRequested = Signal(str)
    sectionSelected = Signal(str)
    sectionActivated = Signal(str)
    trackSelected = Signal(str)
    editNotes = Signal(str)
    changed = Signal()
    addPartRequested = Signal()
    #: The horizontal zoom changed: pixels per beat (the Pitch editor follows it).
    zoomChanged = Signal(float)
    #: The new-song card's buttons: "sheet", "recording", "midi".
    startRequested = Signal(str)

    #: The pattern bar wants a pattern opened (pattern id).
    patternEditRequested = Signal(str)
    #: A stretch of the song was dragged out (see time_range).
    rangeChosen = Signal(float, float)

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio

        from .pattern_bar import PatternBar

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.pattern_bar = PatternBar(studio)
        outer.addWidget(self.pattern_bar)
        root = QHBoxLayout()
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        outer.addLayout(root, 1)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)
        corner = QWidget()
        corner.setFixedHeight(RULER_HEIGHT)
        corner.setStyleSheet(
            f"background:{theme.BG_DEEP};border-bottom:1px solid {theme.LINE};"
        )
        corner_row = QHBoxLayout(corner)
        corner_row.setContentsMargins(10, 0, 6, 4)
        corner_row.setSpacing(4)
        caption = QLabel("TRACKS")
        caption.setToolTip("The tracks (voices) in your song. Each one gets a row below.")
        caption.setProperty("role", "section")
        caption.setAlignment(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft)
        corner_row.addWidget(caption, 1)

        # A labelled button, not a 22 px "+": the theme's 12 px button padding left no room to draw the
        # "+", so the one on-screen way to add a part to a new song was a blank square.
        self.add_part_button = QPushButton("+ Add track")
        self.add_part_button.setProperty("role", "tiny")
        self.add_part_button.setFixedHeight(theme.HEIGHT_S)
        self.add_part_button.setToolTip(
            "Add a track: an empty MIDI line to write notes into, then record over"
        )
        self.add_part_button.clicked.connect(self.addPartRequested.emit)
        corner_row.addWidget(self.add_part_button, 0, Qt.AlignmentFlag.AlignBottom)
        from PySide6.QtWidgets import QToolButton

        self.narrow_button = QToolButton()
        self.narrow_button.setCheckable(True)
        self.narrow_button.setAutoRaise(True)
        self.narrow_button.setFixedSize(theme.HEIGHT_S, theme.HEIGHT_S)
        self.narrow_button.setArrowType(Qt.ArrowType.LeftArrow)
        self.narrow_button.setToolTip("Narrow the track list to give the song more room (click again to widen)")
        self.narrow_button.setAccessibleName("Narrow track list")
        self.narrow_button.toggled.connect(self._set_narrow)
        corner_row.addWidget(self.narrow_button, 0, Qt.AlignmentFlag.AlignBottom)
        left.addWidget(corner)
        self.headers = TrackHeaderPanel(studio)
        self.headers.changed.connect(self.changed.emit)
        self.headers.trackSelected.connect(self._select_track)
        self.headers.heightsDragged.connect(self.refresh_heights)
        self.headers.editNotes.connect(self.editNotes.emit)
        left.addWidget(self.headers, 1)
        root.addLayout(left)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        self.ruler = RulerCanvas(studio)
        self.ruler.seek.connect(self.seek.emit)
        self.ruler.sectionClicked.connect(self._select_section)
        self.ruler.sectionDoubleClicked.connect(self.sectionActivated.emit)
        self.ruler.sectionsChanged.connect(self.changed.emit)
        self.ruler.rangeChosen.connect(self._range_dragged)
        self.ruler.rangeCleared.connect(lambda: self.set_time_range(None))
        right.addWidget(self.ruler)

        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(False)
        self.scroll.setSizeAdjustPolicy(QAbstractScrollArea.SizeAdjustPolicy.AdjustIgnored)
        self.lanes = LanesCanvas(studio)
        self.lanes.seek.connect(self.seek.emit)
        self.lanes.rangeChosen.connect(self._range_dragged)
        self.lanes.rangeCleared.connect(lambda: self.set_time_range(None))
        self.lanes.clipSelected.connect(self._select_clip)
        self.lanes.clipActivated.connect(self.clipActivated.emit)
        self.lanes.clipSettingsRequested.connect(self.clipSettingsRequested.emit)
        self.lanes.arrangeRequested.connect(self.arrangeRequested.emit)
        self.lanes.trackSelected.connect(self._select_track)
        self.trackSelected.connect(self._auto_expand)   # the selected track's takes show
        self.lanes.zoomRequested.connect(self.zoom)
        self.lanes.heightZoomRequested.connect(self.scale_heights)
        self.lanes.heightEdgePressed.connect(self._lane_edge_pressed)
        self.lanes.heightEdgeMoved.connect(self._lane_edge_moved)
        self.lanes.heightEdgeReleased.connect(self._lane_edge_released)
        self.lanes.heightEdgeToggled.connect(self._lane_edge_toggled)
        self.lanes.pressReleased.connect(self._expand_after_press)
        self.scroll.setWidget(self.lanes)
        # The lanes fill the view's width whenever the view changes size (a dock opening, the window).
        self.scroll.viewport().installEventFilter(self)
        self.scroll.horizontalScrollBar().valueChanged.connect(self._scrolled_x)
        self.scroll.verticalScrollBar().valueChanged.connect(self._scrolled_y)
        self.scroll.horizontalScrollBar().rangeChanged.connect(
            lambda *_a: self._match_header_height()
        )
        #: Guards the two-way vertical sync against bouncing back and forth.
        self._syncing = False
        self.headers.verticalScrollBar().valueChanged.connect(self._headers_scrolled)
        right.addWidget(self.scroll, 1)
        root.addLayout(right, 1)

        self.pattern_bar.brushChosen.connect(lambda pid: setattr(self.lanes, "brush_pattern", pid))
        self.pattern_bar.editRequested.connect(self.patternEditRequested.emit)
        self.lanes.patternSelected.connect(self.pattern_bar.select)

        from .range_bar import RangeBar

        #: The stretch of the song chosen by dragging, in beats; None when there is none. For this
        #: sitting only: it is what Record this part, Loop and Punch act on, not part of the song.
        self.time_range: tuple[float, float] | None = None
        self._range_project = studio.session
        self.range_bar = RangeBar(self)
        self.range_bar.cleared.connect(lambda: self.set_time_range(None))
        self.rebuild()

    # -- the chosen stretch ------------------------------------------------
    def _range_dragged(self, start: float, end: float) -> None:
        self.set_time_range((start, end))
        if self.studio.engine.state is TransportState.STOPPED:
            self.seek.emit(start)                 # Play starts at the stretch
        self.rangeChosen.emit(start, end)

    def set_time_range(self, span: tuple[float, float] | None) -> None:
        self.time_range = self.ruler.time_range = self.lanes.time_range = span
        self.ruler.update()
        self.lanes.update()
        self._place_range_bar()

    def _place_range_bar(self) -> None:
        """Under the ruler, at the stretch's left edge; hidden with it, while recording, or out of sight."""
        bar = getattr(self, "range_bar", None)
        if bar is None:
            return
        span = self.time_range
        if span is not None and self.studio.session is not self._range_project:
            self._range_project = self.studio.session
            self.set_time_range(None)             # another song
            return
        self._range_project = self.studio.session
        if span is None or self.studio.recording:
            bar.hide()
            return
        from .range_bar import describe

        left, right = self.ruler.x_of(span[0]), self.ruler.x_of(span[1])
        if right < 0 or left > self.ruler.width():
            bar.hide()
            return
        bar.label.setText(describe(self.studio.project.score.tempo_map, *span))
        bar.adjustSize()
        x = max(4, min(left + 4, self.ruler.width() - bar.width() - 4))
        bar.move(self.ruler.mapTo(self, QPoint(x, RULER_HEIGHT + 4)))
        bar.show()
        bar.raise_()

    # -- sync --------------------------------------------------------------
    def _scrolled_x(self, value: int) -> None:
        self.ruler.offset = value
        self.ruler.update()
        self._place_range_bar()

    def _scrolled_y(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.headers.verticalScrollBar().setValue(value)
        self._syncing = False

    def _headers_scrolled(self, value: int) -> None:
        """The headers drive the lanes too.

        The sync used to be one-way, so a wheel notch over the part names slid
        the header column two rows while the lanes stayed put -- every track's
        controls then sat beside another track's clips.
        """
        if self._syncing:
            return
        self._syncing = True
        self.scroll.verticalScrollBar().setValue(value)
        self._syncing = False

    def _match_header_height(self) -> None:
        """Leave room under the headers for the lanes' horizontal scrollbar.

        It takes 11 px out of the lanes' viewport, so without this the two
        vertical ranges differ by that much and the headers stop short of the
        bottom -- every header 11 px away from its own lane.
        """
        # Its range, not isVisible(): with ScrollBarAsNeeded the range says the
        # bar is wanted as soon as the canvas is wider than the viewport, while
        # the widget itself is only shown on the next layout pass.
        bar = self.scroll.horizontalScrollBar()
        wanted = bar.maximum() > bar.minimum()
        self.headers.set_bottom_padding(bar.sizeHint().height() if wanted else 0)

    def zoom(self, factor: float, anchor_beat: float | None = None) -> None:
        old = self.lanes.px_per_beat
        new = float(np.clip(old * factor, MIN_PX_PER_BEAT, MAX_PX_PER_BEAT))
        if abs(new - old) < 1e-6:
            return
        bar = self.scroll.horizontalScrollBar()
        width = self.scroll.viewport().width()
        if anchor_beat is None:
            # No cursor (the menu, or a shortcut): hold the middle of the view.
            anchor = (bar.value() + width / 2) / old
            keep = width / 2
        else:
            # Ctrl+wheel: the beat under the pointer stays under the pointer.
            # Centring it instead made the song jump sideways on every notch.
            anchor = anchor_beat
            keep = anchor * old - bar.value()
        self.lanes.px_per_beat = new
        self.ruler.px_per_beat = new
        self.lanes.recompute_size()
        self.lanes.invalidate_peaks()
        bar.setValue(max(0, int(anchor * new - keep)))
        self.ruler.offset = bar.value()
        self.ruler.update()
        self._place_range_bar()
        self.zoomChanged.emit(new)

    def zoom_to_fit(self, start_beat: float = 0.0, end_beat: float | None = None) -> None:
        end_beat = end_beat if end_beat is not None else self.studio.project.end_beat()
        span = max(4.0, end_beat - start_beat)
        width = max(200, self.scroll.viewport().width() - 40)
        self.lanes.px_per_beat = float(np.clip(width / span, MIN_PX_PER_BEAT, MAX_PX_PER_BEAT))
        self.ruler.px_per_beat = self.lanes.px_per_beat
        self.lanes.recompute_size()
        self.lanes.invalidate_peaks()
        self.scroll.horizontalScrollBar().setValue(int(start_beat * self.lanes.px_per_beat))
        self.zoomChanged.emit(self.lanes.px_per_beat)

    # -- selection ---------------------------------------------------------
    def _select_track(self, track_id: str) -> None:
        self._auto_expand(track_id)     # a click on the selected track re-opens its takes too
        if (track_id == self.lanes.selected_track
                and track_id == self.headers.selected_id):
            return                      # a press on the lane got here first
        self.lanes.selected_track = track_id
        self.headers.set_selected(track_id)
        self.lanes.update()
        self.trackSelected.emit(track_id)

    def _select_clip(self, clip_id: str) -> None:
        clip = self.studio.project.clip_by_id(clip_id)
        if clip is not None:
            self._select_track(clip.track_id)
            if clip.section_id:
                # The section the clip is in becomes the one being worked on:
                # highlighting it without telling anyone left Record, Tune and
                # Loop acting on whichever section the transport still showed.
                self._select_section(clip.section_id)
        self.clipSelected.emit(clip_id)

    def _select_section(self, section_id: str) -> None:
        self.set_selected_section(section_id)
        self.sectionSelected.emit(section_id)

    def set_selected_section(self, section_id: str) -> None:
        self.ruler.selected_section = section_id
        self.lanes.selected_section = section_id
        self.ruler.update()
        self.lanes.update()

    # -- refresh -----------------------------------------------------------
    def rebuild(self) -> None:
        self.headers.rebuild()
        self.lanes.invalidate_peaks()
        self.lanes.recompute_size()
        self._match_header_height()
        self.ruler.update()
        self._keep_a_part_selected()
        self._update_start_card()
        self._place_range_bar()

    def refresh(self) -> None:
        self.headers.refresh()
        self.pattern_bar.refresh()
        self.lanes.recompute_size()
        self._match_header_height()
        self.lanes.update()
        self.ruler.update()
        self._keep_a_part_selected()
        self._update_start_card()
        self._place_range_bar()

    #: Close the card (its ✕ or Esc): the song starts as one empty singing track, and the card is gone.
    emptySongRequested = Signal()

    #: How many recent songs the card lists.
    CARD_RECENTS = 4

    def _update_start_card(self) -> None:
        """A song with no parts shows how to begin, in the middle of the arrangement: add a track, start
        from scratch, open a song (and the last few), or bring one in. It is not modal -- the menus and the
        transport work around it -- and anything that adds a track (or opens a song) puts it away. Its ✕
        (or Esc) starts an empty song. "Show this at startup" off: a new song skips it (main_window)."""
        card = getattr(self, "_start_card", None)
        if card is None:
            card = self._build_start_card()
        prefs = getattr(self.studio, "prefs", None)
        empty = not self.studio.project.tracks
        card.setVisible(empty)
        if empty:
            self._fill_recents()
            self._card_startup.blockSignals(True)
            self._card_startup.setChecked(bool(getattr(prefs, "start_card", True)))
            self._card_startup.blockSignals(False)
            self._fit_start_card(card)
            card.move(max(0, (self.width() - card.width()) // 2),
                      max(RULER_HEIGHT, (self.height() - card.height()) // 2))
            card.raise_()

    def _build_start_card(self):
        from PySide6.QtGui import QKeySequence, QShortcut
        from PySide6.QtWidgets import QCheckBox, QGridLayout, QToolButton

        card = self._start_card = QFrame(self)
        card.setObjectName("startCard")
        card.setStyleSheet(f"#startCard{{background:{theme.BG_RAISED}; border:1px solid {theme.LINE};"
                           "border-radius:10px;} #startCard QLabel{background:transparent;}")
        # Compact on purpose: with the editor open below, the arrangement can be ~200 px tall.
        box = QVBoxLayout(card)
        box.setContentsMargins(18, 10, 10, 12)
        box.setSpacing(8)
        head = QHBoxLayout()
        title = QLabel("Start your song")
        title.setProperty("role", "title")
        title.setToolTip("Acapella Studio records a cappella songs: one track per voice, sung by you.")
        head.addWidget(title)
        head.addStretch(1)
        close = QToolButton()
        close.setText("✕")
        close.setAutoRaise(True)
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.setToolTip("Close: start from scratch with one empty singing track (Esc)")
        close.setAccessibleName("Close")
        close.clicked.connect(self.emptySongRequested.emit)
        head.addWidget(close)
        self._card_close = close
        box.addLayout(head)
        grid = self._card_grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self._card_buttons = {}
        for i, (label, tip, key) in enumerate((
            ("Add a track", "A singing, vocal-percussion or instrument track", "part"),
            ("Empty song", "Start from scratch: one empty singing track, ready to record", "empty"),
            ("Open a song…  Ctrl+O", "A song you saved before", "open"),
            ("Try the demo song", "Harmony Road: a short finished song to explore", "demo"),
            ("Song library…", "Free choir and a cappella pieces, ready to sing", "library"),
            ("Sheet music…", "PDF or MusicXML: every part with its notes and lyrics", "sheet"),
            ("A recording…", "MP3 or WAV: split a song into one track per singer", "recording"),
            ("A MIDI file…", "One track per MIDI part", "midi"),
        )):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.setMinimumWidth(150)
            if key == "part":
                b.setProperty("role", "primary")
            b.clicked.connect(lambda _c=False, k=key: self._card_chosen(k))
            grid.addWidget(b, i // 2, i % 2)
            self._card_buttons[key] = b
        box.addLayout(grid)
        self._recent_caption = QLabel("RECENT SONGS")
        self._recent_caption.setProperty("role", "group-caption")
        box.addWidget(self._recent_caption)
        self._recent_box = QVBoxLayout()
        self._recent_box.setSpacing(2)
        box.addLayout(self._recent_box)
        startup = QCheckBox("Show this when Acapella Studio starts")
        startup.setToolTip("Off: a new song opens straight away with one empty singing track")
        startup.toggled.connect(self._card_startup_toggled)
        self._card_startup = startup
        box.addWidget(startup)
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), card)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        escape.activated.connect(self.emptySongRequested.emit)
        return card

    def _fit_start_card(self, card) -> None:
        """The card at its natural size, unless the arrangement is too short for it (a short window, or
        the editor open below): then the buttons go four to a row if there is width for it, then the
        recent songs and finally the start-up tick box are left out, so the choices are never cut off."""
        room = max(0, self.height() - RULER_HEIGHT - 8)
        box = card.layout()
        recents = bool(getattr(self, "_card_recents", []))
        steps = [lambda: self._flow_card_grid(4) if self.width() >= 4 * 158 + 40 else None,
                 lambda: self._show_card_recents(False),
                 lambda: self._card_startup.setVisible(False)]
        # Start from everything shown, then give up the least needed first.
        self._flow_card_grid(2)
        self._show_card_recents(recents)
        self._card_startup.setVisible(True)
        for step in [None] + steps:
            if step is not None:
                step()
            box.invalidate()
            box.activate()
            if card.sizeHint().height() <= room:
                break
        card.adjustSize()

    def _flow_card_grid(self, columns: int) -> None:
        grid = self._card_grid
        for i, b in enumerate(self._card_buttons.values()):
            grid.removeWidget(b)
            grid.addWidget(b, i // columns, i % columns)

    def _show_card_recents(self, on: bool) -> None:
        self._recent_caption.setVisible(on)
        for b in getattr(self, "_card_recents", []):
            b.setVisible(on)

    def _card_chosen(self, key: str) -> None:
        if key == "part":
            self.addPartRequested.emit()
        elif key == "empty":
            self.emptySongRequested.emit()
        else:
            self.startRequested.emit(key)

    def _fill_recents(self) -> None:
        from pathlib import Path

        while self._recent_box.count():
            item = self._recent_box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        prefs = getattr(self.studio, "prefs", None)
        recents = prefs.existing_recent()[: self.CARD_RECENTS] if prefs is not None else []
        here = str(self.studio.session.folder or "")
        recents = [r for r in recents if r != here]
        self._recent_caption.setVisible(bool(recents))
        self._card_recents = []
        for path in recents:
            b = QPushButton(Path(path).stem if Path(path).suffix.lower() == ".acapproj" else Path(path).name)
            b.setToolTip(path)
            b.setFlat(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(f"QPushButton{{text-align:left; padding:2px 6px; color:{theme.ACCENT};}}"
                            f"QPushButton:hover{{background:{theme.BG_HOVER};}}")
            b.clicked.connect(lambda _c=False, p=path: self.startRequested.emit("open:" + p))
            self._recent_box.addWidget(b)
            self._card_recents.append(b)

    def _card_startup_toggled(self, on: bool) -> None:
        prefs = getattr(self.studio, "prefs", None)
        if prefs is not None and prefs.start_card != bool(on):
            prefs.start_card = bool(on)
            try:
                prefs.save()
            except Exception:  # noqa: BLE001 - not worth an error
                pass

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        from PySide6.QtCore import QEvent

        if event.type() == QEvent.Type.Resize and obj is self.scroll.viewport()                 and self.lanes.width() < obj.width():
            self.lanes.recompute_size()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        card = getattr(self, "_start_card", None)
        if card is not None and card.isVisible():
            self._update_start_card()

    def _keep_a_part_selected(self) -> None:
        """A song opened (or the selected part deleted) with no part selected left every "this track"
        command -- Tracks > Duplicate / Move / Delete, the Notes tab's part, Takes -- greyed out or empty
        with nothing saying why until a header was clicked. Select the first part instead."""
        tracks = self.studio.project.tracks
        if tracks and self.lanes.selected_track not in {t.id for t in tracks}:
            self._select_track(tracks[0].id)

    def set_playhead(self, beat: float, follow: bool = True) -> None:
        old_x = self.lanes.x_of(self.lanes.playhead_beat)
        self.lanes.playhead_beat = beat
        self.ruler.playhead_beat = beat
        new_x = self.lanes.x_of(beat)
        for x in (old_x, new_x):
            self.lanes.update(QRect(x - 3, 0, 7, self.lanes.height()))
        self.ruler.update()

        if follow:
            bar = self.scroll.horizontalScrollBar()
            view_x = new_x - bar.value()
            width = self.scroll.viewport().width()
            if view_x > width * 0.82 or view_x < 0:
                bar.setValue(max(0, new_x - int(width * 0.2)))

    def update_meters(self) -> None:
        """One call for the window's tick: the per-part meters in the headers."""
        self.headers.update_meters()

    def scroll_to_beat(self, beat: float) -> None:
        bar = self.scroll.horizontalScrollBar()
        bar.setValue(max(0, self.lanes.x_of(beat) - self.scroll.viewport().width() // 6))

    def selected_clip_id(self) -> str:
        return self.lanes.selected_clip

    def selected_track_id(self) -> str:
        return self.lanes.selected_track

    # -- take lanes open for the selected track (and for the take going in) ----------------------
    #: How long the lanes take to grow open or shut.
    EXPAND_MS = 120

    def _expand_after_press(self) -> None:
        pending = getattr(self, "_expand_pending", None)
        self._expand_pending = None
        if pending is not None:
            self._auto_expand(self.lanes.selected_track or pending)

    def _auto_expand(self, track_id: str) -> None:
        """Selecting a track shows its take lanes; selecting another (or none) puts them away again.
        A track whose takes button is on keeps them open whatever is selected (the pin)."""
        if getattr(self.lanes, "_pressed", False):
            # The button is still down on the lanes: opening or shutting lanes now shifts the rows
            # under the pointer mid-drag. Done when it is let go (LanesCanvas.pressReleased).
            self._expand_pending = track_id
            return
        project = self.studio.project
        track = project.track_by_id(track_id) if track_id else None
        target = {}
        if track is not None and project.takes_for(track.id):
            target[track.id] = 1.0                 # (a pinned track too: unpinning it keeps it open)
        for other in list(AUTO_OPEN):
            if other not in target:
                target[other] = 0.0
        if all(abs(AUTO_OPEN.get(k, 0.0) - v) < 1e-6 for k, v in target.items()):
            return
        start = {k: AUTO_OPEN.get(k, 0.0) for k in target}
        from PySide6.QtCore import QVariantAnimation

        old = getattr(self, "_expand_animation", None)
        if old is not None:
            old.stop()
        animation = QVariantAnimation(self)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setDuration(self.EXPAND_MS)

        def step(t) -> None:
            t = float(t)
            for k, v in target.items():
                value = start[k] + (v - start[k]) * t
                if value <= 1e-3 and v == 0.0:
                    AUTO_OPEN.pop(k, None)
                else:
                    AUTO_OPEN[k] = value
            self._relayout_heights()

        animation.valueChanged.connect(step)
        animation.finished.connect(lambda: step(1.0))
        self._expand_animation = animation
        if not self.isVisible():
            step(1.0)                          # nothing to watch: straight there
            return
        animation.start()

    def sync_recording(self) -> None:
        """The window's tick: a take started or stopped. Its lane appears under the track at once and
        fills as it comes in (see LanesCanvas._paint_recording); when it ends it is a take like the others."""
        context = getattr(self.studio, "_recording_context", None)    # cheap: no peaks copied
        tracks = list(context.get("tracks", [])) if isinstance(context, dict) else []
        project = self.studio.project
        wanted = {}
        for track_id in tracks:
            track = project.track_by_id(track_id)
            if track is not None:
                number = getattr(self.studio, "_next_take_number", None)      # the name the take will get
                index = number(track_id) if callable(number) else len(project.takes_for(track_id)) + 1
                wanted[track_id] = RECORDING_TAKES.get(track_id) or f"Take {index}"
        if wanted != RECORDING_TAKES:
            RECORDING_TAKES.clear()
            RECORDING_TAKES.update(wanted)
            self._relayout_heights()

    def refresh_heights(self) -> None:
        """Rows changed height (a drag on a header's edge, zooming every track): headers and lanes follow,
        live and in step, without rebuilding anything."""
        from . import hints

        hints.used("heights")
        self._relayout_heights()

    def _relayout_heights(self) -> None:
        project = self.studio.project
        for track in project.tracks:
            header = self.headers.headers.get(track.id)
            if header is None:
                continue
            header.setFixedHeight(row_height(project, track))
            header.lane_headers.sync()
            if is_collapsed(track):
                header.details.setVisible(False)
            elif header._selected:
                header._show_details(True)
        self.lanes.recompute_size()
        self.lanes.update()
        self._match_header_height()

    # A drag on a lane's bottom edge works exactly like one on its header's.
    def _lane_edge_pressed(self, track_id: str, global_y: float, every: bool) -> None:
        header = self.headers.headers.get(track_id)
        self._edge_header = header
        if header is not None:
            header.start_height_drag(global_y, every)

    def _lane_edge_moved(self, global_y: float) -> None:
        header = getattr(self, "_edge_header", None)
        if header is not None:
            header.drag_height_to(global_y)

    def _lane_edge_released(self) -> None:
        header, self._edge_header = getattr(self, "_edge_header", None), None
        if header is not None:
            header.end_height_drag()

    def _lane_edge_toggled(self, track_id: str, every: bool) -> None:
        header = self.headers.headers.get(track_id)
        if header is not None:
            header.toggle_collapsed(every)

    def scale_heights(self, factor: float) -> None:
        """Every track taller or shorter (Ctrl+Alt+wheel, View > Taller / Shorter tracks)."""
        heights = {}
        for track in self.studio.project.tracks:
            height = max(COLLAPSED_LANE_HEIGHT, min(MAX_LANE_HEIGHT, round(lane_height(track) * factor)))
            heights[track.id] = height + 1 if height == LEGACY_DEFAULT_HEIGHT else height
        self._set_heights(heights, "Track heights")

    def set_all_heights(self, height: int) -> None:
        """Collapse or reset every track (View menu)."""
        self._set_heights({t.id: height for t in self.studio.project.tracks}, "Track heights")

    def _set_heights(self, heights: dict, label: str) -> None:
        project = self.studio.project
        if not heights or all(project.track_by_id(i).height == h for i, h in heights.items()):
            return
        self.studio.session.begin(label, merge=True)
        for track_id, height in heights.items():
            project.track_by_id(track_id).height = height
        self.studio.session.commit("tracks")
        self.refresh_heights()

    def _set_narrow(self, on: bool) -> None:
        self.headers.set_compact(on)
        self.narrow_button.setArrowType(Qt.ArrowType.RightArrow if on else Qt.ArrowType.LeftArrow)
        self.narrow_button.setToolTip("Widen the track list (input, guide, volume and pan)" if on else
                                      "Narrow the track list to give the song more room (click again to widen)")
        # The caption and "+ Add track" would not fit beside it: the button says "+" there.
        self.add_part_button.setText("+" if on else "+ Add track")
        self.add_part_button.setFixedWidth(24 if on else self.add_part_button.sizeHint().width())
        try:
            from . import window_state

            store = window_state.store()
            store.setValue("arrangement/narrow_tracks", bool(on))
            store.sync()
        except Exception:  # noqa: BLE001 - a layout preference, never worth an error
            pass

    def restore_narrow(self) -> None:
        try:
            from . import window_state

            on = str(window_state.store().value("arrangement/narrow_tracks", "false")).lower() == "true"
        except Exception:  # noqa: BLE001
            on = False
        self.narrow_button.setChecked(on)

    def reveal_track(self, track_id: str) -> None:
        """Select a track and scroll it into view -- a new track lands at the bottom of the list,
        which in a four-part song is below the fold: adding one looked like nothing had happened."""
        from PySide6.QtCore import QTimer

        self._select_track(track_id)

        def scroll() -> None:              # after the lanes have taken their new height
            lane = self.lanes.lane_of(track_id)
            if lane is None:
                return
            top, height = lane
            bar = self.scroll.verticalScrollBar()
            view = self.scroll.viewport().height()
            if top < bar.value() or top + height > bar.value() + view:
                bar.setValue(max(0, min(bar.maximum(), top + height - view if height < view else top)))

        QTimer.singleShot(0, scroll)

    # -- clip commands (the Edit menu, and their keys) ---------------------
    def split_selected(self) -> int:
        """Split at the playhead: the selected clips, else the selected part,
        else every track."""
        ids = self.lanes.selected_ids()
        beat = self.studio.position_beat
        if ids:
            made = self.studio.split_at(beat, ids)
        else:
            made = self.studio.split_at(beat, track_id=self.lanes.selected_track or None)
        return len(made)

    def duplicate_selected(self) -> None:
        ids = self.lanes.selected_ids()
        if ids:
            self.lanes.select([c.id for c in self.studio.duplicate_clips(ids)])

    def copy_selected(self) -> int:
        """Ctrl+C: the selected clips onto the clip clipboard."""
        return self.lanes.copy_or_cut(self.lanes.selected_ids())

    def cut_selected(self) -> int:
        """Ctrl+X: copy the selected clips, then take them out (one undo step)."""
        return self.lanes.copy_or_cut(self.lanes.selected_ids(), cut=True)

    def paste_at_playhead(self) -> list:
        """Ctrl+V: the clip clipboard at the playhead, on the selected track."""
        # The playhead sits on an audio frame (15.000018 for beat 15): rounded to 1/960 of a
        # beat (MIDI's finest usual tick), so a paste at a bar line lands on the bar line.
        beat = round(self.studio.position_beat * 960.0) / 960.0
        return self.lanes.paste_at(beat, self.lanes.selected_track or None)

    def delete_selected(self) -> None:
        ids = self.lanes.selected_ids()
        if ids:
            self.studio.delete_clips(ids)
            self.lanes.select([])
        elif self.lanes.selected_patterns:
            # Del is an action shortcut, so it lands here and never reaches the
            # canvas's keyPressEvent. Pattern blocks have to be handled where
            # the shortcut arrives, or Del would silently do nothing to them.
            self.lanes._delete_patterns(list(self.lanes.selected_patterns))

    def toggle_mute_selected(self) -> None:
        # M is a shortcut too, with the same reason to look at pattern blocks.
        chosen = [c for c in self.studio.project.pattern_clips
                  if c.id in self.lanes.selected_patterns]
        if chosen and not self.lanes.selected_ids():
            self.studio.mute_pattern_clips([c.id for c in chosen],
                                           not all(c.mute for c in chosen))
            self.lanes.update()
            return
        ids = self.lanes.selected_ids()
        clips = [self.studio.project.clip_by_id(i) for i in ids]
        if ids:
            self.studio.set_clips_mute(ids, not all(c.mute for c in clips if c))

    def select_all_clips(self) -> None:
        # Every clip you can see: not the older takes muted wholly under the comp (they are not
        # drawn), or Ctrl+A, M, M unmuted every take at once and the part played doubled.
        lanes = self.lanes
        self.lanes.select([c.id for c in self.studio.project.clips
                           if not (c.mute and lanes._under_audible(c) == "all")])
