"""The keyboard map: a picture of the keyboard with what every key does written on it.

Opened from **Map** beside the Keys button (or a right-click on Keys), Help > Keyboard map, or F3.

- The keys that play notes while **Keys** is on are blue and carry their note; when it is on they light
  up solid, because then they play instead of running their shortcut.
- Every other key has the colour of its kind of command (:data:`KINDS`) and a short label.
- The row of buttons on top (or holding Ctrl, Shift or Alt) shows what the keys do with those held.
- Pointing at a key, or pressing it, spells out everything it does. While this window is in front a key
  only looks itself up: R does not start a recording. The note keys do play when Keys is on.

The commands are read from the main window's own menu actions, so a changed key, another scheme or the
single-key shortcuts switched off show here as they are. Keys handled inside an editor's own code, which
no menu knows about, are listed in :data:`EDITOR_KEYS`.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from html import escape

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.computer_keys import (
    NOTE_KEYS,
    OCTAVE_DOWN,
    OCTAVE_UP,
    VELOCITY_DOWN,
    VELOCITY_UP,
    note_name,
)
from . import theme

NOTE = "#4DA3FF"
#: Kind of command -> (legend, colour). Violet is left out: it means "selected" everywhere else.
KINDS = {
    "play": ("Play and record", theme.WARM),
    "edit": ("Edit", "#4FC3A1"),
    "song": ("Song, tracks and tuning", "#E5C04E"),
    "app": ("File, view and help", "#A9B4CC"),
}
_MENU_KIND = {"Transport": "play", "Edit": "edit", "Song": "song", "Tracks": "song", "Sections": "song",
              "Tune": "song", "AI": "song"}

CTRL, SHIFT, ALT, META = (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier,
                          Qt.KeyboardModifier.AltModifier, Qt.KeyboardModifier.MetaModifier)
_MODS = (CTRL, ALT, SHIFT, META)

#: What fits on a key, by command. Anything else shows its menu text, cut to fit.
SHORT = {
    "File > New song from sheet music": "New from sheet", "File > Import MIDI score": "Import MIDI",
    "File > Import sheet music (PDF or MusicXML)": "Import sheet",
    "File > Import from a recording": "Import audio",
    "Edit > Split clips at the playhead": "Split clip", "Edit > Copy clips": "Copy",
    "Edit > Cut clips": "Cut", "Edit > Paste clips at the playhead": "Paste",
    "Edit > Duplicate clips": "Duplicate", "Edit > Mute / unmute clips": "Mute clip",
    "Edit > Delete clips": "Delete", "Edit > Select all clips": "Select all",
    "Edit > Command palette": "Find a command", "Edit > Undo history": "Undo history",
    "Song > Tempo, time signature and key": "Tempo and key",
    "Song > Bar 1 starts at the playhead": "Bar 1 here",
    "Song > Co-writer on a whole section": "Co-write section",
    "Transport > Play from the mouse": "Play from the mouse",
    "Transport > Loop the selection": "Loop selection", "Transport > Discard last take": "Discard take",
    "Transport > Punch on / off": "Punch on / off",
    "Transport > Punch-record the selection": "Punch record", "Transport > Metronome": "Click",
    "Transport > Previous section": "Prev section", "Transport > Loop section": "Loop",
    "Tracks > Duplicate this track": "Copy track", "Tracks > Edit this track's notes": "Edit notes",
    "Tracks > Move track up": "Track up", "Tracks > Move track down": "Track down",
    "Sections > Split at the playhead": "Split section", "Sections > Rename": "Rename section",
    "Tune > Tune this section": "Tune section", "Tune > Tune the whole song": "Tune song",
    "View > Follow the playhead": "Follow play",
    "View > Step sequencer": "Steps", "Audio > Audio settings": "Audio setup",
    "Audio > Re-render everything": "Render again", "AI > Sing tracks in an AI voice": "Sing in AI voice",
    "AI > Talk to Claude": "Ask Claude", "Help > Learn Acapella Studio (lessons)": "Lessons",
    "Help > Keyboard shortcuts": "Change keys", "Help > Keyboard map": "This map",
}

#: Keys an editor handles itself: (keys, short label, what it does, where it works, kind).
EDITOR_KEYS = (
    ("Tab", "Editor / Mixer", "Switch between the editor and the Mixer", "", "app"),
    ("Ctrl+Shift+M", "Keys on / off", "Play notes from the computer keyboard, on and off", "", "play"),
    ("Ctrl+Space", "Talk to Claude", "Talk to Claude by voice", "Claude panel", "song"),
    ("Left", "Nudge left", "Move the selected clips earlier", "Timeline", "edit"),
    ("Right", "Nudge right", "Move the selected clips later", "Timeline", "edit"),
    ("Ctrl+Up", "Prev take", "Switch to the previous take", "Timeline", "edit"),
    ("Ctrl+Down", "Next take", "Switch to the next take", "Timeline", "edit"),
    ("Backspace", "Delete", "Delete the selected clips", "Timeline", "edit"),
    ("Esc", "Clear selection", "Clear the selection", "Timeline", "edit"),
    ("D", "Draw tool", "Draw tool", "Notes", "edit"),
    ("V", "Select tool", "Select tool", "Notes", "edit"),
    ("F", "Fit view", "Fit the notes in view", "Notes", "app"),
    ("Left", "Nudge left", "Move the selected notes earlier", "Notes", "edit"),
    ("Right", "Nudge right", "Move the selected notes later", "Notes", "edit"),
    ("Up", "Note up", "Selected notes up a semitone", "Notes", "edit"),
    ("Down", "Note down", "Selected notes down a semitone", "Notes", "edit"),
    ("Shift+Up", "Octave up", "Selected notes up an octave", "Notes", "edit"),
    ("Shift+Down", "Octave down", "Selected notes down an octave", "Notes", "edit"),
    ("Del", "Delete", "Delete the selected notes", "Notes", "edit"),
    ("Backspace", "Delete", "Delete the selected notes", "Notes", "edit"),
    ("Esc", "Clear selection", "Clear the selection", "Notes", "edit"),
    ("Ctrl+A", "Select all", "Select every note", "Notes", "edit"),
    ("Ctrl+C", "Copy", "Copy the selected notes", "Notes", "edit"),
    ("Ctrl+X", "Cut", "Cut the selected notes", "Notes", "edit"),
    ("Ctrl+V", "Paste", "Paste notes at the playhead", "Notes", "edit"),
    ("Ctrl+D", "Duplicate", "Duplicate the selected notes", "Notes", "edit"),
    ("1", "Move pitch", "Move pitch tool", "Pitch", "edit"),
    ("2", "Move time", "Move time tool", "Pitch", "edit"),
    ("3", "Split tool", "Split tool", "Pitch", "edit"),
    ("Q", "Snap pitch", "Snap the sung notes to pitch", "Pitch", "edit"),
    ("Shift+Q", "Snap time", "Snap the sung notes to the beat", "Pitch", "edit"),
    ("F", "Fit view", "Fit the take in view", "Pitch", "app"),
    ("Ctrl+A", "Select all", "Select every sung note", "Pitch", "edit"),
    ("Ctrl+J", "Join notes", "Join the selected sung notes", "Pitch", "edit"),
    ("Up", "Note up", "Selected sung notes up a semitone", "Pitch", "edit"),
    ("Down", "Note down", "Selected sung notes down a semitone", "Pitch", "edit"),
    ("Shift+Up", "Octave up", "Selected sung notes up an octave", "Pitch", "edit"),
    ("Shift+Down", "Octave down", "Selected sung notes down an octave", "Pitch", "edit"),
    ("Alt+Up", "Fine up", "Selected sung notes up a tenth of a semitone", "Pitch", "edit"),
    ("Alt+Down", "Fine down", "Selected sung notes down a tenth of a semitone", "Pitch", "edit"),
    ("V", "Velocity", "Show the velocity lane", "Step sequencer", "edit"),
    ("Ctrl+D", "Duplicate", "Duplicate the pattern", "Step sequencer", "edit"),
    ("Ctrl+Return", "Place pattern", "Place the pattern at the playhead", "Step sequencer", "edit"),
)

#: The keyboard, row by row: (cap, width in key units) or a gap (a bare number). A US layout without the
#: number pad; the third block of each row is the arrows and the keys above them.
ROWS = (
    (("Esc", 1), 1, *((f"F{n}", 1) for n in range(1, 5)), .5, *((f"F{n}", 1) for n in range(5, 9)), .5,
     *((f"F{n}", 1) for n in range(9, 13))),
    (*((c, 1) for c in "`1234567890-="), ("Backspace", 2), .25, ("Ins", 1), ("Home", 1), ("PgUp", 1)),
    (("Tab", 1.5), *((c, 1) for c in "QWERTYUIOP[]"), ("\\", 1.5), .25, ("Del", 1), ("End", 1), ("PgDown", 1)),
    (("CapsLock", 1.75), *((c, 1) for c in "ASDFGHJKL;'"), ("Return", 2.25)),
    (("Shift", 2.25), *((c, 1) for c in "ZXCVBNM,./"), ("RShift", 2.75), 1.25, ("Up", 1)),
    (("Ctrl", 1.5), ("Meta", 1.25), ("Alt", 1.25), ("Space", 6), ("RAlt", 1.25), ("RMeta", 1.25),
     ("RCtrl", 2.5), .25, ("Left", 1), ("Down", 1), ("Right", 1)),
)
UNITS_WIDE = 18.25
ROW_HIGH = 1.16                       # keys a little taller than wide: room for a two-line label
UNITS_HIGH = 6 * ROW_HIGH + 0.25      # six rows and the gap under the F-keys
_MAC = sys.platform == "darwin"
CAP_TEXT = {"Backspace": "Backspace", "CapsLock": "Caps", "RShift": "Shift", "RAlt": "Alt", "RCtrl": "Ctrl",
            "Meta": "Win", "RMeta": "Win", "Up": "↑", "Down": "↓", "Left": "←", "Right": "→",
            "PgUp": "PgUp", "PgDown": "PgDn", "Return": "Enter"}
if _MAC:                              # Qt's "Ctrl" is Command there, and its "Meta" is Control
    CAP_TEXT.update({"Ctrl": "control", "RCtrl": "control", "Alt": "option", "RAlt": "option",
                     "Meta": "⌘", "RMeta": "⌘", "Return": "return"})
#: Keys typed with Shift on a US keyboard -> the key they are on.
SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./", strict=True))
_ALIASES = {"Enter": "Return", "Backtab": "Tab", "Delete": "Del", "Escape": "Esc"}
_MOD_CAPS = {"Shift": SHIFT, "RShift": SHIFT, "Alt": ALT, "RAlt": ALT,
             **({"Ctrl": META, "RCtrl": META, "Meta": CTRL, "RMeta": CTRL} if _MAC else
                {"Ctrl": CTRL, "RCtrl": CTRL, "Meta": META, "RMeta": META})}
_MOD_KEYS = {Qt.Key.Key_Control: CTRL, Qt.Key.Key_Shift: SHIFT, Qt.Key.Key_Alt: ALT, Qt.Key.Key_Meta: META}
_CONTROLS = {OCTAVE_DOWN: ("Oct −", "Octave down"), OCTAVE_UP: ("Oct +", "Octave up"),
             VELOCITY_DOWN: ("Soft", "Softer"), VELOCITY_UP: ("Loud", "Harder")}


@dataclass(frozen=True)
class Binding:
    """One thing one key press does."""

    cap: str                # the key on the map
    mods: int               # the modifiers held with it
    keys: str               # as the user reads it: "Ctrl+Shift+S"
    short: str              # on the key
    text: str               # spelled out
    where: str              # "" everywhere, else the editor it works in
    kind: str               # one of KINDS


def mods_value(mods) -> int:
    return sum(m.value for m in _MODS if mods & m)


def cap_for(key: int, mods) -> tuple[str, int]:
    """The key on the map (or its name, when it is not on it) and the modifiers held with it."""
    name = QKeySequence(int(key)).toString(QKeySequence.SequenceFormat.PortableText)
    held = mods_value(mods)
    if name in SHIFTED:
        return SHIFTED[name], held | SHIFT.value
    if key == Qt.Key.Key_Backtab:
        held |= SHIFT.value
    return _ALIASES.get(name, name), held


def _binding(sequence: QKeySequence, short: str, text: str, where: str, kind: str) -> Binding | None:
    if sequence.isEmpty():
        return None
    combo = sequence[0]
    cap, mods = cap_for(combo.key(), combo.keyboardModifiers())
    return Binding(cap, mods, sequence.toString(QKeySequence.SequenceFormat.NativeText), short, text, where, kind)


def bindings_of(commands: dict) -> list[Binding]:
    """Every key in use: the main window's menu commands (its ``_commands``), then the editors' own."""
    found = []
    for command, (action, _menu, _text, _default, _originals) in commands.items():
        name = command.rstrip(".")
        menu, _, text = name.partition(" > ")
        scoped = action.shortcutContext() == Qt.ShortcutContext.WidgetWithChildrenShortcut
        for sequence in action.shortcuts():
            found.append(_binding(sequence, SHORT.get(name, text), text, "Timeline" if scoped else "",
                                  _MENU_KIND.get(menu, "app")))
    for keys, short, text, where, kind in EDITOR_KEYS:
        found.append(_binding(QKeySequence(keys), short, text, where, kind))
    return [b for b in found if b is not None]


def _mix(color: str, amount: float, base: str = theme.BG_RAISED) -> QColor:
    a, b = QColor(color), QColor(base)
    return QColor(*(round(x * amount + y * (1 - amount)) for x, y in
                    ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue()))))


class KeyboardPicture(QWidget):
    """The keyboard itself. Knows nothing of the app: it is given bindings and which layer to show."""

    pointed = Signal(str)               # the key under the mouse, or "" when it leaves
    capClicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(880, int(880 / UNITS_WIDE * UNITS_HIGH))
        self.setAccessibleName("Keyboard map")
        self.by_key: dict[tuple[str, int], list[Binding]] = {}
        self.layer = 0
        self.keyboard = None            # the ComputerKeyboard: its octave and the notes held
        self.notes_on = False
        self.current = ""               # the key pointed at or pressed

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return QSize(1130, int(1130 / UNITS_WIDE * UNITS_HIGH))

    # -- where the keys are -------------------------------------------------------------
    def cap_rects(self) -> dict[str, QRectF]:
        unit = min(self.width() / UNITS_WIDE, self.height() / UNITS_HIGH)
        left = (self.width() - unit * UNITS_WIDE) / 2
        rects, gap = {}, max(2.0, unit * 0.06)
        for r, row in enumerate(ROWS):
            x, y = 0.0, r * ROW_HIGH + (0.25 if r else 0.0)
            for item in row:
                if not isinstance(item, tuple):
                    x += item
                    continue
                cap, width = item
                rects[cap] = QRectF(left + x * unit, y * unit, width * unit - gap, ROW_HIGH * unit - gap)
                x += width
        return rects

    def cap_at(self, point: QPointF) -> str:
        return next((cap for cap, rect in self.cap_rects().items() if rect.contains(point)), "")

    # -- what a key is ------------------------------------------------------------------
    def note_label(self, cap: str) -> str:
        """The note a key plays ("C4"), or what it changes ("Oct +"); "" when it is not one of those."""
        if cap in NOTE_KEYS:
            pitch = (self.keyboard.base if self.keyboard is not None else 60) + NOTE_KEYS[cap]
            return note_name(pitch) if pitch <= 127 else ""
        return _CONTROLS[cap][0] if cap in _CONTROLS else ""

    def shows_note(self, cap: str) -> bool:
        """Notes are played by the bare key: with Ctrl, Alt or Shift held it is a shortcut again."""
        return self.layer == 0 and bool(self.note_label(cap))

    # -- mouse --------------------------------------------------------------------------
    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt's name
        cap = self.cap_at(event.position())
        if cap != self.current:
            self.current = cap
            self.pointed.emit(cap)
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt's name
        self.current = ""
        self.pointed.emit("")
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt's name
        cap = self.cap_at(event.position())
        if cap:
            self.capClicked.emit(cap)

    # -- drawing ------------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt's name
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for cap, rect in self.cap_rects().items():
            self._draw_cap(p, cap, rect)
        p.end()

    def _font(self, px: float, bold: bool = False) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(max(9, round(px)))
        font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
        return font

    def _draw_cap(self, p: QPainter, cap: str, rect: QRectF) -> None:
        size = rect.height() / ROW_HIGH
        found = self.by_key.get((cap, self.layer), [])
        note = self.note_label(cap) if self.shows_note(cap) else ""
        playing = bool(note) and self.notes_on
        modifier = _MOD_CAPS.get(cap)
        text, dim = QColor(theme.TEXT), QColor(theme.TEXT_DIM)
        if playing:
            held = self.keyboard is not None and cap in self.keyboard.held
            sharp = "#" in note
            fill = QColor("#FFFFFF") if held else _mix(NOTE, 0.5 if sharp or cap in _CONTROLS else 1.0)
            border = QColor(NOTE)
            if held or not (sharp or cap in _CONTROLS):
                text = dim = QColor("#0B0E14")
            else:
                dim = text
        elif note:
            fill, border = _mix(NOTE, 0.20), QColor(NOTE)
        elif found:
            color = KINDS[found[0].kind][1]
            fill, border = _mix(color, 0.20), _mix(color, 0.65)
        elif modifier is not None and self.layer & modifier.value:
            fill, border = QColor(theme.BG_HOVER), QColor(theme.TEXT)
        else:
            fill, border = QColor(theme.BG), QColor(theme.LINE)
            text = QColor(theme.TEXT_DIM if modifier is not None else theme.TEXT_FAINT)
        if cap == self.current:
            border = QColor(theme.TEXT)
        p.setPen(QPen(border, 2 if cap == self.current else 1))
        p.setBrush(fill)
        p.drawRoundedRect(rect.adjusted(.5, .5, -.5, -.5), 5, 5)

        inner = rect.adjusted(size * .10, size * .07, -size * .08, -size * .07)
        p.setPen(text)
        p.setFont(self._font(size * .24, bold=True))
        p.drawText(inner, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, CAP_TEXT.get(cap, cap))
        if playing:
            p.setFont(self._font(size * (.30 if cap in NOTE_KEYS else .24), bold=True))
            p.drawText(inner, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, note)
            return
        if note:
            p.setPen(QColor(NOTE))
            p.setFont(self._font(size * .19, bold=True))
            p.drawText(inner, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, note)
        if not found:
            return
        first = found[0]
        p.setPen(text)
        body = QRectF(inner.left(), inner.top() + size * .31, inner.width(), inner.height() - size * .31)
        where = first.where if len({b.where for b in found}) == 1 else ""
        if where:                       # works in one editor only: say which
            small = self._font(size * .15)
            p.setFont(small)
            p.setPen(dim)
            p.drawText(body, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                       QFontMetricsF(small).elidedText(where, Qt.TextElideMode.ElideRight, body.width()))
            body.setBottom(body.bottom() - size * .17)
        p.setPen(text)
        font = self._font(size * .175)
        p.setFont(font)
        p.drawText(body, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                   "\n".join(wrap(first.short, QFontMetricsF(font), body.width(), body.height())))


def wrap(text: str, metrics: QFontMetricsF, width: float, height: float) -> list[str]:
    """``text`` in lines that fit the box, the last cut with an ellipsis."""
    lines, rest = [], text.split()
    room = max(1, int((height + metrics.leading()) // metrics.height()))
    while rest:
        line = rest.pop(0)
        while rest and metrics.horizontalAdvance(f"{line} {rest[0]}") <= width:
            line = f"{line} {rest.pop(0)}"
        if len(lines) == room - 1:
            line, rest = " ".join([line, *rest]), []
        lines.append(metrics.elidedText(line, Qt.TextElideMode.ElideRight, width))
    return lines


class KeyboardMap(QDialog):
    """The window around the picture. Stays open beside the studio; Esc, F3 or Map closes it."""

    HINT = "Point at a key, or press it, to see what it does. Shortcuts do not run while this window is in front."

    def __init__(self, commands: dict, keys_button, edit_shortcuts, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard map")
        self.setModal(False)
        self.commands = commands
        self.keys_button = keys_button
        self.edit_shortcuts = edit_shortcuts
        self._chosen_layer = 0              # the button pressed; held modifiers show theirs meanwhile
        root = QVBoxLayout(self)
        root.setContentsMargins(theme.SPACE_L, theme.SPACE_M, theme.SPACE_L, theme.SPACE_M)
        root.setSpacing(theme.SPACE_M)

        self.top = QHBoxLayout()
        self.top.setSpacing(theme.SPACE_XS)
        self.layers = QButtonGroup(self)
        self.layers.setExclusive(True)
        self.layers.idClicked.connect(self._layer_clicked)
        self.top.addStretch(1)
        self.play_notes = self._button("Play notes with the blue keys",
                                       "Turn Keys on or off: the blue keys play the selected instrument track "
                                       "(Ctrl+Shift+M)")
        self.play_notes.setCheckable(True)
        self.play_notes.setChecked(keys_button.isChecked())
        self.play_notes.toggled.connect(keys_button.setChecked)
        self.top.addWidget(self.play_notes)
        root.addLayout(self.top)

        self.picture = KeyboardPicture()
        self.picture.keyboard = keys_button.keys
        self.picture.pointed.connect(self._describe)
        self.picture.capClicked.connect(self._cap_clicked)
        root.addWidget(self.picture, 1)

        self.detail = QLabel()
        self.detail.setTextFormat(Qt.TextFormat.RichText)
        self.detail.setWordWrap(True)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.detail.setFixedHeight(3 * self.detail.fontMetrics().lineSpacing() + theme.SPACE_XS)
        root.addWidget(self.detail)

        bottom = QHBoxLayout()
        bottom.setSpacing(theme.SPACE_M)
        for name, color in (("Plays notes when Keys is on", NOTE), *KINDS.values()):
            swatch = QLabel(f"<span style='color:{color}'>■</span> {name}")
            swatch.setProperty("role", "dim")
            bottom.addWidget(swatch)
        bottom.addStretch(1)
        change = self._button("Change keys...", "Give any command another key, or switch to FL Studio's or "
                                                "Ableton Live's keys")
        change.clicked.connect(lambda: self.edit_shortcuts())
        bottom.addWidget(change)
        root.addLayout(bottom)

        keys_button.changed.connect(self._keys_changed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.refresh()

    def _button(self, text: str, tip: str) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setAutoDefault(False)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)       # every key press is the picture's
        return button

    # -- what it shows ------------------------------------------------------------------
    def refresh(self) -> None:
        """Read the keys again: a command's key was changed."""
        by_key: dict[tuple[str, int], list[Binding]] = {}
        for binding in bindings_of(self.commands):
            by_key.setdefault((binding.cap, binding.mods), []).append(binding)
        self.picture.by_key = by_key
        for button in self.layers.buttons():
            self.layers.removeButton(button)
            self.top.removeWidget(button)
            button.deleteLater()
        used = sorted({0, *(mods for _cap, mods in by_key)}, key=_layer_order)
        for at, mods in enumerate(used):
            name = layer_name(mods)
            button = self._button(name, f"What the keys do with {name} held" if mods
                                  else "What the keys do on their own")
            button.setCheckable(True)
            self.layers.addButton(button, self._layer_id(mods))
            self.top.insertWidget(at, button)
        if self._chosen_layer not in used:
            self._chosen_layer = 0
        self._show_layer(self._chosen_layer)
        self._keys_changed()

    @staticmethod
    def _layer_id(mods: int) -> int:
        return mods >> 24                   # button ids are 32-bit signed, and Qt's flags do not fit

    def _layer_clicked(self, layer: int) -> None:
        self._chosen_layer = layer << 24
        self._show_layer(self._chosen_layer)

    def _show_layer(self, mods: int) -> None:
        button = self.layers.button(self._layer_id(mods))
        if button is not None:
            button.setChecked(True)
        self.picture.layer = mods
        self.picture.update()
        self._describe(self.picture.current)

    def _cap_clicked(self, cap: str) -> None:
        """Clicking Ctrl, Shift or Alt on the picture adds or removes it."""
        modifier = _MOD_CAPS.get(cap)
        if modifier is not None and self.layers.button(self._layer_id(self.picture.layer ^ modifier.value)):
            self._chosen_layer = self.picture.layer ^ modifier.value
            self._show_layer(self._chosen_layer)

    def _keys_changed(self) -> None:
        """Keys went on or off, moved an octave, or a note started or stopped."""
        on = self.keys_button.isChecked()
        self.play_notes.setChecked(on)
        self.picture.notes_on = on
        self.picture.update()
        self._describe(self.picture.current)

    def lines_for(self, cap: str) -> list[tuple[str, str, str]]:
        """Everything a key does: (keys, what, where), the layer in sight first."""
        lines = []
        note = self.picture.note_label(cap)
        if note:
            what = f"Play {note}" if cap in NOTE_KEYS else _CONTROLS[cap][1]
            note_line = (cap, what, "" if self.picture.notes_on else "when Keys is on")
        layers = sorted({m for c, m in self.picture.by_key if c == cap},
                        key=lambda m: (m != self.picture.layer, _layer_order(m)))
        if note and self.picture.layer == 0:
            lines.append(note_line)
        for mods in layers:
            if note and self.picture.notes_on and not mods:
                continue                    # it plays its note instead
            lines += [(b.keys, b.text, b.where) for b in self.picture.by_key[(cap, mods)]]
        if note and self.picture.layer != 0:
            lines.append(note_line)
        return lines

    def _describe(self, cap: str) -> None:
        if not cap:
            self.detail.setText(f"<span style='color:{theme.TEXT_DIM}'>{self.HINT}</span>")
            return
        name = escape(CAP_TEXT.get(cap, cap))
        lines = self.lines_for(cap)
        if not lines:
            what = "Hold it, or click it, to see its shortcuts." if cap in _MOD_CAPS else "Free: does nothing."
            self.detail.setText(f"<b>{name}</b> &nbsp; <span style='color:{theme.TEXT_DIM}'>{what}</span>")
            return
        self.detail.setText(" &nbsp;&nbsp; ".join(
            f"<b>{escape(keys)}</b>&nbsp;{escape(what)}"
            + (f" <span style='color:{theme.TEXT_DIM}'>({escape(where)})</span>" if where else "")
            for keys, what, where in lines))

    # -- keys pressed while it is in front ----------------------------------------------
    def event(self, event) -> bool:
        # Claimed here, the key never reaches the studio's shortcuts, which work in every window.
        if event.type() == QEvent.Type.ShortcutOverride:
            event.accept()
            return True
        if event.type() == QEvent.Type.KeyPress:
            self._look_up(event)            # here, not in keyPressEvent: Tab never gets that far
            return True
        if event.type() == QEvent.Type.KeyRelease:
            self._held(event.modifiers() & ~_MOD_KEYS.get(event.key(), Qt.KeyboardModifier.NoModifier))
            return True
        if event.type() == QEvent.Type.WindowDeactivate:
            self._show_layer(self._chosen_layer)
        return super().event(event)

    def _held(self, mods) -> None:
        value = mods_value(mods)
        self._show_layer(value if value and self.layers.button(self._layer_id(value)) else self._chosen_layer)

    def _look_up(self, event) -> None:
        key = event.key()
        if key in _MOD_KEYS:
            self._held(event.modifiers() | _MOD_KEYS[key])
            return
        cap, mods = cap_for(key, event.modifiers())
        closes = any(b.text == "Keyboard map" for b in self.picture.by_key.get((cap, mods), ()))
        if closes or (key == Qt.Key.Key_Escape and not mods):
            self.close()
            return
        self.picture.current = cap
        self._held(event.modifiers())


def _layer_order(mods: int) -> tuple:
    """Key alone, Ctrl, Shift, Alt, then the pairs in that order."""
    held = [i for i, m in enumerate((CTRL, SHIFT, ALT, META)) if mods & m.value]
    return len(held), held


def layer_name(mods: int) -> str:
    """"Ctrl+Shift", as this computer writes it; "Key alone" for no modifier."""
    if not mods:
        return "Key alone"
    names = {CTRL: "Ctrl", ALT: "Alt", SHIFT: "Shift", META: "Win"}
    if _MAC:
        names = {CTRL: "⌘", ALT: "⌥", SHIFT: "⇧", META: "⌃"}
    return "+".join(names[m] for m in _MODS if mods & m.value)
