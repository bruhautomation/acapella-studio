"""The MIDI keyboard: which one plays, which track it plays, and a light that shows it works.

Shown in Audio > MIDI keyboard... and as a page of Audio > Set up audio. The same
small light sits in the transport bar.

How it works, in one place:
- A MIDI keyboard plays an **instrument track**: the one that is record-armed (R), or
  if none is, the one selected. Arm it to record what you play into its notes.
- Each instrument track can listen to one keyboard ("Plays from" in its header), or
  to the default chosen here. "Any connected keyboard" plays from all of them.
- Playing and recording a keyboard needs the real-time engine.
"""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .widgets import compact

ANY = "Any connected keyboard"


class MidiLight(QLabel):
    """Lights up for a moment whenever MIDI arrives (notes, knobs, pedals)."""

    def __init__(self, studio, text: str = "MIDI", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.studio = studio
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(18)
        self.setMinimumWidth(42)
        self.setToolTip("Lights up when your MIDI keyboard or controller sends something. "
                        "Set it up in Audio > MIDI keyboard.")
        self._lit = None
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._tick()

    def _tick(self) -> None:
        lit = time.monotonic() - float(getattr(self.studio, "midi_activity_at", 0.0) or 0.0) < 0.25
        if lit == self._lit:
            return
        self._lit = lit
        self.setStyleSheet(
            f"QLabel{{border-radius:4px;padding:0 5px;font-size:9px;font-weight:700;"
            f"background:{theme.ACCENT if lit else theme.BG_RAISED};"
            f"color:{'#10131a' if lit else theme.TEXT_DIM};border:1px solid {theme.LINE};}}")


class ComputerKeysButton(QPushButton):
    """The computer keyboard as a MIDI keyboard, on and off (Ctrl+Shift+M).

    While it is on, the note keys (A to ' and W E T Y U O P) and Z X C V play the
    instrument track the MIDI keyboard plays, and none of the app's single-key
    shortcuts fire for them: the keys are taken before Qt matches shortcuts. Typing
    in a text box, a key with Ctrl, Alt or Shift, and another open window are left
    alone. Space (play) and every other key work as usual."""

    TIP = ("Play the selected instrument track from the computer keyboard (Ctrl+Shift+M).\n"
           "A S D F G H J K L ; '  white keys    W E T Y U O P  black keys\n"
           "Z / X  octave down / up    C / V  softer / harder\n"
           "While it is on those keys play notes instead of their usual shortcuts.\n"
           "Right-click for a map of the whole keyboard (F3).")

    #: On or off, another octave or loudness, a note started or stopped (the keyboard map shows them).
    changed = Signal()
    mapRequested = Signal()

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QKeySequence, QShortcut

        from ..core.computer_keys import ComputerKeyboard
        from .icons import icon

        super().__init__("Keys", parent)
        self.studio = studio
        self.keys = ComputerKeyboard()
        self.setCheckable(True)
        self.setToolTip(self.TIP)
        self.setAccessibleName("Computer keyboard plays notes")
        self.setIcon(icon("keyboard", theme.TEXT_DIM, active=theme.ON_TOGGLE))
        self.setIconSize(QSize(14, 14))
        self.setFixedHeight(theme.HEIGHT_S)
        self.setProperty("role", "compact")
        self.setText("C#4 · 127")
        self.setMinimumWidth(self.sizeHint().width())   # the widest it shows: no jumping
        self.setText("Keys")
        self.toggled.connect(self._toggled)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(lambda _pos: self.mapRequested.emit())
        #: The keyboard map, once open: the keys play while it is in front too.
        self.map_window: QWidget | None = None
        self._filtering = False
        self._shortcut = None
        self._said_no_track = False
        # The window's own shortcut, made once this button is in a window.
        QTimer.singleShot(0, lambda: self._make_shortcut(QShortcut, QKeySequence))

    def _make_shortcut(self, QShortcut, QKeySequence) -> None:
        if self._shortcut is None and self.window() is not None:
            self._shortcut = QShortcut(QKeySequence("Ctrl+Shift+M"), self.window())
            self._shortcut.activated.connect(self.toggle)

    # -- on / off ----------------------------------------------------------
    def _toggled(self, on: bool) -> None:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if on and not self._filtering:
            app.installEventFilter(self)
            self._filtering = True
            self._said_no_track = False
            track = self.studio.keyboard_track()
            if track is None:
                self._say("Select an instrument track: the computer keyboard plays it.")
                self._said_no_track = True
            else:
                self._say(f"The computer keyboard plays {track.name} ({self.keys.describe()}).")
        elif not on and self._filtering:
            app.removeEventFilter(self)
            self._filtering = False
            self._all_off()
        self._show()

    def _show(self) -> None:
        from ..core.computer_keys import note_name

        self.setText(f"{note_name(self.keys.base)} · {self.keys.velocity}" if self.isChecked() else "Keys")
        self.changed.emit()

    def _say(self, text: str) -> None:
        try:
            self.studio.note_message(text)
        except Exception:  # noqa: BLE001
            pass

    def _all_off(self) -> None:
        self.keys.release_all()
        self.changed.emit()
        try:
            self.studio.keyboard_all_off()
        except Exception:  # noqa: BLE001
            pass

    # -- the keys ----------------------------------------------------------
    def _key_name(self, event) -> str:
        key = event.key()
        if Qt.Key.Key_A <= key <= Qt.Key.Key_Z:
            return chr(key)
        if key == Qt.Key.Key_Semicolon:
            return ";"
        if key == Qt.Key.Key_Apostrophe:
            return "'"
        return ""

    def _ours(self, event) -> str:
        """The key's name when the keyboard should take it, else ""."""
        from PySide6.QtWidgets import (
            QAbstractSpinBox,
            QApplication,
            QLineEdit,
            QPlainTextEdit,
            QTextEdit,
        )

        from ..core.computer_keys import ALL_KEYS

        mods = event.modifiers()
        if mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier
                   | Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.ShiftModifier):
            return ""
        name = self._key_name(event)
        if name not in ALL_KEYS:
            return ""
        if QApplication.activeWindow() not in (self.window(), self.map_window or self.window()):
            return ""                                  # a dialog or another window is in front
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return ""                                  # typing
        if isinstance(focus, QComboBox) and focus.isEditable():
            return ""
        return name

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt's name
        from PySide6.QtCore import QEvent

        kind = event.type()
        if kind == QEvent.Type.ApplicationDeactivate:
            self._all_off()                            # keys held while switching away
            return False
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            return False
        name = self._ours(event)
        if not name:
            if kind == QEvent.Type.KeyRelease and self._key_name(event) in self.keys.held:
                self._release(self._key_name(event))   # let go after Shift went down, say
            return False
        event.accept()
        if kind == QEvent.Type.ShortcutOverride:
            return True                                # no shortcut fires: the key comes to us
        # Taken where it first arrives (the window), so no widget sees it and it is
        # handled once.
        if event.isAutoRepeat():
            return True
        if kind == QEvent.Type.KeyPress:
            self._press(name)
        else:
            self._release(name)
        return True

    def _press(self, name: str) -> None:
        what = self.keys.press(name)
        if what is None:
            return
        if what[0] == "on":
            why = self.studio.keyboard_note(what[1], what[2], on=True)
            if why and not self._said_no_track:
                self._say(why)
                self._said_no_track = True
            elif not why:
                self._said_no_track = False
            self.changed.emit()
        else:
            self._show()

    def _release(self, name: str) -> None:
        pitch = self.keys.release(name)
        if pitch is not None:
            self.studio.keyboard_note(pitch, 0, on=False)
            self.changed.emit()


class MidiPanel(QWidget):
    """Pick the keyboard; see that it works and what it plays."""

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        intro = QLabel(
            "A MIDI keyboard plays an <b>instrument track</b>: the record-armed one (R), or the "
            "selected one. Arm it and press Record to write what you play into its notes. "
            "Knobs and faders can move mixer controls: right-click a mixer channel and choose "
            "MIDI learn.")
        intro.setWordWrap(True)
        root.addWidget(intro)
        compact(intro, "Plays the armed or selected instrument track.")

        row = QHBoxLayout()
        row.addWidget(QLabel("Keyboard"))
        self.device = QComboBox()
        self.device.setMinimumWidth(260)
        self.device.setToolTip("The keyboard instrument tracks play from, unless a track picks its own")
        self.device.currentIndexChanged.connect(self._chosen)
        row.addWidget(self.device, 1)
        self.rescan = QPushButton("Look again")
        self.rescan.setToolTip("Plugged a keyboard in? Look for it again")
        self.rescan.clicked.connect(self.refresh)
        row.addWidget(self.rescan)
        self.light = MidiLight(studio, "MIDI IN")
        row.addWidget(self.light)
        root.addLayout(row)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color:{theme.TEXT_DIM};")
        root.addWidget(self.status)
        self.plays = QLabel("")
        self.plays.setWordWrap(True)
        root.addWidget(self.plays)
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._show_target)
        self._timer.start()

        # How each device is read: MPE or a plain keyboard, bend range, velocity curve,
        # what each message controls, a live meter per message and a dot per finger.
        from .midi_mapping import MidiMappingPanel

        self.mapping = MidiMappingPanel(studio)
        root.addWidget(self.mapping)
        self.refresh()

    def devices(self) -> list[str]:
        engine = self.studio.engine
        if not getattr(self.studio, "realtime", False) or not hasattr(engine, "midi_devices"):
            return []
        try:
            return list(engine.midi_devices())
        except Exception:  # noqa: BLE001
            return []

    def refresh(self) -> None:
        names = self.devices()
        self.studio.midi_device_names = list(names)
        current = getattr(self.studio.prefs, "midi_input", "")
        self.device.blockSignals(True)
        self.device.clear()
        self.device.addItem(ANY, "")
        for name in names:
            self.device.addItem(name, name)
        if current and current not in names:
            self.device.addItem(f"{current} (not connected)", current)
        self.device.setCurrentIndex(max(0, self.device.findData(current)))
        self.device.blockSignals(False)
        if hasattr(self, "mapping"):
            self.mapping.refresh(names)
        if not getattr(self.studio, "realtime", False):
            self.status.setText("Needs the real-time engine (Audio settings).")
            self.status.setToolTip("MIDI keyboards need the real-time engine (Audio settings > Engine). On the "
                                   "classic engine, write notes in the Notes tab instead.")
        elif names:
            self.status.setText(f"Connected: {', '.join(names)}. Play a key: the light should flash.")
        else:
            self.status.setText("No MIDI keyboard found. Plug one in.")
            self.status.setToolTip("Plug one in (USB), wait a moment, then press Look again. Its own driver may "
                                   "need installing first.")
        self._show_target()

    def _chosen(self, _index: int) -> None:
        self.studio.prefs.midi_input = self.device.currentData() or ""
        self.studio.prefs.save()
        self.studio.emit("tracks")                 # re-point the keyboard

    def _show_target(self) -> None:
        track = self.studio.midi_track() if hasattr(self.studio, "midi_track") else None
        if track is None:
            self.plays.setText("Playing: nothing. Select an instrument track.")
            self.plays.setToolTip("Select (or arm) an instrument track to play it. Add one with Tracks > Add a "
                                  "track > Instrument.")
        else:
            from html import escape

            self.plays.setText(f"Playing: <b>{escape(track.name)}</b> ({escape(_instrument_name(track))}).")


def _instrument_name(track) -> str:
    inst = getattr(track, "instrument", None)
    if inst is None:
        return "synth"
    if inst.kind == "vst3":
        from pathlib import Path
        return inst.plugin_name or Path(inst.plugin_path).stem
    if inst.kind == "sampler":
        sampler = getattr(inst, "sampler", None)
        sound = getattr(sampler, "name", "") or getattr(sampler, "file", "")
        return f"built-in sampler, {sound}" if sound else "built-in sampler"
    return f"built-in synth, {inst.preset}"


class MidiDialog(QDialog):
    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("MIDI keyboard")
        self.setMinimumWidth(640)
        root = QVBoxLayout(self)
        self.panel = MidiPanel(studio)
        # The panel scrolls rather than squeezing: on a short screen the layout pressed every row below
        # its height and the drop-downs' text was cut through ("Plav notes").
        from PySide6.QtWidgets import QScrollArea

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.panel)
        root.addWidget(scroll, 1)
        screen = self.screen().availableGeometry() if self.screen() else None
        want = self.panel.sizeHint().height() + 70
        self.resize(max(640, self.panel.sizeHint().width() + 30),
                    min(want, int(screen.height() * 0.9)) if screen is not None else want)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.button(QDialogButtonBox.StandardButton.Close).setToolTip('Close this window')
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)
        root.addWidget(box)
