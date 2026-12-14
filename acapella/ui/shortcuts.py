"""Keyboard shortcut schemes, and the user's own changes on top of them.

A command is named by where it lives in the menus ("Transport > Play / pause").
Its key is, in order: the user's own setting (``prefs.shortcuts``), the chosen
scheme's key, then Acapella Studio's default (the one the menu was built with).

The FL Studio and Ableton Live schemes move the commands those programs' users
reach for without thinking -- record, loop, the piano roll, the mixer, split --
to the keys those programs use, and move whatever Acapella Studio had there out of the
way so no key is claimed twice. Everything else keeps Acapella Studio's key.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

DEFAULT_SCHEME = "Acapella Studio"

#: Scheme -> command -> keys. Only what differs from Acapella Studio's own keys.
SCHEMES: dict[str, dict[str, str]] = {
    "Acapella Studio": {},
    "FL Studio": {
        "Transport > Record": "R",
        "Transport > Loop section": "L",
        "Transport > Metronome": "Ctrl+M",           # FL's metronome key
        "Tracks > Edit this track's notes": "F7",      # FL's piano roll
        "View > Mixer": "F9",
        "View > Arrangement": "F5",                  # FL's playlist
        "File > Export...": "Ctrl+R",                # FL: render to WAV
        "Audio > Re-render everything": "",
        "Edit > Duplicate clips": "Ctrl+B",         # FL's duplicate
    },
    "Ableton Live": {
        "Transport > Record": "F9",
        "Transport > Loop section": "Ctrl+L",
        "Transport > Metronome": "O",
        "Edit > Split clips at the playhead": "Ctrl+E",
        "Edit > Mute / unmute clips": "0",
        "Tracks > Add a track": "Ctrl+T",              # Ableton: new audio track
        "Tracks > Add an instrument track...": "Ctrl+Shift+T",   # new MIDI track
        "Tune > Tune this section": "Ctrl+Alt+T",
        "Tune > Tune the whole song": "Ctrl+Alt+Shift+T",
        "View > Mixer": "Ctrl+Alt+M",
        "File > Export...": "Ctrl+Shift+R",          # Ableton: export audio
        "Audio > Re-render everything": "",
    },
}


def schemes() -> list[str]:
    return list(SCHEMES)


def normalise(keys: str) -> str:
    """The canonical spelling of a key sequence ("ctrl+shift+s" -> "Ctrl+Shift+S")."""
    if not keys:
        return ""
    return QKeySequence(keys).toString(QKeySequence.SequenceFormat.PortableText)


#: Commands renamed since keys could be customised: old name -> new.
RENAMED = {"Transport > Record section": "Transport > Record",
           "Tracks > Groups (VCA)...": "Tracks > Track groups..."}


def effective(command: str, default: str, scheme: str, overrides: dict[str, str]) -> str:
    for old, new in RENAMED.items():                # a key chosen under the old name still holds
        if command == new and new not in overrides and old in overrides:
            return normalise(overrides[old])
    if command in overrides:
        return normalise(overrides[command])
    table = SCHEMES.get(scheme) or {}
    if command in table:
        return normalise(table[command])
    return normalise(default)


def resolve(defaults: dict[str, str], scheme: str, overrides: dict[str, str]) -> dict[str, str]:
    return {cmd: effective(cmd, d, scheme, overrides) for cmd, d in defaults.items()}


#: Kept in ``prefs.shortcuts`` beside the user's keys (no command has this name): "off" turns the
#: single-key shortcuts off. Absent means on, the default.
SINGLE_KEYS_PREF = "(setting) single-key shortcuts"


def single_keys_on(overrides: dict[str, str]) -> bool:
    return (overrides or {}).get(SINGLE_KEYS_PREF, "on") != "off"


def is_single_key(keys: str) -> bool:
    """A bare letter or digit ("R", "0"): one stray press anywhere in the window runs it.
    Space, Return, Esc, Delete, F-keys and anything held with Ctrl, Alt or Shift are not."""
    keys = normalise(keys)
    return len(keys) == 1 and keys.isalnum()


def without_single_keys(keys: dict[str, str]) -> dict[str, str]:
    """``keys`` with every single-key shortcut taken off (the setting is off)."""
    return {cmd: ("" if is_single_key(k) else k) for cmd, k in keys.items()}


def conflicts(keys: dict[str, str]) -> dict[str, list[str]]:
    """Keys claimed by more than one command: Qt would trigger neither."""
    owners: dict[str, list[str]] = {}
    for cmd, k in keys.items():
        if k:
            owners.setdefault(k, []).append(cmd)
    return {k: v for k, v in owners.items() if len(v) > 1}


class ShortcutsDialog(QDialog):
    """Pick a scheme, then change any key. Changes apply when you press OK."""

    def __init__(self, defaults: dict[str, str], scheme: str, overrides: dict[str, str],
                 parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.resize(640, 620)
        self.defaults = dict(defaults)
        self.overrides = dict(overrides)
        root = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel("Scheme"))
        self.scheme = QComboBox()
        self.scheme.addItems(schemes())
        self.scheme.setCurrentText(scheme if scheme in SCHEMES else DEFAULT_SCHEME)
        self.scheme.setToolTip(
            "Start from the keys you already know: Acapella Studio's own, FL Studio's or "
            "Ableton Live's. Your own changes below stay on top of the scheme."
        )
        self.scheme.currentTextChanged.connect(lambda _t: self._fill())
        top.addWidget(self.scheme)
        top.addStretch(1)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Find a command...")
        self.filter.textChanged.connect(self._apply_filter)
        top.addWidget(self.filter)
        root.addLayout(top)

        # R starts a recording from anywhere in the window: one stray key press was enough.
        self.single_keys = QCheckBox("Single-key shortcuts (R, P, L, C...)")
        self.single_keys.setChecked(single_keys_on(self.overrides))
        self.single_keys.setToolTip(
            "Keys with no Ctrl, Alt or Shift -- R to record, P to play the section, L to loop, C for the "
            "click -- work anywhere in the window. Untick so a stray key press does nothing; Space, "
            "Return and keys with Ctrl, Alt or Shift keep working."
        )
        self.single_keys.toggled.connect(self._single_keys_toggled)
        root.addWidget(self.single_keys)

        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Command", "Key"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(1, 190)
        self.table.verticalHeader().setVisible(False)
        root.addWidget(self.table, 1)

        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color:#ffb454;")
        root.addWidget(self.warning)

        row = QHBoxLayout()
        reset = QPushButton("Reset my changes")
        reset.setToolTip("Forget every key you changed by hand, keeping the scheme")
        reset.clicked.connect(self._reset)
        row.addWidget(reset)
        row.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setToolTip('Apply these choices and close')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setToolTip('Close without changing anything')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        root.addLayout(row)
        self.editors: dict[str, QKeySequenceEdit] = {}
        self._fill()

    # ------------------------------------------------------------------
    def keys(self) -> dict[str, str]:
        return resolve(self.defaults, self.scheme.currentText(), self.overrides)

    def _fill(self) -> None:
        keys = self.keys()
        self.table.setRowCount(0)
        self.editors.clear()
        for row, cmd in enumerate(self.defaults):          # menu order, as a cheat sheet reads
            self.table.insertRow(row)
            item = QTableWidgetItem(cmd + ("   (changed)" if cmd in self.overrides else ""))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item.setData(Qt.ItemDataRole.UserRole, cmd)
            self.table.setItem(row, 0, item)
            edit = QKeySequenceEdit(QKeySequence(keys[cmd]))
            edit.setMaximumSequenceLength(1)
            edit.setToolTip("Click and press the new key; Backspace then Enter clears it")
            edit.editingFinished.connect(lambda c=cmd, e=edit: self._changed(c, e))
            self.table.setCellWidget(row, 1, edit)
            self.editors[cmd] = edit
        self._apply_filter(self.filter.text())
        self._check()

    def _changed(self, cmd: str, edit: QKeySequenceEdit) -> None:
        keys = edit.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
        scheme_key = effective(cmd, self.defaults[cmd], self.scheme.currentText(), {})
        # A key kept under the command's old name would otherwise come back when this one is reset.
        for old, new in RENAMED.items():
            if new == cmd:
                self.overrides.pop(old, None)
        if normalise(keys) == scheme_key:
            self.overrides.pop(cmd, None)
        else:
            self.overrides[cmd] = normalise(keys)
        # Only this row: rebuilding the table after every key jumped it back to the top.
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == cmd:
                item.setText(cmd + ("   (changed)" if cmd in self.overrides else ""))
                break
        shown = self.keys()[cmd]
        if edit.keySequence().toString(QKeySequence.SequenceFormat.PortableText) != shown:
            edit.blockSignals(True)
            edit.setKeySequence(QKeySequence(shown))
            edit.blockSignals(False)
        self._check()

    def set_key(self, cmd: str, keys: str) -> None:
        """What typing a key into a row does (for tests and scripting)."""
        self.editors[cmd].setKeySequence(QKeySequence(keys))
        self._changed(cmd, self.editors[cmd])

    def _single_keys_toggled(self, on: bool) -> None:
        if on:
            self.overrides.pop(SINGLE_KEYS_PREF, None)
        else:
            self.overrides[SINGLE_KEYS_PREF] = "off"

    def _reset(self) -> None:
        # The keys typed by hand, not the single-key setting (it has its own tick box).
        keep = self.overrides.get(SINGLE_KEYS_PREF)
        self.overrides.clear()
        if keep is not None:
            self.overrides[SINGLE_KEYS_PREF] = keep
        self._fill()

    def _apply_filter(self, text: str) -> None:
        text = text.lower().strip()
        for row in range(self.table.rowCount()):
            cmd = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            self.table.setRowHidden(row, bool(text) and text not in cmd.lower())

    def _check(self) -> None:
        clash = conflicts(self.keys())
        ok = self.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok) \
            if self.findChild(QDialogButtonBox) else None
        if clash:
            lines = [f"{k}: {' and '.join(v)}" for k, v in sorted(clash.items())]
            self.warning.setText("These keys are used twice and would do nothing until one "
                                 "is changed:\n" + "\n".join(lines))
        else:
            self.warning.setText("")
        if ok is not None:
            ok.setEnabled(not clash)
