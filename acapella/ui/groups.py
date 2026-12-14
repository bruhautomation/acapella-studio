"""Track groups (VCA): tracks that share one fader, one mute and one solo.

Tracks > Track groups... Make a group from the tracks you tick ("all backing
voices"); its fader moves every member by the same amount, so their balance
holds, and each member's own fader still works inside it.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class GroupRow(QWidget):
    """One group: name and members, its fader, mute, solo, delete."""

    def __init__(self, studio, group, on_change, parent=None) -> None:
        super().__init__(parent)
        self.studio, self.group_id, self.on_change = studio, group.id, on_change
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 2, 0, 2)
        names = [t.name for t in studio.project.tracks if t.id in group.track_ids]
        # Escaped: a name with "<" or "&" in it is rich text otherwise, and vanished or mis-drew.
        label = QLabel(f"<b>{escape(group.name)}</b>  "
                       f"<span style='color:#9aa4b5'>{escape(', '.join(names))}</span>")
        label.setToolTip("The group and the tracks in it")
        row.addWidget(label, 1)
        self.fader = QSlider(Qt.Orientation.Horizontal)
        self.fader.setRange(-240, 120)                 # tenths of a dB
        self.fader.setValue(int(round(group.gain_db * 10)))
        self.fader.setFixedWidth(140)
        self.fader.setToolTip("Group level: moves every track in the group by the same amount. "
                              "Double-click for 0 dB.")
        self.fader.valueChanged.connect(self._set_gain)
        self.fader.installEventFilter(self)
        row.addWidget(self.fader)
        # The level in dB, as every other fader in the app shows it.
        self.readout = QLabel(f"{group.gain_db:+.1f} dB")
        self.readout.setMinimumWidth(58)
        self.readout.setToolTip("The group's level change, in decibels")
        row.addWidget(self.readout)
        self.mute = QCheckBox("Mute")
        self.mute.setChecked(group.mute)
        self.mute.setToolTip("Mute every track in the group")
        self.mute.toggled.connect(lambda on: studio.set_group_mute(self.group_id, on))
        row.addWidget(self.mute)
        self.solo = QCheckBox("Solo")
        self.solo.setChecked(group.solo)
        self.solo.setToolTip("Solo every track in the group")
        self.solo.toggled.connect(lambda on: studio.set_group_solo(self.group_id, on))
        row.addWidget(self.solo)
        delete = QPushButton("Delete")
        delete.setToolTip("Remove the group (its tracks stay as they are)")
        delete.clicked.connect(lambda: (studio.delete_group(self.group_id), on_change()))
        row.addWidget(delete)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        from PySide6.QtCore import QEvent

        if obj is self.fader and event.type() == QEvent.Type.MouseButtonDblClick:
            self.fader.setValue(0)                     # 0 dB, as on the mixer's faders
            return True
        return super().eventFilter(obj, event)

    def _set_gain(self, value: int) -> None:
        self.studio.set_group_gain(self.group_id, value / 10.0)
        group = self.studio.group_by_id(self.group_id)
        if group is None:
            return
        # The group stops where a member's own fader runs out: show where it really is.
        actual = int(round(group.gain_db * 10))
        if actual != value:
            self.fader.blockSignals(True)
            self.fader.setValue(actual)
            self.fader.blockSignals(False)
        self.readout.setText(f"{group.gain_db:+.1f} dB")


class GroupsDialog(QDialog):
    def __init__(self, studio, parent=None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Track groups")
        self.resize(640, 360)
        root = QVBoxLayout(self)
        self.rows = QVBoxLayout()
        root.addLayout(self.rows)
        root.addWidget(QLabel("New group from these tracks:"))
        self.tracks = QListWidget()
        self.tracks.setToolTip("Tick the tracks to put in a new group")
        for track in studio.project.tracks:
            item = QListWidgetItem(track.name)
            item.setData(Qt.ItemDataRole.UserRole, track.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.tracks.addItem(item)
        root.addWidget(self.tracks, 1)
        make = QPushButton("Make group...")
        make.setToolTip("Name a new group of the ticked tracks")
        make.clicked.connect(self._make)
        root.addWidget(make, 0, Qt.AlignmentFlag.AlignLeft)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setToolTip("Close this window")
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.refresh()

    def refresh(self) -> None:
        while self.rows.count():
            item = self.rows.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()               # or it paints where it was until deleted
                item.widget().deleteLater()
        if not self.studio.project.groups:
            hint = QLabel("No groups yet: tick some tracks below and make one.")
            hint.setProperty("role", "dim")
            self.rows.addWidget(hint)
        for group in self.studio.project.groups:
            self.rows.addWidget(GroupRow(self.studio, group, self.refresh, self))

    def checked_ids(self) -> list[str]:
        out = []
        for i in range(self.tracks.count()):
            item = self.tracks.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                out.append(item.data(Qt.ItemDataRole.UserRole))
        return out

    def _make(self, name: str | None = None) -> None:
        ids = self.checked_ids()
        if not ids:
            return
        if not name:
            name, ok = QInputDialog.getText(self, "New group", "Name:", text="Backing voices")
            if not ok:
                return
        self.studio.create_group(name, ids)
        self.refresh()
