"""Edit > Undo history: every step you can go back to, by name. Click one to go back (or forward) to it."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from . import theme

#: Internal ids in step names (trk_3fa9c1..., slot_ab12...) mean nothing to anyone. Only the id prefixes
#: (util/ids.new_id): any snake_case word matched before, so "retune_speed" vanished from the names.
_ID = re.compile(r"\b(?:trk|track|clip|pclip|take|slot|fx|part|grp|group|sec|section|bus|pat|hit|row|rack|"
                 r"slice|inst|smp|flat|n)_[0-9a-z]{4,}\b")


#: Step names from before tracks were called tracks, and the header's bare "track" (a rename, mute,
#: solo or arm: "Undo track" said nothing), in the words the window uses.
_SAID = {
    "add part": "add track",
    "add instrument part": "add instrument track",
    "delete part": "delete track",
    "duplicate part": "duplicate track",
    "reorder parts": "move track",
    "part colour": "track colour",
    "part role": "track voice",
    "part input": "track input",
    "track": "change track",
}


def human(name: str) -> str:
    """A step's name as a person would say it."""
    text = _ID.sub("", name or "edit").replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip() or "edit"
    text = _SAID.get(text.lower(), text)
    return text[0].upper() + text[1:]


class UndoHistory(QWidget):
    """The list: the song as opened, then each step oldest first; steps you have undone are greyed and
    still there to redo."""

    def __init__(self, studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self.setProperty("role", "panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(theme.SPACE_S, theme.SPACE_S, theme.SPACE_S, theme.SPACE_S)
        self.list = QListWidget()
        self.list.setToolTip("Click a step to go back (or forward) to just after it.")
        self.list.itemClicked.connect(self._jump)
        lay.addWidget(self.list, 1)
        note = QLabel("Click a step to return to it.")
        note.setProperty("role", "caption")
        lay.addWidget(note)
        self._shown: tuple = ()
        self.refresh()

    def _state(self) -> tuple:
        done, ahead = self.studio.session.history()
        return tuple(done), tuple(ahead)

    def refresh_if_changed(self) -> None:
        if self.isVisible() and self._state() != self._shown:
            self.refresh()

    def refresh(self) -> None:
        done, ahead = self._state()
        self._shown = (done, ahead)
        self.list.clear()
        start = QListWidgetItem("Song as opened")
        start.setData(Qt.ItemDataRole.UserRole, 0)
        self.list.addItem(start)
        for i, name in enumerate(done, 1):
            item = QListWidgetItem(human(name))
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.list.addItem(item)
        current = self.list.item(self.list.count() - 1)
        current.setText(current.text() + "   ← now")
        f = current.font()
        f.setBold(True)
        current.setFont(f)
        for j, name in enumerate(ahead, 1):
            item = QListWidgetItem(human(name))
            item.setData(Qt.ItemDataRole.UserRole, len(done) + j)
            item.setForeground(theme.c(theme.TEXT_FAINT))
            item.setToolTip("Undone: click to redo up to here")
            self.list.addItem(item)
        self.list.scrollToItem(current)

    def _jump(self, item: QListWidgetItem) -> None:
        target = int(item.data(Qt.ItemDataRole.UserRole))
        done, _ahead = self._state()
        now = len(done)
        if getattr(self.studio, "recording", False):
            return
        while now > target and self.studio.undo():
            now -= 1
        while now < target and self.studio.redo():
            now += 1
        self.refresh()
