"""Ctrl+K: one box for every command, and for asking Claude (Ableton / VS Code style).

Type a few letters of what you want -- "add track", "tempo", "export" -- and press Enter. Every menu command
is here, with its key and what it does. Whatever you type can also go straight to Claude: the last row is
"Ask Claude: <your words>".
"""
from __future__ import annotations

import re

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .icons import icon

ASK = "__ask_claude__"
#: Where a row keeps its shortcut, drawn as a keycap at the right edge by _KeyDelegate.
KEYS_ROLE = Qt.ItemDataRole.UserRole + 1


class _KeyDelegate(QStyledItemDelegate):
    """The row as usual, plus its shortcut right-aligned in a small keycap -- like a menu's key column.
    Written after the name ("Previous section     Alt+Left") the keys wandered with the name's length."""

    def paint(self, painter, option, index) -> None:  # noqa: D401 - Qt override
        keys = index.data(KEYS_ROLE) or ""
        row = option.rect
        super().paint(painter, option, index)       # the whole row, so the highlight spans it
        if not keys:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(option.font)
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        painter.setFont(font)
        width = self._cap_width(option, keys)
        cap = QRectF(row.right() - width - 8, row.center().y() - 9, width, 18)
        painter.setPen(QPen(theme.c(theme.LINE), 1))
        painter.setBrush(theme.c(theme.BG_DEEP))
        painter.drawRoundedRect(cap, 4, 4)
        painter.setPen(theme.c(theme.TEXT_DIM))
        painter.drawText(cap, Qt.AlignmentFlag.AlignCenter, keys)
        painter.restore()

    @staticmethod
    def _cap_width(option, keys: str) -> int:
        font = QFont(option.font)
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        return QFontMetrics(font).horizontalAdvance(keys) + 14


def score(query: str, name: str) -> int:
    """How well ``name`` matches: 0 = not at all. Every word must appear; starts of words count more."""
    q = query.lower().split()
    if not q:
        return 1
    text = name.lower()
    words = re.findall(r"[a-z0-9]+", text)
    total = 0
    for part in q:
        if part not in text:
            return 0
        total += 1
        if any(w.startswith(part) for w in words):
            total += 2
    if text.split(" > ")[-1].startswith(q[0]):
        total += 3
    return total


class CommandPalette(QDialog):
    """A floating search box over the window. ``commands``: [(name, QAction, help text)]."""

    askClaude = Signal(str)

    def __init__(self, commands: list[tuple[str, object, str]], parent: QWidget | None = None,
                 can_ask: bool = True) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.commands = commands
        self.can_ask = can_ask
        self.setMinimumWidth(560)
        frame = QFrame(self)
        frame.setProperty("role", "card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(theme.SPACE_S, theme.SPACE_S, theme.SPACE_S, theme.SPACE_S)
        lay.setSpacing(theme.SPACE_S)
        self.box = QLineEdit()
        self.box.setPlaceholderText("Type a command, or ask Claude...")
        self.box.setToolTip("Search every command by name. Enter runs the highlighted one; the last row asks "
                            "Claude instead. Esc closes.")
        self.box.addAction(icon("search", theme.TEXT_DIM), QLineEdit.ActionPosition.LeadingPosition)
        self.box.setMinimumHeight(theme.HEIGHT_L)
        self.box.textChanged.connect(self._filter)
        self.box.installEventFilter(self)
        lay.addWidget(self.box)
        self.list = QListWidget()
        self.list.setToolTip("Commands that match. Enter or double-click runs one.")
        self.list.setIconSize(QSize(14, 14))
        self.list.setItemDelegate(_KeyDelegate(self.list))
        self.list.itemActivated.connect(self._run)
        self.list.setMinimumHeight(320)
        lay.addWidget(self.list)
        hint = QLabel("Enter runs it · Esc closes")
        hint.setProperty("role", "caption")
        lay.addWidget(hint)
        self._filter("")

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        from PySide6.QtCore import QEvent

        if obj is self.box and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                # Over the greyed rows, not onto them: Enter on one closed the box and did nothing.
                step = 1 if key == Qt.Key.Key_Down else -1
                row = self.list.currentRow() + step
                while 0 <= row < self.list.count():
                    if self.list.item(row).flags() & Qt.ItemFlag.ItemIsEnabled:
                        self.list.setCurrentRow(row)
                        break
                    row += step
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                item = self.list.currentItem()
                if item is not None:
                    self._run(item)
                return True
        return super().eventFilter(obj, event)

    def _filter(self, text: str) -> None:
        self.list.clear()
        ranked = []
        for name, action, help_text in self.commands:
            s = score(text, name + " " + help_text[:60]) if text else 1
            if s:
                ranked.append((-s, name, action, help_text))
        ranked.sort(key=lambda r: (r[0], r[1]))
        for _s, name, action, help_text in ranked[:60]:
            keys = action.shortcut().toString() if hasattr(action, "shortcut") else ""
            item = QListWidgetItem(name)
            item.setData(KEYS_ROLE, keys)
            item.setData(Qt.ItemDataRole.UserRole, action)
            item.setToolTip(help_text or name)
            if not action.isEnabled():
                if "—" not in (help_text or ""):
                    item.setToolTip((help_text or name) + "\n\nNot available right now (nothing selected "
                                                          "for it, or nothing to act on yet).")
                item.setForeground(theme.c(theme.TEXT_FAINT))
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            self.list.addItem(item)
        if text.strip() and self.can_ask:
            ask = QListWidgetItem(icon("sparkles", theme.TEXT_DIM), f"Ask Claude: {text.strip()}")
            ask.setData(Qt.ItemDataRole.UserRole, ASK)
            ask.setToolTip("Send this to Claude, which works on the song for you (every change can be undone)")
            self.list.addItem(ask)
        for row in range(self.list.count()):
            if self.list.item(row).flags() & Qt.ItemFlag.ItemIsEnabled:
                self.list.setCurrentRow(row)
                break

    def _run(self, item: QListWidgetItem) -> None:
        target = item.data(Qt.ItemDataRole.UserRole)
        text = self.box.text().strip()
        self.accept()
        if target == ASK:
            self.askClaude.emit(text)
        elif target is not None and target.isEnabled():
            target.trigger()

    def show_over(self, window: QWidget) -> None:
        width = max(560, min(760, window.width() // 2))
        self.resize(width, 420)
        top_left = window.mapToGlobal(window.rect().topLeft())
        self.move(top_left.x() + (window.width() - width) // 2, top_left.y() + 90)
        self.show()
        self.box.setFocus()
