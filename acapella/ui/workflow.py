"""The Sections panel: the song's sections, in order; click one to work on it.

(This module held the workflow board -- a track-by-section progress checklist -- too. It was removed in
Dec 2026: people did not understand it or use it.)
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..core.studio import Studio
from . import theme


class SectionList(QScrollArea):
    """Compact section navigator for the side panel.

    A scroll area for two reasons. A button says "Pre-chorus 2 / bar 17", and a QPushButton's minimum width is its own text -- so the longest
    section name in the song was setting the dock's minimum, and a dock's
    minimum is the window's. Measured: renaming one section to "The bridge
    before the last chorus" moved the window's floor from 1449 px to 1485,
    with nothing to stop it going further. And a song with twenty sections ran
    the list off the bottom of the dock with no way to reach the end of it. The
    Clip inspector is a scroll area for the same reasons, with a horizontal bar
    only when it is needed.
    """

    sectionChosen = Signal(str)
    sectionPlayed = Signal(str)
    sectionsChanged = Signal()

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        self._buttons: list[QPushButton] = []
        #: The section the window is working on (the transport's SECTION box): drawn lit, so the list
        #: says which one Space, P, R and Ctrl+T act on. It showed every section alike.
        self.current_id = ""

        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        body = QWidget()
        self.setWidget(body)

        self.layout_ = QVBoxLayout(body)
        self.layout_.setContentsMargins(6, 4, 6, 4)
        self.layout_.setSpacing(3)
        self.layout_.addStretch(1)

        hint = QLabel("Drag the lines in the ruler to resize · right-click for more")
        hint.setProperty("role", "dim")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color:{theme.TEXT_DIM}; font-size:10px;")
        hint.setToolTip(
            "The song's sections, in order. Click one to work on it, double-click to "
            "play it. Drag the lines between sections in the ruler above the "
            "arrangement to change where they start and end."
        )
        self.layout_.addWidget(hint)

        add = QPushButton("+  Add a section")
        add.setToolTip(
            "Add a new section (such as a verse or chorus) after the last one"
        )
        add.clicked.connect(self._add)
        self.layout_.addWidget(add)

        self.refresh()

    def _add(self) -> None:
        existing = self.studio.project.ordered_sections()
        self.studio.add_section(existing[-1].id if existing else None)
        self.refresh()
        self.sectionsChanged.emit()

    def refresh(self) -> None:
        for button in self._buttons:
            button.setParent(None)
            button.deleteLater()
        self._buttons.clear()

        project = self.studio.project
        for index, section in enumerate(project.ordered_sections()):
            bar = project.score.tempo_map.beat_to_bar(section.start_beat)[0] + 1
            button = QPushButton(f"{section.name}\nbar {bar}")
            current = section.id == self.current_id
            button.setStyleSheet(
                f"QPushButton{{text-align:left; padding:6px 9px; border-left:4px solid "
                f"{section.color}; background:{theme.BG_HOVER if current else theme.BG_RAISED};"
                f" border-radius:3px; font-size:11px;"
                f"{f' font-weight:700; border-right:2px solid {theme.ACCENT};' if current else ''}}}"
                f"QPushButton:hover{{background:{theme.BG_HOVER};}}"
            )
            button.setProperty("current", current)
            button.clicked.connect(
                lambda _checked=False, sid=section.id: self.sectionChosen.emit(sid)
            )
            # Why section detection drew and named it so, when it did (core/form.py).
            why = f"\nWhy: {section.why}" if getattr(section, "why", "") else ""
            button.setToolTip(
                f"{section.name}: click to select · double-click to play · "
                f"right-click to rename, play, add one after it, merge or delete{why}"
            )
            button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            button.customContextMenuRequested.connect(
                lambda point, sid=section.id, b=button: self._menu(sid, b.mapToGlobal(point))
            )
            button.installEventFilter(self)
            button.setProperty("section_id", section.id)
            self.layout_.insertWidget(index, button)
            self._buttons.append(button)

    def set_current(self, section_id: str) -> None:
        if section_id != self.current_id:
            self.current_id = section_id or ""
            self.refresh()

    def _menu(self, section_id: str, where) -> None:
        section = self.studio.project.section_by_id(section_id)
        if section is None:
            return
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        rename = menu.addAction("Rename…", lambda: self.rename(section_id))
        rename.setToolTip("Give this section a new name")
        menu.addAction("Play it", lambda: self.sectionPlayed.emit(section_id))
        menu.addSeparator()
        menu.addAction("Add a section after it", lambda: self._act(
            self.studio.add_section, section_id))
        merge = menu.addAction("Merge with the next one", lambda: self._act(
            self.studio.merge_section, section_id))
        items = self.studio.project.ordered_sections()
        merge.setEnabled(bool(items) and items[-1].id != section_id)
        menu.addSeparator()
        menu.addAction("Delete…", lambda: self._delete(section_id))
        menu.exec(where)

    def rename(self, section_id: str) -> bool:
        section = self.studio.project.section_by_id(section_id)
        if section is None:
            return False
        name, ok = QInputDialog.getText(self, "Rename section", "Name:", text=section.name)
        if ok and self.studio.rename_section(section_id, name):
            self.refresh()
            self.sectionsChanged.emit()
            return True
        return False

    def _act(self, fn, *args) -> None:
        if fn(*args):
            self.refresh()
            self.sectionsChanged.emit()

    def _delete(self, section_id: str) -> None:
        section = self.studio.project.section_by_id(section_id)
        if section is None:
            return
        answer = QMessageBox.question(
            self, "Delete section",
            f"Delete '{section.name}'? Its span is given to the section beside it.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._act(self.studio.delete_section, section_id)

    def eventFilter(self, watched, event) -> bool:
        if event.type() == event.Type.MouseButtonDblClick:
            section_id = watched.property("section_id")
            if section_id:
                self.sectionPlayed.emit(section_id)
                return True
        return super().eventFilter(watched, event)
