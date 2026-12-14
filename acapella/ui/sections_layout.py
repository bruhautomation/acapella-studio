"""The window's fixed sections: bold drag grips, the divider bar, and the two side panels.

Acapella Studio's window is three sections that stay where they are and can only be resized (no floating or
detached windows, nothing to get lost):

    ┌──────────────────────── transport ────────────────────────┐
    │ left panel │  Arrange (timeline, tracks, take lanes)  │ right panel │
    │  (folds)   ├══ divider bar: [Editor | Mixer] ═ grip ══┤   (folds)   │
    │            │  Editor  or  Mixer (with effects)        │             │
    └────────────┴──────────────────────────────────────────┴─────────────┘

``GripSplitter`` draws every divider with an always-visible grip (a pill of dots), an accent highlight on
hover and while dragging, a resize cursor and a live drag. ``DividerBar`` is the handle between Arrange
and the bottom section, with the Editor / Mixer switch on it. ``SidePanel`` is a fixed column with an icon
rail: click an icon to open its page, click it again (or the chevron) to fold the panel to the rail.
``PanelPage`` answers the few QDockWidget calls the rest of the app made (show, hide, isHidden, widget...),
so "open the Clip panel" still reads the way it always did.
"""
from __future__ import annotations

from PySide6.QtCore import QObject, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QPainter
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QSplitterHandle,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .icons import icon

#: The grab area of every divider. 10 logical px is 15 device px at 150%.
GRIP = 10


def paint_grip(painter: QPainter, rect: QRect, vertical_line: bool, hot: bool, dots: int = 5) -> None:
    """A centred pill of dots: the "this can be dragged" mark. ``vertical_line``: the divider runs top to
    bottom (a column edge), so the dots stack vertically."""
    colour = QColor(theme.TEXT if hot else theme.TEXT_DIM)
    pill = QColor(theme.ACCENT if hot else theme.LINE)
    step, r = 6, 1.8
    length = step * (dots - 1) + 12
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    c = rect.center()
    if vertical_line:
        body = QRect(c.x() - 4, c.y() - length // 2, 8, length)
    else:
        body = QRect(c.x() - length // 2, c.y() - 4, length, 8)
    pill.setAlpha(255 if hot else 200)
    painter.setBrush(pill)
    painter.drawRoundedRect(body, 4, 4)
    painter.setBrush(colour)
    for i in range(dots):
        off = -step * (dots - 1) / 2 + i * step
        if vertical_line:
            painter.drawEllipse(QPoint(c.x(), round(c.y() + off)), r, r)
        else:
            painter.drawEllipse(QPoint(round(c.x() + off), c.y()), r, r)


class GripHandle(QSplitterHandle):
    """A divider that looks draggable: grip always shown, accent on hover and while dragging."""

    doubleClicked = Signal()
    #: The mouse let go after a drag (or a click) on the divider.
    released = Signal()

    def __init__(self, orientation, parent) -> None:
        super().__init__(orientation, parent)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setMouseTracking(True)
        self._hot = False
        self._dragging = False
        self.setToolTip("Drag to resize")

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(GRIP, GRIP)

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hot = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._hot = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self._dragging = event.button() == Qt.MouseButton.LeftButton
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt naming
        was = self._dragging
        self._dragging = False
        self.update()
        super().mouseReleaseEvent(event)
        if was:
            self.released.emit()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    @property
    def hot(self) -> bool:
        return self.isEnabled() and (self._hot or self._dragging)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG_DEEP))
        if not self.isEnabled():
            p.end()
            return
        if self.hot:
            band = QColor(theme.ACCENT)
            band.setAlpha(70)
            p.fillRect(self.rect(), band)
        vertical_line = self.orientation() == Qt.Orientation.Horizontal
        paint_grip(p, self.rect(), vertical_line, self.hot)
        p.end()


class DividerBar(GripHandle):
    """The bar between Arrange and the bottom section: the Editor / Mixer switch at the left, the grip in
    the middle, the fold chevron at the right. Drag anywhere that is not a button; double-click to fold
    or unfold the bottom section."""

    HEIGHT = 32

    def __init__(self, orientation, parent) -> None:
        super().__init__(orientation, parent)
        self.setToolTip("Drag to give Arrange or the Editor / Mixer more room · double-click to fold it away")
        row = QHBoxLayout(self)
        row.setContentsMargins(theme.SPACE_S, 3, theme.SPACE_S, 3)
        row.setSpacing(theme.SPACE_S)
        self.left = QHBoxLayout()
        self.left.setSpacing(theme.SPACE_S)
        self.right = QHBoxLayout()
        self.right.setSpacing(theme.SPACE_XS)
        row.addLayout(self.left)
        row.addStretch(1)
        row.addLayout(self.right)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return QSize(self.HEIGHT, self.HEIGHT)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.BG_DEEP))
        if self.hot:
            band = QColor(theme.ACCENT)
            band.setAlpha(40)
            p.fillRect(self.rect(), band)
        p.setPen(QColor(theme.ACCENT if self.hot else theme.LINE))
        p.drawLine(0, 0, self.width(), 0)
        p.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
        paint_grip(p, self.rect(), False, self.hot, dots=7)
        p.end()


class GripSplitter(QSplitter):
    """A QSplitter whose handles are GripHandles (or, with ``bar=True``, a DividerBar), dragged live."""

    def __init__(self, orientation, parent: QWidget | None = None, bar: bool = False) -> None:
        self._bar = bar
        super().__init__(orientation, parent)
        self.setOpaqueResize(True)                 # the panes follow the mouse while dragging
        self.setHandleWidth(DividerBar.HEIGHT if bar else GRIP)
        self.setChildrenCollapsible(False)

    def createHandle(self):  # noqa: N802 - Qt naming
        if self._bar:
            return DividerBar(self.orientation(), self)
        return GripHandle(self.orientation(), self)


def segment(label: str, glyph: str, tip: str, side: str) -> QPushButton:
    """One button of a segmented switch (side: left / middle / right)."""
    b = QPushButton(label)
    b.setCheckable(True)
    if glyph:
        b.setIcon(icon(glyph, theme.TEXT_DIM, active=theme.TEXT))
        b.setIconSize(QSize(14, 14))
    b.setToolTip(tip)
    b.setProperty("role", f"segment-{side}")
    b.setFixedHeight(theme.HEIGHT_S + 2)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


class SectionSwitch(QWidget):
    """[✎ Editor | ≡ Mixer]: which of the two the bottom section shows."""

    chosen = Signal(str)          # "editor" | "mixer"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.editor = segment("Editor", "pencil", "The Editor: notes, pitch, beats or steps of the selection "
                                                   "(Tab switches to the Mixer)", "left")
        self.mixer = segment("Mixer", "mixer", "The Mixer: every track's level and pan, with the selected "
                                                "track's effects (Tab switches to the Editor)", "right")
        for key, b in (("editor", self.editor), ("mixer", self.mixer)):
            self.group.addButton(b)
            row.addWidget(b)
            b.clicked.connect(lambda _=False, k=key: self.chosen.emit(k))
        self.editor.setChecked(True)

    def set_current(self, key: str) -> None:
        b = self.mixer if key == "mixer" else self.editor
        if not b.isChecked():
            b.setChecked(True)


class ZoneTabs(QWidget):
    """The editor zone's one row of tabs: Notes, Pitch, Beat Box, Steps, then the Mixer set apart at the
    end. Each is a workspace of its own, chosen here and nowhere else (there is no Editor / Mixer switch
    over a second row of editor tabs)."""

    chosen = Signal(object)        # the page widget

    def __init__(self, pages: list[tuple[QWidget, str, str, str]], mixer: tuple[QWidget, str, str, str],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[QWidget, QPushButton] = {}

        def tab(widget, label, glyph, tip) -> QPushButton:
            b = QPushButton(label)
            b.setCheckable(True)
            b.setProperty("role", "zone-tab")
            b.setIcon(icon(glyph, theme.TEXT_DIM, active=theme.TEXT))
            b.setIconSize(QSize(15, 15))
            b.setToolTip(tip)
            b.setAccessibleName(label)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, w=widget: self.chosen.emit(w))
            self.group.addButton(b)
            self.buttons[widget] = b
            return b

        for page in pages:
            row.addWidget(tab(*page))
        rule = QFrame()
        rule.setFrameShape(QFrame.Shape.VLine)
        rule.setFixedSize(1, 18)
        rule.setStyleSheet(f"background: {theme.LINE}; border: none;")
        row.addSpacing(theme.SPACE_S)
        row.addWidget(rule)
        row.addSpacing(theme.SPACE_S)
        self.mixer = tab(*mixer)
        row.addWidget(self.mixer)

    def set_current(self, widget) -> None:
        b = self.buttons.get(widget)
        if b is not None and not b.isChecked():
            b.setChecked(True)

    def set_available(self, widget, shown: bool) -> None:
        b = self.buttons.get(widget)
        if b is not None:
            b.setVisible(bool(shown))


# ----------------------------------------------------------------------------------------------------
# Side panels
# ----------------------------------------------------------------------------------------------------
class PanelPage(QObject):
    """One page of a SidePanel, answering the QDockWidget calls the app used to make."""

    visibilityChanged = Signal(bool)

    def __init__(self, panel: "SidePanel", key: str, title: str, widget: QWidget) -> None:
        super().__init__(panel)
        self.panel, self.key, self.title, self._widget = panel, key, title, widget
        self._action: QAction | None = None

    # -- the dock-like API -----------------------------------------------------------------------
    def widget(self) -> QWidget:
        return self._widget

    def windowTitle(self) -> str:  # noqa: N802 - Qt naming
        return self.title

    def objectName(self) -> str:  # noqa: N802 - Qt naming
        return f"{self.key}_page"

    def showing(self) -> bool:
        return self.panel.current_key() == self.key and not self.panel.folded

    def isHidden(self) -> bool:  # noqa: N802 - Qt naming
        return not self.showing()

    def isVisible(self) -> bool:  # noqa: N802 - Qt naming
        return self.showing() and self.panel.isVisible()

    def isVisibleTo(self, ancestor) -> bool:  # noqa: N802 - Qt naming
        return self.showing() and (ancestor is None or self.panel.isVisibleTo(ancestor))

    def show(self) -> None:
        self.panel.open(self.key)

    def raise_(self) -> None:
        self.panel.open(self.key)

    def hide(self) -> None:
        self.panel.close_page(self.key)

    def close(self) -> bool:
        self.hide()
        return True

    def setVisible(self, shown: bool) -> None:  # noqa: N802 - Qt naming
        self.show() if shown else self.hide()

    def width(self) -> int:
        return self.panel.body.width() if self.showing() else 0

    def toggleViewAction(self) -> QAction:  # noqa: N802 - Qt naming
        if self._action is None:
            action = QAction(self.title, self)
            action.setToolTip(f"Show or hide the {self.title} panel")
            action.setCheckable(True)
            action.setChecked(self.showing())
            action.triggered.connect(self.setVisible)
            self.visibilityChanged.connect(lambda shown: action.setChecked(bool(shown)))
            self._action = action
        return self._action


class RailButton(QToolButton):
    """A rail icon with its name written down the rail under it, so "what is this?" never needs a hover.
    Accent bar and bright text when its page is open."""

    def __init__(self, title: str, glyph: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self.glyph = glyph
        self.setCheckable(True)
        self.setAutoRaise(True)
        self.setText(title)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        from PySide6.QtGui import QFontMetrics

        font = self.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        return QSize(30, 30 + QFontMetrics(font).horizontalAdvance(self.title) + 8)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return self.sizeHint()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        from .icons import paint as paint_icon

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        on = self.isChecked()
        hover = self.underMouse()
        if on or hover:
            back = QColor(theme.ACCENT if on else theme.BG_HOVER)
            back.setAlpha(60 if on else 255)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(back)
            p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 5, 5)
        if on:
            p.fillRect(0, 4, 3, self.height() - 8, QColor(theme.ACCENT))
        colour = theme.TEXT if (on or hover) else theme.TEXT_DIM
        paint_icon(p, QRect((self.width() - 18) // 2, 6, 18, 18), self.glyph, colour)
        font = self.font()
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        p.setFont(font)
        p.setPen(QColor(colour))
        p.translate(self.width() / 2, 30)
        p.rotate(90)                                   # reads top to bottom, down the rail
        p.drawText(QRect(0, -9, self.height() - 34, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   self.title)
        p.end()


class SidePanel(QWidget):
    """A fixed column at the window's left or right edge: an icon rail that is always there, and the open
    page beside it. Folded, only the rail shows; its chevron (or a page's icon) unfolds it again."""

    RAIL = 36
    #: Open width the first time, and the least a page gets.
    DEFAULT_WIDTH, MIN_WIDTH = 340, 200

    changed = Signal()

    def __init__(self, side: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.side = side
        self.setObjectName(f"{side}_panel")
        self.setProperty("role", "panel")
        self.pages: dict[str, PanelPage] = {}
        self._openers: dict[str, object] = {}
        self._titles: dict[str, str] = {}
        self._current = ""
        self.folded = True
        self.open_width = self.DEFAULT_WIDTH

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        self.rail = QWidget()
        self.rail.setObjectName("panel_rail")
        self.rail.setFixedWidth(self.RAIL)
        self.rail.setStyleSheet(f"#panel_rail {{ background: {theme.BG_DEEP}; }}")
        rail = QVBoxLayout(self.rail)
        rail.setContentsMargins(3, 4, 3, 4)
        rail.setSpacing(4)
        self.chevron = QToolButton()
        self.chevron.setAutoRaise(True)
        self.chevron.setIconSize(QSize(18, 18))
        self.chevron.setFixedSize(self.RAIL - 6, 28)
        self.chevron.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chevron.clicked.connect(self.toggle_fold)
        rail.addWidget(self.chevron)
        self._rail_buttons = QVBoxLayout()
        self._rail_buttons.setSpacing(4)
        rail.addLayout(self._rail_buttons)
        rail.addStretch(1)
        self.buttons: dict[str, QToolButton] = {}

        self.body = QWidget()
        self.body.setMinimumWidth(self.MIN_WIDTH)
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.title = QLabel("")
        self.title.setProperty("role", "group-caption")
        self.title.setContentsMargins(theme.SPACE_S, theme.SPACE_XS + 2, theme.SPACE_S, theme.SPACE_XS)
        body.addWidget(self.title)
        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)

        if side == "left":
            row.addWidget(self.rail)
            row.addWidget(self.body, 1)
        else:
            row.addWidget(self.body, 1)
            row.addWidget(self.rail)
        self._apply_fold()

    # -- pages ------------------------------------------------------------------------------------
    def add_page(self, key: str, title: str, glyph: str, tip: str, widget: QWidget | None = None,
                 opener=None) -> PanelPage | None:
        """A rail icon for ``key``. With ``widget`` the page is made now; with ``opener`` the page is made
        the first time its icon is clicked (``opener`` calls ``set_widget`` and opens it)."""
        b = RailButton(title, glyph)
        b.setFixedWidth(self.RAIL - 6)
        b.setToolTip(tip)
        b.setAccessibleName(title)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(lambda _=False, k=key: self._rail_clicked(k))
        self._rail_buttons.addWidget(b)
        self.buttons[key] = b
        self._titles[key] = title
        if opener is not None:
            self._openers[key] = opener
        if widget is not None:
            return self.set_widget(key, widget)
        return None

    def set_widget(self, key: str, widget: QWidget) -> PanelPage:
        if key in self.pages:
            return self.pages[key]
        page = PanelPage(self, key, self._titles.get(key, key.title()), widget)
        self.pages[key] = page
        self.stack.addWidget(widget)
        return page

    def page(self, key: str) -> PanelPage | None:
        return self.pages.get(key)

    def current_key(self) -> str:
        return self._current

    def _rail_clicked(self, key: str) -> None:
        if key == self._current and not self.folded:
            self.fold()
            return
        if key not in self.pages and key in self._openers:
            self._sync_buttons()               # the opener decides; until then no icon looks chosen
            self._openers[key]()
            return
        self.open(key)

    def open(self, key: str) -> None:
        if key not in self.pages:
            opener = self._openers.get(key)
            if opener is not None:
                opener()
            return
        before = self._current if not self.folded else ""
        self._current = key
        widget = self.pages[key].widget()
        self.stack.setCurrentWidget(widget)
        self.title.setText(self.pages[key].title.upper())
        # Never narrower than the page needs: the Co-writer's idea buttons were cut off at the edge.
        need = self._page_need(widget)
        widen = need > self.width() and not self.folded
        self.open_width = max(self.open_width, need)
        if self.folded or widen:
            self.folded = False
            self._apply_fold()
        self._sync_buttons()
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda k=key: self._fit_page(k))   # once laid out, its real minimum is known
        if before and before != key and before in self.pages:
            self.pages[before].visibilityChanged.emit(False)
        if before != key:
            self.pages[key].visibilityChanged.emit(True)
        self.changed.emit()

    #: However much a page would like, an open panel starts no wider than this (it can be dragged wider).
    MAX_AUTO_WIDTH = 520

    def _page_need(self, widget: QWidget) -> int:
        """The panel width a page needs: what it would like (its rows of buttons, whole), at least its
        minimum, at most MAX_AUTO_WIDTH."""
        want = max(widget.minimumSizeHint().width(), min(widget.sizeHint().width(), self.MAX_AUTO_WIDTH))
        content = getattr(widget, "content_width", None)
        if callable(content):
            want = max(want, int(content()))
        return want + self.RAIL + 4

    def _fit_page(self, key: str) -> None:
        """Widen the open panel to the page's own minimum, if it is more than the panel has."""
        page = self.pages.get(key)
        if page is None or self.folded or self._current != key:
            return
        need = self._page_need(page.widget())
        if need > self.width():
            self.open_width = need
            self._apply_fold()

    def close_page(self, key: str) -> None:
        if key == self._current and not self.folded:
            self.fold()

    def fold(self) -> None:
        if self.folded:
            return
        if self.body.width() >= self.MIN_WIDTH:
            self.open_width = self.body.width() + self.RAIL
        self.folded = True
        self._apply_fold()
        self._sync_buttons()
        if self._current in self.pages:
            self.pages[self._current].visibilityChanged.emit(False)
        self.changed.emit()

    def unfold(self) -> None:
        key = self._current if self._current in self.pages else next(iter(self.pages), "")
        if key:
            self.open(key)

    def toggle_fold(self) -> None:
        self.unfold() if self.folded else self.fold()

    def _sync_buttons(self) -> None:
        for key, b in self.buttons.items():
            b.setChecked(key == self._current and not self.folded)

    def _splitter(self) -> tuple[QSplitter | None, int]:
        parent = self.parentWidget()
        if isinstance(parent, QSplitter):
            return parent, parent.indexOf(self)
        return None, -1

    def _apply_fold(self) -> None:
        self.body.setVisible(not self.folded)
        pointing_out = (self.side == "left") == (not self.folded)
        self.chevron.setIcon(icon("chevron-left" if pointing_out else "chevron-right", theme.TEXT_DIM,
                                  active=theme.TEXT))
        self.chevron.setToolTip(("Fold" if not self.folded else "Unfold") + f" the {self.side} panel")
        self.chevron.setAccessibleName(self.chevron.toolTip())
        if self.folded:
            self.setMaximumWidth(self.RAIL)
            self.setMinimumWidth(self.RAIL)
        else:
            self.setMinimumWidth(self.RAIL + self.MIN_WIDTH)
            self.setMaximumWidth(16777215)
        splitter, index = self._splitter()
        if splitter is None:
            return
        # The edge next to a folded panel has nothing to drag: no grip on it.
        edge = index if self.side == "right" else index + 1
        if 0 < edge < splitter.count():
            handle = splitter.handle(edge)
            handle.setEnabled(not self.folded)
            handle.update()
        sizes = splitter.sizes()
        if not sizes or index < 0:
            return
        want = self.RAIL if self.folded else max(self.open_width, self.RAIL + self.MIN_WIDTH)
        middle = 1 if splitter.count() >= 3 else (1 - index)
        give = sizes[index] - want
        sizes[index] = want
        sizes[middle] = max(0, sizes[middle] + give)
        splitter.setSizes(sizes)

    def remember_width(self) -> None:
        """After the user dragged the panel's edge."""
        if not self.folded and self.width() > self.RAIL + self.MIN_WIDTH // 2:
            self.open_width = self.width()

    # -- kept between runs ------------------------------------------------------------------------
    def state(self) -> dict:
        return {"open": "" if self.folded else self._current, "width": int(self.open_width),
                "last": self._current}

    def restore(self, state: dict) -> None:
        if not isinstance(state, dict):
            return
        try:
            self.open_width = max(self.RAIL + self.MIN_WIDTH, int(state.get("width", self.open_width)))
        except (TypeError, ValueError):
            pass
        last = state.get("last") or ""
        if last in self.pages:
            self._current = last
        key = state.get("open") or ""
        if key in self.pages:
            self.open(key)
        elif key in self._openers:
            # A page made the first time it is wanted (Claude): left open last time, it opens again,
            # rather than the sidebar coming back folded.
            self._openers[key]()
        elif not self.folded:
            self.fold()
