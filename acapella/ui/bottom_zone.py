"""The bottom section: the Editor or the Mixer, never both.

Two pages, switched by the [Editor | Mixer] switch on the divider bar above them (ui/sections_layout.py)
or by Tab. The Editor is whichever editor the selection needs -- Notes for a part or an instrument track,
Pitch for a sung clip, Beat Box for a beat track, Steps -- under a small segmented switch. The Mixer is the
channel strips with the selected track's effects as a device chain under them (effects live only here).
Esc folds the section down to its divider bar; a double-click on a clip brings the Editor back.

``BottomTabs`` keeps the old one-tab-per-editor API working: ``setCurrentWidget(note_editor)`` opens the
Editor on Notes, ``setCurrentWidget(fx_rack)`` the Mixer with its chain, ``currentWidget()`` answers the
page showing, ``indexOf(pitch_editor)`` is the Editor's index. Nothing opens in a window of its own.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QSizePolicy,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .icons import icon


class EditorPane(QWidget):
    """The pages (Notes, Pitch, Beat Box) in one place, a segmented switch over them, and the device chain
    under them."""

    pageChanged = Signal(object)

    def __init__(self, pages: list[tuple[QWidget, str, str, str]], chain: QWidget | None = None,
                 parent: QWidget | None = None) -> None:
        """pages: (widget, label, icon name, tooltip)."""
        super().__init__(parent)
        self.setProperty("role", "panel")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        head = QWidget()
        head.setProperty("role", "panel")
        # The switch never sets the window's minimum width (a laptop at 1280 px must still fit).
        head.setMinimumWidth(1)
        head.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(head)
        row.setContentsMargins(theme.SPACE_S, theme.SPACE_XS, theme.SPACE_S, 0)
        row.setSpacing(0)
        self.switch = QButtonGroup(self)
        self.switch.setExclusive(True)
        self.buttons: dict[QWidget, QPushButton] = {}
        self.stack = QStackedWidget()
        for i, (widget, label, glyph, tip) in enumerate(pages):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setIcon(icon(glyph, theme.TEXT_DIM, active=theme.TEXT))
            b.setIconSize(QSize(14, 14))
            b.setToolTip(tip)
            side = "left" if i == 0 else ("right" if i == len(pages) - 1 else "middle")
            b.setProperty("role", f"segment-{side}")
            b.setFixedHeight(theme.HEIGHT_S + 2)
            b.clicked.connect(lambda _=False, w=widget: self.show_page(w))
            self.switch.addButton(b)
            row.addWidget(b)
            self.buttons[widget] = b
            self.stack.addWidget(widget)
        row.addStretch(1)
        self.chain_toggle = None
        #: The page switch's row. main_window moves it onto the divider bar to save a row of height.
        self.head = head
        root.addWidget(head)

        self.chain = chain
        if chain is not None:
            from .sections_layout import GripSplitter

            self.split = GripSplitter(Qt.Orientation.Vertical)
            self.split.setChildrenCollapsible(True)
            self.split.addWidget(self.stack)
            self.split.addWidget(chain)
            # The chain scrolls: its own height never adds to the window's minimum.
            chain.setMinimumHeight(2 * theme.HEIGHT_L + theme.SPACE_XS)
            self.split.setStretchFactor(0, 3)
            self.split.setStretchFactor(1, 2)
            self.split.setChildrenCollapsible(True)
            self.split.splitterMoved.connect(self._chain_dragged)
            root.addWidget(self.split, 1)
            self.chain_toggle = QPushButton("Effects")
            self.chain_toggle.setCheckable(True)
            self.chain_toggle.setChecked(True)
            self.chain_toggle.setIcon(icon("sliders", theme.TEXT_DIM, active=theme.ON_TOGGLE))
            self.chain_toggle.setIconSize(QSize(14, 14))
            self.chain_toggle.setProperty("role", "compact")
            self.chain_toggle.setFixedHeight(theme.HEIGHT_S)
            self.chain_toggle.setToolTip("Show or hide the selected track's effects, as a chain under the "
                                         "editor (sound flows left to right)")
            self.chain_toggle.toggled.connect(self.show_chain)
            row.addWidget(self.chain_toggle)
        else:
            root.addWidget(self.stack, 1)
        #: What currentWidget() answers: a page, or the chain after setCurrentWidget(chain).
        self.focus: QWidget | None = pages[0][0] if pages else None
        if pages:
            self.show_page(pages[0][0])
        if chain is not None:
            # Folded until asked for (a strip's FX button): open, it took half the Mixer's height and cut
            # the strips' faders, readouts and output menus off.
            chain.setVisible(False)
            if self.chain_toggle is not None:
                self.chain_toggle.setChecked(False)
            hide = getattr(chain, "hideRequested", None)
            if hide is not None:
                hide.connect(lambda: self.show_chain(False))

    #: The device chain's height when the Editor first opens: one row of devices, readable.
    CHAIN_HEIGHT = 230

    #: A chain with no effects in it: the title row with its buttons, and the one-line hint.
    EMPTY_CHAIN = 96

    def chain_height(self) -> int:
        """One row of the chain's devices, whole: the tallest one's own height plus the chain's title row
        and scrollbar. Devices with a curve (gate, compressor, de-esser) need ~255 px; a fixed 230 cut
        them off above their knobs' labels."""
        if self.chain is None:
            return self.CHAIN_HEIGHT
        from .fx_rack import SlotWidget

        tallest = max((w.sizeHint().height() for w in self.chain.findChildren(SlotWidget)), default=0)
        if not tallest:
            return self.EMPTY_CHAIN          # no effects yet: its title row and a line, not 200 px of nothing
        return max(self.CHAIN_HEIGHT, tallest + 64)

    def chain_floor(self) -> int:
        """The least that shows every device whole, its curve squeezed: less than this and the scroll area
        cuts the cards off, with its scrollbar across their Mix row."""
        if self.chain is None:
            return self.CHAIN_READABLE
        from .fx_rack import SlotWidget

        tallest = max((w.minimumSizeHint().height() for w in self.chain.findChildren(SlotWidget)), default=0)
        if not tallest:
            return self.EMPTY_CHAIN
        return max(self.CHAIN_READABLE, tallest + 52)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().showEvent(event)
        if self.chain is not None and not getattr(self, "_sized", False) and self.split.height() > 0:
            self._sized = True
            total = sum(self.split.sizes()) or self.split.height()
            chain = min(self.chain_height(), total // 2)
            self.split.setSizes([total - chain, chain])
        if self.chain is not None:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self._fold_a_sliver)

    #: Below this the chain shows only the tops of its devices, cut in half: folded is tidier.
    CHAIN_SLIVER = 90

    def _chain_dragged(self, *_args) -> None:
        """Dragged down past readable: fold it (Effects reopens it) rather than leave half-drawn devices."""
        if self.chain is not None and not self.chain.isHidden() \
                and 0 < self.split.sizes()[-1] < self.CHAIN_SLIVER:
            self.show_chain(False)

    def _fold_a_sliver(self) -> None:
        """A layout restored from a bigger screen (or a short window) left the chain a 20-40 px strip of
        half-drawn device headers under the editor. Fold it instead; the Effects button opens it again,
        properly sized."""
        if self.chain is None or self.chain.isHidden() or not self.isVisible():
            return
        if 0 < self.split.sizes()[-1] < self.CHAIN_SLIVER:
            self.show_chain(False)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        if self.chain is not None and not getattr(self, "_asked_for_chain", False):
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self._fold_a_sliver)

    @property
    def pages(self) -> list[QWidget]:
        return list(self.buttons)

    def show_page(self, widget: QWidget) -> None:
        if widget is self.chain:
            self.show_chain(True)
            self.focus = widget
            return
        if widget not in self.buttons:
            return
        self.focus = widget
        if self.stack.currentWidget() is not widget:
            self.stack.setCurrentWidget(widget)
        self.buttons[widget].setChecked(True)
        self.pageChanged.emit(widget)

    def current_page(self) -> QWidget:
        return self.stack.currentWidget()

    def show_chain(self, shown: bool) -> None:
        if self.chain is None:
            return
        self.chain.setVisible(bool(shown))
        self._asked_for_chain = bool(shown) and self.isVisible()   # asked for: resizes don't fold it
        if shown:
            # Asked for (FX in the mixer, the Effects switch): make it readable. Left at a
            # remembered sliver, a newly added Reverb landed in a 10 px strip, so adding an
            # effect looked like it had done nothing.
            self._make_chain_readable()
        if self.chain_toggle is not None and self.chain_toggle.isChecked() != bool(shown):
            self.chain_toggle.blockSignals(True)
            self.chain_toggle.setChecked(bool(shown))
            self.chain_toggle.blockSignals(False)

    #: The least the chain needs to show its devices' knobs.
    CHAIN_READABLE = 170

    def _make_chain_readable(self) -> None:
        """Give the chain room to be seen: first from the page above it, then -- when the page will not
        shrink further (the Notes editor has a floor) -- by growing the whole bottom zone."""
        sizes = self.split.sizes()
        total = sum(sizes)
        if total <= 0 or len(sizes) != 2:
            return
        want = min(self.chain_height(), max(self.chain_floor(), total * 3 // 5))
        if sizes[1] >= want - 8:                     # already shows a whole row of devices
            return
        self.split.setSizes([total - want, want])
        short = want - self.split.sizes()[1]
        if short <= 8:
            return
        from PySide6.QtCore import QTimer

        # The Notes page has a floor. Fold its velocity lane away first (one click on its chevron
        # brings it back) ...
        fold = getattr(getattr(self.stack.currentWidget(), "lanes", None), "fold", None)
        if fold is not None and fold.isChecked():
            fold.setChecked(False)
            short = max(0, short - 60)
        # ... then take the rest from the arrangement, keeping a strip of it. How much: what the page above
        # can't give (its own floor), not just the shortfall measured before the lane folded -- that
        # under-counted, and Effects still opened as a 40 px sliver.
        outer = getattr(self.window(), "splitter", None)
        floor = self.stack.minimumSizeHint().height() + self.split.handleWidth()
        short = max(short, floor + want - total)
        if short > 8 and outer is not None and outer.isAncestorOf(self) and outer.count() >= 2:
            parts = outer.sizes()
            grow = min(short, max(0, parts[-2] - 120))
            if grow > 0:
                parts[-2] -= grow
                parts[-1] += grow
                outer.setSizes(parts)
                if hasattr(self.window(), "_split_user"):
                    self.window()._split_user = True        # asked for: keep it
        # After the bottom zone has taken its new height (a 0 ms timer could run before the layout did).
        QTimer.singleShot(40, lambda: self.split.setSizes(
            [max(0, sum(self.split.sizes()) - want), want]))

    def set_available(self, widget: QWidget, available: bool) -> None:
        """A page the selected track has no use for (Pitch for an instrument) leaves the switch."""
        b = self.buttons.get(widget)
        if b is not None:
            b.setVisible(available)

    def available(self, widget: QWidget) -> bool:
        b = self.buttons.get(widget)
        return b is not None and not b.isHidden()


class BottomTabs(QTabWidget):
    """A QTabWidget that knows the Editor's pages and chain by name (see the module docstring)."""

    #: Esc reached the zone (no editor used it): fold the zone away.
    collapseRequested = Signal()
    #: Something was opened in the zone: unfold it if it was folded.
    revealRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._inner: dict[QWidget, EditorPane] = {}
        # The switch on the divider bar chooses the page; the tab row itself would be a second, wordier
        # copy of it (and a row of height the editors need).
        self.tabBar().hide()
        self.setDocumentMode(True)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt naming
        if event.key() == Qt.Key.Key_Escape and not event.modifiers():
            # Only an Escape meant for the tabs folds the panel away. One that
            # bubbled up from inside a pane -- cancelling a take's rename, leaving
            # a field -- used to collapse the whole editor out from under you.
            from PySide6.QtWidgets import QApplication

            focus = QApplication.focusWidget()
            if focus is not None and focus is not self and focus is not self.tabBar() \
                    and self.isAncestorOf(focus):
                event.accept()
                return
            self.collapseRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def add_pane(self, pane: EditorPane, title: str) -> int:
        index = self.addTab(pane, title)
        for w in pane.pages:
            self._inner[w] = pane
        if pane.chain is not None:
            self._inner[pane.chain] = pane
        return index

    def pane_of(self, widget) -> EditorPane | None:
        return self._inner.get(widget)

    # -- the old API, by editor ------------------------------------------------
    def indexOf(self, widget) -> int:  # noqa: N802 - Qt naming
        pane = self._inner.get(widget)
        return super().indexOf(pane if pane is not None else widget)

    def setCurrentWidget(self, widget) -> None:  # noqa: N802 - Qt naming
        self.revealRequested.emit()
        pane = self._inner.get(widget)
        if pane is None:
            super().setCurrentWidget(widget)
            return
        pane.set_available(widget, True)
        pane.show_page(widget)
        super().setCurrentWidget(pane)

    def currentWidget(self):  # noqa: N802 - Qt naming
        current = super().currentWidget()
        if isinstance(current, EditorPane):
            return current.focus if current.focus is not None else current.current_page()
        return current

    def set_widget_visible(self, widget, shown: bool) -> None:
        """Show or hide a tab -- or, for an editor page, its place in the Editor's switch (the Editor tab
        itself stays while any page is left)."""
        pane = self._inner.get(widget)
        if pane is None:
            index = super().indexOf(widget)
            if index >= 0:
                self.setTabVisible(index, shown)
            return
        pane.set_available(widget, shown)

    def widget_visible(self, widget) -> bool:
        pane = self._inner.get(widget)
        if pane is None:
            index = super().indexOf(widget)
            return index >= 0 and self.isTabVisible(index)
        return pane.available(widget) and self.isTabVisible(super().indexOf(pane))


def caption(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "group-caption")
    return label
