"""The transport bar.

Laid out as labelled groups rather than a row of unexplained buttons: every
control sits under a heading that says what part of the machine it belongs to,
and carries a tooltip that says what it does and which key does it.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QRect, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..audio.engine import TransportState
from ..core.model import track_type
from ..core.studio import Studio
from . import theme
from .icons import icon
# NaturalRow lives with ToolStrip, which is this bar's idea made reusable
# for the tabs' toolbars -- one class, one explanation of why it is needed.
from .widgets import LevelMeter, NaturalRow, claim_return


#: What each group in the bar is for, shown when hovering its small caption.
CAPTION_TIPS = {
    "TRANSPORT": "Play, stop and record",
    "BAR . BEAT": "Where the playhead is in the song",
    "SONG": "The song's tempo, time signature and key",
    "TEMPO \u00b7 KEY": "The song's tempo (type it, or tap it in time), its key, and its time signature",
    "SECTION": "Which section you are working on, and whether Play loops it",
    "METRONOME": "The click you sing along to, and the count-in before recording",
    "MIDI GUIDE": "Reference tones playing the written parts, to help you pitch",
    "MIDI / SUNG": "Hear the written notes, your recordings, or a mix of both",
    "INPUT": "Listening to your microphone",
    "MIC IN": "How loud your microphone is coming in",
    "MIX OUT": "How loud the mix going to your headphones is",
}


def _caption(text: str) -> QLabel:
    label = QLabel(text)
    if text in CAPTION_TIPS:
        label.setToolTip(CAPTION_TIPS[text])
    label.setProperty("role", "group-caption")
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
    return label


#: The bar's height: 36 px transport buttons and the 28 px readout, with their captions.
BAR_HEIGHT = 72


class TransportBar(QFrame):
    playPressed = Signal()
    stopPressed = Signal()
    recordPressed = Signal()
    practicePressed = Signal()
    punchToggled = Signal(bool)
    sectionChanged = Signal(str)
    songRequested = Signal()
    mapRequested = Signal()                 # the keyboard map, opened or closed
    #: "song" or "loop" -- what Play does, FL Studio's song/pattern switch.
    modeChanged = Signal(str)
    #: The "?" button: show the guided tour.
    tourRequested = Signal()
    #: The Simple | Advanced switch: True for Advanced.
    advancedChanged = Signal(bool)

    def __init__(self, studio: Studio, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio = studio
        #: Room for 36 px transport buttons and the 28 px position readout.
        self.setFixedHeight(BAR_HEIGHT)
        self.setProperty("role", "transport-bar")
        self.setToolTip(
            "The transport bar: play and record, choose the section you are working "
            "on, and set the click, guide tones and levels. Hover any control to "
            "learn more."
        )

        #: Slider values waiting for the drag to settle, as {setting: value}.
        #: Each one rebuilds the click or re-renders the guide and writes the
        #: preferences file, which is far too much to do per pixel of a drag.
        self._pending: dict[str, object] = {}
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(350)
        self._settle_timer.timeout.connect(self._flush_settings)

        # The bar's groups add up to about 1800 px, and a QHBoxLayout's own
        # minimum is the sum of its children's -- which made that the whole
        # window's minimum width, wider than a 1366x768 laptop screen. It
        # scrolls instead, so the window can be as narrow as the user likes
        # and nothing in here has to be squeezed or hidden to allow it.
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.strip = QScrollArea()
        self.strip.setFrameShape(QFrame.Shape.NoFrame)
        self.strip.setWidgetResizable(True)
        self.strip.setMinimumWidth(20)             # it scrolls; the Simple | Advanced switch beside it does not
        self.strip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setStyleSheet(
            # Thin, so the bar keeps its height when the scrollbar appears.
            f"QScrollArea{{background:transparent;}}"
            f"QScrollBar:horizontal{{background:{theme.BG_DEEP};height:6px;margin:0;}}"
        )
        content = NaturalRow()
        content.setStyleSheet("NaturalRow{background:transparent;}")   # this row only: unscoped, it blanked every button in it
        outer.addWidget(self.strip)
        self.strip.setWidget(content)
        #: Enough for Play/Stop/Record and the position readout; the rest of
        #: the bar scrolls into reach.
        self.setMinimumWidth(240)

        #: Each group's layout, by its caption (see _fit_groups).
        self._groups: dict[str, QVBoxLayout] = {}
        self.row = QHBoxLayout(content)
        self.row.setContentsMargins(theme.SPACE_S, theme.SPACE_XS, theme.SPACE_S, theme.SPACE_XS + 2)
        self.row.setSpacing(theme.SPACE_S + 2)

        # Most-needed first: on a 1366 px laptop only about the first 870 px show before the bar scrolls,
        # and the meters used to be at the far end -- the mic level you check before singing was off-screen.
        self._build_transport()
        self._build_mode()
        self._build_position()
        self._divider()
        self._build_meters()
        self._build_input()
        self._divider()
        self._build_section()
        self._divider()
        self._build_song()
        self._divider()
        self._build_metronome()
        self._divider()
        self._build_guide()
        self._divider()
        self._build_source()
        self.row.addStretch(1)
        self._build_more()
        self._build_view_switch()

        self.refresh()

    # ------------------------------------------------------------------
    # Fitting a narrow window
    # ------------------------------------------------------------------
    #: What steps aside, in this order, when the bar is narrower than all of it (a 1366 or 1280 px laptop):
    #: rarely used toggles first, then recording options, then the click. Each is reachable from the
    #: labelled More button that appears then (and most from the menus and their keys too). The play
    #: controls, Song / Loop, the bar.beat readout, the section and the tempo and key never yield: a
    #: newcomer needs to see and set the tempo and key, and the bar only scrolls if it is narrower
    #: still than those (about 1000 px).
    YIELDING = ("GUIDE", "INPUT", "CLICK LEVEL", "METERS", "KEYS", "REC MODE", "PUNCH", "TAP",
                "COUNT-IN", "CLICK", "PRACTICE")

    #: How each yielding control is named in the More button's tooltip.
    YIELD_NAMES = {
        "GUIDE": "guide tones", "INPUT": "monitor", "CLICK LEVEL": "click volume", "METERS": "level meters",
        "KEYS": "computer keyboard", "REC MODE": "record mode", "PUNCH": "punch", "TAP": "tap tempo",
        "COUNT-IN": "count-in", "CLICK": "click", "PRACTICE": "practice",
    }

    def _build_more(self) -> None:
        from PySide6.QtWidgets import QMenu, QToolButton

        # Labelled: a bare "⋮" at the bar's end did not read as "the rest of the controls are in here".
        self.more = QToolButton()
        self.more.setText("More")
        self.more.setIcon(icon("more", theme.TEXT_DIM))
        self.more.setIconSize(QSize(14, 14))
        self.more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.more.setAutoRaise(True)
        self.more.setFixedHeight(theme.HEIGHT_S)
        self.more.setStyleSheet(
            f"QToolButton{{color:{theme.TEXT_DIM};padding:0 {theme.SPACE_S}px;}}"
            f"QToolButton:hover{{color:{theme.TEXT};}}"
            "QToolButton::menu-indicator{image:none;width:0;}")
        self.more.setToolTip("More controls: the ones that do not fit at this window width")
        self.more.setAccessibleName("More transport controls")
        self.more.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.more)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(lambda: self._fill_more(menu))
        self.more.setMenu(menu)
        self.more.hide()
        self.layout().addWidget(self.more)
        self._hidden_groups: list[str] = []
        # One refit after a burst of changes (a toggle that pins its control, Loop's longer hint).
        self._refit_timer = QTimer(self)
        self._refit_timer.setSingleShot(True)
        self._refit_timer.setInterval(0)
        self._refit_timer.timeout.connect(self._fit_groups)
        for signal in (self.punch.toggled, self.computer_keys.toggled, self.practice.toggled,
                       self.rec_mode.currentIndexChanged):
            signal.connect(lambda *_: self._refit_timer.start())

    # ------------------------------------------------------------------
    # Simple and Advanced
    # ------------------------------------------------------------------
    def _build_view_switch(self) -> None:
        """Simple | Advanced, at the bar's right end, always in sight."""
        self.simple_mode = QPushButton("Simple")
        self.advanced_mode = QPushButton("Advanced")
        tips = ("Simple: just what you need to record, tune and mix a song",
                "Advanced: adds time signature changes, tap tempo, record modes, guide levels, automation "
                "and more. Your song stays the same either way")
        line = QHBoxLayout()
        line.setSpacing(0)
        for button, advanced, side, tip in ((self.simple_mode, False, "left", tips[0]),
                                            (self.advanced_mode, True, "right", tips[1])):
            button.setCheckable(True)
            button.setToolTip(tip)
            button.setAccessibleName(f"{button.text()} mode")
            button.setProperty("role", f"segment-{side}")
            button.setFixedHeight(theme.HEIGHT_S)
            button.clicked.connect(lambda _=False, on=advanced: self.set_advanced(on))
            line.addWidget(button)
        self.view_switch = QWidget()
        column = QVBoxLayout(self.view_switch)
        column.setContentsMargins(theme.SPACE_XS, theme.SPACE_XS, theme.SPACE_S, theme.SPACE_XS + 2)
        column.setSpacing(1)
        column.addWidget(_caption("MODE"))
        column.addLayout(line)
        column.addStretch(1)
        self.layout().addWidget(self.view_switch)
        self._sync_view_switch()

    @property
    def advanced(self) -> bool:
        return bool(getattr(self.studio.prefs, "advanced_mode", False))

    def set_advanced(self, on: bool) -> None:
        changed = self.advanced != bool(on)
        if changed:
            self.studio.prefs.advanced_mode = bool(on)
            self.studio.prefs.save()
        self._sync_view_switch()
        if changed:
            self._fit_groups()
            self.advancedChanged.emit(bool(on))

    def _sync_view_switch(self) -> None:
        self.simple_mode.setChecked(not self.advanced)
        self.advanced_mode.setChecked(self.advanced)
        self.key_more.setVisible(self.advanced)

    def _left_out(self) -> list[QWidget]:
        """The controls Simple mode leaves out. A record mode other than the usual stays in sight: it
        decides what the next take does to the last one."""
        if self.advanced:
            return []
        out = [self.song, self.tap, self.click_level, self.count_in, self.guide_button]
        if not self._pinned("REC MODE"):
            out.append(self.rec_mode)
        return out

    def _show_group(self, name: str, shown: bool) -> None:
        self._set_layout_visible(self._groups[name], shown)
        if shown:
            for widget in self._left_out():
                widget.hide()

    def _pinned(self, name: str) -> bool:
        """A control that is switched away from its usual setting yields only after everything else, so the
        bar does not hide that the next take will only punch in, or that the keyboard plays notes."""
        if name == "PUNCH":
            return self.punch.isChecked()
        if name == "KEYS":
            return self.computer_keys.isChecked()
        if name == "REC MODE":
            return (self.rec_mode.currentData() or "new") != "new"
        if name == "PRACTICE":
            return self.practice.isChecked() or bool(self.practice.property("armed"))
        return False

    def _fill_more(self, menu) -> None:
        from PySide6.QtGui import QActionGroup
        from PySide6.QtWidgets import QWidgetAction

        menu.clear()
        hidden = set(self._hidden_groups)

        def check(text: str, widget, tip: str | None = None):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(widget.isChecked())
            action.setToolTip(tip or widget.toolTip())
            action.toggled.connect(widget.setChecked)
            return action

        if "PRACTICE" in hidden:
            action = menu.addAction("Practice   (Alt+P)")
            action.setCheckable(True)
            action.setChecked(self.practice.isChecked())
            action.setToolTip(self.practice.toolTip())
            action.triggered.connect(lambda _=False: self.practice.click())
        if "CLICK" in hidden:
            check("Click (metronome)   (C)", self.click)
        if "COUNT-IN" in hidden:
            check("Count-in before recording", self.count_in_on)
        if "COUNT-IN" in hidden and self.advanced:
            sub = menu.addMenu(f"Count-in length: {self.count_in.value()} bar")
            sub.setToolTipsVisible(True)
            sub.setEnabled(self.count_in_on.isChecked())
            group = QActionGroup(sub)
            for bars in range(self.count_in.minimum(), self.count_in.maximum() + 1):
                a = sub.addAction(f"{bars} bar" + ("s" if bars > 1 else ""))
                a.setCheckable(True)
                a.setChecked(bars == self.count_in.value())
                a.setActionGroup(group)
                a.triggered.connect(lambda _=False, b=bars: self.count_in.setValue(b))
        if "CLICK LEVEL" in hidden:
            from PySide6.QtWidgets import QSlider as _Slider

            holder = QWidget()
            line = QHBoxLayout(holder)
            line.setContentsMargins(theme.SPACE_M, theme.SPACE_XS, theme.SPACE_M, theme.SPACE_XS)
            label = QLabel("Click volume")
            label.setProperty("role", "dim")
            slider = _Slider(Qt.Orientation.Horizontal)
            slider.setRange(self.click_level.minimum(), self.click_level.maximum())
            slider.setValue(self.click_level.value())
            slider.setFixedWidth(96)
            slider.setToolTip(self.click_level.toolTip())
            slider.valueChanged.connect(self.click_level.setValue)
            slider.sliderReleased.connect(self._flush_settings)
            line.addWidget(label)
            line.addWidget(slider)
            action = QWidgetAction(menu)
            action.setDefaultWidget(holder)
            menu.addAction(action)
        if "TAP" in hidden:
            # A button inside the menu, so the menu stays open while tapping.
            holder = QWidget()
            line = QHBoxLayout(holder)
            line.setContentsMargins(theme.SPACE_M, theme.SPACE_XS, theme.SPACE_M, theme.SPACE_XS)
            tap = QPushButton("Tap tempo")
            tap.setProperty("role", "compact")
            tap.setFixedHeight(theme.HEIGHT_S)
            tap.setToolTip(self.tap.toolTip())
            tap.clicked.connect(self._tap)
            line.addWidget(tap)
            action = QWidgetAction(menu)
            action.setDefaultWidget(holder)
            menu.addAction(action)
        if "PUNCH" in hidden:
            check("Punch in   (Shift+P)", self.punch)
        if "REC MODE" in hidden:
            sub = menu.addMenu(f"Record mode: {self.rec_mode.currentText()}")
            sub.setToolTipsVisible(True)
            group = QActionGroup(sub)
            for i in range(self.rec_mode.count()):
                a = sub.addAction(self.rec_mode.itemIcon(i), self.rec_mode.itemText(i))
                a.setCheckable(True)
                a.setChecked(i == self.rec_mode.currentIndex())
                a.setToolTip(self.rec_mode.itemData(i, Qt.ItemDataRole.ToolTipRole) or "")
                a.setActionGroup(group)
                a.triggered.connect(lambda _=False, index=i: self.rec_mode.setCurrentIndex(index))
        if "KEYS" in hidden:
            check("Play notes from the computer keyboard   (Ctrl+Shift+M)", self.computer_keys)
            shown = menu.addAction("Keyboard map   (F3)")
            shown.setToolTip(self.keyboard_map.toolTip())
            shown.triggered.connect(lambda _=False: self.mapRequested.emit())
        if "INPUT" in hidden:
            check("Monitor the input", self.monitor)
        if "GUIDE" in hidden and self.guide_button.menu() is not None:
            sub = self.guide_button.menu()
            sub.setTitle("Guide tones")
            menu.addMenu(sub)
        if "METERS" in hidden:
            note = menu.addAction("Level meters: in the Mixer, or widen the window")
            note.setEnabled(False)

    @staticmethod
    def _set_layout_visible(layout, shown: bool) -> None:
        if isinstance(layout, (list, tuple)):            # a few controls of a group
            for widget in layout:
                TransportBar._set_layout_visible(widget, shown)
            return
        if isinstance(layout, QWidget):                  # a single control that yields on its own
            layout.setVisible(shown)
            return
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item.widget() is not None:
                item.widget().setVisible(shown)
            elif item.layout() is not None:
                TransportBar._set_layout_visible(item.layout(), shown)

    def _sync_captions(self) -> None:
        """A group whose controls have all stepped aside takes its caption with it; Loop's and the record
        mode's one-line hints show only while there is something to say and the group is in sight."""
        for name, (label, controls) in getattr(self, "_captioned", {}).items():
            whole = name in self._hidden_groups and not isinstance(self._groups.get(name), QWidget)
            label.setVisible(not whole and any(not self._yielded(w) for w in controls))
        self._sync_rec_hint()
        mode = getattr(self.studio.project.settings, "play_mode", "song")
        self.mode_hint.setVisible(mode == "loop")

    def shown(self, widget: QWidget) -> QWidget:
        """The control itself, or the More button when it has stepped aside into its menu, or the
        Simple | Advanced switch when Simple mode leaves it out (for the lessons, which point at a control)."""
        if widget in self._left_out():
            return self.view_switch
        return self.more if self._yielded(widget) else widget

    def _yielded(self, widget: QWidget) -> bool:
        """Whether the fitting has put this control away (isHidden() cannot tell: before the bar is first
        shown every child counts as hidden)."""
        if hasattr(self, "view_switch") and widget in self._left_out():
            return True
        for name in getattr(self, "_hidden_groups", ()):
            unit = self._groups.get(name)
            if unit is widget or (isinstance(unit, (list, tuple)) and widget in unit):
                return True
        return False

    def _fit_groups(self) -> None:
        """Hide the yielding controls, one at a time, until the rest fits; show them again when there is room."""
        content = self.strip.widget()
        if content is None or not hasattr(self, "more"):
            return
        for name in self.YIELDING:
            if name in self._groups:
                self._show_group(name, True)
        left_out = self._left_out()
        self.song.setVisible(self.song not in left_out)       # not in a group that yields
        self._hidden_groups = hidden = []
        self._sync_captions()
        width = self.width() - self.view_switch.sizeHint().width()
        room = width - self.more.sizeHint().width()
        # activate() as well as invalidate(): without it the size hint stays the
        # one from before a group was hidden, so the loop saw no gain from
        # hiding anything and hid every group -- the tempo included -- as soon
        # as the bar was a little too narrow for all of it.
        self.row.invalidate()
        self.row.activate()
        # Switched-on toggles last of all: the tempo and key matter more even than those.
        order = [n for n in self.YIELDING if not self._pinned(n)] + [n for n in self.YIELDING if self._pinned(n)]
        order = [n for n in order if self._groups.get(n) not in left_out
                 and not (n == "GUIDE" and self.guide_button in left_out)]
        for name in order:
            if content.sizeHint().width() <= (width if not hidden else room):
                break
            if name in self._groups:
                self._show_group(name, False)
                hidden.append(name)
                self._sync_captions()
                self.row.invalidate()
                self.row.activate()
        # Then the gaps: hiding Count-in may leave room for the smaller Tap or Punch hidden before it.
        for name in [n for n in reversed(hidden) if len(hidden) > 1]:
            hidden.remove(name)
            self._show_group(name, True)
            self._sync_captions()
            self.row.invalidate()
            self.row.activate()
            if content.sizeHint().width() > room:
                self._show_group(name, False)
                hidden.append(name)
                self._sync_captions()
                self.row.invalidate()
                self.row.activate()
        hidden.sort(key=self.YIELDING.index)
        self.more.setVisible(bool(hidden))
        if hidden:
            names = [self.YIELD_NAMES.get(n, n.lower()) for n in reversed(hidden)]
            self.more.setToolTip("More controls, the ones that do not fit at this window width: "
                                 + ", ".join(names) + ". Widen the window to bring them back.")

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        self._fit_groups()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _group(self, caption: str, *widgets: QWidget, spacing: int = 5, name: str = "") -> None:
        """A captioned group of controls. ``name`` is its key in ``_groups`` when the caption differs."""
        holder = QVBoxLayout()
        holder.setSpacing(1)
        label = _caption(caption)
        holder.addWidget(label)
        line = QHBoxLayout()
        line.setSpacing(spacing)
        for widget in widgets:
            line.addWidget(widget)
        holder.addLayout(line)
        holder.addStretch(1)
        self.row.addLayout(holder)
        self._groups[name or caption] = holder
        #: caption label and its controls, so a group whose controls all yield hides its caption too
        if not hasattr(self, "_captioned"):
            self._captioned: dict[str, tuple[QLabel, list[QWidget]]] = {}
        self._captioned[name or caption] = (label, list(widgets))

    def _divider(self) -> None:
        """Nothing now: drawn lines between every group were visual noise, and the captions already say
        where each group starts. Kept as the place to mark a break between groups of groups."""

    def _button(self, name: str, tip: str, role: str = "transport", label: str = "",
                color: str | None = None, active: str | None = None) -> QPushButton:
        """A transport button with a drawn icon (the ▶ ■ ● glyphs looked different in every font).
        ``label`` is its accessible name, for screen readers and tests."""
        button = QPushButton()
        button.setIcon(icon(name, color, active))
        button.setIconSize(QSize(18, 18))
        button.setProperty("role", role)
        button.setToolTip(tip)
        button.setAccessibleName(label or name.capitalize())
        wide = role in ("transport-play", "transport-record")
        button.setFixedSize(48 if wide else theme.HEIGHT_L, theme.HEIGHT_L)
        return button

    def _toggle(self, text: str, tip: str, _width: int = 0) -> QPushButton:
        """A compact toggle that is never narrower than its own label.

        Fixed widths were clipping the text once the stylesheet padding was
        taken into account, so the width comes from the button itself.
        """
        button = QPushButton(text)
        button.setCheckable(True)
        button.setToolTip(tip)
        button.setFixedHeight(theme.HEIGHT_S)
        button.setProperty("role", "compact")
        button.setMinimumWidth(button.sizeHint().width())
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return button

    @staticmethod
    def _icon_only(button: QPushButton, name: str, label: str) -> None:
        """A toggle shown as its icon alone (the group caption and tooltip say what it is)."""
        button.setText("")
        button.setProperty("role", "compact-icon")
        button.setAccessibleName(label)
        button.setIcon(icon(name, theme.TEXT_DIM, active=theme.ON_TOGGLE))
        button.setIconSize(QSize(16, 16))
        button.setFixedWidth(theme.HEIGHT_L)
        button.setMinimumWidth(theme.HEIGHT_L)

    # ------------------------------------------------------------------
    # Groups
    # ------------------------------------------------------------------
    PRACTICE_TIP = ("Practice (Alt+P) — plays the song from the playhead and shows your live pitch against "
                    "the armed track's notes (with none armed, the selected track's). Nothing is recorded; Stop "
                    "ends the pass with a score, and Esc leaves Practice")

    def _build_transport(self) -> None:
        self.play = self._button("play", "Play / pause (Space) \u2014 plays from the orange line (the playhead)", "transport-play",
                                 "Play", active=theme.PLAY)
        self._play_icon, self._pause_icon = self.play.icon(), icon("pause", theme.PLAY)
        self._showing_pause = False
        self.play.clicked.connect(self.playPressed.emit)
        self.stop = self._button(
            "stop", "Stop (Return) \u2014 stops playing or recording. Press again to jump back to "
                    "where you started", label="Stop"
        )
        self.stop.clicked.connect(self.stopPressed.emit)
        self.record = self._button(
            "record",
            "Record (R) \u2014 records the selected track from the playhead, after the count-in. "
            "With Loop on, the section under the playhead repeats; each pass is a take",
            "transport-record", "Record", color=theme.RECORD, active=theme.TEXT,
        )
        self.record.setCheckable(True)
        self.record.clicked.connect(self.recordPressed.emit)
        # Practice: sing along and see your pitch against the notes; nothing is recorded.
        # Icon-only like Play / Stop / Record (its word is in the tooltip): the bar
        # has no width to spare at 1280 px.
        # Labelled: as a bare mic icon beside Record it read as "input" or "monitor", not Practice.
        # The word alone (no icon) keeps the bar as wide as it was, so Guide still fits at 1680 px.
        self.practice = QPushButton("Practice")
        self.practice.setCheckable(True)
        self.practice.setFixedHeight(theme.HEIGHT_L)
        self.practice.setAccessibleName("Practice")
        self.practice.setToolTip(self.PRACTICE_TIP)
        self.practice.setStyleSheet(
            "QPushButton{padding:0 8px;border-radius:6px;}"
            "QPushButton:checked{background:#3ddc84;color:#10131a;border-color:#3ddc84;}"
            "QPushButton[armed=\"true\"]{border:2px solid #3ddc84;}")
        self.practice.clicked.connect(self.practicePressed.emit)
        self.help = self._button("help", "The tutorial: ten quick stops on what Acapella Studio can do   (F1)",
                                 "transport-quiet", "Tutorial", color=theme.TEXT_DIM)
        self.help.clicked.connect(self.tourRequested.emit)
        # The tour is on F1 and in Help; the bar keeps its room for what is used while singing.
        self.help.hide()
        self._group("TRANSPORT", self.play, self.stop, self.record, self.practice, self.help,
                    spacing=theme.SPACE_XS)
        self._groups["PRACTICE"] = self.practice     # yields last of all (see _fit_groups)
        self._build_rec_mode()

    def _build_rec_mode(self) -> None:
        self.rec_mode = QComboBox()
        glyphs = {"new": "layers", "replace": "redo", "overdub": "plus"}
        tips = {"new": "New take — a new take on the same track; older tries wait in the take lanes",
                "replace": "Replace — mutes the old part while you record",
                "overdub": "Overdub — records onto a new track on top (the original keeps playing)"}
        for value, text in self.studio.RECORD_MODES:
            self.rec_mode.addItem(icon(glyphs.get(value, "record"), theme.TEXT_DIM), text, value)
            self.rec_mode.setItemData(self.rec_mode.count() - 1, tips.get(value, ""),
                                      Qt.ItemDataRole.ToolTipRole)
        self.rec_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)   # icon + "New take"
        self.rec_mode.setMinimumWidth(self.rec_mode.sizeHint().width() + 14)
        self.rec_mode.setToolTip(
            "What happens when you record over something already there.\n"
            "New take (usual) — a new take on the same track; pick the best later.\n"
            "Replace — mutes the old part while you record.\n"
            "Overdub — records onto a new track on top.")
        self.rec_mode.currentIndexChanged.connect(
            lambda _i: self.studio.set_session_setting("record_mode", self.rec_mode.currentData()))
        self.punch = self._toggle(
            "Punch", "Punch in: fix just one stretch. Drag along the bar numbers to choose it; recording "
                     "happens only there (between the red markers), then stops by itself   (Shift+P)", 48)
        self.punch.setIcon(icon("scissors", theme.TEXT_DIM, active=theme.ON_TOGGLE))
        self.punch.setIconSize(QSize(13, 13))
        self.punch.setMinimumWidth(self.punch.sizeHint().width())
        self.punch.toggled.connect(self.punchToggled.emit)
        self.punch.toggled.connect(lambda _on: self._sync_rec_hint())
        self.rec_mode.currentIndexChanged.connect(lambda _i: self._sync_rec_hint())
        self._group("REC MODE", self.rec_mode, self.punch)
        self._groups["PUNCH"] = self.punch             # each yields on its own (see _fit_groups)
        # One plain line under the group, only when recording will not do the usual thing.
        self.rec_hint = QLabel("")
        self.rec_hint.setProperty("role", "caption")
        self.rec_hint.setVisible(False)
        holder = self._groups["REC MODE"]
        holder.insertWidget(holder.count() - 1, self.rec_hint)
        self._groups["REC MODE"] = self.rec_mode

    def _sync_rec_hint(self) -> None:
        mode = self.rec_mode.currentData()
        text = ("Records only the red range" if self.punch.isChecked() else
                {"replace": "Mutes the old part while you record", "overdub": "Records onto a new track on top"}.get(mode, ""))
        self.rec_hint.setText(text)
        self.rec_hint.setVisible(bool(text) and not (self._yielded(self.rec_mode) and self._yielded(self.punch)))

    def _build_position(self) -> None:
        holder = QVBoxLayout()
        holder.setSpacing(0)
        holder.addWidget(_caption("BAR . BEAT"))
        self.position = QLabel("1.1.000")
        self.position.setProperty("role", "readout")
        # Wide enough for 999.9.999, so the bar does not shift as the playhead moves.
        self.position.setMinimumWidth(self.position.sizeHint().width())
        self.position.setToolTip(
            "Where the playhead is: bar, beat, and the fine position within the beat "
            "(ticks). 3.2.000 is exactly on beat 2 of bar 3."
        )
        holder.addWidget(self.position)
        self.time_label = QLabel("0:00.0")
        self.time_label.setProperty("role", "readout-small")
        self.time_label.setToolTip(
            "Where the playhead is in minutes and seconds from the start"
        )
        holder.addWidget(self.time_label)
        holder.addStretch(1)
        self.row.addLayout(holder)

    def _build_song(self) -> None:
        # The tempo is typed or tapped right here. It used to be a table in a dialog
        # ("From bar | Beats per minute") -- the advanced view, kept behind the chip.
        from PySide6.QtWidgets import QDoubleSpinBox

        self.bpm = QDoubleSpinBox()
        self.bpm.setRange(20.0, 400.0)
        self.bpm.setDecimals(0)
        self.bpm.setSuffix(" BPM")
        self.bpm.setKeyboardTracking(False)
        self.bpm.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.bpm.setMinimumWidth(max(74, self.bpm.sizeHint().width()))
        self.bpm.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.bpm.setToolTip("Tempo: beats per minute. Type a number, scroll, or press Tap in time.")
        self.bpm.valueChanged.connect(self._bpm_typed)
        self.tap = QPushButton("Tap")
        self.tap.setFixedHeight(theme.HEIGHT_S)
        self.tap.setProperty("role", "compact")
        self.tap.setToolTip("Tap tempo: click this in time with the beat, three times or more")
        self.tap.clicked.connect(self._tap)
        self._taps: list[float] = []
        self._build_key()
        # The time signature, compact ("4/4"); it opens the Song settings for the metre, where bar 1
        # is, and tempo changes part-way through.
        self.song = QPushButton("")
        self.song.setFixedHeight(theme.HEIGHT_S)
        self.song.setProperty("role", "compact")
        self.song.setAccessibleName("Time signature and song settings")
        self.song.setToolTip(
            "Time signature. Click for it, where bar 1 is, and tempo changes "
            "part-way through the song.   (Ctrl+Shift+B)"
        )
        self.song.clicked.connect(self.songRequested.emit)
        self._group("TEMPO · KEY", self.bpm, self.tap, self.key, self.song, name="SONG")
        self._groups["TAP"] = self.tap                 # yields in a narrow window: the BPM box stays

    KEY_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

    def _build_key(self) -> None:
        """The song's key as a small button ("D major"), opening a picker: twelve notes and major / minor.
        It used to share one chip with the time signature, which went into the ⋮ menu on a laptop."""
        from PySide6.QtWidgets import QButtonGroup, QGridLayout, QMenu, QWidgetAction

        self.key = QPushButton("")
        self.key.setFixedHeight(theme.HEIGHT_S)
        self.key.setProperty("role", "compact")
        self.key.setAccessibleName("Key")
        self.key.setToolTip("The song's key. Click to choose another: the guide tones, auto-tune and the "
                            "chord tools all work in it.")
        panel = QWidget()
        panel.setProperty("role", "panel")
        grid = QGridLayout(panel)
        grid.setContentsMargins(theme.SPACE_M, theme.SPACE_S, theme.SPACE_M, theme.SPACE_S)
        grid.setHorizontalSpacing(theme.SPACE_XS)
        grid.setVerticalSpacing(theme.SPACE_XS)
        title = QLabel("Key of the song")
        title.setProperty("role", "dim")
        grid.addWidget(title, 0, 0, 1, 6)
        self.key_roots = QButtonGroup(panel)
        self.key_roots.setExclusive(True)
        for i, name in enumerate(self.KEY_NAMES):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setProperty("role", "compact")
            b.setFixedHeight(theme.HEIGHT_S)
            b.setMinimumWidth(36)
            b.setToolTip(f"The song is in {name}")
            self.key_roots.addButton(b, i)
            grid.addWidget(b, 1 + i // 6, i % 6)
        self.key_major = QPushButton("Major")
        self.key_minor = QPushButton("Minor")
        modes = QHBoxLayout()
        modes.setSpacing(0)
        for b, side, tip in ((self.key_major, "left", "A major key: bright, the usual for most songs"),
                             (self.key_minor, "right", "A minor key: darker")):
            b.setCheckable(True)
            b.setProperty("role", f"segment-{side}")
            b.setFixedHeight(theme.HEIGHT_S)
            b.setToolTip(tip)
            modes.addWidget(b)
        self.key_modes = QButtonGroup(panel)
        self.key_modes.addButton(self.key_major, 0)
        self.key_modes.addButton(self.key_minor, 1)
        grid.addLayout(modes, 3, 0, 1, 6)
        more = self.key_more = QPushButton("Time signature and tempo changes...")
        more.setProperty("role", "compact")
        more.setFixedHeight(theme.HEIGHT_S)
        more.setToolTip("The Song settings: time signature, where bar 1 is, tempo changes part-way "
                        "through, and detecting the key from your recordings.   (Ctrl+Shift+B)")
        grid.addWidget(more, 4, 0, 1, 6)
        menu = QMenu(self)
        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        menu.aboutToShow.connect(self._sync_key_picker)
        more.clicked.connect(lambda: (menu.close(), self.songRequested.emit()))
        self.key_roots.idClicked.connect(lambda _i: self._key_chosen())
        self.key_modes.idClicked.connect(lambda _i: self._key_chosen())
        self.key_menu = menu
        self.key.setMenu(menu)
        # As wide as the widest key it can show, so the bar does not shift when the key changes.
        widest = 0
        for name in self.KEY_NAMES:
            for mode in ("major", "minor"):
                self.key.setText(f"{name} {mode}")
                widest = max(widest, self.key.sizeHint().width())
        self.key.setMinimumWidth(widest)

    def _sync_key_picker(self) -> None:
        score = self.studio.project.score
        self.key_roots.button(score.key_root % 12).setChecked(True)
        (self.key_minor if score.key_mode == "minor" else self.key_major).setChecked(True)

    def _key_chosen(self) -> None:
        root = max(0, self.key_roots.checkedId())
        mode = "minor" if self.key_minor.isChecked() else "major"
        if self.studio.set_key(root, mode):
            self._update_song_label()

    def _bpm_typed(self, value: float) -> None:
        if getattr(self, "_syncing_bpm", False):
            return
        if self.studio.set_tempo(float(value), 0):
            self._update_song_label()

    #: Taps further apart than this start a new count.
    TAP_GAP = 2.0

    def _tap(self) -> None:
        import time

        now = time.monotonic()
        if self._taps and now - self._taps[-1] > self.TAP_GAP:
            self._taps = []
        self._taps = (self._taps + [now])[-6:]
        # Two taps are one gap: a slip of the finger set the song to 300 BPM. From the third, an average.
        if len(self._taps) >= 3:
            gaps = [b - a for a, b in zip(self._taps, self._taps[1:])]
            bpm = 60.0 / (sum(gaps) / len(gaps))
            self.bpm.setValue(round(bpm))

    def _update_song_label(self) -> None:
        score = self.studio.project.score
        tm = score.tempo_map
        sig = tm.signature_at_bar(0)
        self.key.setText(f"{self.KEY_NAMES[score.key_root % 12]} "
                         f"{'minor' if score.key_mode == 'minor' else 'major'}")
        text = f"{sig.numerator}/{sig.denominator}"
        bpm = getattr(self, "bpm", None)
        if bpm is not None and not bpm.hasFocus():
            self._syncing_bpm = True
            bpm.setValue(tm.bpm_at(0.0))
            self._syncing_bpm = False
        if len(tm.events) > 1 or len(tm.signatures) > 1:
            text += " +"           # "+ changes" part-way through; the tooltip says so
        self.song.setText(text)
        self.song.setAccessibleDescription(
            "The tempo or time signature changes part-way through" if text.endswith("+") else "")
        self.song.setMinimumWidth(self.song.sizeHint().width())

    def _build_section(self) -> None:
        self.section = QComboBox()
        # Sized to its longest entry ("New section (b..." was clipped at a fixed 130 px).
        self.section.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.section.setMinimumWidth(130)
        self.section.setSizePolicy(
            QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed
        )
        self.section.setToolTip(
            "The part of the song you are working on. Recording, tuning and "
            "looping all act on this section.   (Alt+Left / Alt+Right)"
        )
        self.section.currentIndexChanged.connect(self._section_changed)
        self._group("SECTION", self.section)

    MODE_TIP = ("Song (usual): play and record from the orange line.\n"
                "Loop: play one section over and over; each pass you record is a take.\n"
                "L switches.")

    def _build_mode(self) -> None:
        """Song or Loop, big and labelled, with what Play will do spelled out."""
        from .midi_panel import ComputerKeysButton, MidiLight

        self.song_mode = QPushButton("Song")
        self.loop = QPushButton("Loop")
        for button, value, glyph, side in ((self.song_mode, "song", "play", "left"),
                                           (self.loop, "loop", "loop", "right")):
            button.setCheckable(True)
            button.setToolTip(self.MODE_TIP)
            button.setIcon(icon(glyph, theme.TEXT_DIM, active=theme.TEXT))
            button.setIconSize(QSize(14, 14))
            button.setProperty("role", f"segment-{side}")
            button.setFixedHeight(theme.HEIGHT_M)
            button.setMinimumWidth(button.sizeHint().width())
            button.clicked.connect(lambda _=False, v=value: self._mode_chosen(v))
        holder = QVBoxLayout()
        holder.setSpacing(1)
        holder.addWidget(_caption("PLAY MODE"))
        line = QHBoxLayout()
        line.setSpacing(0)
        line.addWidget(self.song_mode)
        line.addWidget(self.loop)
        line.addSpacing(8)
        self.midi_light = MidiLight(self.studio)
        line.addWidget(self.midi_light)
        line.addSpacing(4)
        self.computer_keys = ComputerKeysButton(self.studio)
        line.addWidget(self.computer_keys)
        self.keyboard_map = QPushButton("Map")
        self.keyboard_map.setProperty("role", "compact")
        self.keyboard_map.setFixedHeight(theme.HEIGHT_S)
        self.keyboard_map.setToolTip("Keyboard map: see what every key does, and which keys play notes (F3)")
        self.keyboard_map.setAccessibleName("Keyboard map")
        self.keyboard_map.clicked.connect(lambda _=False: self.mapRequested.emit())
        self.computer_keys.mapRequested.connect(self.mapRequested)
        line.addSpacing(2)
        line.addWidget(self.keyboard_map)
        # Together, in a narrow window these yield.
        self._groups["KEYS"] = [self.midi_light, self.computer_keys, self.keyboard_map]
        holder.addLayout(line)
        self.mode_hint = QLabel("")
        self.mode_hint.setProperty("role", "caption")
        self.mode_hint.setVisible(False)       # shown only in Loop, the one that is not the usual
        self.mode_hint.setToolTip(self.MODE_TIP)
        holder.addWidget(self.mode_hint)
        holder.addStretch(1)
        self.row.addLayout(holder)

    def _build_metronome(self) -> None:
        self.click = self._toggle(
            "Click", "Metronome (C) \u2014 a click on every beat while you play and record", 46
        )
        self.click.setIcon(icon("metronome", theme.TEXT_DIM, active=theme.ON_TOGGLE))
        self.click.setIconSize(QSize(14, 14))
        self.click.setMinimumWidth(self.click.sizeHint().width())
        self.click.toggled.connect(self._click_toggled)

        self.click_level = QSlider(Qt.Orientation.Horizontal)
        self.click_level.setRange(-40, 6)
        self.click_level.setFixedWidth(48)
        self.click_level.setToolTip(
            "How loud the metronome click is. Drag right for louder"
        )
        self.click_level.valueChanged.connect(self._click_level_changed)
        self.click_level.sliderReleased.connect(self._flush_settings)

        self.count_in_on = QCheckBox("Count-in")
        self.count_in_on.setChecked(True)
        self.count_in_on.setToolTip(
            "Count in before recording: when ticked, Record plays this many bars of "
            "click (and shows a 3-2-1 countdown) before the take starts -- even with "
            "the Click off. Untick to start recording right on the downbeat."
        )
        self.count_in_on.toggled.connect(self._count_in_toggled)

        self.count_in = QSpinBox()
        self.count_in.setRange(1, 8)
        self.count_in.setSuffix(" bar")
        # Its own hint rather than a flat number: the stylesheet reserves room
        # for the arrows, so 74 px left 44 px of field for 60 px of "2 bar".
        self.count_in.setMinimumWidth(max(74, self.count_in.sizeHint().width()))
        self.count_in.setToolTip(
            "How many bars of count-in Record plays before the take starts (with "
            "Count-in ticked). The take begins here too, so the first word is never "
            "clipped."
        )
        self.count_in.valueChanged.connect(self._count_changed)
        claim_return(self.count_in)  # Return belongs to the field being typed in
        self._group("METRONOME", self.click, self.click_level, self.count_in_on, self.count_in)
        self._groups["CLICK LEVEL"] = self.click_level   # each yields on its own (see _fit_groups)
        self._groups["COUNT-IN"] = [self.count_in_on, self.count_in]
        self._groups["CLICK"] = self.click

    def _build_guide(self) -> None:
        self.guide = self._toggle(
            "Guide",
            "Play the written MIDI parts as reference tones to sing against",
            48,
        )
        self.guide.toggled.connect(self._guide_toggled)

        self.guide_level = QSlider(Qt.Orientation.Horizontal)
        self.guide_level.setRange(-40, 0)
        self.guide_level.setFixedWidth(48)
        self.guide_level.setToolTip(
            "How loud the guide tones (the written parts) are. Drag right for louder"
        )
        self.guide_level.valueChanged.connect(self._guide_level_changed)
        self.guide_level.sliderReleased.connect(self._flush_settings)

        self.guide_keep = self._toggle(
            "Keep",
            "Keep the guide sounding underneath parts you have already recorded. "
            "Off, each track's guide stops once you have sung it.",
            44,
        )
        self.guide_keep.toggled.connect(self._guide_mode_changed)
        # Built here, shown in the Guide panel (see _build_source).

    def _build_source(self) -> None:
        self.blend_midi = QLabel("MIDI")
        self.blend_midi.setStyleSheet(f"color:{theme.TEXT_DIM}; font-size:10px;")
        self.blend_midi.setToolTip("Drag the slider this way to hear the written notes")
        self.blend = QSlider(Qt.Orientation.Horizontal)
        self.blend.setRange(0, 100)
        self.blend.setFixedWidth(64)
        self.blend.setToolTip(
            "Crossfade every track between the written MIDI and what you have "
            "recorded over it. Full right is the recordings alone; drag left to "
            "hear the score again. Parts with nothing recorded are unaffected."
        )
        self.blend.valueChanged.connect(self._blend_changed)
        self.blend_audio = QLabel("Sung")
        self.blend_audio.setStyleSheet(f"color:{theme.TEXT_DIM}; font-size:10px;")
        self.blend_audio.setToolTip("Drag the slider this way to hear your recordings")
        self._build_guide_panel()

    def _build_guide_panel(self) -> None:
        """The guide tones and the MIDI <-> Sung blend, folded into one "Guide" button: two groups of
        small controls with jargon captions read as noise in the bar."""
        from PySide6.QtWidgets import QGridLayout, QMenu, QWidgetAction

        panel = QWidget()
        panel.setProperty("role", "panel")
        grid = QGridLayout(panel)
        grid.setContentsMargins(theme.SPACE_M, theme.SPACE_S, theme.SPACE_M, theme.SPACE_S)
        grid.setHorizontalSpacing(theme.SPACE_S)
        grid.setVerticalSpacing(theme.SPACE_S)
        tones = QLabel("Guide tones")
        tones.setProperty("role", "dim")
        tones.setToolTip(CAPTION_TIPS["MIDI GUIDE"])
        grid.addWidget(tones, 0, 0)
        grid.addWidget(self.guide, 0, 1)
        grid.addWidget(self.guide_level, 0, 2)
        grid.addWidget(self.guide_keep, 0, 3)
        hear = QLabel("Hear")
        hear.setProperty("role", "dim")
        hear.setToolTip(CAPTION_TIPS["MIDI / SUNG"])
        grid.addWidget(hear, 1, 0)
        blend = QHBoxLayout()
        blend.setSpacing(theme.SPACE_XS)
        for w in (self.blend_midi, self.blend, self.blend_audio):
            blend.addWidget(w)
        grid.addLayout(blend, 1, 1, 1, 3)
        menu = QMenu(self)
        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        self.guide_panel = panel
        self.guide_button = QPushButton("Guide")
        self.guide_button.setProperty("role", "compact")
        self.guide_button.setFixedHeight(theme.HEIGHT_S)
        self.guide_button.setIcon(icon("music", theme.TEXT_DIM))
        self.guide_button.setIconSize(QSize(14, 14))
        self.guide_button.setMenu(menu)
        self.guide_button.setToolTip("Guide tones (the written parts played to sing against) and how much of "
                                     "the written notes versus your recordings you hear")
        self.guide_button.setMinimumWidth(self.guide_button.sizeHint().width())
        self._group("GUIDE", self.guide_button)

    def _build_input(self) -> None:
        self.monitor = self._toggle(
            "Monitor",
            "Hear the microphone through the app. Adds the round-trip delay, so "
            "listening on your mic's or interface's own headphone output is usually better.",
            62,
        )
        self.monitor.setIcon(icon("headphones", theme.TEXT_DIM, active=theme.ON_TOGGLE))
        self.monitor.setIconSize(QSize(14, 14))
        self.monitor.setMinimumWidth(self.monitor.sizeHint().width())
        self.monitor.toggled.connect(self._monitor_toggled)
        self._group("INPUT", self.monitor)

    def _build_meters(self) -> None:
        holder = QVBoxLayout()
        holder.setSpacing(1)
        holder.addWidget(_caption("MIC IN"))
        self.input_meter = LevelMeter(1, horizontal=True)
        self.input_meter.setFixedSize(76, 10)
        self.input_meter.setToolTip(
            "Microphone level. Aim for the top of the green while singing loudly; "
            "red means the take is clipping (too loud and distorted). Click to clear it."
        )
        holder.addWidget(self.input_meter)
        holder.addWidget(_caption("MIX OUT"))
        self.output_meter = LevelMeter(2, horizontal=True)
        self.output_meter.setFixedSize(76, 14)
        self.output_meter.setToolTip(
            "How loud the mix going to your headphones is (left and right). "
            "Red means it is too loud; click to clear it."
        )
        holder.addWidget(self.output_meter)
        holder.addStretch(1)
        self.row.addLayout(holder)
        self._groups["METERS"] = holder              # yields in a narrow window (see _fit_groups)

    # ------------------------------------------------------------------
    # Model sync
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        project = self.studio.project
        settings = project.settings
        self._update_song_label()

        current = self.section.currentData()
        self.section.blockSignals(True)
        self.section.clear()
        for section in project.ordered_sections():
            bar = project.score.tempo_map.beat_to_bar(section.start_beat)[0] + 1
            # the bar once: imported names already carry it ("Section 2 (bar 10)   (bar 10)")
            label = section.name if re.search(r"\(bar -?\d+\)$", section.name) else f"{section.name}   (bar {bar})"
            self.section.addItem(label, section.id)
        if self.section.count() == 0:
            self.section.addItem("no sections yet", "")
        index = self.section.findData(current)
        if index >= 0:
            self.section.setCurrentIndex(index)
        self.section.blockSignals(False)

        self._sync_mode()
        for widget, value in (
            (self.click, settings.click_enabled),
            (self.guide, settings.guide_tones_enabled),
            (self.guide_keep, settings.guide_mode == "always"),
            (self.monitor, settings.monitor_enabled),
            (self.count_in_on, getattr(settings, "count_in_enabled", True) and settings.count_in_bars > 0),
        ):
            widget.blockSignals(True)
            widget.setChecked(value)
            widget.blockSignals(False)

        for widget, value in (
            (self.count_in, max(1, settings.count_in_bars)),
            (self.guide_level, int(settings.guide_gain_db)),
            (self.click_level, int(settings.click_gain_db)),
            (self.blend, int(round(self.studio.average_source_blend() * 100))),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)

        self.count_in.setEnabled(self.count_in_on.isChecked())
        self.punch.blockSignals(True)
        self.punch.setChecked(bool(getattr(settings, "punch_enabled", False)))
        self.punch.blockSignals(False)
        index = self.rec_mode.findData(self.studio.record_mode())
        if index >= 0 and index != self.rec_mode.currentIndex():
            self.rec_mode.blockSignals(True)
            self.rec_mode.setCurrentIndex(index)
            self.rec_mode.blockSignals(False)
        self._sync_rec_hint()
        self._update_blend_labels()
        if hasattr(self, "_refit_timer"):
            self._refit_timer.start()           # a longer section name or Loop's hint can change the fit

    def _update_blend_labels(self) -> None:
        value = self.blend.value()
        strong = f"color:{theme.TEXT}; font-size:10px; font-weight:600;"
        faint = f"color:{theme.TEXT_FAINT}; font-size:10px;"
        self.blend_midi.setStyleSheet(strong if value <= 5 else faint)
        self.blend_audio.setStyleSheet(strong if value >= 95 else faint)

    def update_meters(self) -> None:
        engine = self.studio.engine
        self.input_meter.set_levels([engine.input_peak])
        self.output_meter.set_levels(engine.output_peak)

    def update_position(self, beat: float) -> None:
        tm = self.studio.project.score.tempo_map
        self.position.setText(tm.format_position(beat))
        seconds = tm.beat_to_time(beat)
        self.time_label.setText(format_clock(seconds))

        state = self.studio.engine.state
        self.record.setChecked(state is TransportState.RECORDING or bool(getattr(self.studio, "recording", False)))
        playing = state is TransportState.PLAYING
        if playing != self._showing_pause:
            self._showing_pause = playing
            self.play.setIcon(self._pause_icon if playing else self._play_icon)
            self.play.setAccessibleName("Pause" if playing else "Play")
        self.update_countdown()
        self._update_practice_offer()

    def _update_practice_offer(self) -> None:
        """A vocal track armed: Practice and Record are the two things to do next, so
        both stand out; Practice lights while it runs."""
        studio = self.studio
        practicing = bool(getattr(studio, "practice_mode", False))  # lit for the whole mode
        if self.practice.isChecked() != practicing:
            self.practice.blockSignals(True)
            self.practice.setChecked(practicing)
            self.practice.blockSignals(False)
        armed = next((t for t in studio.project.tracks
                      if t.armed and track_type(t) == "singing"), None)
        offer = armed is not None and not studio.recording and not practicing
        if bool(self.practice.property("armed")) != offer:
            self.practice.setProperty("armed", offer)
            self.practice.style().unpolish(self.practice)
            self.practice.style().polish(self.practice)
            self._refit_timer.start()           # an armed track pins Practice in sight
        if offer:
            self.practice.setToolTip(f"{armed.name} is armed: Practice (Alt+P) to sing along with your "
                                     f"pitch shown, or Record (R) to keep a take")
        else:
            self.practice.setToolTip(self.PRACTICE_TIP)      # no stale name of a disarmed track

    def update_countdown(self, count: dict | None = None) -> None:
        """Show the count-in as a big countdown over the window while it runs."""
        if count is None:
            try:
                count = self.studio.count_in_state()
            except Exception:
                count = None
        overlay = getattr(self, "_countdown", None)
        if count is None:
            if overlay is not None and overlay.isVisible():
                overlay.hide()
            return
        if overlay is None:
            overlay = self._countdown = CountdownOverlay(self.window())
        overlay.show_count(count)
        host = overlay.parentWidget()
        top = self.mapTo(host, self.rect().bottomLeft()).y() + 60     # over the arrangement
        overlay.move(max(0, (host.width() - overlay.width()) // 2), top)
        overlay.raise_()

    def selected_section_id(self) -> str:
        return self.section.currentData() or ""

    def set_selected_section(self, section_id: str) -> None:
        index = self.section.findData(section_id)
        if index >= 0 and index != self.section.currentIndex():
            self.section.blockSignals(True)
            self.section.setCurrentIndex(index)
            self.section.blockSignals(False)

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _section_changed(self, _index: int) -> None:
        self._sync_mode()                    # "Repeats <this section>"
        self.sectionChanged.emit(self.selected_section_id())

    def _settle(self, key: str, value) -> None:
        """Hold a slider's value until it stops moving, then apply it once.

        The pitch editor's per-note sliders settle the same way, for the same
        reason: the work behind one notch is not worth doing forty times.
        """
        self._pending[key] = value
        self._settle_timer.start()

    def _flush_settings(self) -> None:
        self._settle_timer.stop()
        pending, self._pending = self._pending, {}
        for key, value in pending.items():
            self.studio.set_session_setting(key, value)

    def _click_toggled(self, value: bool) -> None:
        self.studio.set_session_setting("click_enabled", value)

    def _click_level_changed(self, value: int) -> None:
        self._settle("click_gain_db", float(value))

    def _mode_chosen(self, mode: str) -> None:
        self.studio.set_play_mode(mode)
        self._sync_mode()
        self.modeChanged.emit(mode)

    def _sync_mode(self) -> None:
        """Show which of Song / Loop is on (exactly one always is), and say what Play does."""
        mode = getattr(self.studio.project.settings, "play_mode", "song")
        for button, value in ((self.song_mode, "song"), (self.loop, "loop")):
            button.blockSignals(True)
            button.setChecked(mode == value)
            button.blockSignals(False)
        rng = getattr(getattr(self.studio, "playback", None), "loop_range", None)
        if mode == "loop" and rng is not None:          # the ruler's brace wins
            tm = self.studio.project.score.tempo_map
            a = tm.beat_to_bar(rng[0])[0] + 1
            b = tm.beat_to_bar(max(rng[0], rng[1] - 1e-6))[0] + 1
            text = f"Repeats bars {a}–{b} (the brace)"
        elif mode == "loop":
            section = self.studio.project.section_by_id(self.section.currentData() or "")
            if section is not None:
                tm = self.studio.project.score.tempo_map
                a = tm.beat_to_bar(section.start_beat)[0] + 1
                b = tm.beat_to_bar(max(section.start_beat, section.end_beat - 1e-6))[0] + 1
                text = f"Repeats {section.name} (bars {a}–{b})"
            else:
                text = "Repeats a section (add one first)"
        else:
            text = "Plays and records from the playhead"
        self.mode_hint.setText(text)
        self.mode_hint.setVisible(mode == "loop")
        self.song_mode.setToolTip("Song mode (L switches) \u2014 play and record from the playhead, "
                                  "through the whole song. The usual mode.")
        self.loop.setToolTip(f"Loop mode (L switches) \u2014 {text[0].lower() + text[1:]}. Each pass you "
                             "record becomes a take.")

    def _loop_toggled(self, value: bool) -> None:
        self._mode_chosen("loop" if value else "song")

    def _count_changed(self, value: int) -> None:
        self.studio.set_session_setting("count_in_bars", value)

    def _count_in_toggled(self, on: bool) -> None:
        self.count_in.setEnabled(on)
        if on and self.studio.project.settings.count_in_bars <= 0:
            # A count-in of "0 bar" used to be the only way to turn it off.
            self.studio.set_session_setting("count_in_bars", max(1, self.count_in.value()))
        self.studio.set_session_setting("count_in_enabled", on)

    def _guide_toggled(self, value: bool) -> None:
        self.studio.set_session_setting("guide_tones_enabled", value)

    def _guide_level_changed(self, value: int) -> None:
        self._settle("guide_gain_db", float(value))

    def _guide_mode_changed(self, keep: bool) -> None:
        self.studio.set_session_setting("guide_mode", "always" if keep else "auto")

    def _blend_changed(self, value: int) -> None:
        self.studio.set_source_blend(value / 100.0)
        self._update_blend_labels()

    def _monitor_toggled(self, value: bool) -> None:
        self.studio.set_session_setting("monitor_enabled", value)


def format_clock(seconds: float) -> str:
    """m:ss.s, with a minus sign before the song starts (a count-in from bar 1):
    -0:00.7, not divmod's -1:59.3."""
    sign = "-" if seconds < -0.05 else ""
    # Rounded to tenths first: 59.96 s would otherwise print as "0:60.0".
    tenths = int(round(abs(seconds) * 10))
    minutes, rest = divmod(tenths, 600)
    return f"{sign}{minutes}:{rest / 10:04.1f}"


class CountdownOverlay(QWidget):
    """The count-in, big, over the arrangement: "1 2 3 4 | 1 2 3 GO".

    The bar's beats sit in a row; the one now sounding is drawn huge in the accent
    colour and pulses on the click (bright on the beat, fading through it). The
    last beat before the take says GO, in the record red.
    """

    WIDTH, HEIGHT = 560, 250

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("countdown")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFixedSize(self.WIDTH, self.HEIGHT)
        self.setToolTip("Count-in: recording starts on the beat after GO")
        self.count: dict = {}
        self.hide()

    def show_count(self, count: dict) -> None:
        self.count = dict(count)
        if not self.isVisible():
            self.show()
        self.update()

    def text(self) -> str:
        """What it says now (for tests and screen readers): "3", "GO"..."""
        return str(self.count.get("label", ""))

    def paintEvent(self, _event) -> None:
        from PySide6.QtGui import QColor, QFont, QPainter, QPen

        c = self.count
        if not c:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        go = c.get("label") == "GO"
        accent = QColor("#e5484d") if go else QColor(theme.ACCENT)
        pulse = 1.0 - float(c.get("phase", 0.0))          # bright on the beat, fading
        p.setBrush(QColor(16, 19, 26, 232))
        border = QColor(accent)
        border.setAlpha(int(110 + 145 * pulse))
        p.setPen(QPen(border, 4))
        p.drawRoundedRect(self.rect().adjusted(3, 3, -3, -3), 22, 22)

        p.setFont(QFont("Segoe UI", 11, QFont.Weight.Black))
        p.setPen(QColor(accent))
        bars = int(c.get("bars", 1))
        bar_no = bars - int(c.get("bar", 1)) + 1
        p.drawText(self.rect().adjusted(0, 16, 0, 0), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                   f"COUNT-IN   ·   BAR {bar_no} OF {bars}")

        beats, beat = int(c.get("beats", 4)), int(c.get("beat", 1))
        slot = (self.width() - 60) / max(1, beats)
        for k in range(1, beats + 1):
            last_of_all = k == beats and bar_no == bars
            word = "GO" if last_of_all else str(k)
            x = 30 + (k - 1) * slot
            box = QRect(int(x), 52, int(slot), 150)
            if k == beat:
                size = int(78 + 22 * pulse)
                colour = QColor(accent)
            elif k < beat:
                size, colour = 34, QColor(theme.TEXT_DIM)
            else:
                size, colour = 34, QColor(theme.TEXT_FAINT)
            p.setFont(QFont("Segoe UI", size, QFont.Weight.Black))
            p.setPen(colour)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, word)
        p.setFont(QFont("Segoe UI", 10))
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(self.rect().adjusted(0, 0, 0, -14), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                   "recording starts on the next beat" if go else "sing on the beat after GO")
        p.end()
