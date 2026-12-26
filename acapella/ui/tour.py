"""The quick tour: ten coach marks on the real window, one short line each.

Shown the first time Acapella Studio opens (until prefs.tour_seen), and any time from Help > Quick tour. The
hands-on lessons (ui/lessons.py, Help > Learn Acapella Studio, F1) go further; the tour's last stop points at them. Each
stop dims everything but the control it is about. "Learn more" opens two or three lines more on that
stop; the main path stays one line a stop. Skip ends it at any stop; "Don't show again" (on by default)
decides whether it comes back next time. "Open the demo song" loads Harmony Road (acapella/demo_song.py),
which has something to try at every stop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from . import theme

#: Coach marks in the main path. Everything a first song needs, and no more.
MAX_STEPS = 10


@dataclass
class Step:
    title: str
    text: str                                    # one short line
    more: str                                    # "Learn more": a few lines, optional reading
    target: Callable[[object], object]           # window -> QWidget, QRect (window coords) or None
    prepare: Callable[[object], None] | None = None


# ------------------------------------------------------------------------------------------ targets
def _widget_rect(window, widget) -> QRect:
    if widget is None or not widget.isVisible():
        return QRect()
    top_left = widget.mapTo(window, widget.rect().topLeft())
    return QRect(top_left, widget.size())


def _menu_rect(window, title: str) -> QRect:
    bar = window.menuBar()
    for action in bar.actions():
        if action.text().replace("&", "") == title:
            r = bar.actionGeometry(action)
            return QRect(bar.mapTo(window, r.topLeft()), r.size())
    return QRect()


def _tab_rect(window, page) -> QRect:
    """The tab for ``page`` in the one row of editor tabs (Notes, Pitch, ... | Mixer) on the divider bar."""
    switch = getattr(window, "section_switch", None)
    if switch is None:
        return QRect()
    b = switch.buttons.get(page) or (switch.mixer if window.tabs.pane_of(page) is window.mixer_pane else None)
    if b is None or not b.isVisible():
        return QRect()
    return QRect(b.mapTo(window, b.rect().topLeft()), b.size())


def _lead_track(window):
    """The track the demo is about: the first one with takes (the lead), else the first track."""
    project = window.studio.project
    for track in project.tracks:
        if any(t.track_id == track.id for t in project.takes):
            return track
    return project.tracks[0] if project.tracks else None


def _select_lead(window) -> None:
    track = _lead_track(window)
    if track is not None:
        window.arrangement._select_track(track.id)


def _takes_pill(window):
    track = _lead_track(window)
    header = window.arrangement.headers.headers.get(track.id) if track is not None else None
    pill = getattr(header, "takes_pill", None)
    return pill if pill is not None and pill.isVisible() else header


def _a_clip(window) -> QRect:
    """The lead's first clip on the lanes, in window coordinates (the lanes themselves if there is none)."""
    lanes = window.arrangement.lanes
    track = _lead_track(window)
    clips = window.studio.project.clips_on(track.id) if track is not None else []
    rect = lanes.rect_of(clips[0]) if clips else None
    view = window.arrangement.scroll.viewport()
    if rect is None or rect.isNull():
        return _widget_rect(window, view)
    top_left = lanes.mapTo(window, rect.topLeft())
    shown = QRect(view.mapTo(window, view.rect().topLeft()), view.size())
    return QRect(top_left, rect.size()).intersected(shown) or _widget_rect(window, view)


def _show_editor(window, page) -> None:
    _select_lead(window)
    window._expand_bottom()
    if page is window.note_editor:
        window._show_notes()
    else:
        window.tabs.setCurrentWidget(page)


def _harmonize(window):
    editor = window.note_editor
    button = getattr(editor, "harmonize_button", None)
    if button is not None and button.isVisible():
        return button
    return getattr(editor, "more_button", None) or editor


def _cowriter(window):
    """The Co-writer button in the Notes toolbar (the old ... menu if this build has none)."""
    drawer = getattr(window.note_editor, "drawer", None)
    button = drawer.buttons.get("cowriter") if drawer is not None else None
    if button is not None and button.isVisible():
        return button
    return _harmonize(window)


def _effects(window):
    """Where plug-ins go: the Free plugins screen's button if this build has one, else the effects chain."""
    for name in ("free_plugins_button", "plugins_button"):
        button = getattr(window, name, None)
        if button is not None and button.isVisible():
            return button
    rack = getattr(window, "fx_rack", None)
    add = getattr(rack, "add_button", None)
    if add is not None and add.isVisible():
        return add
    return rack or window.editor


def _show_chain(window) -> None:
    """Effects live in the Mixer, under its strips. The tour folds the chain away again when it ends (on a
    laptop an open chain left the Mixer with no room for its faders)."""
    window._expand_bottom()
    pane = getattr(window, "mixer_pane", None)
    toggle = getattr(pane, "chain_toggle", None)
    if toggle is not None and not toggle.isChecked():
        window._tour_opened_chain = True
    window.tabs.setCurrentWidget(window.fx_rack)


def _free_plugins_menu(window) -> str:
    """Where the Free plugins screen is, in menu words ("" if this build has none)."""
    for menu_action in window.menuBar().actions():
        menu = menu_action.menu()
        if menu is None:
            continue
        for action in menu.actions():
            if "free plugin" in action.text().replace("&", "").lower():
                return f"{menu_action.text().replace('&', '')} > {action.text().replace('&', '')}"
    return ""


def _learn_button(window):
    """The Learn page's icon in the left sidebar (the Help menu if this build has none)."""
    panel = getattr(window, "left_panel", None)
    button = panel.buttons.get("learn") if panel is not None else None
    if button is not None and button.isVisible():
        return button
    return _menu_rect(window, "Help")


def steps(window) -> list[Step]:
    free = _free_plugins_menu(window)
    plugins_more = ("Built-in effects always work, on any computer. VST3 plug-ins you have installed appear "
                    "in each track's Add effect list" + (f"; {free} finds good free ones." if free else "."))
    return [
        Step("Welcome to Acapella Studio", "Press ▶ to play, ■ to stop, or Space.",
             "Acapella Studio records a cappella: one track per voice, all sung by you. Space plays and stops; "
             "click the bar numbers at the top to move, or drag along them to choose a part to loop or record "
             "(Alt+drag to scrub). Shift+Space plays from the mouse. P plays the section you are in, "
             "L loops it. The demo song's loop region is its chorus.",
             lambda w: w.transport.play),
        Step("Record", "Press ● to record from the orange line.",
             "The orange line is the playhead. Record arms the selected track for you and counts you in. "
             "Shift+P sets a punch-in: only the red range on the ruler is recorded. The demo's lead has "
             "a punch-in over bars 17 and 18.",
             lambda w: w.transport.record),
        Step("Takes", "Sing it again, then keep the best take.",
             "Every try is a take, in its own lane. Rate takes with stars, double-click one in its lane "
             "to use all of it, or drag across a lane to use just that stretch (comping). Ctrl+Up / Ctrl+Down "
             "swaps the take under the playhead. The demo's lead is comped from three takes and a punch-in.",
             _takes_pill, _select_lead),
        Step("Notes and pitch", "Notes shows the written part; Pitch, your singing.",
             "Notes is a piano roll for the written parts. Pitch shows each sung note as a blob: drag it "
             "to retune, or tune a whole section with Ctrl+T.",
             lambda w: _tab_rect(w, w.note_editor) or w.section_switch,
             lambda w: _show_editor(w, w.note_editor)),
        Step("Co-writer", "Get harmony ideas, hear them, keep one.",
             "Co-writer: Harmonize, Continue, Bassline and more. Three ideas appear as see-through notes; "
             "press Play to hear one and Accept to keep it. Song > Arrange my melody... builds a whole "
             "arrangement in a style. The demo's five voices were arranged this way.",
             _cowriter, lambda w: _show_editor(w, w.note_editor)),
        Step("Bring in a song", "File: open sheet music, MIDI or the library.",
             "PDF, MusicXML and MIDI scores become one track per voice, notes and words included, "
             "ready to sing over. File > Song library... has free pieces to start from.",
             lambda w: _menu_rect(w, "File")),
        Step("Effects", "In the Mixer, under the faders: each track's effects.",
             plugins_more + " The demo sends its voices to a Hall reverb and an Echo.",
             _effects, _show_chain),
        Step("Vocal tools", "Right-click a recording for vocal tools.",
             "Align to pulls a take onto another's timing; Double (ADT) makes a doubled lead; "
             "Breaths finds them and turns them down. The demo's Lead double was made this way.",
             _a_clip, _select_lead),
        Step("Mix", "The Mixer: volume and left/right for each track.",
             "Tab switches editor and mixer. In Advanced mode, a track's automation button draws volume, pan or "
             "any effect's knob over time: the demo's Keys fade in for the chorus.",
             lambda w: _tab_rect(w, w.mixer) or w.section_switch,
             lambda w: (w._expand_bottom(), w.tabs.setCurrentWidget(w.mixer))),
        Step("Learn by doing", "New to recording? Start the lessons here (F1).",
             "Learn, in the sidebar, has eight short hands-on lessons: find your way around, record, keep "
             "the best of each take (comping), fix a line, tune, harmonize, mix and export. Each waits "
             "while you try it. Stuck any time? Ctrl+K finds any command by name, and Help > Glossary "
             "explains every word.",
             _learn_button, lambda w: w.left_panel.open("learn") if "learn" in w.left_panel.pages else None),
    ][:MAX_STEPS]


class Tour(QWidget):
    """An overlay over the main window, one stop at a time."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self.window_ = window
        self.items = steps(window)
        self.index = 0
        self._hole = QRect()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setGeometry(window.rect())
        # Before anything below runs the event loop (go() does): a maximize handled in there was missed.
        window.installEventFilter(self)
        self.card = QWidget(self)
        self.card.setObjectName("tourCard")
        self.card.setStyleSheet(
            f"#tourCard{{background:{theme.BG_RAISED};border:1px solid {theme.ACCENT};"
            f"border-radius:{theme.RADIUS_PANEL}px;}}")
        box = QVBoxLayout(self.card)
        box.setContentsMargins(theme.SPACE_L, theme.SPACE_M, theme.SPACE_L, theme.SPACE_M)
        box.setSpacing(theme.SPACE_S)
        head = QHBoxLayout()
        self.title = QLabel("")
        self.title.setProperty("role", "title")
        head.addWidget(self.title)
        head.addStretch(1)
        self.counter = QLabel("")
        self.counter.setProperty("role", "caption")
        head.addWidget(self.counter)
        box.addLayout(head)
        self.text = QLabel("")
        self.text.setWordWrap(True)
        self.text.setMinimumWidth(320)
        self.text.setMaximumWidth(360)
        box.addWidget(self.text)
        self.more = QLabel("")
        self.more.setWordWrap(True)
        self.more.setMaximumWidth(360)
        self.more.setProperty("role", "caption")
        self.more.hide()
        box.addWidget(self.more)
        self.learn = QPushButton("Learn more")
        self.learn.setProperty("role", "ghost")
        self.learn.setCheckable(True)
        self.learn.setToolTip("A few more lines on this stop (optional)")
        self.learn.toggled.connect(self._toggle_more)
        self.demo = QPushButton("Open the demo song")
        self.demo.setProperty("role", "ghost")
        self.demo.setToolTip("Load Harmony Road, a short song that has something to try at every stop "
                             "(a fresh copy: change it freely)")
        self.demo.clicked.connect(self._open_demo)
        self.lessons = QPushButton("Hands-on lessons")
        self.lessons.setProperty("role", "ghost")
        self.lessons.setToolTip("New to recording? Short lessons that walk you through recording, comping, "
                                "tuning and mixing on the real window, one step at a time")
        self.lessons.clicked.connect(self._open_lessons)
        links = QHBoxLayout()
        links.addWidget(self.learn)
        links.addWidget(self.demo)
        links.addWidget(self.lessons)
        links.addStretch(1)
        box.addLayout(links)
        row = QHBoxLayout()
        self.never = QCheckBox("Don't show this tour at startup")
        self.never.setChecked(True)
        self.never.setToolTip("Leave this ticked and the tutorial will not open by itself next time "
                              "(Help > Quick tour always shows it)")
        row.addWidget(self.never)
        row.addStretch(1)
        self.skip = QPushButton("Skip")
        self.skip.setToolTip("End the tour now (Help > Quick tour shows it again)")
        self.skip.setProperty("role", "ghost")
        self.skip.clicked.connect(self.finish)
        self.back = QPushButton("Back")
        self.back.setToolTip("Go back to the previous stop")
        self.back.clicked.connect(lambda: self.go(self.index - 1))
        self.next = QPushButton("Next")
        self.next.setProperty("role", "primary")
        self.next.setToolTip("Go on to the next stop")
        self.next.setDefault(True)
        self.next.clicked.connect(lambda: self.go(self.index + 1))
        for b in (self.skip, self.back, self.next):
            row.addWidget(b)
        box.addLayout(row)
        self.go(0)
        self.show()
        self.raise_()
        self.setFocus()
        # Follow the window, whatever moves it. Sized once from window.rect(), the overlay kept the
        # size the window had when the tour opened: started minimized and then maximized, or moved to
        # a screen with another resolution or scaling, the dimming covered only part of the window.
        handle = window.windowHandle()
        if handle is not None:
            handle.screenChanged.connect(lambda _s: self._refit())

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        from PySide6.QtCore import QEvent

        if obj is self.window_ and event.type() in (
                QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.WindowStateChange,
                QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal):
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, self._refit)
        return False

    def _refit(self) -> None:
        if getattr(self, "_finished", False):      # not "is it window._tour": during __init__ it is not yet
            return
        if self.geometry() != self.window_.rect():
            self.setGeometry(self.window_.rect())
        self._hole = self.target_rect()             # the controls may have moved with the window
        self._place_card()
        self.update()

    # -- the demo
    def _is_demo(self) -> bool:
        from .. import demo_song

        return self.window_.studio.project.name == demo_song.TITLE

    def _open_demo(self) -> None:
        opener = getattr(self.window_, "open_demo_song", None)
        if opener is None:
            return
        self.hide()                                   # the progress (and any save question) shows clearly
        try:
            opener()
        finally:
            if self.window_._tour is self:
                self.setGeometry(self.window_.rect())
                self.show()
                self.raise_()
                self.go(self.index)

    def _open_lessons(self) -> None:
        """The Learn page instead of the rest of the tour."""
        window = self.window_
        self.never.setChecked(True)
        self.finish()
        opener = getattr(window, "show_lessons", None)
        if opener is not None:
            opener()

    # -- stops
    def target_rect(self) -> QRect:
        try:
            target = self.items[self.index].target(self.window_)
        except Exception:  # noqa: BLE001 - a missing control never breaks the tutorial: the card centres
            target = None
        if isinstance(target, QRect):
            rect = target
        elif isinstance(target, QWidget):
            rect = _widget_rect(self.window_, target)
        else:
            rect = QRect()
        return rect.adjusted(-4, -4, 4, 4) if not rect.isNull() else QRect()

    def go(self, index: int) -> None:
        if index >= len(self.items):
            self.finish()
            return
        if self.geometry() != self.window_.rect():
            self.setGeometry(self.window_.rect())
        self.index = max(0, index)
        item = self.items[self.index]
        if item.prepare is not None:
            try:
                item.prepare(self.window_)
            except Exception:  # noqa: BLE001
                pass
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()      # the window catches up (a new song's headers, a tab just shown)
        if self.geometry() != self.window_.rect():  # ... including a maximize that happened just now
            self.setGeometry(self.window_.rect())
        self.title.setText(item.title)
        self.text.setText(item.text)
        self.more.setText(item.more)
        self.learn.blockSignals(True)
        self.learn.setChecked(False)
        self.learn.blockSignals(False)
        self.learn.setVisible(bool(item.more))
        self.more.hide()
        self.demo.setVisible(not self._is_demo())
        # On an empty song most stops have nothing to point at: the demo is the way through.
        empty = not self.window_.studio.project.tracks
        self.demo.setText("Open the demo song (recommended)" if empty else "Open the demo song")
        if self.demo.property("role") != ("primary" if empty else "ghost"):
            self.demo.setProperty("role", "primary" if empty else "ghost")
            self.demo.style().unpolish(self.demo)
            self.demo.style().polish(self.demo)
        self.counter.setText(f"{self.index + 1} of {len(self.items)}")
        self.back.setEnabled(self.index > 0)
        self.next.setText("Done" if self.index == len(self.items) - 1 else "Next")
        self._hole = self.target_rect()
        self._place_card()
        self.update()

    def _toggle_more(self, on: bool) -> None:
        self.more.setVisible(on)
        self._place_card()

    def _place_card(self) -> None:
        self.card.adjustSize()
        rect = self._hole
        card = self.card.sizeHint()
        x = min(max(10, rect.left()), self.width() - card.width() - 10)
        below = rect.bottom() + 12
        y = below if below + card.height() < self.height() - 10 else max(10, rect.top() - card.height() - 12)
        if rect.isNull():
            x, y = (self.width() - card.width()) // 2, (self.height() - card.height()) // 2
        elif rect.height() > self.height() // 2:          # a big area: the card beside it, not over it
            y = max(10, min(rect.top() + 20, self.height() - card.height() - 10))
        self.card.setGeometry(x, y, card.width(), card.height())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRect(self.rect())
        hole = self._hole
        if not hole.isNull():
            spot = QPainterPath()
            spot.addRoundedRect(hole, 8, 8)
            path = path.subtracted(spot)
        painter.fillPath(path, QColor(0, 0, 0, 165))
        if not hole.isNull():
            painter.setPen(QPen(theme.c(theme.ACCENT), 3))
            painter.drawRoundedRect(hole, 8, 8)
        painter.end()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._hole = self.target_rect()
        self._place_card()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.finish()
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.go(self.index + 1)
        elif event.key() == Qt.Key.Key_Left:
            self.go(self.index - 1)

    def finish(self) -> None:
        """End the tutorial (Done, Skip or Esc). "Don't show again" decides whether it opens by itself next
        time; finishing every stop always counts as seen."""
        prefs = self.window_.studio.prefs
        seen = self.never.isChecked() or self.index >= len(self.items) - 1
        if bool(getattr(prefs, "tour_seen", False)) != seen:
            prefs.tour_seen = seen
            prefs.save()
        self._finished = True
        if getattr(self.window_, "_tour_opened_chain", False):
            self.window_._tour_opened_chain = False
            pane = getattr(self.window_, "mixer_pane", None)
            if pane is not None and hasattr(pane, "show_chain"):
                pane.show_chain(False)
        self.window_.removeEventFilter(self)
        self.hide()
        self.deleteLater()
        self.window_._tour = None
