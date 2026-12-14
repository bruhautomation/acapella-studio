"""First-use hints: one small coach bubble the first time someone reaches a main feature.

Each bubble is one short line plus its shortcut, points at the feature, and has a close button. It never
shows again once that feature is used or the bubble is closed (``prefs.hints_seen``); Help > Reset hints
brings them all back. Only one shows at a time, never over the tutorial, and only while Acapella Studio is the
active window. Leave the feature before using it and the bubble goes; come back and it is there again.

Anything can say a feature was used with ``hints.used("mixer")``: it is a no-op until the main window
has made its ``HintManager``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QPoint, QPointF, QRect, QSize, Qt, QTimer
from PySide6.QtGui import QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QToolButton, QWidget

from . import theme


@dataclass
class Hint:
    key: str
    text: str                                         # one short line
    keys: str                                         # its shortcut, shown as a keycap ("" for none)
    reached: Callable[[object], bool]                 # window -> is the feature on screen now?
    target: Callable[[object], QRect]                 # window -> what to point at (window coords)
    #: On screen without the user going there (Record, take lanes...): waits its turn, never chains
    #: straight after another bubble. The rest show the moment their tab or panel is opened.
    ambient: bool = False


# ---------------------------------------------------------------------------------------- helpers
def _shown(widget) -> bool:
    return widget is not None and widget.isVisible() and widget.width() > 40 and widget.height() > 20


def _rect(window, widget) -> QRect:
    if not _shown(widget):
        return QRect()
    # width() / height(), not size(): a panel may have its own `size` (the step sequencer's combo box).
    return QRect(widget.mapTo(window, QPoint(0, 0)), QSize(widget.width(), widget.height()))


def _current(window, widget) -> bool:
    """That page is open (a tab, or a page inside the Editor): only then is it visible."""
    return _shown(widget)


def _selected_track(window):
    arrangement = getattr(window, "arrangement", None)
    track_id = arrangement.selected_track_id() if arrangement is not None else None
    return window.studio.project.track_by_id(track_id) if track_id else None


def _first_take_lane(window) -> QRect:
    lanes = window.arrangement.lanes
    for _track, _take, top in lanes.take_lanes():
        scroll = window.arrangement.scroll.viewport()
        y = lanes.mapTo(window, QPoint(0, top)).y()
        view = QRect(scroll.mapTo(window, QPoint(0, 0)), scroll.size())
        if view.top() <= y <= view.bottom() - 20:
            return QRect(view.left() + 40, y, min(260, view.width() - 80), 26)
        break
    return QRect()


def _has_takes(window) -> bool:
    return not _first_take_lane(window).isNull()


def _cowriter(window):
    dock = getattr(window, "cowriter_dock", None)
    if dock is not None and dock.isVisible():
        return dock.widget()          # a page of the right-hand panel
    panel = getattr(window.note_editor, "cowriter", None)
    return panel if _shown(panel) else None


def _cowriter_target(window) -> QRect:
    """Its button (or the panel's title): the panel's own corner is where Accept and Reject sit."""
    panel = _cowriter(window)
    if panel is None:
        return QRect()
    drawer = getattr(window.note_editor, "drawer", None)
    toggle = drawer.buttons.get("cowriter") if drawer is not None else None
    dock = getattr(window, "cowriter_dock", None)
    if (dock is None or panel is not dock.widget()) and _shown(toggle):
        return _rect(window, toggle)
    # Pointing at Accept: over the title the bubble hid the Selected notes / Whole section switch.
    accept = getattr(panel, "accept_button", None)
    if accept is not None and _shown(accept):
        return _rect(window, accept)
    r = _rect(window, panel)
    return QRect(r.left() + 12, r.top(), min(120, r.width() - 24), 26) if not r.isNull() else r


def _sampler_button(window):
    """The selected sampler track's Edit button (it opens the slices and pads), if on screen."""
    track = _selected_track(window)
    if track is None or getattr(getattr(track, "instrument", None), "kind", "") != "sampler":
        return None
    header = window.arrangement.headers.headers.get(track.id)
    button = getattr(header, "plugin_button", None)
    return button if button is not None and button.isVisible() else None


def _resizable_tracks(window) -> QRect:
    headers = window.arrangement.headers.headers
    project = window.studio.project
    if len(project.tracks) < 3:
        return QRect()
    from .arrangement import lane_height

    first = headers.get(project.tracks[0].id)
    if not _shown(first):
        return QRect()
    r = _rect(window, first)
    edge = r.top() + lane_height(project.tracks[0])
    return QRect(r.left() + 20, edge - 3, r.width() - 40, 6)


HINTS: list[Hint] = [
    Hint("record", "Ready? Record a take on the selected track.", "R",
         lambda w: bool(w.studio.project.tracks) and _shown(w.transport.record),
         lambda w: _rect(w, w.transport.record), ambient=True),
    Hint("takes", "Drag across a take to use that stretch.", "Double-click: all of it",
         _has_takes, _first_take_lane, ambient=True),
    Hint("cowriter", "Pick an idea, then Accept to keep it.", "Ctrl+H",
         lambda w: _cowriter(w) is not None, lambda w: _cowriter_target(w)),
    Hint("pitch", "Drag a note blob up or down to retune it.", "Ctrl+Z undoes",
         lambda w: _current(w, w.pitch_editor) and bool(getattr(w.pitch_editor, "clip_id", "")),
         lambda w: _rect(w, w.pitch_editor)),
    Hint("mixer", "Drag a fader to balance the parts.", "Ctrl+Alt+M",
         lambda w: _current(w, w.mixer), lambda w: _rect(w, w.mixer)),
    Hint("effects", "Add an effect to this track's chain.", "Ctrl+K: Effects",
         lambda w: _shown(w.fx_rack) and _selected_track(w) is not None, lambda w: _rect(w, w.fx_rack),
         ambient=True),
    Hint("steps", "Press New, click steps, then drag it into the song.", "F6",
         lambda w: _current(w, w.steps_view), lambda w: _rect(w, w.steps_view)),
    Hint("sampler", "Open it: each pad plays one slice.", "Edit",
         lambda w: _sampler_button(w) is not None,
         lambda w: QRect(_sampler_button(w).mapTo(w, QPoint(0, 0)),
                         QSize(_sampler_button(w).width(), _sampler_button(w).height()))),
    Hint("heights", "Drag a track's bottom edge to resize it.", "Alt: every track",
         lambda w: not _resizable_tracks(w).isNull(), _resizable_tracks, ambient=True),
]
BY_KEY = {h.key: h for h in HINTS}

_manager: "HintManager | None" = None


def used(key: str) -> None:
    """The feature was used: its hint is done for good (and goes, if it is showing)."""
    if _manager is not None:
        _manager.used(key)


# ----------------------------------------------------------------------------------------- bubble
class Bubble(QWidget):
    """A small rounded bubble with a pointer: the line, a keycap and a close button."""

    ARROW = 7
    RADIUS = 9

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("coachBubble")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._has_own_tooltips = True
        self.arrow_up = True
        self.arrow_x = 24
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8 + self.ARROW, 6, 8)
        row.setSpacing(8)
        self.text = QLabel()
        self.text.setStyleSheet(f"color: {theme.TEXT}; background: transparent;")
        self.keys = QLabel()
        self.keys.setStyleSheet(
            f"color: {theme.TEXT_DIM}; background: {theme.BG}; border: 1px solid {theme.LINE};"
            "border-radius: 4px; padding: 1px 6px;")
        self.close_button = QToolButton()
        self.close_button.setText("✕")
        self.close_button.setToolTip("Got it — don't show this again")
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.setAutoRaise(True)
        self.close_button.setStyleSheet(
            f"QToolButton {{ color: {theme.TEXT_FAINT}; border: none; padding: 2px 5px; background: transparent; }}"
            f"QToolButton:hover {{ color: {theme.TEXT}; background: {theme.BG_HOVER}; border-radius: 4px; }}")
        row.addWidget(self.text)
        row.addWidget(self.keys)
        row.addWidget(self.close_button)

    def set_hint(self, hint: Hint) -> None:
        self.text.setText(hint.text)
        self.keys.setText(hint.keys)
        self.keys.setVisible(bool(hint.keys))
        self.adjustSize()

    #: A target taller than this is a whole panel: the bubble sits inside its bottom-right corner,
    #: with no pointer, instead of covering the tabs or controls around it.
    PANEL = 160

    def point_at(self, target: QRect, area: QRect) -> None:
        """Sit under the target (over it when there is no room), pointer on its middle."""
        self.adjustSize()
        if target.height() > self.PANEL:
            self.arrow_up = None
            self.layout().setContentsMargins(12, 8, 6, 8)
            self.adjustSize()
            self.move(target.right() - self.width() - 14, target.bottom() - self.height() - 12)
            self.update()
            return
        width, height = self.width(), self.height()
        below = target.bottom() + 2 + height <= area.bottom()
        self.arrow_up = below
        margins = self.layout().contentsMargins()
        if below:
            margins.setTop(8 + self.ARROW)
            margins.setBottom(8)
        else:
            margins.setTop(8)
            margins.setBottom(8 + self.ARROW)
        self.layout().setContentsMargins(margins)
        self.adjustSize()
        width, height = self.width(), self.height()
        anchor = target.center().x() if target.width() < 2 * width else target.left() + 36
        x = max(area.left() + 6, min(area.right() - width - 6, anchor - 28))
        y = target.bottom() + 2 if below else target.top() - height - 2
        self.arrow_x = max(self.RADIUS + 6, min(width - self.RADIUS - 6, anchor - x))
        self.move(x, max(area.top(), y))
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        a = self.ARROW
        if self.arrow_up is None:                            # inside a panel: no pointer
            path = QPainterPath()
            path.addRoundedRect(QRect(1, 1, self.width() - 2, self.height() - 2), self.RADIUS, self.RADIUS)
            painter.fillPath(path, theme.c(theme.BG_RAISED))
            painter.setPen(QPen(theme.c(theme.ACCENT, 170), 1))
            painter.drawPath(path)
            return
        body =QRect(0, a, self.width() - 1, self.height() - a - 1) if self.arrow_up else \
            QRect(0, 0, self.width() - 1, self.height() - a - 1)
        path = QPainterPath()
        path.addRoundedRect(body.adjusted(1, 1, 0, 0), self.RADIUS, self.RADIUS)
        tip = QPainterPath()
        x = self.arrow_x
        if self.arrow_up:
            tip.moveTo(QPointF(x - a, a + 1))
            tip.lineTo(QPointF(x, 1))
            tip.lineTo(QPointF(x + a, a + 1))
        else:
            bottom = body.bottom()
            tip.moveTo(QPointF(x - a, bottom))
            tip.lineTo(QPointF(x, bottom + a))
            tip.lineTo(QPointF(x + a, bottom))
        tip.closeSubpath()
        path = path.united(tip)
        painter.fillPath(path, theme.c(theme.BG_RAISED))
        painter.setPen(QPen(theme.c(theme.ACCENT, 170), 1))
        painter.drawPath(path)


# ---------------------------------------------------------------------------------------- manager
class HintManager:
    """Watches for each feature's first visit and shows its bubble, one at a time."""

    POLL_MS = 500
    #: Seconds after one bubble goes before an ambient one may show: one at a time, never a chain.
    AMBIENT_GAP = 30.0
    #: Seconds an ambient bubble stays: a passing tip, not a lid over the controls under it (the record
    #: tip sat over + Add track until it was closed). Shown that long, it counts as seen.
    AMBIENT_LIFE = 10.0

    def __init__(self, window) -> None:
        global _manager
        _manager = self
        self.window = window
        self.prefs = window.studio.prefs
        self.bubble = Bubble(window)
        self.bubble.hide()
        self.bubble.close_button.clicked.connect(self.dismiss)
        self.current: Hint | None = None
        self._last_gone = -1e9
        self._shown_at = 0.0
        self.timer = QTimer(window)
        self.timer.setInterval(self.POLL_MS)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    # -- state ------------------------------------------------------------------------------------
    def seen(self) -> set[str]:
        return set(getattr(self.prefs, "hints_seen", []) or [])

    def _mark(self, key: str) -> None:
        seen = self.seen()
        if key in seen:
            return
        seen.add(key)
        self.prefs.hints_seen = sorted(seen)
        self.prefs.save()

    def used(self, key: str) -> None:
        if key not in BY_KEY:
            return
        self._mark(key)
        if self.current is not None and self.current.key == key:
            self._hide()

    def dismiss(self) -> None:
        if self.current is not None:
            self._mark(self.current.key)
        self._hide()

    def reset(self) -> None:
        """Help > Reset hints: every bubble shows again, the next time its feature is reached."""
        self.prefs.hints_seen = []
        self.prefs.save()
        self._hide()
        self._last_gone = -1e9                       # back at once, not after the usual gap

    def _hide(self) -> None:
        if self.current is not None:
            self._last_gone = time.monotonic()
        self.current = None
        self.bubble.hide()

    def _show(self, hint: Hint, target: QRect) -> None:
        self.current = hint
        self._shown_at = time.monotonic()
        self.bubble.set_hint(hint)
        self.bubble.point_at(target, self.window.rect())
        self.bubble.show()
        self.bubble.raise_()

    def _candidate(self, ambient: bool):
        seen = self.seen()
        for hint in HINTS:
            if hint.key in seen or hint.ambient != ambient:
                continue
            try:
                if not hint.reached(self.window):
                    continue
                target = hint.target(self.window)
            except Exception:  # noqa: BLE001 - a hint must never break the window
                continue
            if not target.isNull():
                return hint, target
        return None

    # -- the watch ------------------------------------------------------------------------------
    def _quiet(self) -> bool:
        """Times a bubble would be in the way: the tutorial, a dialog or menu, another app in front."""
        window = self.window
        if getattr(window, "_tour", None) is not None or not window.isVisible() or window.isMinimized():
            return True
        app = QApplication.instance()
        if app.activeModalWidget() is not None or app.activePopupWidget() is not None:
            return True
        return app.activeWindow() is not window

    def tick(self) -> None:
        window = self.window
        if self._quiet():
            self.bubble.hide()
            return
        if self.current is None or self.current.ambient:
            # Just opened a feature: its hint comes first, and moves an ambient one aside (not "seen").
            found = self._candidate(ambient=False)
            if found is not None:
                self.current = None
                self._show(*found)
                return
        if self.current is not None and self.current.ambient                 and time.monotonic() - self._shown_at > self.AMBIENT_LIFE:
            self.dismiss()
            return
        if self.current is not None:
            try:
                reached = self.current.reached(window)
                target = self.current.target(window) if reached else QRect()
            except Exception:  # noqa: BLE001 - a hint must never break the window
                reached, target = False, QRect()
            if not reached or target.isNull():
                self._hide()                       # left before using it: back next time
            else:
                self.bubble.point_at(target, window.rect())
                self.bubble.show()
                self.bubble.raise_()
            return
        if time.monotonic() - self._last_gone < self.AMBIENT_GAP:
            return
        found = self._candidate(ambient=True)
        if found is not None:
            self._show(*found)
