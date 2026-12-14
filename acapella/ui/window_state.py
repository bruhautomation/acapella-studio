"""Window sizes and layouts, remembered: every dialog, floating pane and splitter.

Kept in Acapella Studio's own settings folder as ``window-layout.ini`` (QSettings, INI format) -- not in
preferences.json, so a layout can always be thrown away (View > Reset layout) without touching a
preference.

    install(app)                       # once: every dialog becomes resizable and remembers its place
    remember_splitter(splitter, "editor/chain")    # a splitter: sizes kept, double-click a handle to fold
    reset()                            # forget every saved size and position

What :func:`install` does to each dialog the first time it is shown (message boxes, file pickers,
progress windows and pop-ups are left as Qt makes them):

- a size grip, and no fixed-size layout: it can be resized;
- a minimum height that fits its wrapped text at its minimum width (Qt's own hint does not, so a dialog
  dragged to its smallest cut its explanations in half);
- the size and position it had last time (per dialog class), kept on screen.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QEvent, QObject, QSettings, Qt
from PySide6.QtWidgets import (QApplication, QColorDialog, QDialog, QFileDialog, QInputDialog, QLayout,
                               QMessageBox, QProgressDialog, QSplitter, QWidget)

FILE_NAME = "window-layout.ini"
#: Dialogs Qt sizes itself, or that are pop-ups: left alone.
SKIP = (QMessageBox, QFileDialog, QProgressDialog, QInputDialog, QColorDialog)
WIDGET_MAX = 16777215
#: The most a dialog's minimum may be: what a 1280 x 720 screen (or 1920 x 1080 at 150 %) has room for,
#: under a title bar and above a taskbar.
MAX_MIN_WIDTH, MAX_MIN_HEIGHT = 1240, 640


def path() -> Path:
    from ..core import prefs

    return prefs.settings_dir() / FILE_NAME


def store() -> QSettings:
    return QSettings(str(path()), QSettings.Format.IniFormat)


def key_for(widget: QWidget) -> str:
    return widget.objectName() or type(widget).__name__


def reset() -> None:
    """Forget every saved window size, position and splitter layout."""
    s = store()
    s.clear()
    s.sync()


# ------------------------------------------------------------------------------------------ dialogs
def _managed(w: QObject) -> bool:
    if not isinstance(w, QDialog) or isinstance(w, SKIP):
        return False
    flags = w.windowFlags()
    if flags & Qt.WindowType.Popup == Qt.WindowType.Popup or flags & Qt.WindowType.FramelessWindowHint:
        return False
    return not w.property("windowStateFixed")


def make_resizable(dialog: QDialog) -> None:
    """A size grip, no fixed-size layout, and a minimum that fits its wrapped text."""
    dialog.setSizeGripEnabled(True)
    lay = dialog.layout()
    if lay is not None and lay.sizeConstraint() == QLayout.SizeConstraint.SetFixedSize:
        lay.setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)
    if dialog.minimumSize() == dialog.maximumSize():
        dialog.setMaximumSize(WIDGET_MAX, WIDGET_MAX)
    fit_minimum(dialog)


def fit_minimum(widget: QWidget) -> None:
    """Make the minimum size one at which nothing is cut off. Qt's own hint leaves wrapped text short (and
    its height-for-width sum overestimates nested boxes), so this measures: from the hint, taller in small
    steps until nothing is clipped, then wider if height alone did not do it -- never past what a
    1280 x 720 screen holds."""
    from PySide6.QtCore import QSize

    from . import clipcheck

    lay = widget.layout()
    if lay is None:
        return
    lay.activate()
    least = widget.minimumSizeHint().expandedTo(widget.minimumSize())
    before = widget.size()
    w, h = least.width(), least.height()

    def cut(width: int, height: int) -> bool:
        widget.resize(width, height)
        lay.activate()
        return bool(clipcheck.clipped(widget))

    if cut(w, h):
        while h < MAX_MIN_HEIGHT and cut(w, h):
            h = min(MAX_MIN_HEIGHT, h + 16)
        while w < MAX_MIN_WIDTH and cut(w, h):
            w = min(MAX_MIN_WIDTH, w + 40)
    widget.setMinimumSize(w, h)
    widget.resize(before.expandedTo(QSize(w, h)))
    lay.activate()


def restore(widget: QWidget, group: str = "dialogs") -> bool:
    data = store().value(f"{group}/{key_for(widget)}")
    if not data:
        return False
    ok = widget.restoreGeometry(QByteArray(data) if not isinstance(data, QByteArray) else data)
    keep_on_screen(widget)
    return bool(ok)


def save(widget: QWidget, group: str = "dialogs") -> None:
    s = store()
    s.setValue(f"{group}/{key_for(widget)}", widget.saveGeometry())
    s.sync()


def keep_on_screen(widget: QWidget) -> None:
    """Pull a window back onto the screen it is nearest (a monitor unplugged since, a smaller laptop), and
    no bigger than it."""
    screen = widget.screen() or QApplication.primaryScreen()
    if screen is None:
        return
    room = screen.availableGeometry()
    # The frame counts (title bar, borders): sized by its inside alone, a pane as wide as the screen put
    # its close button off the edge.
    frame = widget.frameGeometry() if widget.isVisible() else widget.geometry()
    extra_w = max(0, frame.width() - widget.width())
    extra_h = max(0, frame.height() - widget.height())
    w = min(widget.width(), room.width() - extra_w)
    h = min(widget.height(), room.height() - extra_h)
    if (w, h) != (widget.width(), widget.height()):
        widget.resize(max(w, widget.minimumWidth()), max(h, widget.minimumHeight()))
        frame = widget.frameGeometry() if widget.isVisible() else widget.geometry()
    x = min(max(frame.x(), room.left()), room.right() - frame.width() + 1)
    y = min(max(frame.y(), room.top()), room.bottom() - frame.height() + 1)
    if (x, y) != (frame.x(), frame.y()):
        widget.move(x, y)


class _Watcher(QObject):
    """App-wide: each dialog made resizable and its geometry restored when first shown, saved when hidden."""

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        kind = event.type()
        if kind == QEvent.Type.Show and _managed(obj) and obj.isWindow():
            if not obj.property("_windowStateDone"):
                obj.setProperty("_windowStateDone", True)
                make_resizable(obj)
                restore(obj)
        elif kind in (QEvent.Type.Hide, QEvent.Type.Close) and _managed(obj) and obj.isWindow() \
                and obj.property("_windowStateDone") and not obj.isMinimized():
            save(obj)
        return False


_watcher: _Watcher | None = None


def install(app: QApplication | None = None) -> None:
    """Once per app: every dialog resizable, its size and place remembered."""
    global _watcher
    app = app or QApplication.instance()
    if app is None or _watcher is not None:
        return
    _watcher = _Watcher(app)
    app.installEventFilter(_watcher)


# ------------------------------------------------------------------------------------------ splitters
class _SplitterHandles(QObject):
    """Double-click a splitter handle: fold the smaller side away, or bring it back."""

    def __init__(self, splitter: QSplitter, key: str) -> None:
        super().__init__(splitter)
        self.splitter, self.key = splitter, key
        self.before: list[int] | None = None

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt naming
        if event.type() == QEvent.Type.MouseButtonDblClick:
            toggle_fold(self.splitter, self)
            return True
        return False


def toggle_fold(splitter: QSplitter, helper=None) -> None:
    sizes = splitter.sizes()
    if len(sizes) < 2:
        return
    helper = helper or splitter.findChild(_SplitterHandles)
    folded = min(sizes) == 0
    if folded and helper is not None and helper.before and min(helper.before) > 0:
        splitter.setSizes(helper.before)
    elif folded:
        total = sum(sizes)
        splitter.setSizes([total * 2 // 3, total - total * 2 // 3])
    else:
        if helper is not None:
            helper.before = sizes
        small = sizes.index(min(sizes))
        out = list(sizes)
        # The folded pane's room goes to its neighbour (for three or more panes this added it to itself
        # and then zeroed it, so the space was lost).
        out[small - 1 if small > 0 else small + 1] += out[small]
        out[small] = 0
        splitter.setSizes(out)
    _save_splitter(splitter, getattr(helper, "key", ""))


def _save_splitter(splitter: QSplitter, key: str) -> None:
    if not key:
        return
    s = store()
    s.setValue(f"splitters/{key}", splitter.saveState())
    s.sync()


def remember_splitter(splitter: QSplitter, key: str) -> bool:
    """Make ``splitter`` foldable (double-click a handle; dragging all the way folds too) and keep its
    sizes under ``key``. Returns whether saved sizes were restored."""
    splitter.setChildrenCollapsible(True)
    splitter.setHandleWidth(max(splitter.handleWidth(), 6))
    helper = _SplitterHandles(splitter, key)
    for i in range(1, splitter.count()):
        handle = splitter.handle(i)
        handle.installEventFilter(helper)
        handle.setToolTip("Drag to resize. Double-click to fold this side away, or bring it back.")
    splitter.splitterMoved.connect(lambda *_a: _save_splitter(splitter, key))
    data = store().value(f"splitters/{key}")
    if data:
        return bool(splitter.restoreState(QByteArray(data) if not isinstance(data, QByteArray) else data))
    return False
