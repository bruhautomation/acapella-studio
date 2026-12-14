"""Acapella Studio's icons: one small, consistent line-icon set, recoloured to fit where it is used.

    icon("play")                      # the default (theme.TEXT), dimmed automatically when disabled
    icon("record", theme.RECORD)      # a colour of its own
    button.setIcon(icon("loop")); button.setIconSize(QSize(16, 16))

The SVGs in ``icons/<name>.svg`` are Lucide icons (https://lucide.dev, ISC licence: see
``icons/LICENSE-lucide.txt``), saved under Acapella Studio's own names: 24-unit grid, 2-unit round strokes in
``currentColor``. They replace the text glyphs (▶ ■ ● ⟳ ⚙ ▾ ✕ ...) that every font drew differently.
The transport's shapes (play, pause, stop, record) are drawn filled, so they read at a glance.
``icons/qss/`` holds the stylesheet's fixed-colour copies (drop-down chevrons, the checkbox tick).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QIconEngine, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme

FOLDER = Path(__file__).resolve().parent / "icons"

#: Every icon in the set (tests check each one exists and draws).
NAMES = (
    "play", "pause", "stop", "record", "loop", "metronome", "mic", "piano", "drum", "sparkles", "sliders",
    "wand", "layers", "plus", "more", "chevron-down", "chevron-up", "chevron-left", "chevron-right",
    "close", "plugin", "help", "power", "arrow-up", "arrow-down", "headphones", "settings", "voice",
    "rewind", "cpu", "info", "trash", "copy", "pencil", "scissors", "eye", "eye-off", "volume",
    "volume-off", "panel-bottom", "panel-right", "list", "music", "keyboard", "mic-vocal", "check",
    "search", "folder-open", "save", "download", "upload", "undo", "redo", "grip", "waveform", "mixer",
    "maximize", "minimize", "tune", "sections", "zoom-in", "zoom-out", "lock", "unlock", "automation", "flag", "filter", "star",
)

#: Drawn solid rather than as outlines.
FILLED = {"play", "pause", "stop", "record"}


@lru_cache(maxsize=None)
def _svg(name: str) -> str:
    path = FOLDER / f"{name}.svg"
    if not path.exists():
        raise KeyError(f"No icon called {name!r} in {FOLDER}")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=512)
def _renderer(name: str, color: str, filled: bool = False) -> QSvgRenderer:
    text = _svg(name)
    if name in FILLED or filled:
        text = text.replace('fill="none"', 'fill="currentColor"', 1)
    return QSvgRenderer(QByteArray(text.replace("currentColor", color).encode("utf-8")))


class _Engine(QIconEngine):
    """Draws the SVG at whatever size is asked, in the colour for the icon's mode."""

    def __init__(self, name: str, color: str, active: str | None) -> None:
        super().__init__()
        self.name, self.color, self.active = name, color, active

    def _color(self, mode: QIcon.Mode, state: QIcon.State) -> str:
        if mode == QIcon.Mode.Disabled:
            return theme.TEXT_FAINT
        if state == QIcon.State.On and self.active:
            return self.active
        return self.color

    def paint(self, painter: QPainter, rect: QRect, mode: QIcon.Mode, state: QIcon.State) -> None:
        side = min(rect.width(), rect.height())
        target = QRectF(rect.x() + (rect.width() - side) / 2, rect.y() + (rect.height() - side) / 2, side, side)
        _renderer(self.name, self._color(mode, state)).render(painter, target)

    def pixmap(self, size: QSize, mode: QIcon.Mode, state: QIcon.State) -> QPixmap:
        pm = QPixmap(size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.paint(p, QRect(0, 0, size.width(), size.height()), mode, state)
        p.end()
        return pm

    def clone(self) -> QIconEngine:
        return _Engine(self.name, self.color, self.active)


def icon(name: str, color: str | None = None, active: str | None = None) -> QIcon:
    """The named icon in ``color`` (default: the text colour). ``active`` is its colour while a
    checkable button holding it is checked."""
    _svg(name)                         # fail early on a typo
    return QIcon(_Engine(name, color or theme.TEXT, active))


def pixmap(name: str, size: int = 16, color: str | None = None) -> QPixmap:
    return icon(name, color).pixmap(QSize(size, size))


def paint(painter: QPainter, rect, name: str, color: str, filled: bool = False) -> None:
    """Draw an icon straight onto a painter (custom-painted widgets), solid if ``filled`` (a rated star,
    a set flag)."""
    side = min(rect.width(), rect.height())
    target = QRectF(rect.x() + (rect.width() - side) / 2, rect.y() + (rect.height() - side) / 2, side, side)
    _renderer(name, color, filled).render(painter, target)


@lru_cache(maxsize=64)
def pixmap_data_uri(name: str, size: int = 14, color: str | None = None) -> str:
    """The icon as a PNG data URI, for rich text (a QLabel's <img>)."""
    import base64

    from PySide6.QtCore import QBuffer, QIODevice

    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    pixmap(name, size * 2, color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(bytes(data)).decode("ascii")
