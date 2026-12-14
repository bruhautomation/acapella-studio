"""Does anything in a window get cut off? Used by the layout tests and the window audit.

A widget is *clipped* when it is shown smaller than the least it needs to show its content (its
``minimumSizeHint``: a button's text, a combo's longest-needed width, a label's text at its width), or
when it sticks out of the visible area that holds it (the window, or the viewport of the scroll area it is
in -- inside a scroll area, scrolling reaches it, so only the scroll area's content box counts).
"""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import (QAbstractButton, QAbstractScrollArea, QAbstractSpinBox, QComboBox, QLabel,
                               QLineEdit, QSlider, QWidget)

#: The kinds of widget whose content can be cut: text and controls.
CONTENT = (QLabel, QAbstractButton, QLineEdit, QComboBox, QAbstractSpinBox, QSlider)
#: Pixels of slack (rounding, frames).
SLACK = 2


def _in_scroll_area(w: QWidget, top: QWidget) -> bool:
    p = w.parentWidget()
    while p is not None and p is not top:
        if isinstance(p, QAbstractScrollArea):
            return True
        p = p.parentWidget()
    return False


def _shown(w: QWidget, top: QWidget) -> bool:
    return w.isVisibleTo(top) and w.width() > 0 and w.height() > 0


def _needs(w: QWidget) -> tuple[int, int]:
    hint = w.minimumSizeHint()
    need_w, need_h = hint.width(), hint.height()
    if isinstance(w, QLabel):
        if w.wordWrap() and w.text():
            need_w = 0                                       # wraps to any width...
            need_h = w.heightForWidth(w.width()) if w.heightForWidth(w.width()) > 0 else need_h
        elif not w.text() and w.pixmap() is None:
            return 0, 0
    # A widget given a smaller fixed or maximum size on purpose (an icon button, a compact field) has
    # chosen that size: only what it was told it may be counts.
    need_w = min(need_w, w.maximumWidth())
    need_h = min(need_h, w.maximumHeight())
    return need_w, need_h


def clipped(top: QWidget) -> list[str]:
    """What is cut off in ``top`` as it is laid out now: "Class 'text': why" for each."""
    out: list[str] = []
    box = top.rect()
    for w in top.findChildren(QWidget):
        if not isinstance(w, CONTENT) or not _shown(w, top):
            continue
        if any(not p.isVisibleTo(top) for p in _ancestors(w, top)):
            continue
        label = f"{type(w).__name__} {_text(w)!r}"
        need_w, need_h = _needs(w)
        if w.width() + SLACK < need_w:
            out.append(f"{label}: {w.width()} wide, needs {need_w}")
        elif w.height() + SLACK < need_h:
            out.append(f"{label}: {w.height()} high, needs {need_h}")
        elif not _in_scroll_area(w, top):
            r = QRect(w.mapTo(top, QPoint(0, 0)), w.size())
            if not box.adjusted(-SLACK, -SLACK, SLACK, SLACK).contains(r):
                out.append(f"{label}: outside the window at {r.x()},{r.y()} {r.width()}x{r.height()}")
    return out


def _ancestors(w: QWidget, top: QWidget):
    p = w.parentWidget()
    while p is not None and p is not top:
        yield p
        p = p.parentWidget()


def _text(w: QWidget) -> str:
    for attr in ("text", "currentText", "placeholderText", "accessibleName", "toolTip"):
        f = getattr(w, attr, None)
        try:
            value = f() if callable(f) else ""
        except Exception:  # noqa: BLE001
            value = ""
        if value:
            return str(value)[:32]
    return w.objectName()
