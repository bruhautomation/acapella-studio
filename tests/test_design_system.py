"""The design system: tokens, the theme's root rules, and the icon set."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")

from acapella.ui import theme  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def _rule(selector: str) -> str:
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", theme.STYLESHEET)
    return m.group(1) if m else ""


def test_no_blanket_background_on_every_widget():
    # It painted a grey strip behind every label and checkbox in a dialog.
    first = theme.STYLESHEET.split("QWidget {", 1)[1].split("}", 1)[0]
    assert "background" not in first
    assert theme.BG_DEEP in _rule("QMainWindow, QDialog, QWizard")


def test_a_checked_radio_is_a_round_dot_not_a_square():
    rule = _rule("QRadioButton::indicator:checked")
    assert "radio_on.svg" in rule and "border-radius: 8px" in rule
    assert "4px solid" not in rule                     # the thick border Qt drew square
    assert (Path(theme.ICONS) / "radio_on.svg").exists()


def test_tokens_form_the_agreed_scales():
    assert (theme.FONT_CAPTION, theme.FONT_BODY, theme.FONT_LABEL, theme.FONT_PANEL, theme.FONT_WINDOW,
            theme.FONT_READOUT) == (11, 12, 14, 16, 20, 28)
    assert (theme.SPACE_XS, theme.SPACE_S, theme.SPACE_M, theme.SPACE_L, theme.SPACE_XL) == (4, 8, 12, 16, 24)
    assert (theme.HEIGHT_S, theme.HEIGHT_M, theme.HEIGHT_L) == (24, 28, 36)
    assert (theme.RADIUS_CONTROL, theme.RADIUS_PANEL) == (4, 8)


def test_violet_is_not_used_for_slider_fills():
    assert theme.ACCENT not in _rule("QSlider::sub-page:horizontal")


def test_every_icon_exists_and_draws(qapp):
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QIcon

    from acapella.ui import icons

    for name in icons.NAMES:
        pm = icons.icon(name, theme.RECORD).pixmap(QSize(20, 20))
        img = pm.toImage()
        painted = sum(img.pixelColor(x, y).alpha() > 0 for x in range(20) for y in range(20))
        assert painted > 8, name
    # disabled icons are dimmed, not the normal colour
    ic = icons.icon("play", theme.RECORD)
    on = ic.pixmap(QSize(20, 20), QIcon.Mode.Normal).toImage().pixelColor(10, 10)
    off = ic.pixmap(QSize(20, 20), QIcon.Mode.Disabled).toImage().pixelColor(10, 10)
    assert on.name().lower() == theme.RECORD.lower() and off.name().lower() == theme.TEXT_FAINT.lower()
    with pytest.raises(KeyError):
        icons.icon("no-such-icon")


def test_plugin_buttons_use_the_icon_not_glyphs(qapp):
    from acapella.ui.controls import plugin_open_button

    b = plugin_open_button("⚙ Open plugin window ▸")
    assert b.text() == "Open plugin window" and not b.icon().isNull()
    assert b.property("role") == "plugin"


def test_effect_rows_never_overlap(qapp):
    from PySide6.QtWidgets import QSizePolicy

    from acapella.core.model import FxSlot
    from acapella.ui import fx_rack

    w = fx_rack.SlotWidget(FxSlot(name="gate"), 48000)
    w.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
    w.resize(fx_rack.SLOT_MAX_WIDTH, w.sizeHint().height())
    w.show()
    qapp.processEvents()
    rows = sorted((c.geometry() for c in w.body.children() if hasattr(c, "isVisible") and c.isWidgetType()
                   and c.isVisible()), key=lambda r: r.top())
    for a, b in zip(rows, rows[1:]):
        assert a.bottom() < b.top(), (a, b)
