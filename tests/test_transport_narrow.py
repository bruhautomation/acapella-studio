"""The transport bar on a laptop: the tempo and key stay in sight, and nothing is cut off.

At 1366 and 1280 px the bar used to put the tempo and key behind a bare "⋮" (and at 1229 px the
Count-in box was cut off at the edge), so a newcomer could neither see nor set them. Now rarely used
toggles step aside first, behind a labelled More button, and the tempo, key, play controls, the
bar.beat readout and the section never do.

Driven on the real window offscreen: the defect is in what Qt computes from the real layout tree.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QPoint, QRect  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402

LAPTOPS = [(1280, 720), (1366, 768)]


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    studio = Studio(Session.new("Narrow transport"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    win = MainWindow(studio)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def settle(app) -> None:
    for _ in range(8):
        app.processEvents()


def at(window, app, width: int, height: int):
    window.resize(width, height)
    settle(app)
    return window.transport


def shown_rect(widget: QWidget, window) -> QRect:
    return QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())


def assert_in_sight(widget: QWidget, window, name: str) -> None:
    """Visible, inside the window and inside the bar's visible strip (not scrolled away or cut),
    and not squeezed below what its own text needs."""
    bar = window.transport
    assert widget.isVisible(), f"{name} is hidden"
    rect = shown_rect(widget, window)
    assert window.rect().contains(rect), f"{name} at {rect} is outside the window {window.rect()}"
    viewport = bar.strip.viewport()
    view = QRect(viewport.mapTo(window, QPoint(0, 0)), viewport.size())
    assert view.contains(rect), f"{name} at {rect} is cut off by the bar's edge {view}"
    assert widget.width() >= widget.minimumSizeHint().width(), f"{name} is squeezed"


@pytest.mark.parametrize("advanced", [False, True], ids=["simple", "advanced"])
@pytest.mark.parametrize("size", LAPTOPS, ids=lambda s: f"{s[0]}x{s[1]}")
def test_the_tempo_and_key_are_in_sight_and_editable_on_a_laptop(window, qt_app, size, advanced):
    window.transport.set_advanced(advanced)
    bar = at(window, qt_app, *size)
    for name in ("bpm", "key"):
        assert_in_sight(getattr(bar, name), window, name)
    for switch in (bar.simple_mode, bar.advanced_mode):    # beside the strip, so never folded away
        assert switch.isVisible() and window.rect().contains(shown_rect(switch, window))
    if advanced:                                      # the time signature is an Advanced control
        assert_in_sight(bar.song, window, "song")
    else:
        assert not bar.song.isVisible()
    assert "SONG" not in bar._hidden_groups
    assert bar.bpm.isEnabled() and not bar.bpm.isReadOnly()
    assert bar.key.isEnabled() and bar.key.menu() is not None
    assert bar.key.text().endswith(("major", "minor"))
    assert "/" in bar.song.text()


@pytest.mark.parametrize("advanced", [False, True], ids=["simple", "advanced"])
@pytest.mark.parametrize("size", LAPTOPS, ids=lambda s: f"{s[0]}x{s[1]}")
def test_no_transport_control_is_cut_off(window, qt_app, size, advanced):
    """Everything the bar shows is wholly in view: what does not fit steps aside behind More,
    rather than running off the edge (Count-in was cut at 1229 px)."""
    window.transport.set_advanced(advanced)
    bar = at(window, qt_app, *size)
    assert not bar.strip.horizontalScrollBar().isVisible(), "the bar has to be scrolled to see it all"
    controls = {
        "play": bar.play, "stop": bar.stop, "record": bar.record, "practice": bar.practice,
        "rec mode": bar.rec_mode, "punch": bar.punch, "song mode": bar.song_mode, "loop": bar.loop,
        "keys": bar.computer_keys, "position": bar.position, "section": bar.section,
        "bpm": bar.bpm, "tap": bar.tap, "key": bar.key, "song": bar.song, "click": bar.click,
        "click level": bar.click_level, "count-in": bar.count_in_on, "count-in bars": bar.count_in,
        "guide": bar.guide_button, "monitor": bar.monitor, "meters": bar.input_meter,
    }
    for name, widget in controls.items():
        if widget.isVisible():
            assert_in_sight(widget, window, name)
    for name in ("play", "stop", "record", "song mode", "loop", "position", "section"):
        assert_in_sight(controls[name], window, name)
    if bar._hidden_groups:
        more = bar.more
        assert more.isVisible() and more.text() == "More"
        assert window.rect().contains(shown_rect(more, window))
        assert more.toolTip().startswith("More controls")
        # The More button sits beside the strip, never on top of a control.
        more_rect = shown_rect(more, window)
        for name, widget in controls.items():
            if widget.isVisible():
                assert not shown_rect(widget, window).intersects(more_rect), f"More covers {name}"


def test_what_steps_aside_is_in_the_more_menu(window, qt_app):
    bar = at(window, qt_app, 1280, 720)
    assert bar._hidden_groups, "at 1280 px something has to step aside"
    menu = bar.more.menu()
    bar._fill_more(menu)
    texts = " | ".join(a.text() for a in menu.actions())
    names = {"PRACTICE": "Practice", "CLICK": "Click", "COUNT-IN": "Count-in", "PUNCH": "Punch",
             "REC MODE": "Record mode", "KEYS": "computer keyboard", "INPUT": "Monitor",
             "GUIDE": "Guide", "METERS": "Level meters"}
    for group in bar._hidden_groups:
        if group in names:
            assert names[group] in texts, f"{group} hidden but not in More: {texts}"


def test_rarely_used_toggles_step_aside_before_the_click(window, qt_app):
    order = list(window.transport.YIELDING)
    for core in ("SONG", "SECTION", "TRANSPORT"):
        assert core not in order
    assert order.index("GUIDE") < order.index("CLICK")
    assert order.index("KEYS") < order.index("COUNT-IN") < order.index("CLICK") < order.index("PRACTICE")


def test_a_wide_window_needs_no_more_button(window, qt_app):
    bar = at(window, qt_app, 2600, 900)
    assert not bar._hidden_groups and not bar.more.isVisible()


def test_a_switched_on_toggle_stays_in_sight(window, qt_app):
    """Punch on changes what the next take records: it hides behind More only when nothing else is
    left to put away (never before the tempo and key are in sight). 1600 px: wide enough for that
    with the offscreen test fonts, which are wider than the real ones."""
    bar = at(window, qt_app, 1600, 900)
    assert "PUNCH" in bar._hidden_groups or bar.punch.isVisible()
    bar.punch.setChecked(True)
    settle(qt_app)
    assert "PUNCH" not in bar._hidden_groups
    assert_in_sight(bar.punch, window, "punch")
    assert_in_sight(bar.bpm, window, "bpm")
    assert_in_sight(bar.key, window, "key")
    bar.punch.setChecked(False)


def test_the_key_picker_sets_the_songs_key(window, qt_app):
    bar = at(window, qt_app, 1280, 720)
    studio = window.studio
    bar._sync_key_picker()
    bar.key_roots.button(2).click()          # D
    bar.key_minor.click()
    assert (studio.project.score.key_root, studio.project.score.key_mode) == (2, "minor")
    assert bar.key.text() == "D minor"
    studio.session.undo()
    window._refresh_all()
    assert bar.key.text() != "D minor"


def test_the_tempo_box_sets_the_tempo_at_1280(window, qt_app):
    bar = at(window, qt_app, 1280, 720)
    bar.bpm.setValue(97)
    assert window.studio.project.score.tempo_map.bpm_at(0.0) == pytest.approx(97.0)
    assert bar.bpm.text().endswith("BPM")
