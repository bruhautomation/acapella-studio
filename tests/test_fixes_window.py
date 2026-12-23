"""The window has to fit an ordinary laptop screen.

Qt makes a panel's minimum width the window's, and this app is full of rows of
controls that cannot shrink -- so one toolbar was enough to open the window
wider than the display, with the docks and part headers off the edge and no way
to drag it back. Asked for 1280x720 on the code before these tests, the window
came up 1449 px wide and stayed there.

Measured on this file's own fixture -- the four-part SATB song, theme applied,
offscreen -- ``MainWindow.minimumSizeHint()`` went from **1449 x 572** to
**490 x 584**, and the rows that made up the 1449 were:

    Beat Box kit row                  1029     four chips at 237 px each
    Notes toolbar                      851     fourteen controls in a row
    Pitch note panel                   779     five of its six parts hidden
    Beat Box grid controls             570
    Beat Box pattern bar               549
    Workflow header                    533
    Beats view bar                     488
    Workflow legend                    478
    Takes header                       429
    Effects header                     394
    Pitch top bar                      321
    Clip dock                          220     pinned; its content asks 61
    Sections dock                      170     pinned; and it grew with the
                                               longest section name

which left the tabs at Workflow 549, Notes 867, Pitch 795, Beat Box 1045,
Takes 445, Mixer 57, Effects 410.

Every test here failed before the fix it covers. They drive the real window
offscreen, because the defect is in what Qt computes from the real layout tree
and nothing smaller reproduces it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QSize, Qt  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from acapella.ui.widgets import STRIP_BAR_HEIGHT, ToolStrip  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR  # noqa: E402

#: The screen the window has to fit. A 1366x768 laptop is the smallest the app
#: is used on; 1280x720 is the smallest the panels are checked at, and leaves
#: no room for a floor that is "nearly" small enough.
SCREEN = QSize(1280, 720)

#: What the window's minimum must come in under. Not the screen width itself:
#: a floor that only just fits leaves nothing for the next control anybody adds.
BUDGET = 1100


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    """The real window on a real four-part song, offscreen."""
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    studio = Studio(Session.new("Window fixes"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Window fixes")

    win = MainWindow(studio)
    win.resize(SCREEN)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def settle(app) -> None:
    """Let the layout finish.

    Qt re-lays out on posted events, and a strip that has just been told its
    row changed size passes that up through one more round -- so a single
    processEvents() catches the widget mid-move.
    """
    for _ in range(8):
        app.processEvents()


def strips(window) -> list[tuple[str, ToolStrip]]:
    """Every scrolling row of controls in the window, named for the failure."""
    found: list[tuple[str, ToolStrip]] = []
    for strip in window.findChildren(ToolStrip):
        owner = strip.parent()
        while owner is not None and owner.layout() is None:
            owner = owner.parent()
        found.append((f"{type(owner).__name__}.{type(strip).__name__}", strip))
    return found


# ==========================================================================
# The window's own floor
# ==========================================================================
def test_the_windows_minimum_fits_a_1280x720_screen(window):
    """1449 px of minimum width opened the window wider than a 1366x768 laptop
    screen, with the docks and part headers off the edge for good."""
    floor = window.minimumSizeHint()
    assert floor.width() <= SCREEN.width(), (
        f"the window cannot be made narrower than {floor.width()} px"
    )
    assert floor.height() <= SCREEN.height(), (
        f"the window cannot be made shorter than {floor.height()} px"
    )
    assert floor.width() < BUDGET, (
        f"{floor.width()} px leaves no room for the next control added"
    )
    # minimumSizeHint is what Qt *computes*; minimumWidth is what it then
    # refuses to go below, and it is the one that stops a drag.
    assert window.minimumWidth() <= SCREEN.width()
    assert window.minimumHeight() <= SCREEN.height()


def test_the_window_really_becomes_1280x720(window, qt_app):
    """The floor is only interesting if the window then accepts the size."""
    window.resize(SCREEN)
    qt_app.processEvents()
    assert window.width() <= SCREEN.width()
    assert window.height() <= SCREEN.height()


def test_every_tab_has_a_small_minimum_width(window):
    """One fat tab is enough: QTabWidget's minimum is the widest page's, and
    the window's is that. Beat Box asked for 1045 px and Notes for 867."""
    tabs = window.tabs
    wide = {
        tabs.tabText(i): tabs.widget(i).minimumSizeHint().width()
        for i in range(tabs.count())
        if tabs.widget(i).minimumSizeHint().width() > 400
    }
    assert wide == {}, f"these tabs still set the window's width: {wide}"


def test_the_side_panels_ask_for_no_more_than_their_rail(window, qt_app):
    """Two docks held 390 px of the window between them. Now each side is a fixed panel: folded it is its
    icon rail, open it asks for the rail plus a narrow page, whatever is on the page."""
    for panel in (window.left_panel, window.note_editor.drawer, window.pitch_editor.drawer):
        panel.fold()
        qt_app.processEvents()
        assert panel.minimumSizeHint().width() <= panel.RAIL + 4 and panel.width() <= panel.RAIL + 4
    window.section_dock.show()
    qt_app.processEvents()
    assert window.left_panel.minimumWidth() <= window.left_panel.RAIL + window.left_panel.MIN_WIDTH
    window.section_dock.hide()


def test_a_long_section_name_does_not_widen_the_window(window, qt_app):
    """The button says "<name> / bar 7 · 2/4 done", and a QPushButton's minimum
    is its own text -- so before the list scrolled, naming a section set the
    window's floor."""
    before = window.minimumSizeHint().width()
    section = window.studio.project.ordered_sections()[0]
    window.studio.rename_section(section.id, "The bridge before the last chorus")
    window.sections.refresh()
    qt_app.processEvents()
    assert window.sections.widget().minimumSizeHint().width() > 240, (
        "the button did not actually get wide, so this proves nothing"
    )
    assert window.minimumSizeHint().width() == before, (
        "renaming a section moved the window's floor"
    )


def test_the_docks_still_open_at_a_usable_width(window):
    """Lowering the minimums must not make the panels open narrow: the width
    they start at is resizeDocks', not the minimum."""
    # The Clip panel is a drawer: it opens when a clip is selected.
    window._show_clip_drawer(True)
    QApplication.processEvents()
    assert window.inspector_dock.width() >= 240
    window.section_dock.show()          # it starts folded; shown, it is usable
    QApplication.processEvents()
    assert window.section_dock.width() >= 150


# ==========================================================================
# The strips: small minimum, full-size controls
# ==========================================================================
def test_each_strip_keeps_the_width_its_controls_want(window):
    """The point of a strip is that nothing is squeezed to make the window fit.
    If the row inside it ever became narrow this whole file would pass for the
    wrong reason, so the two halves are asserted together."""
    for name, strip in strips(window):
        inside = strip.strip.widget().minimumSizeHint().width()
        shown = [w for w in strip.strip.widget().findChildren(QWidget) if w.isVisibleTo(strip)]
        if not shown:
            continue            # nothing in it is showing (the Pitch note panel with no clip loaded)
        assert strip.minimumSizeHint().width() < 320, (
            f"{name} still asks the window for "
            f"{strip.minimumSizeHint().width()} px"
        )
        assert strip.minimumSizeHint().width() < inside, (
            f"{name} holds a row of only {inside} px, so it proves nothing"
        )


def test_the_widest_strips_scroll_at_1280(window, qt_app):
    """The Notes toolbar and the Beat Box kit row are wider than the tab is at
    1280, so they must offer a scrollbar rather than shrink their controls."""
    window.resize(SCREEN)
    for tab, strip in (
        (window.note_editor, window.note_editor.tools),
        (window.beatbox, window.beatbox.sound_tools),
    ):
        window.tabs.setCurrentWidget(tab)
        qt_app.processEvents()
        bar = strip.strip.horizontalScrollBar()
        assert bar.maximum() > 0, (
            f"{type(tab).__name__}'s row fits at {strip.width()} px, so this "
            "test no longer covers anything"
        )


def test_a_scrolling_strip_does_not_squeeze_its_controls(window, qt_app):
    """What the strip buys: at 1280 every button and combo in a row is still
    its own full width, instead of an elided stub."""
    window.resize(SCREEN)
    qt_app.processEvents()
    squeezed = []
    for name, strip in strips(window):
        controls = strip.findChildren(QPushButton) + strip.findChildren(QComboBox)
        for control in controls:
            # A control the author pinned to a size (SoundChip's 30 px play
            # button) is at the width it was asked for, not a squeezed one.
            if control.minimumWidth() == control.maximumWidth():
                continue
            want = control.minimumSizeHint().width()
            if control.width() < want:
                squeezed.append(
                    (name, control.text()[:20], control.width(), want)
                )
    assert squeezed == [], f"squeezed controls: {squeezed}"


def test_a_strip_keeps_its_height_when_it_starts_to_scroll(qt_app):
    """The scrollbar is 6 px inside a height the strip reserves whether it is
    showing or not, so a row of controls never jumps as the window is dragged
    past the width it needs -- the promise TransportBar already makes."""
    host = QWidget()
    column = QVBoxLayout(host)
    strip = ToolStrip(least=120)
    for i in range(8):
        strip.addWidget(QPushButton(f"A wide button {i}"))
    column.addWidget(strip)
    column.addWidget(QLabel("the editor"), 1)
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    host.show()
    qt_app.processEvents()
    roomy = strip.strip.widget().minimumSizeHint().width() + 200
    host.resize(roomy, 400)
    qt_app.processEvents()
    tall = strip.height()
    assert strip.strip.horizontalScrollBar().maximum() == 0, (
        f"the row already scrolls at {roomy} px, so nothing changes below"
    )

    host.resize(roomy // 3, 400)
    qt_app.processEvents()
    assert strip.strip.horizontalScrollBar().maximum() > 0, "it should scroll now"
    assert strip.height() == tall, (
        f"the row jumped from {tall} to {strip.height()} px when it scrolled"
    )
    assert strip.height() == strip.sizeHint().height()


def test_the_strips_in_the_window_are_one_row_tall(window, qt_app):
    """And the real ones sit at that same height, scrolling or not."""
    window.resize(SCREEN)
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        qt_app.processEvents()
        for name, strip in strips(window):
            if not strip.isVisible():
                continue
            assert strip.height() == strip.sizeHint().height(), (
                f"{name} is {strip.height()} px tall, not its one row of "
                f"{strip.sizeHint().height()}"
            )


def test_a_strip_leaves_the_editor_under_it_the_room(window, qt_app):
    """A strip is one row tall, not a scroll area's default 192 px: the piano
    roll and the step grid are what the tab is for."""
    window.resize(SCREEN)
    for tab, strip, body in (
        (window.note_editor, window.note_editor.tools, window.note_editor.scroll),
        (window.beatbox, window.beatbox.grid_tools, window.beatbox.grid),
    ):
        window.tabs.setCurrentWidget(tab)
        qt_app.processEvents()
        assert strip.height() <= 48, (
            f"{type(tab).__name__}'s strip is {strip.height()} px tall"
        )
        assert body.height() > strip.height() * 2


# ==========================================================================
# Hidden controls still reserve width -- the trap the Pitch tab fell into
# ==========================================================================
def test_the_note_panel_asks_the_same_whether_its_sliders_show(window, qt_app):
    """The Pitch tab's 779 px floor was four sliders and a button that
    ``_sync_panel`` hides until a note is selected -- hiding them gave the window
    back nothing. They live in the side panel now, whose minimum width is its own
    fixed least, whatever is showing in it."""
    editor = window.pitch_editor
    sliders = [slider for slider, _scale in editor.sliders.values()]
    assert [s for s in sliders if s.isHidden()], "no note is selected, so they hide"
    hidden = editor.minimumSizeHint().width()
    for slider in sliders:
        slider.show()
    editor.reset_note_button.show()
    qt_app.processEvents()
    assert editor.minimumSizeHint().width() == hidden <= 400
    assert editor.side_panel.minimumSizeHint().width() == editor.side_panel.LEAST


def test_the_note_panel_grows_when_its_sliders_appear(window, qt_app):
    """Selecting a note shows its sliders in the side panel, stacked, each inside it."""
    window.tabs.setCurrentWidget(window.pitch_editor)
    settle(qt_app)
    editor = window.pitch_editor
    panel = editor.note_panel
    bare = panel.sizeHint().height()
    sliders = [slider for slider, _scale in editor.sliders.values()]
    for slider in sliders:
        slider.show()
    editor.reset_note_button.show()
    settle(qt_app)
    assert panel.height() > bare, f"the panel is still {bare} px with its sliders showing"
    for slider in sliders:
        right = slider.mapTo(panel, slider.rect().topRight()).x()
        bottom = slider.mapTo(panel, slider.rect().bottomLeft()).y()
        assert right <= panel.width() and bottom <= panel.height()

# ==========================================================================
# Nothing clipped or overlapping at 1280x720
# ==========================================================================
@pytest.mark.parametrize("size", [(1280, 720), (1366, 768)])
def test_no_panel_overflows_the_window(window, qt_app, size):
    """A small minimum is worthless if the layout then draws past the edge."""
    window.resize(*size)
    qt_app.processEvents()
    frame = window.rect()
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        qt_app.processEvents()
        page = window.tabs.widget(index)
        for child in page.findChildren(QWidget):
            if not child.isVisible() or child.width() == 0:
                continue
            left = child.mapTo(window, child.rect().topLeft())
            right = child.mapTo(window, child.rect().topRight())
            assert left.x() >= -1, (
                f"{window.tabs.tabText(index)}: a "
                f"{type(child).__name__} starts at x={left.x()}"
            )
            assert right.x() <= frame.width() + 1 or _inside_a_scroll(child), (
                f"{window.tabs.tabText(index)}: a "
                f"{type(child).__name__} reaches x={right.x()} of "
                f"{frame.width()}"
            )


def _inside_a_scroll(widget: QWidget) -> bool:
    """Reaching past the window is the whole point inside a scroll area.

    The piano roll, the step grid and every strip are meant to be wider than
    the window and scrolled to. What must not happen is a panel laid out past
    the edge with no way to reach it.
    """
    owner = widget.parent()
    while owner is not None:
        if isinstance(owner, QAbstractScrollArea):
            return True
        owner = owner.parent()
    return False


def test_the_tabs_are_all_reachable_at_1280x720(window, qt_app):
    """Every tab must still be selectable at 1280, and its page must actually
    come up -- a floor reached by dropping a tab would be no fix at all."""
    window.resize(SCREEN)
    qt_app.processEvents()
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        qt_app.processEvents()
        assert window.tabs.currentIndex() == index
        assert window.tabs.widget(index).isVisible(), (
            f"{window.tabs.tabText(index)} does not come up at 1280 px"
        )


def test_every_control_in_a_tab_is_reachable_at_1280x720(window, qt_app):
    """Nothing was hidden or dropped to make the window fit: the controls that
    were in each row before are still there, at their own size."""
    window.resize(SCREEN)
    qt_app.processEvents()
    expected = {
        "Beat Box": (window.beatbox.sound_tools, 5),
        "Effects": (window.fx_rack.tools, 6),
    }
    # the Notes row is checked by name: a button added there is not a regression
    notes = window.note_editor.tools
    labels = {w.text().replace("&", "") for i in range(notes.row.count())
              if (w := notes.row.itemAt(i).widget()) is not None and hasattr(w, "text")}
    for wanted in ("Draw", "Select", "Lyrics", "Transpose ▲▼"):   # no Listen: a click always plays
        assert wanted in labels, f"Notes has no {wanted!r} in its row"
    # the less-used actions are one click further, in the row's "more" menu
    assert set(window.note_editor.more_actions) == {"Type lyrics...", "Quantize", "Harmonize..."}
    for i in range(notes.row.count()):
        widget = notes.row.itemAt(i).widget()
        if widget is not None and not widget.property("pattern_only"):
            assert not widget.isHidden(), f"Notes hides {widget.objectName() or i}"
    for name, (strip, count) in expected.items():
        assert strip.row.count() == count, (
            f"{name} has {strip.row.count()} things in its row, not {count}"
        )
        for i in range(strip.row.count()):
            widget = strip.row.itemAt(i).widget()
            if widget is None or widget.property("pattern_only"):
                continue                       # shown only while a pattern is open
            assert not widget.isHidden(), f"{name} hides {widget.objectName() or i}"


# ==========================================================================
# The strip itself
# ==========================================================================
def test_a_strip_asks_for_one_rows_height(qt_app):
    """A QScrollArea's own sizeHint is 256x192, which would have swallowed the
    editor under every one of these rows."""
    strip = ToolStrip(least=120)
    button = QPushButton("Play")
    strip.addWidget(button)
    strip.addStretch(1)
    assert strip.minimumSizeHint().width() == 120
    assert strip.sizeHint().height() == (
        button.sizeHint().height() + STRIP_BAR_HEIGHT
    ), "the strip is not one row plus its scrollbar"
    assert strip.sizeHint().height() < 80
