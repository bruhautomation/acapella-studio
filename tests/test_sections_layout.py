"""The window as fixed sections: Arrange on top, one bottom section that is the Editor or the Mixer, a
folding panel at each side, bold grips on every divider, and nothing that floats or detaches.

From the user's direction (Dec 2026): "I do not want snap out windows. Things on the left or right should
stay there... The mixer/effects wouldn't be shown at the same time as the editors... I see punch in / out
markers when not active."
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDockWidget  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    w.resize(1600, 950)
    w.show()
    QApplication.processEvents()
    yield w
    w.close()


def settle(n: int = 5) -> None:
    for _ in range(n):
        QApplication.processEvents()


def test_three_sections_and_nothing_floats(window):
    assert not window.findChildren(QDockWidget)
    assert window.columns.widget(0) is window.left_panel
    assert window.columns.widget(1) is window.splitter
    assert window.columns.count() == 2                      # no right-hand column: the song reaches the edge
    assert window.splitter.widget(0) is window.arrangement and window.splitter.widget(1) is window.tabs
    assert window.tabs.tabBar().isHidden()
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["Editor", "Mixer"]


def test_one_row_of_tabs_chooses_each_editor_and_the_mixer(window):
    """Notes, Pitch, Beat Box, Steps and the Mixer are one row of equal tabs: no Editor / Mixer switch
    over a second row of editor tabs."""
    tabs = window.zone_tabs
    assert tabs.buttons[window.note_editor].isChecked() and not window._mixer_showing()
    assert window.editor.head.isHidden()
    tabs.mixer.click()
    settle()
    assert window._mixer_showing() and tabs.mixer.isChecked()
    assert window.mixer.isVisibleTo(window) and not window.note_editor.isVisibleTo(window)
    assert not window.fx_rack.isVisibleTo(window)       # folded until a strip's FX button asks for it
    tabs.buttons[window.pitch_editor].click()
    settle()
    assert window.tabs.currentWidget() is window.pitch_editor and tabs.buttons[window.pitch_editor].isChecked()
    window._toggle_mixer()                             # Tab
    settle()
    assert window._mixer_showing() and tabs.mixer.isChecked()
    window._toggle_mixer()
    settle()
    assert window.tabs.currentWidget() is window.pitch_editor and not window.fx_rack.isVisibleTo(window)


def test_effects_open_in_the_mixer_on_their_track(window):
    track = window.studio.add_track("Lead")
    window._refresh_all()
    window._show_fx("track", track.id)
    settle()
    assert window._mixer_showing() and window.fx_rack.target_id == track.id
    assert not window.mixer_pane.chain.isHidden()


def test_the_divider_folds_the_bottom_section_to_its_bar_and_back(window):
    total = sum(window.splitter.sizes())
    window._collapse_bottom()
    settle()
    assert window._bottom_collapsed and window.splitter.sizes()[1] <= 1
    assert window.divider.isVisible() and window.section_switch.isVisible()
    window.section_switch.mixer.click()                # choosing a half on the folded bar opens it
    settle()
    assert not window._bottom_collapsed and window.splitter.sizes()[1] > window.BOTTOM_FOLD_AT
    # dragged down to a sliver and let go: it folds
    window.splitter.setSizes([total - 40, 40])
    window._divider_released()
    assert window._bottom_collapsed
    window.divider.doubleClicked.emit()
    settle()
    assert not window._bottom_collapsed


def test_the_bottom_section_can_be_dragged_smaller_than_its_editor(window):
    """The divider used to stop dead at the piano roll's floor."""
    assert window.tabs.minimumHeight() <= 1
    assert window.tabs.minimumSizeHint().height() > 100     # the editor does have a floor of its own


def test_side_panels_fold_to_a_rail_and_unfold(window):
    left = window.left_panel
    assert left.folded and left.width() <= left.RAIL + 2
    assert {"sections", "claude", "history"} <= set(left.buttons)   # one sidebar holds all three
    assert not window.columns.handle(1).isEnabled()        # no grip beside a folded rail
    left.buttons["sections"].click()
    settle()
    assert not left.folded and window.section_dock.isVisible()
    assert left.width() >= left.RAIL + left.MIN_WIDTH and window.columns.handle(1).isEnabled()
    left.buttons["sections"].click()                        # its own icon again: fold
    settle()
    assert left.folded and window.section_dock.isHidden()
    left.chevron.click()                                    # the chevron unfolds to the last page
    settle()
    assert window.section_dock.isVisible()
    assert "progress" not in left.buttons                   # the Progress board is gone (round 8)


def test_a_page_opens_wide_enough_for_itself(window):
    window._arrange_cowriter()
    settle()
    page = window.cowriter_dock.widget()
    drawer = window.note_editor.drawer
    assert window.tabs.currentWidget() is window.note_editor and not drawer.folded
    assert drawer.body.width() >= page.minimumSizeHint().width()


def test_the_layout_is_kept_and_an_old_dock_layout_is_not_restored(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    w.show()
    w.section_dock.show()
    w._show_mixer()
    settle()
    w.close()
    saved = json.loads(w.studio.prefs.window_state)
    assert saved["panels"]["left"]["open"] == "sections" and saved["bottom"] == "mixer"
    assert "main" not in saved                              # no dock state any more
    _app, w2 = build_app(["test"])
    w2._confirm_discard = lambda: True
    try:
        w2.show()
        settle()
        assert w2.section_dock.isVisible() and w2._mixer_showing()
    finally:
        w2.close()
    # a layout saved by the old, docked window: nothing of it is applied, the panels start folded
    w2.studio.prefs.window_state = json.dumps({"main": "AAAA", "split": "AAAA"})
    w2.studio.prefs.save()
    _app, w3 = build_app(["test"])
    w3._confirm_discard = lambda: True
    try:
        w3.show()
        settle()
        assert w3.left_panel.folded and not w3._split_restored
    finally:
        w3.close()


def test_every_divider_has_a_grip(window):
    from acapella.ui.sections_layout import DividerBar, GripHandle

    assert isinstance(window.splitter.handle(1), DividerBar)
    assert isinstance(window.columns.handle(1), GripHandle)
    assert isinstance(window.mixer_pane.split.handle(1), GripHandle)
    assert isinstance(window.note_editor.roll_split.handle(1), GripHandle)
    assert window.columns.handleWidth() >= 8 and window.splitter.handleWidth() >= 24
    assert window.columns.opaqueResize()                    # the panes follow the mouse while dragging


def test_punch_markers_only_show_while_punch_is_on(window):
    studio = window.studio
    studio.add_track("Lead")
    window._refresh_all()
    studio.set_punch_range(4.0, 8.0, enabled=False)
    ruler = window.arrangement.ruler
    x = ruler.x_of(4.0)
    assert ruler.punch_edge_at(x, 2) is None                # off: no marker to see or grab
    studio.set_punch_enabled(True)
    assert ruler.punch_edge_at(x, 2) == "in"
