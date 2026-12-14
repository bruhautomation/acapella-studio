"""The redesigned window: the contextual Editor with its effects chain, Tab / Esc on the bottom zone, the Clip
drawer, and the Patterns bar that only shows where patterns can go."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    studio = Studio(Session.new("Zone"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Zone")
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    win = MainWindow(studio)
    win.resize(1600, 900)
    win.show()
    win._refresh_all()
    qt_app.processEvents()
    yield win, studio
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def test_the_editor_follows_the_selection(window, qt_app):
    win, studio = window
    win.tabs.setCurrentWidget(win.note_editor)
    beat = studio.add_beat_track()
    win._refresh_all()
    win._track_selected(beat.id)
    assert win.tabs.currentWidget() is win.beatbox            # a beat track: its patterns
    keys = studio.add_instrument_track("Keys")
    win._refresh_all()
    win._track_selected(keys.id)
    assert win.tabs.currentWidget() is win.note_editor        # an instrument: its notes
    assert not win.editor.available(win.pitch_editor)         # nothing sung to tune
    voice = studio.project.tracks[0]
    win._track_selected(voice.id)
    clip = studio.project.clips_on(voice.id)[0]
    win._clip_selected(clip.id)
    assert win.tabs.currentWidget() is win.pitch_editor       # a sung clip: its pitch
    assert win.pitch_editor.clip_id == clip.id
    assert win.fx_rack.target_id == voice.id                  # the chain underneath is the track's


def test_the_old_tab_api_still_opens_each_editor(window):
    win, _studio = window
    for editor in (win.note_editor, win.pitch_editor, win.beatbox, win.fx_rack, win.mixer):
        win.tabs.setCurrentWidget(editor)
        assert win.tabs.currentWidget() is editor
    assert win.tabs.indexOf(win.pitch_editor) == win.tabs.indexOf(win.note_editor) == \
        win.tabs.indexOf(win.editor)


def test_esc_folds_the_zone_and_opening_an_editor_unfolds_it(window, qt_app):
    win, _studio = window
    win.tabs.setCurrentWidget(win.mixer)
    tall = win.tabs.height()
    QTest.keyClick(win.tabs, Qt.Key.Key_Escape)
    qt_app.processEvents()
    assert win._bottom_collapsed and win.tabs.height() < 60 < tall
    win.tabs.setCurrentWidget(win.note_editor)
    qt_app.processEvents()
    assert not win._bottom_collapsed and win.tabs.height() > 60


def test_tab_switches_editor_and_mixer_but_not_in_text_fields(window, qt_app):
    win, _studio = window
    win.tabs.setCurrentWidget(win.note_editor)
    win.arrangement.lanes.setFocus()
    qt_app.processEvents()
    assert win._tab_toggles_mixer(win.arrangement.lanes)
    win._toggle_mixer()
    assert win.tabs.currentWidget() is win.mixer
    win._toggle_mixer()
    assert win.tabs.currentWidget() is win.note_editor
    name = win.arrangement.headers.headers[_studio.project.tracks[0].id].name   # a QLineEdit
    assert not win._tab_toggles_mixer(name)


def test_a_clips_settings_are_the_pitch_editors_tools(window, qt_app):
    """There is no Clip panel of its own: a double-click (or Clip settings...) opens the Pitch editor on
    the clip, with its Tools drawer (timing, level, fades) at the right edge."""
    win, studio = window
    win._zone_chosen(win.note_editor)
    assert win.inspector_dock.isHidden()
    clip = studio.project.clips[0]
    win.pitch_editor.panel_button.setChecked(False)
    win.arrangement.clipActivated.emit(clip.id)
    qt_app.processEvents()
    assert win.tabs.currentWidget() is win.pitch_editor and win.pitch_editor.clip_id == clip.id
    assert not win.inspector_dock.isHidden() and not win.pitch_editor.drawer.folded
    assert win.inspector_dock.widget() is win.pitch_editor.side_panel


def test_the_patterns_bar_shows_only_where_patterns_go(window, qt_app):
    win, studio = window
    bar = win.arrangement.pattern_bar
    win._track_selected(studio.project.tracks[0].id)          # a vocal track
    bar.update_visibility()
    assert bar.isHidden()
    beat = studio.add_beat_track()
    win._refresh_all()
    win._track_selected(beat.id)
    bar.update_visibility()
    assert not bar.isHidden()
    assert bar.hint.toolTip() and not bar.hint.text()         # the how-to is behind the "?"


def test_sections_start_closed(window):
    win, _studio = window
    assert win.section_dock.isHidden()


def test_the_arrangement_is_as_tall_as_its_lanes_and_the_editor_gets_the_rest(window, qt_app):
    win, _studio = window
    win._split_applied = False
    win._apply_default_split()
    for _ in range(5):
        qt_app.processEvents()
    top, bottom = win.splitter.sizes()
    total = top + bottom
    assert top >= int(total * win.ARRANGEMENT_MIN_SHARE) - 2
    assert top <= max(win._arrangement_content_height(), int(total * win.ARRANGEMENT_MIN_SHARE)) + 2


def test_a_dragged_split_is_the_users(window, qt_app):
    win, studio = window
    win._split_dragged()                                     # what splitterMoved calls
    total = sum(win.splitter.sizes())
    bottom = win.tabs.minimumSizeHint().height() + 40          # a size the zone can really take
    win.splitter.setSizes([total - bottom, bottom])
    for _ in range(5):
        qt_app.processEvents()
    before = win.splitter.sizes()
    studio.add_track("Tenor 2")
    win._refresh_all()
    for _ in range(5):
        qt_app.processEvents()
    assert win.splitter.sizes() == before                    # adding a track does not re-fit it
