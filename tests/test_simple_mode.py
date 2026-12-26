"""Simple and Advanced mode, toggles that read as on or off, choosing a stretch of the song by dragging,
and showing only what the selected track and the connected microphone can use."""
from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.audio.devices import DeviceInfo, separate_inputs  # noqa: E402
from acapella.core.model import PartRole  # noqa: E402
from acapella.core.prefs import Preferences, settings_path  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import ADVANCED_COMMANDS, MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402

LEFT = Qt.MouseButton.LeftButton


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path):
    studio = Studio(Session.new("Simple"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    win = MainWindow(studio)
    win.resize(1920, 1000)
    win.show()
    settle(qt_app)
    yield win
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def settle(app) -> None:
    for _ in range(8):
        app.processEvents()


def device(name: str, channels: int, api: str = "Windows WASAPI") -> DeviceInfo:
    return DeviceInfo(0, name, api, channels, 0, 48000.0, 0.0, 0.0)


def drag(widget, x0: int, x1: int, y: int) -> None:
    QTest.mousePress(widget, LEFT, Qt.KeyboardModifier.NoModifier, QPoint(x0, y))
    QTest.mouseMove(widget, QPoint((x0 + x1) // 2, y))
    QTest.mouseMove(widget, QPoint(x1, y))
    QTest.mouseRelease(widget, LEFT, Qt.KeyboardModifier.NoModifier, QPoint(x1, y))


# -------------------------------------------------------------------- defaults
def test_the_click_and_monitor_start_off(window):
    assert not window.transport.click.isChecked()
    assert not window.transport.monitor.isChecked()


def test_the_old_defaults_are_switched_off_once():
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"click_enabled": True, "monitor_enabled": True, "click_gain_db": -3.0}))
    prefs = Preferences.load()
    assert not prefs.click_enabled and not prefs.monitor_enabled
    assert prefs.click_gain_db == -3.0
    prefs.click_enabled = True                       # switched on by hand: kept from here on
    prefs.save()
    assert Preferences.load().click_enabled


def test_a_song_saved_with_the_old_defaults_opens_with_them_off(tmp_path):
    session = Session.new("Old")
    session.project.settings.click_enabled = session.project.settings.monitor_enabled = True
    session.save(tmp_path / "Old")
    saved = next(p for p in session.folder.iterdir() if p.is_file() and '"hearing_defaults"' in p.read_text())
    assert Session.open(session.folder).project.settings.click_enabled      # chosen since: kept
    data = json.loads(saved.read_text())
    del data["settings"]["hearing_defaults"]
    saved.write_text(json.dumps(data))
    settings = Session.open(session.folder).project.settings
    assert not settings.click_enabled and not settings.monitor_enabled


# --------------------------------------------------------------------- toggles
@pytest.mark.parametrize("name", ["click", "monitor", "punch"])
def test_a_toggle_fills_when_it_is_on(window, qt_app, name):
    """The strip's own stylesheet used to blank every button's fill, so only an outline changed."""
    button = getattr(window.transport, name)

    def fill() -> str:
        settle(qt_app)
        return button.grab().toImage().pixelColor(4, button.height() // 2).name()

    button.setChecked(False)
    assert fill() == theme.BG_RAISED.lower()
    button.setChecked(True)
    assert fill() == theme.TOGGLE_ON.lower()


def test_a_click_leaves_no_focus_outline_but_the_tab_key_does(window, qt_app):
    window.activateWindow()
    click = window.transport.click
    click.setFocus(Qt.FocusReason.MouseFocusReason)
    settle(qt_app)
    assert not click.property("kbfocus")
    click.clearFocus()
    click.setFocus(Qt.FocusReason.TabFocusReason)
    settle(qt_app)
    if click.hasFocus():                              # offscreen may not give the window focus
        assert click.property("kbfocus")


# ----------------------------------------------------------- Simple / Advanced
def test_simple_mode_puts_the_extras_away_and_advanced_brings_them_back(window, qt_app):
    bar = window.transport
    window.resize(2600, 1000)                         # wide enough that nothing goes into More
    settle(qt_app)
    extras = (bar.song, bar.tap, bar.click_level, bar.count_in, bar.guide_button, bar.rec_mode)
    basics = (bar.play, bar.record, bar.punch, bar.loop, bar.bpm, bar.key, bar.click, bar.monitor, bar.count_in_on,
              bar.computer_keys, bar.keyboard_map)
    menus = {name: window._commands[name][1] for name in ADVANCED_COMMANDS}

    assert bar.simple_mode.isChecked() and not any(w.isVisible() for w in extras)
    assert all(w.isVisible() for w in basics)
    assert not any(window._commands[n][0] in menu.actions() for n, menu in menus.items())
    before = window._commands["Song > Co-writer"][1].actions()

    QTest.mouseClick(bar.advanced_mode, LEFT)
    settle(qt_app)
    assert all(w.isVisible() for w in extras + basics)
    assert all(window._commands[n][0] in menu.actions() for n, menu in menus.items())
    assert window._commands["Song > Co-writer"][1].actions()[0].text() == "Tempo, time signature and &key..."
    assert Preferences.load().advanced_mode

    QTest.mouseClick(bar.simple_mode, LEFT)
    settle(qt_app)
    assert not any(w.isVisible() for w in extras)
    assert window._commands["Song > Co-writer"][1].actions() == before


def test_a_hidden_command_keeps_its_key(window):
    action = window._commands["Song > Tempo, time signature and key..."][0]
    assert action in window.actions() and action.isEnabled() and action.isVisible()


def test_simple_mode_still_shows_an_unusual_record_mode(window, qt_app):
    bar = window.transport
    window.studio.set_session_setting("record_mode", "replace")
    bar.refresh()
    bar._fit_groups()
    assert bar.rec_mode.isVisible(), "the next take would mute the old one with nothing to say so"


# ------------------------------------------------------------ choosing a stretch
def test_a_drag_on_the_ruler_chooses_a_stretch_and_a_click_lets_it_go(window, qt_app):
    view, ruler = window.arrangement, window.arrangement.ruler
    drag(ruler, ruler.x_of(8), ruler.x_of(16), 18)
    assert view.time_range == (pytest.approx(8.0), pytest.approx(16.0))
    assert view.range_bar.isVisible() and view.range_bar.label.text() == "Bars 3–4"
    assert window.studio.position_beat == pytest.approx(8.0, abs=0.01)

    QTest.mouseClick(ruler, LEFT, Qt.KeyboardModifier.NoModifier, QPoint(ruler.x_of(4) + 1, 18))
    assert view.time_range is None and not view.range_bar.isVisible()
    assert window.studio.position_beat == pytest.approx(4.0, abs=0.1)


def test_a_drag_across_empty_tracks_chooses_a_stretch_too(window):
    view, lanes = window.arrangement, window.arrangement.lanes
    y = lanes.lane_rects()[0][1] + 20
    drag(lanes, lanes.x_of(12), lanes.x_of(20), y)
    assert view.time_range == (pytest.approx(12.0), pytest.approx(20.0))


def test_clicking_a_section_chooses_its_stretch(window):
    section = window.studio.project.ordered_sections()[0]
    ruler = window.arrangement.ruler
    x = (ruler.x_of(section.start_beat) + ruler.x_of(section.end_beat)) // 2
    QTest.mouseClick(ruler, LEFT, Qt.KeyboardModifier.NoModifier, QPoint(x, ruler.height() - 14))
    assert window.arrangement.time_range == (section.start_beat, section.end_beat)


def test_punch_records_the_chosen_stretch_not_the_last_one(window):
    studio, ruler = window.studio, window.arrangement.ruler
    studio.set_punch_range(0.0, 4.0, enabled=False)
    drag(ruler, ruler.x_of(8), ruler.x_of(16), 18)
    window.transport.punch.click()
    assert studio.punch_range() == (pytest.approx(8.0), pytest.approx(16.0))
    drag(ruler, ruler.x_of(20), ruler.x_of(24), 18)          # Punch already on: it follows
    assert studio.punch_range() == (pytest.approx(20.0), pytest.approx(24.0))


def test_record_this_part_arms_the_track_and_records_only_that(window, monkeypatch):
    studio, view = window.studio, window.arrangement
    asked = []
    monkeypatch.setattr(window, "_prepare_to_record", lambda: asked.append(True) or True)
    monkeypatch.setattr(studio, "start_recording", lambda *a, **k: asked.append(k))
    drag(view.ruler, view.ruler.x_of(8), view.ruler.x_of(16), 18)
    view.range_bar.record.click()
    assert asked == [True, {"punch": (pytest.approx(8.0), pytest.approx(16.0))}]
    assert view.time_range is None


def test_loop_this_part_loops_it(window):
    view = window.arrangement
    drag(view.ruler, view.ruler.x_of(8), view.ruler.x_of(16), 18)
    view.range_bar.loop.click()
    assert window.studio.playback.loop_range == (pytest.approx(8.0), pytest.approx(16.0))
    assert window.transport.loop.isChecked()


# ------------------------------------------------------------------ what fits
@pytest.mark.parametrize("name,channels,api,expected", [
    ("Microphone (Yeti Stereo Microphone)", 2, "Windows WASAPI", 1),
    ("Yeti Stereo Microphone", 2, "Core Audio", 1),
    ("MacBook Pro Microphone", 1, "Core Audio", 1),
    ("Headset (WH-1000XM4)", 1, "Windows WASAPI", 1),
    ("Analogue 1 + 2 (Focusrite USB Audio)", 2, "Windows WASAPI", 2),
    ("Microphone (Scarlett 2i2 USB)", 2, "Windows WASAPI", 2),
    ("Focusrite USB ASIO", 4, "ASIO", 4),
    ("Microphone (Some Mixer 8)", 8, "Windows WASAPI", 8),
])
def test_only_separate_sockets_count_as_inputs(name, channels, api, expected):
    assert separate_inputs(device(name, channels, api)) == expected


def test_the_input_box_shows_only_when_there_is_a_choice(window):
    studio = window.studio
    track = studio.project.tracks[0]
    header = window.arrangement.headers.headers[track.id]
    studio.engine._input_device = device("Microphone (Yeti Stereo Microphone)", 2)
    header.refresh()
    assert header.input.isHidden()
    studio.engine._input_device = device("Analogue 1 + 2 (Focusrite USB Audio)", 2)
    header.refresh()
    assert not header.input.isHidden()
    assert [header.input.itemText(i) for i in range(header.input.count())] == ["Mic", "In 1", "In 2"]
    studio.set_track_input(track.id, 1)              # chosen, then the interface is unplugged
    studio.engine._input_device = device("Microphone (Yeti Stereo Microphone)", 2)
    header.refresh()
    assert not header.input.isHidden() and header.input.currentText() == "In 2"


def test_a_singing_track_offers_no_beatbox(window):
    editor, studio = window.pitch_editor, window.studio
    track = studio.project.tracks[0]
    from acapella.core.model import Clip

    clip = Clip(track_id=track.id, start_beat=0.0)
    studio.project.clips.append(clip)
    editor.load(clip.id)
    assert editor.beats_button.isHidden() and editor.view_mode == "notes"
    track.role = PartRole.VOCAL_PERCUSSION
    editor.load(clip.id)
    assert not editor.beats_button.isHidden()


def test_a_sung_part_has_no_instrument_lanes(window):
    buttons = window.note_editor.lanes.buttons
    assert not buttons["velocity"].isHidden()
    assert all(b.isHidden() for key, b in buttons.items() if key != "velocity")
