"""The keyboard map: every shortcut is on it, it follows changed keys, a key pressed in it only looks
itself up, and the note keys play from it while Keys is on."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QFontMetricsF  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.computer_keys import ALL_KEYS  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import keyboard_map as km  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402

CTRL = Qt.KeyboardModifier.ControlModifier


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    studio = Studio(Session.new("Keyboard map"))
    win = MainWindow(studio)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    win.transport.computer_keys.setChecked(False)
    studio.engine.close()
    studio.session._dirty = False
    win.close()


@pytest.fixture
def shown(window, qt_app):
    window.transport.keyboard_map.click()
    shown = window._keyboard_map
    QTest.qWaitForWindowActive(shown)
    qt_app.processEvents()
    return shown


def test_map_button_right_click_and_f3_open_and_close_it(window, qt_app):
    bar = window.transport
    bar.keyboard_map.click()
    shown = window._keyboard_map
    assert shown.isVisible()
    bar.computer_keys.customContextMenuRequested.emit(QPoint(2, 2))
    assert not shown.isVisible()
    window._commands["Help > Keyboard map"][0].trigger()
    assert shown.isVisible()
    QTest.qWaitForWindowActive(shown)
    QTest.keyClick(shown, Qt.Key.Key_F3)
    assert not shown.isVisible()


@pytest.mark.parametrize("scheme", ["Acapella Studio", "FL Studio", "Ableton Live"])
def test_every_shortcut_is_on_the_picture(window, shown, scheme):
    window.studio.prefs.shortcut_scheme = scheme
    window.apply_shortcuts()
    caps = shown.picture.cap_rects()
    texts = {b.text for found in shown.picture.by_key.values() for b in found}
    for (cap, mods), found in shown.picture.by_key.items():
        assert cap in caps, f"{found[0].keys} ({found[0].text}) has no key on the picture"
        assert shown.layers.button(shown._layer_id(mods)) is not None
    for command, (action, *_rest) in window._commands.items():
        if not action.shortcut().isEmpty():
            assert command.rstrip(".").partition(" > ")[2] in texts
    assert ALL_KEYS <= set(caps)


def test_short_labels_name_real_commands(window):
    commands = {c.rstrip(".") for c in window._commands}
    assert set(km.SHORT) <= commands, set(km.SHORT) - commands


def test_the_keys_do_not_overlap_and_stay_inside(shown):
    rects = list(shown.picture.cap_rects().items())
    for i, (cap, rect) in enumerate(rects):
        assert shown.picture.rect().toRectF().contains(rect), cap
        for other, second in rects[i + 1:]:
            assert not rect.intersects(second), f"{cap} covers {other}"


def test_labels_fit_their_keys(shown):
    """No label on a key is cut off at the size the window opens with."""
    picture = shown.picture
    picture.resize(picture.sizeHint())
    tall = next(iter(picture.cap_rects().values())).height()
    size = tall / km.ROW_HIGH
    metrics = QFontMetricsF(picture._font(size * .175))
    for (cap, mods), found in picture.by_key.items():
        rect = picture.cap_rects()[cap]
        height = tall - size * (.14 + .31) - (size * .17 if len({b.where for b in found}) == 1 and found[0].where else 0)
        lines = km.wrap(found[0].short, metrics, rect.width() - size * .18, height)
        assert "…" not in "".join(lines), f"{found[0].keys}: {lines}"


def test_a_changed_key_and_single_keys_off_show_at_once(window, shown):
    def does(cap, mods=0):
        return [b.text for b in shown.picture.by_key.get((cap, mods), [])]

    assert does("R") == ["Record"]
    window.studio.prefs.shortcuts = {"Transport > Record": "F9"}
    window.apply_shortcuts()
    assert does("R") == [] and does("F9") == ["Record"]
    window.studio.prefs.shortcuts = {"(setting) single-key shortcuts": "off"}
    window.apply_shortcuts()
    assert does("R") == [] and does("L") == [] and does("Space") == ["Play / pause"]


def test_a_key_pressed_in_it_is_looked_up_not_run(window, shown, monkeypatch):
    ran = []
    for command, (action, *_rest) in window._commands.items():
        action.triggered.connect(lambda _=False, c=command: ran.append(c))
    QTest.keyClick(shown, Qt.Key.Key_R)
    assert "Record" in shown.detail.text() and shown.picture.current == "R"
    QTest.keyClick(shown, Qt.Key.Key_Space)
    QTest.keyClick(shown, Qt.Key.Key_Tab)
    assert shown.picture.current == "Tab" and shown.isVisible()
    QTest.keyPress(shown, Qt.Key.Key_Control, CTRL)
    assert shown.picture.layer == CTRL.value
    QTest.keyPress(shown, Qt.Key.Key_S, CTRL)
    assert shown.detail.text().find("Save") < shown.detail.text().find("Split clips")
    QTest.keyRelease(shown, Qt.Key.Key_Control)
    assert shown.picture.layer == 0
    assert ran == []
    QTest.keyClick(shown, Qt.Key.Key_Escape)
    assert not shown.isVisible()


def test_the_note_keys_are_marked_and_play_from_the_map(window, shown, monkeypatch):
    played = []
    monkeypatch.setattr(window.studio, "keyboard_note",
                        lambda pitch, velocity=100, on=True: played.append((pitch, on)) or "")
    picture = shown.picture
    assert [c for c in picture.cap_rects() if picture.shows_note(c)] and picture.note_label("A") == "C4"
    assert {c for c in picture.cap_rects() if picture.shows_note(c)} == set(ALL_KEYS)
    assert not picture.notes_on
    shown.play_notes.click()
    assert window.transport.computer_keys.isChecked() and picture.notes_on
    QTest.keyPress(shown, Qt.Key.Key_A)
    assert played == [(60, True)] and "A" in picture.keyboard.held
    QTest.keyRelease(shown, Qt.Key.Key_A)
    assert played == [(60, True), (60, False)]
    QTest.keyClick(shown, Qt.Key.Key_X)
    assert picture.note_label("A") == "C5"
    assert [what for _k, what, _w in shown.lines_for("L")][0] == "Play D6"
    assert "Loop section" not in [what for _k, what, _w in shown.lines_for("L")]
    shown._show_layer(CTRL.value)
    assert not picture.shows_note("A")            # Ctrl+A is still a shortcut
    window.transport.computer_keys.setChecked(False)
    assert not shown.play_notes.isChecked()
