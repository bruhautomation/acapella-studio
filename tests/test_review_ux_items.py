"""Usability items from a review: the glossary, the unsaved mark in the title, single-key shortcuts,
the Clip panel's Clip actions, hit targets and names, and the empty piano roll's hint."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    yield w
    w._timer.stop()
    w.studio.session._dirty = False
    w.close()


@pytest.fixture()
def clip_window(tmp_path, monkeypatch):
    """A saved song with one sung clip on its first track."""
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow
    from tests.test_clip_edit import SR, add_audio, make

    app = QApplication.instance() or QApplication(["test"])
    theme.apply(app)
    studio = make(tmp_path)
    t = np.arange(int(SR * 2.0)) / SR
    _take, clip = add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    win = MainWindow(studio)
    win._confirm_discard = lambda: True
    win._refresh_all()
    yield win, clip
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def _help_action(window, text):
    help_menu = window.menuBar().actions()[-1].menu()
    return next(a for a in help_menu.actions() if a.text().replace("&", "") == text)


# ---------------------------------------------------------------------------- 1. glossary
def test_help_glossary_lists_the_apps_words_and_searches(window):
    from acapella.ui.glossary import TERMS

    action = _help_action(window, "Glossary")
    assert action.toolTip() and action.toolTip() != action.text()
    words = " ".join(w.lower() for w, _d in TERMS)
    for needed in ("take", "clip", "track", "section", "comp", "punch in", "overdub", "count-in",
                   "metronome", "quantize", "snap", "pitch correction", "bus", "send", "effect", "freeze",
                   "bounce", "stems", "guide notes", "monitor", "latency", "buffer size", "sample rate",
                   "midi", "mpe", "velocity", "vst3", "sampler", "pattern", "automation", "lufs",
                   "normalise", "track group"):
        assert needed in words, needed
    for word, meaning in TERMS:
        assert meaning.endswith(".") and meaning.count(". ") <= 1, word     # one or two sentences
    action.trigger()
    glossary = window.glossary
    assert glossary.isVisible() and not glossary.isModal()
    glossary.search.setText("punch")
    assert [w for w, _d in glossary.matches("punch")] == ["Punch in"]
    assert "Punch in" in glossary.view.toPlainText() and "Bounce" not in glossary.view.toPlainText()
    glossary.search.setText("zzz")
    assert "No word matches" in glossary.view.toPlainText()
    glossary.close()


# ---------------------------------------------------------------------------- 2. unsaved mark
def test_the_title_names_the_song_and_marks_unsaved_changes(window, tmp_path):
    studio = window.studio
    window._tick()
    assert window.windowTitle() == "Untitled Song - Acapella Studio"
    studio.add_track("Lead")                          # an edit that sends no "project" event of its own
    window._tick()
    assert window.windowTitle() == "Untitled Song* - Acapella Studio"
    studio.save_project(tmp_path / "Harmony Road")
    studio.project.name = "Harmony Road"
    window._tick()
    assert window.windowTitle() == "Harmony Road - Acapella Studio"
    studio.add_track("Bass")
    window._tick()
    assert window.windowTitle() == "Harmony Road* - Acapella Studio"
    assert studio.undo()                              # back to the saved state: no mark
    window._tick()
    assert window.windowTitle() == "Harmony Road - Acapella Studio"


# ---------------------------------------------------------------------------- 3. single-key shortcuts
def test_single_key_shortcuts_can_be_turned_off(window):
    from acapella.ui import shortcuts

    record = window._commands["Transport > Record"][0]
    assert record.shortcut().toString() == "R"
    prefs = window.studio.prefs
    prefs.shortcuts = {shortcuts.SINGLE_KEYS_PREF: "off"}
    window.apply_shortcuts()
    keys = {cmd: entry[0].shortcut().toString() for cmd, entry in window._commands.items()}
    assert keys["Transport > Record"] == "" and keys["Transport > Metronome"] == ""
    assert keys["Transport > Loop section"] == "" and keys["Edit > Mute / unmute clips"] == ""
    assert keys["Transport > Play / pause"] == "Space" and keys["Transport > Stop"] == "Return"
    assert keys["File > New song"] == "Ctrl+N" and keys["Transport > Punch on / off"] == "Shift+P"
    prefs.shortcuts = {}
    window.apply_shortcuts()
    assert record.shortcut().toString() == "R"


def test_the_shortcuts_dialog_has_the_setting_and_reset_keeps_it():
    from acapella.ui import shortcuts

    app = QApplication.instance() or QApplication(["test"])
    assert app is not None
    dialog = shortcuts.ShortcutsDialog({"Transport > Record": "R"}, "Acapella Studio", {})
    assert dialog.single_keys.isChecked() and dialog.single_keys.toolTip()
    assert "Single-key shortcuts" in dialog.single_keys.text()
    dialog.single_keys.setChecked(False)
    assert not shortcuts.single_keys_on(dialog.overrides)
    dialog.set_key("Transport > Record", "Ctrl+R")
    dialog._reset()                                    # forgets typed keys, not the tick box
    assert dialog.overrides == {shortcuts.SINGLE_KEYS_PREF: "off"}
    dialog.single_keys.setChecked(True)
    assert dialog.overrides == {}
    assert shortcuts.is_single_key("r") and shortcuts.is_single_key("0")
    assert not any(shortcuts.is_single_key(k) for k in ("Space", "Return", "Shift+R", "Ctrl+N", "F2", "Del"))
    dialog.close()


def test_record_from_the_key_says_how_to_stop(window, monkeypatch):
    studio = window.studio
    monkeypatch.setattr(window, "_toggle_record", lambda: setattr(studio, "_recording_context", object()))
    try:
        window._record_command()
        assert window.statusBar().currentMessage() == "Recording. Press R or Space to stop."
    finally:
        studio._recording_context = None


# ---------------------------------------------------------------------------- 4. clip actions
def test_the_clip_panel_shows_the_clips_menu(clip_window):
    win, clip = clip_window
    inspector = win.inspector
    inspector.set_clip("")
    assert not inspector.actions_button.isEnabled()
    assert inspector.actions_button.toolTip() == "Select a clip first"
    assert inspector.clip_actions_menu() is None
    win.arrangement.lanes.select([clip.id])
    inspector.set_clip(clip.id)
    assert inspector.actions_button.isEnabled() and inspector.actions_button.toolTip() != "Select a clip first"
    assert "Send to sampler" not in [a.text() for a in inspector.clip_actions_menu().actions()]     # Advanced only
    win.transport.set_advanced(True)
    QApplication.processEvents()
    menu = inspector.clip_actions_menu()
    texts = [a.text() for a in menu.actions()]
    for wanted in ("Vocal tools", "Send to sampler", "Follow tempo", "Delete\tDel", "Warp markers"):
        assert wanted in texts, wanted
    assert "Split here" not in texts                   # needs a spot on the clip: right-click only
    warp = next(a.menu() for a in menu.actions() if a.text() == "Warp markers")
    assert "Add one here" not in [a.text() for a in warp.actions()]
    menu.deleteLater()


# ---------------------------------------------------------------------------- 5. targets and names
def test_small_targets_are_at_least_24_px_and_named(window):
    window.resize(1400, 850)
    window.show()
    for _ in range(5):
        QApplication.processEvents()
    a = window.arrangement
    assert a.add_part_button.height() >= 24
    assert a.narrow_button.height() >= 24 and a.narrow_button.accessibleName()
    assert window.setup_audio_badge.sizeHint().height() >= 24 or window.setup_audio_badge.minimumHeight() >= 24
    assert window.transport.count_in_on.height() >= 24
    assert all(b.height() >= 24 for b in window.note_editor.lanes.buttons.values())
    assert window.bottom_fold.accessibleName()
    assert window.note_editor.snap.accessibleName() == "Snap"
    assert "(D)" in window.note_editor.draw_tool.toolTip() and "(V" in window.note_editor.select_tool.toolTip()


# ---------------------------------------------------------------------------- 6. empty states
def test_an_empty_song_says_add_a_track_under_the_roll(window):
    editor = window.note_editor
    editor.refresh()
    assert editor.hint.text() == "Add a track to begin"
    assert editor.status.text() == ""
    window.studio.add_track("Lead")
    window._refresh_all()
    assert editor.hint.text() == editor.HINT
