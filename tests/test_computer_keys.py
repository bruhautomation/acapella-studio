"""The computer keyboard as a MIDI keyboard: the layout, octave and velocity keys, and,
while it is on, the note keys play notes instead of firing the app's one-key shortcuts."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.computer_keys import ComputerKeyboard, note_name  # noqa: E402


def test_the_layout_plays_a_chromatic_scale_from_middle_c():
    kb = ComputerKeyboard()
    pitches = [kb.press(k)[1] for k in "AWSEDFTGYHUJKOLP;'"]
    assert pitches == list(range(60, 78))
    assert kb.press("A") is None                 # already down
    assert kb.release("A") == 60 and kb.release("A") is None


def test_octave_and_velocity_keys():
    kb = ComputerKeyboard()
    kb.press("A")
    assert kb.press("Z") == ("octave", 48)
    assert kb.release("A") == 60                  # the note that started, not the new octave's
    assert kb.press("A") == ("on", 48, 100)
    for _ in range(10):
        kb.press("X")
    assert kb.base == 96 and note_name(kb.base) == "C7"
    assert kb.press("V") == ("velocity", 127) and kb.press("V") == ("velocity", 127)
    for _ in range(10):
        kb.press("C")
    assert kb.velocity == 20
    assert kb.press("Q") is None
    assert kb.release_all() == [48]


class FakeStudio:
    def __init__(self):
        self.notes, self.said, self.off = [], [], 0

    def keyboard_track(self):
        return SimpleNamespace(name="Strings", id="t1")

    def keyboard_note(self, pitch, velocity=100, on=True):
        self.notes.append((pitch, velocity, on))
        return ""

    def keyboard_all_off(self):
        self.off += 1

    def note_message(self, text):
        self.said.append(text)


def test_while_on_the_note_keys_play_instead_of_their_shortcuts():
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QAction, QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget

    from acapella.ui.midi_panel import ComputerKeysButton

    app = QApplication.instance() or QApplication([])
    studio = FakeStudio()
    window = QWidget()
    layout = QVBoxLayout(window)
    button = ComputerKeysButton(studio)
    text = QLineEdit()
    other = QWidget()
    other.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    for w in (button, text, other):
        layout.addWidget(w)
    fired = []
    for key in ("L", "C", "Space"):
        action = QAction(key, window)
        action.setShortcut(QKeySequence(key))
        action.triggered.connect(lambda _=False, k=key: fired.append(k))
        window.addAction(action)
    window.show()
    window.activateWindow()
    QTest.qWaitForWindowActive(window)
    other.setFocus()
    app.processEvents()

    QTest.keyClick(other, Qt.Key.Key_L)
    assert fired == ["L"] and studio.notes == []     # off: the shortcut works

    button.setChecked(True)
    assert "Strings" in studio.said[-1]
    QTest.keyPress(other, Qt.Key.Key_A)
    QTest.keyRelease(other, Qt.Key.Key_A)
    QTest.keyClick(other, Qt.Key.Key_L)
    QTest.keyClick(other, Qt.Key.Key_C)               # softer, not the metronome
    QTest.keyClick(other, Qt.Key.Key_Space)           # play still works
    assert fired == ["L", "Space"], fired
    assert studio.notes[:2] == [(60, 100, True), (60, 0, False)]
    assert studio.notes[2][0] == 74
    assert button.keys.velocity == 80 and button.text() == "C4 · 80"

    text.setFocus()                                   # typing a name: letters are letters
    QTest.keyClicks(text, "dal")
    assert text.text() == "dal"
    other.setFocus()
    QTest.keyClick(other, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    count = len(studio.notes)

    QTest.keyPress(other, Qt.Key.Key_S)
    button.setChecked(False)                          # off with a key down: it is let go
    assert studio.off >= 1 and button.keys.held == {}
    QTest.keyRelease(other, Qt.Key.Key_S)
    QTest.keyClick(other, Qt.Key.Key_L)
    assert fired == ["L", "Space", "L"]
    assert len(studio.notes) == count + 1
    window.close()
