"""Tools that guess say so: a "How this works" badge on their windows, "Experimental" in their menu tips."""
from __future__ import annotations

from pathlib import Path

from acapella.ui import ai_notes

UI = Path(__file__).resolve().parents[1] / "acapella" / "ui"


def test_every_note_says_how_it_works_and_what_to_expect():
    for key, note in ai_notes.NOTES.items():
        html = note.html()
        assert "How it works." in html and "What to expect." in html, key
        assert len(note.expect) > 60, key


def test_every_note_is_shown_somewhere():
    source = "".join(p.read_text(encoding="utf-8") for p in UI.glob("*.py") if p.name != "ai_notes.py")
    unused = [k for k in ai_notes.NOTES if k != "drum_cowriter" and f'"{k}"' not in source]
    assert not unused, unused


def test_badge_shows_the_note():
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    badge = ai_notes.InfoBadge("arrange")
    assert "Arrange my melody" in badge.toolTip() and "What to expect" in badge.toolTip()


def test_experimental_commands_say_so_in_their_tooltips():
    from acapella.ui import main_window as mw

    for command in mw.EXPERIMENTAL_COMMANDS:
        assert mw.ACTION_TIPS[command].endswith(ai_notes.MENU_SUFFIX), command
    assert "Experimental" not in mw.ACTION_TIPS["E&xit"]
