"""Harmonies are new vocal tracks, not voices inside one take (the user, Dec 2026): the Pitch editor no longer
adds them; a sung clip's or track's right-click opens the Co-writer's Harmonize, set to new tracks."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.test_record_at_playhead import studio, window  # noqa: E402,F401


def _texts(menu) -> list[str]:
    out = []
    for action in menu.actions():
        out.append(action.text())
        if action.menu() is not None:
            out.extend(_texts(action.menu()))
    return out


def test_the_pitch_editor_no_longer_adds_harmonies(window):
    editor = window.pitch_editor
    texts = " ".join(_texts(editor.more_menu)).lower()
    assert "add a harmony" not in texts and "third up" not in texts
    assert not hasattr(editor, "HARMONY_CHOICES") and not hasattr(editor, "_harmonise")
    assert "harmony" not in editor.more_button.toolTip().lower()
    # the way out stays, only for a take that has in-take harmonies from before
    editor._sync_clear_harmonies()
    assert not editor.clear_harmonies_action.isVisible()


def test_harmonize_from_a_track_opens_the_cowriter_onto_new_tracks(window):
    studio = window.studio
    track = studio.project.tracks[0]
    section = studio.project.ordered_sections()[0]
    window._harmonize_to_new_tracks(track.id, section.start_beat + 0.5)
    QApplication.processEvents()
    assert window.arrangement.selected_track_id() == track.id
    dock = window.cowriter_dock
    assert dock is not None and not dock.isHidden()
    panel = dock.widget()
    assert panel.intent == "harmonize"
    assert panel.destination_key() == "new"
