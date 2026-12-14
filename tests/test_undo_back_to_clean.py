"""Undo back to the song as it was saved (or opened, or new) is an unchanged song: no "Save the current song
first?" for a song whose every edit was undone (live finding, Dec 2026)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402


def test_a_new_song_undone_back_to_empty_is_unchanged():
    studio = Studio(Session.new("Clean"))
    try:
        assert not studio.session.dirty
        studio.add_track("Vocal 1")
        assert studio.session.dirty
        studio.undo()
        assert not studio.project.tracks and not studio.session.dirty
        studio.redo()
        assert studio.session.dirty                       # redone: the track is back, a change again
    finally:
        studio.engine.close()


def test_undo_back_to_the_saved_song_is_unchanged(tmp_path):
    studio = Studio(Session.new("Saved"))
    try:
        studio.add_track("Lead")
        studio.save_project(tmp_path / "Saved")
        assert not studio.session.dirty
        studio.add_track("Tenor")
        studio.rename_track(studio.project.tracks[0].id, "Melody") if hasattr(studio, "rename_track") else None
        assert studio.session.dirty
        while studio.session.can_undo and len(studio.project.tracks) > 1 or (
                studio.session.can_undo and studio.project.tracks[0].name != "Lead"):
            studio.undo()
        assert [t.name for t in studio.project.tracks] == ["Lead"]
        assert not studio.session.dirty, "back where it was saved"
        studio.undo()                                     # one past the save: a change again
        assert studio.session.dirty
    finally:
        studio.engine.close()


def test_a_reopened_song_undone_to_its_opened_state_is_unchanged(tmp_path):
    studio = Studio(Session.new("Reopen"))
    try:
        studio.add_track("Lead")
        studio.save_project(tmp_path / "Reopen")
        folder = studio.session.folder
        studio.open_project(folder)
        assert not studio.session.dirty
        studio.add_track("Alto")
        studio.undo()
        assert not studio.session.dirty
    finally:
        studio.engine.close()
