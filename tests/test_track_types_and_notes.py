"""Round 8 (the user's own testing, Dec 2026): singing vs vocal-percussion tracks, the Progress board gone,
and a quieter Notes toolbar.

"Steps and Beat Box only on percussion tracks" · "I don't understand the progress panel" · "show only the
selected track's notes" · "no key/scale button, no Listen button: clicking a note plays it".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import PartRole, looks_like_percussion, track_type  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    _app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    w.show()
    QApplication.processEvents()
    yield w
    w.close()


def pages(window) -> set[str]:
    return {b.text() for b in window.editor.buttons.values() if not b.isHidden()}


def test_singing_tracks_offer_notes_and_pitch_and_percussion_tracks_beat_box_and_steps(window):
    studio = window.studio
    voice = studio.add_track("Lead")
    beat = studio.add_beat_track("Vocal percussion")
    keys = studio.add_instrument_track("Keys")
    window._refresh_all()
    window._track_selected(voice.id)
    assert pages(window) == {"Notes", "Pitch"}
    window._track_selected(beat.id)
    assert pages(window) == {"Beat Box", "Steps"}
    assert window.tabs.currentWidget() is window.beatbox
    if keys is not None:
        window._track_selected(keys.id)
        assert pages(window) == {"Notes"}


def test_a_track_type_can_be_changed_later_in_one_undo_step(window):
    studio = window.studio
    track = studio.add_track("Vocal 2")
    window._refresh_all()
    window._track_selected(track.id)
    assert track_type(track) == "singing"
    assert studio.set_track_type(track.id, "percussion")
    assert track_type(track) == "percussion" and track.role == PartRole.VOCAL_PERCUSSION
    assert pages(window) == {"Beat Box", "Steps"}             # the switch followed, no reselect needed
    studio.undo()
    QApplication.processEvents()
    assert track_type(studio.project.track_by_id(track.id)) == "singing"


def test_a_beat_track_with_patterns_cannot_become_singing_and_says_why(window):
    studio = window.studio
    beat = studio.add_beat_track("Vocal percussion")
    pattern = studio.create_pattern("Groove")
    studio.paint_pattern(beat.id, pattern.id, 0.0)
    assert "remove them first" in studio.can_set_track_type(beat.id, "singing")
    assert not studio.set_track_type(beat.id, "singing")


def test_old_songs_mark_their_beatbox_track_as_percussion():
    from acapella.core.model import Project, Track
    from acapella.core.session import _migrate

    assert looks_like_percussion("Vocal percussion") and looks_like_percussion("Beatbox")
    assert looks_like_percussion("VP") and not looks_like_percussion("Vocal 2")
    project = Project()
    project.tracks = [Track(name="Beatbox"), Track(name="Lead", role=PartRole.LEAD), Track(name="Tenor")]
    _migrate(project, 7)
    assert [track_type(t) for t in project.tracks] == ["percussion", "singing", "singing"]


def test_the_progress_board_is_gone(window):
    assert not hasattr(window, "workflow")
    assert set(window.left_panel.buttons) == {"learn", "sections", "claude", "history"}  # no progress board
    window.mixer.others.slider.setValue(40)                  # its rehearsal level moved to the Mixer
    assert window.studio.project.settings.others_level == pytest.approx(0.40)


def test_the_add_track_dialog_names_the_two_kinds_of_vocal_track():
    from acapella.ui.add_track import CHOICES

    titles = [title for _kind, title, _c, _t in CHOICES]
    assert any("Singing" in t for t in titles) and any("Vocal percussion" in t for t in titles)


def test_notes_shows_only_this_track_and_remembers_the_choice(window):
    editor = window.note_editor
    assert not editor.others_toggle.isChecked() and editor.canvas.show_others is False
    editor.others_toggle.setChecked(True)
    assert window.studio.prefs.notes_show_others is True


def test_notes_has_no_listen_or_key_button_and_a_click_always_plays(window, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    editor = window.note_editor
    texts = {b.text() for b in editor.tools.findChildren(QPushButton) if not b.isHidden()}
    assert "Listen" not in texts and not any(t.endswith(("major", "minor")) for t in texts)
    heard = []
    monkeypatch.setattr(window.studio.playback, "audition", lambda pitches, **k: heard.append(pitches))
    editor._audition(60)
    assert heard == [[60]]
    editor.mute_preview_action.setChecked(True)               # the quiet option, in the ⋯ menu
    editor._audition(62)
    assert heard == [[60]]


def test_the_piano_keys_and_pitch_range_are_shared(window):
    from acapella.ui.piano_keys import KeyboardStrip, PitchView

    assert isinstance(window.note_editor.keys, KeyboardStrip)
    assert isinstance(window.pitch_view, PitchView)
    assert getattr(window.pitch_editor, "pitch_view", None) is window.pitch_view    # both editors share it
    window.tabs.setCurrentWidget(window.note_editor)
    QApplication.processEvents()
    bar = window.note_editor.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    QApplication.processEvents()
    assert window.pitch_view.known                            # scrolling Notes published its range
    target = window.note_editor.view_centre() - 4             # what the Pitch editor will do
    window.pitch_view.publish(target, 14.0, source="pitch")
    QApplication.processEvents()
    assert abs(window.note_editor.view_centre() - target) < 1
