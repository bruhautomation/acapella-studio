"""Copy, cut and paste of audio clips in the arrangement (Ctrl+C / Ctrl+X / Ctrl+V).

Driven through the real window where it matters: the keys are scoped to the arrangement
(so the note editor keeps its own note clipboard), a paste is one undo step, and the
pasted clips are audible and selected.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

from tests.test_ui_gestures import (  # noqa: E402,F401
    action, first_clip, lane_top, qt_app, right_click, window,
)


def clips_on(window, index):
    project = window.studio.project
    return project.clips_on(project.tracks[index].id)


def state(clip):
    """What a copy must carry over from its original."""
    return (clip.take_id, clip.source_start, clip.source_end, clip.gain_db, clip.fade_in,
            clip.fade_out, clip.fade_in_shape, clip.fade_out_shape,
            clip.correction.__dict__.copy(), dict(clip.note_edits))


def far_beat(window) -> float:
    """A beat past every clip, so a paste there overlaps nothing."""
    project = window.studio.project
    return float(int(max(project.clip_end_beat(c) for c in project.clips)) + 8)


# --------------------------------------------------------------------------
# The studio's clipboard
# --------------------------------------------------------------------------
def test_copy_then_paste_puts_an_audible_copy_on_the_selected_track(window):
    studio = window.studio
    clip = first_clip(window)
    clip.gain_db = -3.0
    clip.correction.strength = 0.4
    before = len(studio.project.clips)
    assert studio.copy_clips([clip.id]) == 1
    target = studio.project.tracks[2]
    at = far_beat(window)
    copies = studio.paste_clips(at, target.id)
    assert len(copies) == 1 and len(studio.project.clips) == before + 1
    twin = copies[0]
    assert twin.id != clip.id
    assert twin.track_id == target.id
    assert twin.start_beat == pytest.approx(at)
    assert not twin.mute
    assert state(twin) == state(clip)            # same audio window, gain, fades, tuning
    assert studio.project.clips[-1] is twin      # last in the list: drawn on top
    # Its settings are its own: changing the copy leaves the original alone.
    twin.correction.strength = 1.0
    assert clip.correction.strength == pytest.approx(0.4)


def test_the_clipboard_is_a_snapshot(window):
    studio = window.studio
    clip = first_clip(window)
    studio.copy_clips([clip.id])
    clip.gain_db = -12.0                          # edited after the copy
    studio.delete_clips([clip.id])                # and even deleted
    copies = studio.paste_clips(far_beat(window))
    assert len(copies) == 1
    assert copies[0].gain_db == pytest.approx(0.0)
    assert copies[0].track_id == studio.project.tracks[0].id   # no track given: its own track


def test_a_paste_is_one_undo_step(window):
    studio = window.studio
    ids = [c.id for c in studio.project.clips]
    studio.copy_clips(ids)
    count = len(studio.project.clips)
    studio.paste_clips(far_beat(window))
    assert len(studio.project.clips) == 2 * count
    studio.undo()
    assert len(studio.project.clips) == count
    studio.redo()
    assert len(studio.project.clips) == 2 * count


def test_cut_is_one_undo_step_and_can_be_pasted(window):
    studio = window.studio
    clip = first_clip(window)
    count = len(studio.project.clips)
    assert studio.cut_clips([clip.id]) == 1
    assert studio.project.clip_by_id(clip.id) is None
    assert len(studio.project.clips) == count - 1
    studio.undo()
    assert studio.project.clip_by_id(clip.id) is not None
    pasted = studio.paste_clips(far_beat(window))
    assert len(pasted) == 1 and pasted[0].id != clip.id


def test_clips_from_several_tracks_go_back_to_their_own_tracks(window):
    studio = window.studio
    a, b = clips_on(window, 0)[0], clips_on(window, 1)[0]
    b.start_beat = a.start_beat + 2.0                 # a relative offset to keep
    studio.copy_clips([a.id, b.id])
    at = far_beat(window)
    copies = studio.paste_clips(at, studio.project.tracks[3].id)   # the selected track is ignored
    by_track = {c.track_id: c for c in copies}
    assert set(by_track) == {a.track_id, b.track_id}
    assert by_track[a.track_id].start_beat == pytest.approx(at)
    assert by_track[b.track_id].start_beat == pytest.approx(at + 2.0)


def test_a_paste_over_a_clip_crossfades_like_a_move(window):
    """Moves layer long overlaps and crossfade short ones; a paste does the same, and the
    pasted clip is never muted (a muted clip over audio is not even drawn)."""
    studio = window.studio
    project = studio.project
    clip = first_clip(window)
    clip.mute = True                                     # copied while muted
    studio.copy_clips([clip.id])
    clip.mute = False
    tm = project.score.tempo_map
    end = project.clip_end_beat(clip)
    # Land the copy so it overlaps the original's last half second.
    at = tm.time_to_beat(tm.beat_to_time(end) - 0.5)
    twin = studio.paste_clips(at)[0]
    assert not twin.mute and not clip.mute
    assert twin.fade_in == pytest.approx(0.5, abs=0.02)
    assert twin.fade_in_shape == "power" and clip.fade_out_shape == "power"


def test_paste_with_nothing_copied_does_nothing(window):
    studio = window.studio
    studio._clip_clipboard = []
    count = len(studio.project.clips)
    assert not studio.has_clip_clipboard()
    assert studio.paste_clips(4.0) == []
    assert len(studio.project.clips) == count


def test_clips_whose_take_is_gone_are_not_pasted(window):
    """After opening another song the clipboard's takes are not in it."""
    studio = window.studio
    clip = first_clip(window)
    studio.copy_clips([clip.id])
    studio._clip_clipboard[0].take_id = "take-from-another-song"
    assert not studio.has_clip_clipboard()
    assert studio.paste_clips(4.0) == []


# --------------------------------------------------------------------------
# The keys and the menus, in the window
# --------------------------------------------------------------------------
def test_ctrl_c_and_ctrl_v_in_the_arrangement(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    lanes.select([clip.id])
    lanes.selected_track = window.studio.project.tracks[1].id
    at = far_beat(window)
    window.studio.seek_beat(at)
    action(window, "Copy clips").trigger()
    count = len(window.studio.project.clips)
    action(window, "Paste clips at the playhead").trigger()
    assert len(window.studio.project.clips) == count + 1
    pasted = window.studio.project.clips[-1]
    assert pasted.track_id == window.studio.project.tracks[1].id
    assert pasted.start_beat == pytest.approx(at)
    assert lanes.selected_ids() == [pasted.id]          # the paste is the selection


def test_ctrl_x_takes_the_clips_out_and_clears_the_selection(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    lanes.select([clip.id])
    action(window, "Cut clips").trigger()
    assert window.studio.project.clip_by_id(clip.id) is None
    assert lanes.selected_ids() == []


def test_paste_with_an_empty_clipboard_says_so(window):
    window.studio._clip_clipboard = []
    action(window, "Paste clips at the playhead").trigger()
    assert "Nothing to paste" in window.statusBar().currentMessage()


def test_the_clip_keys_are_scoped_to_the_arrangement(window):
    """Ctrl+C / X / V typed in the note editor or Beat Box must stay theirs."""
    for text, key in (("Copy clips", "Ctrl+C"), ("Cut clips", "Ctrl+X"),
                      ("Paste clips at the playhead", "Ctrl+V")):
        found = action(window, text)
        assert found.shortcut().toString() == key
        assert found.shortcutContext() == Qt.ShortcutContext.WidgetWithChildrenShortcut
    from acapella.ui.notes import NoteCanvas

    for canvas in window.findChildren(NoteCanvas):
        assert not window.arrangement.isAncestorOf(canvas)
    assert not window.arrangement.isAncestorOf(window.steps_view)


def test_real_keys_copy_and_paste_with_the_arrangement_focused(window, qt_app):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    lanes.select([clip.id])
    lanes.selected_track = clip.track_id
    window.studio.seek_beat(far_beat(window))
    window.activateWindow()
    lanes.setFocus()
    qt_app.processEvents()
    if QApplication.focusWidget() is not lanes:
        pytest.skip("no keyboard focus on this platform")
    count = len(window.studio.project.clips)
    QTest.keySequence(lanes, "Ctrl+C")
    QTest.keySequence(lanes, "Ctrl+V")
    qt_app.processEvents()
    assert len(window.studio.project.clips) == count + 1


def test_note_editor_ctrl_c_v_still_copies_notes(window, qt_app):
    """With the note editor focused, Ctrl+C / Ctrl+V copy notes and leave clips alone."""
    from acapella.ui.notes import NoteCanvas

    canvases = window.findChildren(NoteCanvas)
    if not canvases:
        pytest.skip("no note editor in this window")
    canvas = canvases[0]
    clip = first_clip(window)
    window.arrangement.lanes.select([clip.id])
    window.studio._clip_clipboard = []
    count = len(window.studio.project.clips)
    canvas.setFocus()
    qt_app.processEvents()
    QTest.keySequence(canvas, "Ctrl+C")
    QTest.keySequence(canvas, "Ctrl+V")
    qt_app.processEvents()
    assert len(window.studio.project.clips) == count       # no clip pasted
    assert not window.studio.has_clip_clipboard()          # and none copied


def test_clip_menu_has_copy_cut_and_paste_here(window):
    lanes = window.arrangement.lanes
    clip = first_clip(window)
    track = window.studio.project.track_by_id(clip.track_id)
    top, height = lanes.lane_of(track.id)
    point = QPoint(int(lanes.x_of(clip.start_beat + 0.5)), top + height // 2)
    menu = QMenu()
    lanes.clip_actions(menu, clip, point)
    by_text = {a.text().split("\t")[0]: a for a in menu.actions()}
    assert {"Copy", "Cut", "Paste here"} <= set(by_text)
    by_text["Copy"].trigger()
    assert window.studio.has_clip_clipboard()


def test_paste_here_on_empty_space_uses_the_clicked_beat_and_track(window, monkeypatch):
    studio = window.studio
    lanes = window.arrangement.lanes
    studio.copy_clips([first_clip(window).id])
    track = studio.project.tracks[2]
    beat = far_beat(window)
    top, height = lanes.lane_of(track.id)
    shown = []

    class RecordingMenu(QMenu):
        def exec(self, *args, **kwargs):          # noqa: A003 - Qt's name
            shown.append(self)
            return None

    from acapella.ui import arrangement

    monkeypatch.setattr(arrangement, "QMenu", RecordingMenu)
    right_click(lanes, lanes.x_of(beat), top + height // 2)
    assert shown
    paste = next(a for a in shown[0].actions() if a.text() == "Paste here")
    count = len(studio.project.clips)
    paste.trigger()
    assert len(studio.project.clips) == count + 1
    pasted = studio.project.clips[-1]
    assert pasted.track_id == track.id
    assert pasted.start_beat == pytest.approx(lanes.snap(beat))
    assert lanes.selected_ids() == [pasted.id]
