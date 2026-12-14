"""Recording, part 2: punch range, REC MODE, take ownership, the take notice.

Same song as tests/test_record_at_playhead.py: Verse 0-16, Chorus 16-32, the
Alto armed, a one-bar count-in.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core import sections as sections_mod  # noqa: E402
from tests.test_record_at_playhead import (  # noqa: E402,F401
    audible, covered, finish, overlapping, sections, studio, window,
)


def chorus_take(studio):
    """A full take over the whole chorus, 16..32."""
    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus)
    finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))


# --------------------------------------------------------------------------
# #4 Punch in / out
# --------------------------------------------------------------------------
def test_punch_records_only_between_the_markers(studio):
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    chorus_take(studio)
    studio.set_punch_range(20.0, 24.0)
    studio.engine._pos = studio.beat_to_frame(2.0)          # the playhead is not used
    studio.start_recording(punch=studio.punch_range())
    ctx = studio._recording_context
    assert ctx["start_beat"] == pytest.approx(20.0)
    assert studio.frame_to_beat(studio.calls[-1]["from_frame"]) == pytest.approx(16.0, abs=0.02), \
        "one bar of pre-roll before punch-in"
    assert studio.calls[-1]["stop_at"] is not None, "and it stops by itself after punch-out"
    assert studio.frame_to_beat(studio.calls[-1]["stop_at"]) == pytest.approx(24.5, abs=0.02)
    # Sing on past punch-out (the transport's tail): only 20..24 is kept.
    take, = finish(studio, tm.beat_to_time(24.5) - tm.beat_to_time(20.0))
    clip = [c for c in studio.project.clips if c.take_id == take.id][0]
    assert clip.start_beat == pytest.approx(20.0)
    assert studio.project.clip_end_beat(clip) == pytest.approx(24.0, abs=0.01)
    spans = audible(studio, alto)
    assert covered(spans, 16.0, 32.0) and overlapping(spans, 16.0, 32.0) < 0.1


def test_punch_on_takes_the_section_under_the_playhead_when_new(studio):
    verse, chorus = sections(studio)
    studio.engine._pos = studio.beat_to_frame(18.0)
    assert studio.set_punch_enabled(True)
    assert studio.punch_range() == (pytest.approx(16.0), pytest.approx(32.0))
    studio.set_punch_enabled(False)
    assert studio.punch_range() is None
    assert studio.set_punch_enabled(True, default=(4.0, 8.0))   # remembers its markers
    assert studio.punch_range() == (pytest.approx(16.0), pytest.approx(32.0))


def test_the_record_button_punches_when_punch_is_on(window, studio):
    studio.set_punch_range(20.0, 24.0)
    studio.engine._pos = studio.beat_to_frame(2.0)
    window._toggle_record()
    assert studio._recording_context["punch"] == (pytest.approx(20.0), pytest.approx(24.0))


def test_shift_r_punch_records_the_selected_clips(window, studio):
    chorus_take(studio)
    clip = [c for c in studio.project.clips if c.track_id == studio.project.tracks[1].id and not c.mute][0]
    window.arrangement.lanes.selected_clip = clip.id
    window._punch_record_selection()
    assert studio._recording_context["punch"] == (pytest.approx(clip.start_beat),
                                                  pytest.approx(studio.project.clip_end_beat(clip)))


def test_dragging_a_punch_marker_on_the_ruler_moves_it(window, studio):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    studio.set_punch_range(20.0, 24.0)
    ruler = window.arrangement.ruler
    ruler.offset = 0
    x_in, x_new = ruler.x_of(20.0), ruler.x_of(18.0)

    def ev(kind, x):
        return QMouseEvent(kind, QPointF(x, 3), QPointF(x, 3), Qt.MouseButton.LeftButton,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)

    ruler.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, x_in))
    ruler.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, x_new))
    ruler.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, x_new))
    assert studio.punch_range() == (pytest.approx(18.0, abs=0.3), pytest.approx(24.0))


# --------------------------------------------------------------------------
# #5 REC MODE
# --------------------------------------------------------------------------
def retake(studio, mode):
    studio.set_session_setting("record_mode", mode)
    studio.start_recording(at_beat=20.0)
    finish(studio, 2.0)


def test_new_take_keeps_the_old_one_in_the_lanes(studio):
    alto = studio.project.tracks[1]
    chorus_take(studio)
    retake(studio, "new")
    muted = [c for c in studio.project.clips if c.track_id == alto.id and c.mute]
    assert muted, "the covered piece of the old take is kept, muted, for comping"
    assert overlapping(audible(studio, alto), 16.0, 32.0) < 0.1


def test_replace_removes_what_was_under_the_take(studio):
    alto = studio.project.tracks[1]
    chorus_take(studio)
    retake(studio, "replace")
    assert not [c for c in studio.project.clips if c.track_id == alto.id and c.mute]
    spans = audible(studio, alto)
    assert covered(spans, 16.0, 32.0) and overlapping(spans, 16.0, 32.0) < 0.1


def test_overdub_records_onto_a_new_track_under_the_source(studio):
    """User: "Dubbing I'd assume records on top of it in a separate track." """
    alto = studio.project.tracks[1]
    chorus_take(studio)
    before = audible(studio, alto)
    retake(studio, "overdub")
    index = [t.id for t in studio.project.tracks].index(alto.id)
    dub = studio.project.tracks[index + 1]
    assert dub.overdub_of == alto.id and dub.name == "Alto overdub" and dub.kind == alto.kind
    assert audible(studio, alto) == before, "the original keeps playing, untouched"
    assert audible(studio, dub), "the overdub is on its own track"
    assert studio.project.track_by_id(alto.id).armed and not dub.armed, "arms put back after the take"
    retake(studio, "overdub")                                  # again: the same overdub track
    assert sum(1 for t in studio.project.tracks if t.overdub_of == alto.id) == 1
    assert len(studio.project.takes_for(dub.id)) == 2


def test_replace_blanks_the_old_part_the_moment_recording_starts(studio):
    """User: "in replace mode, the track being replaced should be blanked as soon as
    the recording starts" -- not when the take is finished."""
    alto = studio.project.tracks[1]
    chorus_take(studio)
    before = audible(studio, alto)
    studio.set_session_setting("record_mode", "replace")
    studio.start_recording(at_beat=20.0)
    during = audible(studio, alto)
    # Up to the record point, its 4 ms de-click fade ending exactly on it.
    assert covered(during, 16.0, 19.99), "it plays up to the record point"
    assert not any(b > 20.05 for a, b in during), "and is silent from there on, while recording"
    finish(studio, 2.0)
    after = audible(studio, alto)
    assert covered(after, 16.0, 32.0) and overlapping(after, 16.0, 32.0) < 0.1,         "kept: replaced over the take's range only"
    studio.undo()
    assert audible(studio, alto) == before, "undone: the old part is back"


def test_a_replace_stopped_in_the_count_in_puts_everything_back(studio):
    alto = studio.project.tracks[1]
    chorus_take(studio)
    before = audible(studio, alto)
    studio.set_session_setting("record_mode", "replace")
    studio.start_recording(at_beat=20.0)
    studio.engine.stop_record = lambda: None                   # stopped before it began
    studio.finish_recording()
    assert audible(studio, alto) == before


def test_midi_replace_and_overdub_follow_the_same_mode(studio):
    from acapella.core.model import Note

    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    part = studio.project.part_for_track(alto)
    part.notes[:] = [Note(start_beat=0.0, end_beat=8.0, pitch=48), Note(start_beat=2.0, end_beat=3.0, pitch=64)]
    played = [(65, tm.beat_to_time(2.0), tm.beat_to_time(2.5), 100)]
    studio.set_session_setting("record_mode", "replace")
    assert studio._clear_midi_range(part, played) == 1
    assert [(n.start_beat, n.end_beat, n.pitch) for n in part.notes] == [(0.0, 2.0, 48)]
    studio.set_session_setting("record_mode", "overdub")
    assert studio._clear_midi_range(part, played) == 0


def test_the_transport_box_sets_the_mode(window, studio):
    box = window.transport.rec_mode
    box.setCurrentIndex(box.findData("replace"))
    assert studio.record_mode() == "replace"
    assert window.arrangement.pattern_bar.overdub.isChecked() is False
    box.setCurrentIndex(box.findData("overdub"))
    window.arrangement.pattern_bar.update_banner()
    assert studio.record_mode() == "overdub"


# --------------------------------------------------------------------------
# #6 Take ownership by range
# --------------------------------------------------------------------------
def test_a_chorus_retake_stays_in_the_chorus_when_sections_are_refiled(studio):
    """Audit: a 12-18.4 Chorus retake (count-in included) was refiled to the Verse."""
    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus)                  # starts at 16 after a bar from 12
    take, = finish(studio, tm.beat_to_time(18.4) - tm.beat_to_time(16.0))
    sections_mod.reassign_clips(studio.project)
    clip = [c for c in studio.project.clips if c.take_id == take.id][0]
    assert clip.section_id == chorus.id
    # And an old-style clip that starts in its count-in keeps its take's section.
    clip.start_beat, clip.source_start = 12.0, 0.0       # the count-in audio included: 12..18.4
    sections_mod.reassign_clips(studio.project)
    assert clip.section_id == chorus.id


# --------------------------------------------------------------------------
# #7 The take notice, not a question
# --------------------------------------------------------------------------
def test_a_finished_take_shows_a_notice_and_does_not_block(window, studio):
    window.take_prompt = None
    studio.engine._pos = studio.beat_to_frame(20.0)
    window._toggle_record()
    finish(studio, 2.0)
    window._ask_keep_take()
    toast = window.take_toast
    assert toast.isVisible() and "kept" in toast.label.text()
    assert not toast.settings.isVisibleTo(toast)
    # A muted or wrong input records near-silence: the notice says so, with the way to fix it.
    window._takes_silent = lambda _info: True
    window._show_take_toast(studio.last_take)
    assert "silent" in toast.label.text() and toast.settings.isVisibleTo(toast)
    from PySide6.QtWidgets import QApplication

    assert QApplication.activeModalWidget() is None, "nothing waits for an answer"


def test_ctrl_backspace_discards_the_last_take(window, studio):
    alto = studio.project.tracks[1]
    chorus_take(studio)
    before = audible(studio, alto)
    window.take_prompt = None
    studio.engine._pos = studio.beat_to_frame(20.0)
    window._toggle_record()
    finish(studio, 2.0)
    action = window._commands["Transport > Discard last take"][0]
    assert action.shortcut().toString() == "Ctrl+Backspace"
    action.trigger()
    assert audible(studio, alto) == before


# --------------------------------------------------------------------------
# #8 The loop brace on the ruler
# --------------------------------------------------------------------------
def _drag(ruler, x0, x1, y, shift=False):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    mods = Qt.KeyboardModifier.ShiftModifier if shift else Qt.KeyboardModifier.NoModifier

    def ev(kind, x):
        return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), Qt.MouseButton.LeftButton,
                           Qt.MouseButton.LeftButton, mods)

    ruler.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, x0))
    ruler.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, x1))
    ruler.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, x1))


def test_drawing_the_brace_sets_the_loop_and_loop_record_uses_it(window, studio):
    studio.set_play_mode("loop")
    ruler = window.arrangement.ruler
    ruler.offset = 0
    y = ruler.height() - 3
    _drag(ruler, ruler.x_of(4.5), ruler.x_of(11.6), y, shift=True)   # Shift: draw a new brace
    assert studio.playback.loop_range == (pytest.approx(4.0, abs=0.6), pytest.approx(12.0, abs=0.6))
    a, b = studio.playback.loop_range
    _drag(ruler, ruler.x_of(a + 1.0), ruler.x_of(a + 5.0), y)        # its middle: moved 4 beats
    assert studio.playback.loop_range == (pytest.approx(a + 4.0, abs=0.6), pytest.approx(b + 4.0, abs=0.6))
    a, b = studio.playback.loop_range
    _drag(ruler, ruler.x_of(b), ruler.x_of(b + 4.2), y)        # its end: longer
    assert studio.playback.loop_range[1] == pytest.approx(b + 4.0, abs=0.6)
    a, b = studio.playback.loop_range
    studio.engine._pos = studio.beat_to_frame(a + 1.0)
    window.transport.refresh()
    window._toggle_record()
    assert studio._recording_context["loop"] == (pytest.approx(a), pytest.approx(b))


def test_the_brace_defaults_to_the_section_under_the_playhead(window, studio):
    verse, chorus = sections(studio)
    studio.set_play_mode("loop")
    ruler = window.arrangement.ruler
    ruler.selected_section = ""
    ruler.playhead_beat = 20.0
    assert ruler.loop_span() == (pytest.approx(16.0), pytest.approx(32.0))


def test_replace_with_no_count_in_mutes_the_track_before_recording_starts(studio):
    """No count-in, no time for a re-render to reach the engine: the track is muted in
    the mixer before the transport starts, and unmuted when the take ends."""
    alto = studio.project.tracks[1]
    chorus_take(studio)
    studio.set_session_setting("record_mode", "replace")
    studio.set_session_setting("count_in_enabled", False)
    muted_at_start = []
    original = studio.engine.start_record
    studio.engine.start_record = lambda *a, **k: (muted_at_start.append(
        studio.project.track_by_id(alto.id).mute), original(*a, **k))
    studio.start_recording(at_beat=20.0)
    assert muted_at_start == [True], "already silent when the transport starts"
    finish(studio, 2.0)
    assert not studio.project.track_by_id(alto.id).mute, "and back after the take"
