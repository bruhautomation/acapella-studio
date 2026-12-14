"""Comping gestures: promote a take where you click, cycle takes, whole take, seams.

The audit song (Verse 0-16, Chorus 16-32), with three full Chorus takes on the
Alto -- the third playing after recording, the other two in the lanes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import comping  # noqa: E402
from tests.test_record_at_playhead import (  # noqa: E402,F401
    audible, covered, finish, overlapping, sections, studio, window,
)


@pytest.fixture
def three(studio):
    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    for level in (0.1, 0.2, 0.3):
        studio.start_recording(chorus)
        finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0), level=level)
    takes = studio.project.takes_for(alto.id)
    assert len(takes) == 3
    return studio, alto, takes


def playing_take(studio, alto, beat):
    seg = comping.segment_at(studio.project, alto.id, beat)
    return seg[2].take_id if seg else None


def test_promote_puts_the_take_over_the_segment_clicked(three):
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)     # a comp: take 1 for 20..24
    assert playing_take(studio, alto, 22.0) == takes[0].id
    studio.promote_take(alto.id, takes[1].id, 22.0)          # click take 2's lane at 22
    assert playing_take(studio, alto, 22.0) == takes[1].id
    assert playing_take(studio, alto, 18.0) == takes[2].id, "only that segment changed"
    assert playing_take(studio, alto, 28.0) == takes[2].id
    spans = audible(studio, alto)
    assert covered(spans, 16.0, 32.0)


def test_cycling_switches_the_segment_under_the_playhead(three):
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    studio.cycle_take(alto.id, 22.0, +1)
    assert playing_take(studio, alto, 22.0) == takes[1].id
    studio.cycle_take(alto.id, 22.0, +1)
    assert playing_take(studio, alto, 22.0) == takes[2].id
    studio.cycle_take(alto.id, 22.0, -1)
    assert playing_take(studio, alto, 22.0) == takes[1].id
    studio.undo()
    assert playing_take(studio, alto, 22.0) == takes[2].id, "each switch is one undo step"


def test_double_click_uses_the_whole_take(three):
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    studio.comp_whole_take(alto.id, takes[1].id)
    for beat in (17.0, 22.0, 30.0):
        assert playing_take(studio, alto, beat) == takes[1].id


def test_alt_dragging_a_seam_sets_its_crossfade(three):
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    before = comping.seam_crossfade(studio.project, alto.id, 20.0)
    assert before is not None and before < 0.1
    assert studio.set_seam_crossfade(alto.id, 20.0, 0.3)
    assert comping.seam_crossfade(studio.project, alto.id, 20.0) == pytest.approx(0.3, abs=0.02)
    assert covered(audible(studio, alto), 16.0, 32.0)


def test_ratings_are_kept_and_undoable(three):
    studio, alto, takes = three
    assert studio.rate_take(takes[1].id, 3)
    assert takes[1].rating == 3
    studio.undo()
    assert studio.project.take_by_id(takes[1].id).rating == 0


def test_loop_passes_share_a_folder(studio):
    """#11: the passes of one loop recording are one take folder."""
    import numpy as np
    import soundfile as sf

    from acapella.audio.engine import RecordResult
    from tests.test_render import SR

    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus, loop=True)
    ctx = studio._recording_context
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    loop = tm.beat_to_time(32.0) - tm.beat_to_time(16.0)
    frames = int((pre + 3 * loop) * SR)
    path = studio.session.audio_dir / "raw-loop-folder.wav"
    sf.write(str(path), np.full((frames, 1), 0.2, np.float32), SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    takes = studio.finish_recording()
    assert len(takes) == 3
    assert len({t.folder for t in takes}) == 1 and takes[0].folder.startswith("loop-")


# --------------------------------------------------------------------------
# In the lanes
# --------------------------------------------------------------------------
def _click(canvas, x, y, double=False, mods=None):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    mods = mods or Qt.KeyboardModifier.NoModifier
    pos = QPointF(x, y)
    press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, pos, pos, Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton, mods)
    release = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pos, pos, Qt.MouseButton.LeftButton,
                          Qt.MouseButton.NoButton, mods)
    if double:
        dbl = QMouseEvent(QMouseEvent.Type.MouseButtonDblClick, pos, pos, Qt.MouseButton.LeftButton,
                          Qt.MouseButton.LeftButton, mods)
        canvas.mouseDoubleClickEvent(dbl)
        return
    canvas.mousePressEvent(press)
    canvas.mouseReleaseEvent(release)


@pytest.fixture
def lanes(three, window):
    studio, alto, takes = three
    studio.set_show_takes(alto.id, True)
    window._refresh_all()
    canvas = window.arrangement.lanes
    canvas.px_per_beat = 40.0
    canvas.recompute_size()
    rows = {take.id: top for _t, take, top in canvas.take_lanes()}
    return studio, alto, takes, canvas, rows


def test_clicking_a_take_lane_promotes_that_take(lanes):
    studio, alto, takes, canvas, rows = lanes
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    _click(canvas, canvas.x_of(22.0), rows[takes[1].id] + 15)
    assert playing_take(studio, alto, 22.0) == takes[1].id
    assert playing_take(studio, alto, 28.0) == takes[2].id


def test_double_clicking_a_take_lane_uses_the_whole_take(lanes):
    studio, alto, takes, canvas, rows = lanes
    _click(canvas, canvas.x_of(22.0), rows[takes[0].id] + 15, double=True)
    for beat in (17.0, 30.0):
        assert playing_take(studio, alto, beat) == takes[0].id


def test_ctrl_down_cycles_the_take_under_the_playhead(lanes):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    studio, alto, takes, canvas, rows = lanes
    canvas.selected_track = alto.id
    canvas.select([])
    canvas.playhead_beat = 22.0
    canvas.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down,
                                   Qt.KeyboardModifier.ControlModifier))
    assert playing_take(studio, alto, 22.0) == takes[0].id      # after the last comes the first


def test_a_star_in_the_lane_header_rates_the_take(lanes, window):
    studio, alto, takes, canvas, rows = lanes
    from PySide6.QtWidgets import QApplication

    from acapella.ui.take_lane_header import TakeLaneHeaders

    QApplication.processEvents()                     # the rebuilt headers are laid out and shown
    live = [w for w in window.findChildren(TakeLaneHeaders) if w.track_id == alto.id and w.isVisible()]
    assert live, "the take lanes have their headers in the header column"
    header = live[0]
    index = [t.id for t, _m in header.lanes()].index(takes[1].id)
    star = header.parts(index)["star3"].center()
    _click(header, star.x(), star.y())
    assert takes[1].rating == 3


def test_the_lane_header_does_not_cover_the_take(lanes):
    """Clicking a take lane at the very start of the song comps, not a header."""
    studio, alto, takes, canvas, rows = lanes
    canvas.px_per_beat = 4.0                         # beat 16 sits under where a header was
    canvas.recompute_size()
    rows = {take.id: top for _t, take, top in canvas.take_lanes()}
    _click(canvas, canvas.x_of(18.0), rows[takes[0].id] + 15, double=True)
    assert playing_take(studio, alto, 20.0) == takes[0].id


def test_loop_passes_are_one_lane(studio, window):
    import numpy as np
    import soundfile as sf

    from acapella.audio.engine import RecordResult
    from tests.test_render import SR

    verse, chorus = sections(studio)
    alto = studio.project.tracks[1]
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus, loop=True)
    ctx = studio._recording_context
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    frames = int((pre + 4 * (tm.beat_to_time(32.0) - tm.beat_to_time(16.0))) * SR)
    path = studio.session.audio_dir / "raw-loop-lanes.wav"
    sf.write(str(path), np.full((frames, 1), 0.2, np.float32), SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    studio.finish_recording()
    window._refresh_all()
    lanes_for_alto = [t for tr, t, _top in window.arrangement.lanes.take_lanes() if tr.id == alto.id]
    assert len(studio.project.takes_for(alto.id)) == 4 and len(lanes_for_alto) == 1


def test_whole_take_starts_on_the_downbeat_not_in_the_count_in(three):
    """Found in the P2 screenshot: 'whole take' laid the count-in over the verse."""
    studio, alto, takes = three
    assert takes[0].preroll > 0, "the count-in is in the file, as a handle"
    studio.comp_whole_take(alto.id, takes[0].id)
    segs = comping.segments(studio.project, alto.id)
    assert min(a for a, _b, _c in segs) >= 16.0 - 1e-6
    lo, hi = comping.take_span_beats(studio.project, takes[0].id)
    assert lo == pytest.approx(16.0, abs=0.01)


def test_flags_colours_and_the_lane_filter(lanes):
    from acapella.ui.arrangement import lane_takes

    studio, alto, takes, canvas, rows = lanes
    assert studio.flag_take(takes[1].id) and studio.project.take_by_id(takes[1].id).flagged
    assert studio.set_take_colour(takes[0].id, "#123456")
    assert comping.source_colours(studio.project, alto.id)[takes[0].id] == "#123456"
    studio.rate_take(takes[2].id, 4)
    shown = lambda: [t.id for t, _m in lane_takes(studio.project, studio.project.track_by_id(alto.id))]  # noqa: E731
    assert len(shown()) == 3
    assert studio.set_take_filter(alto.id, "flagged") and shown() == [takes[1].id]
    assert studio.set_take_filter(alto.id, "3") and shown() == [takes[2].id]
    assert not studio.set_take_filter(alto.id, "nonsense")
    studio.set_take_filter(alto.id, "all")
    studio.undo()                                    # the colour: one undo step
    assert studio.project.take_by_id(takes[0].id).colour == "" or studio.project.take_by_id(takes[2].id).rating == 0
