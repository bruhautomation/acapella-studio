"""Take lanes as the track's children (the user's request, Dec 2026): takes in shades of the track's colour,
indented under it like a tree, open while the track is selected (the takes button pins them), and the
take being recorded on its own lane from the first moment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import comping  # noqa: E402
from tests.test_record_at_playhead import (  # noqa: E402,F401
    finish, sections, studio, window,
)


@pytest.fixture
def three(studio):
    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    for level in (0.1, 0.2, 0.3):
        studio.start_recording(chorus)
        finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0), level=level)
    return studio, alto, studio.project.takes_for(alto.id)


def _hls(colour: str):
    import colorsys

    r, g, b = (int(colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return colorsys.rgb_to_hls(r, g, b)


def test_takes_are_shades_of_their_tracks_colour(three):
    studio, alto, takes = three
    studio.set_track_color(alto.id, "#FF8A4C")                  # an orange track
    colours = comping.source_colours(studio.project, alto.id)
    shades = [colours[t.id] for t in takes]
    assert len(set(shades)) == 3                                 # told apart ...
    hue = _hls("#FF8A4C")[0]
    for shade in shades:                                         # ... and all the track's orange
        assert abs(_hls(shade)[0] - hue) < 0.02
    lights = sorted(_hls(s)[1] for s in shades)
    assert lights[-1] - lights[0] > 0.2                          # clearly lighter and darker
    takes[0].colour = "#123456"                                  # a colour picked by hand still wins
    assert comping.source_colours(studio.project, alto.id)[takes[0].id] == "#123456"


def test_selecting_a_track_opens_its_takes_and_another_closes_them(three, window):
    from acapella.ui import arrangement as A

    studio, alto, takes = three
    studio.set_show_takes(alto.id, False)                        # not pinned
    window._refresh_all()
    view = window.arrangement
    other = studio.project.tracks[0]
    closed = A.row_height(studio.project, alto)
    view._select_track(alto.id)
    view._expand_animation.setCurrentTime(view.EXPAND_MS)        # the 120 ms, at once
    QApplication.processEvents()
    assert A.takes_shown(alto) and A.row_height(studio.project, alto) == closed + 3 * A.full_take_lane_height(alto)
    assert view.headers.headers[alto.id].height() == A.row_height(studio.project, alto)
    view._select_track(other.id)
    view._expand_animation.setCurrentTime(view.EXPAND_MS)
    QApplication.processEvents()
    assert not A.takes_shown(alto) and A.row_height(studio.project, alto) == closed
    studio.set_show_takes(alto.id, True)                         # the pin keeps them open
    window._refresh_all()
    assert A.takes_shown(alto)


def test_the_take_rows_are_indented_children_of_the_track(three, window):
    from acapella.ui.take_lane_header import INDENT

    studio, alto, _takes = three
    studio.set_show_takes(alto.id, True)
    window._refresh_all()
    QApplication.processEvents()
    rows = window.arrangement.headers.headers[alto.id].lane_headers
    rows.sync()
    parts = rows.parts(0)
    assert parts["colour"].left() >= INDENT and parts["name"].left() > INDENT
    assert parts["star1"].left() > INDENT


def test_a_take_being_recorded_gets_its_own_lane_at_once(studio, window):
    from acapella.ui import arrangement as A

    verse, chorus = sections(studio)
    alto = studio.project.tracks[1]
    before = A.row_height(studio.project, alto)
    studio.start_recording(chorus)
    window.arrangement.sync_recording()
    try:
        assert alto.id in A.RECORDING_TAKES and A.RECORDING_TAKES[alto.id].startswith("Take ")
        assert A.row_height(studio.project, alto) == before + A.full_take_lane_height(alto)
        top, height = window.arrangement.lanes.recording_lane_of(alto.id)
        own_top, own_height = window.arrangement.lanes.lane_of(alto.id)
        assert top >= own_top + own_height                       # under the track, not over its clips
    finally:
        tm = studio.project.score.tempo_map
        finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0), level=0.2)
        window.arrangement.sync_recording()
    assert not A.RECORDING_TAKES                                 # it is a take like the others now
