"""Audit of the Beat Box, patterns and beats: regressions for what a singer ran into.

Each test names what went wrong in the app before the fix.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.compose import drum_cowriter as D  # noqa: E402
from acapella.ui import theme  # noqa: E402
from tests.test_beat_studio import GROOVE, SR, beatboxed, record_into  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    s = make(tmp_path)
    s.project.settings.sample_rate = SR
    yield s
    s.engine.close()


def recorded_clip(studio):
    track = studio.add_beat_track()
    record_into(studio, track, beatboxed(studio, GROOVE), section=studio.project.ordered_sections()[0])
    return track, studio.project.clips_on(track.id)[-1]


# --------------------------------------------------------------------------
# Which patterns the Beat Box shows
# --------------------------------------------------------------------------
def test_the_beat_box_lists_drum_patterns_only(qt_app, studio):
    """A melody (or step-sequencer) pattern opened in the Beat Box as an empty
    kick/snare/hat grid, and a click there wrote drum hits into the melody."""
    from acapella.ui.beatbox_editor import BeatBoxEditor

    drums = studio.create_pattern()
    melody = studio.create_note_pattern()
    editor = BeatBoxEditor(studio)
    listed = [editor.picker.itemData(i) for i in range(editor.picker.count())]
    assert listed == [drums.id]
    editor.set_pattern(melody.id)
    assert editor.current_pattern_id() == drums.id


def test_a_new_drum_pattern_is_numbered_among_drum_patterns_and_never_repeats_a_name(studio):
    """After two melodies the first drum pattern was "Pattern 3"; after a delete
    the next one took a name already in the list."""
    studio.create_note_pattern()
    studio.create_note_pattern()
    first = studio.create_pattern()
    assert first.name == "Pattern 1"
    second = studio.create_pattern()
    studio.delete_pattern(first.id)
    third = studio.create_pattern()
    names = [p.name for p in studio.project.patterns]
    assert len(names) == len(set(names)), names
    assert second.name != third.name


def test_the_brush_follows_the_beat_box_after_an_undone_delete(qt_app, studio):
    """Undoing a delete showed the pattern in the Beat Box again while the brush
    stayed empty, so a click on a beat track painted nothing."""
    from acapella.ui.beatbox_editor import BeatBoxEditor

    pattern = studio.create_pattern()
    editor = BeatBoxEditor(studio)
    chosen: list[str] = []
    editor.patternChosen.connect(chosen.append)
    editor.set_pattern(pattern.id)
    editor._delete()
    assert chosen[-1] == ""
    studio.undo()
    editor.refresh()
    assert editor.current_pattern_id() == pattern.id
    assert chosen[-1] == pattern.id


def test_an_added_bass_row_is_not_called_hummed(qt_app, studio):
    from acapella.ui.beatbox_editor import BeatBoxEditor

    pattern = studio.create_pattern()
    lane = studio.add_lane(pattern.id, "bass")
    editor = BeatBoxEditor(studio)
    editor.set_pattern(pattern.id)
    pattern = studio.project.pattern_by_id(pattern.id)
    assert "hummed" not in editor.grid._lane_subtitle(pattern, lane)
    assert "notes" in editor.grid._lane_subtitle(pattern, lane)


# --------------------------------------------------------------------------
# Converting a beatbox take
# --------------------------------------------------------------------------
def test_converting_a_clip_twice_does_not_stack_a_second_copy_of_the_drums(studio):
    """Right-click > Convert to beatbox on an already converted take put a second
    identical block on top of the first: doubled drums, two patterns of one name."""
    track, clip = recorded_clip(studio)
    assert studio.convert_clips_to_beatbox([clip.id]) == 1
    blocks = [c for c in studio.project.pattern_clips if c.track_id == track.id]
    patterns = len(studio.project.patterns)
    depth = len(studio.session._undo)

    assert studio.convert_clips_to_beatbox([clip.id]) == 0
    assert studio.convert_track_to_beatbox(track.id) == 0
    again = studio.convert_clip_to_beatbox(clip.id)       # the Pitch tab's "Slice into a drum pattern"
    assert again is not None and again[1].id == blocks[0].id, "the pattern it already has"
    assert [c.id for c in studio.project.pattern_clips if c.track_id == track.id] == [b.id for b in blocks]
    assert len(studio.project.patterns) == patterns
    assert len(studio.session._undo) == depth, "nothing changed, so nothing to undo"

    studio.undo()                                         # undo the conversion: it can be made afresh
    assert studio.convert_clips_to_beatbox([clip.id]) == 1


def test_converted_patterns_never_share_a_name(studio):
    _t1, first = recorded_clip(studio)
    _t2, second = recorded_clip(studio)
    second.name = first.name
    studio.convert_clips_to_beatbox([first.id, second.id])
    names = [p.name for p in studio.project.patterns]
    assert len(names) == 2 and len(set(names)) == 2, names


def test_a_new_beat_track_is_not_named_like_the_beat_box_tab(studio):
    """"Beat Box" was the tab's name too; the Pitch tab then headed a take "Beat Box"."""
    assert studio.add_beat_track().name == "Vocal percussion"


# --------------------------------------------------------------------------
# Patterns copied
# --------------------------------------------------------------------------
def test_clone_and_make_unique_give_own_hits_and_distinct_names(studio):
    pattern = studio.create_pattern()
    studio.set_steps(pattern.id, "kick", [0, 8], True)
    one = studio.clone_pattern(pattern.id)
    two = studio.clone_pattern(pattern.id)
    assert one.name != two.name
    source_ids = {h.id for h in studio.project.pattern_by_id(pattern.id).hits}
    assert source_ids.isdisjoint(h.id for h in one.hits)
    track = studio.add_beat_track()
    placed = studio.paint_pattern(track.id, pattern.id, 0.0)
    unique = studio.make_pattern_unique(placed.id)
    assert "copy" in unique.name and unique.name not in (one.name, two.name)


# --------------------------------------------------------------------------
# The drum co-writer
# --------------------------------------------------------------------------
def test_leading_into_a_sibling_idea_is_not_named_x_to_x(studio):
    """Every idea from "Verse" has the root name "Verse", so leading into its
    half-time was called "Verse → Verse"."""
    pattern = studio.create_pattern("Verse")
    studio.set_steps(pattern.id, "kick", [0, 8], True)
    studio.set_steps(pattern.id, "snare", [4, 12], True)
    half = studio.cowrite_pattern(pattern.id, "halftime")
    lead = studio.cowrite_pattern(pattern.id, "transition", into_id=half.id)
    assert lead.name.startswith("Verse → ")
    assert lead.name != "Verse → Verse"
    assert "half-time" in lead.name
    other = studio.create_pattern("Chorus")
    studio.set_steps(other.id, "kick", [0, 4, 8, 12], True)
    assert D.transition(pattern, other)[0].name == "Verse → Chorus"


# --------------------------------------------------------------------------
# The sampler's pads
# --------------------------------------------------------------------------
def test_classic_pads_name_their_key_once(qt_app, tmp_path):
    """Classic mode labelled every pad "C4" over "C4"."""
    from acapella.ui.sampler_editor import SamplerEditor
    from tests.test_clip_edit import add_audio

    studio = make(tmp_path)
    t = np.arange(int(0.5 * SR)) / SR
    _take, clip = add_audio(studio, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    track = studio.send_to_sampler(clip.id, mode="classic")
    editor = SamplerEditor(studio, track.id)
    try:
        text = editor.pads[0].text()
        assert "\n" not in text and text
        studio.set_sampler(track.id, mode="slice")
        editor.reload()
        assert editor.pads[0].text().count("\n") == 1       # "Slice 1" over its key
    finally:
        editor.close()
        studio.engine.close()


def test_assign_to_track_offers_beat_tracks_for_drums(qt_app, studio):
    """Assign to track listed instrument tracks only, so a drum pattern could only
    be assigned where a brush click refuses to paint it."""
    from acapella.ui.pattern_bar import PatternBar

    beat = studio.add_beat_track()
    pattern = studio.create_pattern()
    bar = PatternBar(studio)
    bar.refresh()
    bar.select(pattern.id)
    assert [a.text() for a in bar.assign_menu().actions()] == [beat.name]
