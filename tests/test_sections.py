"""Section editing: boundaries, splitting, merging, adding, deleting."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import sections  # noqa: E402
from acapella.core.model import WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.core.timebase import TempoMap, TimeSignatureEvent  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


def make(tmp_path: Path) -> Studio:
    """A project with roomy sections, so clamping does not mask what is tested.

    The MIDI fixture is only two bars long; these tests are about editing, so
    the sections are widened to four bars each first.
    """
    studio = Studio(Session.new("Sections"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    verse, chorus = studio.project.ordered_sections()
    verse.start_beat, verse.end_beat = 0.0, 16.0
    chorus.start_beat, chorus.end_beat = 16.0, 32.0
    studio.save_project(tmp_path / "Sections")
    return studio


def names(studio: Studio) -> list[str]:
    return [s.name for s in studio.project.ordered_sections()]


# -- snapping ---------------------------------------------------------------
def test_snapping_to_bars_and_divisions():
    tm = TempoMap()                                    # 4/4
    assert sections.snap_beat(tm, 3.9) == pytest.approx(4.0)
    assert sections.snap_beat(tm, 4.1) == pytest.approx(4.0)
    assert sections.snap_beat(tm, 5.9) == pytest.approx(4.0)   # nearer bar 2
    assert sections.snap_beat(tm, 6.1) == pytest.approx(8.0)   # nearer bar 3
    assert sections.snap_beat(tm, 5.4, division=4) == pytest.approx(5.0)
    assert sections.snap_beat(tm, 5.6, division=8) == pytest.approx(5.5)
    assert sections.snap_beat(tm, -3.0) == pytest.approx(0.0)


def test_snapping_follows_the_time_signature():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 3, 4)])
    assert sections.snap_beat(tm, 2.6) == pytest.approx(3.0)
    assert sections.snap_beat(tm, 3.4) == pytest.approx(3.0)


# -- boundaries -------------------------------------------------------------
def test_dragging_a_boundary_moves_both_sides(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    assert verse.end_beat == pytest.approx(chorus.start_beat)

    assert studio.move_section_boundary(verse.id, "end", 11.0)
    assert verse.end_beat == pytest.approx(12.0)       # snapped to the bar
    assert chorus.start_beat == pytest.approx(12.0), "no gap may open up"


def test_a_boundary_cannot_swallow_its_neighbour(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    studio.move_section_boundary(verse.id, "end", 999.0, snap=False)
    assert verse.end_beat <= chorus.end_beat - sections.MIN_LENGTH
    assert chorus.end_beat - chorus.start_beat >= sections.MIN_LENGTH


def test_dragging_a_start_edge_carries_the_previous_section(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    assert studio.move_section_boundary(chorus.id, "start", 8.0)
    assert chorus.start_beat == pytest.approx(8.0)
    assert verse.end_beat == pytest.approx(8.0)


# -- structure --------------------------------------------------------------
def test_splitting_and_merging_round_trip(tmp_path):
    studio = make(tmp_path)
    verse = studio.project.ordered_sections()[0]
    original_end = verse.end_beat

    tail = studio.split_section(verse.id, 8.0)
    assert tail is not None
    assert len(studio.project.sections) == 3
    assert verse.end_beat == pytest.approx(8.0)
    assert tail.start_beat == pytest.approx(8.0)
    assert tail.end_beat == pytest.approx(original_end)

    assert studio.merge_section(verse.id)
    assert len(studio.project.sections) == 2
    assert studio.project.section_by_id(verse.id).end_beat == pytest.approx(original_end)


def test_a_split_must_leave_something_on_both_sides(tmp_path):
    studio = make(tmp_path)
    verse = studio.project.ordered_sections()[0]
    assert studio.split_section(verse.id, verse.start_beat, snap=False) is None
    assert studio.split_section(verse.id, verse.end_beat, snap=False) is None
    assert len(studio.project.sections) == 2


def test_merging_the_last_section_does_nothing(tmp_path):
    studio = make(tmp_path)
    last = studio.project.ordered_sections()[-1]
    assert not studio.merge_section(last.id)
    assert len(studio.project.sections) == 2


def test_adding_a_section_lands_after_the_chosen_one(tmp_path):
    studio = make(tmp_path)
    chorus = studio.project.ordered_sections()[1]
    added = studio.add_section(chorus.id, bars=2, name="Tag")
    assert added.start_beat == pytest.approx(chorus.end_beat)
    assert added.end_beat > added.start_beat
    assert names(studio) == ["Verse", "Chorus", "Tag"]


def test_deleting_a_section_leaves_no_gap(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    end = chorus.end_beat

    assert studio.delete_section(chorus.id)
    remaining = studio.project.ordered_sections()
    assert len(remaining) == 1
    assert remaining[0].id == verse.id
    assert remaining[0].end_beat == pytest.approx(end), "the span must be absorbed"


def test_deleting_the_first_section_absorbs_backwards(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    start = verse.start_beat
    studio.delete_section(verse.id)
    assert studio.project.ordered_sections()[0].start_beat == pytest.approx(start)


def test_renaming(tmp_path):
    studio = make(tmp_path)
    verse = studio.project.ordered_sections()[0]
    assert studio.rename_section(verse.id, "  Intro  ")
    assert verse.name == "Intro"
    assert not studio.rename_section(verse.id, "   ")
    assert not studio.rename_section("nope", "x")


# -- knock-on effects -------------------------------------------------------
def test_clips_follow_the_section_they_now_sit_in(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    clip = add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    clip.start_beat = 18.0
    sections.reassign_clips(studio.project)
    assert clip.section_id == chorus.id

    # Drag the verse out over its start. Changed on purpose (recording audit,
    # "ownership by range"): a clip is filed by its first beat, which is now in
    # the verse. Clips no longer begin in their count-in -- recording starts the
    # clip on the downbeat and keeps the count-in as a handle -- so this no longer
    # moves chorus takes into the verse; "mostly covers" did, the other way round.
    studio.move_section_boundary(verse.id, "end", 19.0)
    assert verse.end_beat == pytest.approx(20.0)
    assert clip.section_id == verse.id

    # Move the clip so it mostly sits in the verse, and it follows.
    clip.start_beat = 12.0
    sections.reassign_clips(studio.project)
    assert clip.section_id == verse.id


def test_section_edits_are_undoable(tmp_path):
    studio = make(tmp_path)
    verse = studio.project.ordered_sections()[0]
    original = verse.end_beat

    studio.move_section_boundary(verse.id, "end", 11.0)
    assert studio.project.ordered_sections()[0].end_beat != original
    assert studio.session.undo()
    assert studio.project.ordered_sections()[0].end_beat == pytest.approx(original)


def test_progress_for_a_deleted_section_is_cleaned_up(tmp_path):
    studio = make(tmp_path)
    _verse, chorus = studio.project.ordered_sections()
    studio.set_status(chorus.id, studio.project.tracks[0].id, WorkStatus.APPROVED)
    assert chorus.id in studio.project.progress

    studio.delete_section(chorus.id)
    assert chorus.id not in studio.project.progress


# -- QA: a one-bar section could not be split; adding a section moved labels --
def test_a_one_bar_section_splits_on_the_beat_grid(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    sections.move_boundary(studio.project, verse.id, "end", 4.0)     # Verse is one bar
    tail = studio.split_section(verse.id, 1.8)                       # bar lines are its edges
    assert tail is not None
    assert tail.start_beat == pytest.approx(2.0)
    assert verse.end_beat == pytest.approx(2.0)


def test_a_split_that_cannot_happen_says_why(tmp_path):
    studio = make(tmp_path)
    verse, _chorus = studio.project.ordered_sections()
    assert studio.split_section(verse.id, 0.05) is None
    assert "edge" in studio.last_split_problem
    assert studio.split_section(verse.id, 20.0) is None
    assert "not inside" in studio.last_split_problem


def test_adding_a_section_between_two_keeps_every_label_on_its_music(tmp_path):
    studio = make(tmp_path)
    verse, chorus = studio.project.ordered_sections()
    sections.move_boundary(studio.project, verse.id, "end", 4.0)
    sections.move_boundary(studio.project, chorus.id, "end", 8.0)
    sections.fit_to_song(studio.project, studio.project.score.tempo_map)
    chorus_span = (chorus.start_beat, chorus.end_beat)
    notes_before = [(n.start_beat, n.pitch) for t in studio.project.score.parts
                    for n in t.notes]

    added = studio.add_section(verse.id)
    assert added is not None
    assert (chorus.start_beat, chorus.end_beat) == chorus_span, "the chorus stays on the chorus"
    assert verse.start_beat == 0.0 and added.end_beat == pytest.approx(4.0)
    assert names(studio)[:3] == ["Verse", "New section", "Chorus"]
    assert [(n.start_beat, n.pitch) for t in studio.project.score.parts
            for n in t.notes] == notes_before
