"""Adding, duplicating and deleting parts."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import PartRole, WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


def make(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Parts"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Parts")
    return studio


def test_a_new_part_gets_a_score_to_write_into(tmp_path):
    studio = make(tmp_path)
    track = studio.add_track("Descant", PartRole.SOPRANO)

    assert track.part_id, "a part with no score cannot be sung against"
    part = studio.project.part_for_track(track)
    assert part is not None and part.notes == []
    assert part.role is PartRole.SOPRANO
    assert track.fx.slots, "it should arrive with a starting chain"


def test_notes_can_be_written_into_a_brand_new_part(tmp_path):
    studio = make(tmp_path)
    track = studio.add_track("Descant", PartRole.SOPRANO)
    added = studio.add_score_note(track.part_id, 0.0, 2.0, 72)
    assert added is not None
    assert len(studio.project.part_for_track(track).notes) == 1


def test_a_new_part_joins_the_choir_bus(tmp_path):
    studio = make(tmp_path)
    choir = next(b for b in studio.project.buses if b.name == "Choir")
    assert studio.add_track("Alto 2", PartRole.ALTO).output == choir.id
    assert studio.add_track("Solo", PartRole.LEAD).output == "master"


def test_duplicating_copies_the_notes_but_not_the_recordings(tmp_path):
    studio = make(tmp_path)
    source = studio.project.tracks[0]
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)

    copy = studio.duplicate_track(source.id)
    assert copy is not None and copy.id != source.id
    assert copy.part_id != source.part_id

    original_notes = studio.project.part_for_track(source).notes
    copied_notes = studio.project.part_for_track(copy).notes
    assert [n.pitch for n in copied_notes] == [n.pitch for n in original_notes]
    assert {n.id for n in copied_notes}.isdisjoint({n.id for n in original_notes})
    assert not studio.project.clips_on(copy.id), "recordings are not duplicated"
    assert studio.project.tracks.index(copy) == studio.project.tracks.index(source) + 1


def test_editing_a_duplicate_leaves_the_original_alone(tmp_path):
    studio = make(tmp_path)
    source = studio.project.tracks[0]
    copy = studio.duplicate_track(source.id)
    studio.transpose_part(copy.part_id, 12)

    original = [n.pitch for n in studio.project.part_for_track(source).notes]
    duplicated = [n.pitch for n in studio.project.part_for_track(copy).notes]
    assert duplicated == [p + 12 for p in original]


def test_deleting_a_part_takes_its_score_and_clips_with_it(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    part_id = track.part_id
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    section = studio.project.ordered_sections()[0]
    studio.set_status(section.id, track.id, WorkStatus.RECORDED)

    assert studio.delete_track(track.id)
    assert studio.project.track_by_id(track.id) is None
    assert studio.project.score.part_by_id(part_id) is None
    assert not studio.project.clips_on(track.id)
    assert not studio.project.takes_for(track.id)
    assert track.id not in studio.project.progress.get(section.id, {})


def test_deleting_a_part_keeps_the_audio_files(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    clip = add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    path = studio.session.audio_dir / studio.project.take_by_id(clip.take_id).file
    assert path.exists()

    studio.delete_track(track.id)
    assert path.exists(), "singing must not be destroyed by removing a part"


def test_changing_a_role_recolours_the_part(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    assert studio.set_track_role(track.id, PartRole.BASS)
    assert track.role is PartRole.BASS
    assert studio.project.part_for_track(track).role is PartRole.BASS
    assert studio.project.part_for_track(track).color == track.color
    assert not studio.set_track_role(track.id, PartRole.BASS), "no change, no edit"


def test_part_changes_are_undoable(tmp_path):
    studio = make(tmp_path)
    before = len(studio.project.tracks)
    studio.add_track("Temporary")
    assert len(studio.project.tracks) == before + 1
    assert studio.session.undo()
    assert len(studio.project.tracks) == before
    assert len(studio.project.score.parts) == before
