"""Editing the written parts: add, move, resize, delete, quantize, transpose."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import score_edit  # noqa: E402
from acapella.core.model import Note, ScorePart  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.midi_fixtures import CHORDS, satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


def part_of(*notes: tuple[float, float, int]) -> ScorePart:
    return ScorePart(notes=[Note(start_beat=a, end_beat=b, pitch=p) for a, b, p in notes])


def spans(part: ScorePart) -> list[tuple[float, float, int]]:
    return [(n.start_beat, n.end_beat, n.pitch) for n in part.notes]


def make(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Score"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Score")
    return studio


# -- the monophony invariant ------------------------------------------------
def test_notes_get_a_stable_id():
    part = part_of((0, 1, 60), (1, 2, 62))
    ids = [n.id for n in part.notes]
    assert len(set(ids)) == 2 and all(ids)


def test_normalise_trims_overlaps_and_drops_slivers():
    part = part_of((0.0, 2.0, 60), (1.0, 3.0, 62), (3.0, 3.0001, 64))
    score_edit.normalise(part)
    assert spans(part) == [(0.0, 1.0, 60), (1.0, 3.0, 62)]


def test_normalise_clamps_pitch_and_time():
    part = part_of((-5.0, 1.0, 200), (2.0, 3.0, -30))
    score_edit.normalise(part)
    assert part.notes[0].start_beat == 0.0
    assert all(score_edit.LOWEST_PITCH <= n.pitch <= score_edit.HIGHEST_PITCH
               for n in part.notes)


# -- adding -----------------------------------------------------------------
def test_adding_a_note_makes_room_for_itself():
    part = part_of((0.0, 4.0, 60))
    added = score_edit.add(part, 1.0, 2.0, 67)
    assert added is not None
    assert spans(part) == [(0.0, 1.0, 60), (1.0, 2.0, 67)]


def test_adding_over_a_note_entirely_replaces_it():
    part = part_of((1.0, 2.0, 60))
    score_edit.add(part, 0.0, 4.0, 67)
    assert spans(part) == [(0.0, 4.0, 67)]


def test_a_zero_length_note_is_refused():
    part = part_of()
    assert score_edit.add(part, 1.0, 1.0, 60) is None
    assert part.notes == []


# -- moving and resizing ----------------------------------------------------
def test_moving_a_note_in_time_and_pitch():
    part = part_of((0.0, 1.0, 60), (2.0, 3.0, 62))
    target = part.notes[0].id
    score_edit.move(part, [target], delta_beats=4.0, delta_pitch=2)
    moved = next(n for n in part.notes if n.id == target)
    assert (moved.start_beat, moved.end_beat, moved.pitch) == (4.0, 5.0, 62)


def test_moving_never_goes_before_the_start_of_the_song():
    part = part_of((1.0, 2.0, 60))
    score_edit.move(part, [part.notes[0].id], delta_beats=-10.0, delta_pitch=0)
    assert part.notes[0].start_beat == pytest.approx(0.0)
    assert part.notes[0].end_beat == pytest.approx(1.0), "length is preserved"


def test_a_moved_note_wins_the_space_it_lands_on():
    part = part_of((0.0, 1.0, 60), (2.0, 4.0, 62))
    mover = part.notes[0].id
    score_edit.move(part, [mover], delta_beats=2.5, delta_pitch=0)
    moved = next(n for n in part.notes if n.id == mover)
    other = next(n for n in part.notes if n.id != mover)
    assert (moved.start_beat, moved.end_beat) == (2.5, 3.5)
    assert other.end_beat == pytest.approx(2.5), "the static note is trimmed"


def test_resizing_from_either_edge():
    part = part_of((1.0, 2.0, 60))
    note_id = part.notes[0].id
    score_edit.resize(part, [note_id], 1.0, "end")
    assert part.notes[0].end_beat == pytest.approx(3.0)
    score_edit.resize(part, [note_id], 0.5, "start")
    assert part.notes[0].start_beat == pytest.approx(1.5)


def test_resizing_cannot_invert_a_note():
    part = part_of((1.0, 2.0, 60))
    score_edit.resize(part, [part.notes[0].id], -50.0, "end")
    assert part.notes[0].end_beat > part.notes[0].start_beat


# -- bulk operations --------------------------------------------------------
def test_deleting():
    part = part_of((0, 1, 60), (1, 2, 62), (2, 3, 64))
    removed = score_edit.remove(part, [part.notes[0].id, part.notes[2].id])
    assert removed == 2
    assert spans(part) == [(1, 2, 62)]


def test_quantizing_starts_and_lengths():
    part = part_of((0.13, 0.9, 60), (1.1, 1.6, 62))
    score_edit.quantize(part, [], step_beats=0.5, lengths_too=True)
    assert part.notes[0].start_beat == pytest.approx(0.0)
    assert part.notes[1].start_beat == pytest.approx(1.0)
    assert all((n.end_beat - n.start_beat) % 0.5 == pytest.approx(0.0) for n in part.notes)


def test_transposing_the_whole_part():
    part = part_of((0, 1, 60), (1, 2, 62))
    score_edit.transpose(part, 12)
    assert [n.pitch for n in part.notes] == [72, 74]


# -- through the controller -------------------------------------------------
def test_editing_a_part_through_the_studio(tmp_path):
    studio = make(tmp_path)
    part = studio.project.score.parts[0]
    original = len(part.notes)

    added = studio.add_score_note(part.id, 20.0, 21.0, 72)
    assert added is not None
    assert len(part.notes) == original + 1

    studio.move_score_notes(part.id, [added.id], 1.0, -2)
    moved = next(n for n in part.notes if n.id == added.id)
    assert (moved.start_beat, moved.pitch) == (21.0, 70)

    assert studio.remove_score_notes(part.id, [added.id]) == 1
    assert len(part.notes) == original


def test_score_edits_are_undoable(tmp_path):
    studio = make(tmp_path)
    part = studio.project.score.parts[0]
    before = [(n.start_beat, n.pitch) for n in part.notes]

    studio.transpose_part(part.id, 5)
    after = studio.project.score.parts[0]
    assert [n.pitch for n in after.notes] != [p for _s, p in before]

    assert studio.session.undo()
    assert [(n.start_beat, n.pitch) for n in studio.project.score.parts[0].notes] == before


def test_editing_the_score_retargets_pitch_correction(tmp_path):
    """A clip tuned to the written part must follow when that part changes."""
    from acapella.dsp.analysis import hz_to_midi
    from acapella.dsp import analysis
    from acapella.dsp.render import RenderRequest, Renderer
    from tests.test_render import BEAT, rendered_pitch

    studio = make(tmp_path)
    clip = add_take(studio.session, 0, sing_part(0, cents_flat=0.0), correct=True)
    part = studio.project.score.parts[0]

    renderer = Renderer(studio.session)
    first = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert rendered_pitch(first, 0) == pytest.approx(CHORDS[0][0], abs=0.25)

    # Move the first written note up a tone; the recording should follow it.
    studio.renderer = renderer
    studio.transpose_part(part.id, 2, [part.notes[0].id])
    second = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert rendered_pitch(second, 0) == pytest.approx(CHORDS[0][0] + 2, abs=0.3)


def test_note_ids_survive_a_save_and_reopen(tmp_path):
    studio = make(tmp_path)
    part = studio.project.score.parts[0]
    ids = [n.id for n in part.notes]
    studio.save_project()

    reopened = Session.open(studio.session.folder)
    assert [n.id for n in reopened.project.score.parts[0].notes] == ids


def test_a_score_without_ids_still_loads(tmp_path):
    import json

    studio = make(tmp_path)
    song = studio.save_project()
    data = json.loads(song.read_text(encoding="utf-8"))
    for p in data["score"]["parts"]:
        for note in p["notes"]:
            note.pop("id", None)
    song.write_text(json.dumps(data), encoding="utf-8")

    reopened = Session.open(song.parent)
    notes = reopened.project.score.parts[0].notes
    assert notes and all(n.id for n in notes), "fresh ids should be generated"


# -- audition ---------------------------------------------------------------
def test_preview_mixes_into_the_output_and_then_stops():
    from acapella.audio.engine import AudioEngine

    engine = AudioEngine(sample_rate=48000)
    engine.preview(np.ones(500, dtype=np.float32) * 0.5)

    out = np.zeros((256, 2), dtype=np.float32)
    engine._mix_preview(out, 256)
    assert np.allclose(out, 0.5)

    out[:] = 0.0
    engine._mix_preview(out, 256)          # 244 samples left, then silence
    assert np.allclose(out[:244], 0.5)
    assert np.allclose(out[244:], 0.0)

    out[:] = 0.0
    engine._mix_preview(out, 256)
    assert np.allclose(out, 0.0)
    assert engine._preview is None


def test_preview_replaces_rather_than_layers():
    from acapella.audio.engine import AudioEngine

    engine = AudioEngine(sample_rate=48000)
    engine.preview(np.ones(100, dtype=np.float32))
    engine.preview(np.full(100, 0.25, dtype=np.float32))
    out = np.zeros((100, 2), dtype=np.float32)
    engine._mix_preview(out, 100)
    assert np.allclose(out, 0.25)

    engine.stop_preview()
    out[:] = 0.0
    engine._mix_preview(out, 100)
    assert np.allclose(out, 0.0)
