"""Deciding for yourself where one note ends and the next begins.

Automatic segmentation is a guess. A wrong boundary is not a cosmetic problem:
every per-note edit made afterwards lands on the wrong stretch of audio, so the
pitch tool moves half a word and the level tool ducks the wrong syllable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import midi_to_hz, resegment  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

WOBBLE = 2.0 ** (0.4 / 12.0) - 1.0          # a fraction, not semitones


def sung(midi: float, seconds: float) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR, vibrato=WOBBLE)


def two_notes(tmp_path):
    """Two sung notes with a gap, which the analyser separates by itself."""
    studio = make(tmp_path)
    audio = np.concatenate([
        sung(60, 0.8), np.zeros(int(SR * 0.15), dtype=np.float32), sung(64, 0.8),
    ])
    _take, clip = add_audio(studio, audio)
    clip.correction = CorrectionSettings(enabled=False)
    take = studio.project.take_by_id(clip.take_id)
    return studio, take, clip


def notes_of(studio, take_id):
    return Renderer(studio.session).analyse_take(take_id).notes


# --------------------------------------------------------------------------
# The arithmetic, on its own
# --------------------------------------------------------------------------
def test_a_join_dissolves_the_boundary_between_two_notes(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    analysis = Renderer(studio.session).analyse_take(take.id)
    assert len(analysis.notes) == 2
    first, second = analysis.notes

    boundary = (first.end + second.start) / 2.0
    joined = resegment(analysis, joins=[boundary])
    assert len(joined.notes) == 1
    assert joined.notes[0].start == pytest.approx(first.start)
    assert joined.notes[0].end == pytest.approx(second.end)


def one_note_over(pitches) -> an.ClipAnalysis:
    """An analysis holding a single note over a pitch track of ``pitches``.

    Built by hand rather than sung: the point is what resegment() measures, and
    asking the analyser for a single note spanning two pitches means fighting
    it -- correctly -- over where that note should have been split already.
    """
    hop = 0.0058
    times = np.arange(0.0, 1.2, hop)
    hz = np.asarray([float(midi_to_hz(pitches(t))) for t in times], dtype=float)
    track = an.F0Track(
        times=times, f0=hz,
        voiced=np.ones(times.size, dtype=bool),
        probability=np.full(times.size, 0.9),
        hop_seconds=hop, duration=1.2,
    )
    return an.ClipAnalysis(
        sample_rate=SR, duration=1.2, f0=track,
        notes=[an.DetectedNote(start=0.0, end=1.2, midi=63.5)],
    )


def test_a_split_cuts_a_note_and_re_measures_both_halves():
    """Each half reports its own pitch, not the one the parent note had."""
    analysis = one_note_over(lambda t: 60.0 if t < 0.6 else 67.0)
    split = resegment(analysis, splits=[0.6])

    assert len(split.notes) == 2
    left, right = split.notes
    assert right.start == pytest.approx(0.6)
    assert left.end == pytest.approx(0.6)
    assert left.midi == pytest.approx(60.0, abs=0.1)
    assert right.midi == pytest.approx(67.0, abs=0.1)
    assert analysis.notes[0].midi == 63.5, "the original is left alone"


def test_a_split_of_a_sung_note_keeps_both_halves_in_time(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sung(60, 1.4))
    analysis = Renderer(studio.session).analyse_take(clip.take_id)
    whole = max(analysis.notes, key=lambda n: n.duration)
    cut = whole.start + whole.duration / 2

    split = resegment(analysis, splits=[cut])
    halves = [n for n in split.notes if whole.start - 1e-6 <= n.start < whole.end]
    assert len(halves) == 2
    assert halves[0].end == pytest.approx(cut)
    assert halves[1].end == pytest.approx(whole.end)
    assert all(n.midi == pytest.approx(60.0, abs=0.4) for n in halves)


def test_a_separation_nowhere_near_a_boundary_does_nothing(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    analysis = Renderer(studio.session).analyse_take(take.id)
    assert len(resegment(analysis, joins=[10.0]).notes) == len(analysis.notes)
    assert len(resegment(analysis, splits=[10.0]).notes) == len(analysis.notes)


def test_a_split_too_close_to_the_edge_is_refused(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    analysis = Renderer(studio.session).analyse_take(take.id)
    first = analysis.notes[0]
    assert len(resegment(analysis, splits=[first.start + 0.001]).notes) == len(analysis.notes)


def test_joining_then_splitting_puts_the_boundary_where_asked(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    analysis = Renderer(studio.session).analyse_take(take.id)
    first, second = analysis.notes
    boundary = (first.end + second.start) / 2.0

    both = resegment(analysis, splits=[boundary + 0.2], joins=[boundary])
    assert len(both.notes) == 2
    assert both.notes[1].start == pytest.approx(boundary + 0.2)


def test_an_analysis_with_no_separations_is_returned_untouched(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    analysis = Renderer(studio.session).analyse_take(take.id)
    assert resegment(analysis) is analysis


# --------------------------------------------------------------------------
# Through the studio
# --------------------------------------------------------------------------
def test_splitting_a_note_changes_what_the_renderer_reports(tmp_path):
    studio = make(tmp_path)
    audio = np.concatenate([sung(60, 0.7), sung(67, 0.7)])
    _take, clip = add_audio(studio, audio)
    before = notes_of(studio, clip.take_id)
    whole = max(before, key=lambda n: n.duration)

    assert studio.split_note(clip.take_id, whole.start + whole.duration / 2)
    after = notes_of(studio, clip.take_id)
    assert len(after) == len(before) + 1


def test_joining_two_notes_through_the_studio(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    before = notes_of(studio, take.id)
    boundary = (before[0].end + before[1].start) / 2.0

    assert studio.join_notes(take.id, boundary)
    assert len(notes_of(studio, take.id)) == len(before) - 1


def test_joining_undoes_a_split_you_made_yourself(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    first = notes_of(studio, take.id)[0]
    point = first.start + first.duration / 2

    assert studio.split_note(take.id, point)
    assert take.note_splits == [pytest.approx(point)]
    assert studio.join_notes(take.id, point)
    assert take.note_splits == [], "the split is removed rather than opposed"
    assert take.note_joins == []


def test_the_same_separation_twice_is_not_an_edit(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    first = notes_of(studio, take.id)[0]
    point = first.start + first.duration / 2
    assert studio.split_note(take.id, point)
    depth = len(studio.session._undo)
    assert not studio.split_note(take.id, point + 0.001)
    assert len(studio.session._undo) == depth, "no undo step for nothing"


def test_separations_are_undoable_and_resettable(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    first = notes_of(studio, take.id)[0]
    studio.split_note(take.id, first.start + first.duration / 2)
    assert studio.session.undo()
    assert studio.project.take_by_id(take.id).note_splits == []

    studio.split_note(take.id, first.start + first.duration / 2)
    assert studio.clear_note_separations(take.id)
    assert not studio.project.take_by_id(take.id).has_separations()
    assert not studio.clear_note_separations(take.id), "nothing left to clear"


def test_an_unknown_take_is_refused(tmp_path):
    studio, _take, _clip = two_notes(tmp_path)
    assert not studio.split_note("nope", 0.5)
    assert not studio.join_notes("nope", 0.5)


# --------------------------------------------------------------------------
# What it costs, and what it survives
# --------------------------------------------------------------------------
def test_moving_a_boundary_does_not_re_run_pitch_detection(tmp_path):
    """The expensive pass is keyed on the audio alone."""
    studio, take, _clip = two_notes(tmp_path)
    renderer = Renderer(studio.session)
    renderer.analyse_take(take.id)
    raw_key = renderer._raw_take_key(take.id)
    assert raw_key in renderer._analysis

    first = notes_of(studio, take.id)[0]
    studio.split_note(take.id, first.start + first.duration / 2)

    assert renderer._raw_take_key(take.id) == raw_key, "the audio has not changed"
    assert renderer._take_analysis_key(take.id) != raw_key, "but the notes have"
    assert raw_key in renderer._analysis, "the pitch pass is still cached"


def test_a_clips_own_notes_follow_the_separation(tmp_path):
    studio, take, clip = two_notes(tmp_path)
    renderer = Renderer(studio.session)
    before = len(renderer.analyse(clip).notes)

    boundary = renderer.analyse_take(take.id).notes[0].end + 0.07
    studio.join_notes(take.id, boundary)
    assert len(Renderer(studio.session).analyse(clip).notes) <= before


def test_separations_belong_to_the_take_and_survive_a_save(tmp_path):
    studio, take, _clip = two_notes(tmp_path)
    first = notes_of(studio, take.id)[0]
    point = first.start + first.duration / 2
    studio.split_note(take.id, point)
    studio.save_project()

    reopened = Session.open(studio.session.folder).project.take_by_id(take.id)
    assert reopened.note_splits == [pytest.approx(point)]
    assert reopened.has_separations()


def test_a_note_edit_stays_on_the_half_it_was_made_on(tmp_path):
    """Splitting a note must not silently move an edit to the other half."""
    from acapella.dsp.correct import note_key_for

    studio = make(tmp_path)
    audio = np.concatenate([sung(60, 0.7), sung(67, 0.7)])
    _take, clip = add_audio(studio, audio)
    renderer = Renderer(studio.session)
    whole = max(renderer.analyse(clip).notes, key=lambda n: n.duration)
    key = note_key_for(renderer.analyse(clip), whole)
    clip.note_edit(key).pitch = 2.0

    studio.split_note(clip.take_id, whole.start + whole.duration / 2)
    after = Renderer(studio.session).analyse(clip)
    keys = {note_key_for(after, n) for n in after.notes}
    assert key in keys, "the first half keeps the note's identity"
    assert clip.note_edits[key].pitch == 2.0
