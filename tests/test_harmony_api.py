"""Harmonies are new vocal tracks (Dec 2026): Studio.harmonize_to_new_tracks writes the Co-writer's
Harmonize onto new tracks, and nothing (the app or Claude) adds voices inside a take any more. Songs from
before still have in-take harmonies: those still render (test_harmony.py) and can be taken off.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def sung(midi: float, seconds: float = 0.6) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


@pytest.fixture
def sung_clip(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, np.concatenate([sung(60.0), sung(67.0)]))
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    keys = [note_key_for(analysis, note) for note in analysis.notes]
    assert len(keys) >= 2
    yield studio, clip, keys
    studio.engine.close()


def old_harmonies(clip, keys, semitones: float) -> None:
    """In-take harmony voices as a song from before Dec 2026 has them."""
    for key in keys:
        edit = clip.note_edit(key)
        edit.harmonies = list(edit.harmonies) + [float(semitones)]


def test_there_is_no_way_to_add_a_harmony_inside_a_take():
    from acapella.core.studio import Studio

    assert not hasattr(Studio, "add_harmony")


# --------------------------------------------------------------------------
# Harmonies as new tracks
# --------------------------------------------------------------------------
def test_harmonize_writes_new_vocal_tracks_in_one_undo_step(tmp_path):
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    try:
        melody = studio.project.tracks[0]
        before = [t.id for t in studio.project.tracks]
        notes_before = len(studio.project.part_for_track(melody).notes)
        depth = len(studio.session._undo)
        section = studio.project.ordered_sections()[0]
        made = studio.harmonize_to_new_tracks(melody.id, section.start_beat, section.end_beat)
        assert made and not set(made) & set(before)                 # new tracks, none of the old ones
        for track_id in made:
            track = studio.project.track_by_id(track_id)
            assert track.kind == "voice" and studio.project.part_for_track(track).notes
        assert len(studio.project.part_for_track(melody).notes) == notes_before   # the tune is untouched
        assert len(studio.session._undo) == depth + 1
        studio.undo()
        assert [t.id for t in studio.project.tracks] == before
    finally:
        studio.engine.close()


def test_harmonize_with_nothing_to_harmonize_does_nothing(tmp_path):
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    try:
        count = len(studio.project.tracks)
        assert studio.harmonize_to_new_tracks("nope") == []
        assert studio.harmonize_to_new_tracks(studio.project.tracks[0].id, 9000.0, 9004.0) == []
        assert len(studio.project.tracks) == count
    finally:
        studio.engine.close()


# --------------------------------------------------------------------------
# Taking them off
# --------------------------------------------------------------------------
def test_clearing_removes_the_voices(sung_clip):
    studio, clip, keys = sung_clip
    old_harmonies(clip, keys[:2], 7.0)
    assert studio.clear_harmonies(clip.id) == 2
    assert studio.project.clip_by_id(clip.id).note_edits == {}, \
        "a record with nothing left in it should be pruned away"


def test_clearing_can_be_aimed_at_one_note(sung_clip):
    studio, clip, keys = sung_clip
    old_harmonies(clip, keys[:2], 7.0)
    assert studio.clear_harmonies(clip.id, [keys[0]]) == 1

    remaining = studio.project.clip_by_id(clip.id).note_edits
    assert keys[0] not in remaining
    assert remaining[keys[1]].harmonies == [7.0]


def test_clearing_keeps_other_edits_on_the_note(sung_clip):
    """Only the voices go; a note that was also retuned stays retuned."""
    studio, clip, keys = sung_clip
    clip.note_edit(keys[0]).pitch = 2.0
    old_harmonies(clip, [keys[0]], 7.0)

    studio.clear_harmonies(clip.id)
    kept = studio.project.clip_by_id(clip.id).note_edits[keys[0]]
    assert kept.harmonies == [] and kept.pitch == 2.0


def test_clearing_nothing_does_nothing(sung_clip):
    studio, clip, _keys = sung_clip
    depth = len(studio.session._undo)
    assert studio.clear_harmonies(clip.id) == 0
    assert len(studio.session._undo) == depth
