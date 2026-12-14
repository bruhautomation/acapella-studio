"""Evening out how loud the notes are.

Balancing a phrase note by note is the tedious half of comping a stack. The
macro measures every note from the analysis's loudness envelope, aims each at
the median, and writes the difference as that note's own gain -- the same
control the Level tool writes, so it is one undo step and needs no new model.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings  # noqa: E402
from acapella.dsp.analysis import midi_to_hz, note_level  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_hand_edits import render  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

GAP = 0.12


def sung(midi: float, seconds: float, gain: float) -> np.ndarray:
    return (voice_like(float(midi_to_hz(midi)), seconds, sr=SR) * gain).astype(np.float32)


def uneven(tmp_path, gains=(1.0, 0.25, 0.7, 0.15)):
    """Four notes sung at markedly different levels."""
    studio = make(tmp_path)
    pieces = []
    for i, gain in enumerate(gains):
        pieces.append(sung(60 + 2 * i, 0.8, gain))
        pieces.append(np.zeros(int(SR * GAP), dtype=np.float32))
    _take, clip = add_audio(studio, np.concatenate(pieces))
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    return studio, clip, analysis


def note_levels(studio, clip) -> list[float]:
    """What each note measures now, from a fresh analysis."""
    analysis = Renderer(studio.session).analyse(clip)
    return [note_level(analysis, note) for note in analysis.notes]


def spread_db(levels) -> float:
    """How far apart the notes are, in dB."""
    usable = [level for level in levels if level > 1e-9]
    if len(usable) < 2:
        return 0.0
    quiet, loud = min(usable), max(usable)
    return 20.0 * float(np.log10(loud / quiet))


# --------------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------------
def test_a_notes_level_is_measured_from_its_own_span(tmp_path):
    _studio, _clip, analysis = uneven(tmp_path)
    levels = [note_level(analysis, note) for note in analysis.notes]
    assert len(levels) >= 4
    assert all(level > 0.0 for level in levels)
    assert spread_db(levels) > 10.0, "the fixture is supposed to be uneven"


def test_a_note_outside_the_envelope_measures_nothing(tmp_path):
    _studio, _clip, analysis = uneven(tmp_path)
    note = analysis.notes[0]
    analysis.level = np.zeros(0)
    assert note_level(analysis, note) == 0.0


# --------------------------------------------------------------------------
# The macro
# --------------------------------------------------------------------------
def test_levelling_brings_the_notes_together(tmp_path):
    studio, clip, _analysis = uneven(tmp_path)
    before = spread_db(note_levels(studio, clip))

    moved = studio.level_notes(clip.id)
    assert moved >= 3

    gains = [edit.gain_db for edit in clip.note_edits.values()]
    assert gains, "nothing was written"
    # The quiet notes come up and the loud ones come down.
    assert max(gains) > 0.5 and min(gains) < -0.5
    assert before > 10.0


def test_the_rendered_notes_end_up_closer_together(tmp_path):
    studio, clip, analysis = uneven(tmp_path)

    def rendered_levels(audio):
        out = []
        for note in analysis.notes:
            lo = int((note.start + 0.15) * SR)
            hi = int((note.end - 0.15) * SR)
            if hi > lo:
                out.append(float(np.sqrt(np.mean(np.square(audio[lo:hi])))))
        return out

    before = rendered_levels(render(studio))
    studio.level_notes(clip.id)
    after = rendered_levels(render(studio))

    assert spread_db(after) < spread_db(before) * 0.5, (
        f"{spread_db(before):.1f} dB apart before, {spread_db(after):.1f} dB after"
    )


def test_strength_decides_how_far_it_goes(tmp_path):
    studio, clip, _analysis = uneven(tmp_path)
    studio.level_notes(clip.id, strength=0.5)
    half = {key: edit.gain_db for key, edit in clip.note_edits.items()}

    clip.note_edits.clear()
    studio.level_notes(clip.id, strength=1.0)
    full = {key: edit.gain_db for key, edit in clip.note_edits.items()}

    for key, gain in half.items():
        assert abs(gain) < abs(full[key]) + 0.01
        assert abs(gain) == pytest.approx(abs(full[key]) / 2.0, abs=0.4)


def test_no_strength_changes_nothing(tmp_path):
    studio, clip, _analysis = uneven(tmp_path)
    assert studio.level_notes(clip.id, strength=0.0) == 0
    assert clip.note_edits == {}


def test_only_the_notes_asked_for_are_touched(tmp_path):
    studio, clip, analysis = uneven(tmp_path)
    keys = [note_key_for(analysis, note) for note in analysis.notes[:2]]

    studio.level_notes(clip.id, keys=keys)
    assert set(clip.note_edits) <= set(keys)


def test_no_change_is_not_an_undo_step(tmp_path):
    studio, clip, _analysis = uneven(tmp_path)
    studio.level_notes(clip.id)
    depth = len(studio.session._undo)

    assert studio.level_notes(clip.id) == 0, "already level"
    assert len(studio.session._undo) == depth


def test_levelling_is_one_undo_step(tmp_path):
    studio, clip, _analysis = uneven(tmp_path)
    depth = len(studio.session._undo)

    studio.level_notes(clip.id)
    assert len(studio.session._undo) == depth + 1
    assert studio.session.undo()
    assert studio.project.clip_by_id(clip.id).note_edits == {}


def test_no_note_is_moved_absurdly_far(tmp_path):
    studio, clip, _analysis = uneven(tmp_path, gains=(1.0, 0.01, 1.0, 1.0))
    studio.level_notes(clip.id)
    for edit in clip.note_edits.values():
        assert abs(edit.gain_db) <= studio.MAX_LEVEL_DB + 0.01


def test_a_clip_with_one_note_is_left_alone(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sung(60, 1.0, 0.8))
    clip.correction = CorrectionSettings(enabled=False)
    assert studio.level_notes(clip.id) == 0


def test_an_unknown_clip_is_refused(tmp_path):
    studio, _clip, _analysis = uneven(tmp_path)
    assert studio.level_notes("nope") == 0
