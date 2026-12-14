"""Per-note edits: the parameters Melodyne puts under its separate tools.

Pitch is covered in test_hand_edits.py. This is the rest of the record --
vibrato (modulation), drift, level and mute -- each measured in the rendered
audio, plus the record's own bookkeeping and its round trip through a save.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, NoteEdit, PitchMode  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import hz_to_midi, midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_hand_edits import render  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

def as_fraction(semitones: float) -> float:
    """voice_like takes vibrato as a fraction of the frequency, not semitones.

    Handing it semitones makes a siren rather than a singer: 0.4 there is a
    ±40% swing, close to seven semitones, which pitch detection rightly
    refuses to call one note.
    """
    return 2.0 ** (semitones / 12.0) - 1.0


#: Half a semitone either way at 5.5 Hz -- ordinary singing vibrato.
VIBRATO = as_fraction(0.5)
HELD = 1.3


# --------------------------------------------------------------------------
# Material
# --------------------------------------------------------------------------
def pick(analysis, midi: float):
    """The held note sung at ``midi``, not some fragment of it."""
    near = [n for n in analysis.notes if abs(n.midi - midi) < 1.5]
    assert near, f"nothing detected near {midi}: {[round(n.midi, 1) for n in analysis.notes]}"
    note = max(near, key=lambda n: n.duration)
    assert note.duration > HELD * 0.5, (
        f"note at {midi} came back as a {note.duration * 1000:.0f} ms fragment; "
        "the segmenter has split a held note"
    )
    return note


def two_wobbly_notes(tmp_path, depth: float = VIBRATO):
    """Two sung notes, both with a vibrato on them."""
    studio = make(tmp_path)
    audio = np.concatenate([
        voice_like(float(midi_to_hz(60)), HELD, sr=SR, vibrato=depth),
        np.zeros(int(SR * 0.12), dtype=np.float32),
        voice_like(float(midi_to_hz(62)), HELD, sr=SR, vibrato=depth),
    ])
    _take, clip = add_audio(studio, audio)
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    return studio, clip, analysis, pick(analysis, 60), pick(analysis, 62)


def drifting(start_hz: float, end_hz: float, seconds: float) -> np.ndarray:
    """A note that slides slowly sharp, the way a held note does."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    freq = np.linspace(start_hz, end_hz, n)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    tone = sum(np.sin(k * phase) / k for k in (1, 2, 3))
    env = np.minimum(1.0, np.minimum(t * 20.0, (seconds - t) * 20.0))
    return (0.3 * tone * env).astype(np.float32)


def pitch_curve(audio, start_s, end_s) -> np.ndarray:
    seg = audio[int(start_s * SR):int(end_s * SR)]
    seg = seg.mean(axis=1) if seg.ndim > 1 else seg
    midi = np.asarray(hz_to_midi(an.analyze_f0(seg, SR).f0), dtype=float)
    return midi[np.isfinite(midi)]


def wobble(audio, note) -> float:
    """How much the pitch moves about inside a note, in semitones."""
    curve = pitch_curve(audio, note.start + 0.15, note.end - 0.15)
    assert curve.size, "no pitch found inside the note"
    return float(np.std(curve))


def level(audio, start_s, end_s) -> float:
    seg = audio[int(start_s * SR):int(end_s * SR)]
    return float(np.sqrt(np.mean(np.square(seg))))


def inside(note) -> tuple[float, float]:
    return note.start + 0.2, note.end - 0.2


# --------------------------------------------------------------------------
# Vibrato -- Melodyne's modulation tool
# --------------------------------------------------------------------------
def test_one_note_can_be_flattened_while_its_neighbour_keeps_singing(tmp_path):
    studio, clip, analysis, first, second = two_wobbly_notes(tmp_path)
    before = render(studio)

    clip.note_edit(note_key_for(analysis, first)).vibrato = 0.0
    after = render(studio)

    assert wobble(after, first) < wobble(before, first) * 0.6, "the edited note settles"
    assert wobble(after, second) == pytest.approx(wobble(before, second), rel=0.4)


def test_vibrato_can_be_exaggerated(tmp_path):
    studio, clip, analysis, first, _second = two_wobbly_notes(
        tmp_path, depth=as_fraction(0.3)
    )
    before = render(studio)
    clip.note_edit(note_key_for(analysis, first)).vibrato = 2.0
    assert wobble(render(studio), first) > wobble(before, first) * 1.25


def test_flattening_vibrato_does_not_move_the_note(tmp_path):
    studio, clip, analysis, first, _second = two_wobbly_notes(tmp_path)
    clip.note_edit(note_key_for(analysis, first)).vibrato = 0.0
    curve = pitch_curve(render(studio), *inside(first))
    assert float(np.median(curve)) == pytest.approx(first.midi, abs=0.35)


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------
def test_a_note_that_slides_sharp_can_be_pulled_straight(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, drifting(
        float(midi_to_hz(60)), float(midi_to_hz(60.9)), 2.0
    ))
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    note = max(analysis.notes, key=lambda n: n.duration)

    def slide(audio):
        head = pitch_curve(audio, note.start + 0.2, note.start + 0.5)
        tail = pitch_curve(audio, note.end - 0.5, note.end - 0.2)
        return float(np.median(tail) - np.median(head))

    before = slide(render(studio))
    assert before > 0.4, "the take really does drift"

    clip.note_edit(note_key_for(analysis, note)).drift = 1.0
    assert abs(slide(render(studio))) < before * 0.5


# --------------------------------------------------------------------------
# Level and mute -- Melodyne's amplitude tool
# --------------------------------------------------------------------------
def test_one_note_can_be_turned_down(tmp_path):
    studio, clip, analysis, first, second = two_wobbly_notes(tmp_path)
    before = render(studio)

    clip.note_edit(note_key_for(analysis, first)).gain_db = -12.0
    after = render(studio)

    assert level(after, *inside(first)) / level(before, *inside(first)) == pytest.approx(
        10 ** (-12 / 20), rel=0.2
    )
    assert level(after, *inside(second)) == pytest.approx(
        level(before, *inside(second)), rel=0.1
    ), "the neighbour is untouched"


def test_a_note_can_be_silenced(tmp_path):
    studio, clip, analysis, first, _second = two_wobbly_notes(tmp_path)
    clip.note_edit(note_key_for(analysis, first)).mute = True
    assert level(render(studio), *inside(first)) < 1e-4


def test_levelling_a_note_needs_no_pitch_shifting_at_all(tmp_path):
    """A level change must not drag the take through PSOLA."""
    studio, clip, analysis, first, second = two_wobbly_notes(tmp_path)
    before = render(studio)
    clip.note_edit(note_key_for(analysis, first)).gain_db = -6.0
    after = render(studio)

    lo, hi = (int(t * SR) for t in inside(second))
    assert np.max(np.abs(after[lo:hi] - before[lo:hi])) < 1e-6, (
        "audio outside the edited note should be bit-identical"
    )


# --------------------------------------------------------------------------
# The record itself
# --------------------------------------------------------------------------
def test_an_empty_record_is_forgotten(tmp_path):
    studio, clip, analysis, first, _second = two_wobbly_notes(tmp_path)
    key = note_key_for(analysis, first)
    clip.note_edit(key).pitch = 2.0
    clip.prune_note_edits()
    assert key in clip.note_edits

    clip.note_edit(key).pitch = 0.0
    clip.prune_note_edits()
    assert clip.note_edits == {}


def test_what_each_field_counts_as(tmp_path):
    assert not NoteEdit().touched()
    assert NoteEdit(pitch=1.0).moves_pitch()
    assert NoteEdit(vibrato=0.0).moves_pitch(), "an explicit zero is a decision"
    assert NoteEdit(drift=0.5).moves_pitch()
    assert not NoteEdit(gain_db=-3.0).moves_pitch()
    assert NoteEdit(gain_db=-3.0).changes_level()
    assert NoteEdit(mute=True).changes_level()
    assert NoteEdit(time=0.02).touched()
    assert NoteEdit(bypass=True).touched()


def test_note_edits_survive_a_save_with_their_types_intact(tmp_path):
    studio, clip, analysis, first, _second = two_wobbly_notes(tmp_path)
    key = note_key_for(analysis, first)
    edit = clip.note_edit(key)
    edit.pitch, edit.time, edit.drift, edit.gain_db = 1.5, 0.02, 0.5, -4.0
    edit.mute = True
    studio.save_project()

    reopened = Session.open(studio.session.folder).project.clips[0]
    back = reopened.note_edits[key]
    assert isinstance(back, NoteEdit), "rebuilt as a record, not left as a dict"
    assert back.pitch == 1.5 and back.time == 0.02
    assert back.drift == 0.5 and back.gain_db == -4.0 and back.mute
    assert back.vibrato is None, "unset stays unset"


def test_a_note_edit_invalidates_the_cached_clip_audio(tmp_path):
    studio, clip, analysis, first, _second = two_wobbly_notes(tmp_path)
    renderer = Renderer(studio.session)
    before = renderer._clip_key(clip)
    clip.note_edit(note_key_for(analysis, first)).gain_db = -3.0
    assert renderer._clip_key(clip) != before


def test_correction_settings_still_work_alongside_hand_edits(tmp_path):
    """Automatic correction on the clip, one note excused from it."""
    studio, clip, analysis, first, _second = two_wobbly_notes(tmp_path)
    # Scale mode needs no written notes, so this measures the corrector itself.
    clip.correction = CorrectionSettings(
        enabled=True, mode=PitchMode.SCALE, strength=1.0, vibrato_retain=0.0,
        scale_type="chromatic",
    )
    flattened = wobble(render(studio), first)

    clip.note_edit(note_key_for(analysis, first)).bypass = True
    assert wobble(render(studio), first) > flattened * 1.3, (
        "a bypassed note keeps the singing the corrector would have flattened"
    )
