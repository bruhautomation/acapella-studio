"""Working out the key from what was sung.

Split in two on purpose. The algorithm is a pure function over pitch-class
weights, so it is tested with weights written by hand -- no audio, no waiting.
What needs a real project is the *gathering*: which material is allowed to vote.
That is where the quiet mistakes live, because a wrong key is not a visible
failure, it silently retunes every untuned part in the song.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp.analysis import DetectedNote, midi_to_hz  # noqa: E402
from acapella.dsp.key import (  # noqa: E402
    MAJOR_PROFILE,
    MIN_WEIGHT,
    MINOR_PROFILE,
    Key,
    detect_from_spans,
    detect_key,
    weights_from_notes,
)
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def profile_in(root: int, mode: str, scale: float = 4.0) -> np.ndarray:
    """The textbook shape of a key, as weights. Ideal input."""
    base = np.asarray(MAJOR_PROFILE if mode == "major" else MINOR_PROFILE, dtype=float)
    return np.roll(base, root) * scale


def sung(midi: float, seconds: float = 0.45) -> np.ndarray:
    """A sung note. (`test_clip_edit.tone` is the same thing at a fixed length.)"""
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


# --------------------------------------------------------------------------
# The algorithm
# --------------------------------------------------------------------------
def test_it_finds_the_key_it_was_given():
    found = detect_key(profile_in(0, "major"))
    assert found is not None
    assert (found.root, found.mode) == (0, "major")


def test_it_tells_major_from_minor():
    found = detect_key(profile_in(9, "minor"))
    assert found is not None
    assert (found.root, found.mode) == (9, "minor")


@pytest.mark.parametrize("root", range(12))
def test_every_root_is_found(root):
    """A rotation of the weights has to rotate the answer, and nothing else."""
    found = detect_key(profile_in(root, "major"))
    assert found is not None and found.root == root


def test_the_confidence_of_a_textbook_key_is_high():
    found = detect_key(profile_in(5, "major"))
    assert found is not None and found.confidence > 0.9


def test_real_singing_is_not_textbook_but_still_lands():
    """A little noise and a missing degree must not change the answer."""
    weights = profile_in(7, "major")
    weights[(7 + 11) % 12] = 0.0                  # nobody sang the leading note
    weights += np.array([0.4, 0.2, 0.5, 0.1, 0.3, 0.2, 0.4, 0.1, 0.5, 0.2, 0.3, 0.4])
    found = detect_key(weights)
    assert found is not None and (found.root, found.mode) == (7, "major")


def test_silence_is_not_c_major():
    """The failure worth guarding: an empty histogram fits every key alike."""
    assert detect_key(np.zeros(12)) is None


def test_every_note_used_equally_is_not_a_key():
    assert detect_key(np.full(12, 10.0)) is None


def test_a_few_notes_are_not_enough_to_judge():
    tiny = profile_in(0, "major")
    tiny = tiny / tiny.sum() * (MIN_WEIGHT * 0.5)
    assert detect_key(tiny) is None


def test_enough_notes_are():
    plenty = profile_in(0, "major")
    plenty = plenty / plenty.sum() * (MIN_WEIGHT * 2.0)
    assert detect_key(plenty) is not None


def test_nonsense_input_is_refused():
    assert detect_key(np.zeros(7)) is None
    assert detect_key(np.full(12, np.nan)) is None


def test_a_key_says_what_it_is():
    assert str(Key(9, "minor", 0.8)) == "A minor"


# --------------------------------------------------------------------------
# Weighing the notes
# --------------------------------------------------------------------------
def test_a_long_note_counts_for_more_than_a_short_one():
    weights = weights_from_notes([
        DetectedNote(0.0, 2.0, 60.0),         # C, held
        DetectedNote(2.0, 2.1, 62.0),         # D, passing
    ])
    assert weights[0] > weights[2] * 10


def test_an_unsure_note_counts_for_less():
    sure = weights_from_notes([DetectedNote(0.0, 1.0, 60.0, confidence=1.0)])
    unsure = weights_from_notes([DetectedNote(0.0, 1.0, 60.0, confidence=0.25)])
    assert unsure[0] == pytest.approx(sure[0] * 0.25)


def test_a_note_is_only_worth_what_is_heard_of_it():
    """The trap: a sliced analysis keeps a straddling note at its true length.

    Weighting by the note's own duration would let a note almost entirely
    trimmed out of the song vote at full strength.
    """
    trimmed = weights_from_notes([DetectedNote(0.0, 4.0, 60.0)], 0.0, 0.5)
    assert trimmed[0] == pytest.approx(0.5)


def test_a_note_entirely_outside_the_span_does_not_vote():
    assert weights_from_notes([DetectedNote(5.0, 6.0, 60.0)], 0.0, 1.0).sum() == 0.0


def test_pitch_classes_fold_by_octave():
    weights = weights_from_notes([
        DetectedNote(0.0, 1.0, 60.0),         # C4
        DetectedNote(1.0, 2.0, 72.0),         # C5
    ])
    assert weights[0] == pytest.approx(2.0)
    assert weights.sum() == pytest.approx(2.0)


def test_a_note_between_semitones_lands_on_the_nearer_one():
    weights = weights_from_notes([DetectedNote(0.0, 1.0, 60.4)])
    assert weights[0] == pytest.approx(1.0)


def test_spans_add_up():
    """Every span's notes have to be counted, not just the first."""
    one = [DetectedNote(0.0, 3.0, 60.0)]
    two = [DetectedNote(0.0, 3.0, 67.0)]
    total = weights_from_notes(one) + weights_from_notes(two)
    assert total[0] == pytest.approx(3.0) and total[7] == pytest.approx(3.0)
    assert detect_from_spans([(one, 0.0, 3.0), (two, 0.0, 3.0)]) is None


def test_a_tonic_and_a_dominant_are_not_a_key():
    """Plenty of singing, and still only two notes of a scale.

    This is why duration alone cannot be the guard: held long enough, a C and a
    G sail past MIN_WEIGHT and correlate with C major at about 0.8 -- while
    being equally the opening of several other keys. Getting this wrong would
    retune every untuned part in the song.
    """
    weights = np.zeros(12)
    weights[0] = weights[7] = 20.0
    assert detect_key(weights) is None


def test_most_of_a_scale_is_a_key():
    """The other side of that line: a real phrase must still be recognised."""
    weights = np.zeros(12)
    for degree, amount in zip((0, 2, 4, 5, 7, 9, 11), (6.0, 2.0, 3.5, 2.5, 4.5, 3.0, 2.0)):
        weights[degree] = amount
    found = detect_key(weights)
    assert found is not None and (found.root, found.mode) == (0, "major")


def test_one_stray_frame_does_not_count_as_a_degree():
    """A hair of a neighbouring semitone is a detection wobble, not a note."""
    weights = np.zeros(12)
    weights[0] = weights[7] = 20.0
    for degree in (1, 2, 3, 4, 5, 6):
        weights[degree] = 0.01
    assert detect_key(weights) is None


# --------------------------------------------------------------------------
# Which material gets a vote
# --------------------------------------------------------------------------
def phrase() -> np.ndarray:
    """Something with enough sung material to be worth judging."""
    return np.concatenate([sung(m) for m in (60, 62, 64, 65, 67, 69, 71, 72)] * 2)


def test_a_song_with_nothing_recorded_has_no_key(tmp_path):
    studio = make(tmp_path)
    assert studio.detect_key() is None
    studio.engine.close()


def test_a_rejected_take_does_not_get_a_vote(tmp_path):
    """A take with no clip is not in the song, however much was sung into it."""
    studio = make(tmp_path)
    add_audio(studio, phrase(), clip=False)
    assert studio.project.takes, "the take is there"
    assert studio.project.clips == [], "but nothing is placed"
    assert studio.detect_key() is None
    studio.engine.close()


def test_a_muted_clip_does_not_get_a_vote(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, phrase())
    assert studio.detect_key() is not None, "unmuted, there is something to judge"

    clip.mute = True
    assert studio.detect_key() is None
    studio.engine.close()


def test_detecting_does_not_change_the_song(tmp_path):
    """It reports; setting the key is a separate, visible decision."""
    studio = make(tmp_path)
    add_audio(studio, phrase())
    before = (studio.project.score.key_root, studio.project.score.key_mode)
    depth = len(studio.session._undo)

    studio.detect_key()
    assert (studio.project.score.key_root, studio.project.score.key_mode) == before
    assert len(studio.session._undo) == depth, "detecting is not an edit"
    studio.engine.close()


def test_the_cached_only_pass_skips_unanalysed_takes(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, phrase())
    assert studio.detect_key(cached_only=True) is None, "nothing analysed yet"

    studio.detect_key()                      # warms the analysis cache
    assert studio.detect_key(cached_only=True) is not None
    studio.engine.close()
