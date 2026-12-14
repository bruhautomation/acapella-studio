"""Taking the edge off the "s" sounds.

Finding sibilants is covered in test_sibilance.py; this is doing something with
them. The failure worth guarding is silent: a sibilant is not a note, so an
edit keyed to one is invisible to the pass that applies per-note gain, and a
de-ess would be stored perfectly while changing no audio at all.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings  # noqa: E402
from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import midi_to_hz, span_level  # noqa: E402
from acapella.dsp.correct import note_key_for, sibilant_key_for  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_hand_edits import render  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402

def hiss(seconds: float, gain: float, seed: int = 23) -> np.ndarray:
    """A bright, unpitched consonant.

    Seeded per call rather than drawing from a shared module-level generator.
    With a shared one, the noise a test received depended on how many tests had
    drawn before it, so the same fixture produced different audio from run to
    run -- and near the detection floor that decides whether a sibilant is found
    at all. It surfaced under ``pytest -n auto``, which distributes tests across
    processes and so changes the draw order.

    Worth recording why this was nearly missed: the *peak* and the mean of the
    output are identical whatever the draw, because the last line normalises to
    peak. Measuring those said "order makes no difference" and the hypothesis
    was dropped. What varies is the frame-by-frame envelope, which is precisely
    what ``find_sibilants`` measures.
    """
    n = int(seconds * SR)
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spectrum[freqs < 4000.0] *= 0.05
    out = np.fft.irfft(spectrum, n)
    return (out / (np.max(np.abs(out)) + 1e-9) * gain).astype(np.float32)


def vowel(midi: float, seconds: float, gain: float = 0.5) -> np.ndarray:
    return (voice_like(float(midi_to_hz(midi)), seconds, sr=SR) * gain).astype(np.float32)


def harsh(tmp_path, ess_gain: float = 0.9):
    """Two sung notes with a loud "s" between them."""
    studio = make(tmp_path)
    lead = vowel(60, 0.7)
    audio = np.concatenate([lead, hiss(0.22, ess_gain), vowel(62, 0.7)])
    _take, clip = add_audio(studio, audio)
    clip.correction = CorrectionSettings(enabled=False)
    analysis = Renderer(studio.session).analyse(clip)
    assert analysis.sibilants, "the fixture has to contain an s"
    return studio, clip, analysis


def loudest_span(analysis):
    return max(analysis.sibilants, key=lambda s: s[1] - s[0])


#: Fixtures here must sit clear of both edges -- the level at which a sibilant
#: is detected at all, and the ratio at which the de-esser acts on it -- rather
#: than on either. The cliff is re-measured below with deterministic noise; an
#: earlier table taken with a shared generator was not reproducible and is not
#: worth trusting.


def level_between(audio, start: float, end: float) -> float:
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    lo, hi = int(start * SR), int(end * SR)
    if hi <= lo:
        return 0.0
    return float(np.sqrt(np.mean(np.square(mono[lo:hi]))))


# --------------------------------------------------------------------------
# Keys
# --------------------------------------------------------------------------
def test_a_sibilant_never_shares_a_notes_edit(tmp_path):
    """Both are keyed by time, so a shared millisecond must not collide."""
    _studio, _clip, analysis = harsh(tmp_path)
    note = analysis.notes[0]
    assert sibilant_key_for(analysis, note.start) != note_key_for(analysis, note)


def test_the_key_moves_with_the_take_not_the_clip(tmp_path):
    _studio, _clip, analysis = harsh(tmp_path)
    start = loudest_span(analysis)[0]
    plain = sibilant_key_for(analysis, start)

    shifted = an.slice_analysis(analysis, 0.0, analysis.duration)
    shifted.origin = 5.0
    assert sibilant_key_for(shifted, start) != plain, "take time, not clip time"


# --------------------------------------------------------------------------
# The macro
# --------------------------------------------------------------------------
def test_de_essing_writes_a_reduction(tmp_path):
    studio, clip, analysis = harsh(tmp_path)
    moved = studio.de_ess(clip.id)

    assert moved >= 1
    gains = [edit.gain_db for edit in clip.note_edits.values()]
    assert gains and all(gain < 0.0 for gain in gains), "a de-esser only quietens"


def test_it_actually_changes_the_audio(tmp_path):
    """The silent failure: stored perfectly, applied nowhere."""
    studio, clip, analysis = harsh(tmp_path)
    start, end = loudest_span(analysis)
    before = level_between(render(studio), start + 0.02, end - 0.02)

    studio.de_ess(clip.id)
    after = level_between(render(studio), start + 0.02, end - 0.02)

    assert after < before * 0.85, f"the s was not quietened: {before:.4f} -> {after:.4f}"


def test_the_singing_either_side_is_untouched(tmp_path):
    studio, clip, analysis = harsh(tmp_path)
    note = analysis.notes[0]
    before = level_between(render(studio), note.start + 0.1, note.end - 0.1)

    studio.de_ess(clip.id)
    after = level_between(render(studio), note.start + 0.1, note.end - 0.1)
    assert after == pytest.approx(before, rel=0.05)


def test_a_gentle_sibilant_is_left_alone(tmp_path):
    """Detected, but far too quiet to need anything doing to it.

    The gain matters and was measured. `find_sibilants` gates on
    ``level > max(level) * SIBILANT_FLOOR`` -- a share of the clip's *peak*
    frame -- and with these vowels that lands at about 0.025, while a hiss at
    gain 0.05 peaks at exactly 0.05. The fixture used to sit right on that
    cliff: it passed serially and failed under `pytest -n auto`, where a
    different thread count moved the numerics just enough to lose the sibilant
    entirely. At 0.25 it is detected with room to spare (ratio 0.25 against a
    0.7 de-ess threshold), which is what the test actually means to say.
    """
    studio, clip, _analysis = harsh(tmp_path, ess_gain=0.25)
    assert studio.de_ess(clip.id) == 0
    assert clip.note_edits == {}


def test_a_sibilant_too_quiet_to_hear_is_not_found_at_all(tmp_path):
    """Below the detection floor there is nothing to find, and that is fine.

    This is what gain 0.05 really exercises, so it gets its own test rather
    than being smuggled into one that asserts a sibilant exists.
    """
    studio = make(tmp_path)
    audio = np.concatenate([vowel(60, 0.7), hiss(0.22, 0.05), vowel(62, 0.7)])
    _take, clip = add_audio(studio, audio)
    clip.correction = CorrectionSettings(enabled=False)

    analysis = Renderer(studio.session).analyse(clip)
    assert analysis.sibilants == []
    assert studio.de_ess(clip.id) == 0, "nothing detected, so nothing to do"


def test_strength_decides_how_far_it_goes(tmp_path):
    studio, clip, _analysis = harsh(tmp_path)
    studio.de_ess(clip.id, strength=0.5)
    half = min(edit.gain_db for edit in clip.note_edits.values())

    clip.note_edits.clear()
    studio.de_ess(clip.id, strength=1.0)
    full = min(edit.gain_db for edit in clip.note_edits.values())

    assert full < half < 0.0
    assert half == pytest.approx(full / 2.0, abs=0.5)


def test_no_strength_changes_nothing(tmp_path):
    studio, clip, _analysis = harsh(tmp_path)
    assert studio.de_ess(clip.id, strength=0.0) == 0
    assert clip.note_edits == {}


def test_nothing_is_pulled_down_absurdly_far(tmp_path):
    studio, clip, _analysis = harsh(tmp_path, ess_gain=1.0)
    studio.de_ess(clip.id)
    for edit in clip.note_edits.values():
        assert edit.gain_db >= -studio.MAX_DEESS_DB - 0.01


def test_de_essing_twice_is_not_a_second_undo_step(tmp_path):
    studio, clip, _analysis = harsh(tmp_path)
    studio.de_ess(clip.id)
    depth = len(studio.session._undo)

    assert studio.de_ess(clip.id) == 0
    assert len(studio.session._undo) == depth


def test_de_essing_is_one_undo_step(tmp_path):
    studio, clip, _analysis = harsh(tmp_path)
    depth = len(studio.session._undo)

    studio.de_ess(clip.id)
    assert len(studio.session._undo) == depth + 1
    assert studio.session.undo()
    assert studio.project.clip_by_id(clip.id).note_edits == {}


def test_a_clip_with_no_sibilants_is_left_alone(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, vowel(60, 1.2))
    clip.correction = CorrectionSettings(enabled=False)
    assert studio.de_ess(clip.id) == 0


def test_an_unknown_clip_is_refused(tmp_path):
    studio, _clip, _analysis = harsh(tmp_path)
    assert studio.de_ess("nope") == 0


def test_the_measurement_matches_what_was_de_essed(tmp_path):
    studio, clip, analysis = harsh(tmp_path)
    start, end = loudest_span(analysis)
    sibilant = span_level(analysis, start, end)
    sung = float(np.median([
        span_level(analysis, note.start, note.end) for note in analysis.notes
    ]))
    target = sung * studio.SIBILANT_TARGET_RATIO
    # Deliberately not "louder than the singing": an "s" is broadband noise and
    # measures below a vowel even when it is piercing, which is exactly the
    # assumption that stopped the de-esser ever firing.
    assert sibilant > target, "the fixture's s is supposed to stand out"

    studio.de_ess(clip.id)
    edit = clip.note_edits[sibilant_key_for(analysis, start)]
    expected = 20.0 * np.log10(target / sibilant)
    assert edit.gain_db == pytest.approx(max(expected, -studio.MAX_DEESS_DB), abs=0.2)


def test_a_comfortable_sibilant_is_left_alone(tmp_path):
    """Around half the sung level: audible, not harsh, nothing to do."""
    studio, clip, _analysis = harsh(tmp_path, ess_gain=0.5)
    assert studio.de_ess(clip.id) == 0
