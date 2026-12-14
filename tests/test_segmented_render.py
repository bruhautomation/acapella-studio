"""Live pitch and timing edits: what you preview is exactly what the render plays.

Processed clips are rendered in segments cut between notes (render.py,
"Segments"), so

* a window of a clip -- what a quick preview or a focus-first render produces --
  is sample-identical to the same stretch of the full render;
* an edit re-renders only the segments its notes are in, which is what makes a
  pitch or timing edit audible within a fraction of a second;
* auditioning a note while it is dragged plays the final audio for that note.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, PitchMode  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.dsp.render import SEGMENT_MAX_SECONDS, Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR  # noqa: E402
from tests.test_windowed_agreement import phrase  # noqa: E402


def long_clip(tmp_path, corrected=True):
    """About 18 s of singing: several segments."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, np.concatenate([phrase(8) for _ in range(5)]))
    clip.correction = CorrectionSettings(enabled=corrected, mode=PitchMode.MIDI if corrected else PitchMode.OFF)
    if not corrected:
        clip.correction.enabled = False
    return studio, clip


def middle_note(renderer, clip):
    analysis = renderer.analyse(clip)
    return analysis, analysis.notes[len(analysis.notes) // 2]


@pytest.mark.parametrize("window", [(0.0, 2.0), (3.3, 5.1), (7.0, 10.0)])
def test_a_window_is_exactly_the_full_render(tmp_path, window):
    studio, clip = long_clip(tmp_path)
    analysis, note = middle_note(Renderer(studio.session), clip)
    clip.note_edit(note_key_for(analysis, note)).pitch = 1.0
    full = Renderer(studio.session).clip_audio(clip)
    lo, hi = window
    windowed = Renderer(studio.session).clip_audio_window(clip, lo, hi)
    assert windowed is not None
    ref = full[int(round(lo * SR)):int(round(lo * SR)) + len(windowed)]
    np.testing.assert_array_equal(windowed, ref)


def test_the_clip_is_cut_into_several_segments(tmp_path):
    studio, clip = long_clip(tmp_path)
    renderer = Renderer(studio.session)
    renderer.clip_audio(clip)
    plan = next(iter(renderer._segment_plans.values()))
    assert len(plan) >= 3
    assert all(b - a <= SEGMENT_MAX_SECONDS + 1e-6 for a, b in plan)
    assert plan[0][0] == 0.0 and plan[-1][1] == pytest.approx(len(renderer.clip_source(clip)) / SR)


def test_a_note_edit_rerenders_only_its_segment(tmp_path):
    studio, clip = long_clip(tmp_path)
    renderer = Renderer(studio.session)
    before = renderer.clip_audio(clip).copy()
    total = renderer.segments_rendered
    analysis, note = middle_note(renderer, clip)
    clip.note_edit(note_key_for(analysis, note)).pitch = 2.0
    renderer.invalidate(clip.id)                     # what studio.invalidate_clip does
    after = renderer.clip_audio(clip)
    assert renderer.segments_rendered <= 2 < total
    # Far from the note nothing changed, sample for sample.
    far = slice(0, int(max(0.0, note.start - SEGMENT_MAX_SECONDS - 0.5) * SR))
    np.testing.assert_array_equal(after[far], before[far])
    near = slice(int(note.start * SR), int(note.end * SR))
    assert np.max(np.abs(after[near] - before[near])) > 1e-3       # and the note did change


def test_a_timing_edit_rerenders_only_nearby_segments(tmp_path):
    studio, clip = long_clip(tmp_path)
    renderer = Renderer(studio.session)
    renderer.clip_audio(clip)
    total = renderer.segments_rendered
    analysis, note = middle_note(renderer, clip)
    clip.note_edit(note_key_for(analysis, note)).time = 0.05
    renderer.invalidate(clip.id)
    renderer.clip_audio(clip)
    assert renderer.segments_rendered <= 3 < total


def test_auditioning_a_dragged_note_plays_the_final_audio(tmp_path):
    from acapella.core.studio import AudioStatus

    studio, clip = long_clip(tmp_path)
    studio.audio = AudioStatus(True, "test")
    played = []
    studio.engine.preview = lambda audio: played.append(np.asarray(audio, dtype=np.float32))
    analysis, note = middle_note(studio.renderer, clip)
    key = note_key_for(analysis, note)

    assert studio.audition_clip_note(clip.id, note.start, note.end, semitones=1.0, note_key=key)
    heard = played[-1]

    clip.note_edit(key).pitch += 1.0                  # the drag lands
    final = Renderer(studio.session).clip_audio(clip)
    seg = final[int(round(note.start * SR)):int(round(note.start * SR)) + len(heard)]
    edge = int(0.007 * SR)                            # the audition's 6 ms click guards
    np.testing.assert_allclose(heard[edge:-edge], seg[edge:-edge], atol=1e-6)


def test_the_audition_leaves_the_segments_cached_for_the_final_render(tmp_path):
    from acapella.core.studio import AudioStatus

    studio, clip = long_clip(tmp_path)
    studio.audio = AudioStatus(True, "test")
    studio.engine.preview = lambda audio: None
    renderer = studio.renderer
    renderer.clip_audio(clip)
    analysis, note = middle_note(renderer, clip)
    key = note_key_for(analysis, note)
    studio.audition_clip_note(clip.id, note.start, note.end, semitones=2.0, note_key=key)
    clip.note_edit(key).pitch += 2.0
    renderer.invalidate(clip.id)
    renderer.clip_audio(clip)
    assert renderer.segments_rendered == 0          # every piece was rendered by the audition


def test_an_untouched_clip_is_not_resynthesised(tmp_path):
    """A clip with nothing to do is the source, not a PSOLA pass of it."""
    studio, clip = long_clip(tmp_path, corrected=False)
    renderer = Renderer(studio.session)
    audio = renderer.clip_audio(clip)
    source = renderer.clip_source(clip)
    np.testing.assert_allclose(audio[1000:-1000], source[1000:-1000], atol=1e-6)
