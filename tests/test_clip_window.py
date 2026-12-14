"""Processing only the part of a clip that is being listened to.

Windowed *track* rendering already stops an edit rebuilding the whole song, but
each clip in that window was still pitch-shifted end to end -- about 1.8 s of
PSOLA on a 60-second take to hear two bars. These cover doing that work over
the window instead, and the two things that can go wrong: the audio must be the
same audio, and a time warp means the output window does not correspond to a
fixed stretch of the recording.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import CorrectionSettings, PitchMode, QuantizeMode  # noqa: E402
from acapella.dsp import psola  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402


@pytest.fixture
def psola_spy(monkeypatch):
    """Record how much audio each PSOLA pass was handed."""
    lengths: list[int] = []
    original = psola.process

    def watched(y, sr, *args, **kwargs):
        lengths.append(int(np.asarray(y).shape[0]))
        return original(y, sr, *args, **kwargs)

    monkeypatch.setattr(psola, "process", watched)
    return lengths


def long_take(tmp_path, repeats: int = 6, correct: bool = True):
    """One part with a take several phrases long, tuned so PSOLA runs."""
    studio = make(tmp_path)
    audio = np.concatenate([sing_part(0, 25.0) for _ in range(repeats)])
    _take, clip = add_audio(studio, audio, track_index=0)
    if correct:
        clip.correction = CorrectionSettings(
            enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.5,
        )
    else:
        clip.correction = CorrectionSettings(enabled=False)
    studio.wait_for_render(60)
    return studio, clip


def window() -> RenderRequest:
    return RenderRequest(start_beat=2.0, end_beat=4.0, tail_seconds=0.1)


def whole() -> RenderRequest:
    return RenderRequest(end_beat=None, tail_seconds=0.1)


# --------------------------------------------------------------------------
# How much work gets done
# --------------------------------------------------------------------------
def test_a_window_does_not_pitch_shift_the_whole_take(tmp_path, psola_spy):
    studio, clip = long_take(tmp_path)
    take = studio.project.take_by_id(clip.take_id)
    whole_clip = int(clip.source_duration(take.duration) * SR)

    Renderer(studio.session).render(window())

    assert psola_spy, "the clip should have been processed at all"
    assert max(psola_spy) < whole_clip * 0.5, (
        f"PSOLA was handed {max(psola_spy)} samples of a {whole_clip}-sample clip"
    )


def test_the_whole_clip_is_still_processed_for_a_whole_song_render(tmp_path, psola_spy):
    studio, clip = long_take(tmp_path)
    take = studio.project.take_by_id(clip.take_id)
    whole_clip = int(clip.source_duration(take.duration) * SR)

    Renderer(studio.session).render(whole())
    # Processed in segments now (render.py, "Segments"): together the passes must
    # still cover the whole clip, not just a window of it.
    assert sum(psola_spy) >= whole_clip * 0.9
    assert len(psola_spy) > 1


def test_no_correction_means_no_pitch_shifting_at_all(tmp_path, psola_spy):
    studio, _clip = long_take(tmp_path, correct=False)
    Renderer(studio.session).render(window())
    assert psola_spy == []


# --------------------------------------------------------------------------
# It has to be the same audio
# --------------------------------------------------------------------------
def measure(audio) -> tuple[float, float]:
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    return float(np.sqrt(np.mean(np.square(mono)))), float(np.max(np.abs(mono)))


def test_a_windowed_render_sounds_like_the_full_one(tmp_path):
    studio, _clip = long_take(tmp_path)
    windowed = Renderer(studio.session).render(window())

    full = Renderer(studio.session)
    full.render(whole())
    from_cache = full.render(window())

    assert windowed.audio.shape == from_cache.audio.shape
    assert windowed.start_frame == from_cache.start_frame

    level, peak = measure(windowed.audio)
    ref_level, ref_peak = measure(from_cache.audio)
    assert level == pytest.approx(ref_level, rel=0.08)
    assert peak == pytest.approx(ref_peak, rel=0.15)


def test_a_take_that_started_before_the_window(tmp_path):
    """The case both earlier failures went through without naming it.

    A long take under a two-bar preview begins well before the window, so the
    clip's placement offset is negative. The windowed audio is already aligned
    to the window, and offsetting it again wrote about 7% of the samples --
    from the wrong place -- which showed up only as a quiet, plausible mix.
    """
    studio, clip = long_take(tmp_path)
    request = RenderRequest(start_beat=2.0, end_beat=4.0, tail_seconds=0.1)
    tm = studio.project.score.tempo_map
    start = int(round(tm.beat_to_time(2.0) * SR))
    at = int(round(tm.beat_to_time(clip.start_beat) * SR)) - start
    assert at < 0, "the fixture no longer reproduces the case"

    result = Renderer(studio.session).render(request)
    mono = result.audio.mean(axis=1)

    # Energy across the whole window, not a sliver at one end.
    third = len(mono) // 3
    levels = [
        float(np.sqrt(np.mean(np.square(mono[i * third:(i + 1) * third]))))
        for i in range(3)
    ]
    assert all(level > 0.01 for level in levels), f"the window is mostly empty: {levels}"


def spread(audio, parts: int = 4) -> list[float]:
    """Level across the span, so a shifted render cannot pass on totals alone."""
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    n = len(mono) // parts
    return [
        float(np.sqrt(np.mean(np.square(mono[i * n:(i + 1) * n])))) for i in range(parts)
    ]


def test_a_take_that_comes_in_part_way_through_the_window(tmp_path):
    """Matching totals are not enough: the singing has to be in the right place.

    A clip entering mid-window was written from the window's start instead of
    its own, which left the overall level identical and every note early.
    """
    studio = make(tmp_path)
    audio = np.concatenate([sing_part(0, 25.0) for _ in range(6)])
    _take, clip = add_audio(studio, audio, track_index=0, start_beat=3.0)
    clip.correction = CorrectionSettings(
        enabled=True, mode=PitchMode.MIDI, strength=1.0, vibrato_retain=0.5,
    )
    studio.wait_for_render(60)

    request = RenderRequest(start_beat=2.0, end_beat=8.0, tail_seconds=0.1)
    tm = studio.project.score.tempo_map
    start = int(round(tm.beat_to_time(2.0) * SR))
    at = int(round(tm.beat_to_time(clip.start_beat) * SR)) - start
    assert at > 0, "the fixture no longer reproduces the case"

    windowed = Renderer(studio.session).render(request)
    full = Renderer(studio.session)
    full.render(whole())
    reference = full.render(request)

    for got, want in zip(spread(windowed.audio), spread(reference.audio)):
        assert got == pytest.approx(want, abs=0.03), (
            f"the singing is in the wrong place: "
            f"{spread(windowed.audio)} against {spread(reference.audio)}"
        )


def test_the_windowed_audio_is_not_silence(tmp_path):
    studio, _clip = long_take(tmp_path)
    result = Renderer(studio.session).render(window())
    assert float(np.max(np.abs(result.audio))) > 0.01


def test_the_window_holds_up_with_timing_correction_on(tmp_path):
    """A time warp means the window does not map to a fixed span of the take."""
    studio, clip = long_take(tmp_path)
    clip.quantize.enabled = True
    clip.quantize.mode = QuantizeMode.MIDI
    clip.quantize.strength = 1.0

    windowed = Renderer(studio.session).render(window())
    full = Renderer(studio.session)
    full.render(whole())
    from_cache = full.render(window())

    level, _peak = measure(windowed.audio)
    ref_level, _ref_peak = measure(from_cache.audio)
    assert level > 0.0
    assert level == pytest.approx(ref_level, rel=0.20), (
        "the window is pulling from the wrong place in the take"
    )


def test_a_window_past_the_end_of_the_take_is_silent(tmp_path):
    studio, _clip = long_take(tmp_path)
    result = Renderer(studio.session).render(
        RenderRequest(start_beat=400.0, end_beat=402.0, tail_seconds=0.1)
    )
    assert float(np.max(np.abs(result.audio))) == pytest.approx(0.0, abs=1e-6)


def test_windowed_work_is_not_cached_as_the_whole_clip(tmp_path, psola_spy):
    """A partial render must not poison the clip's real cached audio."""
    studio, clip = long_take(tmp_path)
    renderer = Renderer(studio.session)
    renderer.render(window())
    psola_spy.clear()

    take = studio.project.take_by_id(clip.take_id)
    whole_clip = int(clip.source_duration(take.duration) * SR)
    renderer.render(whole())
    # The window's segments may be reused -- they are sample-identical to the full
    # render's -- but the rest of the clip must still be processed, and the clip's
    # cached audio must be the whole, correct clip.
    assert sum(psola_spy) >= whole_clip * 0.5, (
        "the full render must still process the rest of the clip"
    )
    np.testing.assert_array_equal(renderer.clip_audio(clip),
                                  Renderer(studio.session).clip_audio(clip))
