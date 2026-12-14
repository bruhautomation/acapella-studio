"""Rendering the span being listened to, rather than the whole song.

The wait after an edit was never the pitch shifting: changing one clip drops
that part's whole-song buffer, and rebuilding it end to end is what stands
between an edit and hearing it. A windowed request should cost its window.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import sing_part  # noqa: E402


@pytest.fixture
def spy(monkeypatch):
    """Record every uncached part render, and which renderer asked for it.

    The renderer matters: patching the class catches the Studio's own
    background render worker as well as the one under test, and that worker
    fires on a debounce partway through a test.
    """
    asked: list[tuple[int, int, int]] = []
    original = Renderer._render_track_uncached

    def watched(self, track, start_frame, length):
        asked.append((id(self), start_frame, length))
        return original(self, track, start_frame, length)

    monkeypatch.setattr(Renderer, "_render_track_uncached", watched)
    return asked


def windows(spy, renderer) -> list[tuple[int, int]]:
    """Just the windows this renderer was asked to build."""
    return [(start, length) for owner, start, length in spy if owner == id(renderer)]


@pytest.fixture
def song(tmp_path):
    studio = make(tmp_path)
    for voice in range(2):
        add_audio(studio, sing_part(voice, 0.0), track_index=voice)
    # Let the studio's own background render finish, so it is neither racing
    # these assertions nor competing for the CPU.
    studio.wait_for_render(60)
    return studio


def window() -> RenderRequest:
    return RenderRequest(start_beat=2.0, end_beat=4.0, tail_seconds=0.1)


def whole() -> RenderRequest:
    return RenderRequest(end_beat=None, tail_seconds=0.1)


# --------------------------------------------------------------------------
# What counts as the whole song
# --------------------------------------------------------------------------
def test_what_counts_as_the_whole_song(song):
    """The trap: full_length() carries a tail no request ever asks for, so
    "does it reach full_length()" is never true and the whole-song buffer
    would never be built."""
    renderer = Renderer(song.session)
    length = renderer.full_length()

    assert renderer._is_whole_song(0, None)
    assert renderer._is_whole_song(0, length)
    start, end = renderer._frame_window(whole())
    assert end - start < length, "the fixture no longer reproduces the trap"
    assert renderer._is_whole_song(start, end - start)

    assert not renderer._is_whole_song(0, length // 10)
    assert not renderer._is_whole_song(length // 4, length // 10)


# --------------------------------------------------------------------------
# What gets built
# --------------------------------------------------------------------------
def test_a_window_costs_its_window_not_the_song(song, spy):
    renderer = Renderer(song.session)
    renderer.render(window())

    built = windows(spy, renderer)
    assert built, "nothing was rendered at all"
    assert all(length < renderer.full_length() for _start, length in built), (
        f"a part was built across the whole song for a window: {built}"
    )


def test_the_whole_song_is_still_built_when_it_is_asked_for(song, spy):
    renderer = Renderer(song.session)
    renderer.render(whole())
    built = windows(spy, renderer)
    assert any(length >= renderer.full_length() for _start, length in built)


def test_a_window_is_a_free_slice_once_the_song_is_cached(song, spy):
    renderer = Renderer(song.session)
    renderer.render(whole())
    before = len(windows(spy, renderer))

    renderer.render(window())
    assert len(windows(spy, renderer)) == before, (
        "the cached whole-song buffer should just be sliced"
    )


def test_the_same_window_twice_is_built_once(song, spy):
    renderer = Renderer(song.session)
    renderer.render(window())
    before = len(windows(spy, renderer))
    renderer.render(window())
    assert len(windows(spy, renderer)) == before, "the window should be cached too"


def test_an_edit_rebuilds_only_the_window(song, spy):
    """The case that made an edit slow: after invalidating one clip."""
    renderer = Renderer(song.session)
    renderer.render(whole())

    clip = song.project.clips[0]
    clip.gain_db = -3.0
    renderer.invalidate(clip.id)
    before = len(windows(spy, renderer))

    renderer.render(window())
    built = windows(spy, renderer)[before:]
    assert built, "the edited part has to be rebuilt"
    assert all(length < renderer.full_length() for _start, length in built), (
        f"the whole song was rebuilt to hear two bars: {built}"
    )


def test_only_the_edited_part_is_rebuilt(song, spy):
    renderer = Renderer(song.session)
    renderer.render(window())
    before = len(windows(spy, renderer))

    clip = song.project.clips[0]
    clip.gain_db = -6.0
    renderer.invalidate(clip.id)
    renderer.render(window())

    assert len(windows(spy, renderer)) == before + 1, "the other part was cached"


# --------------------------------------------------------------------------
# What it sounds like
# --------------------------------------------------------------------------
def test_a_windowed_render_matches_the_full_one(song):
    """With no effects in the way, the window must be the same audio."""
    windowed = Renderer(song.session).render(window())

    full = Renderer(song.session)
    full.render(whole())
    from_cache = full.render(window())

    assert windowed.audio.shape == from_cache.audio.shape
    assert windowed.start_frame == from_cache.start_frame
    assert np.max(np.abs(windowed.audio - from_cache.audio)) < 1e-6


def test_the_window_lands_at_the_right_moment(song):
    """A window of silence stays silent: the offset arithmetic has to hold."""
    renderer = Renderer(song.session)
    result = renderer.render(
        RenderRequest(start_beat=400.0, end_beat=402.0, tail_seconds=0.1)
    )
    assert float(np.max(np.abs(result.audio))) == pytest.approx(0.0, abs=1e-6)
    assert result.audio.shape[1] == 2


def test_windows_do_not_evict_the_whole_song_buffer(song, spy):
    renderer = Renderer(song.session)
    renderer.render(whole())
    for start in (0.0, 2.0, 4.0):
        renderer.render(RenderRequest(start_beat=start, end_beat=start + 1.0))
    before = len(windows(spy, renderer))

    renderer.render(whole())
    assert len(windows(spy, renderer)) == before, (
        "the whole-song buffer should still be there"
    )
