"""Assumptions the app relies on everywhere and states nowhere.

These are the things that are true "by construction" -- which is another way of
saying nothing checks them, and that a refactor can quietly stop them being
true. The failure is never an exception; it is audio in the wrong place.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_studio import make_studio  # noqa: E402


# --------------------------------------------------------------------------
# One clock, counted two ways
# --------------------------------------------------------------------------
def test_the_engine_and_the_song_agree_on_time(tmp_path):
    studio = make_studio(tmp_path)
    studio.engine.sample_rate = studio.project.settings.sample_rate
    assert studio.clocks_agree()
    studio.engine.close()


def test_a_disagreement_is_detected(tmp_path):
    """The whole point: it has to be *noticed*, not merely absent.

    A test fixture that fakes an open device without configuring the engine
    breaks this invariant, which is how it was found -- the same eight beats
    came to 240000 engine frames and 220500 project frames.
    """
    studio = make_studio(tmp_path)
    studio.project.settings.sample_rate = 44100
    studio.engine.sample_rate = 48000
    assert not studio.clocks_agree()
    studio.engine.close()


def test_the_count_in_lands_where_the_transport_starts(tmp_path):
    """With the clocks agreed, the click and the record point coincide.

    This is the thing the invariant protects. The earliest count-in click
    should sit at the frame recording begins from -- if the two clocks drift
    apart, the click plays at the wrong moment and the singer comes in wrong.
    """
    import numpy as np

    studio = make_studio(tmp_path)
    studio.engine.sample_rate = studio.project.settings.sample_rate
    studio.project.tracks[0].armed = True
    studio.project.settings.count_in_bars = 2
    studio.audio.ready = True

    started: dict = {}
    studio.engine.start_record = lambda path, from_frame, **kw: started.update(
        {"from_frame": from_frame}
    )

    studio.start_recording(studio.project.ordered_sections()[0])
    clicks = studio.engine._click_pos
    earliest = int(np.min(clicks[clicks < 0]))

    assert started["from_frame"] == pytest.approx(earliest, abs=studio.engine.sample_rate // 20), (
        "the count-in click and the start of recording have drifted apart"
    )
    studio._recording_context = None
    studio.engine.close()


# --------------------------------------------------------------------------
# A render is exactly as long as it was asked to be
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tail", [4.0, 0.5, 0.05])
@pytest.mark.parametrize("route", ["bus", "master"])
def test_a_track_renders_exactly_the_window_it_was_asked_for(tmp_path, tail, route):
    """Whatever the track, and wherever it is routed.

    ``render_track`` used to hand back the whole-song buffer uncut whenever a
    request counted as "the whole song" but asked for less than its full length
    -- a short tail is enough. Parts on the choir bus survived it, because bus
    sums are sized from whatever arrives; a part routed straight to master
    crashed the mix. It surfaced with beat tracks, which go to master, but a
    lead vocal would have done exactly the same.
    """
    from acapella.dsp.render import RenderRequest, Renderer
    from tests.test_clip_edit import add_audio, make
    from tests.test_psola import voice_like
    from tests.test_render import SR

    studio = make(tmp_path)
    add_audio(studio, voice_like(220.0, 3.0, sr=SR))
    track = studio.project.tracks[0]
    if route == "master":
        track.output = "master"

    renderer = Renderer(studio.session)
    request = RenderRequest(track_ids=[track.id], tail_seconds=tail)
    start, end = renderer._frame_window(request)
    audio = renderer.render_track(track, start, end - start)
    assert audio is not None and audio.shape[0] == end - start

    result = Renderer(studio.session).render(request)
    assert result.audio.shape[0] == end - start, "and the mix must not trip over it"
    studio.engine.close()


# --------------------------------------------------------------------------
# Preferences must never reach the real machine
# --------------------------------------------------------------------------
def test_the_suite_is_not_writing_to_the_real_preferences():
    """A run once polluted Ben's actual recent-projects list. Never again."""
    import os

    scratch = os.environ.get("ACAPELLA_CONFIG_DIR", "")
    assert scratch, "conftest should have redirected the config directory"
    assert "acapella-test-config-" in scratch.replace("\\", "/").split("/")[-1]
