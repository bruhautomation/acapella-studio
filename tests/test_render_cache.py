"""The render caches: what invalidates a track buffer, and what must not.

The point of this layer is that mixing moves stay cheap. A fader must not cost
a pass through every effect, and working on one section must reuse everything
the full-song render already computed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer, _BufferCache, envelope  # noqa: E402
from acapella.fx import presets  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


def make(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Cache"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Cache")
    for voice in range(2):
        add_take(studio.session, voice, sing_part(voice, 0.0), correct=False)
    for track in studio.project.tracks:
        track.fx = presets.background_stack()
    return studio


# -- the LRU store ----------------------------------------------------------
def test_buffer_cache_evicts_the_least_recently_used():
    cache = _BufferCache(budget=1000)
    a = np.zeros(100, dtype=np.float32)          # 400 bytes each
    for name in ("a", "b"):
        cache.put(name, a.copy())
    assert cache.get("a") is not None            # touching 'a' makes 'b' oldest
    cache.put("c", a.copy())
    assert cache.get("b") is None
    assert cache.get("a") is not None
    assert cache.get("c") is not None


def test_a_buffer_bigger_than_the_budget_is_simply_not_kept():
    cache = _BufferCache(budget=64)
    cache.put("big", np.zeros(1000, dtype=np.float32))
    assert cache.get("big") is None


def test_replacing_a_key_does_not_double_count():
    cache = _BufferCache(budget=10_000)
    cache.put("k", np.zeros(100, dtype=np.float32))
    for _ in range(20):
        cache.put("k", np.zeros(100, dtype=np.float32))
    assert cache.megabytes < 0.01


# -- what changes a track buffer -------------------------------------------
def test_level_pan_and_blend_do_not_invalidate_the_effects(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    track = studio.project.tracks[0]
    key = renderer.track_key(track)

    track.gain_db = -6.0
    track.pan = 0.5
    track.source_blend = 0.3
    track.mute = False
    assert renderer.track_key(track) == key, "mixing moves must stay cheap"


def test_effects_and_clips_do_invalidate_it(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    track = studio.project.tracks[0]
    key = renderer.track_key(track)

    track.fx.slots[0].params["cutoff_frequency_hz"] = 200.0
    assert renderer.track_key(track) != key

    key = renderer.track_key(track)
    studio.project.clips_on(track.id)[0].start_beat += 1.0
    assert renderer.track_key(track) != key


def test_a_fader_move_is_a_cache_hit(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    request = RenderRequest(end_beat=8.0, tail_seconds=0.1)

    renderer.render(request)
    before = renderer._tracks_rendered.misses
    studio.project.tracks[0].gain_db = -4.0
    renderer.render(request)
    assert renderer._tracks_rendered.misses == before, "no track was re-rendered"


def test_a_section_render_reuses_the_full_song_buffers(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    renderer.render(RenderRequest())
    before = renderer._tracks_rendered.misses

    renderer.render(RenderRequest(start_beat=2.0, end_beat=6.0, tail_seconds=0.1))
    assert renderer._tracks_rendered.misses == before, "windows must share buffers"


def test_a_windowed_render_matches_the_same_span_of_the_full_one(tmp_path):
    studio = make(tmp_path)
    studio.project.settings.guide_tones_enabled = False
    for track in studio.project.tracks:
        track.fx.slots.clear()               # no reverb tail to differ at the seam
    studio.project.buses[0].fx.slots.clear()
    studio.project.master.fx.slots.clear()

    renderer = Renderer(studio.session)
    full = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.0))
    part = renderer.render(RenderRequest(start_beat=2.0, end_beat=6.0, tail_seconds=0.0))

    offset = part.start_frame - full.start_frame
    overlap = min(len(part.audio), len(full.audio) - offset)
    assert overlap > SR // 2
    assert np.allclose(
        part.audio[:overlap], full.audio[offset:offset + overlap], atol=2e-4
    )


def test_slicing_past_the_end_pads_with_silence(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    buffer = np.ones((100, 1), dtype=np.float32)
    out = renderer._slice(buffer, 80, 50)
    assert out.shape == (50, 1)
    assert np.all(out[:20] == 1.0)
    assert np.all(out[20:] == 0.0)

    out = renderer._slice(buffer, -10, 20)
    assert np.all(out[:10] == 0.0)
    assert np.all(out[10:] == 1.0)


def test_invalidating_clears_the_track_buffers(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert renderer._tracks_rendered.megabytes > 0
    renderer.invalidate()
    assert renderer._tracks_rendered.megabytes == 0


# -- the cheap meter envelope ----------------------------------------------
def test_envelope_reports_the_peak_of_each_frame():
    sr = 1000
    audio = np.zeros((1000, 2), dtype=np.float32)
    audio[5, 0] = 0.8
    audio[105, 1] = -0.9          # a negative peak counts just as much
    env = envelope(audio, sr, rate=10.0)      # 100-sample frames
    assert env.shape == (10,)
    assert env[0] == pytest.approx(0.8)
    assert env[1] == pytest.approx(0.9)
    assert env[2] == pytest.approx(0.0)


def test_envelope_handles_mono_and_tiny_input():
    assert envelope(np.zeros(0, dtype=np.float32), 48000).size == 0
    short = envelope(np.array([0.0, -0.4, 0.2], dtype=np.float32), 48000)
    assert short.size == 1 and short[0] == pytest.approx(0.4)


def test_live_renders_skip_true_peak_but_exports_do_not(tmp_path):
    studio = make(tmp_path)
    renderer = Renderer(studio.session)
    live = renderer.render(RenderRequest(end_beat=8.0, tail_seconds=0.1))
    assert live.levels.true_peak_db == pytest.approx(live.levels.peak_db)

    target = studio.session.export_dir / "peak.wav"
    exported = renderer.export(target, RenderRequest(end_beat=8.0, for_export=True))
    assert exported.levels.true_peak_db >= exported.levels.peak_db - 1e-6
