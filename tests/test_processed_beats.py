"""Beatboxing kept as a recording: the "processed" half.

The take stays the instrument. Tightening pulls its hits onto the grid, and a
hit can be moved, silenced or levelled where it lies -- all of it applied to
the audio at render time, so the take itself is never rewritten and "as
performed" always comes back.

The other half is sliced beatboxing, which triggers samples from a step
pattern; that lives in tests/test_sampler.py.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.dsp import tighten  # noqa: E402
from acapella.dsp.render import Renderer, beat_key  # noqa: E402
from tests.test_beat_studio import beatboxed, record_into  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402
from tests.test_sampler import GROOVE, SR  # noqa: E402


@pytest.fixture
def recorded(tmp_path):
    studio = make(tmp_path)
    studio.project.settings.sample_rate = SR
    track = studio.add_beat_track()
    record_into(studio, track, beatboxed(studio, GROOVE))
    yield studio, studio.project.clips[-1]
    studio.engine.close()


def rendered(studio, clip) -> np.ndarray:
    return Renderer(studio.session).clip_audio(clip)


# --------------------------------------------------------------------------
# Moving audio about
# --------------------------------------------------------------------------
def test_nothing_asked_for_means_the_take_comes_back_untouched():
    audio = np.linspace(-1.0, 1.0, 4800, dtype=np.float32)
    moves = [tighten.Move(start=0.1, end=0.2, target=0.1)]
    assert tighten.apply(audio, SR, moves) is audio


def test_a_hit_moves_with_its_audio():
    audio = np.zeros(SR, dtype=np.float32)
    audio[4800:5400] = 1.0                       # a hit at 0.1s
    moves = [tighten.Move(start=0.1, end=0.2, target=0.3)]
    out = tighten.apply(audio, SR, moves)
    assert float(np.max(np.abs(out[4800:5400]))) < 0.2, "gone from where it was"
    assert float(np.max(np.abs(out[14400:15000]))) > 0.8, "and landed where it was sent"


def test_silencing_a_hit_takes_it_out():
    audio = np.zeros(SR, dtype=np.float32)
    audio[4800:5400] = 1.0
    out = tighten.apply(audio, SR, [tighten.Move(0.1, 0.2, 0.1, mute=True)])
    assert float(np.max(np.abs(out[4800:5400]))) < 0.2


def test_a_hit_can_be_turned_down():
    audio = np.zeros(SR, dtype=np.float32)
    audio[4800:5400] = 1.0
    out = tighten.apply(audio, SR, [tighten.Move(0.1, 0.2, 0.1, gain=0.25)])
    assert 0.2 < float(np.max(np.abs(out[4900:5300]))) < 0.4


def test_a_slice_never_swallows_the_next_hit():
    spans = tighten.slices([0.0, 0.1, 0.9], duration=2.0)
    assert spans[0][1] == pytest.approx(0.1)
    assert spans[2][1] == pytest.approx(0.9 + tighten.TAIL_SECONDS)


# --------------------------------------------------------------------------
# Through the studio
# --------------------------------------------------------------------------
def test_the_hits_of_a_take_are_found_and_described(recorded):
    studio, clip = recorded
    view = studio.beat_view(clip.id)
    assert view is not None and len(view["hits"]) >= len(GROOVE) - 1
    first = view["hits"][0]
    assert set(first) >= {"key", "lane", "performed", "sounds_at", "mute", "gain_db"}
    assert view["quantize"] == 0.0
    for row in view["hits"]:
        assert row["sounds_at"] == pytest.approx(row["performed"], abs=1e-6), \
            "nothing is moved until you ask"


def test_tightening_pulls_the_hits_onto_the_grid(recorded):
    studio, clip = recorded
    tm = studio.project.score.tempo_map
    origin_time = tm.beat_to_time(clip.start_beat)
    origin_beat = tm.bar_to_beat(0)

    assert studio.set_beat_grid(clip.id, quantize=1.0, division=16)
    step = 4.0 / 16.0
    for row in studio.beat_view(clip.id)["hits"]:
        beat = tm.time_to_beat(origin_time + row["sounds_at"]) - origin_beat
        residual = abs(beat / step - round(beat / step))
        assert residual < 1e-3, "every hit lands on a grid line"


def test_tightening_changes_what_is_rendered_and_reset_puts_it_back(recorded):
    studio, clip = recorded
    before = rendered(studio, clip).copy()
    studio.set_beat_grid(clip.id, quantize=1.0)
    after = rendered(studio, clip)
    n = min(len(before), len(after))
    assert not np.allclose(before[:n], after[:n], atol=1e-4)

    assert studio.reset_beats(clip.id)
    back = rendered(studio, clip)
    assert np.allclose(back[:n], before[:n], atol=1e-6), "as performed, exactly"


def test_moving_one_hit_is_one_undo_step(recorded):
    studio, clip = recorded
    key = studio.beat_view(clip.id)["hits"][1]["key"]
    depth = len(studio.session._undo)

    assert studio.edit_beat_hit(clip.id, key, seconds=0.05)
    row = next(r for r in studio.beat_view(clip.id)["hits"] if r["key"] == key)
    assert row["sounds_at"] == pytest.approx(row["performed"] + 0.05, abs=1e-3)
    assert len(studio.session._undo) == depth + 1
    assert studio.undo()
    assert not studio.project.clip_by_id(clip.id).beat_edits


def test_a_hit_can_be_silenced_and_brought_back(recorded):
    studio, clip = recorded
    view = studio.beat_view(clip.id)["hits"]
    key = view[1]["key"]
    loud = rendered(studio, clip).copy()

    assert studio.silence_beat_hit(clip.id, key)
    assert next(r for r in studio.beat_view(clip.id)["hits"] if r["key"] == key)["mute"]
    quiet = rendered(studio, clip)
    lo = int(view[1]["start"] * SR) + 200
    hi = int(view[1]["end"] * SR) - 200
    assert float(np.max(np.abs(quiet[lo:hi]))) < float(np.max(np.abs(loud[lo:hi]))) * 0.5

    assert studio.silence_beat_hit(clip.id, key)
    assert not studio.project.clip_by_id(clip.id).beat_edits, "nothing left behind"


def test_edits_are_keyed_to_the_take_so_trimming_keeps_them(recorded):
    studio, clip = recorded
    row = studio.beat_view(clip.id)["hits"][1]
    assert row["key"] == beat_key(clip, row["performed"])
    studio.edit_beat_hit(clip.id, row["key"], gain_db=-6.0)
    assert row["key"] in studio.project.clip_by_id(clip.id).beat_edits


def test_the_take_itself_is_never_rewritten(recorded):
    studio, clip = recorded
    take = studio.project.take_by_id(clip.take_id)
    path = studio.session.audio_dir / take.file
    before = path.read_bytes()
    studio.set_beat_grid(clip.id, quantize=1.0)
    studio.silence_beat_hit(clip.id, studio.beat_view(clip.id)["hits"][0]["key"])
    rendered(studio, clip)
    assert path.read_bytes() == before


def test_a_tightened_clip_is_a_cache_miss(recorded):
    studio, clip = recorded
    renderer = Renderer(studio.session)
    key = renderer._clip_key(clip)
    studio.set_beat_grid(clip.id, quantize=0.5)
    assert renderer._clip_key(clip) != key


def test_the_quick_preview_defers_to_the_full_render(recorded):
    """Tightening moves audio across the take, so a window of it is not enough."""
    studio, clip = recorded
    studio.set_beat_grid(clip.id, quantize=1.0)
    renderer = Renderer(studio.session)
    assert renderer.clip_audio_window(clip, 0.2, 0.8) is None
