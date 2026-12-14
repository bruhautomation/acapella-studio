"""Editing: slip, audio quantize, freeze / bounce in place, reverse, track groups,
fade curves. The audit song (Verse 0-16, Chorus 16-32), Alto armed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core import clip_edit  # noqa: E402
from tests.test_record_at_playhead import (  # noqa: E402,F401
    sections, studio, window,
)
from tests.test_render import SR  # noqa: E402


def take_with(studio, signal: np.ndarray, at_beat: float = 16.0):
    """Record ``signal`` (after the count-in) at ``at_beat`` on the armed Alto."""
    studio.start_recording(at_beat=at_beat)
    ctx = studio._recording_context
    tm = studio.project.score.tempo_map
    pre = int(round((tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])) * SR))
    data = np.concatenate([np.zeros(pre, np.float32), signal.astype(np.float32)])[:, None]
    path = studio.session.audio_dir / f"raw-edit-{len(studio.project.takes)}.wav"
    sf.write(str(path), data, SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=len(data), sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    take, = studio.finish_recording()
    clip = next(c for c in studio.project.clips if c.take_id == take.id)
    return take, clip


def ramp(seconds: float) -> np.ndarray:
    return np.linspace(0.0, 0.5, int(seconds * SR), dtype=np.float32)


# --------------------------------------------------------------------------
# 1. Slip
# --------------------------------------------------------------------------
def test_slip_moves_the_audio_not_the_clip(studio):
    take, clip = take_with(studio, ramp(6.0))
    studio.trim_clip(clip.id, "start", 18.0)
    studio.trim_clip(clip.id, "end", 22.0)
    start, a, b = clip.start_beat, clip.source_start, clip_edit.source_end(studio.project, clip)
    assert studio.slip_clip(clip.id, 0.5)
    assert clip.start_beat == pytest.approx(start), "the clip stays put"
    assert clip.source_start == pytest.approx(a + 0.5)
    assert clip_edit.source_end(studio.project, clip) == pytest.approx(b + 0.5), "same length"
    studio.undo()                                   # undo restores a fresh project: look it up again
    assert studio.project.clip_by_id(clip.id).source_start == pytest.approx(a)


def test_slip_stops_at_the_ends_of_the_take(studio):
    take, clip = take_with(studio, ramp(6.0))
    studio.trim_clip(clip.id, "end", 20.0)
    studio.slip_clip(clip.id, -100.0)
    assert clip.source_start == pytest.approx(0.0)
    studio.slip_clip(clip.id, 1000.0)
    assert clip_edit.source_end(studio.project, clip) == pytest.approx(take.duration, abs=1e-3)


def test_alt_dragging_a_clip_body_slips_it(window, studio):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    take, clip = take_with(studio, ramp(6.0))
    studio.trim_clip(clip.id, "start", 18.0)
    studio.trim_clip(clip.id, "end", 22.0)
    window._refresh_all()
    lanes = window.arrangement.lanes
    top, height = lanes.lane_of(clip.track_id)
    y = top + height // 2
    x0, x1 = lanes.x_of(20.0), lanes.x_of(21.0)
    alt = Qt.KeyboardModifier.AltModifier
    before = clip.source_start

    def ev(kind, x, buttons):
        return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), Qt.MouseButton.LeftButton, buttons, alt)

    lanes.mousePressEvent(ev(QMouseEvent.Type.MouseButtonPress, x0, Qt.MouseButton.LeftButton))
    lanes.mouseMoveEvent(ev(QMouseEvent.Type.MouseMove, x1, Qt.MouseButton.LeftButton))
    lanes.mouseReleaseEvent(ev(QMouseEvent.Type.MouseButtonRelease, x1, Qt.MouseButton.NoButton))
    tm = studio.project.score.tempo_map
    beat = tm.beat_to_time(21.0) - tm.beat_to_time(20.0)
    assert clip.start_beat == pytest.approx(18.0)
    # Dragging the audio right shows earlier audio in the same place.
    assert clip.source_start == pytest.approx(before - beat, abs=0.02)


# --------------------------------------------------------------------------
# 2. Audio quantize
# --------------------------------------------------------------------------
def test_quantize_a_selection_with_a_strength(studio):
    _t1, c1 = take_with(studio, ramp(2.0), 16.0)
    _t2, c2 = take_with(studio, ramp(2.0), 24.0)
    assert studio.quantize_clips([c1.id], strength=0.4, mode="grid", division=16) == 1
    assert c1.quantize.enabled and c1.quantize.strength == pytest.approx(0.4)
    assert c1.quantize.grid_division == 16
    assert not c2.quantize.enabled
    studio.undo()
    assert not studio.project.clip_by_id(c1.id).quantize.enabled


def test_quantize_a_whole_part(studio):
    take_with(studio, ramp(2.0), 16.0)
    take_with(studio, ramp(2.0), 24.0)
    alto = studio.project.tracks[1]
    n = studio.quantize_clips(track_id=alto.id, strength=1.0)
    audible = [c for c in studio.project.clips_on(alto.id) if not c.mute]
    assert n == len(audible) and all(c.quantize.enabled for c in audible)


# --------------------------------------------------------------------------
# 3. Freeze and bounce in place
# --------------------------------------------------------------------------
def test_freezing_plays_the_rendered_file_instead(studio):
    take_with(studio, ramp(4.0))
    alto = studio.project.tracks[1]
    live = studio.renderer.render_track_full(alto)
    assert studio.freeze_track(alto.id)
    assert alto.frozen_file and (studio.session.audio_dir / alto.frozen_file).exists()

    calls = []
    original = studio.renderer._track_dry
    studio.renderer._track_dry = lambda *a, **k: (
        calls.append(a) if a[0] is alto else None) or original(*a, **k)   # not the background mix
    frozen = studio.renderer.render_track_full(alto)
    assert not calls, "a frozen track runs neither its instrument nor its effects"
    n = min(len(live), len(frozen))
    assert np.allclose(np.asarray(frozen)[:n].reshape(n, -1)[:, 0],
                       np.asarray(live)[:n].reshape(n, -1)[:, 0], atol=1e-4)
    studio.renderer._track_dry = original
    assert studio.unfreeze_track(alto.id) and alto.frozen_file == ""
    studio.undo()
    assert studio.project.track_by_id(alto.id).frozen_file, "unfreeze is one undo step"


def test_bounce_in_place_makes_an_audio_track_and_mutes_the_original(studio):
    take_with(studio, ramp(4.0))
    alto = studio.project.tracks[1]
    before = len(studio.project.tracks)
    new = studio.bounce_to_track(alto.id)
    assert new is not None and len(studio.project.tracks) == before + 1
    assert alto.mute and new.name.startswith("Alto")
    assert [c for c in studio.project.clips if c.track_id == new.id]
    studio.undo()
    assert len(studio.project.tracks) == before and not studio.project.track_by_id(alto.id).mute


# --------------------------------------------------------------------------
# 4. Reverse, and groups
# --------------------------------------------------------------------------
def test_reverse_plays_the_same_stretch_backwards(studio):
    take, clip = take_with(studio, ramp(4.0))
    studio.trim_clip(clip.id, "start", 18.0)
    a, b = clip.source_start, clip_edit.source_end(studio.project, clip)
    assert studio.reverse_clips([clip.id]) == 1
    twin = studio.project.take_by_id(clip.take_id)
    assert twin.reversed_of == take.id
    fwd, _ = sf.read(str(studio.session.audio_dir / take.file), dtype="float32")
    rev, _ = sf.read(str(studio.session.audio_dir / twin.file), dtype="float32")
    assert np.allclose(rev, fwd[::-1])
    assert clip_edit.source_end(studio.project, clip) - clip.source_start == pytest.approx(b - a)
    # Its first sample is the original stretch's last.
    i = int(round(clip.source_start * SR))
    assert rev[i] == pytest.approx(fwd[int(round(b * SR)) - 1], abs=1e-3)
    assert studio.reverse_clips([clip.id]) == 1
    assert clip.take_id == take.id and clip.source_start == pytest.approx(a, abs=1e-6)
    assert sum(1 for t in studio.project.takes if t.reversed_of == take.id) == 1, "made once"


def test_a_group_moves_its_members_together(studio):
    t0, t2 = studio.project.tracks[0], studio.project.tracks[2]
    t0.gain_db, t2.gain_db = -3.0, 2.0
    group = studio.create_group("Backing", [t0.id, t2.id])
    studio.set_group_gain(group.id, -6.0)
    assert (t0.gain_db, t2.gain_db) == (pytest.approx(-9.0), pytest.approx(-4.0)), "balance kept"
    studio.set_group_mute(group.id, True)
    assert t0.mute and t2.mute and not studio.project.tracks[1].mute
    studio.set_group_solo(group.id, True)
    assert t0.solo and t2.solo
    studio.undo()
    studio.undo()
    assert not studio.project.track_by_id(t0.id).mute
    assert studio.project.track_by_id(t0.id).gain_db == pytest.approx(-9.0)
    assert studio.group_by_id(group.id).gain_db == pytest.approx(-6.0)


# --------------------------------------------------------------------------
# 5. Fade curves (the data the redesign session draws)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("shape", ["linear", "power", "exp", "log", "scurve"])
def test_every_fade_shape_runs_from_silence_to_full(shape):
    from acapella.dsp.render import _ramp

    up, down = _ramp(101, shape, True), _ramp(101, shape, False)
    assert up[0] == pytest.approx(0.0, abs=1e-6) and up[-1] == pytest.approx(1.0, abs=1e-6)
    assert down[0] == pytest.approx(1.0, abs=1e-6) and down[-1] == pytest.approx(0.0, abs=1e-6)
    assert np.all(np.diff(up) >= -1e-7) and np.all(np.diff(down) <= 1e-7)


def test_fade_shapes_are_set_for_a_selection_in_one_step(studio):
    take, clip = take_with(studio, ramp(4.0))
    assert studio.set_fade_shapes([clip.id], in_shape="scurve", out_shape="exp") == 2
    assert (clip.fade_in_shape, clip.fade_out_shape) == ("scurve", "exp")
    with pytest.raises(ValueError):
        studio.set_fade_shapes([clip.id], in_shape="wobbly")
    studio.undo()
    assert studio.project.clip_by_id(clip.id).fade_in_shape != "scurve"


def test_moving_a_clip_over_its_neighbour_crossfades_the_overlap(studio):
    tm = studio.project.score.tempo_map
    _t1, first = take_with(studio, ramp(2.0), 16.0)        # 16 .. about 19.2
    _t2, second = take_with(studio, ramp(2.0), 24.0)
    end_first = studio.project.clip_end_beat(first)
    studio.move_clips([second.id], (end_first - 1.0) - 24.0)  # now overlaps by one beat
    second = studio.project.clip_by_id(second.id)
    first = studio.project.clip_by_id(first.id)
    overlap = tm.beat_to_time(end_first) - tm.beat_to_time(end_first - 1.0)
    assert first.fade_out == pytest.approx(overlap, abs=0.01) and first.fade_out_shape == "power"
    assert second.fade_in == pytest.approx(overlap, abs=0.01) and second.fade_in_shape == "power"


def test_take_ratings_are_the_model_behind_the_stars(studio):
    take, _clip = take_with(studio, ramp(2.0))
    assert studio.rate_take(take.id, 5) and studio.project.take_by_id(take.id).rating == 5
    assert studio.rate_take(take.id, 9) is False or studio.project.take_by_id(take.id).rating == 5
