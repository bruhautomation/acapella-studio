"""Audio follows tempo: the beat map, warp markers, and the stretched render."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core import clip_edit, warp  # noqa: E402
from acapella.core.timebase import TempoEvent  # noqa: E402
from acapella.dsp import stretch  # noqa: E402
from tests.test_clip_edit import SR, add_audio, make  # noqa: E402

def _bursts(seconds: float, every: float, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Decaying 220 Hz notes every ``every`` seconds: easy onsets, a steady pitch."""
    audio = np.zeros(int(seconds * sr), dtype=np.float32)
    starts = np.arange(0.25, seconds - 0.4, every)
    n = int(0.3 * sr)
    k = np.arange(n)
    note = (0.4 * np.sin(2 * np.pi * 220 * k / sr) * np.exp(-k / (0.12 * sr))).astype(np.float32)
    for s in starts:
        i = int(s * sr)
        audio[i:i + n] += note[: audio.size - i]
    return audio, starts


def _onsets(audio: np.ndarray, near, sr: int = SR, threshold: float = 0.05) -> np.ndarray:
    found = []
    for t in near:
        lo, hi = max(0, int((t - 0.08) * sr)), int((t + 0.08) * sr)
        idx = np.argmax(np.abs(audio[lo:hi]) > threshold)
        found.append((lo + idx) / sr)
    return np.array(found)


def _setup(tmp_path, seconds=6.0, every=0.5, bpm=90.0):
    studio = make(tmp_path)
    tm = studio.project.score.tempo_map
    tm.events = [TempoEvent(0.0, bpm)]
    audio, starts = _bursts(seconds, every)
    _take, clip = add_audio(studio, audio, track_index=0)
    for c in [c for c in studio.project.clips if c.track_id == clip.track_id and c.id != clip.id]:
        studio.project.clips.remove(c)
    track = studio.project.tracks[0]
    return studio, tm, clip, track, audio, starts


def test_beat_map_round_trips_through_markers():
    from acapella.core.model import Clip

    clip = Clip(follow_tempo=True, source_bpm=90.0, start_beat=4.0, source_start=1.0)
    assert warp.beat_of(clip, 2.0) == pytest.approx(3.0)
    clip.warp_markers = [[1.0, 1.5], [2.0, 4.0]]      # a second sung over 2.5 beats
    assert warp.beat_of(clip, 1.5) == pytest.approx(2.75)
    assert warp.beat_of(clip, 3.0) == pytest.approx(5.5)          # on at 90 bpm after it
    for s in (0.3, 1.2, 1.9, 2.7):
        assert warp.seconds_of(clip, warp.beat_of(clip, s)) == pytest.approx(s)
    assert warp.song_beat(clip, 1.0) == pytest.approx(4.0)


def test_unchanged_tempo_plays_exactly_as_recorded(tmp_path):
    studio, tm, clip, track, audio, _ = _setup(tmp_path)
    warp.follow(studio.project, clip, True)
    assert studio.renderer.warp_points(clip) is None
    out = studio.renderer._track_dry(track, 0, audio.size)
    np.testing.assert_array_equal(out[: audio.size], studio.renderer.clip_audio(clip)[: audio.size])
    studio.shutdown()


def test_tempo_change_moves_every_onset_with_its_beat(tmp_path):
    studio, tm, clip, track, audio, starts = _setup(tmp_path)
    studio.set_follow_tempo([clip.id], True)
    assert clip.follow_tempo and clip.source_bpm == pytest.approx(90.0)
    tm.events = [TempoEvent(0.0, 120.0)]
    assert studio.project.clip_end_beat(clip) == pytest.approx(6.0 * 1.5, abs=1e-6)
    out = studio.renderer._track_dry(track, 0, studio.renderer.full_length())
    expected = starts * 90.0 / 120.0
    err = np.abs(_onsets(out, expected) - expected)
    assert err.max() < 0.004, err
    # The pitch is kept: 220 Hz still, not 293 Hz.
    seg = out[int(expected[2] * SR) + 500: int(expected[2] * SR) + 500 + 4096]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=1 << 17))
    peak = np.argmax(spec) * SR / (1 << 17)
    assert abs(1200 * np.log2(peak / 220.0)) < 25, peak
    studio.shutdown()


def test_a_clip_that_does_not_follow_keeps_its_seconds(tmp_path):
    studio, tm, clip, track, audio, starts = _setup(tmp_path)
    clip.follow_tempo = False
    tm.events = [TempoEvent(0.0, 120.0)]
    out = studio.renderer._track_dry(track, 0, studio.renderer.full_length())
    err = np.abs(_onsets(out, starts) - starts)
    assert err.max() < 0.002
    studio.shutdown()


def test_a_tempo_change_inside_the_clip(tmp_path):
    """90 bpm, then 120 from beat 4: the first 4 beats play as recorded, the rest faster."""
    studio, tm, clip, track, audio, starts = _setup(tmp_path, seconds=6.0)
    warp.follow(studio.project, clip, True)
    tm.events = [TempoEvent(0.0, 90.0), TempoEvent(4.0, 120.0)]
    out = studio.renderer._track_dry(track, 0, studio.renderer.full_length())
    expected = np.array([tm.beat_to_time(t * 1.5) for t in starts])
    err = np.abs(_onsets(out, expected) - expected)
    assert err.max() < 0.004, err
    studio.shutdown()


def test_recorded_over_a_tempo_change_stays_as_recorded(tmp_path):
    studio, tm, clip, track, audio, starts = _setup(tmp_path)
    tm.events = [TempoEvent(0.0, 90.0), TempoEvent(4.0, 140.0)]
    warp.follow(studio.project, clip, True)          # pinned under the map it was sung to
    assert clip.warp_markers
    assert studio.renderer.warp_points(clip) is None
    assert studio.project.clip_end_beat(clip) == pytest.approx(tm.time_to_beat(6.0), abs=1e-4)
    studio.shutdown()


def test_dragging_a_warp_marker_moves_that_note_only(tmp_path):
    studio, tm, clip, track, audio, starts = _setup(tmp_path)
    studio.set_follow_tempo([clip.id], True)
    # Pin the 4th and 6th notes, and the 5th; then drag the 5th a quarter beat later.
    for s in (starts[3], starts[4], starts[5]):
        assert studio.add_warp_marker(clip.id, float(warp.song_beat(clip, s)))
    pins = warp.markers(clip)
    assert len(pins) == 5                             # the three, and the take's two ends
    target = float(warp.song_beat(clip, starts[4])) + 0.25
    assert studio.move_warp_marker(clip.id, 2, target)
    out = studio.renderer._track_dry(track, 0, studio.renderer.full_length())
    moved = tm.beat_to_time(target)
    assert abs(_onsets(out, [moved])[0] - moved) < 0.004
    for i in (0, 1, 2, 7, 8):                         # untouched notes stay put
        assert abs(_onsets(out, [starts[i]])[0] - starts[i]) < 0.004
    # Undo puts it back.
    studio.undo()
    assert warp.markers(studio.project.clip_by_id(clip.id))[2][1] == pytest.approx(pins[2][1])
    studio.shutdown()


def test_markers_on_onsets_and_split_keep_the_map(tmp_path):
    studio, tm, clip, track, audio, starts = _setup(tmp_path)
    n = studio.auto_warp_markers(clip.id)
    assert n >= len(starts) - 2
    tm.events = [TempoEvent(0.0, 120.0)]
    end = studio.project.clip_end_beat(clip)
    right = studio.split_clip(clip.id, 4.0)
    assert right is not None and right.follow_tempo
    assert right.start_beat == pytest.approx(4.0, abs=0.01)
    assert studio.project.clip_end_beat(right) == pytest.approx(end, abs=1e-6)
    lo, hi = clip_edit.span_seconds(studio.project, clip)
    assert hi == pytest.approx(tm.beat_to_time(studio.project.clip_end_beat(clip)))
    studio.shutdown()


def test_stretcher_lands_each_bend_on_its_sample():
    audio, starts = _bursts(8.0, 0.5)
    ins, outs = [0.0, 3.0, 8.0], [0.0, 2.0, 7.0]
    out = stretch.stretch(audio, SR, ins, outs)
    assert out.size == 7 * SR
    expected = np.interp(starts, ins, outs)
    assert np.abs(_onsets(out, expected) - expected).max() < 0.003


def test_the_arrangement_adds_and_drags_warp_markers(tmp_path):
    """Double-click the strip along a clip's bottom edge: a marker; drag it: the
    audio there lands on the beat it was dropped on; the menu toggles Follow tempo."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtWidgets import QApplication

    from acapella.ui.arrangement import WARP_STRIP, LanesCanvas
    from tests.test_fixes_arrangement import drag, send_mouse

    QApplication.instance() or QApplication(["test"])
    studio, tm, clip, track, audio, starts = _setup(tmp_path)
    lanes = LanesCanvas(studio)
    lanes.resize(1400, 600)
    lanes.px_per_beat = 40.0
    lanes.recompute_size()
    top, height = lanes.lane_of(track.id)
    rect = lanes.clip_rect(clip, track, top, height)
    y = rect.bottom() - WARP_STRIP // 2
    x = lanes.x_of(float(warp.song_beat(clip, starts[4])))
    send_mouse(lanes, QEvent.Type.MouseButtonDblClick, x, y)
    clip = studio.project.clip_by_id(clip.id)
    assert clip.follow_tempo and len(lanes.warp_marker_xs(clip)) == 1
    lanes.update()
    x = lanes.warp_marker_xs(clip)[0]
    drag(lanes, (x, y), (x + 20, y))                  # half a beat later
    clip = studio.project.clip_by_id(clip.id)
    pin = warp.markers(clip)[lanes.warp_marker_indexes(clip)[0]]
    assert float(warp.song_beat(clip, pin[0])) == pytest.approx(lanes.snap(lanes.beat_at(x + 20)), abs=0.13)
    # A double-click above the strip still opens the pitch editor, not a marker.
    seen = []
    lanes.clipActivated.connect(seen.append)
    send_mouse(lanes, QEvent.Type.MouseButtonDblClick, x - 60, rect.top() + 14)
    assert seen == [clip.id] and len(lanes.warp_marker_xs(studio.project.clip_by_id(clip.id))) == 1
    lanes.close()
    studio.shutdown()
