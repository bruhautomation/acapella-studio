"""Recording, takes and comping, and clip editing: what the December 2026 audit found.

The audit song (Verse 0-16, Chorus 16-32), Alto armed, one bar of count-in; takes are
fed in as written files (see tests/test_record_at_playhead.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core import clip_edit, comping  # noqa: E402
from tests.test_record_at_playhead import (  # noqa: E402,F401
    audible, sections, studio, window,
)
from tests.test_render import SR  # noqa: E402

_n = 0


def sing(studio, seconds: float, freq: float = 220.0, level: float = 0.2):
    """Stop the open take after the count-in and ``seconds`` of a steady sine."""
    global _n
    _n += 1
    ctx = studio._recording_context
    tm = studio.project.score.tempo_map
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    frames = int(round((pre + seconds) * SR))
    audio = (level * np.sin(2 * np.pi * freq * np.arange(frames) / SR)).astype(np.float32)[:, None]
    path = studio.session.audio_dir / f"raw-audit-comp-{_n}.wav"
    sf.write(str(path), audio, SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    return studio.finish_recording()


@pytest.fixture
def three(studio):
    """Three whole-chorus takes at different pitches; Take 3 plays."""
    _verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    seconds = tm.beat_to_time(32.0) - tm.beat_to_time(16.0)
    for freq in (220.0, 330.0, 440.0):
        studio.start_recording(chorus)
        sing(studio, seconds, freq)
    alto = studio.project.tracks[1]
    return studio, alto, studio.project.takes_for(alto.id)


def playing(studio, alto, beat):
    seg = comping.segment_at(studio.project, alto.id, beat)
    return seg[2].take_id if seg else None


def envelope_around(studio, track, beat, seconds=0.1):
    """RMS of the track's dry sum in 10 ms windows round ``beat``."""
    r = studio.renderer
    dry = r._track_dry(track, 0, r.full_length())
    t = studio.project.score.tempo_map.beat_to_time(beat)
    sr = r.sample_rate
    a, b = int((t - seconds) * sr), int((t + seconds) * sr)
    win = int(0.01 * sr)
    seg = dry[a:b]
    return np.sqrt(np.convolve(seg ** 2, np.ones(win) / win, mode="valid"))


# --------------------------------------------------------------------------
# Seams
# --------------------------------------------------------------------------
def test_a_take_meeting_itself_does_not_swell(three):
    """Ctrl+Down to the take already playing next door left two pieces of Take 2 joined by
    equal-power curves: +3 dB at the seam (0.14 rms -> 0.19)."""
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    studio.promote_take(alto.id, takes[1].id, 26.0)        # Take 2 over 24..32
    studio.cycle_take(alto.id, 22.0, +1)                    # Take 2 over 20..24 too
    assert playing(studio, alto, 22.0) == playing(studio, alto, 28.0) == takes[1].id
    env = envelope_around(studio, alto, 24.0)
    steady = 0.2 / np.sqrt(2)
    assert env.max() < steady * 1.06, "no bump where Take 2 meets Take 2"
    assert env.min() > steady * 0.94


def test_different_takes_still_join_with_equal_power(three):
    studio, alto, takes = three
    new = studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    assert new.fade_in_shape == clip_edit.POWER and new.fade_out_shape == clip_edit.POWER


# --------------------------------------------------------------------------
# The lanes, through the window
# --------------------------------------------------------------------------
def _double_click(app, canvas, x, y):
    """What Windows sends for a double-click: press, release, double-click, release."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    pos = QPointF(x, y)
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    for kind, buttons in ((QMouseEvent.Type.MouseButtonPress, left), (QMouseEvent.Type.MouseButtonRelease, none),
                          (QMouseEvent.Type.MouseButtonDblClick, left), (QMouseEvent.Type.MouseButtonRelease, none)):
        app.sendEvent(canvas, QMouseEvent(kind, pos, canvas.mapToGlobal(pos), left, buttons,
                                          Qt.KeyboardModifier.NoModifier))


def test_double_clicking_a_take_lane_is_one_undo_step(three, window):
    """The double-click's first click promoted the take over one segment (a step of its own),
    so one Ctrl+Z left half a comp behind."""
    from PySide6.QtWidgets import QApplication

    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    before = audible(studio, alto)
    studio.set_show_takes(alto.id, True)
    window._refresh_all()
    canvas = window.arrangement.lanes
    rows = {take.id: top for _t, take, top in canvas.take_lanes()}
    _double_click(QApplication.instance(), canvas, canvas.x_of(28.0), rows[takes[1].id] + 15)
    for beat in (17.0, 22.0, 30.0):
        assert playing(studio, alto, beat) == takes[1].id
    studio.undo()
    assert audible(studio, alto) == before


def test_a_click_on_a_punch_in_selects_what_you_see(studio, window):
    """The muted middle of the old take came after the punch-in in the clip list, so a click on
    the punch-in selected the hidden muted piece."""
    _verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    studio.start_recording(chorus)
    sing(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    studio.start_recording(at_beat=20.0)
    punch, = sing(studio, tm.beat_to_time(24.0) - tm.beat_to_time(20.0), 330.0)
    window._refresh_all()
    canvas = window.arrangement.lanes
    top, height = next((top, h) for t, top, h in canvas.lane_rects() if t.id == alto.id)
    from PySide6.QtCore import QPoint

    clip, _track = canvas.clip_at(QPoint(int(canvas.x_of(22.0)), top + height // 2))
    assert clip is not None and not clip.mute and clip.take_id == punch.id
    under = [c for c in studio.project.clips_on(alto.id) if c.mute]
    assert under and canvas._under_audible(under[0]) == "all"


def test_select_all_leaves_out_takes_hidden_under_the_comp(three, window):
    """Ctrl+A picked up every muted older take too, so Ctrl+A, M, M played them all at once."""
    studio, alto, takes = three
    window._refresh_all()
    window.arrangement.select_all_clips()
    window.arrangement.toggle_mute_selected()
    window.arrangement.toggle_mute_selected()
    assert len([c for c in studio.project.clips_on(alto.id) if not c.mute]) == 1


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
def test_discarding_an_overdub_takes_its_new_track_away(studio, window):
    """Discard left an empty "Alto overdub" track behind."""
    names = [t.name for t in studio.project.tracks]
    studio.set_session_setting("record_mode", "overdub")
    studio.start_recording(at_beat=20.0)
    sing(studio, 3.0)
    assert "Alto overdub" in [t.name for t in studio.project.tracks]
    window._discard_take()
    assert [t.name for t in studio.project.tracks] == names
    assert studio.project.tracks[1].armed


def test_a_second_overdub_discard_keeps_the_track_with_the_first(studio, window):
    studio.set_session_setting("record_mode", "overdub")
    studio.start_recording(at_beat=20.0)
    sing(studio, 3.0)
    studio.start_recording(at_beat=24.0)
    sing(studio, 3.0)
    window._discard_take()
    dub = [t for t in studio.project.tracks if t.name == "Alto overdub"]
    assert dub and len(studio.project.takes_for(dub[0].id)) == 1


def test_the_loop_take_notice_counts_passes(studio, window):
    _verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus, loop=True)
    ctx = studio._recording_context
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    frames = int((pre + 3 * (tm.beat_to_time(32.0) - tm.beat_to_time(16.0))) * SR)
    path = studio.session.audio_dir / "raw-audit-loop.wav"
    sf.write(str(path), np.full((frames, 1), 0.2, np.float32), SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    studio.finish_recording()
    window._show_take_toast(studio.last_take)
    assert window.take_toast.label.text() == "Alto Take 1: 3 passes kept"


# --------------------------------------------------------------------------
# Deleting a take
# --------------------------------------------------------------------------
def test_deleting_the_take_you_hear_brings_back_the_one_before(three):
    """Deleting the playing take left the section silent: the older takes stayed muted."""
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    before = audible(studio, alto)
    assert studio.delete_take(takes[2].id)
    assert playing(studio, alto, 18.0) == takes[1].id
    assert playing(studio, alto, 22.0) == takes[0].id, "the rest of the comp is untouched"
    assert playing(studio, alto, 30.0) == takes[1].id
    studio.undo()
    assert audible(studio, alto) == before


def test_deleting_the_only_take_leaves_silence(studio):
    studio.start_recording(at_beat=4.0)
    take, = sing(studio, 2.0)
    alto = studio.project.tracks[1]
    assert studio.delete_take(take.id)
    assert audible(studio, alto) == []


# --------------------------------------------------------------------------
# Vocal tools and flattening
# --------------------------------------------------------------------------
def test_double_from_another_take_reads_the_same_moment(studio):
    """A retake from beat 20 doubling a take from 16 played its beat-20 singing at beat 16."""
    _verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    studio.start_recording(chorus)
    sing(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    studio.start_recording(at_beat=20.0)
    sing(studio, tm.beat_to_time(32.0) - tm.beat_to_time(20.0), 330.0)
    first, retake = studio.project.takes_for(alto.id)
    clip = studio.comp_whole_take(alto.id, first.id)
    double = studio.add_double(alto.id, mode="take", take_id=retake.id, clip_ids=[clip.id])
    twin, = studio.project.clips_on(double.id)
    assert twin.take_id == retake.id
    assert twin.start_beat == pytest.approx(20.0, abs=0.01), "the retake begins at 20"
    lo, _hi = clip_edit.take_span_seconds(studio.project, retake.id)
    a, _b = clip_edit.span_seconds(studio.project, twin)
    assert a == pytest.approx(lo, abs=1e-3)
    assert twin.source_start == pytest.approx(retake.preroll, abs=1e-3), "from the retake's downbeat"


def test_double_from_a_take_sung_elsewhere_makes_nothing(studio):
    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    studio.start_recording(verse)
    sing(studio, tm.beat_to_time(16.0))
    studio.start_recording(chorus)
    sing(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    verse_take, chorus_take = studio.project.takes_for(alto.id)
    clip = next(c for c in studio.project.clips_on(alto.id) if c.take_id == chorus_take.id)
    tracks = len(studio.project.tracks)
    assert studio.add_double(alto.id, mode="take", take_id=verse_take.id, clip_ids=[clip.id]) is None
    assert len(studio.project.tracks) == tracks


def test_flatten_does_not_bake_in_the_formant_shift_it_keeps(three, monkeypatch):
    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    for c in studio.project.clips_on(alto.id):
        c.correction.formant_shift = 0.15
    seen = []
    real = studio.renderer.clip_audio
    monkeypatch.setattr(studio.renderer, "clip_audio", lambda c: (seen.append(c.correction.formant_shift), real(c))[1])
    flat = studio.flatten_comp(alto.id)
    assert seen and all(abs(x) < 1e-9 for x in seen), "the pieces are bounced without it"
    assert flat.correction.formant_shift == pytest.approx(0.15), "and the flat clip applies it once"


# --------------------------------------------------------------------------
# Save and reopen
# --------------------------------------------------------------------------
def test_the_comp_and_the_take_marks_survive_reopening(three):
    from acapella.core.studio import Studio

    studio, alto, takes = three
    studio.comp_take(alto.id, takes[0].id, 20.0, 24.0)
    studio.rate_take(takes[1].id, 4)
    studio.flag_take(takes[0].id)
    studio.set_take_colour(takes[2].id, "#123456")
    studio.set_take_filter(alto.id, "flagged")
    comp = audible(studio, alto)
    studio.save_project()
    again = Studio()
    again.open_project(studio.session.folder)
    alto2 = again.project.track_by_id(alto.id)
    assert audible(again, alto2) == comp
    marks = [(t.rating, t.flagged, t.colour) for t in again.project.takes_for(alto.id)]
    assert marks == [(0, True, ""), (4, False, ""), (0, False, "#123456")]
    assert alto2.take_filter == "flagged"
    again.engine.close()


def test_discard_and_go_again_punches_the_same_range(studio, window):
    """Go again after a punch take recorded from punch-in on and never stopped at punch-out."""
    tm = studio.project.score.tempo_map
    studio.set_punch_range(20.0, 24.0)
    studio.start_recording(punch=studio.punch_range())
    sing(studio, tm.beat_to_time(24.5) - tm.beat_to_time(20.0))
    window._discard_take(again=True)
    ctx = studio._recording_context
    assert ctx is not None and ctx["punch"] == (20.0, 24.0)
    assert studio.frame_to_beat(studio.calls[-1]["stop_at"]) == pytest.approx(24.5, abs=0.01)


def test_discard_and_go_again_loops_the_same_range(studio, window):
    """A ruler loop over part of a section came back as the whole section."""
    tm = studio.project.score.tempo_map
    studio.start_recording(loop=True, loop_range=(20.0, 24.0))
    ctx = studio._recording_context
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    frames = int((pre + 2 * (tm.beat_to_time(24.0) - tm.beat_to_time(20.0))) * SR)
    path = studio.session.audio_dir / "raw-audit-loop-range.wav"
    sf.write(str(path), np.full((frames, 1), 0.2, np.float32), SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    studio.finish_recording()
    window._discard_take(again=True)
    assert studio._recording_context["loop"] == (20.0, 24.0)


def test_comping_the_chorus_does_not_mark_the_verse_comped(studio):
    """A take sung from the Verse on, promoted over the Chorus, reaches a crossfade into the
    Verse; that is not comping the Verse."""
    from acapella.core.model import WorkStatus

    verse, chorus = sections(studio)
    tm = studio.project.score.tempo_map
    alto = studio.project.tracks[1]
    studio.start_recording(at_beat=8.0)
    long_take, = sing(studio, tm.beat_to_time(32.0) - tm.beat_to_time(8.0))
    studio.start_recording(chorus)
    sing(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0), 330.0)
    was = studio.project.status_of(verse.id, alto.id).status
    studio.promote_take(alto.id, long_take.id, 20.0)
    assert playing(studio, alto, 20.0) == long_take.id
    assert studio.project.status_of(chorus.id, alto.id).status is WorkStatus.COMPED
    assert studio.project.status_of(verse.id, alto.id).status == was
