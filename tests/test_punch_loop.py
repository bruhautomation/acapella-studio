"""Loop + Punch: the loop repeats, and every pass keeps only punch-in..punch-out.

As in Logic or Reaper: playback loops the whole loop range (the count-in before
the loop's start), but each pass records only between the red punch markers, so
the take lanes get one take of just the punched phrase per pass. Punch used to be
ignored altogether whenever Loop was on (start_recording dropped ``punch`` when
``loop`` was set, and the Record button never passed it).

Same song as tests/test_record_at_playhead.py: Verse 0-16, Chorus 16-32, the Alto
armed, a one-bar count-in. Recordings are fed in as written files.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from tests.test_record_at_playhead import (  # noqa: E402,F401
    audible, finish, sections, studio, window,
)
from tests.test_render import SR  # noqa: E402

LOOP = (16.0, 32.0)
PUNCH = (20.0, 24.0)
_n = 0


def seconds(studio, a: float, b: float) -> float:
    tm = studio.project.score.tempo_map
    return tm.beat_to_time(b) - tm.beat_to_time(a)


def sing_passes(studio, passes: float, latency: int = 0):
    """Stop the open loop take after the count-in and ``passes`` loops, pass k sung at 0.1 * (k + 1)."""
    global _n
    _n += 1
    ctx = studio._recording_context
    a, b = ctx["loop"]
    pre = int(round(seconds(studio, ctx["record_beat"], ctx["start_beat"]) * SR))
    loop_len = int(round(seconds(studio, a, b) * SR))
    frames = pre + int(round(passes * loop_len)) + latency
    audio = np.zeros(frames, np.float32)
    for k in range(int(np.ceil(passes))):
        lo = pre + latency + k * loop_len
        audio[lo:min(frames, lo + loop_len)] = 0.1 * (k + 1)
    path = studio.session.audio_dir / f"raw-punch-loop-{_n}.wav"
    sf.write(str(path), audio[:, None], SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=latency, input_name="Test")
    return studio.finish_recording()


def clip_of(studio, take):
    return next(c for c in studio.project.clips if c.take_id == take.id)


# --------------------------------------------------------------------------
# Starting: the loop plays, punch is remembered, nothing stops by itself
# --------------------------------------------------------------------------
def test_loop_record_with_punch_keeps_the_punch_range(studio):
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    ctx = studio._recording_context
    assert ctx["loop"] == LOOP and ctx["punch"] == PUNCH
    assert ctx["start_beat"] == pytest.approx(16.0), "the pass starts at the loop's start"
    call = studio.calls[-1]
    assert studio.frame_to_beat(call["from_frame"]) == pytest.approx(12.0, abs=0.02), \
        "the count-in comes before the loop's start, not before punch-in"
    assert call["stop_at"] is None, "the loop keeps going until you stop it"
    assert studio.engine.loop_record is True
    assert studio.record_notice == ""


def test_every_pass_becomes_a_take_of_just_the_punched_phrase(studio):
    alto = studio.project.tracks[1]
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    takes = sing_passes(studio, 3.0)
    assert len(takes) == 3
    want = seconds(studio, *PUNCH)
    for k, take in enumerate(takes):
        assert take.start_beat == pytest.approx(20.0)
        assert take.duration == pytest.approx(want, abs=2.0 / SR)
        assert take.folder and take.folder == takes[0].folder       # one lane, stepping through passes
        audio, _ = sf.read(str(studio.session.audio_dir / take.file), dtype="float32")
        assert np.allclose(audio, 0.1 * (k + 1), atol=1e-6), "each holds its own pass, punch range only"
        clip = clip_of(studio, take)
        assert clip.start_beat == pytest.approx(20.0)
        assert studio.project.clip_end_beat(clip) == pytest.approx(24.0, abs=0.01)
    heard = [clip_of(studio, t) for t in takes if not clip_of(studio, t).mute]
    assert [c.take_id for c in heard] == [takes[-1].id], "the newest complete pass plays"
    assert alto.show_takes is True
    # Outside the punch range nothing new plays: the take covers only 20..24.
    new_ids = {t.id for t in takes}
    assert [(round(c.start_beat, 2), round(studio.project.clip_end_beat(c), 2))
            for c in studio.project.clips if c.take_id in new_ids and not c.mute] == [(20.0, 24.0)]


def test_a_pass_stopped_before_punch_in_is_dropped(studio):
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    # Pass 3 stopped at beat 18 of the loop (an eighth in): it never reached punch-in.
    takes = sing_passes(studio, 2.125)
    assert len(takes) == 2


def test_a_pass_stopped_inside_the_punch_range_is_kept_but_not_heard(studio):
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    # Pass 3 stopped at beat 23: three quarters of the punch range.
    takes = sing_passes(studio, 2.4375)
    assert len(takes) == 3
    heard = [t for t in takes if not clip_of(studio, t).mute]
    assert heard == [takes[1]], "the newest *complete* pass plays"


def test_latency_is_taken_out_of_each_punched_pass(studio):
    latency = 480
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    takes = sing_passes(studio, 2.0, latency=latency)
    clip = clip_of(studio, takes[1])
    assert clip.source_start == pytest.approx(latency / SR)
    audio, _ = sf.read(str(studio.session.audio_dir / takes[1].file), dtype="float32")
    played = audio[latency:]
    assert np.allclose(played, 0.2, atol=1e-6)


def test_a_punched_loop_take_is_one_undo_step(studio):
    before = (len(studio.project.takes), len(studio.project.clips))
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    sing_passes(studio, 3.0)
    assert studio.session.undo()
    assert (len(studio.project.takes), len(studio.project.clips)) == before


# --------------------------------------------------------------------------
# A punch range that does not fit the loop
# --------------------------------------------------------------------------
def test_punch_outside_the_loop_records_the_whole_loop_and_says_so(studio):
    studio.start_recording(loop=True, loop_range=LOOP, punch=(4.0, 8.0))
    ctx = studio._recording_context
    assert ctx["punch"] is None
    assert "outside the loop" in studio.record_notice
    assert studio.record_notice in studio.messages
    takes = sing_passes(studio, 2.0)
    assert len(takes) == 2
    assert all(t.start_beat == pytest.approx(16.0) for t in takes)
    assert takes[0].duration == pytest.approx(seconds(studio, *LOOP), abs=2.0 / SR)


def test_punch_over_the_loops_end_keeps_only_the_part_inside(studio):
    studio.start_recording(loop=True, loop_range=LOOP, punch=(28.0, 36.0))
    assert studio._recording_context["punch"] == (28.0, 32.0)
    assert "inside the loop" in studio.record_notice
    takes = sing_passes(studio, 2.0)
    assert [round(t.start_beat, 3) for t in takes] == [28.0, 28.0]
    assert studio.project.clip_end_beat(clip_of(studio, takes[-1])) == pytest.approx(32.0, abs=0.01)


def test_loop_punch_span_rules(studio):
    assert studio.loop_punch_span(LOOP, PUNCH) == (PUNCH, "")
    assert studio.loop_punch_span(LOOP, (10.0, 18.0))[0] == (16.0, 18.0)
    span, text = studio.loop_punch_span(LOOP, (32.0, 40.0))       # touching the end is outside
    assert span is None and text


# --------------------------------------------------------------------------
# Replace mode: the old part goes quiet only between the markers
# --------------------------------------------------------------------------
def test_replace_mode_blanks_only_the_punch_range_while_looping(studio):
    alto = studio.project.tracks[1]
    _verse, chorus = sections(studio)
    studio.start_recording(chorus)
    finish(studio, seconds(studio, 16.0, 32.0))                  # an old take over the chorus
    studio.project.settings.record_mode = "replace"
    studio.start_recording(loop=True, loop_range=LOOP, punch=PUNCH)
    spans = audible(studio, alto)
    assert any(s <= 16.01 and e >= 19.9 for s, e in spans), "the old part still plays before punch-in"
    assert any(s <= 24.1 and e >= 31.99 for s, e in spans), "and after punch-out"
    assert not any(s < 23.9 and e > 20.1 for s, e in spans), "but not between the markers"
    takes = sing_passes(studio, 2.0)
    spans = audible(studio, alto)
    heard = clip_of(studio, takes[-1])
    assert not heard.mute
    others = [(s, e) for s, e in spans if not (abs(s - 20.0) < 0.01 and abs(e - 24.0) < 0.01)]
    assert not any(s < 23.9 and e > 20.1 for s, e in others), "only the new pass plays at 20..24"


# --------------------------------------------------------------------------
# Unchanged: plain loop record, plain punch
# --------------------------------------------------------------------------
def test_plain_loop_record_is_unchanged(studio):
    studio.start_recording(loop=True, loop_range=LOOP)
    assert studio._recording_context["punch"] is None
    takes = sing_passes(studio, 2.0)
    assert len(takes) == 2 and all(t.start_beat == pytest.approx(16.0) for t in takes)


def test_plain_punch_is_unchanged(studio):
    studio.start_recording(punch=PUNCH)
    ctx = studio._recording_context
    assert ctx["loop"] is None and ctx["punch"] == PUNCH
    assert studio.frame_to_beat(studio.calls[-1]["stop_at"]) == pytest.approx(24.5, abs=0.02)


# --------------------------------------------------------------------------
# Through the window: the Record button, the status bar, the take notice, Go again
# --------------------------------------------------------------------------
def _loop_on(window, studio):
    studio.playback.loop(*LOOP)
    window.transport.refresh()
    if not window.transport.loop.isChecked():
        window.transport.loop.setChecked(True)


def test_the_record_button_punches_inside_the_loop(window, studio):
    studio.set_punch_range(*PUNCH)
    _loop_on(window, studio)
    window._toggle_record()
    ctx = studio._recording_context
    assert ctx["loop"] == LOOP and ctx["punch"] == PUNCH


def test_the_record_button_says_when_punch_is_outside_the_loop(window, studio):
    studio.set_punch_range(4.0, 8.0)
    _loop_on(window, studio)
    window._toggle_record()
    assert studio._recording_context["punch"] is None
    assert "outside the loop" in window.statusBar().currentMessage()


def test_take_notice_and_go_again_keep_loop_and_punch(window, studio):
    from PySide6.QtWidgets import QApplication

    studio.set_punch_range(*PUNCH)
    _loop_on(window, studio)
    window._toggle_record()
    window.take_prompt = None                     # the notice, not the question
    takes = sing_passes(studio, 3.0)
    assert len(takes) == 3
    info = studio.last_take
    assert info is not None and info["punch"] == PUNCH and info["loop_range"] == LOOP
    QApplication.instance().processEvents()
    window._show_take_toast(info)
    assert "3 passes" in window.take_toast.label.text()
    window._discard_take(info, again=True)
    assert all(studio.project.take_by_id(t.id) is None for t in takes), "the passes are discarded"
    ctx = studio._recording_context
    assert ctx is not None and ctx["loop"] == LOOP and ctx["punch"] == PUNCH
