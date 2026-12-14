"""Record where the playhead is, and overwrite only what was sung over.

The recording audit (driving the real window) found:

* Record ignored the playhead: with it at beat 20 in the Chorus and Verse chosen
  in the SECTION box, the take went into the Verse at beat 0; in Loop mode at beat
  22 it started from 16; and after every take, and on Stop, the playhead jumped
  back.
* A short retake muted the *whole* section's older takes (the rest of the chorus
  went silent), while a take running past its section's end was not quieted
  there at all, so that stretch played doubled.
* The clip began at the count-in, not where recording was meant to start.

Each test below is one of those cases. The fixture song has Verse on beats 0-16
and Chorus on 16-32.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from tests.test_render import SR  # noqa: E402
from tests.test_studio import make_studio  # noqa: E402

_n = 0


@pytest.fixture
def studio(tmp_path):
    s = make_studio(tmp_path)
    for t in s.project.tracks:
        t.armed = False
    s.project.tracks[1].armed = True            # the Alto, as in the audit
    verse, chorus = s.project.ordered_sections()[:2]
    verse.start_beat, verse.end_beat = 0.0, 16.0          # the audit's song: 4 bars each
    chorus.start_beat, chorus.end_beat = 16.0, 32.0
    s.audio.ready = True
    s.project.settings.count_in_bars = 1
    s.calls = []
    s.engine.start_record = lambda path, from_frame, **kw: s.calls.append(
        {"path": path, "from_frame": from_frame, **kw})
    yield s
    s._recording_context = None
    s.engine.close()


def sections(studio):
    by_name = {sec.name: sec for sec in studio.project.ordered_sections()}
    return by_name["Verse"], by_name["Chorus"]


def finish(studio, sung_seconds: float, level: float = 0.2):
    """Stop a take that ran the count-in and then ``sung_seconds`` of singing."""
    global _n
    _n += 1
    ctx = studio._recording_context
    tm = studio.project.score.tempo_map
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    frames = int(round((pre + sung_seconds) * SR))
    path = studio.session.audio_dir / f"raw-test-{_n}.wav"
    sf.write(str(path), np.full((frames, 1), level, np.float32), SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    return studio.finish_recording()


def beats(studio, seconds_from_beat: float, at: float) -> float:
    tm = studio.project.score.tempo_map
    return tm.time_to_beat(tm.beat_to_time(at) + seconds_from_beat)


def audible(studio, track):
    """The audible stretches of a track, as sorted (start, end) beats."""
    out = []
    for c in studio.project.clips:
        if c.track_id == track.id and not c.mute:
            out.append((round(c.start_beat, 3), round(studio.project.clip_end_beat(c), 3)))
    return sorted(out)


def covered(spans, a, b) -> bool:
    """Is every beat of [a, b) inside one of the spans?"""
    x = a
    for s, e in sorted(spans):
        if s <= x + 1e-3 and e > x:
            x = e
    return x >= b - 1e-3


def overlapping(spans, a, b) -> float:
    """Beats of [a, b) that two or more spans play at once."""
    grid = np.arange(a, b, 0.05)
    counts = np.zeros(grid.size)
    for s, e in spans:
        counts += (grid >= s) & (grid < e)
    return float(np.sum(counts > 1) * 0.05)


# --------------------------------------------------------------------------
# 1. Record starts at the playhead
# --------------------------------------------------------------------------
def test_record_starts_at_the_playhead_not_the_chosen_section(studio):
    """Audit: playhead 20 (Chorus), Verse chosen -> recorded the Verse from 0."""
    verse, chorus = sections(studio)
    studio.start_recording(verse, at_beat=20.0)        # what Record now passes
    ctx = studio._recording_context
    assert ctx["start_beat"] == pytest.approx(20.0)
    assert ctx["section_id"] == chorus.id
    tm = studio.project.score.tempo_map
    expected = 20.0 - tm.beats_per_bar(0)               # one bar of count-in
    assert studio.frame_to_beat(studio.calls[-1]["from_frame"]) == pytest.approx(expected, abs=0.02)
    take, = finish(studio, 3.0)
    clip = [c for c in studio.project.clips if c.take_id == take.id][0]
    assert clip.start_beat == pytest.approx(20.0)
    assert clip.section_id == chorus.id


def test_the_clip_starts_after_the_count_in_which_stays_as_a_handle(studio):
    """Audit: clips began at record_beat, i.e. on the count-in."""
    studio.start_recording(at_beat=20.0)
    take, = finish(studio, 3.0)
    clip = [c for c in studio.project.clips if c.take_id == take.id][0]
    tm = studio.project.score.tempo_map
    pre = tm.beat_to_time(20.0) - tm.beat_to_time(20.0 - tm.beats_per_bar(0))
    assert clip.start_beat == pytest.approx(20.0)
    assert clip.source_start == pytest.approx(pre, abs=1e-3), "the count-in is skipped, not cut"
    assert take.start_beat < 20.0, "and the file still holds it, to drag the clip's front out over"


def test_stop_leaves_the_playhead_where_it_stopped(studio):
    """Audit: after a take the playhead jumped back to the section start."""
    studio.start_recording(at_beat=20.0)
    studio.engine._pos = studio.beat_to_frame(26.0)       # where Stop was pressed
    finish(studio, 3.0)
    assert studio.position_beat == pytest.approx(26.0, abs=0.01)
    assert studio.record_return_beat == pytest.approx(20.0)


# --------------------------------------------------------------------------
# 2. The overwrite rule
# --------------------------------------------------------------------------
def test_a_short_retake_silences_only_what_it_covers(studio):
    """Audit: a 12-18.4 retake muted the whole of the Chorus's first take."""
    verse, chorus = sections(studio)
    alto = studio.project.tracks[1]
    studio.start_recording(chorus)                        # the whole chorus, 16..32
    tm = studio.project.score.tempo_map
    finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    assert covered(audible(studio, alto), 16.0, 32.0)

    studio.start_recording(at_beat=20.0)                  # a short retake, 20..about 24
    finish(studio, 2.0)
    end = beats(studio, 2.0, 20.0)
    spans = audible(studio, alto)
    assert covered(spans, 16.0, 32.0), "the rest of the chorus still plays"
    assert overlapping(spans, 16.0, 32.0) < 0.1, "and nothing plays twice"
    first = [s for s in spans if s[0] <= 16.001]
    assert first and first[0][1] == pytest.approx(20.0, abs=0.05), "the old take stops at the retake"
    assert any(abs(s[0] - end) < 0.05 for s in spans), "and comes back after it"


def test_a_take_running_into_the_next_section_is_not_doubled(studio):
    """Audit (d3_alto_overlap): a Verse take running on played over the Chorus take."""
    verse, chorus = sections(studio)
    alto = studio.project.tracks[1]
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus)
    finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    studio.start_recording(at_beat=12.0)                  # Verse, running on to about beat 22
    finish(studio, tm.beat_to_time(22.0) - tm.beat_to_time(12.0))
    spans = audible(studio, alto)
    assert overlapping(spans, 0.0, 32.0) < 0.1
    assert covered(spans, 12.0, 32.0)
    # The chorus take is only silenced where the new one sang.
    chorus_clips = [c for c in studio.project.clips
                    if c.track_id == alto.id and not c.mute and c.section_id == chorus.id
                    and c.start_beat >= 21.9]
    assert chorus_clips, "the chorus take plays again after the new take ends"


def test_a_retake_never_reaches_past_what_it_recorded(studio):
    """Never the whole section: a take covering 20..22 leaves 22..32 alone."""
    verse, chorus = sections(studio)
    alto = studio.project.tracks[1]
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus)
    finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    before = audible(studio, alto)
    studio.start_recording(at_beat=20.0)
    finish(studio, tm.beat_to_time(22.0) - tm.beat_to_time(20.0))
    after = audible(studio, alto)
    assert covered(after, 22.0, 32.0) and covered(before, 22.0, 32.0)


def test_undo_takes_the_whole_retake_back(studio):
    verse, chorus = sections(studio)
    alto = studio.project.tracks[1]
    tm = studio.project.score.tempo_map
    studio.start_recording(chorus)
    finish(studio, tm.beat_to_time(32.0) - tm.beat_to_time(16.0))
    before = audible(studio, alto)
    studio.start_recording(at_beat=20.0)
    finish(studio, 2.0)
    studio.undo()
    assert audible(studio, alto) == before


# --------------------------------------------------------------------------
# Through the window: Record and Stop as the user presses them
# --------------------------------------------------------------------------
@pytest.fixture
def window(studio):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from acapella.ui import theme
    from acapella.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    guard = QTimer()
    guard.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().close())
    guard.start(200)
    win = MainWindow(studio)
    win.take_prompt = lambda: "keep"
    win.show()
    app.processEvents()
    yield win
    guard.stop()
    for timer in win.findChildren(QTimer):           # the tick, the CPU badge, the take notice
        timer.stop()
    studio._recording_context = None
    studio.session._dirty = False
    win.close()
    win.deleteLater()
    app.processEvents()                              # destroyed now, not during a later test


def test_the_record_button_uses_the_playhead_in_song_mode(window, studio):
    verse, chorus = sections(studio)
    window._section_selected(verse.id)
    studio.engine._pos = studio.beat_to_frame(20.0)
    window._toggle_record()
    assert studio._recording_context["start_beat"] == pytest.approx(20.0)
    assert studio._recording_context["section_id"] == chorus.id


def test_the_record_button_loops_the_section_under_the_playhead(window, studio):
    """Audit: Loop mode with the playhead at 22 looped from the chosen section."""
    verse, chorus = sections(studio)
    window._section_selected(verse.id)
    studio.set_play_mode("loop")
    window.transport.refresh()
    studio.engine._pos = studio.beat_to_frame(22.0)
    window._toggle_record()
    assert studio._recording_context["loop"] == (pytest.approx(chorus.start_beat),
                                                 pytest.approx(chorus.end_beat))


def test_stop_then_stop_again_goes_back_to_the_take(window, studio):
    studio.engine._pos = studio.beat_to_frame(20.0)
    window._toggle_record()
    studio.engine._pos = studio.beat_to_frame(27.0)
    ctx = studio._recording_context
    tm = studio.project.score.tempo_map
    pre = tm.beat_to_time(ctx["start_beat"]) - tm.beat_to_time(ctx["record_beat"])
    frames = int((pre + 3.0) * SR)
    path = studio.session.audio_dir / "raw-window.wav"
    sf.write(str(path), np.full((frames, 1), 0.2, np.float32), SR, subtype="FLOAT")
    studio.engine.stop_record = lambda: RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Test")
    window._stop()                                     # Stop: stays put
    assert studio.position_beat == pytest.approx(27.0, abs=0.01)
    window._stop()                                     # Stop again (Return): back to the take
    assert studio.position_beat == pytest.approx(20.0, abs=0.01)
