"""The three ways a recording session used to cost you a take.

None of these are about audio quality. They are about a take that is silently
wrong, silently misplaced, or silently gone -- the kind of fault you only find
much later, when the performance cannot be repeated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import RecordResult  # noqa: E402
from acapella.core.model import WorkStatus  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402
from tests.test_studio import make_studio  # noqa: E402


_captures = 0


def captured(studio, channels: int, frames: int = SR // 2) -> Path:
    """A raw capture file with the given number of interface channels.

    A fresh name each time: splitting a capture into takes deletes the raw
    file, as it should -- it is scratch, and at 192 kHz a multichannel one is
    enormous -- so two takes cannot share a path.
    """
    global _captures
    _captures += 1
    data = np.zeros((frames, channels), dtype=np.float32)
    for channel in range(channels):
        # A different level per channel, so which one was taken is obvious.
        data[:, channel] = 0.1 * (channel + 1)
    path = studio.session.audio_dir / f"raw-{channels}ch-{_captures}.wav"
    sf.write(str(path), data, SR, subtype="FLOAT")
    return path


def context_for(studio, tracks, path, record_beat: float = 0.0) -> dict:
    return {
        "tracks": [t.id for t in tracks],
        "section_id": studio.project.ordered_sections()[0].id,
        "record_beat": record_beat,
        "raw_path": path,
        "stamp": "20260101-000000",
    }


def result_for(path: Path, channels: int, frames: int = SR // 2) -> RecordResult:
    return RecordResult(
        path=path, start_frame=0, frames=frames, sample_rate=SR,
        channels=channels, latency_samples=0, input_name="Test",
    )


def level_of(studio, take) -> float:
    audio, _sr = sf.read(str(studio.session.audio_dir / take.file), dtype="float32")
    return float(np.max(np.abs(audio)))


# --------------------------------------------------------------------------
# Recording the wrong input
# --------------------------------------------------------------------------
def test_a_track_records_the_input_it_was_given(tmp_path):
    studio = make_studio(tmp_path)
    first, second = studio.project.tracks[0], studio.project.tracks[1]
    first.armed = second.armed = True
    first.input_channel, second.input_channel = 0, 1
    first.use_default_input = second.use_default_input = False   # broken out

    path = captured(studio, 2)
    takes = studio._takes_from_recording(
        result_for(path, 2), context_for(studio, [first, second], path)
    )
    by_track = {t.track_id: t for t in takes}
    assert level_of(studio, by_track[first.id]) == pytest.approx(0.1, abs=0.01)
    assert level_of(studio, by_track[second.id]) == pytest.approx(0.2, abs=0.01)


def test_asking_for_an_input_that_is_not_there_says_so(tmp_path):
    """It used to clamp in silence, so a whole take came off the wrong mic."""
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True
    track.input_channel = 3                   # a two-channel interface is open
    track.use_default_input = False

    path = captured(studio, 2)
    studio.render_state.warnings = []
    studio._takes_from_recording(
        result_for(path, 2), context_for(studio, [track], path)
    )

    warnings = " ".join(studio.render_state.warnings)
    assert track.name in warnings
    assert "input 4" in warnings, "it should say which input was asked for"
    assert "input 2" in warnings, "and which one it actually used"


def test_a_matching_input_warns_about_nothing(tmp_path):
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True
    track.input_channel = 1
    track.use_default_input = False

    path = captured(studio, 2)
    studio.render_state.warnings = []
    studio._takes_from_recording(
        result_for(path, 2), context_for(studio, [track], path)
    )
    assert studio.render_state.warnings == []


# --------------------------------------------------------------------------
# Where the take lands
# --------------------------------------------------------------------------
def test_a_take_recorded_before_the_downbeat_keeps_its_place(tmp_path):
    """A count-in means the capture starts before beat 0, which is allowed.

    The renderer places a clip by its start beat and skips into the audio when
    that is negative, so the singing still lands where it was sung.
    """
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True

    path = captured(studio, 2)
    takes = studio._takes_from_recording(
        result_for(path, 2), context_for(studio, [track], path, record_beat=-4.0)
    )
    assert takes[0].start_beat == pytest.approx(-4.0)
    clip = next(c for c in studio.project.clips if c.take_id == takes[0].id)
    assert clip.start_beat == pytest.approx(-4.0)


def test_the_take_is_marked_recorded_for_its_section(tmp_path):
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True
    section = studio.project.ordered_sections()[0]

    path = captured(studio, 2)
    studio._takes_from_recording(
        result_for(path, 2), context_for(studio, [track], path)
    )
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.RECORDED


def test_the_raw_capture_is_cleaned_up(tmp_path):
    """It is scratch. A session's worth at 192 kHz would fill a disk."""
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True

    path = captured(studio, 2)
    studio._takes_from_recording(
        result_for(path, 2), context_for(studio, [track], path)
    )
    assert not path.exists()


def test_an_older_take_of_the_same_section_is_muted_not_lost(tmp_path):
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True

    one = captured(studio, 2)
    first = studio._takes_from_recording(
        result_for(one, 2), context_for(studio, [track], one)
    )
    two = captured(studio, 2)
    second = studio._takes_from_recording(
        result_for(two, 2), context_for(studio, [track], two)
    )

    clips = [c for c in studio.project.clips if c.track_id == track.id]
    assert len(clips) == 2, "the earlier take stays as a lane"
    older = next(c for c in clips if c.take_id == first[0].id)
    newer = next(c for c in clips if c.take_id == second[0].id)
    assert older.mute and not newer.mute


# --------------------------------------------------------------------------
# Losing a take by closing
# --------------------------------------------------------------------------
def test_stopping_while_recording_finishes_the_take(tmp_path):
    """Closing mid-take must write it, not drop it."""
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True

    path = captured(studio, 2)
    studio._recording_context = context_for(studio, [track], path)

    finished = {"called": False}

    def fake_stop_record():
        finished["called"] = True
        return result_for(path, 2)

    studio.engine.stop_record = fake_stop_record
    studio.stop()

    assert finished["called"], "stopping must close the capture"
    assert studio._recording_context is None
    assert any(t.track_id == track.id for t in studio.project.takes), \
        "the take has to survive being stopped"


def test_shutdown_goes_through_the_same_path(tmp_path):
    studio = make_studio(tmp_path)
    track = studio.project.tracks[0]
    track.armed = True

    path = captured(studio, 2)
    studio._recording_context = context_for(studio, [track], path)
    studio.engine.stop_record = lambda: result_for(path, 2)

    studio.shutdown()
    assert studio._recording_context is None
    assert any(t.track_id == track.id for t in studio.project.takes)
