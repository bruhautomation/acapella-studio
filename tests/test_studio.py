from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import (  # noqa: E402
    LATENCY_WARMUP,
    LATENCY_WINDOW,
    RecordResult,
)

SETTLE = LATENCY_WARMUP + LATENCY_WINDOW + 8
from acapella.core.model import PitchMode, WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.midi_fixtures import CHORDS, satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


def make_studio(tmp_path: Path) -> Studio:
    studio = Studio(Session.new("Studio Test"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"), apply_presets=True)
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Studio Test")
    return studio


def test_import_creates_tracks_with_presets(tmp_path):
    studio = make_studio(tmp_path)
    assert len(studio.project.tracks) == 4
    assert all(t.fx.slots for t in studio.project.tracks), "each part should get a chain"
    assert studio.project.master.fx.slots
    assert any(b.name == "Choir" and b.fx.slots for b in studio.project.buses)


def test_background_render_reaches_the_engine(tmp_path):
    studio = make_studio(tmp_path)
    add_take(studio.session, 0, sing_part(0, cents_flat=20.0), correct=False)

    studio.request_render("test")
    assert studio.wait_for_render(60), "render did not finish"
    assert studio.render_state.last_result is not None
    assert studio.engine.mix_frames > 0
    assert not studio.render_state.warnings, studio.render_state.warnings


def test_auto_tune_section_sets_everything_and_marks_progress(tmp_path):
    studio = make_studio(tmp_path)
    section = studio.project.ordered_sections()[0]
    for voice in range(2):
        clip = add_take(studio.session, voice, sing_part(voice, 30.0), correct=False)
        clip.section_id = section.id

    touched = studio.auto_tune_section(section, strength=0.9, quantize_strength=0.5)
    assert touched == 2
    for clip in studio.project.clips:
        assert clip.correction.enabled
        assert clip.correction.mode is PitchMode.MIDI
        assert clip.quantize.enabled

    for track in studio.project.tracks[:2]:
        assert studio.project.status_of(section.id, track.id).status is WorkStatus.TUNED

    assert studio.wait_for_render(120)


def test_recording_splits_channels_into_one_take_per_armed_part(tmp_path):
    import soundfile as sf

    studio = make_studio(tmp_path)
    section = studio.project.ordered_sections()[0]
    studio.project.tracks[0].armed = True
    studio.project.tracks[0].input_channel = 0
    studio.project.tracks[1].armed = True
    studio.project.tracks[1].input_channel = 1

    # Two channels of "singing", as the interface would have captured them.
    left = sing_part(0, 0.0)
    right = sing_part(1, 0.0)
    n = min(len(left), len(right))
    stereo = np.column_stack([left[:n], right[:n]]).astype(np.float32)
    raw = studio.session.audio_dir / "raw-test.wav"
    sf.write(str(raw), stereo, SR, subtype="FLOAT")

    result = RecordResult(
        path=raw, start_frame=0, frames=n, sample_rate=SR, channels=2,
        latency_samples=480, input_name="Test In",
    )
    context = {
        "tracks": [studio.project.tracks[0].id, studio.project.tracks[1].id],
        "section_id": section.id,
        "record_beat": 0.0,
        "raw_path": raw,
        "stamp": "20260101-000000",
    }
    takes = studio._takes_from_recording(result, context)

    assert len(takes) == 2
    assert {t.track_id for t in takes} == {
        studio.project.tracks[0].id, studio.project.tracks[1].id
    }
    for take in takes:
        assert (studio.session.audio_dir / take.file).exists()
        assert take.latency_samples == 480

    clips = studio.project.clips
    assert len(clips) == 2
    # Latency compensation is applied as a source offset, not by editing audio.
    assert all(c.source_start == pytest.approx(480 / SR) for c in clips)
    assert not raw.exists(), "the interleaved capture should be cleaned up"

    for track in studio.project.tracks[:2]:
        assert studio.project.status_of(section.id, track.id).status is WorkStatus.RECORDED


def test_choosing_a_take_mutes_the_others(tmp_path):
    studio = make_studio(tmp_path)
    section = studio.project.ordered_sections()[0]
    first = add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    second = add_take(studio.session, 0, sing_part(0, 10.0), correct=False)
    for clip in (first, second):
        clip.section_id = section.id

    studio.choose_take(first.id)
    assert not first.mute
    assert second.mute


def test_export_section_only(tmp_path):
    import soundfile as sf

    studio = make_studio(tmp_path)
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    section = studio.project.ordered_sections()[1]      # "Chorus", bars 2-

    target = studio.session.export_dir / "chorus.wav"
    studio.export_mix(target, section)
    assert target.exists()
    data, sr = sf.read(str(target), dtype="float32")
    expected = section.end_beat - section.start_beat
    beat_seconds = 60.0 / 96.0
    # Exactly the section. The old two-second "tail" was the next section's
    # singing, hard-cut, and nothing a bounce of the chorus should contain.
    assert len(data) / sr == pytest.approx(expected * beat_seconds, abs=0.05)


def test_undo_after_status_change(tmp_path):
    studio = make_studio(tmp_path)
    section = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]

    studio.set_status(section.id, track.id, WorkStatus.APPROVED)
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.APPROVED
    assert studio.session.undo()
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.NOT_STARTED


# ---------------------------------------------------------------------------
# Latency compensation
# ---------------------------------------------------------------------------
class _FakeTimeInfo:
    def __init__(self, adc: float, dac: float) -> None:
        self.inputBufferAdcTime = adc
        self.outputBufferDacTime = dac
        self.currentTime = adc


def test_engine_learns_the_round_trip_from_driver_timestamps():
    from acapella.audio.engine import AudioEngine

    engine = AudioEngine(sample_rate=48000)
    assert engine.round_trip_frames == 0

    # The first callbacks after a stream starts are not to be believed.
    for i in range(LATENCY_WARMUP):
        engine._observe_latency(_FakeTimeInfo(i * 0.01, i * 0.01 + 0.008))
    assert engine.round_trip_frames == 0

    for i in range(SETTLE):
        engine._observe_latency(_FakeTimeInfo(i * 0.01, i * 0.01 + 0.008))
    assert engine.round_trip_seconds == pytest.approx(0.008, abs=1e-6)
    assert engine.round_trip_frames == 384
    assert engine.latency_settled, "a constant delta is as settled as it gets"

    engine.reset_latency_estimate()
    assert engine.round_trip_frames == 0


def test_engine_ignores_nonsense_timestamps():
    from acapella.audio.engine import AudioEngine

    engine = AudioEngine(sample_rate=48000)
    for bad in (-0.01, 0.0, 5.0):
        for _ in range(SETTLE):
            engine._observe_latency(_FakeTimeInfo(0.0, bad))
    assert engine.round_trip_frames == 0

    engine._observe_latency(object())          # no timestamp attributes at all
    assert engine.round_trip_frames == 0


def test_auto_latency_prefers_the_driver_and_manual_always_wins(tmp_path):
    studio = make_studio(tmp_path)
    settings = studio.project.settings
    settings.sample_rate = 48000
    settings.input_latency_samples = 500
    settings.output_latency_samples = 100

    # Auto, but the stream has not reported anything yet: fall back to the
    # hand-entered figure rather than pretending there is no latency at all.
    settings.latency_mode = "auto"
    assert studio.effective_latency_samples == 600
    assert "waiting" in studio.latency_summary()

    for i in range(SETTLE):
        studio.engine._observe_latency(_FakeTimeInfo(i * 0.01, i * 0.01 + 0.008))
    studio.engine.sample_rate = 48000
    assert studio.effective_latency_samples == 384
    assert "driver" in studio.latency_summary()

    settings.latency_mode = "manual"
    assert studio.effective_latency_samples == 600
    assert "loopback" in studio.latency_summary()


def test_recorded_takes_carry_the_latency_that_was_in_force(tmp_path):
    import soundfile as sf

    studio = make_studio(tmp_path)
    section = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]
    track.armed = True

    audio = sing_part(0, 0.0)
    raw = studio.session.audio_dir / "raw-latency.wav"
    sf.write(str(raw), audio, SR, subtype="FLOAT")

    result = RecordResult(
        path=raw, start_frame=0, frames=len(audio), sample_rate=SR, channels=1,
        latency_samples=960, input_name="Test",
    )
    takes = studio._takes_from_recording(result, {
        "tracks": [track.id], "section_id": section.id, "record_beat": 0.0,
        "raw_path": raw, "stamp": "20260101-000000",
    })
    assert takes[0].latency_samples == 960
    clip = next(c for c in studio.project.clips if c.take_id == takes[0].id)
    assert clip.source_start == pytest.approx(960 / SR)
