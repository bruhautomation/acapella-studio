"""Loop recording into take lanes, and flattening a comp.

* Loop on + Record: the section repeats; the capture runs straight on, and every
  pass becomes its own take placed at the section start (newest complete pass
  heard, the rest in the lanes). One undo step.
* Flatten comp: the audible pieces become one take, with their crossfades, the
  tuning settings carried over, the source takes kept. One undo step.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.audio.engine import AudioEngine, RecordResult, TransportState  # noqa: E402
from acapella.core.model import WorkStatus  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR  # noqa: E402


# ----------------------------------------------------------------------------
# The engine keeps looping while it records, only when asked
# ----------------------------------------------------------------------------
def test_the_classic_engine_loops_while_loop_recording():
    engine = AudioEngine(SR, 256)
    engine.set_loop(1000, 2000, True)
    engine.loop_record = True
    parts, nxt = engine._segments(1900, 256, TransportState.RECORDING)
    assert parts == [(0, 1900, 100), (100, 1000, 156)] and nxt == 1156
    engine.loop_record = False
    parts, nxt = engine._segments(1900, 256, TransportState.RECORDING)
    assert parts == [(0, 1900, 256)]                      # an ordinary take never wraps


# ----------------------------------------------------------------------------
# Splitting a loop take into passes
# ----------------------------------------------------------------------------
def loop_capture(tmp_path, studio, passes: float, preroll_s: float, latency: int):
    """A fake capture: count-in, then passes each filled with its own level."""
    section = studio.project.ordered_sections()[0]           # beats 0..4
    tm = studio.project.score.tempo_map
    loop_len = int(round((tm.beat_to_time(section.end_beat) - tm.beat_to_time(section.start_beat)) * SR))
    pre = int(round(preroll_s * SR))
    total = pre + int(passes * loop_len) + latency
    audio = np.zeros(total, dtype=np.float32)
    for k in range(int(np.ceil(passes))):
        lo = pre + latency + k * loop_len
        audio[lo:min(total, lo + loop_len)] = 0.1 * (k + 1)
    path = studio.session.audio_dir / "raw-loop.wav"
    sf.write(str(path), audio, SR, subtype="FLOAT")
    result = RecordResult(path=path, start_frame=0, frames=total, sample_rate=SR,
                          channels=1, latency_samples=latency)
    track = studio.project.tracks[0]
    record_beat = section.start_beat - tm.time_to_beat(preroll_s)
    context = {
        "tracks": [track.id], "section_id": section.id, "record_beat": record_beat,
        "start_beat": section.start_beat, "stamp": "test",
        "loop": (section.start_beat, section.end_beat),
    }
    return result, context, section, track, loop_len


def test_every_pass_becomes_a_take(tmp_path):
    studio = make(tmp_path)
    result, context, section, track, loop_len = loop_capture(tmp_path, studio, 3.5, 0.0, 0)
    takes = studio._takes_from_recording(result, context)
    # 3 full passes and a half pass (kept: over a quarter of the loop).
    assert [t.name.split(" (")[1] for t in takes] == ["pass 1)", "pass 2)", "pass 3)", "pass 4)"]
    clips = [c for c in studio.project.clips_on(track.id) if c.take_id in {t.id for t in takes}]
    assert all(c.start_beat == section.start_beat for c in clips)
    heard = [c for c in clips if not c.mute]
    assert len(heard) == 1 and heard[0].take_id == takes[2].id     # newest *complete* pass
    for k, take in enumerate(takes):                                 # each holds its own pass
        audio, _ = sf.read(str(studio.session.audio_dir / take.file), dtype="float32")
        assert np.median(audio) == pytest.approx(0.1 * (k + 1), abs=1e-6)
    assert track.show_takes is True
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.RECORDED


def test_a_pass_cut_short_just_after_the_wrap_is_dropped(tmp_path):
    studio = make(tmp_path)
    result, context, *_ = loop_capture(tmp_path, studio, 2.1, 0.0, 0)
    takes = studio._takes_from_recording(result, context)
    assert len(takes) == 2


def test_count_in_and_latency_are_taken_out(tmp_path):
    studio = make(tmp_path)
    latency = 480
    result, context, section, track, loop_len = loop_capture(tmp_path, studio, 2.0, 1.0, latency)
    takes = studio._takes_from_recording(result, context)
    assert len(takes) == 2
    clip = next(c for c in studio.project.clips_on(track.id) if c.take_id == takes[0].id)
    assert clip.source_start == pytest.approx(latency / SR)
    audio, _ = sf.read(str(studio.session.audio_dir / takes[1].file), dtype="float32")
    played = audio[latency:latency + loop_len]          # what the clip plays after its trim
    assert np.allclose(played, 0.2, atol=1e-6)


def test_a_loop_take_is_one_undo_step(tmp_path):
    studio = make(tmp_path)
    before = (len(studio.project.takes), len(studio.project.clips))
    result, context, *_ = loop_capture(tmp_path, studio, 3.0, 0.0, 0)
    studio._takes_from_recording(result, context)
    assert len(studio.project.takes) == before[0] + 3
    assert studio.session.undo()
    assert (len(studio.project.takes), len(studio.project.clips)) == before


def test_loop_recording_needs_a_section(tmp_path):
    from acapella.audio.engine import EngineError
    from acapella.core.studio import AudioStatus

    studio = make(tmp_path)
    studio.audio = AudioStatus(True, "test")
    studio.project.tracks[0].armed = True
    with pytest.raises(EngineError):
        studio.start_recording(None, loop=True) if not studio.project.sections else \
            studio.start_recording(type(studio.project.sections[0])(start_beat=4.0, end_beat=4.0), loop=True)


# ----------------------------------------------------------------------------
# Flattening a comp
# ----------------------------------------------------------------------------
def comped(tmp_path):
    studio = make(tmp_path)
    t = np.arange(SR * 4) / SR
    a = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    b = (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    take_a, _ = add_audio(studio, a, name="A")
    take_b, _ = add_audio(studio, b, name="B")
    track = studio.project.tracks[0]
    studio.use_take_for_section(take_a.id)
    studio.comp_take(track.id, take_b.id, 1.0, 2.0)                 # B in the middle
    track.fx.slots.clear()
    return studio, track, take_a, take_b


def test_flattening_makes_one_take_of_the_comp(tmp_path):
    from acapella.dsp.render import Renderer

    studio, track, take_a, take_b = comped(tmp_path)
    clip = next(c for c in studio.project.clips_on(track.id) if not c.mute)
    clip.correction.strength = 0.42                                  # tuning settings to carry over
    for c in studio.project.clips_on(track.id):
        c.correction.strength = 0.42
    before = Renderer(studio.session).track_dry(track)
    flat = studio.flatten_comp(track.id)
    assert flat is not None
    audible = [c for c in studio.project.clips_on(track.id) if not c.mute]
    assert [c.id for c in audible] == [flat.id]
    assert flat.correction.strength == 0.42
    after = Renderer(studio.session).track_dry(track)
    n = min(len(before), len(after))
    np.testing.assert_allclose(after[:n], before[:n], atol=1e-5)   # sounds the same
    ids = {t.id for t in studio.project.takes}
    assert take_a.id in ids and take_b.id in ids                     # still in the lanes


def test_flattening_is_one_undo_step(tmp_path):
    studio, track, *_ = comped(tmp_path)
    before = sorted(c.id for c in studio.project.clips_on(track.id) if not c.mute)
    studio.flatten_comp(track.id)
    assert studio.session.undo()
    assert sorted(c.id for c in studio.project.clips_on(track.id) if not c.mute) == before
    assert studio.session.redo()
    assert len([c for c in studio.project.clips_on(track.id) if not c.mute]) == 1


def test_comping_is_undoable(tmp_path):
    studio, track, take_a, take_b = comped(tmp_path)
    pieces = len([c for c in studio.project.clips_on(track.id) if not c.mute])
    assert pieces >= 3
    assert studio.session.undo()                                     # the comp_take
    assert len([c for c in studio.project.clips_on(track.id) if not c.mute]) < pieces
