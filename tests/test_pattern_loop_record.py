"""Recording an instrument straight into a looping pattern.

Loop on, an instrument track armed, Record: the section repeats and the keyboard
goes into a melodic pattern one loop long, pass after pass. These drive it with a
simulated MIDI stream -- note-ons and -offs stamped in seconds since the transport
started -- at 120 bpm (half a second a beat) with a two-bar count-in, so the loop
(beats 0..8) starts 4 s in and each pass lasts 4 s.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import loop_record as lr  # noqa: E402
from acapella.core.timebase import TempoMap  # noqa: E402

COUNT_IN = 4.0      # seconds: two bars at 120
PASS = 4.0          # seconds: a two-bar loop


def at(pass_index: int, beat: float) -> float:
    """Seconds since the transport started for a beat of a given pass."""
    return COUNT_IN + pass_index * PASS + beat * 0.5


def recorder() -> lr.PatternLoopRecorder:
    return lr.PatternLoopRecorder(TempoMap(), lr.LoopTarget(0.0, 8.0, -8.0))


def play(rec, pass_index, beat_on, beat_off, pitch, vel=100, pass_off=None):
    rec.note_on(at(pass_index, beat_on), pitch, vel)
    rec.note_off(at(pass_index if pass_off is None else pass_off, beat_off), pitch)


def pitches(notes):
    return [(round(s, 3), round(e, 3), p) for s, e, p, _v in notes]


# --------------------------------------------------------------------------
# Passes, replace and overdub
# --------------------------------------------------------------------------
def first_pass(rec):
    play(rec, 0, 0.0, 1.0, 60)      # C
    play(rec, 0, 2.0, 3.0, 64)      # E
    play(rec, 0, 4.0, 5.0, 67)      # G


def test_one_pass_lands_where_it_was_played():
    rec = recorder()
    first_pass(rec)
    notes = lr.fold([], rec)
    assert pitches(notes) == [(0.0, 1.0, 60), (2.0, 3.0, 64), (4.0, 5.0, 67)]


def test_a_second_pass_replaces_only_what_it_plays_over():
    rec = recorder()
    first_pass(rec)
    play(rec, 1, 2.0, 3.0, 62)      # D instead of E, in pass 2
    notes = lr.fold([], rec)
    assert pitches(notes) == [(0.0, 1.0, 60), (2.0, 3.0, 62), (4.0, 5.0, 67)]


def test_overdub_merges_instead():
    rec = recorder()
    first_pass(rec)
    play(rec, 1, 2.0, 3.0, 62)
    notes = lr.fold([], rec, overdub=True)
    assert pitches(notes) == [(0.0, 1.0, 60), (2.0, 3.0, 62), (2.0, 3.0, 64), (4.0, 5.0, 67)]


def test_a_silent_pass_changes_nothing():
    """Listening through a pass must not wipe the loop."""
    rec = recorder()
    first_pass(rec)
    # pass 2 and 3: nothing played
    assert pitches(lr.fold([], rec)) == [(0.0, 1.0, 60), (2.0, 3.0, 64), (4.0, 5.0, 67)]


def test_three_passes_apply_in_order():
    rec = recorder()
    first_pass(rec)
    play(rec, 1, 4.0, 6.0, 69)      # pass 2: A over the G (4..6)
    play(rec, 2, 4.5, 5.0, 71)      # pass 3: B over 4.5..5 -- the A started before, cut there
    notes = lr.fold([], rec)
    assert pitches(notes) == [(0.0, 1.0, 60), (2.0, 3.0, 64), (4.0, 4.5, 69), (4.5, 5.0, 71)]


def test_replace_works_on_notes_already_in_the_pattern():
    existing = [(0.0, 8.0, 48, 90), (2.0, 3.0, 64, 90)]       # a held bass note and an E
    rec = recorder()
    play(rec, 0, 2.0, 2.5, 65)
    notes = lr.fold(existing, rec)
    # The bass started before the range and is cut where the range starts; E is gone.
    assert pitches(notes) == [(0.0, 2.0, 48), (2.0, 2.5, 65)]


# --------------------------------------------------------------------------
# The loop point
# --------------------------------------------------------------------------
def test_a_note_played_just_before_the_loop_comes_round_is_the_downbeat():
    rec = recorder()
    play(rec, 0, 7.95, 8.5 - 8.0, 60, pass_off=1)          # pressed 0.05 beat early
    passes = rec.passes()
    assert len(passes) == 1
    (start, end, pitch, _v), = passes[0]
    assert start == pytest.approx(0.0) and end == pytest.approx(0.5) and pitch == 60
    assert rec.played[0].pass_index(8.0) == 1


def test_a_note_held_across_the_loop_point_stops_at_the_loop_end():
    rec = recorder()
    play(rec, 0, 7.0, 1.0, 72, pass_off=1)                  # held 1 beat into pass 2
    notes = lr.fold([], rec)
    assert pitches(notes) == [(7.0, 8.0, 72)]
    # And it does not count as pass 2's playing: pass 2's downbeat is left alone.
    rec2 = recorder()
    play(rec2, 0, 0.0, 1.0, 60)
    play(rec2, 0, 7.0, 1.0, 72, pass_off=1)
    assert pitches(lr.fold([], rec2)) == [(0.0, 1.0, 60), (7.0, 8.0, 72)]


def test_the_count_in_is_not_recorded():
    rec = recorder()
    play(rec, 0, -4.0, -3.0, 60)                           # in the count-in
    play(rec, 0, 1.0, 2.0, 62)
    assert pitches(lr.fold([], rec)) == [(1.0, 2.0, 62)]


def test_input_quantize_snaps_starts_and_keeps_lengths():
    rec = recorder()
    play(rec, 0, 1.03, 1.53, 60)
    play(rec, 0, 7.97, 8.2 - 8.0, 62, pass_off=1)          # early downbeat, snapped to 0
    notes = lr.fold([], rec, quantize=16)
    assert pitches(notes) == [(0.0, 0.23, 62), (1.0, 1.5, 60)]


def test_a_tempo_change_inside_the_loop_is_followed():
    from acapella.core.timebase import TempoEvent

    tm = TempoMap(events=[TempoEvent(0.0, 120.0), TempoEvent(4.0, 60.0)])
    rec = lr.PatternLoopRecorder(tm, lr.LoopTarget(0.0, 8.0, 0.0))
    # Beats 0..4 take 2 s, 4..8 take 4 s: a pass is 6 s. Beat 6 is 2 + 2 = 4 s in.
    rec.note_on(4.0, 60, 100)
    rec.note_off(5.0, 60)
    rec.note_on(6.0 + 4.0, 62, 100)                          # beat 6, second pass
    rec.note_off(6.0 + 5.0, 62)
    notes = lr.fold([], rec)
    assert pitches(notes) == [(6.0, 7.0, 62)]


def test_the_banner_says_what_will_happen():
    text = lr.describe("Bass", 2, overdub=False)
    assert text == "Recording into pattern 'Bass', 2 bars, replacing notes; each pass loops"
    assert "overdub" in lr.describe("Bass", 1, overdub=True)


# --------------------------------------------------------------------------
# Through the Studio
# --------------------------------------------------------------------------
@pytest.fixture
def looping(tmp_path, monkeypatch):
    from acapella.core.studio import Studio
    from tests.test_studio import make_studio

    monkeypatch.setattr(Studio, "realtime", property(lambda self: True))
    studio = make_studio(tmp_path)
    keys = studio.add_instrument_track("Keys")
    for track in studio.project.tracks:
        track.armed = track.id == keys.id
    studio.audio.ready = True
    studio.set_play_mode("loop")
    settings = studio.project.settings
    settings.count_in_bars = 2
    tm = studio.project.score.tempo_map
    section = studio.project.ordered_sections()[0]
    # A two-bar loop at the song's start, whatever the fixture's sections are.
    section.end_beat = section.start_beat + 2 * tm.beats_per_bar(0)
    yield studio, keys, section
    studio._recording_context = None
    studio._pattern_take = None
    studio.engine.close()


def feed(studio, events):
    """Simulated keyboard: (seconds since the transport started, type, note, velocity)."""
    for sec, kind, note, vel in events:
        studio._on_midi({"event": "midi", "type": kind, "note": note, "velocity": vel, "channel": 1})
        # It arrived ``sec`` after the transport started: put that arrival time in
        # place of the wall-clock one the test could not wait for.
        take = studio._pattern_take
        take["events"][-1] = (sec, take["events"][-1][1])


def secs(studio, section, pass_index, beat):
    tm = studio.project.score.tempo_map
    ctx = studio._recording_context
    t0 = tm.beat_to_time(ctx["record_beat"])
    loop = tm.beat_to_time(section.end_beat) - tm.beat_to_time(section.start_beat)
    return tm.beat_to_time(section.start_beat + beat) - t0 + pass_index * loop


def test_the_plan_and_banner_appear_with_loop_on_and_an_instrument_armed(looping):
    studio, keys, section = looping
    plan = studio.pattern_record_plan(section)
    assert plan is not None and plan["new"] and plan["bars"] == 2
    assert plan["text"].startswith("Recording into a new pattern 'Keys loop 1', 2 bars, replacing notes")
    studio.set_play_mode("song")
    assert studio.pattern_record_plan(section) is None


def test_recording_through_the_studio_makes_one_undo_step(looping):
    studio, keys, section = looping
    patterns_before = len(studio.project.patterns)
    clips_before = len(studio.project.pattern_clips)

    studio.start_recording(section, loop=True)
    assert studio.recording and studio._recording_context.get("pattern")
    assert studio.engine.loop_enabled
    feed(studio, [
        (secs(studio, section, 0, 0.0), "note_on", 60, 100),
        (secs(studio, section, 0, 1.0), "note_off", 60, 0),
        (secs(studio, section, 0, 2.0), "note_on", 64, 100),
        (secs(studio, section, 0, 3.0), "note_off", 64, 0),
        (secs(studio, section, 1, 2.0), "note_on", 62, 90),   # pass 2 replaces the E
        (secs(studio, section, 1, 3.0), "note_off", 62, 0),
    ])
    studio.finish_recording()
    assert not studio.recording

    pattern = studio.project.patterns[-1]
    assert len(studio.project.patterns) == patterns_before + 1
    assert pattern.kind == "notes" and pattern.bars == 2
    assert [(n.start_beat, n.end_beat, n.pitch) for n in pattern.notes] == [
        (pytest.approx(0.0), pytest.approx(1.0), 60), (pytest.approx(2.0), pytest.approx(3.0), 62)]
    placed = [c for c in studio.project.pattern_clips if c.pattern_id == pattern.id]
    assert len(placed) == 1 and placed[0].track_id == keys.id
    assert studio.record_pattern_id == pattern.id

    studio.undo()
    assert len(studio.project.patterns) == patterns_before
    assert len(studio.project.pattern_clips) == clips_before


def test_recording_again_into_the_chosen_pattern_with_overdub(looping):
    studio, keys, section = looping
    studio.start_recording(section, loop=True)
    feed(studio, [(secs(studio, section, 0, 0.0), "note_on", 60, 100),
                  (secs(studio, section, 0, 1.0), "note_off", 60, 0)])
    studio.finish_recording()
    pattern = studio.project.patterns[-1]
    studio.set_session_setting("record_mode", "overdub")
    plan = studio.pattern_record_plan(section)
    assert not plan["new"] and plan["pattern_id"] == pattern.id and "overdub" in plan["text"]

    studio.start_recording(section, loop=True)
    feed(studio, [(secs(studio, section, 0, 0.0), "note_on", 67, 100),
                  (secs(studio, section, 0, 1.0), "note_off", 67, 0)])
    studio.finish_recording()
    assert sorted(n.pitch for n in pattern.notes) == [60, 67]
    assert sum(1 for c in studio.project.pattern_clips if c.pattern_id == pattern.id) == 1


def test_assign_to_track_places_the_pattern_over_the_section(looping):
    studio, keys, section = looping
    pattern = studio.create_note_pattern("Riff", bars=1)
    other = studio.add_instrument_track("Bass")
    clip = studio.assign_pattern_to_track(pattern.id, other.id)
    assert clip is not None and clip.track_id == other.id
    assert clip.start_beat == pytest.approx(section.start_beat)
    assert clip.length_beats == pytest.approx(section.end_beat - section.start_beat)


def test_vocal_tracks_armed_too_are_refused(looping):
    from acapella.audio.engine import EngineError

    studio, keys, section = looping
    studio.project.tracks[0].armed = True
    with pytest.raises(EngineError, match="instrument tracks only"):
        studio.start_recording(section, loop=True)


# --------------------------------------------------------------------------
# The server's exact stamp: "song_sec" wraps at the loop, arrival time does not
# --------------------------------------------------------------------------
def test_wrapped_server_stamps_are_put_in_the_right_pass():
    rec = recorder()
    # Song seconds: the loop (beats 0..8) is 0..4 s; the count-in is -4..0 s,
    # and the transport started at -4 s. Arrival times jitter by up to 33 ms.
    for exact_song, rough in ((1.0, 4.0 + 1.0 + 0.031),        # pass 1, 1 s in
                              (1.0, 4.0 + 4.0 + 1.0 - 0.029),  # pass 2: same song time
                              (3.999, 4.0 + 8.0 + 3.999 + 0.03),  # end of pass 3
                              (-2.0, 2.0 + 0.02)):             # count-in: not wrapped
        exact = rec.unwrap_song_seconds(exact_song, rough)
        assert exact == pytest.approx(rough, abs=0.04)
        assert abs(exact - rough) > 0.0 or exact_song < 0     # it used the exact one


def test_server_stamps_through_the_studio(looping):
    studio, keys, section = looping
    tm = studio.project.score.tempo_map
    studio.start_recording(section, loop=True)
    loop0 = tm.beat_to_time(section.start_beat)
    t0 = tm.beat_to_time(studio._recording_context["record_beat"])
    take = studio._pattern_take
    # Pass 1: C at beat 1; pass 2: D at beat 1 replaces it. Arrival times are
    # 30 ms late; the server's song positions are exact and wrap.
    for pass_index, pitch in ((0, 60), (1, 62)):
        loop = tm.beat_to_time(section.end_beat) - loop0
        for beat, kind in ((1.0, "note_on"), (1.5, "note_off")):
            song = tm.beat_to_time(section.start_beat + beat)
            arrival = song - t0 + pass_index * loop + 0.03
            take["events"].append((arrival, {"type": kind, "note": pitch, "velocity": 100,
                                             "song_sec": song}))
    studio.finish_recording()
    pattern = studio.project.patterns[-1]
    assert [(round(n.start_beat, 6), round(n.end_beat, 6), n.pitch) for n in pattern.notes] == [
        (1.0, 1.5, 62)]
