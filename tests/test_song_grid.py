"""Where bar 1 is, and everything that hangs off it.

A MIDI file only stores ticks, so a song that starts part way through a bar --
a pickup, or an export that simply begins late -- used to put every bar line,
section edge and snap point out by that much. Ben: "the beginning of the song is
shifted like 2 beats off from the first bar... it messed up where I can draw the
sections".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mido
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.audio.click import count_in_positions  # noqa: E402
from acapella.core import sections as sections_mod  # noqa: E402
from acapella.core.timebase import TempoMap, TimeSignatureEvent  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import sing_part  # noqa: E402

TPB = 480


def midi_with_first_note_at(path: Path, beat: float, numerator: int = 4) -> Path:
    mid = mido.MidiFile(ticks_per_beat=TPB)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name="Lead", time=0))
    track.append(mido.MetaMessage(
        "time_signature", numerator=numerator, denominator=4, time=0
    ))
    clock = int(round(beat * TPB))
    track.append(mido.Message("note_on", note=67, velocity=90, time=clock))
    track.append(mido.Message("note_off", note=67, velocity=0, time=TPB))
    for _ in range(6):
        track.append(mido.Message("note_on", note=67, velocity=90, time=TPB))
        track.append(mido.Message("note_off", note=67, velocity=0, time=TPB))
    mid.tracks.append(track)
    mid.save(str(path))
    return path


# --------------------------------------------------------------------------
# The bar grid itself
# --------------------------------------------------------------------------
def test_bars_start_where_the_origin_says():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 4, 4)])
    tm.bar_origin_beat = 3.0
    assert tm.bar_to_beat(0) == pytest.approx(3.0)
    assert tm.bar_to_beat(2) == pytest.approx(11.0)
    assert tm.beat_to_bar(3.0) == (0, pytest.approx(0.0))
    assert tm.beat_to_bar(5.5) == (0, pytest.approx(2.5))
    assert tm.format_position(3.0) == "1.1.000"


def test_the_music_before_bar_one_counts_backwards():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 4, 4)])
    tm.bar_origin_beat = 3.0
    bar, offset = tm.beat_to_bar(1.0)
    assert bar == -1 and offset == pytest.approx(2.0)
    assert tm.bar_to_beat(-1) == pytest.approx(-1.0)


def test_an_origin_of_zero_behaves_exactly_as_before():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 3, 4), TimeSignatureEvent(4, 4, 4)])
    assert tm.bar_to_beat(4) == pytest.approx(12.0)
    assert tm.bar_to_beat(5) == pytest.approx(16.0)
    assert tm.beat_to_bar(13.5) == (4, pytest.approx(1.5))
    assert tm.format_position(0.0) == "1.1.000"


def test_an_old_project_opens_with_the_grid_it_had(tmp_path):
    from acapella.core.model import Project
    from acapella.util.serial import from_jsonable, to_jsonable

    data = to_jsonable(Project())
    data["score"]["tempo_map"].pop("bar_origin_beat", None)
    project = from_jsonable(Project, data)
    assert project.score.tempo_map.bar_origin_beat == 0.0


# --------------------------------------------------------------------------
# Importing
# --------------------------------------------------------------------------
def test_an_import_puts_bar_one_where_the_music_starts(tmp_path):
    imported = load_midi(midi_with_first_note_at(tmp_path / "late.mid", 3.0))
    assert imported.tempo_map.bar_origin_beat == pytest.approx(3.0)
    assert imported.tempo_map.beat_to_bar(3.0)[0] == 0


def test_a_song_starting_on_a_bar_line_is_left_alone(tmp_path):
    imported = load_midi(midi_with_first_note_at(tmp_path / "onbar.mid", 4.0))
    assert imported.tempo_map.bar_origin_beat == 0.0


def test_only_the_phase_is_taken_not_the_whole_wait(tmp_path):
    """A song whose first note is bars in still has bar 1 near the start."""
    imported = load_midi(midi_with_first_note_at(tmp_path / "far.mid", 10.5))
    assert imported.tempo_map.bar_origin_beat == pytest.approx(2.5)


# --------------------------------------------------------------------------
# Moving it by hand
# --------------------------------------------------------------------------
def test_setting_the_song_start_moves_the_music_so_nothing_is_before_bar_one(tmp_path):
    """Bar 1 is beat 0, always: saying the first strong beat is at beat 2 moves the whole song two beats
    later, so that beat starts bar 2 and the two beats before it end a whole bar 1."""
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    where = clip.start_beat
    notes = [(n.start_beat, n.pitch) for p in studio.project.score.parts for n in p.notes]
    depth = len(studio.session._undo)

    assert studio.set_bar_origin(2.0)
    tm = studio.project.score.tempo_map
    assert tm.bar_origin_beat == 0.0 and tm.bar_to_beat(0) == 0.0
    assert clip.start_beat == pytest.approx(where + 2.0), "the recording moved with the song"
    assert [(n.start_beat, n.pitch)
            for p in studio.project.score.parts for n in p.notes] == [(b + 2.0, p) for b, p in notes]
    assert len(studio.session._undo) == depth + 1
    assert not studio.set_bar_origin(4.0), "a bar line already: nothing moves"
    assert studio.undo()
    assert studio.project.clip_by_id(clip.id).start_beat == pytest.approx(where)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def test_sections_snap_to_the_moved_bar_lines():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 4, 4)])
    tm.bar_origin_beat = 3.0
    assert sections_mod.snap_beat(tm, 3.4) == pytest.approx(3.0)
    assert sections_mod.snap_beat(tm, 6.0) == pytest.approx(7.0)


def test_sections_can_snap_to_a_beat_not_just_a_bar():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 4, 4)])
    assert sections_mod.snap_beat(tm, 10.4, division=4) == pytest.approx(10.0)
    assert sections_mod.snap_beat(tm, 10.6, division=4) == pytest.approx(11.0)
    assert sections_mod.snap_beat(tm, 10.3, division=16) == pytest.approx(10.25)


def test_a_section_can_be_shorter_than_a_bar(tmp_path):
    studio = make(tmp_path)
    verse = studio.project.ordered_sections()[0]
    assert studio.move_section_boundary(verse.id, "end", 1.5, snap=True, division=8)
    assert verse.end_beat == pytest.approx(1.5)


# --------------------------------------------------------------------------
# The count-in
# --------------------------------------------------------------------------
def test_the_count_in_clicks_the_beats_before_an_off_bar_section():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 4, 4)])
    tm.bar_origin_beat = 3.0
    sr = 48000
    positions, accents, total = count_in_positions(tm, 7.0, bars=2, sample_rate=sr)

    assert positions.size == 8, "two bars of four"
    assert np.all(positions < 0)
    spacing = np.diff(positions)
    assert np.allclose(spacing, spacing[0], rtol=1e-6), "evenly spaced"
    one_beat = tm.beat_to_time(1.0) - tm.beat_to_time(0.0)
    assert positions[-1] / sr == pytest.approx(-one_beat, rel=1e-6)
    assert total == pytest.approx(-positions[0])
    assert accents[0] and accents[4], "one accent per bar"


def test_the_count_in_covers_exactly_the_pre_roll():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 6, 8)])
    sr = 48000
    positions, _accents, total = count_in_positions(tm, 6.0, bars=1, sample_rate=sr)
    assert positions.size == 6, "six eighths, not three quarters"
    assert total / sr == pytest.approx(tm.beat_to_time(3.0), rel=1e-6)


# --------------------------------------------------------------------------
# Song or loop
# --------------------------------------------------------------------------
def test_the_play_mode_arms_the_loop(tmp_path):
    studio = make(tmp_path)
    section = studio.project.ordered_sections()[0]
    studio.engine.set_loop(
        studio.beat_to_frame(section.start_beat),
        studio.beat_to_frame(section.end_beat), False,
    )
    studio.set_play_mode("loop")
    assert studio.project.settings.play_mode == "loop"
    assert studio.engine.loop_enabled
    studio.set_play_mode("song")
    assert not studio.engine.loop_enabled
    assert studio.project.settings.play_mode == "song"
