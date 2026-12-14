"""Melodic patterns: FL-style patterns of notes, painted on instrument parts."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from acapella.core.model import Pattern, Project  # noqa: E402
from acapella.dsp.patterns import note_positions  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def _riff(studio, bars=1):
    pat = studio.create_note_pattern("Riff", bars=bars)
    studio.add_score_notes(pat.id, [(0, 1, 60, 100), (1, 2, 64, 90), (2, 3, 67, 80), (3, 4, 72, 70)])
    return studio.project.pattern_by_id(pat.id)


def test_older_songs_open_with_drum_patterns():
    project = Project()
    project.patterns.append(Pattern(name="Beat"))
    data = to_jsonable(project)
    for p in data["patterns"]:
        p.pop("kind", None)
        p.pop("notes", None)
    back = from_jsonable(Project, json.loads(json.dumps(data)))
    assert back.patterns[0].kind == "drums" and back.patterns[0].notes == []


def test_a_placement_loops_and_cuts_the_pattern(tmp_path):
    studio = make(tmp_path)
    pat = _riff(studio)
    played = note_positions(pat, 10.0)               # 2.5 passes of a 4-beat riff
    assert [p for _a, _b, p, _v in played] == [60, 64, 67, 72, 60, 64, 67, 72, 60, 64]
    assert played[-1][1] == 10.0                     # the last note cut at the block's end
    assert note_positions(pat, 0.0) == []


def test_an_instrument_part_plays_its_painted_patterns(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys", preset="organ")
    pat = _riff(studio)
    assert studio.renderer.track_dry(studio.project.track_by_id(track.id)) is None
    studio.paint_pattern(track.id, pat.id, 4.0, 8.0)
    track = studio.project.track_by_id(track.id)
    notes = studio.renderer.instrument_notes(track)
    assert [(n.start_beat, n.pitch, n.velocity) for n in notes][:4] == [
        (4.0, 60, 100), (5.0, 64, 90), (6.0, 67, 80), (7.0, 72, 70)]
    assert len(notes) == 8
    dry = studio.renderer.track_dry(track)
    sr = studio.renderer.sample_rate
    tm = studio.project.score.tempo_map
    assert np.max(np.abs(dry[: int(tm.beat_to_time(3.9) * sr)])) == 0.0          # silent before it
    assert np.max(np.abs(dry[int(tm.beat_to_time(4.1) * sr):])) > 0.01


def test_editing_the_pattern_changes_every_copy_and_is_one_undo_step(tmp_path):
    studio = make(tmp_path)
    track = studio.add_instrument_track("Keys")
    pat = _riff(studio)
    studio.paint_pattern(track.id, pat.id, 0.0, 4.0)
    studio.paint_pattern(track.id, pat.id, 8.0, 4.0)
    track = studio.project.track_by_id(track.id)
    key = studio.renderer.dry_key(track)
    studio.move_score_notes(pat.id, [studio.project.pattern_by_id(pat.id).notes[0].id], 0.0, 2)
    track = studio.project.track_by_id(track.id)
    assert studio.renderer.dry_key(track) != key
    pitches = [n.pitch for n in studio.renderer.instrument_notes(track)]
    assert pitches.count(62) == 2 and 60 not in pitches          # both copies changed
    assert studio.session.undo()
    track = studio.project.track_by_id(track.id)
    assert [n.pitch for n in studio.renderer.instrument_notes(track)].count(60) == 2


def test_clone_and_length(tmp_path):
    studio = make(tmp_path)
    pat = _riff(studio)
    twin = studio.clone_pattern(pat.id)
    assert twin.kind == "notes" and twin.name == "Riff copy" and len(twin.notes) == 4
    studio.add_score_notes(twin.id, [(0.5, 1.0, 50)])
    assert len(studio.project.pattern_by_id(pat.id).notes) == 4               # the original untouched
    assert studio.set_pattern_bars(pat.id, 2)
    assert studio.project.pattern_by_id(pat.id).length_beats == 8.0
    assert not studio.set_pattern_bars(pat.id, 2)


def test_the_brush_paints_melodies_on_instrument_lanes_only(tmp_path):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication

    from acapella.ui.arrangement import ArrangementView

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    keys = studio.add_instrument_track("Keys")
    pat = _riff(studio)
    view = ArrangementView(studio)
    view.resize(1200, 600)
    view.refresh()
    view.pattern_bar.select(pat.id)
    assert view.lanes.brush_pattern == pat.id
    lanes = view.lanes
    y, h = lanes.lane_of(keys.id)
    assert lanes._press_pattern_lane(studio.project.track_by_id(keys.id),
                                     QPoint(lanes.x_of(8.0) + 2, y + h // 2), 8.0, False, False)
    assert [c.pattern_id for c in studio.project.pattern_clips_on(keys.id)] == [pat.id]
    voice = studio.project.tracks[0]
    y, h = lanes.lane_of(voice.id)
    assert not lanes._press_pattern_lane(voice, QPoint(lanes.x_of(8.0) + 2, y + h // 2), 8.0, False, False)
    assert studio.project.pattern_clips_on(voice.id) == []


def test_the_piano_roll_edits_a_pattern(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui.notes import NoteEditor

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    pat = _riff(studio, bars=2)
    editor = NoteEditor(studio)
    editor.show_pattern(pat.id)
    assert editor.canvas.pattern is not None and editor.canvas.part is editor.canvas.pattern
    assert editor.pattern_bars.isVisibleTo(editor) and editor.pattern_bars.value() == 2
    assert editor.canvas.song_beats() == 8.0
    added = studio.add_score_note(pat.id, 4.0, 5.0, 55)
    assert added is not None and any(n.pitch == 55 for n in studio.project.pattern_by_id(pat.id).notes)
    editor.pattern_bars.setValue(3)
    assert studio.project.pattern_by_id(pat.id).bars == 3
