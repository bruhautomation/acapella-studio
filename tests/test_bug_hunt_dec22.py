"""Bugs found in the Dec 22 hunt: random edits against the whole command set, and the app's own logs."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from acapella.core.model import Section  # noqa: E402
from tests.test_clip_edit import add_audio, make, tone  # noqa: E402
from tests.test_note_tools import qt_app  # noqa: E402,F401
from tests.test_render import SR  # noqa: E402


def test_deleting_a_part_keeps_the_take_a_copy_on_another_part_plays(tmp_path):
    studio = make(tmp_path)
    first, second = studio.project.tracks[:2]
    clip = add_audio(studio, tone(60, 1.0), track_index=0)
    clip = studio.project.clips[-1] if not hasattr(clip, "take_id") else clip
    studio.duplicate_clips([clip.id], at_beat=4.0, to_track_id=second.id)
    assert studio.delete_track(first.id)
    copy = studio.project.clips_on(second.id)[0]
    take = studio.project.take_by_id(copy.take_id)
    assert take is not None and take.track_id == second.id
    assert np.abs(studio.renderer.clip_source(copy)).max() > 0.01
    studio.undo()
    assert studio.project.take_by_id(copy.take_id).track_id == first.id


def test_aligning_to_silence_says_nothing_to_do_instead_of_failing(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, tone(60, 1.0), track_index=0)
    add_audio(studio, np.zeros(SR, np.float32), track_index=1)
    sung, silent = studio.project.clips[-2:]
    assert studio.align_clips([sung.id], silent.id) == 0
    assert studio.align_clips([silent.id], sung.id) == 0


def test_warp_markers_on_a_clip_with_no_sounds_change_nothing(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, np.zeros(SR, np.float32), track_index=0)
    clip = studio.project.clips[-1]
    clip.follow_tempo = False
    before = studio.session.snapshot()
    assert studio.auto_warp_markers(clip.id) == 0
    assert studio.session.snapshot() == before


def test_moving_bar_one_past_a_section_drops_it_instead_of_overlapping(tmp_path):
    studio = make(tmp_path)
    project = studio.project
    for part in project.score.parts:
        part.notes = [n for n in part.notes if n.start_beat >= 4.0]
    project.sections = [Section(name="Count", start_beat=0.0, end_beat=2.0),
                        Section(name="Verse", start_beat=2.0, end_beat=16.0)]
    studio.set_bar_one(2.0)
    assert [(s.name, s.start_beat, s.end_beat) for s in project.sections] == [("Verse", 0.0, 14.0)]
    studio.undo()
    assert [s.name for s in studio.project.sections] == ["Count", "Verse"]


def test_an_unknown_quantize_mode_leaves_no_open_edit(tmp_path):
    studio = make(tmp_path)
    add_audio(studio, tone(60, 1.0), track_index=0)
    try:
        studio.quantize_clips([studio.project.clips[-1].id], mode="nonsense")
    except ValueError:
        pass
    assert not studio.session._pending


def test_a_failed_autosave_is_tried_again_and_said_once(tmp_path, monkeypatch):
    studio = make(tmp_path)
    if studio.session.folder is None:
        studio.save_project(tmp_path / "song")
    studio.set_key(2, "major")
    real, calls = studio.session.save, []

    def busy(*args, **kwargs):
        calls.append(1)
        raise PermissionError("in use")

    monkeypatch.setattr(studio.session, "save", busy)
    studio.take_messages()
    assert studio.autosave_if_due(force=True) is False
    assert studio._autosave_due is not None and studio._autosave_due > time.monotonic()
    assert studio.autosave_if_due(force=True) is False
    assert len(calls) == 2
    assert studio.take_messages() == ["autosave failed: in use"]
    monkeypatch.setattr(studio.session, "save", real)
    assert studio.autosave_if_due(force=True) is True


def test_opening_another_song_forgets_the_last_take(tmp_path):
    studio = make(tmp_path)
    studio.last_take = {"take_ids": ["take_x"]}
    studio.new_project("Another")
    assert studio.last_take is None


def test_cowriter_play_follows_an_edit_made_after_the_ideas(qt_app, tmp_path):  # noqa: F811
    from acapella.ui.notes import NoteEditor
    from tests.test_cowriter import _song, _with_cowriter

    studio = _song(tmp_path)
    soprano = next(p for p in studio.project.score.parts if p.notes and p.role.value != "bass")
    own = next(t for t in studio.project.tracks if t.part_id == soprano.id)
    notes = NoteEditor(studio)
    notes.show_track(own.id)
    notes.canvas.selected = {n.id for n in soprano.notes[:6]}
    panel = _with_cowriter(studio, notes)
    notes.open_cowriter("harmonize")
    s = panel.current()
    studio.engine.realtime = True
    before, _ = panel._audio_for(s)
    for track in studio.project.tracks:
        if track.id != own.id:
            track.mute = True
    studio.request_render("mute")
    after, _ = panel._audio_for(s)
    assert len(before) != len(after) or not np.allclose(before, after), "Play still sounds the muted parts"
    panel.discard()


def test_recording_again_closes_the_last_takes_card(qt_app, tmp_path):  # noqa: F811
    from types import SimpleNamespace

    from acapella.ui.main_window import MainWindow

    hidden = []
    window = SimpleNamespace(studio=SimpleNamespace(recording=True),
                             take_toast=SimpleNamespace(hide=lambda: hidden.append(1)),
                             arrangement=SimpleNamespace(_place_range_bar=lambda: None))
    MainWindow._on_studio_event(window, "transport")
    assert hidden == [1]
