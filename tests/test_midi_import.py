from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.model import PartRole  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.timebase import TempoMap, TempoEvent, TimeSignatureEvent  # noqa: E402
from acapella.midi.build import apply_import  # noqa: E402
from acapella.midi.importer import load_midi  # noqa: E402
from acapella.midi.parts import plan_for, split_voices, guess_role  # noqa: E402
from tests.midi_fixtures import CHORDS, satb_multitrack, satb_single_track  # noqa: E402


# -- timebase ---------------------------------------------------------------
def test_tempo_map_roundtrip():
    tm = TempoMap(events=[TempoEvent(0, 120), TempoEvent(8, 60)])
    assert tm.beat_to_time(0) == pytest.approx(0.0)
    assert tm.beat_to_time(8) == pytest.approx(4.0)       # 8 beats @120bpm
    assert tm.beat_to_time(12) == pytest.approx(8.0)      # +4 beats @60bpm
    assert tm.time_to_beat(8.0) == pytest.approx(12.0)
    assert tm.bpm_at(9) == 60


def test_bars_follow_time_signature():
    tm = TempoMap(signatures=[TimeSignatureEvent(0, 3, 4), TimeSignatureEvent(4, 4, 4)])
    assert tm.bar_to_beat(4) == pytest.approx(12.0)       # four 3/4 bars
    assert tm.bar_to_beat(5) == pytest.approx(16.0)       # then a 4/4 bar
    assert tm.format_position(0.0) == "1.1.000"
    assert tm.beat_to_bar(13.5) == (4, pytest.approx(1.5))


# -- import -----------------------------------------------------------------
def test_multitrack_import_makes_four_named_parts(tmp_path):
    imported = load_midi(satb_multitrack(tmp_path / "satb.mid"))
    session = Session.new()
    project = apply_import(session, imported)

    names = [p.name for p in project.score.parts]
    assert names == ["Soprano", "Alto", "Tenor", "Bass"]
    roles = [p.role for p in project.score.parts]
    assert roles == [PartRole.SOPRANO, PartRole.ALTO, PartRole.TENOR, PartRole.BASS]
    assert len(project.tracks) == 4
    assert all(t.part_id for t in project.tracks)

    soprano = project.score.parts[0]
    assert [n.pitch for n in soprano.notes] == [c[0] for c in CHORDS]
    assert project.score.tempo_map.bpm_at(0) == pytest.approx(96.0)


def test_markers_become_sections(tmp_path):
    imported = load_midi(satb_multitrack(tmp_path / "satb.mid"))
    session = Session.new()
    project = apply_import(session, imported)
    assert [s.name for s in project.ordered_sections()] == ["Verse", "Chorus"]
    assert project.sections[0].start_beat == 0
    assert project.sections[0].end_beat == pytest.approx(4.0)


def test_single_track_is_split_into_voices(tmp_path):
    imported = load_midi(satb_single_track(tmp_path / "choir.mid"))
    plans = plan_for(imported)
    assert plans[0].voice_count == 4

    session = Session.new()
    project = apply_import(session, imported, plans)
    assert len(project.score.parts) == 4
    for voice, part in enumerate(project.score.parts):
        assert [n.pitch for n in part.notes] == [c[voice] for c in CHORDS], part.name


def test_split_voices_keeps_lines_through_thin_chords():
    from acapella.core.model import Note

    notes = [
        Note(0, 1, 72), Note(0, 1, 64), Note(0, 1, 48),
        Note(1, 2, 71), Note(1, 2, 47),          # inner voice rests
        Note(2, 3, 72), Note(2, 3, 64), Note(2, 3, 48),
    ]
    voices = split_voices(notes, 3)
    assert [n.pitch for n in voices[0]] == [72, 71, 72]
    assert [n.pitch for n in voices[2]] == [48, 47, 48]
    assert [n.pitch for n in voices[1]] == [64, 64]


def test_role_guess_falls_back_to_range():
    assert guess_role("Vox 1", (60, 79)) == PartRole.SOPRANO
    assert guess_role("Vox 4", (41, 60)) == PartRole.BASS
    assert guess_role("Bass Gtr", (40, 60)) == PartRole.BASS


# -- persistence ------------------------------------------------------------
def test_project_saves_and_reopens(tmp_path):
    imported = load_midi(satb_multitrack(tmp_path / "satb.mid"))
    session = Session.new("Test Song")
    apply_import(session, imported)
    session.project.set_status(
        session.project.sections[0].id, session.project.tracks[0].id,
        __import__("acapella.core.model", fromlist=["WorkStatus"]).WorkStatus.RECORDED,
    )
    folder = session.save(tmp_path / "Test Song")

    reopened = Session.open(folder.parent)
    assert reopened.project.name == "Test Song"
    assert [p.name for p in reopened.project.score.parts] == ["Soprano", "Alto", "Tenor", "Bass"]
    assert reopened.project.score.tempo_map.bpm_at(0) == pytest.approx(96.0)
    cell = reopened.project.status_of(
        reopened.project.sections[0].id, reopened.project.tracks[0].id
    )
    assert cell.status.value == "recorded"


def test_undo_restores_previous_state(tmp_path):
    imported = load_midi(satb_multitrack(tmp_path / "satb.mid"))
    session = Session.new()
    apply_import(session, imported)
    assert len(session.project.tracks) == 4

    session.begin("rename")
    session.project.tracks[0].name = "Descant"
    session.commit()
    assert session.project.tracks[0].name == "Descant"

    assert session.undo()
    assert session.project.tracks[0].name == "Soprano"
    assert session.redo()
    assert session.project.tracks[0].name == "Descant"


def test_unknown_keys_in_saved_file_are_ignored(tmp_path):
    import json

    session = Session.new("Forward Compat")
    folder = session.save(tmp_path / "fc")
    data = json.loads(folder.read_text(encoding="utf-8"))
    data["a_field_from_the_future"] = 42
    data["tracks"] = [{"id": "trk_x", "name": "T", "unknown": True}]
    folder.write_text(json.dumps(data), encoding="utf-8")

    reopened = Session.open(folder.parent)
    assert reopened.project.tracks[0].name == "T"


# -- naming split voices ----------------------------------------------------
def test_split_voices_are_named_top_down_without_repeats(tmp_path):
    """A chord track must come out SATB, not "Soprano, Soprano 2, Alto...".

    Guessing each voice on its own range gives neighbouring voices the same
    name, which is what produced parts called "Alto 2" and "Baritone 2".
    """
    imported = load_midi(satb_single_track(tmp_path / "choir.mid"))
    session = Session.new()
    project = apply_import(session, imported, plan_for(imported))

    assert [p.role for p in project.score.parts] == [
        PartRole.SOPRANO, PartRole.ALTO, PartRole.TENOR, PartRole.BASS
    ]
    assert [p.name for p in project.score.parts] == [
        "Choir - Soprano", "Choir - Alto", "Choir - Tenor", "Choir - Bass"
    ]


def test_voice_names_are_always_strictly_descending():
    from acapella.midi.parts import roles_for_split, _VOICE_LADDER

    # Two voices that both look like altos on their own.
    roles = roles_for_split([(60, 70), (58, 68)])
    assert len(set(roles)) == 2
    assert _VOICE_LADDER.index(roles[0]) < _VOICE_LADDER.index(roles[1])


def test_a_low_pair_is_not_called_soprano_and_alto():
    from acapella.midi.parts import roles_for_split

    roles = roles_for_split([(48, 60), (36, 50)])
    assert roles[0] in (PartRole.TENOR, PartRole.BARITONE)
    assert roles[1] in (PartRole.BARITONE, PartRole.BASS)


def test_more_voices_than_names_still_works():
    from acapella.midi.parts import roles_for_split

    roles = roles_for_split([(72, 79), (67, 74), (60, 67), (55, 62), (48, 55), (40, 48)])
    assert len(roles) == 6
    assert roles[-1] is PartRole.OTHER
    assert len(set(roles[:5])) == 5


def test_a_single_voice_is_named_from_its_range():
    from acapella.midi.parts import roles_for_split

    assert roles_for_split([(41, 60)]) == [PartRole.BASS]
