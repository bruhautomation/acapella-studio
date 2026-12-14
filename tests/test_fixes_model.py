"""Regression tests for the model, persistence and history fixes (2026-09-23).

Each test is a reviewer's reproduction turned into an assertion: it failed
before the fix it names. The history tests count *serialisations* rather than
timing anything, because the defect was a cost -- two whole-project JSON dumps
per slider notch -- and a wall-clock budget on a test-sized project would
measure nothing.
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import clip_edit, score_edit, sections  # noqa: E402
from acapella.core import session as session_mod  # noqa: E402
from acapella.core.model import (FxChain, FxSlot, Note, Project, ScorePart,  # noqa: E402
                                 Section, Track)
from acapella.core.prefs import Preferences, settings_path  # noqa: E402
from acapella.core.session import (PROJECT_SUFFIX, ProjectExistsError,  # noqa: E402
                                   RecoveredProjectError, Session, UNDO_LIMIT,
                                   project_folder, song_name_for)
from acapella.util.cache import DiskCache  # noqa: E402
from acapella.util.serial import from_jsonable, to_jsonable  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402


# ==========================================================================
# F13 -- Save As and the song name
# ==========================================================================
DOTTED = [
    "Bach Cantata No. 4",
    "Mvt. 3 - Agnus Dei",
    "Song v1.2",
    "Amazing Grace (feat. Jo)",
]


@pytest.mark.parametrize("name", DOTTED)
def test_a_dot_in_the_song_name_survives_save_as(tmp_path, name):
    folder = Session.new(name).save(tmp_path / name).parent
    assert folder.name == f"{name}{PROJECT_SUFFIX}"
    assert song_name_for(folder) == name
    assert project_folder(folder) == folder, "already suffixed: leave it alone"


def test_save_as_to_a_nearby_name_does_not_land_on_the_original(tmp_path):
    """"Mvt. 3" and "Mvt. 4" both used to become Mvt.acapproj."""
    session = Session.new("Mvt. 3 - Agnus Dei")
    first = session.save(tmp_path / "Mvt. 3 - Agnus Dei").parent
    (session.audio_dir / "soprano-1.wav").write_bytes(b"RIFF fake")
    session.project.sections.append(
        Section(id="sec_1", name="Agnus", start_beat=0.0, end_beat=16.0)
    )

    second = session.save(tmp_path / "Mvt. 4 - Sanctus").parent
    assert second != first
    assert {p.name for p in tmp_path.iterdir()} == {
        "Mvt. 3 - Agnus Dei.acapproj", "Mvt. 4 - Sanctus.acapproj"
    }
    assert (second / "audio" / "soprano-1.wav").exists(), "Save As takes the takes"
    # The original is untouched: it still holds the state it was last saved with.
    original = json.loads((first / "song.acap").read_text(encoding="utf-8"))
    assert original["sections"] == []


def test_save_as_refuses_to_write_over_a_different_song(tmp_path):
    theirs = Session.new("Someone else's song")
    theirs.save(tmp_path / "Theirs")

    mine = Session.new("Mine")
    with pytest.raises(ProjectExistsError):
        mine.save(tmp_path / "Theirs")
    kept = json.loads((theirs.folder / "song.acap").read_text(encoding="utf-8"))
    assert kept["name"] == "Someone else's song"

    mine.save(tmp_path / "Theirs", overwrite=True)
    assert json.loads((theirs.folder / "song.acap").read_text(encoding="utf-8"))["name"] == "Mine"


def test_saving_over_your_own_folder_is_never_refused(tmp_path):
    session = Session.new("Mine")
    session.save(tmp_path / "Mine")
    assert session.save(session.folder).exists()
    assert session.save().exists()


# ==========================================================================
# F14 -- a damaged song file
# ==========================================================================
def damaged(tmp_path: Path) -> Session:
    """A project whose song.acap is truncated, with one readable backup behind it."""
    folder = tmp_path / "Recovery"
    session = Session.new("Recovery")
    session.project.sections = [
        Section(id="sec_1", name="Verse", start_beat=0.0, end_beat=16.0)
    ]
    session.save(folder)
    session.save(backup=True)                      # the backup that will be opened
    session.project.tracks.append(Track(id="trk_2", name="Alto"))
    session.save(backup=False)                     # later work, only in song.acap
    song = session.folder / "song.acap"
    whole = song.read_text(encoding="utf-8")
    song.write_text(whole[: len(whole) // 2], encoding="utf-8")
    return session


def test_a_recovered_project_can_say_which_backup_it_came_from(tmp_path):
    original = damaged(tmp_path)
    reopened = Session.open(original.folder)
    assert reopened.recovered_from is not None
    notice = reopened.recovery_notice
    assert reopened.recovered_from.name in notice
    assert "backup" in notice
    assert Session.new("Fresh").recovery_notice == ""


def test_an_autosave_will_not_write_the_recovered_state_over_the_damaged_file(tmp_path):
    reopened = Session.open(damaged(tmp_path).folder)
    with pytest.raises(RecoveredProjectError):
        reopened.save(automatic=True)
    on_disk = (reopened.folder / "song.acap").read_text(encoding="utf-8")
    assert not on_disk.rstrip().endswith("}"), "still the damaged file"


def test_an_explicit_save_keeps_the_damaged_file_aside(tmp_path):
    reopened = Session.open(damaged(tmp_path).folder)
    ruined = (reopened.folder / "song.acap").read_text(encoding="utf-8")

    reopened.save()
    kept = sorted((reopened.folder / "backups").glob("damaged-*.acap"))
    assert len(kept) == 1
    assert kept[0].read_text(encoding="utf-8") == ruined
    assert reopened.recovered_from is None and reopened.recovery_notice == ""
    # ...and the damaged file was not filed among the good backups.
    good = sorted((reopened.folder / "backups").glob("song-*.acap"))
    assert all(json.loads(p.read_text(encoding="utf-8")) for p in good)


def test_the_song_file_is_flushed_before_the_rename(tmp_path, monkeypatch):
    """A power loss between write and rename is how song.acap gets damaged."""
    flushed: list[int] = []
    real = os.fsync

    def spy(fd):
        flushed.append(os.fstat(fd).st_size)
        return real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    session = Session.new("Durable")
    song = session.save(tmp_path / "Durable")
    assert flushed == [song.stat().st_size], "the whole payload, once, before the rename"


# ==========================================================================
# F15 -- quantize in the piano roll
# ==========================================================================
def spans(part: ScorePart) -> dict[str, tuple[float, float]]:
    return {n.id: (round(n.start_beat, 6), round(n.end_beat, 6)) for n in part.notes}


@pytest.mark.parametrize("selected,held", [(67, 60), (60, 67)])
def test_quantizing_onto_a_neighbour_trims_it_instead_of_deleting_it(selected, held):
    """The same displacement through move() is the answer quantize must give."""
    def part_of() -> ScorePart:
        part = ScorePart()
        part.notes = [Note(2.1, 2.6, selected, id="n_selected"),
                      Note(2.0, 4.0, held, id="n_held")]
        return part

    quantized, moved = part_of(), part_of()
    score_edit.quantize(quantized, ["n_selected"], 1.0)
    score_edit.move(moved, ["n_selected"], -0.1, 0)

    assert spans(quantized) == spans(moved)
    assert spans(quantized) == {"n_selected": (2.0, 2.5), "n_held": (2.5, 4.0)}


def test_quantizing_the_whole_part_is_unchanged():
    part = ScorePart()
    part.notes = [Note(0.1, 0.9, 60, id="a"), Note(1.1, 1.9, 62, id="b")]
    score_edit.quantize(part, [], step_beats=0.5)
    assert spans(part) == {"a": (0.0, 0.8), "b": (1.0, 1.8)}


# ==========================================================================
# F16 / F22 -- what an edit costs
# ==========================================================================
def count_snapshots(session: Session) -> list[int]:
    """Count whole-project serialisations. One dump was 105 ms on a real song."""
    calls: list[int] = []
    real = session.snapshot

    def spy() -> str:
        calls.append(1)
        return real()

    session.snapshot = spy            # type: ignore[method-assign]
    return calls


def loaded() -> Session:
    project = Project(name="Loaded")
    project.tracks = [Track(id=f"trk_{i}", name=f"Part {i}") for i in range(4)]
    return Session(project)


def test_a_fader_drag_serialises_the_project_twice_not_once_per_tick():
    session = loaded()
    track = session.project.tracks[0]
    calls = count_snapshots(session)
    for value in np.linspace(-0.1, -12.0, 50):
        session.begin(f"mixer {track.id} gain", merge=True)
        track.gain_db = float(value)
        session.commit("mixer")
    # The first tick's before and after; every later tick is known at begin() to
    # fold into the step already on the stack, so it serialises nothing at all.
    # This was 100 dumps, 105 ms each on a real song.
    assert len(calls) == 2
    assert len(session._undo) == 1
    assert session.undo() and session.project.tracks[0].gain_db == pytest.approx(0.0)


def test_a_discrete_edit_serialises_the_project_once():
    """commit() already has the project as JSON; the next begin reuses it."""
    session = loaded()
    session.begin("first")
    session.project.name = "One"
    session.commit("first")

    calls = count_snapshots(session)
    session.begin("second")
    session.project.name = "Two"
    session.commit("second")
    assert len(calls) == 1
    assert len(session._undo) == 2
    assert session.undo() and session.project.name == "One"


def test_a_save_is_not_reused_as_the_next_edit_s_baseline(tmp_path):
    """save() stamps project.modified, so a cached snapshot is stale after it."""
    session = loaded()
    session.begin("edit")
    session.project.name = "Edited"
    session.commit("edit")
    session.save(tmp_path / "Baseline")

    depth = len(session._undo)
    session.begin("nothing")
    session.commit("nothing")
    assert len(session._undo) == depth, "a no-op after a save is still no step"


def test_a_cancelled_edit_is_not_reused_as_the_next_edit_s_baseline():
    session = loaded()
    session.begin("edit")
    session.project.name = "Edited"
    session.commit("edit")

    session.begin("half done")
    session.project.name = "Mutated anyway"       # what a refused edit can leave
    session.cancel()

    depth = len(session._undo)
    session.begin("nothing")
    session.commit("nothing")
    assert len(session._undo) == depth
    assert session.undo() and session.project.name == "Loaded"


def test_a_merge_flagged_edit_that_changes_nothing_is_still_not_a_step():
    session = loaded()
    session.begin("add")
    session.project.tracks.append(Track(id="trk_x", name="X"))
    session.commit("add")
    assert session.undo()
    assert session.can_redo

    depth = len(session._undo)
    session.begin("mixer trk_0 gain", merge=True)
    session.commit("mixer")
    assert len(session._undo) == depth
    assert session.can_redo, "a no-op must not wipe redo, merge flag or not"


def test_history_is_kept_compressed():
    session = loaded()
    session.begin("edit")
    session.project.tracks[0].name = "Soprano" * 200
    session.commit("edit")

    step = session._undo[-1]
    assert isinstance(step, bytes), "raw JSON strings held 259 MB for 200 steps"
    assert len(step) < len(session.snapshot()) / 2, "deflated, not raw JSON"
    assert json.loads(zlib.decompress(step))["tracks"][0]["name"] == "Part 0"
    assert session.undo() and session.project.tracks[0].name == "Part 0"


def test_history_is_bounded_by_bytes_as_well_as_steps(monkeypatch):
    session = loaded()
    session.begin("first")
    session.project.name = "kept"
    session.commit("first")
    one_step = len(session._undo[-1])

    monkeypatch.setattr(session_mod, "UNDO_BYTES", one_step * 3)
    for i in range(40):
        session.begin(f"edit {i}")
        session.project.name = f"name {i}"
        session.commit(f"edit {i}")

    assert len(session._undo) < 40, "the byte budget bit before the step limit"
    assert sum(len(s) for s in session._undo) <= one_step * 3 or len(session._undo) == 1
    assert session.undo() and session.project.name == "name 38", "the newest step is intact"


def test_the_step_limit_still_holds():
    session = loaded()
    for i in range(UNDO_LIMIT + 20):
        session.begin(f"edit {i}")
        session.project.name = f"name {i}"
        session.commit(f"edit {i}")
    assert len(session._undo) == UNDO_LIMIT


# ==========================================================================
# F27 / F87 -- what Studio needs from the session
# ==========================================================================
def test_commit_says_whether_it_pushed_a_step_even_when_history_is_full():
    session = loaded()
    for i in range(UNDO_LIMIT):
        session.begin(f"fill {i}")
        session.project.name = f"name {i}"
        session.commit(f"fill {i}")
    assert len(session._undo) == UNDO_LIMIT

    depth = len(session._undo)
    session.begin("one more")
    session.project.name = "one more"
    assert session.commit("one more") is True, "pushed, though the depth cannot grow"
    assert len(session._undo) == depth

    session.begin("nothing")
    assert session.commit("nothing") is False


def test_commit_reports_false_for_a_merged_tick():
    session = loaded()
    session.begin("mixer gain", merge=True)
    session.project.tracks[0].gain_db = -1.0
    assert session.commit("mixer") is True
    session.begin("mixer gain", merge=True)
    session.project.tracks[0].gain_db = -2.0
    assert session.commit("mixer") is False, "it folded into the step already there"
    assert len(session._undo) == 1


def test_a_group_of_edits_is_one_undo_step():
    session = loaded()
    depth = len(session._undo)
    calls = count_snapshots(session)
    with session.group("use this take") as step:
        session.begin("comp")
        session.project.name = "Comped"
        session.commit("comp")
        session.begin("status")
        session.project.tracks.append(Track(id="trk_new", name="New"))
        session.commit("status")

    assert step.pushed is True
    assert len(session._undo) == depth + 1, "two commits, one step"
    assert len(calls) == 2, "one snapshot in, one out"
    assert session.undo()
    assert session.project.name == "Loaded" and len(session.project.tracks) == 4


def test_a_group_that_changes_nothing_is_not_a_step():
    session = loaded()
    session.begin("add")
    session.project.name = "Added"
    session.commit("add")
    assert session.undo() and session.can_redo

    depth = len(session._undo)
    with session.group("nothing") as step:
        session.begin("inner")
        session.commit("inner")
    assert step.pushed is False
    assert len(session._undo) == depth
    assert session.can_redo


def test_a_group_whose_body_fails_still_leaves_its_change_undoable():
    session = loaded()
    with pytest.raises(RuntimeError):
        with session.group("half a comp"):
            session.project.name = "Half done"
            raise RuntimeError("the second half failed")
    assert len(session._undo) == 1
    assert session.undo() and session.project.name == "Loaded"


def test_a_nested_group_does_not_add_a_second_step():
    session = loaded()
    with session.group("outer") as outer:
        with session.group("inner") as inner:
            session.project.name = "Changed"
    assert outer.pushed is True and inner.pushed is False
    assert len(session._undo) == 1


# ==========================================================================
# F21 -- an unbalanced begin
# ==========================================================================
def test_an_unbalanced_begin_is_counted_rather_than_absorbed():
    session = loaded()
    for _ in range(session_mod.MAX_OPEN_EDITS + 4):
        session.begin("never committed")
    assert len(session._pending) == session_mod.MAX_OPEN_EDITS
    assert session.unbalanced_begins == 4


# ==========================================================================
# F17 -- adding a section
# ==========================================================================
def three_sections() -> Project:
    project = Project()
    project.sections = [
        Section(id=f"s{i}", name=f"S{i}", start_beat=i * 16.0, end_beat=(i + 1) * 16.0)
        for i in range(3)
    ]
    return project


def contiguous(project: Project) -> bool:
    items = sections.ordered(project)
    return all(abs(a.end_beat - b.start_beat) < 1e-6 for a, b in zip(items, items[1:]))


def test_adding_a_section_after_a_middle_one_leaves_later_sections_on_their_music():
    """Pushing S1 and S2 back used to leave every later label over the wrong bars,
    because the notes do not move. The new section takes the tail of S0 instead."""
    project = three_sections()
    added = sections.add_after(project, "s0", project.score.tempo_map, bars=4)

    assert (added.start_beat, added.end_beat) == pytest.approx((8.0, 16.0)),         "at most half of the chosen section, cut on a bar line"
    assert contiguous(project), "a section may not overlap its neighbour"
    assert project.section_at(12.0).id == added.id, "and it has to be reachable"
    assert [(s.id, s.start_beat, s.end_beat) for s in sections.ordered(project)] == [
        ("s0", 0.0, 8.0), (added.id, 8.0, 16.0), ("s1", 16.0, 32.0), ("s2", 32.0, 48.0)
    ]
    assert added.name == "New section"


def test_adding_a_section_after_the_last_one_still_just_appends():
    project = three_sections()
    added = sections.add_after(project, "s2", project.score.tempo_map, bars=4)
    assert (added.start_beat, added.end_beat) == pytest.approx((48.0, 64.0))
    assert contiguous(project)
    assert len(project.sections) == 4


def test_adding_a_section_into_a_gap_fills_only_the_gap():
    project = three_sections()
    project.section_by_id("s1").start_beat = 20.0        # a four-beat hole
    added = sections.add_after(project, "s0", project.score.tempo_map, bars=4)
    assert (added.start_beat, added.end_beat) == pytest.approx((16.0, 20.0))
    assert contiguous(project)
    assert project.section_at(18.0).id == added.id


def test_every_section_edit_keeps_the_arrangement_contiguous():
    """add_after was the only one of the five that could break the invariant."""
    project = three_sections()
    tm = project.score.tempo_map
    first = sections.add_after(project, "s0", tm, bars=2)
    assert contiguous(project)
    sections.split(project, first.id, first.start_beat + 4.0)
    assert contiguous(project)
    sections.merge_with_next(project, first.id)
    assert contiguous(project)
    sections.remove(project, "s1")
    assert contiguous(project)
    sections.move_boundary(project, "s2", "start", 40.0)
    assert contiguous(project)


# ==========================================================================
# F18 -- the render disk cache
# ==========================================================================
def entries(folder: Path) -> list[Path]:
    return [p for p in folder.glob("*.cache") if not p.name.endswith(".tmp")]


def test_the_cache_evicts_without_anyone_calling_prune(tmp_path):
    cache = DiskCache(tmp_path / "c", ".cache", max_entries=3)
    for i in range(10):
        cache.put(f"k{i}", np.zeros(256, dtype=np.float32))
    assert len(entries(tmp_path / "c")) <= 3
    assert cache.get("k9") is not None, "the newest entry is the one kept"


def test_the_cache_keeps_to_its_byte_budget(tmp_path):
    """A 192 kHz clip entry is ~46 MB, so a count is no bound at all."""
    cache = DiskCache(tmp_path / "c", ".cache", max_entries=10_000, max_bytes=200_000)
    for i in range(40):
        cache.put(f"k{i}", np.zeros(10_000, dtype=np.float32))     # ~40 kB each
    held = sum(p.stat().st_size for p in entries(tmp_path / "c"))
    assert 0 < held <= 200_000
    assert len(entries(tmp_path / "c")) < 40


def test_pruning_survives_an_entry_vanishing_mid_scan(tmp_path, monkeypatch):
    """The render worker and the analysis worker evict behind each other."""
    cache = DiskCache(tmp_path / "c", ".cache", max_entries=3, max_bytes=1 << 30)
    for i in range(6):
        cache.put(f"k{i}", np.zeros(256, dtype=np.float32))
    doomed = sorted(entries(tmp_path / "c"))[0]
    real = Path.stat
    raced: list[int] = []

    def flaky(self, *args, **kwargs):
        if self == doomed and not raced:
            raced.append(1)
            os.unlink(doomed)         # the other worker got there first
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky)
    cache.prune()                     # raised FileNotFoundError out of the worker
    monkeypatch.undo()
    assert raced, "the test did not actually race anything"
    assert len(entries(tmp_path / "c")) <= 3


def test_pruning_sweeps_leftover_temp_files(tmp_path):
    cache = DiskCache(tmp_path / "c", ".cache")
    (tmp_path / "c" / "abandoned.cache.1234-dead.tmp").write_bytes(b"x")
    cache.prune()
    assert not list((tmp_path / "c").glob("*.tmp"))


# ==========================================================================
# F19 -- preferences
# ==========================================================================
@pytest.mark.parametrize("text", ["{not json", "null", "[1, 2, 3]", "42", '"hello"'])
def test_a_preferences_file_that_is_not_an_object_falls_back_to_defaults(text):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    try:
        prefs = Preferences.load()        # used to raise AttributeError at startup
        assert prefs.sample_rate == 48000 and prefs.recent_projects == []
    finally:
        path.unlink(missing_ok=True)


def test_a_badly_typed_preference_falls_back_on_its_own(tmp_path):
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "sample_rate": "96000",          # a string where an int belongs
        "block_size": [1, 2],            # junk
        "ask_keep_take": 0,              # 0/1 for a bool is fair enough
        "recent_projects": "B:/one",     # a str, which every caller iterates
        "monitor_gain_db": "-3.5",
        "input_device": 7,
    }), encoding="utf-8")
    try:
        prefs = Preferences.load()
    finally:
        path.unlink(missing_ok=True)
    assert prefs.sample_rate == 96000 and isinstance(prefs.sample_rate, int)
    assert prefs.block_size == 256, "the junk field alone fell back"
    assert prefs.ask_keep_take is False
    assert prefs.recent_projects == []
    assert prefs.monitor_gain_db == pytest.approx(-3.5)
    assert prefs.input_device == ""


def test_a_good_preferences_file_still_round_trips(tmp_path):
    prefs = Preferences()
    prefs.sample_rate = 192000
    prefs.recent_projects = ["B:/Songs/One.acapproj"]
    prefs.exclusive_mode = False
    assert prefs.save()
    try:
        back = Preferences.load()
        assert back.sample_rate == 192000
        assert back.recent_projects == ["B:/Songs/One.acapproj"]
        assert back.exclusive_mode is False
    finally:
        settings_path().unlink(missing_ok=True)


# ==========================================================================
# F20 -- a boolean effect parameter
# ==========================================================================
def test_a_boolean_effect_parameter_comes_back_a_boolean():
    chain = FxChain(slots=[FxSlot(
        name="Switchy", kind="vst3",
        params={"on": True, "off": False, "mix": 0.5, "depth": 1, "mode": "wide"},
    )])
    back = from_jsonable(FxChain, json.loads(json.dumps(to_jsonable(chain))))
    params = back.slots[0].params
    assert params["on"] is True and params["off"] is False
    assert params["mix"] == pytest.approx(0.5)
    assert isinstance(params["depth"], float), "a plain number still lands on float"
    assert params["mode"] == "wide"


def test_every_field_of_a_project_survives_a_save_and_reload(tmp_path):
    session = Session.new("Round trip")
    session.project.tracks = [Track(id="trk_1", name="Soprano")]
    session.project.tracks[0].fx.slots = [
        FxSlot(id="fx_1", name="Switchy", kind="vst3",
               params={"on": True, "mix": 0.25, "mode": "wide"})
    ]
    session.project.sections = [
        Section(id="sec_1", name="Verse", start_beat=0.0, end_beat=16.0)
    ]
    saved = session.save(tmp_path / "Round trip")
    reopened = Session.open(saved.parent)
    # Compared as JSON text, not as values: True == 1.0 in Python, which is
    # exactly how the boolean round-trip loss stayed invisible.
    assert (json.dumps(to_jsonable(reopened.project), sort_keys=True)
            == json.dumps(to_jsonable(session.project), sort_keys=True))


# ==========================================================================
# F28 -- comping a take over itself
# ==========================================================================
def test_comping_the_same_take_keeps_the_hand_edits_on_it(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    take, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    for i, key in enumerate(("0.000", "0.610", "1.236")):
        edit = clip.note_edit(key)
        edit.pitch = 0.4 + i * 0.1
        edit.gain_db = -2.0
        edit.harmonies = [7.0]
    clip.beat_edits.clear()
    clip.beat_quantize = 0.5
    before = {k: (e.pitch, e.gain_db, list(e.harmonies))
              for k, e in clip.note_edits.items()}

    new = clip_edit.comp(studio.project, track.id, take.id, 0.0, 4.0)
    assert new is not None and new.id != clip.id
    assert {k: (e.pitch, e.gain_db, list(e.harmonies))
            for k, e in new.note_edits.items()} == before
    assert new.has_harmonies(), "the harmony voices sung from these notes survive"
    assert new.beat_quantize == pytest.approx(0.5)


def test_comping_a_different_take_still_starts_with_no_hand_edits(tmp_path):
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    _first, clip = add_audio(studio, sing_part(0, 0.0), track_index=0)
    clip.note_edit("0.000").pitch = 0.5
    other, _none = add_audio(studio, sing_part(0, 0.0), track_index=0, clip=False,
                             name="Take 2")

    new = clip_edit.comp(studio.project, track.id, other.id, 0.0, 4.0)
    assert new is not None
    assert new.note_edits == {}, "another performance, so its note keys mean nothing"
    assert new.correction.strength == pytest.approx(clip.correction.strength)
