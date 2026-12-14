"""Regressions from the December 2026 review: opening damaged songs, saves that fail,
autosave during a take, undo and machine settings, crash recovery."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.core import recovery  # noqa: E402
from acapella.core.model import QuantizeMode, Track  # noqa: E402
from acapella.core.session import Session, SessionError  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


@pytest.fixture
def studio(tmp_path):
    st = make(tmp_path)
    yield st
    st.shutdown()


def saved_with_backup(tmp_path) -> Session:
    session = Session.new("Shape")
    session.save(tmp_path / "Shape")
    session.save(backup=True)
    session.project.tracks.append(Track(id="trk_late", name="Later"))
    session.save(backup=False)
    return session


@pytest.mark.parametrize("ruined", ["[]", '{"tracks": "abc"}', '{"schema_version": "abc"}'])
def test_a_song_file_of_the_wrong_shape_falls_back_to_a_backup(tmp_path, ruined):
    """Valid JSON that is not a song used to crash the open; only bad JSON reached a backup."""
    session = saved_with_backup(tmp_path)
    (session.folder / "song.acap").write_text(ruined, encoding="utf-8")
    reopened = Session.open(session.folder)
    assert reopened.recovered_from is not None
    assert reopened.project.name == "Shape"


def test_a_song_from_a_newer_strata_is_refused_not_replaced_by_a_backup(tmp_path):
    session = saved_with_backup(tmp_path)
    song = session.folder / "song.acap"
    data = json.loads(song.read_text(encoding="utf-8"))
    data["schema_version"] = 10 ** 6
    song.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SessionError, match="newer"):
        Session.open(session.folder)


def test_a_save_as_that_fails_leaves_the_session_where_it_was(tmp_path, monkeypatch):
    session = Session.new("Stay")
    session.save(tmp_path / "Stay")
    home = session.folder

    def full_disk(*_a, **_k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "fsync", full_disk)
    with pytest.raises(OSError):
        session.save(tmp_path / "Elsewhere")
    assert session.folder == home


def test_a_backup_that_cannot_be_made_does_not_stop_the_save(tmp_path, monkeypatch):
    session = Session.new("Keep")
    session.save(tmp_path / "Keep")
    session.project.tracks.append(Track(id="trk_new", name="New"))

    def locked(_song):
        raise OSError("backups folder is read-only")
    monkeypatch.setattr(session, "_rotate_backup", locked)
    session.save(backup=True)
    assert "trk_new" in (session.folder / "song.acap").read_text(encoding="utf-8")


def test_a_group_that_changes_nothing_does_not_dirty_the_song(tmp_path):
    session = Session.new("Group")
    session.save(tmp_path / "Group")
    with session.group("nothing"):
        session.begin("noop")
        session.commit("noop")
    assert not session.dirty
    with session.group("rename"):
        session.begin("name")
        session.project.name = "Renamed"
        session.commit("name")
    assert session.dirty
    session.undo()
    assert not session.dirty, "undoing the only edit is the saved song again"


def test_autosave_waits_for_a_take_to_end(studio, tmp_path):
    studio.save_project(tmp_path / "Take")
    studio.session.begin("edit")
    studio.project.name = "Changed"
    studio.session.commit("edit")
    studio._autosave_due = 0.0
    studio._recording_context = {"pattern": False}
    try:
        assert studio.autosave_if_due() is False
        assert studio._autosave_due is not None, "still due once the take ends"
    finally:
        studio._recording_context = None
    assert studio.autosave_if_due() is True


def test_autosave_stands_back_from_a_song_opened_from_a_backup(studio, tmp_path):
    session = saved_with_backup(tmp_path)
    song = session.folder / "song.acap"
    whole = song.read_text(encoding="utf-8")
    song.write_text(whole[: len(whole) // 2], encoding="utf-8")
    studio.open_project(session.folder)
    assert studio.session.recovered_from is not None
    studio.take_messages()
    studio._autosave_due = 0.0
    assert studio.autosave_if_due() is False
    assert not song.read_text(encoding="utf-8").rstrip().endswith("}"), "damaged file untouched"
    assert any("backup" in text for text in studio.take_messages())


def test_undo_does_not_move_the_audio_settings(studio):
    settings = studio.project.settings
    old_rate = settings.sample_rate
    studio.session.begin("rename")
    studio.project.name = "Before the rate change"
    studio.session.commit("rename")
    studio.project.settings.sample_rate = old_rate * 2      # as Audio Settings does
    studio.session.begin("rename")
    studio.project.name = "After"
    studio.session.commit("rename")
    assert studio.undo()
    assert studio.undo()
    assert studio.project.settings.sample_rate == old_rate * 2


def test_a_mode_from_a_combo_box_is_stored_as_the_enum(studio):
    from acapella.core.studio import _as_enum

    assert _as_enum(QuantizeMode.MIDI, "off") is QuantizeMode.OFF
    assert _as_enum(QuantizeMode.MIDI, QuantizeMode.OFF) is QuantizeMode.OFF
    assert _as_enum(0.5, 0.7) == 0.7
    clip = studio.project.clips[0] if studio.project.clips else None
    if clip is None:
        return
    studio.set_quantize(clip.id, mode="off")                # what Qt hands back: a plain str
    assert studio.project.clip_by_id(clip.id).quantize.mode is QuantizeMode.OFF


def test_a_duplicated_track_does_not_play_the_originals_frozen_audio(studio):
    source = studio.project.tracks[0]
    source.frozen_file = "frozen-source.wav"
    copy = studio.duplicate_track(source.id)
    assert copy is not None and copy.frozen_file == "" and copy.overdub_of == ""


def test_listeners_can_be_removed(studio):
    seen = []
    listener = seen.append
    studio.subscribe(listener)
    studio.unsubscribe(listener)
    studio.unsubscribe(listener)                            # twice is harmless
    studio.emit("project")
    assert seen == []


def test_a_run_with_a_reused_process_id_keeps_the_crashed_runs_copy(tmp_path):
    crashed = recovery.Guard(tmp_path)
    crashed.start()
    crashed.snapshot.write_text("{}", encoding="utf-8")     # the unsaved song it left behind
    again = recovery.Guard(tmp_path)                        # same pid, a later run
    assert again.marker != crashed.marker and again.snapshot != crashed.snapshot
    again.start()
    assert crashed.marker.exists() and crashed.snapshot.exists()


def test_a_marker_that_is_not_a_marker_is_ignored(tmp_path):
    (tmp_path / "running-123.json").write_text("[]", encoding="utf-8")
    assert recovery.leftovers(tmp_path) == []


def test_opening_the_demo_again_reopens_the_same_copy(tmp_path, monkeypatch):
    from acapella import demo_song as D

    pristine = tmp_path / "pristine" / "Demo.acapproj"
    pristine.mkdir(parents=True)
    (pristine / "song.acap").write_text("{}", encoding="utf-8")
    (pristine / "demo-version.txt").write_text(str(D.VERSION), encoding="utf-8")
    monkeypatch.setattr(D, "ensure_demo", lambda progress=None: pristine)
    monkeypatch.setattr(D, "demo_folder", lambda: tmp_path)
    first = D.working_copy()
    (first / "my-edit.txt").write_text("saved work", encoding="utf-8")
    assert D.working_copy() == first and (first / "my-edit.txt").exists()
    assert len(list(tmp_path.glob("*.acapproj"))) == 1
    # A copy made from an older demo is kept, and the newer demo gets its own.
    (first / "demo-version.txt").write_text("older", encoding="utf-8")
    newer = D.working_copy()
    assert newer != first and (first / "my-edit.txt").exists()


def test_a_pass_the_song_changed_under_keeps_nothing_it_stored_for_tracks():
    import numpy as np

    from acapella.dsp.render import _BufferCache

    cache = _BufferCache()
    cache.put("before", np.zeros(8, np.float32))
    cache.journal = []
    cache.put("during", np.zeros(8, np.float32))
    keys, cache.journal = cache.journal, None
    cache.drop(keys)
    assert cache.holds("before") and not cache.holds("during")


def test_the_renderer_only_forgets_a_pass_that_was_overtaken(studio):
    import numpy as np

    renderer = studio.renderer
    for consistent in (True, False):
        renderer.begin_pass()
        renderer._stages.put(f"stage:{consistent}", np.zeros(8, np.float32))
        renderer.end_pass(consistent)
        assert renderer._stages.holds(f"stage:{consistent}") is consistent
    assert renderer._stages.journal is None


def test_a_message_from_another_thread_waits_for_the_gui_thread(studio):
    import threading

    studio.take_messages()
    seen = []
    studio.subscribe(seen.append)
    worker = threading.Thread(target=studio.note_message, args=("from the reader thread",))
    worker.start()
    worker.join()
    assert "warning" not in seen, "listeners are not called on the other thread"
    assert "from the reader thread" in studio.take_messages()
    ran = []
    worker = threading.Thread(target=studio.post, args=(ran.append, 1))
    worker.start()
    worker.join()
    assert ran == []
    studio.service()
    assert ran == [1]
