"""AI Voice > Manage voices: listing, renaming, removing to the trash and restoring, copying, export and
import -- all on fake voices in a temporary folder (the real ai/voices is never touched)."""
from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("ACAPELLA_NO_AUDIO", "1")

from acapella.core import ai_voice as AV  # noqa: E402
from acapella.core import voice_library as VL  # noqa: E402


@pytest.fixture
def voices(tmp_path, monkeypatch):
    ai = tmp_path / "ai"
    monkeypatch.setattr(AV, "AI_DIR", ai)
    monkeypatch.setattr(AV, "VOICES", ai / "voices")
    (ai / "voices").mkdir(parents=True)
    (tmp_path / "projects").mkdir()
    return ai / "voices"


def fake_voice(root: Path, name: str, trained: bool = False, settings: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    sf.write(d / "prompt.wav", (0.1 * np.sin(np.arange(24000) / 5.0)).astype(np.float32), 24000)
    (d / "prompt.json").write_text("[{}]", encoding="utf-8")
    (d / "info.json").write_text(json.dumps({"name": name, "seconds": 1.0, "range": "C3 - G4",
                                             "median_pitch": 55, "words_heard": "la la"}), encoding="utf-8")
    if trained:
        (d / "rvc").mkdir()
        (d / "rvc" / "model.pth").write_bytes(b"m" * 100)
        (d / "rvc" / VL.RESUME_ONLY).write_bytes(b"s" * 1000)
        (d / "rvc" / "info.json").write_text(json.dumps({"epoch": 60, "trained": "2026-12-01 10:00"}))
    if settings:
        (d / VL.SETTINGS).write_text(json.dumps(settings), encoding="utf-8")
    return d


def fake_song(projects: Path, name: str, voices_used: list[str]) -> Path:
    d = projects / f"{name}.acapproj"
    d.mkdir()
    takes = [{"id": f"t{i}", "name": f"{AV.TAKE_PREFIX} ({v})"} for i, v in enumerate(voices_used)]
    (d / "song.acap").write_text(json.dumps({"name": name, "takes": takes}), encoding="utf-8")
    return d


# ---------------------------------------------------------------------------- listing
def test_lists_voices_but_not_work_or_trash_folders(voices):
    fake_voice(voices, "Ben", trained=True)
    fake_voice(voices, "EL Alto")
    (voices / "_work").mkdir()
    fake_voice(voices / VL.TRASH, "old")
    names = [v.name for v in VL.voices()]
    assert names == ["Ben", "EL Alto"]
    ben, alto = VL.voices()
    assert "trained model" in ben.engine_text() and "60 rounds" in ben.engine_text()
    assert alto.provider == "elevenlabs" and alto.provider_guessed
    assert ben.size() > 1000 and ben.range_text() == "C3 - G4"


def test_finds_the_songs_that_use_a_voice_including_by_a_former_name(voices, tmp_path):
    fake_voice(voices, "Ben", settings={"aliases": ["Me"]})
    fake_voice(voices, "Alto")
    fake_song(tmp_path / "projects", "Carol", ["Ben", "Ben", "Alto"])
    fake_song(tmp_path / "projects", "Old song", ["Me"])
    used = VL.songs_using(VL.voices(), VL.song_files())
    assert used["Ben"] == [("Carol", 2), ("Old song", 1)]
    assert used["Alto"] == [("Carol", 1)]


# ---------------------------------------------------------------------------- remove / restore
def test_remove_moves_the_voice_to_the_trash_and_restore_brings_it_back(voices):
    fake_voice(voices, "Ben", trained=True, settings={"description": "warm"})
    item = VL.remove("Ben")
    assert not (voices / "Ben").exists()
    assert item.folder.parent == voices / VL.TRASH and (item.folder / "rvc" / "model.pth").exists()
    assert [v.name for v in VL.voices()] == []
    assert AV.list_voices() == []                       # the Sing dialog no longer offers it
    assert [r.name for r in VL.removed_voices()] == ["Ben"]

    assert VL.restore(item) == "Ben"
    v = VL.get("Ben")
    assert v.settings["description"] == "warm" and v.trained
    assert not (v.folder / "removed.json").exists()
    assert VL.removed_voices() == []


def test_restore_when_the_name_was_taken_again(voices):
    fake_voice(voices, "Ben")
    item = VL.remove("Ben")
    fake_voice(voices, "Ben")                          # a new voice of the same name
    name = VL.restore(item)
    assert name == "Ben restored"
    assert json.loads((voices / name / "info.json").read_text())["name"] == name
    assert "Ben" in VL.get(name).settings["aliases"]


def test_removing_twice_keeps_both_copies(voices):
    fake_voice(voices, "Ben")
    a = VL.remove("Ben")
    fake_voice(voices, "Ben")
    b = VL.remove("Ben")
    assert a.folder != b.folder and a.folder.exists() and b.folder.exists()


def test_remove_unknown_voice_is_a_plain_error(voices):
    with pytest.raises(VL.VoiceError, match="no voice"):
        VL.remove("Nobody")


# ---------------------------------------------------------------------------- rename
def test_rename_moves_the_folder_and_remembers_the_old_name(voices, tmp_path):
    fake_voice(voices, "Me", settings={"roles": ["bass"]})
    (voices / "_work" / "train-Me").mkdir(parents=True)
    fake_song(tmp_path / "projects", "Carol", ["Me"])
    assert VL.rename("Me", "Ben") == "Ben"
    assert not (voices / "Me").exists()
    v = VL.get("Ben")
    assert v.info["name"] == "Ben" and v.settings["aliases"] == ["Me"] and v.settings["roles"] == ["bass"]
    assert (voices / "_work" / "train-Ben").exists()
    assert VL.songs_using(VL.voices(), VL.song_files())["Ben"] == [("Carol", 1)]
    assert [x["name"] for x in AV.list_voices()] == ["Ben"]
    # renaming back drops the alias of the name it now has
    VL.rename("Ben", "Me")
    assert VL.get("Me").settings["aliases"] == ["Ben"]


@pytest.mark.parametrize("bad, why", [("Ben", "already"), ("", "Give"), ("Bad/name", "only use"),
                                      ("_hidden", "start with")])
def test_rename_refuses_bad_names(voices, bad, why):
    fake_voice(voices, "Me")
    fake_voice(voices, "Ben")
    with pytest.raises(VL.VoiceError, match=why):
        VL.rename("Me", bad)
    assert (voices / "Me").exists()


# ---------------------------------------------------------------------------- duplicate, export, import
def test_duplicate_copies_without_the_resume_state(voices):
    fake_voice(voices, "Ben", trained=True)
    new = VL.duplicate("Ben")
    assert new == "Ben copy"
    d = voices / new
    assert (d / "rvc" / "model.pth").exists() and not (d / "rvc" / VL.RESUME_ONLY).exists()
    assert VL.get(new).info["name"] == new and "Ben" in VL.get(new).settings["made_from"]
    assert VL.duplicate("Ben") == "Ben copy 2"


def test_export_then_import_round_trip(voices, tmp_path):
    fake_voice(voices, "Ben", trained=True, settings={"description": "warm"})
    f = VL.export("Ben", tmp_path / "Ben.acapvoice")
    with zipfile.ZipFile(f) as z:
        assert not any(VL.RESUME_ONLY in n for n in z.namelist())
    assert VL.import_voice(f) == "Ben 2"                # the name is taken: a free one
    v = VL.get("Ben 2")
    assert v.settings["description"] == "warm" and v.info["name"] == "Ben 2" and v.trained


def test_import_refuses_files_that_are_not_voices_or_escape_the_folder(voices, tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("Evil/prompt.json", "[]")
        z.writestr("Evil/../../escaped.txt", "x")
    with pytest.raises(VL.VoiceError, match="outside"):
        VL.import_voice(bad)
    assert not (voices / "Evil").exists() and not (tmp_path / "ai" / "escaped.txt").exists()
    (tmp_path / "junk.zip").write_bytes(b"not a zip")
    with pytest.raises(VL.VoiceError):
        VL.import_voice(tmp_path / "junk.zip")


# ---------------------------------------------------------------------------- settings reach the singing
def test_settings_survive_and_reach_the_singing_job(voices, tmp_path):
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from tests.midi_fixtures import satb_multitrack

    fake_voice(voices, "Ben", trained=True)
    VL.save_settings("Ben", use_trained=False, index_rate=0.7, protect=0.2, roles=["bass"])
    with pytest.raises(VL.VoiceError):
        VL.save_settings("Ben", nonsense=1)
    studio = Studio(Session.new("T"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"), apply_presets=True)
    part = studio.project.score.parts[0]
    job = AV.make_job(studio, "Ben", [{"part_id": part.id}], 12)
    assert job["trained"] is False and job["rvc"] == {"index_rate": 0.7, "protect": 0.2}


def test_note_made_keeps_the_source_recording(voices, tmp_path):
    fake_voice(voices, "Ben")
    src = tmp_path / "me singing.wav"
    sf.write(src, np.zeros(1000, dtype=np.float32), 24000)
    VL.note_made("Ben", src, made_from="A take")
    v = VL.get("Ben")
    assert (v.folder / "sources" / src.name).exists()
    assert v.settings["sources"] == [src.name] and v.settings["provider"] == "recording" and v.made()
    assert VL.remake_sources(v)[0][1] == v.folder / "sources" / src.name


# ---------------------------------------------------------------------------- ElevenLabs (faked: no network)
def test_elevenlabs_delete_sends_one_delete_with_the_key(voices):
    sent = []

    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def opener(req, timeout):
        sent.append((req.get_method(), req.full_url, req.get_header("Xi-api-key")))
        return Resp()

    VL.delete_from_elevenlabs("abc123", key="k", opener=opener)
    assert sent == [("DELETE", VL.ELEVENLABS_API + "abc123", "k")]
    with pytest.raises(VL.VoiceError, match="doesn't know"):
        VL.delete_from_elevenlabs("", key="k", opener=opener)
    with pytest.raises(VL.VoiceError, match="API key"):
        VL.delete_from_elevenlabs("abc", key="", opener=opener)


# ---------------------------------------------------------------------------- the window
@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


class FakeStudio:
    engine = None
    prefs = None
    session = None


def test_window_empty_state_then_remove_and_undo(voices, qapp, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from acapella.ui.voice_manager import ManageVoicesDialog, RemoveVoiceDialog

    dlg = ManageVoicesDialog(FakeStudio())
    assert dlg.stack.currentIndex() == 0                  # nothing yet: the explanation
    fake_voice(voices, "Ben")
    fake_voice(voices, "EL Bass", settings={"elevenlabs_voice_id": "xyz"})
    dlg.refresh()
    assert dlg.stack.currentIndex() == 1 and dlg.list.count() == 2
    missing = [b.text() for b in dlg.findChildren(QPushButton) if not b.toolTip()]
    assert missing == []

    # the ElevenLabs box is off by default; removing without it never calls ElevenLabs
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    calls = []
    monkeypatch.setattr(VL, "delete_from_elevenlabs", lambda *a, **k: calls.append(a))
    el = VL.get("EL Bass")
    confirm = RemoveVoiceDialog(el, [("Carol", 2)])
    assert not confirm.delete_online.isChecked() and confirm.delete_online.isEnabled()
    dlg.list.setCurrentRow(1)
    dlg.remove_voice(el, confirm.delete_online.isChecked())
    assert calls == [] and dlg.list.count() == 1 and not dlg.undo_bar.isHidden()
    dlg._undo_remove()
    assert dlg.list.count() == 2 and (voices / "EL Bass").exists()


def test_remove_dialog_disables_elevenlabs_box_without_an_id(voices, qapp):
    from acapella.ui.voice_manager import RemoveVoiceDialog

    fake_voice(voices, "EL Alto")
    d = RemoveVoiceDialog(VL.get("EL Alto"), [])
    assert not d.delete_online.isChecked() and not d.delete_online.isEnabled()
