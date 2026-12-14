"""User files go to Documents/Acapella Studio (songs in Songs, imports in Imports), never into the app's own
folder or the root of Documents."""
from __future__ import annotations

from pathlib import Path

from acapella.core import prefs


def test_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ACAPELLA_SONGS_DIR", str(tmp_path / "mine"))
    assert prefs.documents_dir() == tmp_path / "mine"
    assert prefs.songs_dir() == tmp_path / "mine" / "Songs"
    assert prefs.imports_dir() == tmp_path / "mine" / "Imports"


def test_default_is_an_acapella_studio_folder_in_documents(monkeypatch, tmp_path):
    monkeypatch.delenv("ACAPELLA_SONGS_DIR", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert prefs.songs_dir() == tmp_path / "Acapella Studio" / "Songs"     # no Documents folder: the home folder
    (tmp_path / "Documents").mkdir()
    assert prefs.songs_dir() == tmp_path / "Documents" / "Acapella Studio" / "Songs"
    assert prefs.imports_dir() == tmp_path / "Documents" / "Acapella Studio" / "Imports"


def test_songs_dir_can_create_itself(monkeypatch, tmp_path):
    monkeypatch.setenv("ACAPELLA_SONGS_DIR", str(tmp_path / "Acapella Studio"))
    assert not prefs.songs_dir().exists()                         # asking does not make it
    made = prefs.songs_dir(create=True)
    assert made.is_dir() and made == tmp_path / "Acapella Studio" / "Songs"


def test_save_as_suggests_the_songs_folder(monkeypatch, tmp_path):
    from acapella.ui.main_window import MainWindow

    monkeypatch.setenv("ACAPELLA_SONGS_DIR", str(tmp_path / "Acapella Studio"))
    assert MainWindow._default_song_folder() == tmp_path / "Acapella Studio" / "Songs"
    assert (tmp_path / "Acapella Studio" / "Songs").is_dir()


def test_user_files_are_not_in_the_app_folder():
    app_dir = Path(prefs.__file__).resolve().parents[2]
    for folder in (prefs.songs_dir(), prefs.imports_dir()):
        assert app_dir not in folder.resolve().parents


# -- the app was called Strata for a while: nothing it kept may be orphaned ---------------------------
def test_settings_kept_under_strata_are_copied_over_once(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path))
    old = tmp_path / "Strata"
    (old / "assistant").mkdir(parents=True)
    (old / "assistant" / "thread.json").write_text("{}", encoding="utf-8")
    (old / "preferences.json").write_text(json.dumps({"shortcut_scheme": "Strata", "sample_rate": 44100}),
                                          encoding="utf-8")
    (tmp_path / "AcapellaStudio").mkdir()             # older still: Strata's copy wins
    here = prefs.settings_dir()
    assert here == tmp_path / "Acapella Studio"
    assert (here / "assistant" / "thread.json").exists()
    p = prefs.Preferences.load()
    assert p.shortcut_scheme == "Acapella Studio" and p.sample_rate == 44100
    assert (old / "preferences.json").exists()          # copied, not moved


def test_documents_strata_is_renamed_and_recent_songs_follow(monkeypatch, tmp_path):
    import json

    monkeypatch.delenv("ACAPELLA_SONGS_DIR", raising=False)
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    docs = tmp_path / "Documents"
    song = docs / "Strata" / "Songs" / "Silent Night.acapproj"
    song.mkdir(parents=True)
    (song / "song.acap").write_text("{}", encoding="utf-8")
    assert prefs.songs_dir() == docs / "Strata" / "Songs"          # not moved yet: still used
    cfg = prefs.settings_dir()
    cfg.mkdir(parents=True)
    (cfg / "preferences.json").write_text(json.dumps({"recent_projects": [str(song)]}), encoding="utf-8")

    moved = prefs.migrate_documents()
    assert moved == docs / "Acapella Studio"
    assert (docs / "Acapella Studio" / "Songs" / "Silent Night.acapproj" / "song.acap").exists()
    assert not (docs / "Strata").exists()
    assert prefs.songs_dir() == docs / "Acapella Studio" / "Songs"
    assert prefs.Preferences.load().recent_projects == [str(docs / "Acapella Studio" / "Songs" / "Silent Night.acapproj")]
    assert prefs.migrate_documents() is None                         # once


def test_documents_rename_leaves_an_existing_new_folder_alone(monkeypatch, tmp_path):
    monkeypatch.delenv("ACAPELLA_SONGS_DIR", raising=False)
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    (tmp_path / "Documents" / "Strata" / "Songs").mkdir(parents=True)
    (tmp_path / "Documents" / "Acapella Studio").mkdir()
    assert prefs.migrate_documents() is None
    assert (tmp_path / "Documents" / "Strata" / "Songs").is_dir()
    assert prefs.songs_dir() == tmp_path / "Documents" / "Acapella Studio" / "Songs"


def test_an_api_key_saved_under_strata_is_carried_over(monkeypatch):
    import sys
    import types

    from acapella.core import assistant

    store = {("Strata", assistant.KEYRING_USER): "sk-old"}
    fake = types.SimpleNamespace(get_password=lambda s, u: store.get((s, u)),
                                 set_password=lambda s, u, k: store.__setitem__((s, u), k))
    monkeypatch.setitem(sys.modules, "keyring", fake)
    assert assistant.get_api_key() == "sk-old"
    assert store[("Acapella Studio", assistant.KEYRING_USER)] == "sk-old"
