"""The installed app finds the ai/ engine outside its own folder (the installer leaves it out)."""
from pathlib import Path

from acapella.core import from_recording as FR


def _engine(folder: Path) -> Path:
    (folder / "core").mkdir(parents=True)
    (folder / ".venv").mkdir()
    return folder


def test_env_override_wins(tmp_path, monkeypatch):
    eng = _engine(tmp_path / "elsewhere" / "ai")
    monkeypatch.setenv("ACAPELLA_AI_DIR", str(eng))
    assert FR.find_ai_dir() == eng


def test_chosen_folder_is_kept_in_preferences(tmp_path, monkeypatch):
    from acapella.core.prefs import Preferences

    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("ACAPELLA_AI_DIR", raising=False)
    eng = _engine(tmp_path / "Acapella Studio" / "ai")
    prefs = Preferences.load()
    prefs.ai_engine_dir = str(eng)
    prefs.save()
    assert FR.ai_candidates()[0] == eng


def test_frozen_app_reads_the_build_location(tmp_path, monkeypatch):
    eng = _engine(tmp_path / "src" / "ai")
    app = tmp_path / "Programs" / "Acapella Studio" / "_internal"
    app.mkdir(parents=True)
    (app / FR.BUILT_FROM_FILE).write_text(str(eng), encoding="utf-8")
    monkeypatch.delenv("ACAPELLA_AI_DIR", raising=False)
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(FR, "APP_DIR", app)
    monkeypatch.setattr(FR.sys, "frozen", True, raising=False)
    monkeypatch.setattr(FR.sys, "executable", str(app.parent / "AcapellaStudio.exe"))
    assert FR.find_ai_dir() == eng
    assert "not in the Acapella Studio installer" in FR.not_installed_message()


def test_choosing_the_strata_folder_finds_ai_inside(tmp_path):
    eng = _engine(tmp_path / "Acapella Studio" / "ai")
    assert FR.is_engine_folder(tmp_path / "Acapella Studio") == eng
    assert FR.is_engine_folder(tmp_path) is None


def test_use_ai_dir_updates_the_voice_modules(tmp_path, monkeypatch):
    from acapella.core import ai_voice as AV

    old = FR.AI_DIR
    try:
        FR.use_ai_dir(tmp_path)
        assert AV.AI_DIR == tmp_path and AV.VOICES == tmp_path / "voices"
    finally:
        FR.use_ai_dir(old)
