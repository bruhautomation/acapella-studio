"""Machine-level preferences: the audio setup should outlive a session."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.prefs import Preferences, settings_path  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    yield


def test_defaults_when_nothing_is_stored():
    prefs = Preferences.load()
    assert prefs.sample_rate == 48000
    assert prefs.input_device == ""
    assert not prefs.audio_configured


def test_a_round_trip_through_disk():
    prefs = Preferences.load()
    prefs.input_device = "Focusrite USB ASIO  [ASIO, 2 ch]"
    prefs.sample_rate = 96000
    prefs.block_size = 128
    prefs.latency_mode = "manual"
    prefs.input_latency_samples = 1234
    assert prefs.save()
    assert settings_path().exists()

    again = Preferences.load()
    assert again.input_device == prefs.input_device
    assert again.sample_rate == 96000
    assert again.block_size == 128
    assert again.latency_mode == "manual"
    assert again.input_latency_samples == 1234


def test_a_damaged_file_falls_back_to_defaults():
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ this is not json", encoding="utf-8")
    assert Preferences.load().sample_rate == 48000


def test_unknown_keys_from_a_newer_build_are_ignored():
    import json

    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"sample_rate": 44100, "from_the_future": 1}), encoding="utf-8")
    prefs = Preferences.load()
    assert prefs.sample_rate == 44100
    assert not hasattr(prefs, "from_the_future")


def test_preferences_override_what_a_song_was_saved_with(tmp_path):
    prefs = Preferences.load()
    prefs.input_device = "This Machine In"
    prefs.output_device = "This Machine Out"
    prefs.sample_rate = 44100
    prefs.save()

    # A song saved elsewhere, on someone else's interface.
    session = Session.new("Borrowed")
    session.project.settings.input_device = "Some Other Interface"
    session.project.settings.sample_rate = 192000
    folder = session.save(tmp_path / "Borrowed")

    studio = Studio(Session.open(folder.parent))
    assert studio.project.settings.input_device == "This Machine In"
    assert studio.project.settings.sample_rate == 44100


def test_opening_a_project_re_applies_the_machine_audio(tmp_path):
    prefs = Preferences.load()
    prefs.input_device = "Mine"
    prefs.save()

    first = Session.new("A")
    folder = first.save(tmp_path / "A")

    studio = Studio(Session.new("B"))
    studio.project.settings.input_device = "Something else"
    studio.open_project(folder.parent)
    assert studio.project.settings.input_device == "Mine"


def test_saving_a_project_remembers_the_setup(tmp_path):
    studio = Studio(Session.new("Remember"))
    studio.project.settings.input_device = "Chosen In"
    studio.project.settings.block_size = 64
    studio.project.settings.count_in_bars = 4
    studio.save_project(tmp_path / "Remember")

    again = Preferences.load()
    assert again.input_device == "Chosen In"
    assert again.block_size == 64
    assert again.count_in_bars == 4


def test_recent_projects_are_tracked_most_recent_first(tmp_path):
    prefs = Preferences.load()
    for name in ("one", "two", "three"):
        prefs.note_project(tmp_path / name)
    assert [Path(p).name for p in prefs.recent_projects] == ["three", "two", "one"]

    prefs.note_project(tmp_path / "two")
    assert [Path(p).name for p in prefs.recent_projects] == ["two", "three", "one"]

    (tmp_path / "two").mkdir()
    assert [Path(p).name for p in prefs.existing_recent()] == ["two"]


def test_a_new_song_inherits_the_practice_defaults(tmp_path):
    prefs = Preferences.load()
    prefs.count_in_bars = 3
    prefs.guide_gain_db = -6.0
    prefs.click_enabled = False
    prefs.save()

    studio = Studio(Session.new("first"))
    studio.new_project("second")
    assert studio.project.settings.count_in_bars == 3
    assert studio.project.settings.guide_gain_db == -6.0
    assert not studio.project.settings.click_enabled


def test_the_test_suite_cannot_reach_the_real_preferences_file():
    """A regression guard: test runs once polluted the user's own settings.

    conftest.py redirects the config directory for the whole session, so this
    asserts the redirection is actually in force rather than trusting it.
    """
    import os

    from acapella.core.prefs import settings_path

    configured = os.environ.get("ACAPELLA_CONFIG_DIR", "")
    assert configured, "conftest should isolate the config directory"

    real = Path(os.environ.get("APPDATA", "")) / "Acapella Studio"
    here = settings_path().parent
    assert here != real, "preferences must not point at the real app-data folder"
    assert str(here).startswith(configured)


def test_recent_projects_drops_entries_that_no_longer_exist(tmp_path):
    prefs = Preferences.load()
    gone = tmp_path / "deleted.acapproj"
    here = tmp_path / "kept.acapproj"
    here.mkdir()
    prefs.note_project(gone)
    prefs.note_project(here)
    assert len(prefs.recent_projects) == 2
    assert [Path(p).name for p in prefs.existing_recent()] == ["kept.acapproj"]
