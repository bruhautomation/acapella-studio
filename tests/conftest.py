"""Shared test setup.

The important thing here is isolation: the app keeps machine-level preferences
(audio device, recent projects, practice defaults) in the user's app-data
folder, and a test run that constructs a Studio will happily write to the real
one. Running the suite must not disturb the user's actual setup, so every test
gets a throwaway config directory.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True, scope="session")
def _isolated_preferences():
    """Point preferences at a scratch folder for the whole run."""
    previous = os.environ.get("ACAPELLA_CONFIG_DIR")
    previous_songs = os.environ.get("ACAPELLA_SONGS_DIR")
    scratch = tempfile.mkdtemp(prefix="acapella-test-config-")
    os.environ["ACAPELLA_CONFIG_DIR"] = scratch
    os.environ["ACAPELLA_SONGS_DIR"] = str(Path(scratch) / "songs")   # never the real Documents/Acapella Studio
    try:
        yield scratch
    finally:
        for name, value in (("ACAPELLA_CONFIG_DIR", previous), ("ACAPELLA_SONGS_DIR", previous_songs)):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.fixture(autouse=True)
def _fresh_preferences(_isolated_preferences):
    """Each test starts from default preferences.

    The scratch folder is shared by the whole run, so a test that saves a
    preference (the default input, say) used to change what every later test on
    the same worker loaded -- which made a few tests fail depending on the order
    xdist happened to run them in.
    """
    for found in Path(_isolated_preferences).rglob("preferences.json"):
        try:
            found.unlink()
        except OSError:
            pass
    yield


@pytest.fixture(autouse=True)
def _no_audio_device():
    """Never open the interface from a test."""
    os.environ["ACAPELLA_NO_AUDIO"] = "1"
    yield
