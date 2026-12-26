"""The notes the release workflow publishes (packaging/release_notes.py)."""
import importlib.util
from pathlib import Path

import pytest

from acapella.version import __version__

spec = importlib.util.spec_from_file_location(
    "release_notes", Path(__file__).resolve().parents[1] / "packaging" / "release_notes.py")
release_notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_notes)


def test_wrapped_lines_are_joined_and_other_versions_left_out():
    text = "# Changelog\n\n## 1.1.0 (today)\n\n**New.** One\ntwo.\n\n**Fixes.**\n- a\n  b\n- c\n\n## 1.0.0\n\nold\n"
    notes = release_notes.notes("1.1.0", text)
    assert notes.startswith("**New.** One two.\n\n**Fixes.**\n- a b\n- c\n\n**Download:**")
    assert "old" not in notes and "AcapellaStudio-1.1.0-setup.exe" in notes


def test_a_version_without_a_section_is_refused():
    with pytest.raises(SystemExit):
        release_notes.notes("9.9.9", "## 1.0.0\n\nold\n")


def test_this_version_has_notes():
    assert __version__ in release_notes.notes()
