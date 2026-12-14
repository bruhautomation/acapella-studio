"""The updater: which release is newer, which file installs it, and that nothing unchecked is ever run."""
from __future__ import annotations

import hashlib
import io
import json
import urllib.error

import pytest

from acapella.core import updates as U


def release_json(tag="v9.9.0", assets=("AcapellaStudio-9.9.0-setup.exe", "SHA256SUMS.txt",
                                       "AcapellaStudio-9.9.0.dmg")):
    return {"tag_name": tag, "name": f"Acapella Studio {tag}", "body": "## What's new\n- things",
            "html_url": f"https://github.com/x/y/releases/tag/{tag}",
            "assets": [{"name": a, "browser_download_url": f"https://example.invalid/{a}", "size": 3}
                       for a in assets]}


def test_versions_compare_as_numbers():
    assert U.is_newer("v0.10.0", "0.9.9")
    assert U.is_newer("0.2.0", "0.1.9")
    assert not U.is_newer("v0.2.0", "0.2.0")
    assert U.is_newer("0.2.0", "0.2.0-beta.1") and not U.is_newer("0.2.0-beta.1", "0.2.0")


def test_check_finds_a_newer_release_and_its_installer():
    rel = U.check(fetch=lambda url: json.dumps(release_json()).encode())
    assert rel is not None and rel.version == "9.9.0" and "things" in rel.notes
    assert rel.installer("win32").name.endswith("-setup.exe")
    assert rel.installer("darwin").name.endswith(".dmg")
    assert rel.installer("linux") is None
    assert U.check(fetch=lambda url: json.dumps(release_json("v0.0.1")).encode()) is None


def test_no_release_yet_is_not_an_error():
    def missing(url):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO())

    assert U.latest_release(fetch=missing) is None

    def offline(url):
        raise OSError("no network")

    with pytest.raises(U.UpdateError):
        U.latest_release(fetch=offline)


def test_an_installer_without_a_matching_checksum_is_refused(tmp_path, monkeypatch):
    payload = b"installer bytes"
    rel = U.parse_release(release_json())
    exe = rel.installer("win32")
    good = hashlib.sha256(payload).hexdigest()

    class Resp(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(U.urllib.request, "urlopen", lambda req, timeout=0: Resp(payload))
    sums = f"{good}  {exe.name}\n".encode()
    path = U.download(rel, exe, tmp_path / "a", fetch=lambda url: sums)
    assert path.read_bytes() == payload

    bad = f"{'0' * 64}  {exe.name}\n".encode()
    with pytest.raises(U.UpdateError):
        U.download(rel, exe, tmp_path / "b", fetch=lambda url: bad)
    assert not (tmp_path / "b" / exe.name).exists()           # deleted, never run

    no_sums = U.parse_release(release_json(assets=("AcapellaStudio-9.9.0-setup.exe",)))
    with pytest.raises(U.UpdateError):
        U.download(no_sums, no_sums.installer("win32"), tmp_path / "c", fetch=lambda url: sums)


def test_the_installer_runs_silently_and_restarts_the_app(tmp_path):
    cmd = U.installer_command(tmp_path / "setup.exe")
    assert "/SILENT" in cmd and "/UPDATE=1" in cmd


def test_the_changelog_has_this_version():
    from acapella.version import __version__

    assert U.changes_for(__version__).startswith(f"## {__version__}")
    text = "## 0.3.0\n- c\n## 0.2.0 (x)\n- b\n## 0.1.0\n- a\n"
    assert U.changes_for("0.2.0", text) == "## 0.2.0 (x)\n- b"
    assert U.changes_for("0.9.0", text) == ""


def test_whats_new_shows_once_after_an_update_only(monkeypatch):
    from types import SimpleNamespace

    from acapella.ui import updates_ui

    shown = []
    monkeypatch.setattr(updates_ui, "show_whats_new", lambda w, v=None: shown.append(v) or "dialog")
    prefs = SimpleNamespace(last_run_version="", save=lambda: True)
    window = SimpleNamespace(studio=SimpleNamespace(prefs=prefs))
    updates_ui.show_whats_new_once(window)                   # first run ever: nothing
    assert shown == [] and prefs.last_run_version
    prefs.last_run_version = "0.0.1"
    updates_ui.show_whats_new_once(window)                   # updated: once
    updates_ui.show_whats_new_once(window)
    assert len(shown) == 1
