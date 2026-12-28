"""Set up AI features: resuming and checking downloads, stopping, and keeping the engine up to date."""
from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.error

import pytest

from acapella.core import ai_setup as S, from_recording as FR

DATA = bytes(range(256)) * 4000


@pytest.fixture
def entry():
    return {"path": "models/x/model.bin", "url": "https://example.invalid/model.bin", "size": len(DATA),
            "sha256": hashlib.sha256(DATA).hexdigest()}


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(S, "_pause", lambda cancel, attempt: None)


class Server:
    """Answers Range requests like a file host; ``cut`` ends the first answer early, ``ranges`` off ignores them."""

    def __init__(self, data=DATA, cut=0, ranges=True):
        self.data, self.cut, self.ranges, self.asked = data, cut, ranges, []

    def __call__(self, request, timeout=0):
        wanted = request.headers.get("Range")
        self.asked.append(wanted)
        start = int(wanted[6:-1]) if wanted and self.ranges else 0
        end = self.cut if self.cut and len(self.asked) == 1 else None
        answer = io.BytesIO(self.data[start:end])
        answer.status = 206 if start else 200
        return answer


def get(entry, root, server, cancel=None):
    S.fetch(entry, root, cancel or threading.Event(), lambda n: None, opener=server)
    return (root / entry["path"]).read_bytes()


def test_a_cut_off_download_carries_on_from_where_it_was(tmp_path, entry):
    server = Server(cut=300_000)
    assert get(entry, tmp_path, server) == DATA
    assert server.asked == [None, "bytes=300000-"]
    again = Server()
    get(entry, tmp_path, again)
    assert again.asked == []                              # already there


def test_a_server_that_cannot_resume_starts_over(tmp_path, entry):
    assert get(entry, tmp_path, Server(cut=300_000, ranges=False)) == DATA


def test_a_wrong_file_is_never_kept(tmp_path, entry):
    with pytest.raises(S.SetupError, match="damaged"):
        get(entry, tmp_path, Server(data=DATA[::-1]))
    assert not list((tmp_path / "models" / "x").iterdir())


def test_a_missing_file_is_reported(tmp_path, entry):
    def gone(request, timeout=0):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO())

    with pytest.raises(S.SetupError, match="404"):
        get(entry, tmp_path, gone)


def test_stopping_keeps_what_was_downloaded(tmp_path, entry):
    stop = threading.Event()
    stop.set()
    with pytest.raises(S.Cancelled):
        get(entry, tmp_path, Server(), stop)
    part = tmp_path / "models" / "x" / "model.bin.part"
    assert part.stat().st_size > 0 and not (tmp_path / entry["path"]).exists()


def test_the_list_of_files_is_pinned_and_checked():
    listed = S.files()
    assert listed
    for f in listed:
        assert f["url"].startswith("https://") and len(f["sha256"]) == 64 and f["size"] > 0
        assert not f["path"].startswith(("/", "..")) and "/main/" not in f["url"], f["url"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A set-up whose slow steps (Python, libraries, models) are pretend."""
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(S, "available", lambda: True)
    monkeypatch.setattr(S, "supported", lambda: None)
    monkeypatch.setattr(S, "nvidia", lambda: False)
    monkeypatch.setattr(S, "_free", lambda folder: 10**12)
    monkeypatch.setattr(S, "files", lambda: [])

    def libraries(root, gpu, cancel, tick):
        (root / ".venv").mkdir(exist_ok=True)

    monkeypatch.setattr(S, "install_libraries", libraries)
    monkeypatch.setattr(S, "_self_check", lambda root, cancel, tick: "cpu")
    before = FR.AI_DIR
    yield FR.setup_dir()
    FR.use_ai_dir(before)


def test_a_finished_set_up_is_used_at_once(home):
    seen = []
    assert S.run(lambda f, m: seen.append(f)) == home
    assert FR.AI_DIR == home and seen[-1] == 1.0 and seen == sorted(seen)
    assert S.installed() and not S.unfinished() and not S.outdated()
    assert (home / "core" / "omr.py").exists() and (home / "thirdparty" / "rmvpe").is_dir()


def test_an_unfinished_set_up_is_not_an_engine_and_carries_on(home, monkeypatch):
    def cut_off(*a):
        (home / ".venv").mkdir()
        raise S.SetupError("no network")

    monkeypatch.setattr(S, "install_libraries", cut_off)
    with pytest.raises(S.SetupError):
        S.run()
    assert S.unfinished() and S.wants_to_carry_on() and FR.is_engine_folder(home) is None
    S.stop_for_now()
    assert S.unfinished() and not S.wants_to_carry_on()   # the user's Stop is kept to


def test_a_full_disk_is_noticed_before_anything_is_downloaded(home, monkeypatch):
    monkeypatch.setattr(S, "_free", lambda folder: 10**9)
    with pytest.raises(S.SetupError, match="not enough room"):
        S.run()
    assert not home.exists()


def test_an_app_update_brings_new_code_and_keeps_voices(home, monkeypatch):
    S.run()
    (home / "voices" / "me").mkdir(parents=True)
    (home / "core" / "omr.py").write_text("old")
    assert not S.refresh_code()                           # the same version: nothing to do
    monkeypatch.setattr(S, "__version__", "99.0.0")
    assert S.refresh_code() and "Audiveris" in (home / "core" / "omr.py").read_text(encoding="utf-8")
    assert (home / "voices" / "me").is_dir()
    stamp = json.loads((home / S.STAMP).read_text())
    (home / S.STAMP).write_text(json.dumps({**stamp, "recipe": "other"}))
    assert S.outdated()


def test_a_graphics_card_that_does_not_work_falls_back_to_the_processor(home, monkeypatch):
    tried = []
    monkeypatch.setattr(S, "nvidia", lambda: True)
    monkeypatch.setattr(S, "install_libraries", lambda root, gpu, cancel, tick: (
        tried.append(gpu), (root / ".venv").mkdir(exist_ok=True)))

    def check(root, cancel, tick):
        if tried[-1]:
            raise S.SetupError("CUDA error")
        return "cpu"

    monkeypatch.setattr(S, "_self_check", check)
    S.run()
    assert tried == [True, False] and S.installed()
