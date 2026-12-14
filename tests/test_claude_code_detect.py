"""Finding the user's Claude Code: a check command must never reach Claude as a prompt.

A Claude Code too old to have ``auth`` reads ``claude auth status`` as a prompt and sends it to Claude on the
user's plan. Detection now reads ``--help`` first. Both CLIs here are fakes that record every call that is not
``--help`` / ``--version`` -- the calls that would have been prompts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import claude_code as CC  # noqa: E402



def _fake_cli(tmp_path: Path, name: str, version: str, has_auth: bool, signed_in: bool = True) -> list[str]:
    script = tmp_path / f"{name}.py"
    script.write_text(f'''
import json, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("{version} (Claude Code)"); sys.exit(0)
if args == ["--help"]:
    print("Usage: claude [options] [command] [prompt]\\n\\nCommands:\\n  doctor   Check health")
    if {has_auth!r}:
        print("  auth                                  Manage authentication")
    print("  update|upgrade   Check for updates"); sys.exit(0)
with open({str(tmp_path / "prompts.jsonl")!r}, "a") as f:
    f.write(json.dumps({{"cli": {name!r}, "args": args}}) + "\\n")
if {has_auth!r} and args == ["auth", "status"]:
    print(json.dumps({{"loggedIn": {signed_in!r}, "authMethod": "claude.ai"}}))
else:
    print("It looks like you typed 'auth' -- could you clarify?")   # what an old CLI does: a chat answer
''', encoding="utf-8")
    return [sys.executable, str(script)]


def _use(monkeypatch, clis: dict[str, list[str]]) -> None:
    monkeypatch.setattr(CC, "_candidates", lambda: [Path(n) for n in clis])
    monkeypatch.setattr(CC, "_command_for", lambda p: clis[str(p)])


def _prompts(tmp_path: Path) -> list[dict]:
    f = tmp_path / "prompts.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def test_an_old_cli_is_never_asked_auth_status(tmp_path):
    old = _fake_cli(tmp_path, "old", "2.1.39", has_auth=False)
    new = _fake_cli(tmp_path, "new", "2.1.334", has_auth=True)
    assert CC.has_auth_command(old) is False and CC.has_auth_command(new) is True
    assert CC.auth_status(old)["unsupported"]
    assert _prompts(tmp_path) == []                                   # nothing reached "Claude"


def test_the_newest_cli_that_can_check_is_chosen(tmp_path, monkeypatch):
    clis = {"old": _fake_cli(tmp_path, "old", "2.1.39", has_auth=False),
            "new": _fake_cli(tmp_path, "new", "2.1.334", has_auth=True)}
    _use(monkeypatch, clis)
    found = CC.find(refresh=True)
    assert found["version"] == "2.1.334" and "problem" not in found
    assert [p["cli"] for p in _prompts(tmp_path)] == ["new"]          # only the new one ran "auth status"


def test_a_newer_cli_without_auth_is_passed_over_not_prompted(tmp_path, monkeypatch):
    clis = {"odd": _fake_cli(tmp_path, "odd", "3.0.0", has_auth=False),
            "ok": _fake_cli(tmp_path, "ok", "2.1.334", has_auth=True, signed_in=False)}
    _use(monkeypatch, clis)
    found = CC.find(refresh=True)
    assert found["version"] == "2.1.334" and "not signed in" in found["problem"]
    assert all(p["cli"] == "ok" for p in _prompts(tmp_path))


def test_only_old_clis_say_update_and_send_nothing(tmp_path, monkeypatch):
    _use(monkeypatch, {"old": _fake_cli(tmp_path, "old", "2.1.39", has_auth=False)})
    found = CC.find(refresh=True)
    assert "too old" in found["problem"] and "claude update" in found["problem"]
    assert _prompts(tmp_path) == []
    CC._FOUND.clear()
