"""The Claude assistant: its tools on a real song, the conversation loop against a stand-in for the Claude
API (no network, no key), threads on disk, extensions and the developer change log."""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    return tmp_path / "cfg"


@pytest.fixture()
def studio(cfg):
    from acapella.core.model import PartRole
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    s = Studio(Session.new("Assistant"))
    s.add_track("Alto", PartRole.ALTO)
    s.add_track("Bass", PartRole.BASS)
    yield s
    s.engine.close()


def test_run_python_edits_the_song_as_one_undo_step(studio):
    from acapella.core.assistant import Tools

    tools = Tools(studio)
    alto = next(t for t in studio.project.tracks if t.name == "Alto")
    out = tools.run("run_python", {"description": "Altos down and left",
                                   "code": "t = next(t for t in project.tracks if t.name == 'Alto')\n"
                                           "t.gain_db = -4.0\nt.pan = -0.3\nprint('ok')"})
    assert not out.is_error and out.changed and "ok" in out.text
    alto = next(t for t in studio.project.tracks if t.name == "Alto")
    assert (alto.gain_db, alto.pan) == (-4.0, -0.3)
    studio.undo()
    alto = next(t for t in studio.project.tracks if t.name == "Alto")
    assert (alto.gain_db, alto.pan) == (0.0, 0.0)         # one Ctrl+Z takes back the whole request


def test_run_python_reports_errors_and_results(studio):
    from acapella.core.assistant import Tools

    tools = Tools(studio)
    bad = tools.run("run_python", {"description": "x", "code": "1/0"})
    assert bad.is_error and "ZeroDivisionError" in bad.text and not bad.changed
    good = tools.run("run_python", {"description": "count", "code": "result = len(project.tracks)"})
    assert not good.is_error and "result = " in good.text


def test_the_user_can_be_asked_before_code_runs(studio):
    from acapella.core.assistant import Tools

    asked = []
    tools = Tools(studio, confirm=lambda title, detail: asked.append(detail) or False, confirm_code=lambda: True)
    out = tools.run("run_python", {"description": "Mute everything", "code": "for t in project.tracks: t.mute = True"})
    assert out.is_error and "declined" in out.text and asked
    assert not any(t.mute for t in studio.project.tracks)


def test_overview_and_source_tools(studio):
    from acapella.core.assistant import Tools

    tools = Tools(studio)
    view = json.loads(tools.run("project_overview", {}).text)
    assert [t["name"] for t in view["tracks"]][-2:] == ["Alto", "Bass"] and view["key"]
    src = tools.run("read_app_source", {"path": "acapella/core/studio.py", "start_line": 1, "end_line": 3})
    assert src.text.startswith("1: ")
    hits = tools.run("search_app_source", {"pattern": r"def export_mix", "glob": "acapella/core/*.py"})
    assert "acapella/core/studio.py:" in hits.text
    outside = tools.run("read_app_source", {"path": "../../Windows/win.ini"})
    assert outside.is_error and "outside" in outside.text


def test_an_extension_is_loaded_at_once_kept_for_next_time_and_logged_for_the_developer(studio, cfg):
    from acapella.core import assistant as A

    tools = A.Tools(studio)
    code = ('"""Marks the studio, to prove register ran."""\n'
            "def register(window, studio):\n    studio.claude_test_mark = getattr(studio, 'claude_test_mark', 0) + 1\n")
    out = tools.run("install_extension", {"name": "test_mark", "description": "A test hook.", "code": code})
    assert not out.is_error and studio.claude_test_mark == 1
    log = A.changelog_path().read_text(encoding="utf-8")
    assert "test_mark" in log and "def register" in log and "A test hook." in log
    assert A.load_extensions(None, studio) == [] and studio.claude_test_mark == 2      # as at next start
    assert "test_mark" in tools.run("list_extensions", {}).text
    bad = tools.run("install_extension", {"name": "Bad Name", "description": "", "code": ""})
    assert bad.is_error
    broken = tools.run("install_extension", {"name": "broken", "description": "d", "code": "def register(:"})
    assert broken.is_error and "syntax" in broken.text
    assert not tools.run("remove_extension", {"name": "test_mark"}).is_error
    assert not (A.extensions_dir() / "test_mark.py").exists()


def test_invalid_tool_input_is_caught_before_anything_runs():
    from acapella.core.assistant import validate_input

    assert validate_input("run_python", {"description": "x"}) == "missing 'code'"
    assert validate_input("run_python", {"description": "x", "code": 3}) == "'code' should be a string"
    assert validate_input("nope", {}) is not None
    assert validate_input("project_overview", {}) is None


# ----------------------------------------------------------------------------- the conversation loop
class _Block(SimpleNamespace):
    def to_dict(self):
        return {k: v for k, v in vars(self).items()}


class _Stream:
    def __init__(self, message, texts):
        self.message, self.texts = message, texts

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        for t in self.texts:
            yield SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=t))

    def get_final_message(self):
        return self.message


class FakeClient:
    """Plays back scripted replies and records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kw):
        self.requests.append(json.loads(json.dumps(kw["messages"], default=str)))
        assert kw["model"] == "claude-opus-5-5" and kw["fallbacks"] == "default"
        content, stop, texts = self.replies.pop(0)
        return _Stream(SimpleNamespace(content=content, stop_reason=stop), texts)


def test_a_request_runs_its_tools_and_the_thread_is_kept(studio, cfg):
    from acapella.core.assistant import Assistant, Thread, list_threads

    client = FakeClient([
        ([_Block(type="text", text="Turning the bass up."),
          _Block(type="tool_use", id="tu1", name="run_python",
                 input={"description": "Bass up 3 dB",
                        "code": "next(t for t in project.tracks if t.name == 'Bass').gain_db = 3.0"})],
         "tool_use", ["Turning the bass up."]),
        ([_Block(type="text", text="Done: bass +3 dB.")], "end_turn", ["Done: bass +3 dB."]),
    ])
    events = []
    a = Assistant(studio, client=client)
    th = Thread()
    a.send(th, "bring the bass up 3 dB", lambda k, v: events.append((k, v)))
    assert next(t for t in studio.project.tracks if t.name == "Bass").gain_db == 3.0
    kinds = [k for k, _ in events]
    assert kinds[-1] == "done" and "tool" in kinds and "error" not in kinds
    # the second request carried the tool result, answering the call by its id
    second = client.requests[1]
    assert second[-1]["role"] == "user" and second[-1]["content"][0]["tool_use_id"] == "tu1"
    assert [m["role"] for m in th.messages] == ["user", "assistant", "user", "assistant"]
    again = next(t for t in list_threads() if t.id == th.id)
    assert again.title == "bring the bass up 3 dB" and again.transcript[-1]["who"] == "claude"


def test_bad_input_and_a_cut_off_call_are_answered_not_run(studio, cfg):
    from acapella.core.assistant import Assistant, Thread

    client = FakeClient([
        ([_Block(type="tool_use", id="a", name="run_python", input={"description": "x"})], "tool_use", []),
        ([_Block(type="tool_use", id="b", name="run_python",
                 input={"description": "x", "code": "project.tracks.clear()"})], "max_tokens", []),
        ([_Block(type="text", text="ok")], "end_turn", ["ok"]),
    ])
    th = Thread()
    Assistant(studio, client=client).send(th, "go", lambda k, v: None)
    assert studio.project.tracks                                   # the cut-off call never ran
    results = [m for m in th.messages if m["role"] == "user" and isinstance(m["content"], list)]
    assert "INVALID_INPUT" in results[0]["content"][0]["content"]
    assert "cut off" in results[1]["content"][0]["content"]


def test_stopping_closes_the_open_call_so_the_thread_can_continue(studio, cfg):
    from acapella.core.assistant import Assistant, Thread

    cancel = threading.Event()
    client = FakeClient([([_Block(type="tool_use", id="c", name="project_overview", input={})], "tool_use", [])])
    a = Assistant(studio, client=client, call_main=lambda fn: (cancel.set(), fn())[1])
    th = Thread()
    events = []
    a.send(th, "look", lambda k, v: events.append((k, v)), cancel)
    assert ("error", "Stopped.") in events
    # every tool_use in the history has its tool_result
    uses = {b["id"] for m in th.messages if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"}
    answered = {b["tool_use_id"] for m in th.messages if m["role"] == "user" and isinstance(m["content"], list)
                for b in m["content"]}
    assert uses <= answered


def test_without_credentials_the_message_says_where_to_set_the_key(studio, cfg, monkeypatch):
    import anthropic

    from acapella.core.assistant import Assistant, Thread

    class NoKey:
        beta = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: (_ for _ in ()).throw(
            anthropic.AnthropicError("Could not resolve authentication method"))))

    events = []
    th = Thread()
    Assistant(studio, client=NoKey()).send(th, "hi", lambda k, v: events.append((k, v)))
    assert any(k == "error" and "Claude settings" in v for k, v in events)
    assert th.messages == []                       # the unsent message is not left to be sent twice


# ----------------------------------------------------------------------------- your subscription, via Claude Code
def test_the_subscription_route_runs_claude_code_with_only_the_apps_tools(studio, cfg, tmp_path, monkeypatch):
    """A stand-in for the Claude Code CLI (tests/fake_claude_code.py) starts the app's MCP server and edits
    the song through it, just as the real one does; the conversation continues with --resume."""
    from acapella.core import claude_code as CC
    from acapella.core.assistant import Settings, Thread

    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CC_RECORD", str(record))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-reach-claude-code")
    fake = [sys.executable, str(Path(__file__).with_name("fake_claude_code.py"))]
    a = CC.ClaudeCodeAssistant(studio, settings=Settings(model="claude-opus-5-5", effort="xhigh"), command=fake)
    th = Thread()
    events = []
    a.send(th, "please mute Alto", lambda k, v: events.append((k, v)))
    assert next(t for t in studio.project.tracks if t.name == "Alto").mute
    assert ("tool_done", "changed the song") in events and not [e for e in events if e[0] == "error"]
    assert "Alto muted." in "".join(v for k, v in events if k == "text")
    assert th.claude_code_session == "sess-1" and th.transcript[-1]["text"] == "Alto muted."
    studio.undo()
    assert not next(t for t in studio.project.tracks if t.name == "Alto").mute

    a.send(th, "now mute Bass", lambda k, v: None)
    calls = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    first, second = calls[0]["args"], calls[1]["args"]
    assert "--resume" not in first and second[second.index("--resume") + 1] == "sess-1"
    assert first[first.index("--tools") + 1] == "" and "--strict-mcp-config" in first
    assert first[first.index("--permission-mode") + 1] == "dontAsk"
    assert first[first.index("--effort") + 1] == "high" and first[first.index("--model") + 1] == "opus"
    assert set(first[first.index("--allowedTools") + 1].split(",")) == {
        f"mcp__acapella__{t['name']}" for t in __import__("acapella.core.assistant", fromlist=["TOOLS"]).TOOLS}
    assert not any(c["api_key_present"] for c in calls)        # the plan is used, never an API key
    assert next(t for t in studio.project.tracks if t.name == "Bass").mute


def test_the_bridge_refuses_a_caller_without_the_token(studio):
    import socket

    from acapella.core import claude_code as CC
    from acapella.core.assistant import Tools

    bridge = CC.Bridge(Tools(studio), lambda fn: fn())
    try:
        with socket.create_connection(("127.0.0.1", bridge.port), timeout=5) as s:
            s.sendall(b'{"token": "wrong", "name": "run_python", "input": {"description": "x", "code": "1"}}\n')
            reply = json.loads(s.makefile().readline())
        assert reply["is_error"] and bridge.calls == []
    finally:
        bridge.close()
