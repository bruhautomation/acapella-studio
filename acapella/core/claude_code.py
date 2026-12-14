"""Claude on your Pro / Max subscription: the assistant's requests run in your own Claude Code.

Anthropic does not let other apps take a claude.ai login (or route requests through Pro / Max credentials),
and this app never reads, stores or passes on one. What its documentation does describe is scripting the
Claude Code program yourself (``claude -p``, "headless mode"); Claude Code is signed in with your own
subscription, so usage counts against your plan like any Claude Code use. So:

* the app starts your installed, unmodified Claude Code for each request, headless, with the request on
  stdin and its answer streamed back as JSON lines (``--output-format stream-json``);
* the conversation continues from turn to turn with ``--resume <session id>``;
* Claude Code's own tools (shell, file editing) are switched off (``--tools ""``); the only tools it has are
  the app's own (core/assistant.py TOOLS), served by a small MCP server (core/claude_code_mcp.py) that
  Claude Code starts and that hands each call to the running app over a localhost socket guarded by a
  one-time token. ``--strict-mcp-config`` keeps any other MCP servers out, and ``dontAsk`` refuses
  anything not on the allowed list.

Any ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN is removed from Claude Code's environment, because Claude
Code would otherwise bill the API instead of using the subscription.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from . import assistant as A
from .prefs import settings_dir

SERVER_NAME = "acapella"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CLI_EFFORTS = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
CLI_MODELS = {"claude-opus-5-5": "opus", "claude-sonnet-5-5": "sonnet", "claude-haiku-5-5": "haiku"}


# ============================================================================ finding Claude Code
def _clean_env() -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        env.pop(key, None)        # with either set, Claude Code bills the API instead of the subscription
    return env


def _command_for(path: Path) -> list[str] | None:
    """How to run one installed Claude Code. An npm install on Windows is a .cmd shim around a Node
    script; going through cmd.exe would mangle a long multi-line argument, so run the script itself."""
    if path.suffix.lower() in (".cmd", ".ps1", ""):
        package = path.parent / "node_modules" / "@anthropic-ai" / "claude-code"
        cli = package / "cli.js"
        if cli.exists():
            node = shutil.which("node")
            return [node, str(cli)] if node else None
        native = package / "bin" / ("claude.exe" if os.name == "nt" else "claude")
        if native.exists():          # newer npm releases ship the native binary instead of cli.js
            return [str(native)]
        if path.suffix == "" and os.access(path, os.X_OK):
            return [str(path)]
        return None
    return [str(path)]


def _candidates() -> list[Path]:
    home = Path.home()
    found: list[Path] = []
    for name in ("claude", "claude.cmd", "claude.exe"):
        p = shutil.which(name)
        if p:
            found.append(Path(p))
    found += [home / ".local" / "bin" / "claude.exe", home / ".local" / "bin" / "claude",
              Path(os.environ.get("APPDATA", "")) / "npm" / "claude.cmd",
              home / ".claude" / "local" / "claude", Path("/usr/local/bin/claude"), Path("/opt/homebrew/bin/claude")]
    seen, out = set(), []
    for p in found:
        key = str(p).lower()
        if key not in seen and p.exists():
            seen.add(key)
            out.append(p)
    return out


def _version(cmd: list[str]) -> tuple[int, ...]:
    try:
        out = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=30, env=_clean_env(),
                             creationflags=NO_WINDOW).stdout
        m = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
        return tuple(int(x) for x in m.groups()) if m else ()
    except Exception:  # noqa: BLE001
        return ()


def has_auth_command(cmd: list[str]) -> bool:
    """Whether this Claude Code has the ``auth`` subcommand, read from ``--help`` (which never reaches Claude).

    An older CLI has no ``auth``: given ``auth status`` it takes the words as a *prompt* and sends them to
    Claude on the user's plan -- a request nobody asked for, and its chat answer then reads as "not signed
    in". So nothing but ``--help`` and ``--version`` is ever run before this says yes."""
    try:
        out = subprocess.run(cmd + ["--help"], capture_output=True, text=True, timeout=30, env=_clean_env(),
                             creationflags=NO_WINDOW, encoding="utf-8", errors="replace").stdout
    except Exception:  # noqa: BLE001
        return False
    commands = out.split("Commands:", 1)[1] if "Commands:" in out else ""
    return re.search(r"^\s{1,8}auth(?:\s|$)", commands, re.M) is not None


def auth_status(cmd: list[str]) -> dict:
    """``claude auth status``: {"loggedIn", "authMethod", "subscriptionType", ...} or {"error": ...}.
    A CLI without the ``auth`` subcommand is never asked (see :func:`has_auth_command`): {"unsupported": True}."""
    if not has_auth_command(cmd):
        return {"error": "this Claude Code has no 'auth status' (too old)", "unsupported": True}
    try:
        out = subprocess.run(cmd + ["auth", "status"], capture_output=True, text=True, timeout=40,
                             env=_clean_env(), creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
        return json.loads(out.stdout)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


_FOUND: dict[str, Any] = {}
#: A "problem" answer is reused only this long: the user may sign in or install
#: meanwhile, and used to stay "not signed in" until a restart.
PROBLEM_TTL = 60.0
_FOUND_AT = 0.0


def find(refresh: bool = False) -> dict:
    """The Claude Code to use: the newest installed one that is signed in.
    {"cmd": [...], "version": "2.1.85", "status": {...}} or {"problem": "..."}."""
    global _FOUND, _FOUND_AT
    cached = _FOUND
    if cached and not refresh and ("problem" not in cached or time.monotonic() - _FOUND_AT < PROBLEM_TTL):
        return cached
    # Built in a dict of its own and swapped in whole: worker threads call this
    # too, and clearing then refilling the shared one let a reader see it half made.
    out = _find()
    _FOUND, _FOUND_AT = out, time.monotonic()
    return out


def _find() -> dict:
    _FOUND: dict[str, Any] = {}
    found = []
    for path in _candidates():
        cmd = _command_for(path)
        if not cmd:
            continue
        ver = _version(cmd)
        if ver:
            found.append((ver, cmd))
    if not found:
        _FOUND["problem"] = ("Claude Code is not installed. Install it (see claude.com/claude-code), run "
                             "claude  once in a terminal and sign in with your Claude Pro or Max account.")
        return _FOUND
    # Newest first; a CLI too old to say whether it is signed in is passed over for one that can.
    found.sort(key=lambda x: x[0], reverse=True)
    chosen = None
    for ver, cmd in found:
        status = auth_status(cmd)
        if not status.get("unsupported"):
            chosen = (cmd, ver, status)
            break
    if chosen is None:
        ver, cmd = found[0]
        _FOUND.update(cmd=cmd, version=".".join(map(str, ver)), status={"unsupported": True})
        _FOUND["problem"] = (f"Claude Code {_FOUND['version']} is too old for Acapella Studio to check that it is signed "
                             "in. Update it (run  claude update  in a terminal), then sign in if asked.")
        return _FOUND
    cmd, ver, status = chosen
    _FOUND.update(cmd=cmd, version=".".join(map(str, ver)), status=status)
    if not status.get("loggedIn"):
        _FOUND["problem"] = ("Claude Code is installed but not signed in. Open a terminal, run  claude  and "
                             "sign in with your Claude Pro or Max account (or run  claude auth login).")
    return _FOUND


def describe(found: dict) -> str:
    if "problem" in found:
        return found["problem"]
    s = found.get("status", {})
    plan = s.get("subscriptionType") or s.get("authMethod") or "signed in"
    return f"Claude Code {found['version']}, signed in ({plan} plan{', ' + s['email'] if s.get('email') else ''})."


# ============================================================================ the app's side of the bridge
class Bridge:
    """A localhost socket the MCP server sends tool calls to; each runs in the app (on the GUI thread)."""

    def __init__(self, tools: A.Tools, call_main: Callable[[Callable[[], Any]], Any]) -> None:
        self.tools = tools
        self.call_main = call_main
        self.token = secrets.token_hex(16)
        self.changed = False
        self.calls: list[str] = []
        bridge = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                try:
                    req = json.loads(self.rfile.readline().decode("utf-8"))
                except ValueError:
                    return
                if not secrets.compare_digest(str(req.get("token", "")), bridge.token):
                    self.wfile.write(b'{"text": "not allowed", "is_error": true}\n')
                    return
                name, data = req.get("name", ""), req.get("input") or {}
                problem = A.validate_input(name, data)
                if problem:
                    out = A.ToolOutcome(f"Invalid input: {problem}", is_error=True)
                else:
                    bridge.calls.append(name)
                    out = bridge.call_main(lambda: bridge.tools.run(name, dict(data)))
                    bridge.changed = bridge.changed or out.changed
                self.wfile.write((json.dumps({"text": out.text, "is_error": out.is_error}) + "\n").encode("utf-8"))

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True, name="claude-bridge").start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


# ============================================================================ the conversation
class ClaudeCodeAssistant:
    """Same interface as assistant.Assistant (``send``, ``settings``, ``reset_client``), run through Claude
    Code on the user's subscription."""

    def __init__(self, studio, window=None, settings: A.Settings | None = None,
                 call_main: Callable[[Callable[[], Any]], Any] = lambda fn: fn(),
                 confirm: Callable[[str, str], bool] | None = None, command: list[str] | None = None) -> None:
        self.settings = settings or A.Settings()
        self.call_main = call_main
        self.tools = A.Tools(studio, window, confirm, lambda: self.settings.confirm_code)
        self.command = command
        self.proc: subprocess.Popen | None = None

    def reset_client(self) -> None:
        self.command = None

    def _cmd(self) -> list[str]:
        if self.command:
            return self.command
        found = find()
        if "problem" in found:
            raise RuntimeError(found["problem"])
        return found["cmd"]

    def build_args(self, thread: A.Thread, bridge: Bridge, work: Path) -> list[str]:
        # Packaged (PyInstaller), sys.executable is Acapella Studio itself and there is no .py file: main.py
        # runs the server when given --claude-code-mcp.
        frozen = getattr(sys, "frozen", False)
        server = {"command": sys.executable,
                  "args": ["--claude-code-mcp"] if frozen else [str(Path(__file__).with_name("claude_code_mcp.py"))],
                  "env": {"ACAPELLA_BRIDGE_PORT": str(bridge.port), "ACAPELLA_BRIDGE_TOKEN": bridge.token,
                          "ACAPELLA_APP_DIR": str(A.APP_DIR)}}
        config = work / "mcp.json"
        config.write_text(json.dumps({"mcpServers": {SERVER_NAME: server}}), encoding="utf-8")
        allowed = ",".join(f"mcp__{SERVER_NAME}__{t['name']}" for t in A.TOOLS)
        args = ["-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                "--mcp-config", str(config), "--strict-mcp-config", "--tools", "",
                "--allowedTools", allowed, "--permission-mode", "dontAsk",
                "--append-system-prompt", CLAUDE_CODE_PROMPT + A.SYSTEM_PROMPT,
                "--effort", CLI_EFFORTS.get(self.settings.effort, "medium")]
        model = CLI_MODELS.get(self.settings.model, self.settings.model)
        if model:
            args += ["--model", model]
        if thread.claude_code_session:
            args += ["--resume", thread.claude_code_session]
        return args

    def send(self, thread: A.Thread, text: str, on_event: Callable[[str, str], None],
             cancel: threading.Event | None = None, max_rounds: int = 40) -> None:
        cancel = cancel or threading.Event()
        thread.transcript.append({"who": "you", "text": text})
        if thread.title == "New conversation":
            thread.title = text.strip().splitlines()[0][:60] or thread.title
        reply: list[str] = []
        bridge = None
        try:
            cmd = self._cmd()
            bridge = Bridge(self.tools, self.call_main)
            work = settings_dir() / "assistant" / "claude-code"
            work.mkdir(parents=True, exist_ok=True)
            self.proc = subprocess.Popen(
                cmd + self.build_args(thread, bridge, work), cwd=str(work), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_clean_env(), creationflags=NO_WINDOW,
                text=True, encoding="utf-8", errors="replace")
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(text)
            self.proc.stdin.close()
            stopper = threading.Thread(target=self._watch_cancel, args=(cancel,), daemon=True)
            stopper.start()
            # stderr is read on its own thread: with --verbose it can fill the pipe,
            # and then the CLI blocks writing it while this blocks reading stdout.
            err_lines: list[str] = []
            proc_err = self.proc.stderr
            drain = threading.Thread(target=lambda: err_lines.extend(proc_err or ()), daemon=True)
            drain.start()
            result = None
            seen_tools: set[str] = set()
            for line in self.proc.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("type")
                if ev.get("session_id"):
                    thread.claude_code_session = ev["session_id"]
                if kind == "stream_event":
                    delta = (ev.get("event") or {}).get("delta") or {}
                    if delta.get("type") == "text_delta":
                        reply.append(delta.get("text", ""))
                        on_event("text", delta.get("text", ""))
                    elif delta.get("type") == "thinking_delta":
                        on_event("thinking", "")
                elif kind == "assistant":
                    for block in (ev.get("message") or {}).get("content") or []:
                        if block.get("type") == "tool_use" and block.get("id") not in seen_tools:
                            seen_tools.add(block.get("id"))
                            name = str(block.get("name", "")).removeprefix(f"mcp__{SERVER_NAME}__")
                            on_event("tool", A._tool_label(name, block.get("input") or {}))
                    if reply and not reply[-1].endswith("\n"):
                        reply.append("\n\n")
                        on_event("text", "\n\n")
                elif kind == "user":
                    if bridge.changed:
                        on_event("tool_done", "changed the song")
                        bridge.changed = False
                elif kind == "system" and ev.get("subtype") == "init":
                    bad = [s for s in ev.get("mcp_servers") or [] if s.get("name") == SERVER_NAME
                           and s.get("status") not in ("connected", "ok")]
                    if bad:
                        on_event("error", f"Claude Code could not connect to the app ({bad[0].get('status')}).")
                elif kind == "system" and ev.get("subtype") == "api_retry":
                    on_event("thinking", "")
                elif kind == "result":
                    result = ev
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()                 # the answer, if any, is already read
            drain.join(timeout=2)
            err = "".join(err_lines).strip()
            if cancel.is_set():
                on_event("error", "Stopped.")
            elif result is None:
                on_event("error", "Claude Code stopped without an answer." + (f" {err[-400:]}" if err else ""))
            elif result.get("is_error") or result.get("subtype") != "success":
                msg = result.get("result") or "; ".join(result.get("errors") or []) or result.get("subtype", "")
                on_event("error", _friendly(msg))
            elif not reply and result.get("result"):
                reply.append(result["result"])
                on_event("text", result["result"])
            if bridge.changed:
                on_event("tool_done", "changed the song")
        except Exception as exc:  # noqa: BLE001 - every failure is said in the panel, never raised
            on_event("error", str(exc))
        finally:
            proc = self.proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()                  # never leave the CLI running behind an error
                except OSError:
                    pass
            if bridge is not None:
                bridge.close()
            self.proc = None
            out = "".join(reply).strip()
            if out:
                thread.transcript.append({"who": "claude", "text": out})
            thread.save()
            on_event("done", "")

    def _watch_cancel(self, cancel: threading.Event) -> None:
        while self.proc is not None and self.proc.poll() is None:
            if cancel.wait(0.2):
                proc = self.proc
                if proc is not None and proc.poll() is None:
                    proc.kill()
                return


def _friendly(msg: str) -> str:
    low = msg.lower()
    if "limit" in low and ("usage" in low or "reset" in low or "rate" in low):
        return f"Your Claude plan's usage limit was reached: {msg}"
    if "oauth" in low or "authenticat" in low or "log in" in low or "login" in low:
        return f"Claude Code needs you to sign in again (run  claude  in a terminal): {msg}"
    return f"Claude Code: {msg}"


CLAUDE_CODE_PROMPT = """You are running inside Acapella Studio through its connection to Claude Code. Your \
tools are the app's own, named mcp__acapella__<tool>: project_overview, run_python, read_app_source, \
search_app_source, install_extension, list_extensions, remove_extension. Claude Code's own shell and file \
tools are switched off here; do everything through these.

"""


def check(model: str = "") -> str:
    """For the settings window: is Claude Code there, signed in, and does it actually answer? (A tiny real
    request, counted against the plan, because a saved sign-in can have expired while still being listed.)"""
    found = find(refresh=True)
    if "problem" in found:
        return found["problem"]
    args = ["-p", "--output-format", "json", "--tools", ""]
    alias = CLI_MODELS.get(model, "")
    if alias:
        args += ["--model", alias]
    try:
        out = subprocess.run(found["cmd"] + args, input="Reply with the single word OK.", capture_output=True,
                             text=True, timeout=90, env=_clean_env(), creationflags=NO_WINDOW,
                             encoding="utf-8", errors="replace", cwd=str(settings_dir()))
        result = json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else {}
    except subprocess.TimeoutExpired:
        return "Claude Code did not answer within 90 seconds."
    except Exception as exc:  # noqa: BLE001
        return f"Could not run Claude Code: {exc}"
    if result.get("is_error") or result.get("subtype") != "success":
        return _friendly(str(result.get("result") or result.get("errors") or out.stderr[-300:]))
    return "Connected: " + describe(found)
