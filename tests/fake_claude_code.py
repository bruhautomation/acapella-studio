"""A stand-in for the Claude Code CLI in headless mode, for tests: no network, no sign-in.

It does what Claude Code does with the app's arguments: reads the prompt on stdin, starts the MCP server
named in --mcp-config, initialises it, lists its tools, calls run_python (muting the track named in the
prompt after "mute "), and prints stream-json events ending in a result. It also records the arguments and
the environment's API-key variables, so tests can check what the app passed."""
from __future__ import annotations

import json
import os
import subprocess
import sys


def main() -> int:
    args = sys.argv[1:]
    if args == ["--version"]:
        print("9.9.9 (Claude Code)")
        return 0
    prompt = sys.stdin.read()
    record = os.environ.get("FAKE_CC_RECORD")
    if record:
        with open(record, "a", encoding="utf-8") as f:
            f.write(json.dumps({"args": args, "prompt": prompt,
                                "api_key_present": "ANTHROPIC_API_KEY" in os.environ}) + "\n")
    if "--mcp-config" not in args:          # a one-shot job (claude_tasks): answer with a canned result
        answer = os.environ.get("FAKE_CC_ANSWER", "{}")
        if "--input-format" in args:          # the message arrives as one stream-json line
            msg = json.loads(prompt.splitlines()[0])["message"]
            kinds = [b["type"] for b in msg["content"]]
            if record:
                with open(record, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"args": args, "kinds": kinds, "prompt": msg["content"][-1]["text"],
                                        "api_key_present": "ANTHROPIC_API_KEY" in os.environ}) + "\n")
        print(json.dumps({"type": "system", "subtype": "init"}))
        if "--include-partial-messages" in args:     # streamed, as the real CLI does
            print(json.dumps({"type": "stream_event", "event": {
                "type": "content_block_start", "content_block": {"type": "thinking"}}}), flush=True)
            print(json.dumps({"type": "stream_event", "event": {
                "type": "content_block_start", "content_block": {"type": "text"}}}), flush=True)
            for i in range(0, len(answer), 40):
                print(json.dumps({"type": "stream_event", "event": {
                    "type": "content_block_delta", "delta": {"type": "text_delta", "text": answer[i:i + 40]}}}),
                    flush=True)
        print(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": answer}))
        return 0
    session = "sess-1"
    if "--resume" in args:
        session = args[args.index("--resume") + 1]
    cfg_arg = args[args.index("--mcp-config") + 1]
    cfg = json.loads(open(cfg_arg, encoding="utf-8").read())["mcpServers"]["acapella"]
    server = subprocess.Popen([cfg["command"], *cfg["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, env=dict(os.environ, **cfg["env"]))

    def rpc(i, method, params=None):
        server.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}) + "\n")
        server.stdin.flush()
        return json.loads(server.stdout.readline())

    def emit(ev):
        print(json.dumps(ev), flush=True)

    init = rpc(1, "initialize", {"protocolVersion": "2025-06-18"})
    server.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    tools = [t["name"] for t in rpc(2, "tools/list")["result"]["tools"]]
    emit({"type": "system", "subtype": "init", "session_id": session,
          "mcp_servers": [{"name": "acapella", "status": "connected" if init.get("result") else "failed"}],
          "tools": [f"mcp__acapella__{t}" for t in tools]})
    who = prompt.split("mute ", 1)[1].split()[0].strip(".,") if "mute " in prompt else ""
    if who:
        code = f"next(t for t in project.tracks if t.name == {who!r}).mute = True"
        emit({"type": "assistant", "session_id": session, "message": {"content": [
            {"type": "tool_use", "id": "tu1", "name": "mcp__acapella__run_python",
             "input": {"description": f"Mute {who}", "code": code}}]}})
        out = rpc(3, "tools/call", {"name": "run_python", "arguments": {"description": f"Mute {who}", "code": code}})
        emit({"type": "user", "session_id": session, "message": {"content": [
            {"type": "tool_result", "tool_use_id": "tu1", "content": out["result"]["content"]}]}})
    text = f"{who} muted." if who else "Nothing to do."
    for piece in (text[: len(text) // 2], text[len(text) // 2:]):
        emit({"type": "stream_event", "session_id": session,
              "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": piece}}})
    emit({"type": "result", "subtype": "success", "is_error": False, "result": text, "session_id": session})
    server.stdin.close()
    server.wait(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
