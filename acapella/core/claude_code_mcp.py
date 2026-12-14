"""The MCP server Claude Code starts when the assistant runs on a Claude subscription (see claude_code.py).

It speaks MCP over stdio (newline-delimited JSON-RPC 2.0): it lists the app's tools and passes every call to
the running Acapella Studio app over a localhost socket (ACAPELLA_BRIDGE_PORT), with the one-time token the app
gave it (ACAPELLA_BRIDGE_TOKEN). It does no work itself, so it needs nothing beyond the standard library and
the app's tool list.
"""
from __future__ import annotations

import json
import os
import socket
import sys

PROTOCOL = "2025-06-18"


def _tools() -> list[dict]:
    sys.path.insert(0, os.environ.get("ACAPELLA_APP_DIR", ""))
    from acapella.core.assistant import TOOLS

    return [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]} for t in TOOLS]


def _call(name: str, arguments: dict) -> dict:
    port = int(os.environ["ACAPELLA_BRIDGE_PORT"])
    with socket.create_connection(("127.0.0.1", port), timeout=600) as s:
        s.sendall((json.dumps({"token": os.environ.get("ACAPELLA_BRIDGE_TOKEN", ""), "name": name,
                               "input": arguments}) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
    reply = json.loads(data.decode("utf-8") or "{}")
    return {"content": [{"type": "text", "text": reply.get("text", "")}], "isError": bool(reply.get("is_error"))}


def main() -> int:
    tools = _tools()
    out = sys.stdout
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if "id" not in msg:            # a notification (initialized, cancelled): nothing to answer
            continue
        method, params = msg.get("method"), msg.get("params") or {}
        try:
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion", PROTOCOL),
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "acapella", "version": "1.0"}}
            elif method == "tools/list":
                result = {"tools": tools}
            elif method == "tools/call":
                result = _call(params.get("name", ""), params.get("arguments") or {})
            elif method == "ping":
                result = {}
            else:
                out.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                      "error": {"code": -32601, "message": f"unknown method {method}"}}) + "\n")
                out.flush()
                continue
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": result}
        except Exception as exc:  # noqa: BLE001 - tell Claude, keep serving
            reply = {"jsonrpc": "2.0", "id": msg["id"],
                     "result": {"content": [{"type": "text", "text": f"The app could not be reached: {exc}"}],
                                "isError": True}}
        out.write(json.dumps(reply) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
