"""A stand-in for engine/server's strata_audio_server.exe, for tests.

Speaks the same newline-delimited JSON (replies echo ``req``; ``status`` events
are pushed while subscribed), keeps the scene it is told about, and logs every
command to the file named by ``--log`` so a test can see exactly what was sent.
It opens no audio device and plays nothing.

    python fake_engine_server.py --app --port 0 --log commands.jsonl
"""
from __future__ import annotations

import json
import socket
import sys
import threading
import time


def main() -> None:
    args = sys.argv[1:]
    log_path = args[args.index("--log") + 1] if "--log" in args else None
    fail_open = "--fail-open" in args
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    print(f"READY port={srv.getsockname()[1]}", flush=True)
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    lock = threading.Lock()
    state = {"playing": False, "position": 0.0, "t": time.monotonic(), "stop_at": None,
             "subscribed": False, "owners": {}, "master": {}, "quit": False}

    def send(obj) -> None:
        data = (json.dumps(obj) + "\n").encode()
        with lock:
            try:
                conn.sendall(data)
            except OSError:
                state["quit"] = True

    def position() -> float:
        if state["playing"]:
            return state["position"] + (time.monotonic() - state["t"])
        return state["position"]

    def pusher() -> None:
        while not state["quit"]:
            time.sleep(0.02)
            if state["playing"] and state["stop_at"] is not None and position() >= state["stop_at"]:
                state["position"], state["playing"] = position(), False
            if state.get("tap"):
                import base64
                import numpy as np
                send({"event": "input_tap", "frames": 960,
                      "data": base64.b64encode(np.full(960, 0.25, dtype=np.float32).tobytes()).decode()})
            if state["subscribed"]:
                meters = {oid: -12.0 for oid in state["owners"]}
                send({"event": "status", "playing": state["playing"], "recording": False,
                      "position": position(), "meters": meters, "master_db": -6.0,
                      "cpu": 0.01, "xruns": 0, "late": 0, "device_open": True})

    threading.Thread(target=pusher, daemon=True).start()
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    buf = b""
    while not state["quit"]:
        try:
            chunk = conn.recv(65536)
        except OSError:
            break
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            msg = json.loads(line)
            if log:
                log.write(json.dumps(msg) + "\n")
                log.flush()
            cmd = msg.get("cmd")
            reply = {"req": msg.get("req"), "cmd": cmd, "ok": True}
            if cmd == "devices":
                reply["types"] = [
                    {"type": "Windows Audio", "outputs": ["Speakers (Test)"], "inputs": ["Mic (Test)"]},
                    {"type": "Windows Audio (Exclusive Mode)", "outputs": ["Speakers (Test)"],
                     "inputs": ["Mic (Test)"]},
                ]
            elif cmd == "open":
                if fail_open:
                    reply.update(ok=False, error="Couldn't open the output device!")
                else:
                    reply["device"] = {"type": msg.get("type"), "name": msg.get("output"),
                                       "rate": msg.get("rate", 48000), "block": msg.get("block", 256)}
            elif cmd == "preview":
                reply["frames"] = 1
            elif cmd == "subscribe":
                state["subscribed"] = bool(msg.get("on", True))
            elif cmd == "play":
                if "sec" in msg:
                    state["position"] = float(msg["sec"])
                state["t"] = time.monotonic()
                state["stop_at"] = msg.get("stop_at")
                state["playing"] = True
            elif cmd == "stop":
                state["position"], state["playing"] = position(), False
                reply["position"] = state["position"]
            elif cmd == "seek":
                state["position"], state["t"] = float(msg["sec"]), time.monotonic()
            elif cmd == "scene_reset":
                state["owners"] = {}
            elif cmd == "owner_add":
                state["owners"][msg["id"]] = {"kind": msg.get("kind"), "output": "master",
                                              "split": bool(msg.get("split"))}
            elif cmd == "owner_remove":
                state["owners"].pop(msg["id"], None)
            elif cmd == "owner_set":
                o = state["owners"].get(msg["id"])
                if o is None:
                    reply.update(ok=False, error="unknown owner " + msg["id"])
                else:
                    o.update({k: v for k, v in msg.items() if k not in ("req", "cmd", "id")})
            elif cmd == "sidechain":
                o = state["owners"].get(msg["id"])
                if o is None:
                    reply.update(ok=False, error="unknown owner " + msg["id"])
                else:
                    o["key"] = msg.get("source", "")
            elif cmd == "sends":
                o = state["owners"].get(msg["id"])
                if o is None:
                    reply.update(ok=False, error="unknown owner " + msg["id"])
                elif o.get("kind") == "track" and not o.get("split"):
                    reply.update(ok=False, error="sends need a split track (owner_add split)")
                else:
                    o["sends"] = msg.get("sends", [])
            elif cmd in ("stem", "chain"):
                if msg["id"] != "master" and msg["id"] not in state["owners"]:
                    reply.update(ok=False, error="unknown owner " + msg["id"])
                else:
                    state["owners"].setdefault(msg["id"], {})[cmd] = msg.get("file", msg.get("chain"))
                    if cmd == "chain":
                        reply["rebuilt"] = True
            elif cmd == "record_start":
                state["position"], state["t"] = float(msg.get("sec", 0.0)), time.monotonic()
                state["stop_at"] = msg.get("stop_at")
                state["playing"] = True
                state["owners"].setdefault("__input__", {"kind": "track"})
                state["recording"] = msg
                reply["input"] = "Input 1"
            elif cmd == "record_stop" and int(state.get("recording", {}).get("channels", 1)) == 0:
                state["position"], state["playing"] = position(), False
                reply.update(takes=[], frames=0, midi_notes=[[60, 1.0, 1.5, 100], [64, 1.5, 2.0, 90]])
            elif cmd == "record_stop":
                state["position"], state["playing"] = position(), False
                import numpy as np
                import soundfile as sf
                n = int(state.get("recording", {}).get("channels", 1))
                takes = []
                for k in range(n):
                    frames = 4800 + k                 # a block's difference, trimmed by the client
                    path = msg["file"] + f".in{k}.wav"
                    sf.write(path, np.full(frames, 0.1 * (k + 1), dtype=np.float32), 48000, subtype="FLOAT")
                    takes.append({"channel": k, "file": path, "frames": frames, "rate": 48000, "channels": 1})
                if n == 1:
                    import shutil
                    shutil.copyfile(takes[0]["file"], msg["file"])
                    reply["file"] = msg["file"]
                reply.update(takes=takes, frames=takes[0]["frames"], rate=48000, channels=n)
            elif cmd == "render":
                import numpy as np
                import soundfile as sf
                rate = int(msg.get("rate", 48000))
                n = int(round((float(msg["end"]) - float(msg.get("start", 0.0))) * rate))
                t = (np.arange(n) + round(float(msg.get("start", 0.0)) * rate)) / rate
                level = 0.05 if msg.get("owner") else 0.25          # a "stem" is quieter than the mix
                tone = (level * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
                sf.write(msg["file"], np.stack([tone, tone], axis=1), rate, subtype="FLOAT")
                reply.update(file=msg["file"], render_ms=1.0)
            elif cmd == "capture_start":
                state["position"], state["t"] = float(msg.get("sec", 0.0)), time.monotonic()
                state["playing"] = True
                state["capture"] = msg
            elif cmd == "capture_stop":
                import numpy as np
                import soundfile as sf
                state["position"], state["playing"] = position(), False
                cap = state.pop("capture", {})
                takes = []
                for k, path in enumerate(cap.get("files", [])):
                    sf.write(path, np.full(9600, 0.1 * (k + 1), dtype=np.float32), 48000, subtype="FLOAT")
                    takes.append({"channel": k, "file": path, "frames": 9600, "rate": 48000})
                # The first block began 10 ms after the asked-for start.
                reply.update(takes=takes, start=cap.get("sec", 0.0), first_sec=cap.get("sec", 0.0) + 0.01,
                             frames=9600, rate=48000, channels=len(takes))
            elif cmd == "midi_devices":
                reply["inputs"] = [{"name": "Test Keyboard", "enabled": True}]
            elif cmd == "midi_target":
                state["midi_target"] = msg
            elif cmd == "fake_midi":            # test hook: as if a controller sent this
                send({"event": "midi", **msg.get("message", {})})
            elif cmd == "input":
                state["input"] = msg
                state["tap"] = bool(msg.get("tap"))
            elif cmd == "scene_info":
                reply["owners"] = [{"id": k, **v} for k, v in state["owners"].items()]
            elif cmd == "quit":
                send(reply)
                state["quit"] = True
                break
            send(reply)
    try:
        conn.close()
    except OSError:
        pass


if __name__ == "__main__":
    main()
