"""Drive the Tracktion audio-server POC with a real Acapella Studio song and measure it.

Usage (each run plays <= 60 s; hard cap ~100 s):
    .venv\\Scripts\\python.exe engine\\poc_client.py <block> [seconds] [--out result.json] [--exe path]

Reads the Mary song read-only with acapella.core.session.Session.open (nothing is saved),
starts engine/build/.../strata_audio_server.exe, opens the Yeti in WASAPI shared mode (--exclusive tries exclusive first),
loads the five part tracks and plays them. While it plays it makes the CYCLE of changes
from bench_common.py to all five tracks (fader -40/0 dB, mute on/off, heavy EQ cut on/off)
and measures:

  * rtt      -- command round trip over the socket (client clock)
  * applied  -- server: socket thread received it -> change made on the message thread
  * heard    -- first output block (recorded on the audio thread) that shows the change,
                counted from when the client sent the command (t_recv - rtt/2 on the
                server clock), plus the device output latency the driver reports
  * CPU of the server process, the engine's own CPU figure, late callbacks and xruns.
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"
DEFAULT_EXE = HERE / "build" / "strata_audio_server_artefacts" / "Release" / "strata_audio_server.exe"
START_SEC = 20.0
PORT = 47800

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from bench_common import CYCLE, PART_NAMES, Event, detect, process_cpu, summarise, trace  # noqa: E402


class Client:
    def __init__(self, port: int = PORT, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.buf = b""
        self.n = 0

    def call(self, cmd: str, **kw) -> dict:
        self.n += 1
        msg = {"id": self.n, "cmd": cmd, **kw}
        t = time.perf_counter()
        self.sock.sendall((json.dumps(msg) + "\n").encode())
        while b"\n" not in self.buf:
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                raise ConnectionError("server closed the connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        reply = json.loads(line)
        reply["rtt_ms"] = (time.perf_counter() - t) * 1000.0
        if not reply.get("ok", False):
            raise RuntimeError(f"{cmd}: {reply.get('error')}")
        return reply


def song_message() -> dict:
    from acapella.core.session import Session

    session = Session.open(SONG)   # read-only use: nothing here saves
    project = session.project
    tracks = []
    for t in project.tracks:
        if t.name not in PART_NAMES:
            continue
        clips = []
        for c in project.clips_on(t.id):
            if c.mute:
                continue
            length = (c.source_end - c.source_start) if c.source_end > 0 else 0.0
            clips.append({"file": str(session.take_path(c.take_id)), "beat": c.start_beat,
                          "offset": c.source_start, "length": length})
        tracks.append({"name": t.name, "clips": clips, "gain_db": 0.0, "pan": 0.0})
    return {"bpm": project.score.tempo_map.events[0].bpm, "tracks": tracks}


MODES = ("Windows Audio (Exclusive Mode)", "Windows Audio (Low Latency Mode)", "Windows Audio")


def find_yeti(c: Client, modes=MODES) -> list[tuple[str, str, str]]:
    """(type, output, input) candidates for the Yeti, in order of preference."""
    devs = c.call("devices")["types"]
    found = []
    for wanted in modes:
        for d in devs:
            if d["type"] == wanted:
                outs = [n for n in d["outputs"] if "Yeti" in n]
                ins = [n for n in d["inputs"] if "Yeti" in n]
                if outs:
                    found.append((wanted, outs[0], ins[0] if ins else ""))
    if not found:
        raise RuntimeError(f"no Yeti output found in {devs}")
    return found


def open_yeti(c: Client, block: int, modes=MODES, duplex: bool = False) -> dict:
    """Open the first mode that works. Exclusive mode is refused while any other
    program has a shared stream open on the Yeti (a browser, remote desktop...)."""
    errors = []
    for dtype, out_name, in_name in find_yeti(c, modes):
        try:
            return c.call("open", type=dtype, output=out_name, input=in_name if duplex else "",
                          rate=48000, block=block)["device"]
        except RuntimeError as e:
            errors.append(f"{dtype}: {e}")
    raise RuntimeError("could not open the Yeti: " + "; ".join(errors))


def main() -> None:
    block = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    secs = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 60.0
    secs = min(secs, 60.0)
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    exe = Path(sys.argv[sys.argv.index("--exe") + 1]) if "--exe" in sys.argv else DEFAULT_EXE

    song = song_message()
    proc = subprocess.Popen([str(exe), "--port", str(PORT)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    hard_stop = time.monotonic() + secs + 40
    try:
        c = Client()
        modes = MODES if "--exclusive" in sys.argv else ("Windows Audio",)   # shared unless asked
        dev = open_yeti(c, block, modes, duplex="--duplex" in sys.argv)
        print("device:", json.dumps(dev))
        loaded = c.call("load", **song)
        print(f"loaded {loaded['tracks']} tracks, {loaded['clips']} clips, {loaded['length_s']:.1f} s, "
              f"in {loaded['load_ms']:.0f} ms")
        c.call("play", sec=START_SEC)
        time.sleep(1.0)
        c.call("reset_stats")
        st0 = c.call("status")
        cpu0, t0 = process_cpu([proc.pid]), time.perf_counter()
        t0_server = st0["now"]

        cmds = {
            "fader_down": ("track", {"all": True, "gain_db": -40.0}),
            "fader_up": ("track", {"all": True, "gain_db": 0.0}),
            "mute_on": ("track", {"all": True, "mute": True}),
            "mute_off": ("track", {"all": True, "mute": False}),
            "fx_on": ("fx", {"all": True, "type": "eq", "enabled": True,
                             "params": {"low_gain": -20, "mid1_gain": -20, "mid2_gain": -20, "high_gain": -20}}),
            "fx_off": ("fx", {"all": True, "type": "eq", "enabled": False}),
        }
        events: list[Event] = []
        statuses = []
        inserted_at = None
        k = 0
        next_at = time.perf_counter() + 1.0
        while time.perf_counter() - t0 < secs - 1.0 and time.monotonic() < hard_stop:
            now = time.perf_counter()
            if now >= next_at and now - t0 < secs - 2.5:
                name = CYCLE[k % len(CYCLE)][0]
                k += 1
                cmd, args = cmds[name]
                r = c.call(cmd, **args)
                t_sent = r["t_recv"] - r["rtt_ms"] / 2.0          # server clock, approx.
                events.append(Event(name, t_sent, r["t_done"], None, r["rtt_ms"]))
                if r.get("inserted") and inserted_at is None:
                    inserted_at = len(events) - 1
                next_at = time.perf_counter() + 1.7    # hold each state >= 1.5 s (see bench_common.detect)
            statuses.append(c.call("status"))
            time.sleep(0.25)
        st1 = c.call("status")
        cpu1, t1 = process_cpu([proc.pid]), time.perf_counter()
        blocks = [tuple(b) for b in c.call("blocks", since=t0_server - 1000, limit=200000)["blocks"]]
        c.call("stop")
        c.call("quit")
    finally:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    for e, (name, direction, thr) in zip(events, [CYCLE[i % len(CYCLE)] for i in range(len(events))]):
        e.heard_ms = detect(blocks, e.t_cmd, direction, thr)

    rate = dev.get("rate") or 48000
    out_lat_ms = 1000.0 * dev.get("output_latency_samples", 0) / rate
    gaps = [b[0] - a[0] for a, b in zip(blocks, blocks[1:]) if a[0] >= t0_server]
    wall = t1 - t0
    result = {
        "engine": "tracktion-poc",
        "block": dev.get("block"),
        "sample_rate": rate,
        "seconds": round(wall, 1),
        "device": f"{dev.get('name')} ({dev.get('type')})",
        "device_output_latency_ms": round(out_lat_ms, 2),
        "engine_output_latency_ms": round(dev.get("engine_output_latency_ms", 0.0), 2),
        "callbacks": st1["callbacks"],
        "mean_callback_ms": round(st1["cb_mean_ms"], 3),
        "slowest_callback_ms": round(st1["cb_max_ms"], 2),
        "max_gap_ms": round(st1["max_gap_ms"], 1),
        "gaps_over_1_5x": st1["late_1_5x"],
        "gaps_over_2x": st1["late_2x"],
        "xruns": st1["xruns"] - st0["xruns"] if st1["xruns"] >= 0 else None,
        "engine_cpu_mean": round(sum(s["cpu"] for s in statuses) / max(1, len(statuses)), 4),
        "engine_cpu_max": round(max((s["cpu"] for s in statuses), default=0.0), 4),
        "cpu_percent_one_core": round(100.0 * (cpu1 - cpu0) / wall, 1),
        "rtt_median_ms": round(sorted(e.rtt_ms for e in events)[len(events) // 2], 2) if events else None,
        "fx_insert_event": inserted_at,
        "events": [{**e.__dict__, "t_cmd_rel": e.t_cmd - t0_server} for e in events],
        "summary": summarise(events),
        "trace_50ms": trace(blocks, t0_server),
        "meters_last": statuses[-1]["meters_db"] if statuses else None,
        "server_log": proc.stdout.read().decode(errors="replace")[-2000:] if proc.stdout else "",
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("events", "trace_50ms")}, indent=1))
    if out_path:
        out_path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
