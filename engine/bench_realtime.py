"""Benchmark the real-time engine *as the app uses it*, with the song's real FX chain.

    .venv\\Scripts\\python.exe engine\\bench_realtime.py <block> [seconds<=60] [--out result.json]

Like bench_old_engine.py: a temporary copy of the Mary song, temporary preferences,
the five part tracks (click, guide and other tracks off), the Yeti in WASAPI shared
mode, and the CYCLE of changes from bench_common.py made the way the mixer does
(session.begin/commit + studio.request_render) -- including the heavy EQ cut on all
five parts. The difference is the engine: Studio picks the Tracktion server, which
runs every track/bus/master chain itself.

"Heard" uses the server's output-block ring (peak and timestamp of every block, on
the audio thread); the client's clock is mapped onto the server's with a ping.
"""
from __future__ import annotations

import faulthandler
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"
START_SEC = 20.0
HOLD = 1.7


def main() -> None:
    block = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    secs = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 60.0
    secs = min(secs, 60.0)
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    faulthandler.dump_traceback_later(secs + 75, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_bench_rt_cfg_")
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(HERE))
    import numpy as np

    from acapella.core.model import FxSlot
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from bench_common import CYCLE, PART_NAMES, Event, detect, process_cpu, summarise, trace

    work = Path(tempfile.mkdtemp(prefix="strata_bench_rt_")) / SONG.name
    shutil.copytree(SONG, work)
    st = Studio(Session.open(work))
    s = st.project.settings
    s.input_device = "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
    s.output_device = "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
    s.block_size, s.exclusive_mode, s.sample_rate = block, False, 48000
    s.click_enabled = False
    s.guide_tones_enabled = False
    parts = [t for t in st.project.tracks if t.name in PART_NAMES]
    for t in st.project.tracks:
        t.mute = t not in parts
        t.solo = False
    for t in parts:
        t.gain_db, t.pan = 0.0, 0.0
    status = st.apply_audio_settings()
    if not status.ready or not st.realtime:
        print("not on the real-time engine:", status.message, st.messages)
        st.shutdown()
        return
    engine = st.engine
    t_sync = time.perf_counter()
    st.request_render("bench setup")
    st.wait_for_render(60)
    sync_s = time.perf_counter() - t_sync
    conn = engine.conn
    proc_pid = conn.proc.pid

    def clock_offset() -> float:
        best = None
        for _ in range(5):
            c0 = time.perf_counter() * 1000.0
            r = conn.call("ping")
            c1 = time.perf_counter() * 1000.0
            off = r["t_recv"] - (c0 + c1) / 2.0
            if best is None or (c1 - c0) < best[0]:
                best = (c1 - c0, off)
        return best[1]

    offset = clock_offset()
    bench_slots: dict[str, FxSlot] = {}

    def set_fx(t, on):
        slot = bench_slots.get(t.id)
        if slot is None:
            slot = bench_slots[t.id] = FxSlot(kind="builtin", name="eq",
                                              params={f"b{i}_gain": -24.0 for i in range(1, 7)})
            t.fx.slots.append(slot)
        slot.enabled = on

    actions = {
        "fader_down": lambda t: setattr(t, "gain_db", -40.0),
        "fader_up": lambda t: setattr(t, "gain_db", 0.0),
        "mute_on": lambda t: setattr(t, "mute", True),
        "mute_off": lambda t: setattr(t, "mute", False),
        "fx_on": lambda t: set_fx(t, True),
        "fx_off": lambda t: set_fx(t, False),
    }

    bpm = st.project.score.tempo_map.events[0].bpm
    st.play(START_SEC * bpm / 60.0)
    time.sleep(1.0)
    conn.call("reset_stats")
    st0 = conn.call("status")
    cpu0, t0 = process_cpu([proc_pid]), time.perf_counter()
    events: list = []
    k = 0
    while time.perf_counter() - t0 < secs - 2.5:
        name = CYCLE[k % len(CYCLE)][0]
        k += 1
        tc = time.perf_counter() * 1000.0
        st.session.begin(f"bench {name}")
        for t in parts:
            actions[name](t)
        st.session.commit("mixer")
        st.request_render("mixer")             # the mixer strip's own path
        tdone = time.perf_counter() * 1000.0
        events.append(Event(name, tc + offset, tdone + offset, None, tdone - tc))
        time.sleep(HOLD)
    st1 = conn.call("status")
    cpu1, t1 = process_cpu([proc_pid]), time.perf_counter()
    py_cpu = process_cpu([os.getpid()])
    blocks = [tuple(b) for b in conn.call("blocks", since=st0["now"] - 1000, limit=400000)["blocks"]]
    dev = conn.call("devices").get("device", {})
    st.stop()
    for e, (_, direction, thr) in zip(events, [CYCLE[i % len(CYCLE)] for i in range(len(events))]):
        e.heard_ms = detect(blocks, e.t_cmd, direction, thr)
    wall = t1 - t0
    result = {
        "engine": "tracktion-app",
        "block": dev.get("block"),
        "sample_rate": dev.get("rate"),
        "seconds": round(wall, 1),
        "device": f"{dev.get('name')} ({dev.get('type')})",
        "device_output_latency_ms": round(1000.0 * dev.get("output_latency_samples", 0) / (dev.get("rate") or 48000), 2),
        "first_sync_s": round(sync_s, 2),
        "callbacks": st1["callbacks"] - st0["callbacks"] if st1["callbacks"] >= st0["callbacks"] else st1["callbacks"],
        "mean_callback_ms": round(st1["cb_mean_ms"], 3),
        "slowest_callback_ms": round(st1["cb_max_ms"], 2),
        "max_gap_ms": round(st1["max_gap_ms"], 1),
        "gaps_over_2x": st1["late_2x"],
        "xruns": engine.xruns,
        "underruns": engine.underruns,
        "capture_glitches": engine.capture_glitches,
        "engine_cpu": round(engine.cpu, 4),
        "cpu_percent_one_core": round(100.0 * (cpu1 - cpu0) / wall, 1),
        "events": [{**e.__dict__, "t_cmd_rel": e.t_cmd - st0["now"]} for e in events],
        "summary": summarise(events),
        "trace_50ms": trace(blocks, st0["now"]),
        "warnings": st.render_state.warnings[:5],
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("events", "trace_50ms")}, indent=1))
    if out_path:
        out_path.write_text(json.dumps(result, indent=1))
    st.shutdown()
    shutil.rmtree(work.parent, ignore_errors=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
