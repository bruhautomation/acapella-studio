"""Benchmark Acapella Studio's CURRENT engine (render-in-background + PortAudio playback).

Usage (hard limit ~90 s per run; playback <= 60 s):
    .venv\\Scripts\\python.exe engine\\bench_old_engine.py <block> [seconds] [--out result.json]

Runs the real app headless (Qt offscreen) on a temporary COPY of the Mary song, with
preferences in a temporary ACAPELLA_CONFIG_DIR, plays the five part tracks through the
Yeti (WASAPI shared; --exclusive for exclusive mode) and makes the CYCLE of mixer changes (bench_common.py) the way
the mixer strip does: session.begin/commit + studio.request_render. Each audio callback
is timed and its output peak recorded, so "heard" is the first changed output block.

Adapted from the scratchpad probe live2.py that measured the old engine before.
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
YETI_IN = "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
YETI_OUT = "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
START_SEC = 20.0
EVERY_MS = 3500


def main() -> None:
    block = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    secs = float(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else 60.0
    secs = min(secs, 60.0)
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    faulthandler.dump_traceback_later(secs + 60, exit=True)

    cfg = Path(tempfile.mkdtemp(prefix="strata_bench_cfg_"))
    os.environ["ACAPELLA_CONFIG_DIR"] = str(cfg)       # never touch the user's preferences
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(HERE))
    import numpy as np
    from PySide6.QtCore import QTimer

    from acapella.audio.engine import AudioEngine
    from acapella.core.model import FxSlot
    from acapella.dsp import offload
    from acapella.ui.app import build_app
    from bench_common import CYCLE, PART_NAMES, Event, child_pids, detect, process_cpu, summarise, trace

    cb: list[tuple[float, float, float]] = []   # (t_ms, duration_ms, peak_db)
    orig = AudioEngine._callback

    def timed(self, *a):
        t = time.perf_counter()
        orig(self, *a)
        out = a[1] if len(a) == 5 else a[0]
        pk = float(np.max(np.abs(out))) if out.size else 0.0
        cb.append((t * 1000.0, (time.perf_counter() - t) * 1000.0, 20 * np.log10(max(pk, 1e-6))))

    AudioEngine._callback = timed

    mix_times: list[float] = []
    for name in ("set_mix", "patch_mix"):
        fn = getattr(AudioEngine, name)

        def wrap(self, *a, _fn=fn, **k):
            r = _fn(self, *a, **k)
            mix_times.append(time.perf_counter() * 1000.0)
            return r
        setattr(AudioEngine, name, wrap)

    offload.enable(True)
    offload.warm_up()
    work = Path(tempfile.gettempdir()) / "strata_bench_old" / SONG.name
    if not work.exists():
        shutil.copytree(SONG, work)
    app, w = build_app(["x", str(work)])
    w.show()
    w._confirm_discard = lambda: True
    st = w.studio
    s = st.project.settings
    s.input_device, s.output_device = YETI_IN, YETI_OUT
    s.block_size, s.exclusive_mode = block, "--exclusive" in sys.argv   # shared unless asked
    s.click_enabled = False              # the metronome and MIDI guide tones would sit under every
    s.guide_tones_enabled = False        # fader change; the Tracktion run plays only the recordings
    parts = [t for t in st.project.tracks if t.name in PART_NAMES]
    for t in st.project.tracks:          # only the five part tracks sound, as in the Tracktion run
        t.mute = t not in parts
        t.solo = False
    for t in parts:
        t.gain_db, t.pan = 0.0, 0.0
    st.request_render("bench setup")

    bench_slots: dict[str, FxSlot] = {}
    events: list[Event] = []
    marks: dict[str, float] = {}
    k = [0]

    def edit(apply, label):
        st.session.begin(f"bench {label}")
        for t in parts:
            apply(t)
        st.session.commit("mixer")
        st.request_render("mixer")

    def set_fx(t, on):
        slot = bench_slots.get(t.id)
        if slot is None:
            params = {f"b{i}_gain": -24.0 for i in range(1, 7)}
            slot = bench_slots[t.id] = FxSlot(kind="builtin", name="eq", params=params)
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

    def step():
        name = CYCLE[k[0] % len(CYCLE)][0]
        k[0] += 1
        t_cmd = time.perf_counter() * 1000.0
        edit(actions[name], name)
        events.append(Event(name, t_cmd, float("nan"), None))
        QTimer.singleShot(100, lambda: wait_applied(t_cmd))

    def wait_applied(t_cmd):
        # Next change only once this one's re-render has landed and played for 1.5 s,
        # so renders are not coalesced and every change gets its own measurement.
        now = time.perf_counter() * 1000.0
        landed = [m for m in mix_times if m >= t_cmd]
        if time.perf_counter() - marks["t0"] > secs - 4.0:
            return
        if landed and now - landed[0] >= 1500 and now - t_cmd >= EVERY_MS:
            step()
        else:
            QTimer.singleShot(100, lambda: wait_applied(t_cmd))

    def go():
        st.apply_audio_settings()
        st.wait_for_render(40)
        st.engine.click_gain = 0.0
        marks["xruns0"] = st.engine.xruns
        marks["cpu0"] = process_cpu([os.getpid(), *child_pids(os.getpid())])
        marks["t0"] = time.perf_counter()
        bpm = st.project.score.tempo_map.events[0].bpm
        st.play(START_SEC * bpm / 60.0)
        QTimer.singleShot(3000, step)
        QTimer.singleShot(int(secs * 1000), finish)

    def finish():
        marks["t1"] = time.perf_counter()
        marks["cpu1"] = process_cpu([os.getpid(), *child_pids(os.getpid())])
        marks["xruns1"] = st.engine.xruns
        app.quit()

    QTimer.singleShot(2000, go)
    app.exec()
    st.stop()

    blocks = [(t, p) for t, _, p in cb]
    for e, (name, direction, thr) in zip(events, [CYCLE[i % len(CYCLE)] for i in range(len(events))]):
        later = [m for m in mix_times if m >= e.t_cmd]
        e.t_applied = later[0] if later else float("nan")
        e.heard_ms = detect(blocks, e.t_cmd, direction, thr)

    t0 = marks["t0"] * 1000.0
    play = [x for x in cb if x[0] > t0 + 300]
    a = np.array(play)
    budget = block / s.sample_rate * 1000.0
    gaps = np.diff(a[:, 0])
    wall = marks["t1"] - marks["t0"]
    dev = st.engine
    result = {
        "engine": "strata-current",
        "block": block,
        "sample_rate": s.sample_rate,
        "seconds": round(wall, 1),
        "device": f"{s.output_device} (exclusive={s.exclusive_mode})",
        "callbacks": len(a),
        "slowest_callback_ms": round(float(a[:, 1].max()), 2),
        "mean_callback_ms": round(float(a[:, 1].mean()), 3),
        "callbacks_over_budget": int((a[:, 1] > budget).sum()),
        "max_gap_ms": round(float(gaps.max()), 1),
        "gaps_over_1_5x": int((gaps > 1.5 * budget).sum()),
        "gaps_over_2x": int((gaps > 2 * budget).sum()),
        "xruns": int(marks["xruns1"] - marks["xruns0"]),
        "cpu_percent_one_core": round(100.0 * (marks["cpu1"] - marks["cpu0"]) / wall, 1),
        "output_latency_ms": round(1000.0 * dev.stream_latency[1], 1),
        "events": [{**e.__dict__, "t_cmd_rel": e.t_cmd - t0} for e in events],
        "trace_50ms": trace(blocks, t0),
        "summary": summarise(events),
    }
    text = json.dumps(result, indent=1, default=str)
    print(json.dumps({k: v for k, v in result.items() if k != "events"}, indent=1, default=str))
    if out_path:
        out_path.write_text(text)
    sys.stdout.flush()
    st.engine.close()
    offload.shutdown()
    os._exit(0)


if __name__ == "__main__":
    main()
