"""Offline check: does the real-time engine mix a song the way Python's renderer does?

    .venv\\Scripts\\python.exe engine\\scene_check.py [--fx] [--seconds 30] [--song <folder>]
                                                     [--sends] [--pdc]

Opens a song read-only, syncs it into the server with SceneSync (dry stems, gains,
pans, routing, buses, guide, master), renders it offline in the server, renders the
same span in Python, and compares. Without --fx every chain is bypassed on both sides
(this tests the mixing graph alone); with --fx the real chains run (this tests the
C++ effects as well). No audio device is opened; nothing is played; nothing is saved.

--sends adds a reverb return and a delay return and sends three parts to them (post-
and pre-fader); --pdc puts a 5 ms lookahead brickwall on a part that also sends, so
the engine's delay compensation has to line a delayed part, its send and every other
part up exactly. Both apply to the in-memory copy of the song only.
"""
from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.audio.realtime import Connection, SceneSync  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.dsp.render import Renderer, RenderRequest  # noqa: E402

SONG = ROOT / "projects" / "Mary Did You Know - Pentatonix.acapproj"


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    diff = a - b
    rms = float(np.sqrt(np.mean(b ** 2))) or 1e-12
    drms = float(np.sqrt(np.mean(diff ** 2)))
    return {
        "frames": n,
        "ref_rms_db": round(20 * np.log10(rms), 2),
        "max_abs_diff": float(np.max(np.abs(diff))) if n else 0.0,
        "diff_rel_db": round(20 * np.log10(max(drms, 1e-12) / rms), 1),
    }


def add_sends_and_latency(project, sends: bool, pdc: bool, fx: bool) -> None:
    from acapella.core.model import Bus, FxSlot, Send

    parts = [t for t in project.tracks if project.audible(t)]
    if sends:
        reverb = Bus(id="bus_check_reverb", name="Reverb return")
        reverb.fx.slots.append(FxSlot(kind="builtin", name="reverb", params={
            "room_size": 0.6, "damping": 0.5, "wet_level": 1.0, "dry_level": 0.0, "width": 1.0}))
        delay = Bus(id="bus_check_delay", name="Delay return")
        delay.fx.slots.append(FxSlot(kind="builtin", name="delay", params={
            "delay_seconds": 0.375, "feedback": 0.35, "mix": 1.0}))
        for bus in (reverb, delay):
            bus.fx.bypassed = not fx
            project.buses.append(bus)
        parts[0].sends = [Send(target=reverb.id, level_db=-6.0)]
        if len(parts) > 1:
            parts[1].sends = [Send(target=reverb.id, level_db=-3.0, pre_fader=True)]
            parts[1].gain_db -= 4.0             # so pre and post really differ
        if len(parts) > 2:
            parts[2].sends = [Send(target=delay.id, level_db=-9.0),
                              Send(target=reverb.id, level_db=-12.0, pre_fader=True)]
        print("sends:", [(t.name, [(s.target[-6:], s.level_db, s.pre_fader) for s in t.sends])
                         for t in parts[:3]])
    if pdc:
        limiter = FxSlot(kind="builtin", name="brickwall", params={
            "ceiling_db": -12.0, "release_ms": 100.0, "lookahead_ms": 5.0})
        parts[0].fx.bypassed = False
        parts[0].fx.slots = [s for s in parts[0].fx.slots] if fx else []
        parts[0].fx.slots.append(limiter)
        print(f"pdc: 5 ms lookahead brickwall on {parts[0].name}")


def add_sidechains(project) -> None:
    """Part keyed by a part, a bus keyed by a part, and a part keyed by a muted part."""
    from acapella.core.model import FxSlot

    parts = [t for t in project.tracks if project.audible(t)]
    muted = [t for t in project.tracks if not project.audible(t)]
    duck = {"threshold_db": -38.0, "ratio": 8.0, "attack_ms": 2.0, "release_ms": 120.0}

    def keyed(owner, source):
        owner.fx.bypassed = False
        owner.fx.slots = list(owner.fx.slots) + [
            FxSlot(kind="builtin", name="compressor", params=dict(duck, sidechain=source.id))]

    import os
    only = os.environ.get("STRATA_SIDECHAIN_ONLY", "")   # "track" / "bus" / "muted": one case alone
    if only in ("", "track"):
        keyed(parts[1], parts[0])                   # second part ducks under the first
    bus = next((b for b in project.buses if any(t.output == b.id for t in parts)), None)
    if bus is not None and only in ("", "bus"):
        keyed(bus, parts[0])
    if muted and len(parts) > 3 and only in ("", "muted"):
        keyed(parts[3], muted[0])                   # a muted key: no ducking at all
    print("sidechain:", parts[1].name, "<-", parts[0].name,
          "|", (bus.name if bus else "-"), "<-", parts[0].name,
          "|", (parts[3].name + " <- " + muted[0].name + " (muted)") if muted and len(parts) > 3 else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fx", action="store_true", help="keep the effect chains")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--song", type=Path, default=SONG)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--noguide", action="store_true", help="switch guide tones off in the song first")
    ap.add_argument("--sends", action="store_true", help="add returns and sends")
    ap.add_argument("--pdc", action="store_true", help="a lookahead limiter on a sending part")
    ap.add_argument("--sidechain", action="store_true",
                    help="keyed compressors on a part and a bus, and one keyed by a muted part")
    args = ap.parse_args()

    session = Session.open(args.song)          # read-only: nothing below saves
    project = session.project
    if args.noguide:
        project.settings.guide_tones_enabled = False
    if not args.fx:
        for owner in [*project.tracks, *project.buses, project.master]:
            owner.fx = copy.deepcopy(owner.fx)
            owner.fx.bypassed = True
    if args.sends or args.pdc:
        add_sends_and_latency(project, args.sends, args.pdc, args.fx)
    if args.sidechain:
        add_sidechains(project)
    renderer = Renderer(session)
    sr = renderer.sample_rate
    work = Path(tempfile.mkdtemp(prefix="strata_scene_check_"))

    t0 = time.perf_counter()
    # What an export contains: no guide tones, no click (the engine render leaves them out too).
    ref = renderer.render(RenderRequest(include_guide=False)).audio
    t_py = time.perf_counter() - t0

    conn = Connection()
    conn.start()
    try:
        sync = SceneSync(conn.call, renderer, work / "stems")
        sync.reset()
        t1 = time.perf_counter()
        report = sync.sync_stems()
        sync.export_mode = True          # compare against an export, as Studio.export_mix renders it
        sync.sync_mix()
        sync.mute_internal(True)
        t_sync = time.perf_counter() - t1
        out = work / "engine.wav"
        reply = conn.call("render", timeout=170, file=str(out), start=0.0, end=args.seconds, rate=sr)
        info = conn.call("scene_info")
    finally:
        conn.close()

    eng, esr = sf.read(str(out), dtype="float32", always_2d=True)
    n = int(args.seconds * sr)
    result = compare(eng[:n], ref[:n])
    print(f"song: {project.name}  rate {sr} (engine file {esr})  fx: {'on' if args.fx else 'bypassed'}")
    print(f"python render {t_py:.1f} s; sync {t_sync:.2f} s ({report.commands} commands, "
          f"{report.stems_written} stems); engine render {reply['render_ms'] / 1000:.2f} s")
    print("owners:", [(o['id'][:12], o['kind'], o['output'][:12], o['clips'], o['mute']) for o in info["owners"]])
    if report.warnings:
        print("warnings:", sorted(set(report.warnings)))
    print("compare:", result)
    # Per-second view to spot an offset or a level step.
    for s in range(0, int(args.seconds), max(1, int(args.seconds) // 6)):
        a, b = eng[s * sr:(s + 1) * sr], ref[s * sr:(s + 1) * sr]
        print(f"  {s:3d}s  engine {20*np.log10(np.sqrt(np.mean(a**2))+1e-12):6.1f} dB  "
              f"python {20*np.log10(np.sqrt(np.mean(b**2))+1e-12):6.1f} dB  {compare(a, b)['diff_rel_db']} dB diff")
    if not args.keep:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    else:
        print("kept:", work)


if __name__ == "__main__":
    main()
