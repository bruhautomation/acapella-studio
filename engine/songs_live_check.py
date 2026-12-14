"""Final live check: open every song in projects/ on the real-time engine and play it.

    .venv\\Scripts\\python.exe engine\\songs_live_check.py [seconds<=12] [--only <name part>]

For each song, a temporary copy is opened through the real Studio (no window), with
a temporary ACAPELLA_CONFIG_DIR. Audio goes to the Yeti in WASAPI *shared* mode, never
exclusive. A reverb return with one part sent to it is added to the copy, so sends
are heard live too. The script plays from where the singing starts and reports:
- the transport's progress;
- the master's peak;
- CPU and xruns.

Each song runs in its own child process with a hard timeout, and the server is
closed after each. Refuses to run while FL Studio is open.
"""
from __future__ import annotations

import faulthandler
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT / "projects"
YETI_IN = "Microphone (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"
YETI_OUT = "Speakers (Yeti Stereo Microphone)  [Windows WASAPI, 2 ch]"


def fl_running() -> bool:
    out = subprocess.run(["tasklist"], capture_output=True, text=True).stdout.lower()
    return "fl64.exe" in out or "fl.exe" in out


def one(song: Path, secs: float) -> dict:
    faulthandler.dump_traceback_later(110, exit=True)
    os.environ["ACAPELLA_CONFIG_DIR"] = tempfile.mkdtemp(prefix="strata_songs_cfg_")
    os.environ.pop("ACAPELLA_NO_AUDIO", None)
    sys.path.insert(0, str(ROOT))
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    work = Path(tempfile.mkdtemp(prefix="strata_songs_")) / song.name
    shutil.copytree(song, work, ignore=shutil.ignore_patterns("render", "backups", "exports"))
    out: dict = {"song": song.name}
    studio = Studio(Session.open(work))
    try:
        s = studio.project.settings
        s.input_device, s.output_device = YETI_IN, YETI_OUT
        s.exclusive_mode = False
        s.click_enabled = False
        studio.prefs.audio_engine = "realtime"
        status = studio.apply_audio_settings()
        out["engine"] = type(studio.engine).__name__
        out["realtime"] = bool(studio.realtime)
        out["audio"] = status.message
        if not status.ready or not studio.realtime:
            out["error"] = f"not on the real-time engine: {status.message} {status.warning}"
            return out
        parts = [t for t in studio.project.tracks if studio.project.audible(t)]
        if parts:
            bus = studio.add_return("Reverb")
            studio.set_send(parts[0].id, bus.id, level_db=-8.0)
        t0 = time.perf_counter()
        studio.request_render("songs check")
        studio.wait_for_render(60)
        out["sync_s"] = round(time.perf_counter() - t0, 2)
        clips = [c for c in studio.project.clips if not c.mute]
        start = min((c.start_beat for c in clips), default=0.0)
        studio.play(start)
        p0 = None
        peak, cpu, t = 0.0, 0.0, time.perf_counter()
        while time.perf_counter() - t < secs:
            time.sleep(0.25)
            pos = studio.engine.position / max(1, studio.engine.sample_rate)
            p0 = pos if p0 is None else p0
            master = float(studio.engine.levels.level_at("master"))
            peak = max(peak, master)
            cpu = max(cpu, float(getattr(studio.engine, "cpu", 0.0) or 0.0))
        pos = studio.engine.position / max(1, studio.engine.sample_rate)
        out.update(played_s=round(pos - (p0 or 0.0), 2), master_peak=round(peak, 3),
                   cpu_max=round(cpu, 3), xruns=int(getattr(studio.engine, "xruns", 0) or 0),
                   state=studio.engine.state.value, warnings=studio.render_state.warnings[:3])
        studio.stop()
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)
    finally:
        studio.shutdown()
        time.sleep(0.5)
        shutil.rmtree(work.parent, ignore_errors=True)
    return out


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        print("RESULT " + json.dumps(one(Path(sys.argv[2]), float(sys.argv[3]))), flush=True)
        os._exit(0)
    secs = 10.0
    only = ""
    args = sys.argv[1:]
    if args and not args[0].startswith("--"):
        secs = min(12.0, float(args[0]))
    if "--only" in args:
        only = args[args.index("--only") + 1].lower()
    songs = sorted(p for p in PROJECTS.iterdir() if p.is_dir() and p.suffix == ".acapproj"
                   and only in p.name.lower())
    results = []
    for song in songs:
        if fl_running():
            print("FL Studio is running: stopping before the next audio test.")
            break
        try:
            proc = subprocess.run([sys.executable, __file__, "--child", str(song), str(secs)],
                                  capture_output=True, text=True, timeout=120)
            line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
            res = json.loads(line[7:]) if line else {"song": song.name,
                                                     "error": (proc.stderr or proc.stdout)[-600:]}
        except subprocess.TimeoutExpired:
            res = {"song": song.name, "error": "timed out after 120 s"}
        leftover = "strata_audio_server" in subprocess.run(["tasklist"], capture_output=True,
                                                            text=True).stdout
        res["server_left_running"] = leftover
        results.append(res)
        print(json.dumps(res), flush=True)
    out = Path(__file__).resolve().parent / "results" / "songs_live_check.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
