"""Check a finished app the way someone who has just installed it would use it. The release workflow runs it.

    python packaging/check_packaged.py <AcapellaStudio.exe | Acapella Studio.app> [--ai] [--update <dmg>]

  * reads a PDF of sheet music, then a picture of the same page, with only what ships in the app
  * --ai      "Set up AI features", for real (downloads about 6 GB), into a scratch folder, then the demo song's
              singers are separated and written down as notes, and an AI voice is made from one and sings
  * --update  Mac: replaces a copy of the app with the one in the disk image, as an update does
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SHEET = ROOT / "tests" / "data" / "sheet.pdf"
#: (part, notes) in tests/data/sheet.ly
EXPECTED = [("Soprano", 7), ("Bass", 4)]


def read_music(program: Path, internal: Path, scratch: Path) -> None:
    import pymupdf

    from acapella.core import from_recording as FR

    FR.APP_DIR = internal
    FR._reader_command = lambda: [str(program), FR.SHEET_FLAG]
    picture = scratch / "page.png"
    pymupdf.open(SHEET)[0].get_pixmap(dpi=300).save(picture)
    for score in (SHEET, picture):
        start = time.time()
        out = scratch / score.stem
        FR.run_sheet(score, out)
        result = json.loads((out / "result.json").read_text(encoding="utf-8"))
        print(f"{score.name}: {result['method']}, {result['parts']}, {time.time() - start:.0f} s", flush=True)
        if [p["notes"] for p in result["parts"]] != [n for _, n in EXPECTED]:
            raise SystemExit(f"{score.name} was not read correctly: {EXPECTED} expected")


def set_up_ai(internal: Path) -> None:
    from acapella.core import ai_setup as S, from_recording as FR

    FR.APP_DIR = internal
    last = [0.0, ""]

    def progress(fraction: float, message: str) -> None:
        if time.time() - last[0] > 15 or message.split(":")[0] != last[1]:
            last[:] = [time.time(), message.split(":")[0]]
            print(f"{100 * fraction:3.0f}% {message}", flush=True)

    start = time.time()
    root = S.run(progress)
    print(f"AI features set up in {time.time() - start:.0f} s:", (root / S.STAMP).read_text(), flush=True)
    if FR.engine_problem():
        raise SystemExit(f"The engine is there but cannot be used: {FR.engine_problem()}")


def use_ai(scratch: Path) -> None:
    import numpy as np
    import soundfile as sf

    from acapella.core import ai_voice as AV, from_recording as FR

    def timed(what: str, start: float) -> None:
        print(f"{what}, {time.time() - start:.0f} s", flush=True)

    voices = {}
    for name in ("lead-1", "high-harmony", "low-harmony", "bass"):
        sound, rate = sf.read(ROOT / "acapella" / "demo_audio" / f"{name}.ogg", always_2d=True)
        voices[name] = sound.mean(axis=1)
    # the 12 seconds where the quietest of them sings the most
    step, length = rate, 12 * rate
    count = min(map(len, voices.values()))
    begin = max(range(0, count - length, step),
                key=lambda i: min(np.abs(v[i:i + length]).mean() for v in voices.values()))
    voices = {name: v[begin:begin + length] for name, v in voices.items()}
    song, lead = scratch / "song.wav", scratch / "lead.wav"
    sf.write(song, sum(voices.values()) / 4, rate)
    sf.write(lead, voices["lead-1"], rate)

    start = time.time()
    result = FR.run_engine(song, scratch / "parts").result
    timed(f"Separated and written down: {[(p['name'], p.get('notes')) for p in result['parts']]}", start)
    if sum(bool(p.get("notes")) for p in result["parts"]) < 4:
        raise SystemExit("The singers were not separated")

    start = time.time()
    AV.build_voice(lead, "Test")
    timed("Made a voice", start)
    start = time.time()
    job = scratch / "job.json"
    job.write_text(json.dumps({"voice": "Test", "steps": 8, "parts": [{"name": "Alto", "words": "lyrics", "notes": [
        [0.2, 1.0, 62, "Sing"], [1.0, 1.8, 64, "with"], [1.8, 3.0, 66, "me"]]}]}), encoding="utf-8")
    run = FR.run_ai("core.voice_cli", job, scratch / "sung", before=["sing"])
    sung, rate = sf.read(run.out_dir / run.result["parts"][0]["file"], always_2d=True)
    level = float(np.sqrt(np.mean(sung ** 2)))
    timed(f"Sang {len(sung) / rate:.1f} s at level {level:.3f}", start)
    if not 0.01 < level < 1:
        raise SystemExit("The AI voice sang nothing")


def update_mac(app: Path, dmg: Path, scratch: Path) -> None:
    from acapella.core import updates as U
    from acapella.version import __version__

    installed = scratch / "Applications" / app.name
    subprocess.run(["ditto", str(app), str(installed)], check=True)
    (installed / "Contents" / "Resources" / "old-version").touch()
    staged = U.stage_mac_app(dmg, installed, __version__)
    ended = subprocess.Popen(["true"])
    ended.wait()
    subprocess.run(U.mac_swap_command(staged, installed, reopen=False, pid=ended.pid), check=True)
    if (installed / "Contents" / "Resources" / "old-version").exists() or len(list(installed.parent.iterdir())) != 1:
        raise SystemExit(f"The update did not replace the app: {list(installed.parent.iterdir())}")
    check_signature(installed)
    print("The update replaced the app: OK", flush=True)


def check_signature(app: Path) -> None:
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("app", type=Path)
    ap.add_argument("--ai", action="store_true")
    ap.add_argument("--update", type=Path)
    args = ap.parse_args()
    app = args.app.resolve()
    mac = app.suffix == ".app"
    program = app / "Contents" / "MacOS" / "AcapellaStudio" if mac else app
    internal = app / "Contents" / "Frameworks" if mac else app.parent / "_internal"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        scratch = Path(folder)
        os.environ["ACAPELLA_CONFIG_DIR"] = str(scratch / "settings")
        read_music(program, internal, scratch)
        if args.update:
            update_mac(app, args.update.resolve(), scratch)
        if args.ai:
            set_up_ai(internal)
            use_ai(scratch)
        if mac:
            check_signature(app)            # using the app must not change it
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
