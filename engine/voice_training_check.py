"""End-to-end check of voice training through the real AI engine (no audio device).

    .venv\\Scripts\\python.exe -u engine\\voice_training_check.py <folder of sung clips> [epochs]

Uses the clips as a (short) session for a throwaway voice "_training check", trains it
through `core.voice_cli train` exactly as the app does, sings the soprano line of
God Rest Ye with it (`sing`, which re-voices with the trained model), writes the result
to the folder, and deletes the throwaway voice.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata_vt_cfg_"))
os.environ["ACAPELLA_NO_AUDIO"] = "1"
VOICE = "_training check"


def main() -> None:
    import librosa
    import soundfile as sf

    from acapella.core import ai_voice as AV
    from acapella.core.from_recording import run_ai
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    src = Path(sys.argv[1])
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    session = AV.VOICES / VOICE / "session"
    session.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.mp3")):
        y, sr = librosa.load(str(f), sr=48000, mono=True)
        sf.write(str(session / f"{f.stem}.wav"), y, sr, subtype="FLOAT")
    out = AV.VOICES / "_work" / f"train-{VOICE}"
    t0 = time.perf_counter()
    run = run_ai("core.voice_cli", session, out, lambda f, m: None, None, before=["train"],
                 after=["--name", VOICE, "--epochs", str(epochs), "--prompt", str(session / "soprano.wav"),
                        "--lyrics", "God rest ye merry gentlemen, let nothing you dismay, remember Christ "
                                    "our Saviour was born on Christmas Day"])
    tr = run.result["training"]
    print(f"trained {tr['epochs']} rounds on {tr['slices']} slices in {time.perf_counter() - t0:.0f} s "
          f"(losses {tr['loss']}); index {run.result['index_frames']} frames; quick voice range "
          f"{run.result.get('prompt', {}).get('range')}", flush=True)

    studio = Studio(Session.new("training check"))
    studio.import_midi(ROOT / "imports" / "God-Rest-Ye-Merry-Gentlemen (3)" / "parts.mid")
    studio.save_project(Path(tempfile.mkdtemp()) / "check.acapproj")
    sop = next(p for p in studio.project.score.parts if p.name.startswith("Soprano"))
    job = AV.make_job(studio, VOICE, [{"part_id": sop.id, "words": "lyrics", "octave": 0}], 12)
    job["parts"][0]["notes"] = job["parts"][0]["notes"][:24]          # the first phrases only
    t0 = time.perf_counter()
    sung = AV.sing(studio, job, lambda f, m: None)
    print(f"sang {len(job['parts'][0]['notes'])} soprano notes in {time.perf_counter() - t0:.0f} s; "
          f"re-voiced with the trained model: {sung.result.get('trained_model')}", flush=True)
    wav = sung.out_dir / sung.result["parts"][0]["file"]
    keep = src / "trained_check_soprano.wav"
    shutil.copy(wav, keep)
    print(f"result: {keep}", flush=True)
    shutil.rmtree(AV.VOICES / VOICE, ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
