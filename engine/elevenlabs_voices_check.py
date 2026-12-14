"""Build Acapella Studio AI voices from ElevenLabs-generated singing and sing God Rest Ye with them.

    .venv\\Scripts\\python.exe -u engine\\elevenlabs_voices_check.py <folder with soprano/alto/tenor/bass.mp3>

1. Each clip (ElevenLabs eleven_v3, "[sings] God rest ye merry gentlemen ...") is trimmed
   to 18 s and turned into an Acapella Studio voice with the app's own build_voice
   ("EL Soprano", "EL Alto", "EL Tenor", "EL Bass"; saved in ai/voices).
2. A new song is made from the existing sheet import of God Rest Ye Merry Gentlemen
   (imports/God-Rest-Ye-Merry-Gentlemen (3)/parts.mid) and saved to projects/.
3. Each part is sung (Draft) in its matching voice and placed on its track, as
   AI Voice > Sing parts does. Bass I and Bass II both use EL Bass.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="strata_el_cfg_"))
os.environ["ACAPELLA_NO_AUDIO"] = "1"

LYRICS = ("God rest ye merry gentlemen, let nothing you dismay, remember Christ our Saviour "
          "was born on Christmas Day, to save us all from Satan's power when we were gone astray. "
          "O tidings of comfort and joy, comfort and joy, O tidings of comfort and joy.")
VOICE_FOR = {"Soprano": "EL Soprano", "Alto": "EL Alto", "Tenor": "EL Tenor",
             "Bass I": "EL Bass", "Bass Ii": "EL Bass", "Bass II": "EL Bass"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    import librosa
    import numpy as np
    import soundfile as sf

    from acapella.core import ai_voice as AV
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    src = Path(sys.argv[1])
    work = Path(tempfile.mkdtemp(prefix="strata_el_"))
    problem = AV.voice_problem()
    if problem:
        log(problem)
        return

    # 1. voices
    for part in ("soprano", "alto", "tenor", "bass"):
        name = f"EL {part.capitalize()}"
        if AV.voice_info(name):
            log(f"{name}: already built")
            continue
        audio, sr = librosa.load(str(src / f"{part}.mp3"), sr=44100, mono=True)
        audio = audio[: int(18 * sr)]
        wav = work / f"{part}.wav"
        sf.write(str(wav), audio.astype(np.float32), sr)
        t0 = time.perf_counter()
        info = AV.build_voice(wav, name, LYRICS, on_progress=lambda f, m: None)
        log(f"{name}: built in {time.perf_counter() - t0:.0f} s -> range {info.get('range')}, "
            f"median pitch {info.get('median_pitch')}, heard: {info.get('words_heard', '')[:70]}")

    # 2. the song
    studio = Studio(Session.new("God Rest Ye - ElevenLabs voices"))
    studio.import_midi(ROOT / "imports" / "God-Rest-Ye-Merry-Gentlemen (3)" / "parts.mid")
    folder = ROOT / "projects" / f"God Rest Ye - ElevenLabs voices {time.strftime('%Y-%m-%d %H%M')}.acapproj"
    studio.save_project(folder)
    parts = studio.project.score.parts
    log(f"song saved to {folder.name}: parts {[p.name for p in parts]}")

    # 3. sing
    steps = next(iter(AV.QUALITY.values()))                    # Draft
    by_voice: dict[str, list] = {}
    for p in parts:
        voice = VOICE_FOR.get(p.name.strip(), "EL Bass" if "bass" in p.name.lower() else "EL Alto")
        median = AV.voice_info(voice).get("median_pitch")
        octave = AV.fit_octave([n.pitch for n in p.notes], median)
        by_voice.setdefault(voice, []).append(
            {"part_id": p.id, "words": "lyrics", "octave": octave, "restore": octave != 0})
    for voice, choices in by_voice.items():
        job = AV.make_job(studio, voice, choices, steps)
        t0 = time.perf_counter()
        run = AV.sing(studio, job, on_progress=lambda f, m: None)
        placed = AV.apply_sung(studio, run)
        log(f"{voice}: sang {[c['part_id'] for c in choices]} (octave shifts "
            f"{[c['octave'] for c in choices]}) in {time.perf_counter() - t0:.0f} s -> {placed}")
    studio.save_project()
    log(f"done: open {folder}")


if __name__ == "__main__":
    main()
