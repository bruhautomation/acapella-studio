"""AI voice tools for Acapella Studio (run as a separate process by the DAW).

  python -m core.voice_cli build  <audio>     -o OUT --name NAME [--lyrics TEXT]
      Make a voice profile in voices/<name>/ from 10-20 s of singing.
  python -m core.voice_cli sing   <job.json>  -o OUT
      Sing parts in a voice. job.json:
        {"voice": "Me", "steps": 12,
         "parts": [{"name": "Alto 1", "words": "lyrics"|"ooh"|"ah"|..., "octave": 0,
                    "notes": [[start_s, end_s, midi, "syllable or empty"], ...]}]}
      Writes OUT/<NN part>.wav (48 kHz; NN is the part's place in the job) and
      OUT/result.json (each part's name, file and, if the job gave one, part_id).
  python -m core.voice_cli train  <session folder> -o OUT --name NAME [--epochs N]
                                      [--prompt take.wav --lyrics TEXT]
      Learn the voice from a whole recording session (every .wav in the folder): an RVC v2
      model in voices/<name>/rvc/ (core/rvc.py). With --prompt, the singing model's 15 s
      clip for the voice is rebuilt from that take too. Resumes an interrupted training;
      a file OUT/STOP ends it early (the model so far is kept).
  A voice with a trained model is re-voiced with it after every "sing" (job "trained": false
  turns that off).
Progress lines on stdout:  PROGRESS <0..1> <message>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import paths  # noqa: E402,F401

OUT_SR = 48000


def progress(frac: float, msg: str) -> None:
    print(f"PROGRESS {frac:.3f} {msg}", flush=True)


def labels_from_syllables(notes, syllables: list[str], given: list[str] | None = None) -> list[tuple]:
    """Score lyrics -> SoulX labels (text, type, phonemes). A note with a syllable starts it (2); a note
    right after it with no syllable holds the same vowel over a new pitch (a melisma, 3); a lone note with
    nothing gets 'Ooh'. Each syllable's phonemes come from its whole word (lyrics.syllable_phonemes: "Ma"
    of "Mary" is M EH1, not "mah"), unless ``given`` has exact ones for that note (from the app / Claude)."""
    from core import lyrics as L

    sounds = L.syllable_phonemes([s or "" for s in syllables])
    out: list[tuple] = []
    prev = None
    for i, n in enumerate(notes):
        syl = L.clean_word(syllables[i] or "")
        exact = L.valid_phonemes(given[i]) if given and i < len(given) and given[i] else None
        if syl:
            prev = (syl, 2, exact or sounds[i])
            out.append(prev)
        elif prev is not None and i > 0 and n.start - notes[i - 1].end < 0.3:
            out.append((prev[0], 3, prev[2]))
        else:
            prev = ("Ooh", 2, L.phonemes("Ooh"))
            out.append(prev)
    return out


def part_wav_name(index: int, name: str, clean) -> str:
    """The file a sung part is written to. Numbered by its place in the job, so two
    parts with the same name (two "Tenor"s) get a file each instead of the second
    overwriting the first."""
    return f"{index + 1:02d} {clean(name) or 'part'}.wav"


def cmd_build(audio: str, out: Path, name: str, lyrics_text: str) -> dict:
    from core import voice as V
    from core.lyrics import release_asr

    progress(0.1, "Listening to your voice")
    info = V.build_voice(name, audio, lyrics_text, log=lambda m: print(m, flush=True))
    release_asr()
    progress(1.0, "Done")
    return {"voice": info}


def cmd_sing(job_path: str, out: Path) -> dict:
    import librosa
    import numpy as np
    import soundfile as sf

    from core import dsp
    from core import lyrics as L
    from core.singer import get_singer
    from core.transcribe import Note, safe

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    voice, steps = job["voice"], int(job.get("steps", 12))
    parts = [p for p in job["parts"] if p.get("notes")]
    if not parts:
        raise RuntimeError("No notes to sing.")
    total = max(n[1] for p in parts for n in p["notes"]) + 1.0
    from core import rvc

    use_trained = bool(job.get("trained", True)) and rvc.trained(voice)
    if use_trained:
        print(f"{voice}: using the trained voice model", flush=True)
    progress(0.02, "Loading the singing model")
    singer = get_singer()
    done = []
    for k, p in enumerate(parts):
        shift = 12 * int(p.get("octave", 0))
        notes = [Note(float(s), float(e), int(m) + shift) for s, e, m, *_ in p["notes"]]
        syl = [str(x[3] or "") for x in p["notes"]]
        given = [str(x[4]) if len(x) > 4 and x[4] else "" for x in p["notes"]]   # exact phonemes, if any
        mode = (p.get("words") or "lyrics").lower()
        if mode == "lyrics" and any(syl):
            labels = labels_from_syllables(notes, syl, given)
        else:
            labels = L.label_vocable(notes, "ooh" if mode == "lyrics" else mode)
        segs = L.build_segments(notes, labels)
        msg = f"Singing {p['name']} ({k + 1} of {len(parts)})"
        print(f"{p['name']}: {len(notes)} notes, {len(segs)} phrases, words: {mode}", flush=True)
        y = singer.sing(voice, segs, total, steps=steps,
                        progress=lambda f, k=k, msg=msg: progress(0.05 + 0.93 * (k + f) / len(parts), msg))
        y_sr = 24000
        if use_trained:
            # The trained model of this voice re-voices what the singing model sang: same
            # notes and words, timbre learned from the whole recording session.
            # index_rate / protect: the voice's settings (AI Voice > Manage voices > Edit settings)
            tune = {k: float(v) for k, v in (job.get("rvc") or {}).items() if k in ("index_rate", "protect")}
            y, y_sr = rvc.convert(y, 24000, voice, **tune)
        y = librosa.resample(y, orig_sr=y_sr, target_sr=OUT_SR)
        active = np.abs(y) > 1e-4
        if active.any():
            y = y * (10 ** (-20 / 20) / np.sqrt(np.mean(y[active] ** 2)))
        y = dsp.limit(y, OUT_SR)
        f = out / part_wav_name(k, p["name"], safe)
        sf.write(f, y, OUT_SR, subtype="PCM_24")
        record = {"name": p["name"], "file": f.name, "retries": getattr(singer, "retries_used", 0)}
        if p.get("part_id"):
            record["part_id"] = p["part_id"]
        done.append(record)
    progress(1.0, "Done")
    return {"voice": voice, "parts": done, "trained_model": use_trained}


def cmd_train(session: str, out: Path, name: str, epochs: int, prompt: str, lyrics_text: str) -> dict:
    from core import rvc
    from core import voice as V
    from core.lyrics import release_asr

    folder = Path(session)
    takes = sorted(folder.glob("*.wav"))
    if not takes:
        raise RuntimeError(f"No recordings in {folder}")
    result: dict = {"voice": name}
    if prompt:
        progress(0.01, "Making the quick voice from your best take")
        result["prompt"] = V.build_voice(name, prompt, lyrics_text, log=lambda m: print(m, flush=True))
        release_asr()
    work = out / "work"
    progress(0.03, "Cutting the session into pieces")
    n = rvc.preprocess(takes, work, progress=lambda f, m: progress(0.03 + 0.04 * f, m))
    print(f"{n} slices from {len(takes)} takes", flush=True)
    progress(0.07, "Listening to your voice")
    rvc.extract(work, progress=lambda f, m: progress(0.07 + 0.08 * f, m))
    stop = out / "STOP"
    result["training"] = rvc.train(work, name, epochs, progress=lambda f, m: progress(0.15 + 0.82 * f, m),
                                   should_stop=stop.exists)
    progress(0.98, "Indexing your voice")
    result["index_frames"] = rvc.build_index(work, name)
    rvc.release()
    progress(1.0, "Done")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "sing", "train"])
    ap.add_argument("src")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--name", default="My voice")
    ap.add_argument("--lyrics", default="")
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--prompt", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        if a.command == "build":
            r = cmd_build(a.src, out, a.name, a.lyrics)
        elif a.command == "train":
            r = cmd_train(a.src, out, a.name, a.epochs, a.prompt, a.lyrics)
        else:
            r = cmd_sing(a.src, out)
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"ERROR {e}", flush=True)
        return 1
    r["seconds"] = round(time.time() - t0, 1)
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({"ok": True, "seconds": r["seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
