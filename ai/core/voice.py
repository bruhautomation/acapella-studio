"""Voice profiles: a short recording of you singing, plus its note/lyric breakdown (SoulX-Singer prompt)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from core import paths

SR = 24000
MAX_PROMPT = 15.0


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _-]", "", name).strip()
    return s or "My voice"


def list_voices() -> list[str]:
    return sorted(p.name for p in paths.VOICES.iterdir() if (p / "prompt.json").exists())


def build_voice(name: str, audio_path: str, lyrics_text: str = "", log=print) -> dict:
    """Make voices/<name>/ with prompt.wav + prompt.json. Returns info for display."""
    import librosa

    from core import lyrics as L
    from core import transcribe as T

    from core.recorder import pick_channel

    raw, sr0 = librosa.load(audio_path, sr=None, mono=False)
    y, rep = pick_channel(raw.T if raw.ndim == 2 else raw, "Auto")  # Focusrite: drop a silent input
    y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=35)
    if len(y) < SR * 3:
        raise ValueError("The recording is too short. Sing for at least 5 seconds (10-15 is best).")
    y = 0.9 * y / (np.max(np.abs(y)) + 1e-9)
    y = y[: int(MAX_PROMPT * SR)]

    log("Finding the notes you sang")
    notes, voiced = T.transcribe_mono(y, SR, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
                                      min_dur=0.08)
    if len(notes) < 3:
        raise ValueError("Couldn't hear clear sung notes. Record in a quiet room, singing (not speaking), with no music behind.")

    if lyrics_text.strip():
        labels = L.label_custom(notes, lyrics_text)
        words_txt = lyrics_text.strip()
    else:
        log("Listening for the words (Whisper)")
        words = L.transcribe_words(y, SR)
        labels = L.label_aligned(notes, words, fallback="Ah")
        words_txt = " ".join(w.text for w in words)

    segs = L.build_segments(notes, labels, max_seg=1e9, split_gap=1e9, lead=0.1)
    seg = segs[0]
    t0, t1 = seg["time"][0] / 1000, seg["time"][1] / 1000
    clip = y[int(t0 * SR): int(t1 * SR)]
    seg["time"] = [0, int(round(len(clip) / SR * 1000))]

    d = paths.VOICES / slug(name)
    d.mkdir(parents=True, exist_ok=True)
    sf.write(d / "prompt.wav", clip, SR)
    (d / "prompt.json").write_text(json.dumps([seg], indent=2), encoding="utf-8")
    pitches = [n.pitch for n in notes]
    import pretty_midi

    info = {
        "name": d.name,
        "seconds": round(len(clip) / SR, 1),
        "notes": len(notes),
        "range": f"{pretty_midi.note_number_to_name(min(pitches))} - {pretty_midi.note_number_to_name(max(pitches))}",
        "median_pitch": int(np.median(pitches)),
        "words_heard": words_txt,
        "note_words": seg["text"],
        "mic": rep,
    }
    (d / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def voice_info(name: str) -> dict:
    p = paths.VOICES / name / "info.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
