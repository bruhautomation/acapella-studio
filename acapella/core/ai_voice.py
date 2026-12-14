"""Your AI voice: hear the written parts sung in your own voice.

Two steps, both run by the ai/ engine in a separate process (SoulX-Singer, zero-shot singing synthesis):

1. **Make a voice** from 10-20 s of you singing: a take you recorded in a song, or any audio file. It is
   saved in ``ai/voices/<name>/`` and can be used in every song.
2. **Sing parts**: each chosen part's written notes -- with its lyrics from the score, or a vowel such as
   "ooh" -- are sung in that voice. Each result arrives on that part's own track as a take named
   "AI voice (<name>)", so it can be soloed, muted, compared with the guide (SOURCE slider) and recorded
   over like any other take.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from .from_recording import (AI_DIR, EngineError, EngineRun, _add_audio, engine_python, not_installed_message,
                             run_ai)

VOICES = AI_DIR / "voices"
WORD_CHOICES = ["lyrics", "ooh", "ah", "oh", "mm", "doo", "dum", "la"]
QUALITY = {"Draft (fast)": 12, "Good": 24, "Best (slow)": 32}
TAKE_PREFIX = "AI voice"


#: A part whose middle sits within this many semitones of the voice's middle is sung where it is written.
FITS = 7


def voice_info(name: str) -> dict:
    """A saved voice's info.json (empty if it has none)."""
    for d in (VOICES.iterdir() if VOICES.exists() else []):
        info = d / "info.json"
        if info.exists():
            try:
                i = json.loads(info.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if i.get("name", d.name) == name or d.name == name:
                return i
    return {}


def fit_octave(pitches, voice_median: float | None) -> int:
    """How many octaves to move a part so it sits in the voice's range: 0 when it already fits or the
    voice's range is unknown. The singing model sounds most like you near the pitches it heard you sing."""
    if not voice_median or not len(pitches):
        return 0
    middle = float(np.median(np.asarray(pitches, dtype=float)))
    if abs(middle - voice_median) <= FITS:
        return 0
    # one octave at most: moved back by two, a voice sounds processed
    return min((-1, 0, 1), key=lambda k: (abs(middle + 12 * k - voice_median), abs(k)))


def voice_problem() -> str | None:
    if not engine_python().exists():
        return not_installed_message()
    for need in ("core/voice_cli.py", "models/soulx-singer/model.pt"):
        if not (AI_DIR / need).exists():
            return f"Missing from the AI engine: {AI_DIR / need}"
    return None


def list_voices() -> list[dict]:
    """Saved voices, newest first: [{name, seconds, range, made}]."""
    out = []
    if VOICES.exists():
        for d in VOICES.iterdir():
            info = d / "info.json"
            if (d / "prompt.json").exists() and info.exists():
                try:
                    i = json.loads(info.read_text(encoding="utf-8"))
                except ValueError:
                    i = {}
                out.append({"name": i.get("name", d.name), "seconds": i.get("seconds"), "range": i.get("range", ""),
                            "made": info.stat().st_mtime})
    return sorted(out, key=lambda v: -v["made"])


# ---------------------------------------------------------------------------- making a voice
def take_audio(studio, clip_id: str, dest: Path) -> Path:
    """The audible part of a clip, as a mono WAV file (to build a voice from)."""
    project = studio.project
    clip = next(c for c in project.clips if c.id == clip_id)
    take = next(t for t in project.takes if t.id == clip.take_id)
    data, sr = sf.read(str(studio.session.audio_dir / take.file), dtype="float32", always_2d=True)
    a = int(round(clip.source_start * sr))
    b = int(round(clip.source_end * sr)) if clip.source_end > 0 else len(data)
    mono = data[a:b].mean(axis=1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), mono, sr)
    return dest


def voice_takes(studio) -> list[tuple[str, str]]:
    """[(label, clip_id)] of recorded takes in this song that could be a voice sample (not AI ones)."""
    project = studio.project
    out = []
    for clip in project.clips:
        take = next((t for t in project.takes if t.id == clip.take_id), None)
        if take is None or (take.name or "").startswith(TAKE_PREFIX) or take.input_name == "Import from a recording":
            continue
        track = project.track_by_id(clip.track_id)
        secs = (clip.source_end or take.duration) - clip.source_start
        out.append((f"{track.name if track else '?'} - {clip.name or take.name} ({secs:.0f} s)", clip.id))
    return out


def build_voice(audio: Path, name: str, lyrics: str = "",
                on_progress: Callable[[float, str], None] | None = None,
                cancel: threading.Event | None = None) -> dict:
    problem = voice_problem()
    if problem:
        raise EngineError(problem)
    work = AI_DIR / "voices" / "_work" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run = run_ai("core.voice_cli", audio, work, on_progress, cancel, before=["build"],
                 after=["--name", name, "--lyrics", lyrics or ""])
    return run.result["voice"]


# ---------------------------------------------------------------------------- singing parts
def make_job(studio, voice: str, choices: list[dict], steps: int) -> dict:
    """choices: [{part_id, words, octave, restore, phonemes?}] -> the engine's job (note times in seconds).
    ``phonemes`` maps a note's index (in start order) to the exact sounds it is sung with."""
    project = studio.project
    tm = project.score.tempo_map
    parts = []
    for ch in choices:
        part = next(p for p in project.score.parts if p.id == ch["part_id"])
        notes = [[float(tm.beat_to_time(n.start_beat)), float(tm.beat_to_time(n.end_beat)), int(n.pitch),
                  (n.lyric or "").strip()] for n in sorted(part.notes, key=lambda n: n.start_beat)]
        sounds = (ch.get("phonemes") or {})          # {note index: "M EH1"}, e.g. from Claude
        for i, row in enumerate(notes):
            if sounds.get(i):
                row.append(sounds[i])                  # 5th field: the exact sounds for this note
        if notes:
            parts.append({"name": part.name, "part_id": part.id, "words": ch.get("words", "lyrics"),
                          "octave": int(ch.get("octave", 0)), "restore": bool(ch.get("restore", False)),
                          "notes": notes})
    if not parts:
        raise EngineError("The chosen parts have no notes to sing.")
    from .voice_library import settings_for       # the voice's own settings (AI > Manage AI voices)

    s = settings_for(voice)
    return {"voice": voice, "steps": int(steps), "parts": parts, "trained": bool(s["use_trained"]),
            "rvc": {"index_rate": float(s["index_rate"]), "protect": float(s["protect"])}}


def apply_phonemes(job: dict, sounds: dict) -> None:
    """Write exact sounds ({part id: {note index: "M EH1"}}, from Claude) into the job's
    notes. Keyed by part id so two parts with the same name each get their own; a key
    that is no part id is read as a part name, the way older answers were keyed."""
    by_id = {p.get("part_id"): p for p in job["parts"] if p.get("part_id")}
    by_name = {p["name"]: p for p in job["parts"]}
    for key, per_note in sounds.items():
        part = by_id.get(key) or by_name.get(key)
        if part is None:
            continue
        for i, ph in per_note.items():
            if 0 <= i < len(part["notes"]):
                row = part["notes"][i]
                row[4:] = [ph]


def sing(studio, job: dict, on_progress: Callable[[float, str], None] | None = None,
         cancel: threading.Event | None = None) -> EngineRun:
    """Run the singing (blocking: call from a worker thread). The project must be saved."""
    problem = voice_problem()
    if problem:
        raise EngineError(problem)
    folder = studio.session.folder
    if folder is None:
        raise EngineError("Save the song first: the sung parts are stored in its folder.")
    out = Path(folder) / "ai-voice" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    job_file = out / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    run = run_ai("core.voice_cli", job_file, out, on_progress, cancel, before=["sing"])
    run.result["job"] = job
    return run


def _spec_for(parts: list, by_name: dict, done: dict, index: int):
    """The job part a result belongs to: by part id if the engine echoed it, else by
    position (the engine sings and reports the parts in job order), and only then
    by name -- two parts called "Tenor" both landed on the last one's track."""
    pid = done.get("part_id")
    if pid:
        return next((p for p in parts if p.get("part_id") == pid), None)
    if index < len(parts) and parts[index].get("name") == done.get("name"):
        return parts[index]
    return by_name.get(done.get("name"))


def apply_sung(studio, run: EngineRun) -> list[str]:
    """Put each sung part on its own track as a take; earlier AI takes on those tracks are muted."""
    project = studio.project
    job = run.result["job"]
    by_name = {p["name"]: p for p in job["parts"]}
    label = f"{TAKE_PREFIX} ({job['voice']})"
    placed = []
    # One undo step, even if a part fails half way: session.cancel() only closed
    # the edit and left whatever was already added in the song with no step.
    with studio.one_undo_step("sing in my voice"):
        for index, done in enumerate(run.result.get("parts", [])):
            spec = _spec_for(job["parts"], by_name, done, index)
            if spec is None:
                continue
            track = next((t for t in project.tracks if t.part_id == spec["part_id"]), None)
            wav = run.out_dir / done["file"]
            if track is None or not wav.exists():
                continue
            if spec.get("octave") and spec.get("restore"):
                wav = written_pitch(wav, spec)
            for clip in project.clips_on(track.id):  # only the newest AI take sounds
                take = next((t for t in project.takes if t.id == clip.take_id), None)
                if take is not None and (take.name or "").startswith(TAKE_PREFIX):
                    clip.mute = True
            _add_audio(studio, track, wav, label)
            track.source_blend = 1.0  # hear the voice; slide SOURCE towards MIDI to compare with the notes
            placed.append(track.name)
    studio.emit("project")
    studio.request_render("ai voice")
    return placed


def written_pitch(wav: Path, spec: dict) -> Path:
    """A part sung an octave away from the page (in the singer's range), moved back to the written
    pitch. PSOLA moves the pitch and leaves the formants -- the sound of the voice -- where they were, so it
    still sounds like you, singing the real harmony. The sung pitch is known (the notes it was asked to
    sing), so no pitch tracking is needed."""
    from ..dsp import psola

    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    mono = y.mean(axis=1)
    shift = 12 * int(spec["octave"])
    hop = 0.005
    times = np.arange(0.0, len(mono) / sr + hop, hop)
    hz = np.full(times.shape, np.nan)
    for start, end, pitch, *_ in spec["notes"]:
        a, b = np.searchsorted(times, [start, end])
        hz[a:b] = 440.0 * 2.0 ** ((pitch + shift - 69) / 12.0)
    voiced = np.isfinite(hz)
    if not voiced.any():
        return wav
    ratio = np.full(times.shape, 2.0 ** (-shift / 12.0))
    out = psola.process(mono, sr, times, np.where(voiced, hz, 0.0), voiced.astype(float),
                        pitch_ratio_times=times, pitch_ratio=ratio, output_duration=len(mono) / sr)
    out = np.asarray(out, dtype=np.float32)[: len(mono)]
    # As loud as it was sung: PSOLA's grain overlap changes the level with the size of the shift.
    sung = np.zeros(len(mono), dtype=bool)
    for start, end, *_ in spec["notes"]:
        sung[int(start * sr): int(end * sr)] = True
    n = min(len(out), len(mono))
    level_in, level_out = (float(np.sqrt(np.mean(x[:n][sung[:n]] ** 2))) for x in (mono, out))
    if level_in > 0 and level_out > 0:
        out *= level_in / level_out
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out *= 0.98 / peak
    dest = wav.with_name(f"{wav.stem} (written pitch).wav")
    sf.write(str(dest), out, sr, subtype="PCM_24")
    return dest


def part_syllables(studio, part_id: str) -> list[str]:
    """A part's syllable per note, in the same order make_job sends its notes."""
    part = next(p for p in studio.project.score.parts if p.id == part_id)
    return [(n.lyric or "").strip() for n in sorted(part.notes, key=lambda n: n.start_beat)]


def peak_check(path: Path) -> float:
    data, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return float(np.max(np.abs(data))) if data.size else 0.0
