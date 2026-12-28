"""Import from a recording: an a cappella song in, a project out.

The AI engine lives in ``ai/`` beside the app, with its own Python environment
(PyTorch, the separation and pitch models). It runs as a separate process, so
the DAW stays light and nothing here imports torch. It writes:

    parts.mid                 one track per singer (Lead, Soprano, Alto, Tenor, Bass)
                              plus Vocal Percussion on the drum channel
    stems/<part>.wav          each singer's separated voice
    stems/Original.wav        the recording itself
    result.json               what was found

``apply_recording`` turns that into a project: the parts arrive through the
ordinary score import (so the Notes tab, guide tones, mute and solo all work on
them), each part's own track carries that singer's separated voice as a clip,
and the recording sits on a track of its own. A part's SOURCE slider then
crossfades between the real singer and the transcribed notes, which is the
quickest way to hear where the transcription is wrong.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from ..util.ids import new_id
from .model import Clip, PartRole, Take

APP_DIR = Path(__file__).resolve().parents[2]
#: Written into a packaged app by packaging/build_windows.py: the ai/ folder of the source tree it was
#: built from, so a copy installed on the machine that built it finds the engine already there.
BUILT_FROM_FILE = "ai_location.txt"
#: Marks an engine folder whose installation has not finished.
SETTING_UP = "setting-up"
#: main.py runs the sheet-music reader, instead of opening a window, when it is started with this flag.
SHEET_FLAG = "--sheet-reader"


def setup_dir() -> Path:
    """Where "Set up AI features" (core/ai_setup.py) puts the engine: this user's own data folder, never the
    app's, so updating or reinstalling the app keeps the gigabytes already downloaded."""
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA") and not os.environ.get("ACAPELLA_CONFIG_DIR"):
        return Path(os.environ["LOCALAPPDATA"]) / "Acapella Studio AI"      # not the roaming profile: it is huge
    from .prefs import settings_dir

    return settings_dir() / "ai"


def _is_engine(folder: Path) -> bool:
    # SETTING_UP: an installation that has not finished (core/ai_setup.py) is not an engine yet
    return (folder / "core").is_dir() and (folder / ".venv").is_dir() and not (folder / SETTING_UP).exists()


def ai_candidates() -> list[Path]:
    """Where the ai/ engine may be, in order: ACAPELLA_AI_DIR, the folder chosen in the app (preferences),
    the one "Set up AI features" installed, ai/ in the source tree (running from source), ai beside
    AcapellaStudio.exe (an installed copy), and the source tree a packaged app was built from."""
    out: list[Path] = []
    # STRATA_AI_DIR: the same, from while the app was called Strata
    env = (os.environ.get("ACAPELLA_AI_DIR") or os.environ.get("STRATA_AI_DIR") or "").strip()
    if env:
        out.append(Path(env))
    try:
        from .prefs import Preferences

        chosen = Preferences.load().ai_engine_dir.strip()
        if chosen:
            out.append(Path(chosen))
    except Exception:  # noqa: BLE001 - damaged preferences must not stop the app starting
        pass
    out.append(setup_dir())
    out.append(APP_DIR / "ai")
    if getattr(sys, "frozen", False):
        out.append(Path(sys.executable).resolve().parent / "ai")
        try:
            built = (APP_DIR / BUILT_FROM_FILE).read_text(encoding="utf-8-sig").strip()
            if built:
                out.append(Path(built))
        except OSError:
            pass
    return out


def find_ai_dir() -> Path:
    """The first place that holds the engine (its code and its Python environment); when none does, the
    first place it would be looked for, so messages name a real path."""
    candidates = ai_candidates()
    for folder in candidates:
        if _is_engine(folder):
            return folder
    return candidates[0]


AI_DIR = find_ai_dir()


def is_engine_folder(folder: str | Path) -> Path | None:
    """``folder`` itself, or the ai folder inside it (the Acapella Studio folder was chosen), when it holds the engine."""
    folder = Path(folder)
    for f in (folder, folder / "ai"):
        if _is_engine(f):
            return f
    return None


def use_ai_dir(folder: str | Path) -> None:
    """Use the engine in ``folder`` from now on, without a restart: the modules that took a copy of
    AI_DIR when they were imported get the new one too."""
    global AI_DIR
    AI_DIR = Path(folder)
    mods = sys.modules
    for name in ("ai_voice", "voice_training", "claude_tasks"):
        mod = mods.get(f"{__package__}.{name}")
        if mod is not None:
            mod.AI_DIR = AI_DIR
    if (av := mods.get(f"{__package__}.ai_voice")) is not None:
        av.VOICES = AI_DIR / "voices"
    if (ct := mods.get(f"{__package__}.claude_tasks")) is not None:
        ct.PHONESET = AI_DIR / "vendor" / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"


def not_installed_message() -> str:
    """What to say when the engine cannot be found."""
    if getattr(sys, "frozen", False):
        return "The AI engine is not installed yet. Acapella Studio can download and set it up for you."
    return f"The AI engine is not installed (expected {engine_python()})."

ROLE_FOR = {
    "lead": PartRole.LEAD, "soprano": PartRole.SOPRANO, "alto": PartRole.ALTO,
    "tenor": PartRole.TENOR, "baritone": PartRole.BARITONE, "bass": PartRole.BASS,
}
#: Where each part's SOURCE slider starts: half way, so both the singer and the
#: written notes are heard and a wrong note stands out against the real one.
START_BLEND = 0.5


class EngineError(RuntimeError):
    pass


def engine_python() -> Path:
    """The ai/ engine's own interpreter: venv layout differs by OS (Scripts/python.exe on Windows,
    bin/python on macOS and Linux)."""
    venv = AI_DIR / ".venv"
    win = venv / "Scripts" / "python.exe"
    posix = venv / "bin" / "python"
    if sys.platform == "win32":
        return win if win.exists() or not posix.exists() else posix
    return posix if posix.exists() or not win.exists() else win


def engine_problem() -> str | None:
    """Why the engine cannot run, or None if it can."""
    if not engine_python().exists():
        return not_installed_message()
    if not (AI_DIR / "core" / "ensemble.py").exists():
        return f"The AI engine's code is missing from {AI_DIR}."
    for need in ("sepacap/SepACap.pth", "rmvpe/rmvpe.pt"):
        if not (AI_DIR / "models" / need).exists():
            return f"A model file is missing: {AI_DIR / 'models' / need}"
    return None


@dataclass
class EngineRun:
    result: dict
    out_dir: Path
    log: list[str]


def run_engine(audio: str | Path, out_dir: str | Path,
               on_progress: Callable[[float, str], None] | None = None,
               cancel: threading.Event | None = None) -> EngineRun:
    """Run the transcription engine. Blocking: call it from a worker thread."""
    problem = engine_problem()
    if problem:
        raise EngineError(problem)
    return run_ai("core.ensemble", audio, out_dir, on_progress, cancel)


def builtin_reader() -> bool:
    """Whether the app can read sheet music by itself. The reader (ai/core/omr.py) needs a few small
    libraries but none of the AI engine, so an installed app carries it (packaging/acapella_studio.spec)."""
    import importlib.util

    if not (APP_DIR / "ai" / "core" / "omr.py").exists():
        return False
    return all(importlib.util.find_spec(name) is not None for name in ("music21", "pymupdf", "freetype"))


def audiveris_dir() -> Path:
    """The folder with Audiveris and its tessdata, for scans and photos: the installed app's own copy, else
    the AI engine's."""
    own = APP_DIR / "audiveris"
    return own if own.is_dir() else AI_DIR / "vendor" / "audiveris"


def _reader_command() -> list[str]:
    """This app, run as the sheet-music reader (main.py)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, SHEET_FLAG]
    return [sys.executable, str(APP_DIR / "main.py"), SHEET_FLAG]


def sheet_problem() -> str | None:
    """Why sheet-music import cannot run, or None if it can."""
    if builtin_reader():
        return None
    if not engine_python().exists():
        return not_installed_message()
    if not (AI_DIR / "core" / "omr.py").exists():
        return f"The sheet-music reader is missing from {AI_DIR / 'core'}."
    return None


def audiveris_installed() -> bool:
    """Audiveris (for scans and photos of music): the Windows build, a macOS app bundle, or a Linux install."""
    base = audiveris_dir()
    return any(p.exists() for p in (base / "Audiveris" / "Audiveris.exe", base / "Audiveris.app",
                                    base / "Audiveris" / "bin" / "Audiveris", base / "bin" / "Audiveris"))


def run_sheet(score: str | Path, out_dir: str | Path,
              on_progress: Callable[[float, str], None] | None = None,
              cancel: threading.Event | None = None) -> EngineRun:
    """PDF / image / MusicXML -> parts.mid (ai/core/omr.py). Blocking: call it from a worker thread."""
    problem = sheet_problem()
    if problem:
        raise EngineError(problem)
    if builtin_reader():
        from .prefs import settings_dir

        env = {"ACAPELLA_AI_DATA": str(settings_dir() / "reader"), "ACAPELLA_AUDIVERIS": str(audiveris_dir())}
        return _run_tool([*_reader_command(), str(score), "-o", str(out_dir)], APP_DIR, out_dir, on_progress,
                         cancel, env)
    return run_ai("core.omr", score, out_dir, on_progress, cancel)


def run_ai(module: str, src: str | Path, out_dir: str | Path,
           on_progress: Callable[[float, str], None] | None = None,
           cancel: threading.Event | None = None, before: list[str] | tuple = (),
           after: list[str] | tuple = ()) -> EngineRun:
    """Run one of the ai/ engine's tools as a separate process and read its result.json.
    Command line: python -m <module> <before...> <src> -o <out_dir> <after...>"""
    return _run_tool([str(engine_python()), "-m", module, *before, str(src), "-o", str(out_dir), *after],
                     AI_DIR, out_dir, on_progress, cancel)


def _run_tool(command: list[str], cwd: Path, out_dir: str | Path,
              on_progress: Callable[[float, str], None] | None, cancel: threading.Event | None,
              extra_env: dict[str, str] | None = None) -> EngineRun:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", **(extra_env or {}))
    for key in list(env):
        # A packaged Acapella Studio's own runtime settings would point the engine's Python at the wrong files.
        if key.startswith(("_PYI", "_MEI")) or key in ("PYTHONHOME", "PYTHONPATH"):
            del env[key]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        command, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", env=env, creationflags=flags,
    )
    log: list[str] = []
    error = ""
    assert proc.stdout is not None
    stop = threading.Event()
    if cancel is not None:
        # Cancel is watched on its own, not only when the engine prints a line:
        # a model loading in silence used to ignore Stop for minutes.
        def watch():
            while not stop.is_set() and proc.poll() is None:
                if cancel.wait(0.2):
                    proc.kill()
                    return
        threading.Thread(target=watch, daemon=True).start()
    try:
        for line in proc.stdout:
            line = line.rstrip()
            if cancel is not None and cancel.is_set():
                break
            if line.startswith("PROGRESS "):
                parts = line.split(" ", 2)
                if on_progress:
                    try:
                        on_progress(float(parts[1]), parts[2] if len(parts) > 2 else "")
                    except ValueError:
                        pass
                continue
            if line.startswith("ERROR "):
                error = line[6:]
            if line and "warn" not in line.lower():
                log.append(line)
        if cancel is not None and cancel.is_set():
            raise EngineError("Cancelled")
        code = proc.wait()
    finally:
        stop.set()
        # Never leave the engine running on the GPU behind a cancel or an error.
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    result_file = out_dir / "result.json"
    if code != 0 or not result_file.exists():
        tail = "\n".join(log[-12:])
        raise EngineError(error or f"The engine stopped (exit code {code}).\n{tail}")
    return EngineRun(json.loads(result_file.read_text(encoding="utf-8")), out_dir, log)


def _role(name: str) -> PartRole | None:
    return ROLE_FOR.get(name.strip().lower())


def _add_audio(studio, track, wav: Path, name: str, mute: bool = False, start_beat: float = 0.0) -> None:
    """Put a whole-song audio file on a track as one clip at the top of the song.
    Must be called inside an open session edit."""
    data, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    mono = data.mean(axis=1).astype(np.float32)
    filename = studio._unique_audio_name(f"{_safe(name)}-from-recording")
    sf.write(str(studio.session.audio_dir / filename), mono, sr, subtype="FLOAT")
    take = Take(
        id=new_id("take"), track_id=track.id, section_id="", file=filename, start_beat=start_beat,
        duration=len(mono) / float(sr), sample_rate=int(sr), channels=1,
        recorded_at=dt.datetime.now().isoformat(timespec="seconds"),
        input_name="Import from a recording", name=name,
    )
    studio.project.takes.append(take)
    studio.project.clips.append(Clip(
        id=new_id("clip"), track_id=track.id, take_id=take.id, section_id="",
        start_beat=start_beat, source_start=0.0, source_end=0.0, name=name, mute=mute,
    ))


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_ " else "_" for c in s).strip() or "audio"


def apply_recording(studio, run: EngineRun) -> dict:
    """Load an engine result into the studio's current (saved) project."""
    from ..midi.importer import load_midi
    from ..midi.parts import TrackPlan

    result, out = run.result, run.out_dir
    midi = out / result["midi"]
    imported = load_midi(midi)
    plans = []
    for raw in imported.musical_tracks():
        # the beatbox MIDI is left out of the score: it arrives as audio on a beat track below
        role = PartRole.VOCAL_PERCUSSION if raw.is_drums else _role(raw.name)
        plans.append(TrackPlan(track_index=raw.index, include=not raw.is_drums, voice_count=1,
                               name=raw.name, role=role))
    added = []
    # One undo step for the whole import, kept even if a stem fails part way, so
    # what was already added can always be undone (session.cancel() only closed
    # the edit, leaving the song half-changed with no step).
    with studio.one_undo_step("Import from a recording"):
        before = {t.id for t in studio.project.tracks}
        studio.import_midi(midi, plans, apply_presets=True, make_sections=True)
        project = studio.project
        project.settings.guide_tones_enabled = True

        # The tracks the import just made, in order: a stem goes to the track made
        # for it, so two parts with one name are not both put on the last one.
        fresh = [t for t in project.tracks if t.id not in before]
        by_name: dict[str, list] = {}
        for t in fresh + [t for t in project.tracks if t.id in before]:
            by_name.setdefault(t.name, []).append(t)
        # the engine delays the notes so the song's beats sit on the grid; the audio moves with them
        at = project.score.tempo_map.time_to_beat(float(result.get("audio_offset_s", 0.0)))
        for p in result.get("parts", []):
            if p.get("drum"):
                continue
            same = by_name.get(p["name"])
            track = same.pop(0) if same else None
            stem = out / p["stem"]
            if track is None or not stem.exists():
                continue
            _add_audio(studio, track, stem, f"{p['name']} (recording)", start_beat=at)
            track.source_blend = START_BLEND
            added.append(p["name"])

        # The recording itself, and the beatbox, on tracks of their own (no written part).
        original = studio.add_track("Original recording", PartRole.OTHER, with_part=False)
        original.output = "master"
        original.mute = True  # there when you want it: unmute or solo to compare
        _add_audio(studio, original, out / result["original"], "Original recording", start_beat=at)

        perc = next((p for p in result.get("parts", []) if p.get("drum")), None)
        if perc and (out / perc["stem"]).exists():
            beat = studio.add_beat_track(perc["name"])
            _add_audio(studio, beat, out / perc["stem"], f"{perc['name']} (recording)", start_beat=at)

    studio.emit("project")
    studio.request_render("recording imported")
    return {"parts": added, "tempo": result.get("tempo_bpm"), "seconds": result.get("seconds")}
