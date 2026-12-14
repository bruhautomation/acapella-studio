"""Claude in the studio: a producer and sound engineer you talk to, who works on the open song.

What it can do comes from a handful of tools (TOOLS below), run inside the app:

* ``project_overview``   - the song as it stands: tracks, mixer, effects, parts, sections, tempo, key.
* ``run_python``         - any Python, run in the app with the live ``studio`` / ``project`` / ``window``.
                           This is the "total authority" tool: mixing, editing notes, adding audio, labels,
                           exports, anything the app's code can do. Each run is ONE undo step (Ctrl+Z).
* ``read_app_source`` / ``search_app_source`` - the app's own code, so it can learn how to do something.
* ``install_extension`` / ``list_extensions`` / ``remove_extension`` - grow the app while it runs: a new
                           menu item, panel, effect or tool, saved as a Python file in the extensions folder
                           and loaded again at every start. Every extension is also written, code and all, to
                           CHANGES-FOR-DEVELOPER.md beside it, ready to be folded into the main source.

The conversation runs on the Claude API (Anthropic Python SDK). Credentials: an Anthropic API key kept in
the operating system's credential store (Windows Credential Manager / macOS Keychain), or whatever the SDK
finds on its own (ANTHROPIC_API_KEY, or a login made with Anthropic's ``ant`` command-line tool). A
claude.ai subscription login cannot be used by other apps; API use is billed to the Anthropic Console
account the key belongs to.

Conversations are kept as threads (JSON files under the settings folder), so a request can be picked up
again later. The message history of a thread is only ever appended to: Claude's thinking stays valid only
while the conversation before it is unchanged.

Qt-free: the panel (ui/assistant_panel.py) runs :meth:`Assistant.send` on a worker thread and passes
``call_main`` so every tool runs on the GUI thread, where the project may be touched.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import re
import threading
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .prefs import settings_dir

APP_DIR = Path(__file__).resolve().parents[2]
MODEL = "claude-opus-5-5"
EFFORTS = ["low", "medium", "high", "xhigh", "max"]
KEYRING_SERVICE = "Acapella Studio"
#: Where the key was kept under the app's earlier names, newest first: carried over once.
LEGACY_KEYRING_SERVICES = ("Strata", "AcapellaStudio")
KEYRING_USER = "anthropic_api_key"
MAX_TOOL_OUTPUT = 20000
SOURCE_SUFFIXES = {".py", ".md", ".txt", ".json", ".bat", ".ini", ".toml"}
#: Folders under the app that are not its source (environments, models, songs):
#: never walked, so a search does not visit every file of torch.
_SKIP_DIRS = {".venv", "ai/.venv", "backups-code", "ai/vendor", "ai/models", "projects"}


def _walk_source(base: Path):
    """Files under ``base``, leaving out _SKIP_DIRS, hidden folders and caches."""
    import os

    for here, dirnames, filenames in os.walk(base):
        rel = Path(here).relative_to(base).as_posix()
        rel = "" if rel == "." else rel + "/"
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__pycache__"
                             and rel + d not in _SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(here) / name


# ============================================================================ credentials
def get_api_key() -> str:
    try:
        import keyring

        key = keyring.get_password(KEYRING_SERVICE, KEYRING_USER) or ""
        for legacy in LEGACY_KEYRING_SERVICES:
            if key:
                break
            key = keyring.get_password(legacy, KEYRING_USER) or ""
            if key:                       # carried over from an earlier name of the app, once
                keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key)
        return key
    except Exception:  # noqa: BLE001 - no credential store: the SDK's own lookup still applies
        return ""


def set_api_key(key: str) -> None:
    import keyring

    if key:
        keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key.strip())
    else:
        with contextlib.suppress(Exception):
            keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)


def make_client():
    """An Anthropic client: the stored key if there is one, otherwise the SDK's own lookup
    (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an ``ant auth login`` profile)."""
    import anthropic

    key = get_api_key()
    return anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()


def sdk_problem() -> str | None:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return "The Anthropic SDK is not installed: run  pip install anthropic keyring  in the app's environment."
    return None


# ============================================================================ threads
def threads_dir() -> Path:
    d = settings_dir() / "assistant" / "threads"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Thread:
    id: str = field(default_factory=lambda: dt.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
    title: str = "New conversation"
    project: str = ""                      # the song folder it was about ("" = unsaved song)
    created: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))
    messages: list = field(default_factory=list)    # Messages API params, exactly as sent
    transcript: list = field(default_factory=list)  # what the panel shows: [{"who", "text"}]
    claude_code_session: str = ""                   # the Claude Code session, on the subscription route

    @property
    def path(self) -> Path:
        return threads_dir() / f"{self.id}.json"

    def save(self) -> None:
        data = {k: getattr(self, k) for k in ("id", "title", "project", "created", "messages", "transcript",
                                          "claude_code_session")}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
        tmp.replace(self.path)

    @classmethod
    def load(cls, path: Path) -> "Thread":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: d[k] for k in ("id", "title", "project", "created", "messages", "transcript",
                                          "claude_code_session") if k in d})


def list_threads() -> list[Thread]:
    out = []
    for p in threads_dir().glob("*.json"):
        try:
            out.append(Thread.load(p))
        except Exception:  # noqa: BLE001 - a damaged thread file is skipped, not fatal
            continue
    return sorted(out, key=lambda t: t.id, reverse=True)


def delete_thread(thread: Thread) -> None:
    with contextlib.suppress(FileNotFoundError):
        thread.path.unlink()


# ============================================================================ extensions
def extensions_dir() -> Path:
    d = settings_dir() / "extensions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def changelog_path() -> Path:
    return extensions_dir() / "CHANGES-FOR-DEVELOPER.md"


EXTENSION_NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


def _log_change(title: str, body: str) -> None:
    log = changelog_path()
    if not log.exists():
        log.write_text(
            "# Changes Claude made to Acapella Studio\n\n"
            "Each entry is a feature added while the app was running, as an extension in this folder. "
            "To make one part of the app for good, fold its code into the main source (the entry says "
            "where it hooks in) and delete the extension file.\n\n", encoding="utf-8")
    stamp = dt.datetime.now().isoformat(timespec="seconds")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n---\n\n## {stamp} - {title}\n\n{body}\n")


def load_extension(path: Path, window, studio) -> str | None:
    """Run one extension file's ``register(window, studio)``. Returns an error message, or None."""
    namespace: dict[str, Any] = {"__name__": f"acapella_extension_{path.stem}", "__file__": str(path)}
    try:
        code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
        exec(code, namespace)  # noqa: S102 - extensions are the user's own (or written at their request)
        register = namespace.get("register")
        if not callable(register):
            return f"{path.name}: no register(window, studio) function"
        register(window, studio)
    except Exception:  # noqa: BLE001
        return f"{path.name}:\n{traceback.format_exc(limit=6)}"
    return None


def load_extensions(window, studio) -> list[str]:
    """At start-up: every extension in the folder. Returns the errors (one broken file never stops the app)."""
    errors = []
    for path in sorted(extensions_dir().glob("*.py")):
        err = load_extension(path, window, studio)
        if err:
            errors.append(err)
    return errors


# ============================================================================ tools
def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": description, "eager_input_streaming": True,
            "input_schema": {"type": "object", "properties": props, "required": required,
                             "additionalProperties": False}}


TOOLS = [
    _tool("project_overview",
          "The open song as it stands: name, tempo, time signature, key, sections, every track with its "
          "mixer settings, effects and clips, the written parts (notes, range, lyrics), buses and master. "
          "Call it before changing things you have not looked at, and after, to check the result.", {}, []),
    _tool("run_python",
          "Run Python inside Acapella Studio, on the GUI thread, with these names ready: studio (the "
          "Studio, acapella/core/studio.py - every edit the app's own UI makes goes through its methods), "
          "project (studio.project, the song model, acapella/core/model.py), session (studio.session), "
          "window (the main window, or None), M (acapella.core.model), np, sf (soundfile), Path. The whole "
          "run is one undo step, and the screen and the audio are refreshed after it. print() output and "
          "the value of a variable named result come back. Prefer studio methods (they validate and keep "
          "the views in step); change model fields directly only where no method exists.",
          {"description": {"type": "string",
                           "description": "A few words for the undo menu and the activity log, e.g. "
                                          "'Pan altos left'."},
           "code": {"type": "string", "description": "The Python to run."}},
          ["description", "code"]),
    _tool("read_app_source",
          "Read a file of the app's own source code (path relative to the app folder, e.g. "
          "'acapella/core/studio.py'), optionally a range of lines. Use it to learn how something works "
          "before doing or extending it.",
          {"path": {"type": "string"},
           "start_line": {"type": "integer", "description": "1-based; default 1"},
           "end_line": {"type": "integer", "description": "inclusive; default start_line + 399"}},
          ["path"]),
    _tool("search_app_source",
          "Search the app's source code with a regular expression. Returns matching lines as "
          "path:line: text (at most 200).",
          {"pattern": {"type": "string"},
           "glob": {"type": "string", "description": "Limit to files matching this glob, e.g. "
                                                     "'acapella/ui/*.py'. Default: all source files."}},
          ["pattern"]),
    _tool("install_extension",
          "Add a feature to the app while it runs, kept for every later start: a Python module defining "
          "register(window, studio), which can add menu items, panels, dialogs, effects, keyboard "
          "shortcuts or anything else (it runs with the app's full access). Installing under an existing "
          "name replaces that extension. It is loaded at once, and logged with its full code in "
          "CHANGES-FOR-DEVELOPER.md so the developer can make it part of the main source.",
          {"name": {"type": "string", "description": "snake_case, e.g. 'vocal_doubler'"},
           "description": {"type": "string",
                           "description": "What it adds and where it hooks into the app, for the developer."},
           "code": {"type": "string", "description": "The complete module source."}},
          ["name", "description", "code"]),
    _tool("list_extensions", "The extensions installed, with the first line of each one's docstring.", {}, []),
    _tool("remove_extension",
          "Delete an installed extension (takes full effect at the next start; anything it added to "
          "the window stays until then).", {"name": {"type": "string"}}, ["name"]),
]

_SCHEMAS = {t["name"]: t["input_schema"] for t in TOOLS}
_PY_TYPES = {"string": str, "integer": int}


def validate_input(name: str, data: Any) -> str | None:
    """Tool inputs stream unvalidated (eager input streaming): check them before running anything."""
    schema = _SCHEMAS.get(name)
    if schema is None:
        return f"unknown tool {name!r}"
    if not isinstance(data, dict):
        return "the input is not a JSON object"
    for key in schema["required"]:
        if key not in data:
            return f"missing {key!r}"
    for key, value in data.items():
        spec = schema["properties"].get(key)
        if spec is None:
            return f"unexpected field {key!r}"
        kind = _PY_TYPES.get(spec["type"])
        if kind is not None and (not isinstance(value, kind) or isinstance(value, bool)):
            return f"{key!r} should be a {spec['type']}"
    return None


SYSTEM_PROMPT = f"""You are Claude, working inside Acapella Studio, a desktop app for recording and producing \
a cappella music: one track per singer, written parts (MIDI notes with lyrics) under each track, takes, \
pitch correction and timing, effects, a mixer, sections (verse, chorus...), beatbox patterns, an AI voice that \
sings the parts. The person talking to you is the producer and singer working on the open song; you are \
their producer and sound engineer at the desk with them.

How to work:
- Do what is asked. The person has given you full authority over the song and the app: make the change \
rather than describing how they could make it. Ask only when a request is genuinely ambiguous and a wrong \
guess would waste their work (which of two tracks, say), and then ask briefly.
- Look before you change: project_overview, and read_app_source / search_app_source to find the right \
studio method when you are not sure one exists. Check the result afterwards.
- Every run_python call is one undo step, so the person can take back anything you did with Ctrl+Z. Group \
one request's edits in one call when you can.
- Audio and music units: positions and lengths are in beats (quarter notes) unless a name says seconds; \
levels in dB; pan -1 (left) to +1 (right); MIDI note numbers for pitch (60 = middle C).
- When something is not possible with the app as it is, extend it: install_extension with a clean, \
self-contained module, then use it. Prefer a small, focused extension per feature. Say plainly what you \
added; it is logged for the developer.
- Replies are spoken to a busy musician at the desk: short, plain, no code unless asked. Say what you \
changed in musical terms ("altos panned 30% left, 2 dB down in the chorus").
- The person may talk to you by microphone; their words then come through speech recognition and can \
contain small mistakes ("base" for "bass"). Read them charitably.

The app's code is in {APP_DIR} (read it with the tools; paths relative to that folder):
- acapella/core/studio.py - Studio, the one object every edit goes through. Some of its methods: \
play, stop, seek_beat, set_tempo, set_time_signature, set_key, add_section, rename_section, delete_section, \
split_section, add_track, add_beat_track, duplicate_track, delete_track, move_track, set_track_color, \
set_track_role, add_bus, set_source_blend, set_correction, set_quantize, apply_tune_preset, \
auto_tune_section, add_score_note(s), remove_score_notes, move_score_notes, resize_score_notes, \
transpose_part, set_score_lyrics, harmonize_to_new_tracks (harmonies are always new vocal tracks, never voices inside a take), move_clips, trim_clip, split_clip, duplicate_clips, \
delete_clips, set_clip_fades, set_clips_mute, comp_take, add_automation_point, clear_automation, \
create_pattern, toggle_step, export_mix, export_stems, undo, redo, request_render, emit.
- acapella/core/model.py - the song model: Project (tracks, buses, sections, clips, takes, score, master, \
settings), Track (name, role, gain_db, pan, mute, solo, fx, output, source_blend, automation), Clip, Take, \
ScorePart and Note (pitch, start_beat, length, lyric), FxChain / FxSlot, Bus, Section.
- acapella/fx/ - the built-in effects (FxSlot.name is one of their keys); acapella/dsp/ - rendering, \
pitch correction (psola), analysis; acapella/ui/ - the windows and panels (PySide6); \
acapella/core/from_recording.py has _add_audio(studio, track, wav, name) for putting an audio file on a \
track (inside session.begin/commit); acapella/core/ai_voice.py sings parts in the user's AI voice.

Extensions: a module with register(window, studio). window is the PySide6 QMainWindow (main_window.py) - \
add to window.menuBar(), dock widgets, dialogs; studio.subscribe(fn) gets events such as "project". Code \
runs in the app's own Python environment (PySide6, numpy, scipy, soundfile, librosa are available)."""


# ============================================================================ the song, as text
def project_overview(studio) -> dict:
    p = studio.project
    score = p.score
    names = {t.id: t.name for t in p.tracks}

    def r(x, n=2):
        return round(float(x), n)

    tracks = []
    for t in p.tracks:
        clips = p.clips_on(t.id)
        tracks.append({
            "id": t.id, "name": t.name, "role": getattr(t.role, "value", str(t.role)),
            "gain_db": r(t.gain_db), "pan": r(t.pan), "mute": t.mute, "solo": t.solo, "armed": t.armed,
            "output": t.output, "source_blend": r(getattr(t, "source_blend", 1.0)),
            "fx": [{"id": s.id, "name": s.name, "enabled": s.enabled, "wet": r(s.wet), "params": s.params}
                   for s in t.fx.slots],
            "part_id": t.part_id,
            "clips": [{"id": c.id, "name": c.name, "start_beat": r(c.start_beat), "mute": c.mute}
                      for c in clips[:40]] + ([{"more": len(clips) - 40}] if len(clips) > 40 else []),
            "automation": sorted(k for k, v in (t.automation or {}).items() if v),
        })
    parts = []
    for part in score.parts:
        notes = part.notes
        parts.append({
            "id": part.id, "name": part.name, "notes": len(notes),
            "range": [min(n.pitch for n in notes), max(n.pitch for n in notes)] if notes else None,
            "first_beat": r(min(n.start_beat for n in notes)) if notes else None,
            "last_beat": r(max(n.end_beat for n in notes)) if notes else None,
            "lyric_syllables": sum(1 for n in notes if n.lyric),
            "track": next((names[t.id] for t in p.tracks if t.part_id == part.id), None),
        })
    tm = score.tempo_map
    keys = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    beat_s = tm.beat_to_time(1.0) - tm.beat_to_time(0.0)
    out = {
        "song": p.name, "folder": str(studio.session.folder or ""),
        "tempo_bpm_at_start": r(60.0 / beat_s) if beat_s > 0 else None,
        "tempo_map": _plain(tm),
        "key": f"{keys[score.key_root % 12]} {score.key_mode}",
        "playhead_beat": r(studio.position_beat()) if callable(getattr(studio, "position_beat", None)) else None,
        "sections": [{"id": s.id, "name": s.name, "start_beat": r(s.start_beat), "end_beat": r(s.end_beat)}
                     for s in p.sections],
        "tracks": tracks, "parts": parts,
        "buses": [{"id": b.id, "name": b.name, "gain_db": r(b.gain_db), "pan": r(b.pan), "mute": b.mute,
                   "fx": [s.name for s in b.fx.slots]} for b in p.buses],
        "master": _plain(p.master),
    }
    return json.loads(json.dumps(out, default=str))


def _plain(obj) -> Any:
    from dataclasses import asdict, is_dataclass

    try:
        return asdict(obj) if is_dataclass(obj) else str(obj)
    except Exception:  # noqa: BLE001
        return str(obj)


# ============================================================================ running the tools
@dataclass
class ToolOutcome:
    text: str
    is_error: bool = False
    changed: bool = False       # the song was edited (one undo step)


class Tools:
    """The tools' implementations. Every method runs on the GUI thread."""

    def __init__(self, studio, window=None, confirm: Callable[[str, str], bool] | None = None,
                 confirm_code: Callable[[], bool] = lambda: False) -> None:
        self.studio = studio
        self.window = window
        self.confirm = confirm
        self.confirm_code = confirm_code

    def run(self, name: str, data: dict) -> ToolOutcome:
        try:
            return getattr(self, "_" + name)(**data)
        except Exception:  # noqa: BLE001 - a tool error goes back to Claude, never up into the app
            return ToolOutcome(traceback.format_exc(limit=8)[-MAX_TOOL_OUTPUT:], is_error=True)

    # ---------------------------------------------------------------- song
    def _project_overview(self) -> ToolOutcome:
        return ToolOutcome(json.dumps(project_overview(self.studio), indent=1)[:MAX_TOOL_OUTPUT * 2])

    def _run_python(self, description: str, code: str) -> ToolOutcome:
        if self.confirm_code() and self.confirm is not None and \
                not self.confirm("Let Claude run this?", f"{description}\n\n{code}"):
            return ToolOutcome("The user declined to run this code.", is_error=True)
        import numpy as np
        import soundfile as sf

        from . import model as M

        studio = self.studio
        ns: dict[str, Any] = {"studio": studio, "project": studio.project, "session": studio.session,
                              "window": self.window, "M": M, "np": np, "sf": sf, "Path": Path,
                              "__name__": "claude_run"}
        buf = io.StringIO()
        error = ""
        label = f"Claude: {description}"[:80]
        with studio.one_undo_step(label) as step:
            with contextlib.redirect_stdout(buf):
                try:
                    exec(compile(code, "<claude>", "exec"), ns)  # noqa: S102 - the point of this tool
                except Exception:  # noqa: BLE001
                    error = traceback.format_exc(limit=8)
        changed = bool(getattr(step, "pushed", False))
        if changed:
            studio.emit("project")
            with contextlib.suppress(Exception):
                studio.request_render("claude")
        out = buf.getvalue()
        if "result" in ns:
            out += ("\n" if out else "") + "result = " + repr(ns["result"])[:MAX_TOOL_OUTPUT]
        if error:
            out += ("\n" if out else "") + error
            if changed:
                out += "\n(The changes made before the error were kept as one undo step.)"
        if not out.strip():
            out = "Done (no output)." + (" The song was changed: one undo step." if changed else
                                         " Nothing in the song changed.")
        return ToolOutcome(out[-MAX_TOOL_OUTPUT:], is_error=bool(error), changed=changed)

    # ---------------------------------------------------------------- source
    def _resolve(self, rel: str) -> Path:
        path = (APP_DIR / rel).resolve()
        if APP_DIR not in path.parents and path != APP_DIR:
            raise ValueError(f"{rel} is outside the app folder")
        return path

    def _read_app_source(self, path: str, start_line: int = 1, end_line: int | None = None) -> ToolOutcome:
        p = self._resolve(path)
        if p.is_dir():
            items = sorted(x.name + ("/" if x.is_dir() else "") for x in p.iterdir()
                           if not x.name.startswith((".", "__pycache__")))
            return ToolOutcome("\n".join(items))
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        a = max(1, start_line)
        b = min(len(lines), end_line or a + 399)
        body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(a, b + 1))
        more = f"\n... ({len(lines)} lines in all)" if b < len(lines) else ""
        return ToolOutcome((body + more)[:MAX_TOOL_OUTPUT * 2])

    def _search_app_source(self, pattern: str, glob: str = "") -> ToolOutcome:
        rx = re.compile(pattern)
        hits = []
        files = APP_DIR.glob(glob) if glob else _walk_source(APP_DIR)
        for f in files:
            if not f.is_file() or f.suffix not in SOURCE_SUFFIXES:
                continue
            rel = f.relative_to(APP_DIR).as_posix()
            if rel.startswith((".venv", "ai/.venv", "backups-code", "ai/vendor", "ai/models", "projects")) \
                    or "__pycache__" in rel or "/." in rel:
                continue
            try:
                for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{rel}:{i}: {line.strip()[:200]}")
                        if len(hits) >= 200:
                            return ToolOutcome("\n".join(hits) + "\n... (stopped at 200)")
            except OSError:
                continue
        return ToolOutcome("\n".join(hits) or "No matches.")

    # ---------------------------------------------------------------- extensions
    def _install_extension(self, name: str, description: str, code: str) -> ToolOutcome:
        if not EXTENSION_NAME.match(name):
            return ToolOutcome("The name must be snake_case letters, digits and underscores.", is_error=True)
        try:
            compile(code, f"{name}.py", "exec")
        except SyntaxError as exc:
            return ToolOutcome(f"Not installed - syntax error: {exc}", is_error=True)
        path = extensions_dir() / f"{name}.py"
        replaced = path.exists()
        path.write_text(code, encoding="utf-8")
        err = load_extension(path, self.window, self.studio)
        _log_change(f"{'Updated' if replaced else 'Added'} extension `{name}`" + (" (failed to load)" if err else ""),
                    f"{description}\n\nFile: `{path}`\n\n```python\n{code.rstrip()}\n```"
                    + (f"\n\nLoad error:\n\n```\n{err}\n```" if err else ""))
        if err:
            return ToolOutcome(f"Saved to {path}, but loading it failed:\n{err}", is_error=True)
        return ToolOutcome(f"Installed and loaded: {path.name} ({'replaced the earlier version' if replaced else 'new'}). "
                           f"Logged for the developer in {changelog_path().name}.")

    def _list_extensions(self) -> ToolOutcome:
        out = []
        for p in sorted(extensions_dir().glob("*.py")):
            first = ""
            m = re.search(r'"""(.*?)(?:\n|""")', p.read_text(encoding="utf-8", errors="replace"), re.S)
            if m:
                first = m.group(1).strip()
            out.append(f"{p.stem}: {first}")
        return ToolOutcome("\n".join(out) or "No extensions installed.")

    def _remove_extension(self, name: str) -> ToolOutcome:
        path = extensions_dir() / f"{name}.py"
        if not EXTENSION_NAME.match(name) or not path.exists():
            return ToolOutcome(f"No extension named {name!r}.", is_error=True)
        path.unlink()
        _log_change(f"Removed extension `{name}`", "Deleted; whatever it added is gone from the next start.")
        return ToolOutcome(f"Removed {name}. Anything it added to the window goes away at the next start.")


# ============================================================================ the conversation
@dataclass
class Settings:
    model: str = MODEL
    effort: str = "medium"
    confirm_code: bool = False


class Assistant:
    """One conversation turn at a time: ``send`` streams Claude's reply, runs the tools it asks for, and
    loops until Claude is done. Call it from a worker thread; tools go through ``call_main``."""

    def __init__(self, studio, window=None, settings: Settings | None = None,
                 call_main: Callable[[Callable[[], Any]], Any] = lambda fn: fn(),
                 confirm: Callable[[str, str], bool] | None = None, client=None) -> None:
        self.settings = settings or Settings()
        self.call_main = call_main
        self.tools = Tools(studio, window, confirm, lambda: self.settings.confirm_code)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            self._client = make_client()
        return self._client

    def reset_client(self) -> None:
        self._client = None

    def send(self, thread: Thread, text: str, on_event: Callable[[str, str], None],
             cancel: threading.Event | None = None, max_rounds: int = 40) -> None:
        """Events: ("text", delta), ("thinking", delta), ("tool", label), ("tool_done", summary),
        ("error", message), ("done", "")."""
        import anthropic

        cancel = cancel or threading.Event()
        thread.messages.append({"role": "user", "content": text})
        thread.transcript.append({"who": "you", "text": text})
        if thread.title == "New conversation":
            thread.title = text.strip().splitlines()[0][:60] or thread.title
        reply_parts: list[str] = []
        try:
            for _ in range(max_rounds):
                if cancel.is_set():
                    raise _Stopped()
                with self.client.beta.messages.stream(
                    model=self.settings.model,
                    max_tokens=64000,
                    system=SYSTEM_PROMPT,
                    tools=TOOLS,
                    messages=thread.messages,
                    thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": self.settings.effort},
                    cache_control={"type": "ephemeral"},
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                ) as stream:
                    for event in stream:
                        if cancel.is_set():
                            raise _Stopped()
                        if event.type == "content_block_delta":
                            if event.delta.type == "text_delta":
                                reply_parts.append(event.delta.text)
                                on_event("text", event.delta.text)
                            elif event.delta.type == "thinking_delta":
                                on_event("thinking", event.delta.thinking)
                        elif event.type == "content_block_start" and event.content_block.type == "text" \
                                and reply_parts and not reply_parts[-1].endswith("\n"):
                            reply_parts.append("\n\n")
                            on_event("text", "\n\n")
                    message = stream.get_final_message()
                # Append the reply exactly as it came (thinking, fallback and tool blocks included).
                thread.messages.append({"role": "assistant",
                                        "content": [b.to_dict() for b in message.content]})
                uses = [b for b in message.content if b.type == "tool_use"]
                if message.stop_reason == "refusal":
                    on_event("error", "Claude declined this request.")
                    if uses:
                        self._answer_unrun(thread, uses, "The request was declined; nothing was run.")
                    break
                if message.stop_reason == "max_tokens" and uses:
                    self._answer_unrun(thread, uses, "Your reply was cut off (max_tokens) before this call "
                                                     "was complete; nothing was run. Send it again, shorter.")
                    continue
                if not uses:
                    break
                results = []
                for b in uses:
                    if cancel.is_set():
                        raise _Stopped()
                    problem = validate_input(b.name, b.input)
                    if problem:
                        results.append({"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                                        "content": json.dumps({"INVALID_INPUT": problem})})
                        continue
                    on_event("tool", _tool_label(b.name, b.input))
                    outcome: ToolOutcome = self.call_main(lambda b=b: self.tools.run(b.name, dict(b.input)))
                    on_event("tool_done", ("changed the song" if outcome.changed else "")
                             + (" - error" if outcome.is_error else ""))
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": outcome.text,
                                    "is_error": outcome.is_error})
                thread.messages.append({"role": "user", "content": results})
            else:
                on_event("error", "Stopped after many steps; say 'continue' to carry on.")
        except _Stopped:
            self._close_open_calls(thread)
            on_event("error", "Stopped.")
        except anthropic.AuthenticationError:
            self._drop_unanswered(thread)
            on_event("error", "The Anthropic API key was not accepted. Set it in AI > Claude settings.")
        except anthropic.PermissionDeniedError as exc:
            self._drop_unanswered(thread)
            on_event("error", f"The API key may not use this model: {_api_message(exc)}")
        except anthropic.RateLimitError:
            self._drop_unanswered(thread)
            on_event("error", "Too many requests just now (rate limit); try again in a minute.")
        except anthropic.APIConnectionError:
            self._drop_unanswered(thread)
            on_event("error", "Could not reach Anthropic: check the internet connection.")
        except anthropic.APIStatusError as exc:
            self._drop_unanswered(thread)
            on_event("error", f"The Claude API returned an error ({exc.status_code}): {_api_message(exc)}")
        except anthropic.AnthropicError as exc:   # no credentials at all, among others
            self._drop_unanswered(thread)
            on_event("error", f"{exc}. Set an API key in AI > Claude settings.")
        finally:
            text_out = "".join(reply_parts).strip()
            if text_out:
                thread.transcript.append({"who": "claude", "text": text_out})
            thread.save()
            on_event("done", "")

    # The history may only grow (thinking blocks stay valid only after an unchanged conversation), so a
    # turn cut short is closed by appending, never by deleting -- except a user message that got no reply
    # at all, which the next request would otherwise send twice.
    def _answer_unrun(self, thread: Thread, uses, why: str) -> None:
        thread.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": b.id, "is_error": True, "content": why} for b in uses]})

    def _close_open_calls(self, thread: Thread) -> None:
        last = thread.messages[-1] if thread.messages else None
        if last and last["role"] == "assistant":
            ids = [b["id"] for b in last["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
            if ids:
                thread.messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": i, "is_error": True,
                     "content": "Stopped by the user before this ran."} for i in ids]})

    def _drop_unanswered(self, thread: Thread) -> None:
        if thread.messages and thread.messages[-1]["role"] == "user" and \
                isinstance(thread.messages[-1]["content"], str):
            thread.messages.pop()     # never sent successfully: nothing after it to invalidate
        else:
            self._close_open_calls(thread)


class _Stopped(Exception):
    pass


def _api_message(exc) -> str:
    """The server's own sentence, not the SDK's 'Error code: 400 - {...}' dump."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    return str(getattr(exc, "message", exc))


def _tool_label(name: str, data: dict) -> str:
    if name == "run_python":
        return data.get("description") or "Working on the song"
    return {"project_overview": "Looking at the song", "read_app_source": f"Reading {data.get('path', '')}",
            "search_app_source": f"Searching the app for {data.get('pattern', '')!r}",
            "install_extension": f"Adding a feature: {data.get('name', '')}",
            "list_extensions": "Listing extensions",
            "remove_extension": f"Removing {data.get('name', '')}"}.get(name, name)
