"""Managing the AI voices: what each one is, and renaming, copying, removing and restoring them.

A voice is a folder ``ai/voices/<name>/`` (see ai_voice.py and voice_training.py):

- ``prompt.wav`` + ``prompt.json`` + ``info.json``: the quick voice (the singing model copies it from
  that 15 s clip). Re-making the voice rewrites these three.
- ``session/``: the recordings of a training session, if it had one.
- ``rvc/``: the trained model, if it was trained (``train_state.pth`` only lets training resume).
- ``settings.json``: written here, never by the engine, so it survives a re-make: a description, where
  the voice came from, the track roles it is meant for, singing defaults, and former names.
- ``sources/``: copies of the recordings a voice was made from (kept from now on by Make my AI voice).

Removing a voice never deletes it: the folder moves to ``ai/voices/_trash/`` and can be restored.
Songs keep their sung takes either way -- they are ordinary audio files in each song's folder.
Nothing here needs Qt.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import ai_voice as AV

TRASH = "_trash"
SETTINGS = "settings.json"
#: Only lets an interrupted training resume; far too big (over a gigabyte) to copy or export.
RESUME_ONLY = "train_state.pth"

PROVIDERS = {
    "recording": "Your own singing",
    "elevenlabs": "ElevenLabs",
    "other": "Another AI or recording",
}
ROLES = ["soprano", "alto", "tenor", "baritone", "bass", "lead", "harmony", "vocal_bass"]
DEFAULTS = {
    "description": "",
    "provider": "",            # one of PROVIDERS; "" = not recorded
    "made_from": "",           # free text: what the clip was
    "elevenlabs_voice_id": "",
    "roles": [],
    "octave_offset": 0,        # added to the octave Sing parts picks from the voice's range
    "quality": "",             # a key of AV.QUALITY; "" = Sing parts' own default
    "use_trained": True,       # re-voice with the trained model, when there is one
    "index_rate": 0.5,         # trained model: how much it leans on your recorded sound (rvc.convert)
    "protect": 0.33,           # trained model: how much consonants keep the singing model's clarity
    "aliases": [],             # former names (songs' takes are named after the voice when sung)
    "made": "",
    "sources": [],
}


class VoiceError(Exception):
    """A plain-words reason a voice action could not be done."""


def root() -> Path:
    return AV.VOICES


def trash_root() -> Path:
    return root() / TRASH


def clean_name(name: str) -> str:
    """A voice name the engine can use as a folder name (the engine's own rule, ai/core/voice.slug)."""
    return re.sub(r"[^A-Za-z0-9 _-]", "", name or "").strip()


# ---------------------------------------------------------------------------- reading
@dataclass
class Voice:
    name: str
    folder: Path
    info: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)

    @property
    def trained(self) -> dict:
        f = self.folder / "rvc" / "info.json"
        try:
            return json.loads(f.read_text(encoding="utf-8")) if (self.folder / "rvc" / "model.pth").exists() else {}
        except (OSError, ValueError):
            return {"trained": "?"}

    @property
    def session_takes(self) -> list[Path]:
        return sorted((self.folder / "session").glob("*.wav"))

    @property
    def sample(self) -> Path | None:
        p = self.folder / "prompt.wav"
        return p if p.exists() else None

    @property
    def provider(self) -> str:
        """Who made the sound the voice was copied from: a key of PROVIDERS."""
        p = self.settings.get("provider") or ""
        if p in PROVIDERS:
            return p
        # Not recorded for voices made before this window existed. The ElevenLabs voices were
        # made by engine/elevenlabs_voices_check.py and named "EL <part>".
        if self.name.startswith("EL "):
            return "elevenlabs"
        return ""

    @property
    def provider_guessed(self) -> bool:
        return not (self.settings.get("provider") in PROVIDERS)

    def engine_text(self) -> str:
        bits = ["SoulX-Singer (copies the voice from a 15 s clip)"]
        t = self.trained
        if t:
            rounds = t.get("epoch")
            bits.append(f"+ a trained model of the voice (RVC, {rounds} rounds" if rounds else
                        "+ a trained model of the voice (RVC")
            bits[-1] += f", {t['trained']})" if t.get("trained") else ")"
        return " ".join(bits)

    def made(self) -> dt.datetime | None:
        s = self.settings.get("made")
        if s:
            try:
                return dt.datetime.fromisoformat(s)
            except ValueError:
                pass
        stamps = [p.stat().st_mtime for p in (self.folder / "prompt.wav", self.folder / "info.json") if p.exists()]
        return dt.datetime.fromtimestamp(min(stamps)) if stamps else None

    def sources_text(self) -> str:
        """Where the voice came from, as far as can be told."""
        lines = []
        prov = self.provider
        if prov:
            lines.append(PROVIDERS[prov] + (" (guessed from the name)" if self.provider_guessed else ""))
        if self.settings.get("made_from"):
            lines.append(self.settings["made_from"])
        for s in self.settings.get("sources") or []:
            lines.append(f"Recording: {s}")
        if self.info.get("seconds"):
            heard = (self.info.get("words_heard") or "").strip()
            lines.append(f"A {self.info['seconds']} s clip" + (f": “{_short(heard, 90)}”" if heard else ""))
        takes = self.session_takes
        if takes:
            lines.append(f"{len(takes)} training recordings ({_session_minutes(self.folder):.1f} min)")
        return "\n".join(lines) or "Not recorded"

    def range_text(self) -> str:
        r = self.info.get("range", "")
        lo, hi = _session_range(self.folder)
        if lo and hi:
            lo, hi = (x.replace("♯", "#").replace("♭", "b") for x in (lo, hi))
            r = (r + "; " if r else "") + f"training recordings {lo} - {hi}"
        return r or "Unknown"

    def size(self) -> int:
        return folder_size(self.folder)

    def all_names(self) -> list[str]:
        return [self.name, *[a for a in self.settings.get("aliases") or [] if a != self.name]]


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _session_checks(folder: Path) -> dict:
    f = folder / "session" / "session.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def _session_minutes(folder: Path) -> float:
    return sum(float(c.get("seconds", 0) or 0) for c in _session_checks(folder).values()) / 60.0


_NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _midi(note: str) -> int | None:
    m = re.match(r"^([A-G])([#♯b♭]?)(-?\d+)$", note.strip())
    if not m:
        return None
    acc = {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2), 0)
    return _NOTE[m.group(1)] + acc + 12 * (int(m.group(3)) + 1)


def _session_range(folder: Path) -> tuple[str, str]:
    checks = _session_checks(folder).values()
    lows = [c["low_note"] for c in checks if c.get("low_note") and _midi(c["low_note"]) is not None]
    highs = [c["high_note"] for c in checks if c.get("high_note") and _midi(c["high_note"]) is not None]
    if not lows or not highs:
        return "", ""
    return min(lows, key=_midi), max(highs, key=_midi)


def folder_size(folder: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(folder):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def human_size(n: int) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def _read_json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load(folder: Path) -> Voice:
    info = _read_json(folder / "info.json")
    settings = dict(DEFAULTS)
    settings.update(_read_json(folder / SETTINGS))
    return Voice(name=folder.name, folder=folder, info=info, settings=settings)


def is_voice(folder: Path) -> bool:
    return folder.is_dir() and not folder.name.startswith("_") and (folder / "prompt.json").exists()


def voices() -> list[Voice]:
    """Every voice, by name."""
    r = root()
    if not r.exists():
        return []
    return sorted((load(d) for d in r.iterdir() if is_voice(d)), key=lambda v: v.name.lower())


def get(name: str) -> Voice:
    d = root() / name
    if not is_voice(d):
        raise VoiceError(f"There is no voice called “{name}”.")
    return load(d)


def settings_for(name: str) -> dict:
    """A voice's settings with the defaults filled in (the defaults alone if it has none)."""
    s = dict(DEFAULTS)
    s.update(_read_json(root() / name / SETTINGS))
    return s


# ---------------------------------------------------------------------------- songs that use a voice
def song_files(extra: list[str] | None = None) -> list[Path]:
    """The songs to look in: the projects folder plus the recently opened songs."""
    out: list[Path] = []
    seen: set[str] = set()
    candidates = []
    projects = AV.AI_DIR.parent / "projects"
    if projects.exists():
        candidates += [p for p in projects.iterdir() if p.is_dir()]
    candidates += [Path(p) for p in extra or []]
    for p in candidates:
        f = p / "song.acap" if p.is_dir() else p
        key = str(f.resolve()).lower() if f.exists() else ""
        if key and key not in seen and f.name == "song.acap":
            seen.add(key)
            out.append(f)
    return out


def songs_using(all_voices: list[Voice], songs: list[Path]) -> dict[str, list[tuple[str, int]]]:
    """{voice name: [(song name, number of sung takes)]}, from the takes' names ("AI voice (<name>)")."""
    owner = {}
    for v in all_voices:
        for n in v.all_names():
            owner.setdefault(f"{AV.TAKE_PREFIX} ({n})", v.name)
    found: dict[str, dict[str, int]] = {v.name: {} for v in all_voices}
    for f in songs:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        song = f.parent.stem                       # the song's folder name, as it shows in Open
        for take in data.get("takes") or []:
            who = owner.get(take.get("name") or "")
            if who:
                found[who][song] = found[who].get(song, 0) + 1
    return {k: sorted(v.items()) for k, v in found.items()}


# ---------------------------------------------------------------------------- changing a voice
def save_settings(name: str, **changes) -> dict:
    folder = root() / name
    if not folder.is_dir():
        raise VoiceError(f"There is no voice called “{name}”.")
    s = _read_json(folder / SETTINGS)
    for k, v in changes.items():
        if k not in DEFAULTS:
            raise VoiceError(f"Unknown voice setting: {k}")
        s[k] = v
    (folder / SETTINGS).write_text(json.dumps(s, indent=1), encoding="utf-8")
    full = dict(DEFAULTS)
    full.update(s)
    return full


def _check_new_name(new: str, current: Path | None = None) -> str:
    """``current``: the folder being renamed, which may keep its own name or
    change only its case without that counting as "already a voice"."""
    clean = clean_name(new)
    if not clean:
        raise VoiceError("Give the voice a name (letters, numbers, spaces, - and _).")
    if clean.startswith("_"):
        raise VoiceError("A voice name can't start with _.")
    if clean != new.strip():
        raise VoiceError(f"A voice name can only use letters, numbers, spaces, - and _ "
                         f"(“{clean}” would work).")
    target = root() / clean
    if target.exists() and not (current is not None and _same_folder(target, current)):
        raise VoiceError(f"There is already a voice called “{clean}”.")
    return clean


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return a.samefile(b)
    except OSError:
        return False


def rename(old: str, new: str) -> str:
    """Rename a voice. Songs keep their takes (named after the old name); the old name is remembered so
    "Used in" still finds them."""
    src = get(old).folder
    if new.strip() == old:
        return old
    new = _check_new_name(new, current=src)
    if new == old:
        return old
    dst = root() / new
    src.rename(dst)
    info = _read_json(dst / "info.json")
    if info:
        info["name"] = new
        (dst / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    s = _read_json(dst / SETTINGS)
    aliases = [a for a in s.get("aliases", []) if a != new]
    if old not in aliases:
        aliases.append(old)
    s["aliases"] = aliases
    (dst / SETTINGS).write_text(json.dumps(s, indent=1), encoding="utf-8")
    work = root() / "_work" / f"train-{old}"
    if work.is_dir() and not (root() / "_work" / f"train-{new}").exists():
        try:
            work.rename(root() / "_work" / f"train-{new}")
        except OSError:
            pass                     # only training's scratch space
    return new


def _copy(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(RESUME_ONLY))


def duplicate(name: str, new: str = "") -> str:
    """A copy of a voice under a new name (for trying settings out). The trained model is copied too,
    but not its resume-training state."""
    v = get(name)
    new = _check_new_name(new or _free_name(f"{name} copy"))
    dst = root() / new
    _copy(v.folder, dst)
    info = _read_json(dst / "info.json")
    if info:
        info["name"] = new
        (dst / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    s = _read_json(dst / SETTINGS)
    s["aliases"] = []
    s["made"] = dt.datetime.now().isoformat(timespec="seconds")
    s["made_from"] = (f"A copy of “{name}”" + (f". {s['made_from']}" if s.get("made_from") else ""))
    (dst / SETTINGS).write_text(json.dumps(s, indent=1), encoding="utf-8")
    return new


def _free_name(base: str) -> str:
    base = clean_name(base) or "Voice"
    if not (root() / base).exists():
        return base
    k = 2
    while (root() / f"{base} {k}").exists():
        k += 1
    return f"{base} {k}"


# ---------------------------------------------------------------------------- removing and restoring
@dataclass
class Removed:
    name: str
    folder: Path         # where it is in the trash
    removed: dt.datetime


def remove(name: str) -> Removed:
    """Move a voice to the trash folder (``ai/voices/_trash``). Nothing is deleted."""
    v = get(name)
    when = dt.datetime.now()
    trash = trash_root()
    trash.mkdir(parents=True, exist_ok=True)
    dst = trash / f"{when:%Y%m%d-%H%M%S}-{name}"
    k = 2
    while dst.exists():
        dst = trash / f"{when:%Y%m%d-%H%M%S}-{k}-{name}"
        k += 1
    v.folder.rename(dst)
    (dst / "removed.json").write_text(json.dumps({"name": name, "removed": when.isoformat(timespec="seconds")}),
                                      encoding="utf-8")
    return Removed(name, dst, when)


def removed_voices() -> list[Removed]:
    """Voices in the trash, most recently removed first."""
    t = trash_root()
    out = []
    if t.exists():
        for d in t.iterdir():
            meta = _read_json(d / "removed.json")
            if not d.is_dir() or not meta:
                continue
            try:
                when = dt.datetime.fromisoformat(meta.get("removed", ""))
            except ValueError:
                when = dt.datetime.fromtimestamp(d.stat().st_mtime)
            out.append(Removed(meta.get("name") or d.name, d, when))
    return sorted(out, key=lambda r: r.removed, reverse=True)


def restore(item: Removed) -> str:
    """Put a removed voice back. If its name was taken meanwhile it comes back as "<name> (restored)"."""
    if not item.folder.is_dir():
        raise VoiceError(f"“{item.name}” is no longer in the removed voices folder.")
    name = item.name if not (root() / item.name).exists() else _free_name(f"{item.name} restored")
    dst = root() / name
    item.folder.rename(dst)
    (dst / "removed.json").unlink(missing_ok=True)
    if name != item.name:
        info = _read_json(dst / "info.json")
        if info:
            info["name"] = name
            (dst / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        s = _read_json(dst / SETTINGS)
        s["aliases"] = [*s.get("aliases", []), item.name]
        (dst / SETTINGS).write_text(json.dumps(s, indent=1), encoding="utf-8")
    return name


# ---------------------------------------------------------------------------- export / import
EXPORT_SUFFIX = ".acapvoice"
#: Voices exported while the app was called Strata: the same zip, still imported.
OLD_EXPORT_SUFFIXES = (".stratavoice",)


def export(name: str, dest: Path) -> Path:
    """One file (a zip) holding the voice, to back it up or move it to another computer. The trained
    model is included; its resume-training state is not."""
    v = get(name)
    dest = Path(dest)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _dirs, files in os.walk(v.folder):
            for f in files:
                if f == RESUME_ONLY:
                    continue
                full = Path(dirpath) / f
                z.write(full, Path(v.name) / full.relative_to(v.folder))
    return dest


def import_voice(src: Path, name: str = "") -> str:
    """Add a voice from an exported file. Returns its name (a free one if the name is taken)."""
    try:
        z = zipfile.ZipFile(src)
    except (OSError, zipfile.BadZipFile) as exc:
        raise VoiceError(f"That isn't an exported voice file ({exc}).") from exc
    with z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        tops = {n.replace("\\", "/").split("/", 1)[0] for n in names}
        if len(tops) != 1 or not any(n.replace("\\", "/").endswith("/prompt.json") for n in names):
            raise VoiceError("That file doesn't hold an AI voice (no prompt.json in one folder).")
        top = tops.pop()
        new = _free_name(clean_name(name or top) or "Imported voice")
        dst = root() / new
        dst.mkdir(parents=True)
        base = dst.resolve()
        try:
            for n in names:
                rel = n.replace("\\", "/").split("/", 1)[1]
                target = (dst / rel).resolve()
                if base not in target.parents:
                    raise VoiceError("That voice file has a path that points outside its folder.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(n) as fin, open(target, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
        except Exception:
            shutil.rmtree(dst, ignore_errors=True)
            raise
    info = _read_json(dst / "info.json")
    if info and info.get("name") != new:
        info["name"] = new
        (dst / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if new != top:
        s = _read_json(dst / SETTINGS)
        s["aliases"] = [*s.get("aliases", []), top]
        (dst / SETTINGS).write_text(json.dumps(s, indent=1), encoding="utf-8")
    return new


# ---------------------------------------------------------------------------- recording where a voice came from
def note_made(name: str, source: Path | None, provider: str = "recording", made_from: str = "") -> None:
    """After Make my AI voice: keep a copy of the recording it came from (so it can be re-made later) and
    when it was made. Earlier settings (description, roles...) are kept."""
    folder = root() / name
    if not folder.is_dir():
        return
    s = _read_json(folder / SETTINGS)
    s["made"] = dt.datetime.now().isoformat(timespec="seconds")
    if provider and not s.get("provider"):
        s["provider"] = provider
    if made_from:
        s["made_from"] = made_from
    if source is not None and Path(source).is_file():
        keep = folder / "sources"
        keep.mkdir(exist_ok=True)
        dst = keep / Path(source).name
        if Path(source).resolve() != dst.resolve():
            shutil.copy2(source, dst)
        sources = [x for x in s.get("sources", []) if x != dst.name]
        s["sources"] = [*sources, dst.name]
    (folder / SETTINGS).write_text(json.dumps(s, indent=1), encoding="utf-8")


def remake_sources(v: Voice) -> list[tuple[str, Path, str]]:
    """What a voice can be re-made from: [(label, audio file, words)], best first."""
    out = []
    words = (v.info.get("words_heard") or "").strip()
    for s in reversed(v.settings.get("sources") or []):
        p = v.folder / "sources" / s
        if p.exists():
            out.append((f"The recording it was made from ({s})", p, ""))
    first = v.folder / "session" / "01-middle.wav"
    if first.exists():
        from .voice_training import SCRIPT

        out.append(("Its training recording “A song in your comfortable range”", first, SCRIPT[0].lyrics))
    if v.sample is not None:
        out.append(("Its own 15 s clip (the same sound, words checked again)", v.sample, words))
    return out


# ---------------------------------------------------------------------------- ElevenLabs
ELEVENLABS_API = "https://api.elevenlabs.io/v1/voices/"


def elevenlabs_key() -> str:
    return os.environ.get("ELEVENLABS_API_KEY", "").strip()


def delete_from_elevenlabs(voice_id: str, key: str | None = None, opener=None) -> None:
    """Delete a voice from the ElevenLabs account it belongs to (cannot be undone there)."""
    import urllib.error
    import urllib.request

    key = key if key is not None else elevenlabs_key()
    if not voice_id:
        raise VoiceError("Acapella Studio doesn't know which ElevenLabs voice this came from.")
    if not key:
        raise VoiceError("No ElevenLabs API key (set ELEVENLABS_API_KEY).")
    req = urllib.request.Request(ELEVENLABS_API + voice_id, method="DELETE", headers={"xi-api-key": key})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=20) as resp:
            if getattr(resp, "status", 200) >= 300:
                raise VoiceError(f"ElevenLabs answered {resp.status}.")
    except urllib.error.HTTPError as exc:
        raise VoiceError(f"ElevenLabs refused: {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise VoiceError(f"Couldn't reach ElevenLabs: {exc.reason}") from exc
