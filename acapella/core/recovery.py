"""Crash recovery: notice that Acapella Studio did not close properly, and offer the song back.

While Acapella Studio runs, a small marker file in ``<settings>/recovery`` names the song
open in it, and for a song that has never been saved, a snapshot of it (written
on the same schedule as autosave). A clean exit removes both. A marker whose
process is gone means a crash, a power cut or a kill: the next launch offers
to reopen what was there.

A saved song needs no snapshot -- autosave keeps its own folder at most a few
seconds behind -- so its marker only says which song it was.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ..util.serial import from_jsonable, to_jsonable
from .model import Project


def recovery_dir() -> Path:
    from .prefs import settings_dir

    return settings_dir() / "recovery"


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        import ctypes

        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259                           # STILL_ACTIVE
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@dataclass
class Leftover:
    """What a run that did not exit cleanly had open."""
    marker: Path
    song: str                 # the song's folder, or "" for one never saved
    snapshot: Path | None     # the unsaved song's last state
    name: str
    when: str

    def describe(self) -> str:
        where = f"saved at {self.song}" if self.song else "never saved"
        try:
            stamp = dt.datetime.fromisoformat(self.when)
            when = f"{stamp.day} {stamp:%b} at {stamp:%H:%M}"
        except (TypeError, ValueError):
            when = self.when or "earlier"
        return f"“{self.name}” ({where}), last touched {when}"


class Guard:
    """This run's marker. One per running app (the Studio owns it)."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = Path(folder) if folder else recovery_dir()
        self.pid = os.getpid()
        tag = str(self.pid)
        if (self.folder / f"running-{tag}.json").exists():
            # A run that crashed had this process id (Windows reuses them).
            # Its marker and unsaved copy must not be overwritten by ours.
            tag = f"{self.pid}-{int(time.time())}"
        self.marker = self.folder / f"running-{tag}.json"
        self.snapshot = self.folder / f"unsaved-{tag}.json"
        self._song = ""
        self._name = ""

    def start(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._write()

    def note(self, project: Project, song_folder: Path | None) -> None:
        """The song now open (call on open, new, and every save)."""
        self._song = str(song_folder) if song_folder else ""
        self._name = project.name
        if self._song and self.snapshot.exists():
            self.snapshot.unlink(missing_ok=True)          # saved now: no snapshot needed
        self._write()

    def snapshot_unsaved(self, project: Project) -> None:
        """Keep an unsaved song's state where the next launch can find it."""
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.snapshot.with_suffix(".tmp")
        tmp.write_text(json.dumps(to_jsonable(project)), encoding="utf-8")
        tmp.replace(self.snapshot)
        self._name = project.name
        self._write()

    def stop(self) -> None:
        """A clean exit: nothing to offer next time."""
        for path in (self.marker, self.snapshot):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def _write(self) -> None:
        payload = {
            "pid": self.pid, "song": self._song, "name": self._name,
            "snapshot": str(self.snapshot) if self.snapshot.exists() else "",
            "when": dt.datetime.now().isoformat(timespec="seconds"),
        }
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = self.marker.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            tmp.replace(self.marker)
        except OSError:
            pass                                   # recovery is a safety net, never a failure


def leftovers(folder: Path | None = None) -> list[Leftover]:
    """Markers left by runs that are no longer running, newest first."""
    folder = Path(folder) if folder else recovery_dir()
    found: list[Leftover] = []
    for marker in folder.glob("running-*.json") if folder.is_dir() else []:
        try:
            data = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        try:
            pid = int(data.get("pid", 0))
        except (TypeError, ValueError):
            pid = 0
        # A live process owns the marker, unless a run with a reused process id
        # set this plain-named one aside by taking a suffixed name for itself.
        superseded = (marker.name == f"running-{pid}.json"
                      and any(folder.glob(f"running-{pid}-*.json")))
        if _alive(pid) and not superseded:
            continue
        snap = Path(data["snapshot"]) if data.get("snapshot") else None
        if snap is not None and not snap.exists():
            snap = None
        if not data.get("song") and snap is None:
            discard(Leftover(marker, "", None, "", ""))   # an empty song: nothing lost
            continue
        found.append(Leftover(marker, data.get("song", ""), snap,
                              data.get("name") or "Untitled Song", data.get("when", "")))
    return sorted(found, key=lambda l: l.when, reverse=True)


def load_snapshot(left: Leftover) -> Project:
    data = json.loads(Path(left.snapshot).read_text(encoding="utf-8"))
    return from_jsonable(Project, data)


def discard(left: Leftover) -> None:
    for path in (left.marker, left.snapshot):
        if path is not None:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
