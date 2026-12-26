"""Project persistence and the in-memory session that the UI edits.

A project on disk is a folder, not a file:

    My Song.acapproj/
        song.acap        JSON: the whole Project dataclass
        audio/           recorded takes (immutable wav)
        render/          cache of processed audio, safe to delete
        exports/         bounces
        backups/         timestamped copies of song.acap
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import json
import os
import shutil
import time
import zlib
from pathlib import Path
from typing import Callable, Iterator

from ..util.serial import from_jsonable, to_jsonable
from .model import Project, SCHEMA_VERSION

PROJECT_SUFFIX = ".acapproj"
SONG_FILE = "song.acap"
MAX_BACKUPS = 30
#: Autosave runs seconds after every edit. Rotating a backup each time meant 30
#: backups covered about three minutes, so a mistake noticed later was already
#: unrecoverable. Automatic saves back up at most this often; a save you ask
#: for always does.
BACKUP_INTERVAL_SECONDS = 300.0
#: Repeats of a mergeable edit this close together are one undo step: a fader
#: drag is one gesture, not two hundred.
MERGE_SECONDS = 1.0
#: How many undo steps are kept.
UNDO_LIMIT = 200
#: ...and how much memory they may hold. A step is a whole-project snapshot, so
#: the step count alone is not a bound on anything: a finished arrangement
#: snapshots to 1.29 MB of JSON and 200 of those were measured holding 259 MB.
#: Snapshots are kept deflated (14x on project JSON, see :data:`_PACK_LEVEL`),
#: which brings that same history to 18 MB; this budget is the backstop for a
#: song several times larger again.
UNDO_BYTES = 64 * 1024 * 1024
#: zlib level 1, not the default 6: on the 1.29 MB snapshot above level 1 takes
#: 5.3 ms for 14.1x and level 6 takes 10.7 ms for 18.6x. Both are noise against
#: the 95 ms the snapshot itself costs and the 2.3 ms to inflate it again is
#: noise against the 158 ms _restore spends rebuilding the dataclasses.
_PACK_LEVEL = 1
#: Open edits kept before the oldest is dropped. A begin() whose commit or
#: cancel never came is a caller bug; the LIFO stack stays correct, and
#: :attr:`Session.unbalanced_begins` counts what was absorbed.
MAX_OPEN_EDITS = 16


class SessionError(RuntimeError):
    pass


#: What reading a damaged song file can raise: bad bytes, bad JSON, or JSON of
#: the wrong shape. (json.JSONDecodeError and UnicodeDecodeError are ValueErrors.)
_UNREADABLE = (ValueError, TypeError, KeyError, AttributeError)


class ProjectExistsError(SessionError):
    """Save As was aimed at a folder that already holds a different song."""


class RecoveredProjectError(SessionError):
    """An automatic save was refused because the project came from a backup."""


def project_folder(path: str | Path) -> Path:
    """The folder the project named by ``path`` lives in.

    Appends the suffix instead of replacing one: ``Path.with_suffix`` throws
    away everything from the last dot onwards, so "Mvt. 3 - Agnus Dei" became
    "Mvt.acapproj" -- and "Mvt. 4 - Sanctus" became the same folder, so Save As
    wrote the copy on top of the original.
    """
    path = Path(path)
    if path.name.lower().endswith(PROJECT_SUFFIX):
        return path
    return path.with_name(path.name + PROJECT_SUFFIX)


def song_name_for(path: str | Path) -> str:
    """The song name a project folder stands for: the suffix off, nothing else.

    ``Path(path).stem`` truncates at the last dot the same way
    :func:`project_folder` used to, which is how "Bach Cantata No. 4" became a
    song called "Bach Cantata No".
    """
    name = Path(path).name
    if name.lower().endswith(PROJECT_SUFFIX):
        name = name[: -len(PROJECT_SUFFIX)]
    return name or "Untitled Song"


@dataclasses.dataclass
class EditGroup:
    """What :meth:`Session.group` hands back: did the group become a step?"""

    label: str = ""
    pushed: bool = False


def _migrate(project: Project, from_version: int) -> None:
    """Bring an older project up to the current schema.

    Values that were simply absent get their dataclass defaults for free; this
    is only for settings whose *stored* value would now be wrong.
    """
    if from_version < 2:
        # The guide predates version 2, so every older file has it stored as
        # off. It is a practice aid and never reaches an export, so switching
        # it on is the behaviour the defaults now promise.
        project.settings.guide_tones_enabled = True
    if from_version < 3:
        # Per-note edits used to be keyed by time into the clip. They are now
        # keyed by time into the take, so that splitting or trimming a clip
        # cannot orphan them; shift the old keys by where each clip started.
        for clip in project.clips:
            shift = float(clip.source_start)
            if abs(shift) < 1e-9:
                continue
            correction = clip.correction
            correction.note_offsets = {
                _rekey(key, shift): value
                for key, value in correction.note_offsets.items()
            }
            correction.note_bypass = [_rekey(k, shift) for k in correction.note_bypass]
            clip.quantize.note_time_offsets = {
                _rekey(key, shift): value
                for key, value in clip.quantize.note_time_offsets.items()
            }
    if from_version < 4:
        # Per-note edits used to be three parallel dictionaries spread across
        # the pitch and timing settings. They are now one record per note, so
        # that a note can carry everything the editor's tools set on it.
        for clip in project.clips:
            for key, value in (clip.correction.note_offsets or {}).items():
                clip.note_edit(key).pitch = float(value)
            for key in clip.correction.note_bypass or []:
                clip.note_edit(key).bypass = True
            for key, value in (clip.quantize.note_time_offsets or {}).items():
                clip.note_edit(key).time = float(value)
            clip.correction.note_offsets = {}
            clip.correction.note_bypass = []
            clip.quantize.note_time_offsets = {}
            clip.prune_note_edits()
    if from_version < 7:
        # Rows were 84 px by default; the header needs 58, and 64 fits a third more parts on a laptop.
        # Only the old default moves: a row someone sized by hand keeps its height.
        for track in project.tracks:
            if track.height == 84:
                track.height = 64
    # Every version (it only ever adds a missing mark): a vocal track named for beatboxing ("Vocal
    # percussion", "Beatbox", "VP") that was saved before tracks had a type is a percussion track, so it
    # gets Beat Box and Steps rather than Notes and Pitch.
    from .model import PartRole, looks_like_percussion

    for track in project.tracks:
        if track.kind == "voice" and track.role == PartRole.OTHER and looks_like_percussion(track.name):
            track.role = PartRole.VOCAL_PERCUSSION
    project.schema_version = SCHEMA_VERSION


def _rekey(key: str, shift: float) -> str:
    try:
        return f"{float(key) + shift:.3f}"
    except (TypeError, ValueError):
        return key


class Session:
    """Owns the live :class:`Project` plus its folder, undo stack and dirty flag."""

    def __init__(self, project: Project, folder: Path | None = None) -> None:
        self.project = project
        self.folder = Path(folder) if folder else None
        self._dirty = False
        #: Undo/redo steps, deflated -- see :meth:`_pack`.
        self._undo: list[bytes] = []
        self._redo: list[bytes] = []
        #: What each step was ("move clip", "rename"...), newest last, for Edit > Undo history. Kept
        #: beside the stacks rather than in them; history() lines them up with what is really there.
        self._undo_names: list[str] = []
        self._redo_names: list[str] = []
        self._listeners: list[Callable[[str], None]] = []
        self._suspend_depth = 0
        #: A digest of the song as it was when it was last unchanged (saved, opened, new), taken from the
        #: first undo step pushed after that (its "before" is exactly that song). Undo and redo that land
        #: back on it leave the song unchanged -- no "Save the current song first?" for a song whose every
        #: edit was undone. None: not known yet, or no clean state to return to (a recovered song).
        self._clean_digest: str | None = None
        self._group_depth = 0
        #: Open edits: (label, merge, snapshot before). Nothing reaches the
        #: undo stack until commit, which is where "did anything change?" can
        #: finally be answered. ``None`` for a snapshot means a tick that is
        #: already known to fold into the step on the stack -- see :meth:`begin`.
        self._pending: list[tuple[str, bool, str | None]] = []
        #: The project as commit() last saw it, ready to be the next begin()'s
        #: "before" instead of a second serialisation. See :meth:`_before`.
        self._baseline: str | None = None
        self._last_label: str | None = None
        self._last_commit = 0.0
        self._last_backup = 0.0
        #: Begins that were absorbed because their commit never came.
        self.unbalanced_begins = 0
        #: Set when song.acap could not be read and a backup was opened instead.
        self.recovered_from: Path | None = None

    # -- construction ------------------------------------------------------
    @classmethod
    def new(cls, name: str = "Untitled Song") -> "Session":
        now = dt.datetime.now().isoformat(timespec="seconds")
        proj = Project(name=name, created=now, modified=now)
        return cls(proj)

    @classmethod
    def open(cls, folder: str | Path) -> "Session":
        folder = Path(folder)
        song = folder / SONG_FILE if folder.is_dir() else folder
        if song.name != SONG_FILE:
            raise SessionError(f"{folder} is not an Acapella Studio song")
        if not song.exists():
            raise SessionError(f"no {SONG_FILE} in {folder}")
        # A damaged song file must not mean a lost song: fall back to the newest
        # backup that reads, and say so. "Damaged" includes a file that parses
        # as JSON but is not a song (a truncated write can leave a bare list or
        # a field of the wrong type), which used to crash the open instead.
        recovered = None
        try:
            project = cls._read(song)
        except SessionError:
            raise                       # written by a newer Acapella Studio: not damage
        except _UNREADABLE as exc:
            project = None
            for backup in sorted((song.parent / "backups").glob("song-*.acap"), reverse=True):
                try:
                    project = cls._read(backup)
                    recovered = backup
                    break
                except (SessionError, OSError, *_UNREADABLE):
                    continue
            if project is None:
                raise SessionError(f"{song} is damaged and has no readable backup: {exc}")
        session = cls(project, song.parent)
        session.recovered_from = recovered
        if recovered is not None:
            session._dirty = True           # so the recovered state gets written back
        return session

    @staticmethod
    def _read(path: Path) -> Project:
        """One song file as a Project; raises if it is not a readable song."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path.name} does not hold a song")
        version = int(data.get("schema_version", 1))
        if version > SCHEMA_VERSION:
            raise SessionError(
                f"project was written by a newer version of the app "
                f"(schema {version} > {SCHEMA_VERSION})"
            )
        project = from_jsonable(Project, data)
        _migrate(project, version)
        if "hearing_defaults" not in (data.get("settings") or {}):
            project.settings.click_enabled = project.settings.monitor_enabled = False
        from ..fx.plugins import plain_states

        plain_states(project)          # states the audio server saved in JUCE's text form
        return project

    # -- paths -------------------------------------------------------------
    def _require_folder(self) -> Path:
        if self.folder is None:
            raise SessionError("project has not been saved yet")
        return self.folder

    @property
    def audio_dir(self) -> Path:
        return self._ensure(self._require_folder() / "audio")

    @property
    def render_dir(self) -> Path:
        return self._ensure(self._require_folder() / "render")

    @property
    def export_dir(self) -> Path:
        return self._ensure(self._require_folder() / "exports")

    @property
    def backup_dir(self) -> Path:
        return self._ensure(self._require_folder() / "backups")

    @staticmethod
    def _ensure(p: Path) -> Path:
        p.mkdir(parents=True, exist_ok=True)
        return p

    def take_path(self, take_id: str) -> Path:
        take = self.project.take_by_id(take_id)
        if take is None:
            raise SessionError(f"unknown take {take_id}")
        return self.audio_dir / take.file

    # -- saving ------------------------------------------------------------
    def save(self, folder: str | Path | None = None, *, backup: bool | None = None,
             automatic: bool = False, overwrite: bool = False) -> Path:
        """Write the project. ``backup``: True always, False never, None throttled.

        Saving to a new folder -- Save As -- takes the recordings along. Takes
        are found relative to the project folder, so switching folders without
        copying ``audio/`` left every take in the copy silent, and autosave then
        kept writing to that copy.

        ``automatic`` marks an autosave, which is refused while this project was
        opened from a backup: writing the recovered state over a song.acap that
        may hold newer work has to be the user's own decision. ``overwrite``
        allows a Save As onto a folder that already holds a different song,
        which is otherwise refused.
        """
        if automatic and self.recovered_from is not None:
            raise RecoveredProjectError(
                f"this song was opened from the backup {self.recovered_from.name}; "
                f"save it yourself to write that state over {SONG_FILE}"
            )
        if folder is not None:
            folder = project_folder(folder)
            if not overwrite:
                self._refuse_foreign_project(folder)
            folder.mkdir(parents=True, exist_ok=True)
            old = self.folder
            if old is not None and old.resolve() != folder.resolve():
                self._copy_audio(old / "audio", folder / "audio")
            self.folder = folder
        else:
            old = self.folder
        try:
            song = self._write(backup)
        except BaseException:
            # A Save As that failed (disk full, no permission, drive unplugged)
            # must leave the session where it was: autosave and Ctrl+S would
            # otherwise keep writing to a folder the save never reached.
            self.folder = old
            raise
        self.notify("saved")
        return song

    def _write(self, backup: bool | None) -> Path:
        target = self._require_folder()
        song = target / SONG_FILE

        now = time.monotonic()
        due = backup if backup is not None else (
            now - self._last_backup >= BACKUP_INTERVAL_SECONDS
        )
        if song.exists():
            if self.recovered_from is not None:
                self._set_aside_damaged(song)
            elif due:
                # A backup that cannot be made (locked or read-only backups
                # folder) is no reason to refuse the save itself.
                with contextlib.suppress(OSError):
                    self._rotate_backup(song)
                    self._last_backup = now

        self.project.modified = dt.datetime.now().isoformat(timespec="seconds")
        from ..fx.plugins import pack_states

        # A VST3's own state can run to most of a megabyte; the song keeps it packed.
        payload = json.dumps(pack_states(to_jsonable(self.project)), indent=2)
        tmp = song.with_suffix(".acap.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(payload)
            # The rename below is atomic, but the bytes behind it are not on the
            # platter until they are flushed: a power loss here is the main way
            # song.acap ends up unparseable, which is what sends the next open
            # to a backup hours behind.
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(song)          # atomic on Windows for same-volume renames
        self.recovered_from = None
        self._dirty = False
        self._clean_digest = None           # the next step's "before" is the saved song
        # project.modified changed, so a snapshot commit() cached is now stale.
        self._baseline = None
        return song

    def _refuse_foreign_project(self, folder: Path) -> None:
        """Never let Save As write over an unrelated song.

        The Save As dialog offers folder names, and one mistyped name lands on
        last week's arrangement; overwriting its song.acap cannot be undone.
        Saving over our own folder, or over a copy of this same song, is the
        point of the command and always allowed.
        """
        song = folder / SONG_FILE
        if not song.exists():
            return
        if self.folder is not None and self.folder.resolve() == folder.resolve():
            return
        try:
            data = json.loads(song.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return            # nothing identifiable to protect
        if not isinstance(data, dict):
            return
        # created is stamped once when the song is made, so it still matches
        # across Save As copies of the same song -- which are not foreign.
        if (str(data.get("name", "")) == self.project.name
                and str(data.get("created", "")) == self.project.created):
            return
        raise ProjectExistsError(
            f"{folder.name} already holds a different song "
            f"({data.get('name') or 'unnamed'})"
        )

    def _set_aside_damaged(self, song: Path) -> None:
        """Keep the song.acap we could not read, under its own name.

        It may hold work newer than the backup that was opened, so it must
        survive the save that is about to replace it. Not a normal rotation:
        filing an unreadable file among the good backups would age a readable
        one out of the pool.
        """
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        with contextlib.suppress(OSError):
            shutil.copy2(song, self.backup_dir / f"damaged-{stamp}.acap")

    @property
    def recovery_notice(self) -> str:
        """One line naming the backup a damaged project was opened from.

        Empty unless :attr:`recovered_from` is set. Somebody has to say the word
        "backup": an open that silently falls back looks exactly like opening
        the wrong project, and the next edit makes the older state permanent.
        """
        backup = self.recovered_from
        if backup is None:
            return ""
        stamp = backup.stem.replace("song-", "", 1)
        try:
            when = dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S")
        except ValueError:
            try:
                when = dt.datetime.fromtimestamp(backup.stat().st_mtime)
            except OSError:
                when = None
        shown = when.isoformat(sep=" ", timespec="seconds") if when else "an unknown time"
        return (
            f"{SONG_FILE} could not be read, so this song was opened from the "
            f"backup {backup.name} of {shown}. Anything done since then is still "
            f"in the damaged file; saving keeps it aside under backups/damaged-*."
        )

    @staticmethod
    def _copy_audio(source: Path, dest: Path) -> None:
        if not source.is_dir():
            return
        dest.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            if item.is_file() and not (dest / item.name).exists():
                shutil.copy2(item, dest / item.name)

    def _rotate_backup(self, song: Path) -> None:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(song, self.backup_dir / f"song-{stamp}.acap")
        backups = sorted(self.backup_dir.glob("song-*.acap"))
        for old in backups[:-MAX_BACKUPS]:
            old.unlink(missing_ok=True)

    # -- change tracking / undo -------------------------------------------
    @property
    def dirty(self) -> bool:
        return self._dirty

    @staticmethod
    def _digest(blob) -> str:
        import hashlib

        data = blob.encode("utf-8") if isinstance(blob, str) else bytes(blob)
        return hashlib.blake2b(data, digest_size=16).hexdigest()

    def mark_clean(self) -> None:
        """This state is the unchanged song (a fresh song's automatic first track, say)."""
        self._dirty = False
        self._clean_digest = None

    def snapshot(self) -> str:
        return json.dumps(to_jsonable(self.project), separators=(",", ":"))

    def _restore(self, blob: str) -> None:
        self.project = from_jsonable(Project, json.loads(blob))

    @staticmethod
    def _pack(blob: str) -> bytes:
        return zlib.compress(blob.encode("utf-8"), _PACK_LEVEL)

    @staticmethod
    def _unpack(packed: bytes) -> str:
        return zlib.decompress(packed).decode("utf-8")

    def _before(self) -> str:
        """The project as it stands, reusing what commit() already serialised.

        commit() has to serialise the project anyway to answer "did anything
        change?", and the project cannot change between that commit and the next
        begin without going through begin -- so serialising again here was pure
        waste, and it was half the cost of every edit. Anything that steps
        outside that contract (a save, which stamps ``modified``; undo and redo;
        a cancelled edit that mutated something anyway) drops the baseline, so
        the worst a mistake can cost is the snapshot we used to take regardless.
        """
        blob, self._baseline = self._baseline, None
        return blob if blob is not None else self.snapshot()

    def _folds_into_open_step(self, label: str) -> bool:
        """Would committing ``label`` now merge into the step already on the stack?

        Asked in begin() rather than in commit() so a tick that is going to fold
        can skip snapshotting altogether. begin and commit are microseconds
        apart next to :data:`MERGE_SECONDS`, so the answer is the one commit()
        used to reach.
        """
        return bool(
            self._undo
            and label == self._last_label
            and time.monotonic() - self._last_commit <= MERGE_SECONDS
        )

    def _push(self, blob: str, name: str = "") -> None:
        """Add an undo step, bounded by steps *and* by bytes."""
        if not self._dirty:
            # The song was unchanged up to this step: its "before" is the clean song.
            self._clean_digest = self._digest(blob)
        self._undo.append(self._pack(blob))
        self._undo_names.append(name or "edit")
        del self._undo[:-UNDO_LIMIT]
        held = sum(len(step) for step in self._undo)
        while len(self._undo) > 1 and held > UNDO_BYTES:
            held -= len(self._undo.pop(0))
        del self._undo_names[:-len(self._undo)]

    def begin(self, label: str = "", merge: bool = False) -> None:
        """Open an edit. Call before mutating the project.

        ``merge`` marks a continuous control (fader, knob, slider): repeats of
        the same label within :data:`MERGE_SECONDS` of the last one fold into a
        single undo step.
        """
        if self._suspend_depth:
            return
        merge = bool(merge)
        if merge and not self._pending and self._folds_into_open_step(label):
            # A tick in the middle of a gesture. Its "before" can only ever be
            # thrown away -- the step it folds into is already on the stack --
            # so take no snapshot at all. This is the fader drag that cost
            # 239 ms of frozen GUI per pixel of travel on a real song.
            self._pending.append((label, True, None))
        else:
            self._pending.append((label, merge, self._before()))
        if len(self._pending) > MAX_OPEN_EDITS:
            # An unbalanced begin. The LIFO stack stays correct and the leak is
            # bounded, but count it: absorbing it silently is how it stays.
            self.unbalanced_begins += len(self._pending) - MAX_OPEN_EDITS
            del self._pending[:-MAX_OPEN_EDITS]

    def cancel(self) -> None:
        """Close an edit that changed nothing. Redo history is left alone."""
        if self._suspend_depth:
            return
        if self._pending:
            self._pending.pop()
        # A cancelled edit is allowed to have mutated something on its way to
        # deciding it failed, so what commit() cached is no longer trustworthy.
        self._baseline = None

    def commit(self, reason: str = "edit") -> bool:
        """Close an edit. It becomes an undo step only if something changed.

        Deciding here rather than in begin() is what stops a no-op -- clicking
        a clip edge without moving it, renaming to the same name -- from adding
        an undo step that "does nothing" and from wiping out redo.

        Returns True when this commit pushed a new undo step. A caller that
        wants to undo its own work later cannot get that from the stack depth,
        which stops growing once history saturates at :data:`UNDO_LIMIT`; a
        merged tick, a no-op and an edit inside a :meth:`group` all return
        False, because none of them put a step of their own on the stack.
        """
        if self._suspend_depth:
            self._baseline = None      # the project changed with nobody watching
        pushed = False
        if self._pending and not self._suspend_depth:
            label, merge, before = self._pending.pop()
            if before is None:
                # A folding tick: nothing to compare against, and the step it
                # belongs to is already on the stack. Keep the gesture's clock
                # running so the rest of it keeps folding.
                self._last_commit = time.monotonic()
                self._redo.clear()
                self._baseline = None
            else:
                after = self.snapshot()
                if before == after:
                    self._baseline = after
                    self.notify(reason)
                    return False
                now = time.monotonic()
                merged = (
                    merge and self._undo and label == self._last_label
                    and now - self._last_commit <= MERGE_SECONDS
                )
                if not merged:
                    self._push(before, label or reason)
                    pushed = True
                self._redo.clear()
                self._last_label = label if merge else None
                self._last_commit = now
                self._baseline = after
        if not self._group_depth:
            # Inside a group the outermost group decides, in _close_group, by
            # comparing snapshots: a group that changed nothing must not leave
            # the song "unsaved" with no undo step to explain it.
            self._dirty = True
        self.notify(reason)
        return pushed

    @contextlib.contextmanager
    def group(self, label: str = "", reason: str = "edit") -> Iterator[EditGroup]:
        """Make everything done inside the block a single undo step.

        For a command built out of other commands -- "use this take for the
        section" comps the take and then moves the workflow board on -- where
        each part begins and commits for itself and the user expects one Ctrl+Z.
        The inner commits still notify, so the UI refreshes as it did, but they
        add no steps of their own; the group snapshots once on the way in and
        pushes at most one step on the way out, and only if the project really
        changed. Nesting is allowed: the outermost group owns the step.

        The value yielded says afterwards whether a step was pushed::

            with session.group("use take") as step:
                ...
            if step.pushed:
                ...
        """
        step = EditGroup(label=label)
        if self._suspend_depth or self._group_depth:
            self._group_depth += 1
            try:
                yield step
            finally:
                self._group_depth -= 1
            return
        before = self._before()
        self._group_depth += 1
        self._suspend_depth += 1
        try:
            yield step
        finally:
            self._suspend_depth -= 1
            self._group_depth -= 1
            # Even a body that raised leaves its half-made change undoable.
            self._close_group(step, before, reason)

    def _close_group(self, step: EditGroup, before: str, reason: str) -> None:
        after = self.snapshot()
        self._baseline = after
        self._pending.clear()          # an inner begin that never closed
        if after != before:
            self._push(before, step.label or reason)
            self._redo.clear()
            self._last_label = None
            self._last_commit = time.monotonic()
            self._dirty = True
            step.pushed = True
        self.notify(reason)

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._pending.clear()
        self._last_label = None
        self._baseline = None
        self._redo.append(self._pack(self.snapshot()))
        self._redo_names.append(self._undo_names.pop() if self._undo_names else "edit")
        del self._redo_names[:-len(self._redo)]
        blob = self._unpack(self._undo.pop())
        self._restore(blob)
        self._dirty = self._digest(blob) != self._clean_digest
        self.notify("undo")
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._pending.clear()
        self._last_label = None
        self._baseline = None
        name = self._redo_names.pop() if len(self._redo_names) >= len(self._redo) and self._redo_names else "edit"
        self._push(self.snapshot(), name)
        blob = self._unpack(self._redo.pop())
        self._restore(blob)
        self._dirty = self._digest(blob) != self._clean_digest
        self.notify("redo")
        return True

    def history(self) -> tuple[list[str], list[str]]:
        """(undo steps oldest first, redo steps next-to-redo first): what each one was."""
        def lined_up(names: list[str], count: int) -> list[str]:
            names = names[-count:] if count else []
            return ["edit"] * (count - len(names)) + names

        done = lined_up(self._undo_names, len(self._undo))
        ahead = lined_up(self._redo_names, len(self._redo))
        return done, list(reversed(ahead))

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # -- observers ---------------------------------------------------------
    def subscribe(self, fn: Callable[[str], None]) -> None:
        self._listeners.append(fn)

    def notify(self, reason: str) -> None:
        for fn in list(self._listeners):
            fn(reason)
