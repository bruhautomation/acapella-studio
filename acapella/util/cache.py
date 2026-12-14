"""Content-addressed caches for expensive DSP results."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import uuid
from pathlib import Path
from typing import Any

from .serial import to_jsonable


def digest(*parts: Any) -> str:
    """Stable short hash of anything JSON-able (dataclasses included)."""
    h = hashlib.blake2b(digest_size=16)
    for part in parts:
        if isinstance(part, (bytes, bytearray)):
            h.update(part)
        else:
            h.update(
                json.dumps(to_jsonable(part), sort_keys=True, default=str).encode("utf-8")
            )
        h.update(b"\x00")
    return h.hexdigest()


def file_identity(path: Path) -> tuple[str, int, int]:
    """(name, size, mtime) -- enough to notice a file changed, cheap to read."""
    try:
        st = path.stat()
        return (path.name, st.st_size, int(st.st_mtime))
    except OSError:
        return (path.name, -1, -1)


#: A cache entry is one clip's processed audio, so its size follows the sample
#: rate: 0.77 MB for a 4 s clip at 48 kHz, about 46 MB for a 60 s take at
#: 192 kHz. A count is therefore no bound at all -- 4000 entries is 3 GB of one
#: and 180 GB of the other -- so the real budget is in bytes. Forty gain nudges
#: on one clip at 192 kHz write 1.8 GB, and each is a distinct content hash, so
#: without eviction the project folder reaches tens of gigabytes in a session.
DEFAULT_MAX_BYTES = 4 * 1024 ** 3
#: Eviction runs from put(), which is already off the GUI thread, once an eighth
#: of either budget has gone by since the last pass: 512 MB written at the
#: default byte budget, or an eighth of ``max_entries`` in puts. So the cache
#: overshoots by at most an eighth, and a scan -- a glob and a stat per entry,
#: measured at 230 ms for 4000 entries and under a millisecond for the ~90 that
#: 192 kHz clips fit into the byte budget -- happens eight times per budget's
#: worth of rendering rather than once per write. Measured over 4000 puts, that
#: leaves put() at 1.44 ms, the same as before it pruned at all.
_PRUNE_FRACTION = 8


class DiskCache:
    """Small pickle-backed cache keyed by :func:`digest`.

    Bounded by both ``max_entries`` and ``max_bytes``, and it bounds itself:
    nothing outside ever called :meth:`prune`, so render/ grew without limit for
    the life of a project.
    """

    def __init__(self, folder: Path, extension: str = ".bin", max_entries: int = 4000,
                 max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.folder = Path(folder)
        self.extension = extension
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._since_prune_bytes = 0
        self._since_prune_puts = 0
        self.folder.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: str) -> Path:
        # Cache keys carry readable prefixes with ':' separators, which Windows
        # will not accept in a filename, so the on-disk name is a hash.
        safe = hashlib.blake2b(key.encode("utf-8"), digest_size=16).hexdigest()
        return self.folder / f"{safe}{self.extension}"

    def get(self, key: str) -> Any | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            with path.open("rb") as handle:
                return pickle.load(handle)
        except Exception:  # noqa: BLE001 - a corrupt entry is just a miss
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def put(self, key: str, value: Any) -> None:
        path = self.path_for(key)
        # A unique scratch name per write: the render thread and the analysis
        # thread can be caching the same key at the same moment, and on Windows
        # two writers sharing one temp file collide instead of racing harmlessly.
        tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
        written = 0
        try:
            with tmp.open("wb") as handle:
                pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            written = tmp.stat().st_size
            tmp.replace(path)
        except Exception:  # noqa: BLE001 - caching is best effort
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return
        self._since_prune_bytes += written
        self._since_prune_puts += 1
        if self._prune_due():
            self.prune()

    def _prune_due(self) -> bool:
        return (
            self._since_prune_puts >= max(1, self.max_entries // _PRUNE_FRACTION)
            or self._since_prune_bytes >= max(1, self.max_bytes // _PRUNE_FRACTION)
        )

    def prune(self) -> None:
        """Drop the oldest entries until the cache is inside both budgets.

        Tolerant of entries vanishing mid-scan: the render worker and the
        analysis worker write and evict behind each other's backs, so a path
        from the glob can be gone by the time it is stat'ed. Doing the stat
        inside the sort key raised FileNotFoundError out of the render thread.
        """
        self._since_prune_bytes = 0
        self._since_prune_puts = 0
        # On Windows a file another thread has open (a write in progress, or an
        # entry being read) refuses to go; that must not escape put() into the
        # render thread. It is simply left for the next pass.
        for stale in self.folder.glob("*.tmp"):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                continue
        entries = []
        for path in self.folder.glob(f"*{self.extension}"):
            if path.name.endswith(".tmp"):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue          # another worker got there first
            entries.append((stat.st_mtime, stat.st_size, path))
        entries.sort()

        held = sum(size for _mtime, size, _path in entries)
        kept = len(entries)
        for _mtime, size, path in entries:      # oldest first
            if kept <= self.max_entries and held <= self.max_bytes:
                break
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue          # open in another thread: try again next pass
            kept -= 1
            held -= size

    def clear(self) -> None:
        for entry in self.folder.glob(f"*{self.extension}"):
            entry.unlink(missing_ok=True)
