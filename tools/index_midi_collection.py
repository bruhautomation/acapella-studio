"""Index a folder of MIDI files for the Song library, using every core (the app's own scan uses one).

    python tools/index_midi_collection.py "C:/Users/me/Downloads/Lakh MIDI/Christmas"

Writes Acapella Studio's midi_collection.json (see acapella/core/midi_collection.py). Files already indexed and
unchanged are skipped. The MIDI files are only read.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core import midi_collection as mc  # noqa: E402


def _one(args):
    path, root = args
    entry = mc.describe(Path(path), Path(root))
    entry["root"] = str(root)
    return path, entry


def main(folder: str) -> None:
    root = Path(folder).resolve()
    data = mc.load_index()
    if str(root) not in data["folders"]:
        data["folders"].append(str(root))
    todo = []
    for path in mc.midi_files(root):
        old = data["entries"].get(str(path))
        stat = path.stat()
        if old and old.get("size") == stat.st_size and old.get("mtime") == int(stat.st_mtime) \
                and old.get("v") == mc.INDEX_VERSION:
            continue
        todo.append((str(path), str(root)))
    print(f"{len(todo)} file(s) to read in {root}")
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        for i, (path, entry) in enumerate(pool.map(_one, todo, chunksize=4), 1):
            data["entries"][path] = entry
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s")
                mc.save_index(data)
    mc.save_index(data)
    errors = sum(1 for e in data["entries"].values() if e.get("error") and e.get("root") == str(root))
    print(f"done in {time.time() - t0:.0f}s; {errors} unreadable; index at {mc.index_path()}")


if __name__ == "__main__":
    main(sys.argv[1])
