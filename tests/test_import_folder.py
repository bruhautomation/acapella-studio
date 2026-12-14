"""Sheet-music imports: one folder per source file, reused on re-import (not a new "name (n)" each time)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from acapella.ui.sheet_import import import_folder  # noqa: E402


def finish(folder: Path, src: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps({"source": str(src), "midi": "parts.mid"}), encoding="utf-8")
    (folder / "parts.mid").write_bytes(b"MThd")


def test_the_same_file_reuses_its_folder_and_old_copies_go(tmp_path):
    root = tmp_path / "imports"
    a = tmp_path / "one" / "musescore.pdf"
    b = tmp_path / "two" / "musescore.pdf"
    for f in (a, b):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"%PDF")
    first = import_folder(a, root)
    assert first == root / "musescore"
    finish(first, a)
    other = import_folder(b, root)                     # same name, different file
    assert other == root / "musescore (2)"
    finish(other, b)
    finish(root / "musescore (3)", a)                  # an older duplicate run of a, as before this fix
    again = import_folder(a, root)
    assert again == root / "musescore (3)"             # the latest run of a, cleared for the new result
    assert not (again / "result.json").exists() and not (again / "parts.mid").exists()
    assert not (root / "musescore").exists()           # the older copy of a is gone
    assert (root / "musescore (2)" / "result.json").exists()   # b is untouched
