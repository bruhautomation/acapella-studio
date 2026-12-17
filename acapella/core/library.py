"""The built-in song library: a short list of very simple songs, each in four-part harmony (Soprano, Alto,
Tenor, Bass), to open and start singing harmony with -- public-domain tunes arranged for the app, and classic
carols and hymns in public-domain settings from the Open Hymnal Project and the Mutopia Project.

Everything lives in ``library/`` beside the app:

* ``manifest.json`` -- one entry per piece: title, composer, arranger/editor, voicing, style, difficulty,
  the source page, the edition's licence, and the files;
* ``pieces/<id>/`` -- ``parts.mid`` (the parts as the app imports them, with their lyrics), and for the
  carols and hymns the engraved ``score.pdf`` and the edition's source;
* ``LICENSES/`` -- the licence texts the editions are published under.

``tools/simple_songs.py`` writes the arranged songs and the manifest; tests/test_library.py checks every piece
imports cleanly as four voices.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .from_recording import APP_DIR

LIBRARY_DIR = APP_DIR / "library"

#: The order the filters list them in.
DIFFICULTIES = ("Easy", "Medium", "Hard")


@dataclass
class Piece:
    id: str
    title: str
    composer: str
    voicing: str                      # "SATB", "TTBB", "SSA", "SAATB", ...
    style: str                        # "Chorale", "Carol", "Madrigal", ...
    difficulty: str                   # one of DIFFICULTIES
    parts: int
    licence: str                      # short name, e.g. "Public domain", "CC BY 4.0"
    licence_file: str                 # under LICENSES/
    source_url: str
    midi: str                         # relative to the library folder
    score: str = ""                   # the engraved score, relative to the library folder
    arranger: str = ""
    editor: str = ""
    language: str = ""
    bars: int = 0
    bar_one_beat: float = 0.0         # where bar 1 starts (after a pickup), in beats
    part_names: list[str] = field(default_factory=list)
    notes: str = ""                   # anything worth knowing ("repeats written out", "verse 2 on the repeat")
    root: Path = LIBRARY_DIR

    @property
    def midi_path(self) -> Path:
        return self.root / self.midi

    @property
    def score_path(self) -> Path | None:
        return self.root / self.score if self.score else None

    def credit(self) -> str:
        """One line for the status bar and the details pane."""
        if self.licence == "Your own file":                  # a song of the user's own MIDI folder
            return f"{self.title}, from your MIDI files ({self.midi_path})."
        who = self.composer
        if self.arranger:
            who += f", arr. {self.arranger}"
        return f"{self.title} — {who}. Edition by {self.editor or 'unknown'}, {self.licence}."

    def haystack(self) -> str:
        return " ".join(str(v) for v in (self.title, self.composer, self.arranger, self.editor, self.voicing,
                                         self.style, self.language, self.notes) if v).lower()


def load(root: str | Path | None = None) -> list[Piece]:
    """The library's pieces, in the manifest's order; empty when the library is not installed."""
    root = Path(root) if root else LIBRARY_DIR
    manifest = root / "manifest.json"
    if not manifest.exists():
        return []
    data = json.loads(manifest.read_text(encoding="utf-8"))
    known = set(Piece.__dataclass_fields__) - {"root"}
    return [Piece(root=root, **{k: v for k, v in entry.items() if k in known}) for entry in data["pieces"]]


def matches(piece: Piece, text: str = "", voicing: str = "", style: str = "", difficulty: str = "") -> bool:
    """Does the piece pass the library window's search box and filters? Empty means "any"."""
    if voicing and piece.voicing != voicing:
        return False
    if style and piece.style != style:
        return False
    if difficulty and piece.difficulty != difficulty:
        return False
    return all(word in piece.haystack() for word in text.lower().split())


def choices(pieces: list[Piece], attr: str) -> list[str]:
    """The distinct values of one field, for a filter list (difficulty in its natural order)."""
    values = {getattr(p, attr) for p in pieces} - {None, ""}
    if attr == "difficulty":
        return [d for d in DIFFICULTIES if d in values]
    if attr == "voicing":
        return sorted(values, key=lambda v: (len(v), v))
    return sorted(values)
