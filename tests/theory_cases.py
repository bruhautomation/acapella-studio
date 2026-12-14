"""Leave-one-out cases for the arranging engine: real arrangements with their lower voices stripped.

Each case gives the melody (a Song for the engine), the full original texture (to compare chords with) and the
style it is in. The Bach chorales 01-03 were held out of the chord tables (tools/learn_chord_tables.py).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acapella.compose import arranger as A  # noqa: E402
from acapella.compose.theory import grid as G  # noqa: E402
from acapella.core.model import Note  # noqa: E402
from acapella.core.timebase import TempoEvent, TempoMap, TimeSignatureEvent  # noqa: E402

CORPUS = ROOT / "ai" / "testdata" / "pdfcorpus"
PROJECTS = ROOT / "projects"
NAMES = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6, "G": 7, "G#": 8,
         "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


@dataclass
class Case:
    name: str
    song: A.Song
    original: list[list[tuple[float, float, int]]]     # every voice, top first, the bass last
    style: str
    num: int


def _tm(num: int, origin: float = 0.0, bpm: float = 100.0) -> TempoMap:
    tm = TempoMap()
    tm.events = [TempoEvent(0.0, bpm)]
    tm.signatures = [TimeSignatureEvent(0, num, 4)]
    tm.bar_origin_beat = origin
    return tm


def _split_closed(notes):
    """A staff with two voices (closed score): at each onset the upper note goes up, the lower down."""
    by = {}
    for s, d, p, *_ in notes:
        if p:
            by.setdefault((s, d), []).append(p)
    hi, lo = [], []
    for (s, d), ps in sorted(by.items()):
        hi.append((s, s + d, max(ps)))
        lo.append((s, s + d, min(ps)))
    return hi, lo


def bach_case(folder: str) -> Case:
    d = json.loads((CORPUS / folder / "truth.json").read_text(encoding="utf-8"))
    if len(d["parts"]) == 2:
        s, a = _split_closed(d["parts"][0]["notes"])
        t, b = _split_closed(d["parts"][1]["notes"])
        parts = [s, a, t, b]
    else:
        parts = [sorted((n[0], n[0] + n[1], n[2]) for n in p["notes"] if n[2]) for p in d["parts"]]
    name, mode = d["key_signatures"][0][2].split()
    num = int(str(d["time_signatures"][0][1]).split("/")[0])
    tm = _tm(num, float(d.get("pickup_quarters") or 0.0))
    melody = [Note(s, e, p) for s, e, p in parts[0]]
    song = A.Song(melody, tm, NAMES[name], mode.lower(), [], folder)
    return Case(folder, song, parts, "choral", num)


def project_case(folder: str, melody_name: str, style: str, bass_names=("Bass", "Bass I")) -> Case:
    d = json.loads((PROJECTS / folder / "song.acap").read_text(encoding="utf-8"))
    sc = d["score"]
    parts = {p["name"]: sorted((n["start_beat"], n["end_beat"], n["pitch"]) for n in p["notes"]) for p in sc["parts"]}
    tmj = sc["tempo_map"]
    num = tmj["signatures"][0]["numerator"]
    tm = _tm(num, float(tmj.get("bar_origin_beat") or 0.0), tmj["events"][0]["bpm"])
    mel = parts[melody_name]
    root, mode, _r = G.detect_key([p for *_x, p in mel], [e - s for s, e, _p in mel], mel[-1][2])
    order = [melody_name] + [n for n in parts if n != melody_name and n not in bass_names] + \
            [n for n in bass_names if n in parts][:1]
    song = A.Song([Note(s, e, p) for s, e, p in mel], tm, root, mode, [], folder)
    return Case(folder.split(" - ")[0] if " - " in folder else folder, song, [parts[n] for n in order], style, num)


def sung_case(result_json: Path, meter: int | None = None, name: str = "") -> tuple[Case, G.Grid]:
    """A sung take (ai/core/melody result.json) through the grid: the wizard's path."""
    r = json.loads(Path(result_json).read_text(encoding="utf-8"))
    grid, qn = G.fit_result(r, meter)
    tm = TempoMap()
    tm.events = [TempoEvent(b, bpm) for b, bpm in grid.tempos()]
    tm.signatures = [TimeSignatureEvent(0, grid.beats_per_bar, 4)]
    tm.bar_origin_beat = float(grid.downbeat)
    root, mode, _ = G.detect_key([n.pitch for n in qn], [n.end - n.start for n in qn], qn[-1].pitch)
    notes = [Note(max(0.0, n.start), n.end, A.snap_pitch(n.sung, root, mode)) for n in qn if n.end > 0]
    song = A.Song(notes, tm, root, mode, [], name or Path(result_json).parent.name)
    return Case(song.title, song, [[(n.start_beat, n.end_beat, n.pitch) for n in notes]], "pop",
                grid.beats_per_bar), grid


def leave_one_out() -> list[Case]:
    cases = [bach_case(f) for f in ("01_bach_bwv66_6_pickup", "02_bach_bwv269_lyrics", "03_bach_bwv347_lyrics",
                                    "11_closed_satb", "13_long_satb_multipage")]
    gr = "God Rest Ye - ElevenLabs voices 2026-12-01 1529.acapproj"
    mdyk = "Mary Did You Know - Pentatonix.acapproj"
    if (PROJECTS / gr).exists():
        cases.append(project_case(gr, "Soprano", "carol", ("Bass I",)))
    if (PROJECTS / mdyk).exists():
        cases.append(project_case(mdyk, "Lead", "pop"))
    return cases
