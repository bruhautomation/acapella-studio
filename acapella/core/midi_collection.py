"""Your own MIDI files in the Song library: a folder of songs read once, then searched like the built-in pieces.

A MIDI collection is big (Ben's has 178,000 files) and mostly band arrangements, so each file is read once
and what the import would make of it is written to an index in Acapella Studio's settings folder
(``midi_collection.json``): its title, length, tempo, key, the voices the import would sing it as, whether
its drums go to the Beat Box, and a quality score. The Song library lists the indexed songs beside the
built-in pieces (style "My MIDI: <folder>"), and opening one goes through the ordinary import screen.

Only files laid out for singing are listed: a part per voice, each one a single singable line, no drums
(``a_cappella_problem``). Band, piano and orchestra arrangements are left out of the list; they can still
be opened with File > Import MIDI score. The files stay where they are and are only read. A song found in several versions (26 Silent Nights) is
listed once per version, best first, as "version 2 of 26".

Scanning again skips files that have not changed, so a folder can be indexed a piece at a time.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import library

INDEX_NAME = "midi_collection.json"
#: The licence line a collection piece shows: not ours to give, so none is claimed.
COLLECTION_LICENCE = "Your own file"
MIDI_SUFFIXES = (".mid", ".midi", ".kar")
#: Bumped when describe() learns something new, so the next scan reads every file again.
INDEX_VERSION = 4
KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def index_path() -> Path:
    from .prefs import settings_dir

    return settings_dir() / INDEX_NAME


def load_index(path: Path | None = None) -> dict:
    path = path or index_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"folders": [], "entries": {}}
    data.setdefault("folders", [])
    data.setdefault("entries", {})
    return data


def save_index(data: dict, path: Path | None = None) -> None:
    path = path or index_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def midi_files(folder: str | Path) -> list[Path]:
    out = []
    for dirpath, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(MIDI_SUFFIXES):
                out.append(Path(dirpath) / name)
    return sorted(out)


_JUNK = re.compile(r"\s*\(\d+\)\s*$|[-_ ]+[A-G][#b]?\d{2,3}$|\s+(kar|bz\d*|rt|xmas|seq.*)$", re.I)


#: A folder of many songs ("Other Christmas", "_No artist"), not one song's versions.
_MIXED = re.compile(r"^(other|misc|various|_)", re.I)


def title_of(path: Path, root: Path) -> tuple[str, str]:
    """(title, the song it is a version of). A file in its own song folder (Christmas/Silent Night/...)
    is a version of that song; otherwise of its cleaned-up file name."""
    stem = path.stem.replace("_", " ").strip()
    title = stem
    for _ in range(3):
        title = _JUNK.sub("", title).strip() or title
    parent = path.parent
    in_song_folder = parent != root and parent.parent == root and not _MIXED.match(parent.name)
    song = parent.name if in_song_folder else title
    return title, song


def group_key(song: str) -> str:
    return re.sub(r"[^a-z]+", "", song.lower())


def describe(path: Path, root: Path) -> dict:
    """What the import would make of one file, for the index. Never raises: a file that cannot be read
    is indexed as such, so it is not read again on every scan."""
    stat = path.stat()
    title, song = title_of(path, root)
    entry = {"size": stat.st_size, "mtime": int(stat.st_mtime), "title": title, "song": song,
             "folder": root.name, "v": INDEX_VERSION}
    try:
        from ..midi import band, grouping
        from ..midi.drum_patterns import drum_blocks, summary
        from ..midi.importer import load_midi

        imported = load_midi(path)
        rows = grouping.propose(imported)
        tm = imported.tempo_map
        end = imported.end_beat()
        entry.update(
            seconds=round(tm.beat_to_time(end), 1),
            bpm=round(tm.bpm_at(0)),
            bars=int(tm.beat_to_bar(end)[0]) + 1 if end else 0,
            key=KEYS[(imported.key_root + band.key_shift(rows)) % 12] + ("m" if imported.key_mode == "minor" else ""),
            band=band.is_band(imported),
            parts=[r.name for r in rows if r.include],
            lyrics=sum(len(t.lyrics) for t in imported.tracks),
            words=len(imported.words),
        )
        drums = [t for t in imported.tracks if t.is_drums and t.notes]
        entry["drums"] = summary(drum_blocks(drums, tm)) if drums else ""
        lead = ""
        if entry["band"]:
            plan = band.propose(imported)
            melody = next((p for p in plan.parts if p.job == "melody"), None)
            lead = melody.label if melody else ""
            entry["melody_score"] = round(melody.score, 1) if melody else 0.0
        entry["lead"] = lead
        entry["not_a_cappella"] = a_cappella_problem(imported)
        entry["quality"] = quality(entry)
    except Exception as exc:  # noqa: BLE001 - a broken file is a fact about the file, not a crash
        entry["error"] = f"{type(exc).__name__}: {exc}"[:160]
        entry["quality"] = -100.0
    return entry


_VOICE_TRACK = re.compile(
    r"sopran|\balto|tenor|\bbass\b|bariton|\bvoice|vocal|\bvox\b|choir|melody|\blead\b|treble|descant", re.I)
_GENERIC_TRACK = re.compile(r"^(track|untitled|staff|part|channel)?\s*\d*\s*(\u00b7\s*ch\s*\d*)?$", re.I)
#: General MIDI choir aahs, voice oohs, synth voice, voice lead: instruments that are singing.
_VOICE_PROGRAMS = {52, 53, 54, 85}
#: Lowest and highest note of each voice in a four-part hymn, for files whose tracks are not named.
_SATB = ((55, 84), (50, 77), (43, 70), (33, 64))


def a_cappella_problem(imported) -> str:
    """Why a file is not a clean a cappella arrangement, or "" when it is one.

    Clean means: two to ten tracks, no drums, every track a single line a person can sing (no chords, no
    more than about two octaves, inside the range of human voices, not a copy of another track), and the
    tracks are voices -- named or played as voices, or four unnamed lines that sit as soprano, alto, tenor
    and bass do. A band, piano or brass arrangement fails even when its lines are clean: it was not
    written to be sung.
    """
    tracks = [t for t in imported.tracks if t.notes]
    if any(t.is_drums for t in tracks):
        return "has drums"
    lines = [t for t in tracks if not t.is_drums]
    if len(lines) < 2:
        return "one track: no separate voice parts"
    if len(lines) > 10:
        return f"{len(lines)} tracks: an orchestration, not voices"
    seen: set[tuple] = set()
    for t in lines:
        name = (t.name or "").strip() or f"track {t.index + 1}"
        lo, hi = t.pitch_range()
        if len(t.notes) < 8:
            return f"{name} has almost no notes"
        if t.chord_fraction() > 0.12:
            return f"{name} plays chords"
        if hi - lo > 26 or lo < 33 or hi > 86:
            return f"{name} goes outside a singing range"
        notes = tuple((round(n.start_beat, 2), n.pitch) for n in t.notes)
        if notes in seen:
            return f"{name} copies another track"
        seen.add(notes)
    named = [bool(_VOICE_TRACK.search(t.name or "")) or t.program in _VOICE_PROGRAMS for t in lines]
    if all(named):
        return ""
    unnamed = [bool(_GENERIC_TRACK.match((t.name or "").strip())) and t.program == 0 for t in lines]
    if len(lines) == 4 and all(a or b for a, b in zip(named, unnamed)):
        lows = [t.pitch_range() for t in lines]
        if all(lo >= r[0] and hi <= r[1] for (lo, hi), r in zip(lows, _SATB)):
            return ""
    return "written for instruments, not voices"


def quality(entry: dict) -> float:
    """How good a version is to sing from, to put the best of several first."""
    q = 0.0
    q += min(entry.get("melody_score", 4.0), 12.0)            # a clear melody (a choir score: assumed)
    q += 2.0 if entry.get("words", entry.get("lyrics", 0)) > 20 else 0.0
    q += 3.0 if _NAMED_TUNE.search(entry.get("lead", "")) else 0.0     # the sequencer said which is the tune
    q += 1.5 if entry.get("drums") else 0.0
    q += min(len(entry.get("parts", [])), 5) * 0.6
    secs = entry.get("seconds", 0)
    q -= 3.0 if secs < 45 or secs > 480 else 0.0              # a fragment, or a medley
    return round(q, 2)


def scan(folder: str | Path, *, index: dict | None = None, progress: Callable[[int, int, str], bool] | None = None,
         save: bool = True) -> dict:
    """Index every MIDI file under ``folder`` (only new or changed ones are read). ``progress(done, total,
    name)`` returning False stops early; what was read so far is kept."""
    root = Path(folder).resolve()
    data = index if index is not None else load_index()
    if str(root) not in data["folders"]:
        data["folders"].append(str(root))
    files = midi_files(root)
    entries = data["entries"]
    for i, path in enumerate(files):
        key = str(path)
        old = entries.get(key)
        try:
            stat = path.stat()
        except OSError:
            continue
        if old and old.get("size") == stat.st_size and old.get("mtime") == int(stat.st_mtime) \
                and old.get("folder") == root.name and old.get("v") == INDEX_VERSION:
            continue
        if progress is not None and progress(i, len(files), path.name) is False:
            break
        entries[key] = describe(path, root)
        entries[key]["root"] = str(root)
        if save and i % 50 == 49:
            save_index(data)
    if save:
        save_index(data)
    return data


def remove_folder(folder: str | Path, index: dict | None = None) -> dict:
    data = index if index is not None else load_index()
    root = str(Path(folder).resolve())
    data["folders"] = [f for f in data["folders"] if f != root]
    data["entries"] = {k: e for k, e in data["entries"].items() if e.get("root") != root}
    save_index(data)
    return data


@dataclass
class _Version:
    path: str
    entry: dict


def pieces(index: dict | None = None) -> list[library.Piece]:
    """The indexed songs as Song library pieces, each song's versions best first."""
    data = index if index is not None else load_index()
    groups: dict[tuple[str, str], list[_Version]] = {}
    for path, e in data["entries"].items():
        if e.get("error") or not e.get("parts") or e.get("not_a_cappella", "?") or not Path(path).exists():
            continue
        groups.setdefault((e.get("root", ""), group_key(e.get("song") or e.get("title", ""))), []).append(
            _Version(path, e))
    out: list[library.Piece] = []
    for (_root, _key), versions in sorted(groups.items(), key=lambda kv: kv[1][0].entry.get("song", "").lower()):
        versions.sort(key=lambda v: -quality(v.entry))      # worked out again: the measure may have improved
        for n, v in enumerate(versions, 1):
            out.append(_piece(v, n, len(versions)))
    return out


def _piece(v: _Version, n: int, of: int) -> library.Piece:
    e = v.entry
    root = Path(e.get("root") or Path(v.path).parent)
    song = e.get("song") or e.get("title")
    title = song if of == 1 else f"{song} (version {n} of {of})"
    mins, secs = divmod(int(e.get("seconds", 0)), 60)
    bits = [f"{mins}:{secs:02d}", f"{e.get('bpm', 0)} BPM", f"key of {e.get('key', '?')}"]
    if e.get("lead"):
        bits.append(f"tune from the {e['lead']}")
    if e.get("drums"):
        bits.append(f"drums: {e['drums']}")
    if n == 1 and of > 1:
        bits.append(f"the best of {of} versions")
    try:
        rel = str(Path(v.path).relative_to(root))
    except ValueError:
        rel = v.path
    return library.Piece(
        id="midi:" + v.path, title=title, composer=e.get("title", "") if e.get("title") != song else "",
        voicing="Band" if e.get("band") else _voicing(e.get("parts", [])),
        style=f"My MIDI: {e.get('folder', root.name)}", difficulty="", parts=len(e.get("parts", [])),
        licence=COLLECTION_LICENCE, licence_file="", source_url="", midi=rel, root=root,
        bars=int(e.get("bars", 0)), part_names=list(e.get("parts", [])), notes=", ".join(bits) + ".",
    )


def _voicing(parts: list[str]) -> str:
    words = [_VOICE_WORD.match(p.strip()) for p in parts]
    letters = "".join(m.group(1)[0].upper() for m in words if m) if words and all(words) else ""
    return letters or f"{len(parts)} parts"


_VOICE_WORD = re.compile(r"(soprano|alto|tenor|bass)\b", re.I)
_NAMED_TUNE = re.compile(r"melod|vocal|voice|\bvox\b|\blead\b", re.I)


def is_collection(piece: library.Piece) -> bool:
    return piece.licence == COLLECTION_LICENCE
