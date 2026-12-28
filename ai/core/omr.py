"""Sheet music -> MIDI, one track per part.

Input: a PDF (or PNG/JPG/TIFF) of printed sheet music, read with Audiveris (optical music recognition,
AGPL-3.0, bundled in vendor/audiveris with its own Java), or a MusicXML / .mxl / .mscx-exported file,
which needs no recognition at all and converts exactly.

Output folder:
    score.musicxml   the recognised (or given) score
    parts.mid        one track per part; a staff with two voices (e.g. S and A on one staff) becomes two
                     tracks; tied notes joined; lyrics kept as MIDI lyric events; tempo, key, time signature
    result.json      parts found, notes per part, ranges, warnings

Usage:  python -m core.omr <score.pdf|.mxl|.musicxml|.xml|.png> -o OUTDIR
Progress lines on stdout:  PROGRESS <0..1> <message>
"""
from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import paths  # noqa: E402

#: Audiveris and its Tesseract data: ACAPELLA_AUDIVERIS (the installed app's own copy), or vendor/audiveris.
AUDIVERIS_HOME = Path(os.environ.get("ACAPELLA_AUDIVERIS") or paths.ROOT / "vendor" / "audiveris")
TESSDATA = AUDIVERIS_HOME / "tessdata"


def find_audiveris(home: Path) -> Path:
    """The Audiveris program in ``home``: the Windows build, the macOS app, or a Linux install."""
    places = (home / "Audiveris" / "Audiveris.exe", home / "Audiveris.app" / "Contents" / "MacOS" / "Audiveris",
              home / "Audiveris" / "bin" / "Audiveris", home / "bin" / "Audiveris")
    return next((p for p in places if p.exists()), places[0])


AUDIVERIS = find_audiveris(AUDIVERIS_HOME)
XML_EXT = {".mxl", ".musicxml", ".xml"}
IMAGE_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
TPB = 480


def progress(frac: float, msg: str) -> None:
    print(f"PROGRESS {frac:.3f} {msg}", flush=True)


# --------------------------------------------------------------------------- recognition
A4 = (595.0, 842.0)  # points


def fit_pages(pdf: Path, work: Path, log=print) -> Path:
    """Audiveris reads a PDF at 300 dpi and skips any page over 20 megapixels (bigger than about A4 / US
    Letter: large-format scores, high-resolution scans). Such pages are scaled to fit A4 in a copy."""
    try:
        import pymupdf
    except ImportError:
        return pdf
    src = pymupdf.open(str(pdf))
    if all(p.rect.width * p.rect.height <= A4[0] * A4[1] * 1.05 for p in src):
        return pdf
    out = pymupdf.open()
    for i, p in enumerate(src):
        w, h = (A4 if p.rect.height >= p.rect.width else A4[::-1])
        page = out.new_page(width=w, height=h)
        page.show_pdf_page(page.rect, src, i, keep_proportion=True)
    fitted = work / f"{pdf.stem} (fitted to A4).pdf"
    out.save(str(fitted))
    log(f"pages scaled to A4 for recognition ({len(src)} page(s))")
    return fitted


def _exported(work: Path) -> list[Path]:
    return sorted([p for p in work.rglob("*") if p.suffix.lower() in (".mxl", ".xml", ".musicxml")
                   and "opus" not in p.name.lower()])


def recognise(image: Path, work: Path, log=print) -> list[Path]:
    """Run Audiveris on a PDF/image. Returns the exported MusicXML files (one per movement)."""
    if not AUDIVERIS.exists():
        raise RuntimeError("This copy of Acapella Studio cannot read scans or photos of music: Audiveris is not "
                           f"installed (expected {AUDIVERIS}). A PDF saved from music software, or MusicXML, works.")
    work.mkdir(parents=True, exist_ok=True)
    if image.suffix.lower() == ".pdf":
        image = fit_pages(image, work, log)
    cmd = [str(AUDIVERIS), "-batch", "-export", "-output", str(work), "--", str(image)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    import os

    # Tesseract language data for lyrics and part names, kept beside Audiveris (no system install)
    env = dict(os.environ, TESSDATA_PREFIX=str(TESSDATA))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", creationflags=flags, env=env)
    import re

    tail: list[str] = []
    sheets: set[int] = set()
    invalid: set[int] = set()
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            tail = (tail + [line])[-40:]
            m = re.search(r"#(\d+)\]", line)
            if m:
                sheets.add(int(m.group(1)))
            m = re.search(r"Sheet \S*#(\d+) flagged as invalid", line)
            if m:
                invalid.add(int(m.group(1)))
            low = line.lower()
            if "sheet#" in low or "page" in low or "export" in low:
                progress(0.1 + 0.6 * min(1.0, len(tail) / 40), "Reading the notes")
    proc.wait()
    found = _exported(work)
    # One page without music (a cover, programme notes, lyrics) is flagged invalid, and Audiveris then
    # refuses to export the whole book. Export again from its saved book, leaving those pages out.
    valid = sorted(sheets - invalid)
    books = list(work.glob("*.omr"))
    if not found and invalid and valid and books:
        skipped = ", ".join(str(n) for n in sorted(invalid))
        log(f"pages without music skipped: {skipped}")
        progress(0.72, "Skipping pages without music")
        subprocess.run([str(AUDIVERIS), "-batch", "-export", "-sheets", *[str(n) for n in valid],
                        "-output", str(work), "--", str(books[0])], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=flags, env=env, timeout=600)
        found = _exported(work)
    if not found:
        raise RuntimeError("Audiveris could not read any music from this file.\n" + "\n".join(tail[-12:]))
    log(f"Audiveris wrote {len(found)} file(s)")
    return found


# --------------------------------------------------------------------------- score -> parts
def _raw_xml(f: Path) -> str:
    """The MusicXML text of a .mxl (zipped) or .xml/.musicxml file."""
    import zipfile

    try:
        if f.suffix.lower() == ".mxl":
            z = zipfile.ZipFile(f)
            name = next(n for n in z.namelist() if n.endswith((".xml", ".musicxml")) and "META-INF" not in n)
            return z.read(name).decode("utf-8", "replace")
        return f.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return ""


def load_score(files: list[Path]):
    """Parse one or more MusicXML files (several movements/pages) into one music21 score."""
    from music21 import converter, stream

    scores = []
    for f in files:
        sc = converter.parse(str(f))
        xml = _raw_xml(f)
        scores.append(collate(sc, xml) if xml else sc)
    if len(scores) == 1:
        return scores[0]
    # movements one after another, part by part (same part order assumed)
    out = stream.Score()
    base = scores[0]
    for pi, part in enumerate(base.parts):
        p = stream.Part()
        p.partName = part.partName
        offset = 0.0
        for sc in scores:
            if pi < len(sc.parts):
                src = sc.parts[pi].flatten().notesAndRests
                for el in src:
                    p.insert(offset + el.offset, el)
            offset += sc.highestTime
        out.insert(0, p)
    return out


ALIASES = {"s": "soprano", "sop": "soprano", "a": "alto", "t": "tenor", "ten": "tenor", "bar": "baritone",
           "ban": "baritone", "b": "bass", "bs": "bass", "mz": "mezzo", "ms": "mezzo", "vp": "vocal percussion",
           "perc": "vocal percussion", "solo": "solo", "lead": "lead"}


def _norm_name(name: str) -> str:
    n = "".join(c for c in (name or "").lower() if c.isalpha() or c == " ").strip()
    if not n or n == "voice":
        return ""
    return ALIASES.get(n, n)


def _printed_measures(xml: str) -> list[set[int]]:
    """Per <part>, the measure numbers actually printed on a system (Audiveris gives those a width;
    measures it adds to fill in for a system where that part was not printed have none)."""
    import re

    out = []
    for body in re.findall(r"<part id=\"[^\"]+\">(.*?)</part>", xml, re.S):
        nums = set()
        for tag in re.findall(r"<measure [^>]*>", body):
            m = re.search(r'number="(\d+)', tag)
            if m and "width=" in tag:
                nums.add(int(m.group(1)))
        out.append(nums)
    return out


def collate(score, xml: str):
    """Rejoin parts that Audiveris split up. It links parts across systems by their printed labels, so
    'Soprano' on page 1, 'S.' on page 2 and an unreadable label on page 3 become three parts; and scores
    that hide empty staves have systems with fewer staves. Fragments printed on the same systems form a
    group; the group with the most staves defines the parts; smaller groups are matched to them top to
    bottom by clef, label and range. Each measure is then taken from the fragment that printed it."""
    import copy

    import numpy as np
    from music21 import clef, stream

    frags = list(score.parts)
    printed = _printed_measures(xml)
    if len(printed) != len(frags) or len(frags) < 2:
        return score
    # the staves printed in each measure, top to bottom (part-list order is top to bottom per system)
    staves: dict[int, list[int]] = {}
    for i, nums in enumerate(printed):
        for num in nums:
            staves.setdefault(num, []).append(i)
    if not staves or all(len(set(v)) == len(frags) for v in staves.values()):
        return score  # every part printed everywhere: nothing to rejoin

    def info(i):
        p = frags[i]
        cl = next(iter(p.recurse().getElementsByClass(clef.Clef)), None)
        ps = [n.pitch.midi for n in p.recurse().notes if hasattr(n, "pitch")]
        return {"name": _norm_name(p.partName), "bass": isinstance(cl, clef.BassClef),
                "med": float(np.median(ps)) if ps else None}

    infos = {i: info(i) for i in range(len(frags))}
    # the reference layout: the most staves printed together, and of those the most common combination
    most = max(len(v) for v in staves.values())
    combos: dict[tuple, int] = {}
    for v in staves.values():
        if len(v) == most:
            combos[tuple(v)] = combos.get(tuple(v), 0) + 1
    ref = list(max(combos, key=combos.get))
    slots = [[] for _ in ref]  # fragments per slot

    def cost(i, j):
        a, b = infos[i], infos[ref[j]]
        c = 0.0
        if a["bass"] != b["bass"]:
            c += 5
        if a["name"] and b["name"] and a["name"] != b["name"]:
            c += 3
        if a["med"] is not None and b["med"] is not None:
            c += abs(a["med"] - b["med"]) / 6
        return c

    owner: dict[tuple[int, int], int] = {}
    n = len(ref)
    for num, members in staves.items():
        m = len(members)
        if m > n:
            continue
        # monotone alignment of this system's staves (top to bottom) onto the reference slots
        INF = 1e9
        D = np.full((m + 1, n + 1), INF)
        D[0, :] = 0
        for a in range(1, m + 1):
            for b in range(a, n + 1):
                D[a, b] = min(D[a, b - 1], D[a - 1, b - 1] + cost(members[a - 1], b - 1))
        a, b = m, n
        while a > 0:
            if D[a, b] == D[a, b - 1] and b > a:
                b -= 1
            else:
                owner[(b - 1, num)] = members[a - 1]
                if members[a - 1] not in slots[b - 1]:
                    slots[b - 1].append(members[a - 1])
                a, b = a - 1, b - 1
    out = stream.Score()
    names = [frags[ref[s]].partName or f"Part {s + 1}" for s in range(len(slots))]
    full = [_norm_name(nm).title() or nm for nm in names]
    for s in range(len(slots)):
        dup = [k for k, nm in enumerate(full) if nm == full[s]]
        label = f"{full[s]} {dup.index(s) + 1}" if len(dup) > 1 else full[s]
        part = stream.Part()
        part.partName = label
        base = frags[ref[s]]
        for meas in base.getElementsByClass(stream.Measure):
            src = frags[owner.get((s, meas.number), ref[s])]
            got = src.measure(meas.number)
            part.insert(meas.offset, copy.deepcopy(got if got is not None else meas))
        out.insert(0, part)
    kept = {i for fr in slots for i in fr}
    for i, p in enumerate(frags):  # anything that matched nothing stays as its own part
        if i not in kept and printed[i]:
            out.insert(0, p)
    return out


VOICE_NAMES = {2: ["upper", "lower"], 3: ["upper", "middle", "lower"]}


def _bar_starts(score) -> dict:
    """Start of every bar, agreed across all parts: each bar lasts as long as its longest part. Chaining
    bars per part instead lets one misread rhythm (a missed note leaving a bar a beat short) shift every
    later note of that part; anchored like this, an error stays inside its bar."""
    from music21 import stream

    order: list = []
    length: dict = {}
    for part in score.parts:
        for m in part.getElementsByClass(stream.Measure):
            key = (m.number, m.numberSuffix or "")
            if key not in length:
                order.append(key)
                length[key] = 0.0
            ts = m.timeSignature or m.getContextByClass("TimeSignature")
            bar = float(ts.barDuration.quarterLength) if ts is not None else 0.0
            content = max([float(v.highestTime) for v in m.voices] + [float(m.highestTime)])
            # a pickup bar is shorter than the time signature in every part: keep it short
            length[key] = max(length[key], content if content > 0 else bar)
    # A pickup (MusicXML measure "0", e.g. two beats of lead-in before bar 1) is not a whole bar: it ends
    # where bar 1 begins. Measure its real length -- ignoring the whole-bar rests Audiveris fills in for
    # staves hidden on that system -- and place it at the end of a first bar, so bar lines and the lead-in
    # notes both land where the page has them. starts["bar_one"] is where bar 1 begins.
    pickup = order[0] if order and order[0][0] == 0 and len(order) > 1 else None
    starts, t = {}, 0.0
    if pickup is not None:
        real = 0.0
        bar_len = length[order[1]]
        for part in score.parts:
            m = part.measure(0)
            if m is None:
                continue
            for el in m.recurse().notesAndRests:
                if el.isRest and (getattr(el, "fullMeasure", False) in (True, "always", "yes")
                                  or float(el.quarterLength) >= bar_len - 1e-6):
                    continue
                real = max(real, float(el.getOffsetInHierarchy(m)) + float(el.quarterLength))
        if 0 < real < bar_len:
            starts[pickup] = bar_len - real
            t = bar_len
            for key in order[1:]:
                starts[key] = t
                t += length[key]
            starts["bar_one"] = bar_len
            return starts
    for key in order:
        starts[key] = t
        t += length[key]
    starts["bar_one"] = 0.0
    return starts


#: Part names that mean an accompaniment (a piano reduction "for rehearsal only"), not a voice. Audiveris
#: names parts from scraps of the printed label, so "only)" alone counts too.
ACCOMPANIMENT = re.compile(r"piano|\bpno\b|keyboard|\bkbd\b|organ|accomp|reduction|rehearsal|\bonly\)",
                           re.IGNORECASE)


def voices_only(parts: list[dict]) -> tuple[list[dict], list[str]]:
    """The singers' parts, with "Soprano2" spaced as "Soprano 2". An a cappella octavo often prints a piano
    reduction "for rehearsal only" under the voices; imported, it became six extra parts. Returns (parts
    kept, names left out); everything is kept if everything would go."""
    for p in parts:
        p["name"] = re.sub(r"(?<=[A-Za-z])(?=\d+(\s*\((upper|lower)\))?$)", " ", p["name"].strip())
    base = [re.sub(r"\s*\((upper|lower)\)$", "", p["name"]) for p in parts]
    keep = [p for p, b in zip(parts, base) if not ACCOMPANIMENT.search(b)]
    if not keep:
        return parts, []
    return keep, [p["name"] for p, b in zip(parts, base) if ACCOMPANIMENT.search(b)]


def extract_parts(score) -> list[dict]:
    """[{name, notes: [(start_q, dur_q, midi, lyric)]}] in score order, quarter-note units. A staff with
    two (or more) voices becomes one entry per voice; tied notes are joined."""
    from music21 import chord, note, stream

    starts = _bar_starts(score)
    parts = []
    for k, part in enumerate(score.parts):
        name = (part.partName or part.partAbbreviation or f"Part {k + 1}").strip()
        measures = list(part.getElementsByClass(stream.Measure))
        vids: list = []
        for m in measures:
            for v in m.voices:
                if v.id not in vids:
                    vids.append(v.id)
        if not vids:
            vids = [None]
        per_voice: dict = {vid: [] for vid in vids}
        for m in measures:
            t0 = starts.get((m.number, m.numberSuffix or ""), float(m.offset))
            if m.voices:
                layers = [(v.id, v) for v in m.voices]
            else:
                layers = [(vids[0], m)]  # a bar written without voices belongs to the first voice
            for vid, layer in layers:
                out = per_voice.setdefault(vid, [])
                for el in layer.notes:
                    dur = float(el.quarterLength)
                    if dur <= 0:  # grace notes
                        continue
                    start = t0 + float(el.offset)
                    lyric = (el.lyric or "").strip()
                    # a syllable whose word goes on ends in "-" ("Ma-" "ry"): MusicXML says so in <syllabic>
                    if lyric and el.lyrics and getattr(el.lyrics[0], "syllabic", None) in ("begin", "middle") \
                            and not lyric.endswith("-"):
                        lyric += "-"
                    pitches = sorted(el.pitches, key=lambda p: -p.midi) if isinstance(el, chord.Chord) else \
                        [el.pitch] if isinstance(el, note.Note) else []
                    tie = el.tie.type if el.tie is not None else None
                    for i, p in enumerate(pitches):
                        # a tie continues the previous note of the same pitch that ends right here
                        if tie in ("stop", "continue"):
                            prev = next((j for j in range(len(out) - 1, -1, -1) if out[j][2] == int(p.midi)
                                         and abs(out[j][0] + out[j][1] - start) < 1e-6), None)
                            if prev is not None:
                                s0, d0, pp, ly0 = out[prev]
                                out[prev] = (s0, d0 + dur, pp, ly0)
                                continue
                        out.append((start, dur, int(p.midi), lyric if i == 0 else ""))
        streams = [per_voice[v] for v in vids if per_voice.get(v)]
        labels = VOICE_NAMES.get(len(streams), [str(i + 1) for i in range(len(streams))])
        for vi, notes in enumerate(streams):
            nm = name if len(streams) == 1 else f"{name} ({labels[vi]})"
            parts.append({"name": nm, "notes": sorted(notes)})
    return parts


def score_tempo(score) -> float:
    from music21 import tempo

    marks = list(score.flatten().getElementsByClass(tempo.MetronomeMark))
    for m in marks:
        if m.number:
            return float(m.getQuarterBPM() or m.number)
    return 100.0


def _midi_text(s: str) -> str:
    """MIDI text events are Latin-1: straighten typographic quotes/dashes, drop anything else."""
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace("…", "...")
    return s.encode("latin-1", "ignore").decode("latin-1")


MAJOR_KEYS = {-7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F", 0: "C", 1: "G", 2: "D", 3: "A",
              4: "E", 5: "B", 6: "F#", 7: "C#"}


def write_midi(path: Path, score, parts: list[dict]) -> None:
    from music21 import key, meter

    flat = score.flatten()
    ts = next(iter(flat.getElementsByClass(meter.TimeSignature)), None)
    ks = next(iter(flat.getElementsByClass(key.KeySignature)), None)
    key_name = None
    if ks is not None:
        k = ks.asKey() if hasattr(ks, "asKey") else ks
        key_name = k.tonic.name.replace("-", "b") + ("m" if getattr(k, "mode", "major") == "minor" else "")
    write_parts_midi(path, parts, score_tempo(score), (ts.numerator, ts.denominator) if ts is not None else None,
                     key_name, section_marks(score))



def section_marks(score) -> list[tuple[float, str]]:
    """Printed section marks as (quarter-note offset, text): rehearsal marks and text
    such as "Verse 2", "Chorus", "Bridge", "Coda"; double and repeat barlines as "|"
    (a likely boundary with no name). Acapella Studio names its sections from these."""
    import re

    from music21 import bar, expressions

    words = re.compile(r"(?i)\b(verse|chorus|refrain|bridge|intro|outro|coda|tag|interlude|pre[- ]?chorus|"
                       r"solo|ending|vamp)\b")
    marks: list[tuple[float, str]] = []
    try:
        flat = score.parts[0].flatten() if getattr(score, "parts", None) else score.flatten()
        for el in flat.getElementsByClass((expressions.RehearsalMark, expressions.TextExpression)):
            text = str(getattr(el, "content", "") or "").strip()
            if text and (isinstance(el, expressions.RehearsalMark) or words.search(text)):
                marks.append((float(el.getOffsetInHierarchy(score.parts[0]) if getattr(score, "parts", None)
                                    else el.offset), text))
        for b in flat.getElementsByClass(bar.Barline):
            if getattr(b, "type", "") in ("double", "light-light", "light-heavy", "final") or \
                    isinstance(b, bar.Repeat):
                marks.append((float(b.offset), "|"))
    except Exception:  # noqa: BLE001 - marks are a hint; the notes are what matter
        return []
    seen, out = set(), []
    for offset, text in sorted(marks):
        key = (round(offset, 3), text)
        if key not in seen:
            seen.add(key)
            out.append((offset, text))
    return out


def write_parts_midi(path: Path, parts: list[dict], tempo_bpm: float, time_sig: tuple[int, int] | None,
                     key_name: str | None, marks: list[tuple[float, str]] | None = None) -> None:
    """One MIDI track per part (choir aahs), lyrics as lyric events at their notes; section marks
    as markers on the first track."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=TPB)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))
    if time_sig is not None:
        meta.append(mido.MetaMessage("time_signature", numerator=time_sig[0], denominator=time_sig[1], time=0))
    if key_name:
        try:
            meta.append(mido.MetaMessage("key_signature", key=key_name, time=0))
        except ValueError:
            pass
    if marks:
        now = 0
        for offset, text in sorted(marks):
            t = int(round(offset * TPB))
            meta.append(mido.MetaMessage("marker", text=_midi_text(text), time=max(0, t - now)))
            now = max(now, t)
    mid.tracks.append(meta)
    for ch, p in enumerate(parts):
        channel = ch if ch < 9 else ch + 1  # skip the drum channel
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=_midi_text(p["name"]), time=0),
                             mido.Message("program_change", program=52, channel=channel % 16, time=0)])
        events = []
        for start, dur, pitch, lyric in p["notes"]:
            a, b = int(round(start * TPB)), int(round((start + dur) * TPB))
            if lyric:
                events.append((a, 0, mido.MetaMessage("lyrics", text=_midi_text(lyric))))
            events.append((a, 1, mido.Message("note_on", note=pitch, velocity=90, channel=channel % 16)))
            events.append((b, -1, mido.Message("note_off", note=pitch, velocity=0, channel=channel % 16)))
        events.sort(key=lambda e: (e[0], e[1]))
        now = 0
        for t, _, msg in events:
            msg.time = t - now
            now = t
            tr.append(msg)
        mid.tracks.append(tr)
    mid.save(str(path))


#: Why the last direct (vector) read gave up, for the warning that the import fell back to a picture.
VECTOR_FAILURE = ""


def _vector_read(src: Path, out_dir: Path, log=print) -> dict | None:
    """Born-digital PDF (exported from MuseScore, Sibelius, Finale, Dorico, LilyPond, ...): read the music
    exactly from the vector drawing and the music font -- no image recognition. None when the PDF holds no
    engraved music (a scan), so the caller falls back to optical recognition."""
    import librosa

    from core.vecscore.score import expand_repeats, read_pdf

    global VECTOR_FAILURE
    progress(0.1, "Reading the engraved music in the PDF")
    try:
        r = read_pdf(str(src), log=log)
    except Exception as exc:  # noqa: BLE001
        log(f"Vector reading failed ({type(exc).__name__}: {exc}); trying optical recognition.")
        VECTOR_FAILURE = f"the direct reader stopped with an error ({type(exc).__name__}: {exc})"
        return None
    if not r.vector:
        VECTOR_FAILURE = ("its music is not stored as music symbols (a scan or photo, or music saved as an "
                          "image)")
        return None
    if not r.parts or not any(p["notes"] for p in r.parts):
        VECTOR_FAILURE = "no notes were found in its music symbols"
        return None
    printed = r.measures
    # how many lines of words the page prints (counted before the write-out, which renumbers them by pass)
    printed_verses = max((max(vv) for p in r.parts for vv in (p.get("verses") or []) if vv), default=1)
    had_repeats = bool(r.repeat_end)
    # Written out as it is sung: repeats played through, each pass with its own verse. (ACAPELLA_REPEATS=printed
    # keeps the bars as printed, once each.)
    if os.environ.get("ACAPELLA_REPEATS", "") != "printed":
        r = expand_repeats(r)
    progress(0.85, "Writing the parts")
    parts = [p for p in r.parts if p["notes"]]
    write_parts_midi(out_dir / "parts.mid", parts, r.tempo_bpm, r.time_sig, MAJOR_KEYS.get(r.key_fifths))
    report = []
    # note names spelled in the song's key: D-flat major reads Db4-F5, not C#4-F5
    spell = f"{MAJOR_KEYS.get(r.key_fifths, 'C')}:maj"
    for p in parts:
        ps = [n[2] for n in p["notes"]]
        report.append({"name": p["name"], "notes": len(ps),
                       "lowest": librosa.midi_to_note(min(ps), unicode=False, key=spell),
                       "highest": librosa.midi_to_note(max(ps), unicode=False, key=spell),
                       "lyrics": sum(1 for n in p["notes"] if n[3])})
        log(f"{p['name']}: {len(ps)} notes, {report[-1]['lowest']}-{report[-1]['highest']}, "
            f"{report[-1]['lyrics']} syllables")
    warnings = []
    if r.measures != printed:
        # verse 2 is only worth naming when some part prints more than one line of words
        passes = min(printed_verses, max((pp for _b, pp in r.sung_order), default=1))
        jumps = [label for key, label in (("ds", "D.S."), ("dc", "D.C."), ("to_coda", "To Coda"), ("fine", "Fine"))
                 if (r.jumps or {}).get(key)]
        what = (["Repeats"] if had_repeats else []) + jumps
        what = what[0] if len(what) == 1 else ", ".join(what[:-1]) + " and " + what[-1]
        note = (f"{what} written out as sung: "
                f"{printed} printed bars became {r.measures}"
                + (f", with verse 2{'-' + str(passes) if passes > 2 else ''} on the repeat." if passes > 1 else "."))
        log(note)
        warnings.append(note)
    if r.outlined_pages:
        warnings.append(f"The music on {r.outlined_pages} page(s) of this PDF is drawn as outlines rather than "
                        "music-font symbols; the notes were read from their shapes, but the text there -- lyrics, "
                        "part names, tempo -- is outlines too and could not be read. If you can, export the PDF "
                        "again with fonts embedded.")
    notes_about = [i for i in r.issues if i.startswith(("left out the accompaniment", "verse"))]
    for note in notes_about:
        warnings.append(note[0].upper() + note[1:] + ".")
    bad_bars = [i for i in r.issues if i not in notes_about]
    if bad_bars:
        uniq = list(dict.fromkeys(bad_bars))
        warnings.append("Some bars in the PDF do not add up and were timed from the other parts -- check "
                        "them against the page: " + "; ".join(uniq[:6])
                        + (f" (and {len(uniq) - 6} more)" if len(uniq) > 6 else ""))
    return {"source": str(src), "method": "vector", "midi": "parts.mid", "musicxml": None,
            "tempo_bpm": r.tempo_bpm, "parts": report, "warnings": warnings, "bar_one_beat": r.bar_one,
            "measures": r.measures, "printed_measures": printed,
            "sung_order": [[b + 1, pp] for b, pp in r.sung_order], "pages": r.pages, "time_signature": list(r.time_sig),
            "key_fifths": r.key_fifths}


# --------------------------------------------------------------------------- main
def run(src: str, out_dir: Path, log=print) -> dict:
    import librosa

    t0 = time.time()
    src_p = Path(src)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = src_p.suffix.lower()
    warnings = []
    if ext in XML_EXT:
        progress(0.2, "Reading the score")
        files = [src_p]
        method = "musicxml"
    elif ext == ".pdf" and os.environ.get("ACAPELLA_OMR", "") != "audiveris":
        vec = _vector_read(src_p, out_dir, log)
        if vec is not None:
            vec["seconds"] = round(time.time() - t0, 1)
            (out_dir / "result.json").write_text(json.dumps(vec, indent=1), encoding="utf-8")
            progress(1.0, "Done")
            return vec
        log("No engraved music in this PDF (a scan or photo?) -- reading it as a picture instead.")
        progress(0.05, "Reading the sheet music (optical music recognition)")
        files = recognise(src_p, out_dir / "audiveris", log)
        method = "audiveris"
        # Never silently: say that the exact reader gave up, and why -- an import that looked normal but came
        # from the picture reader is how a wrong time signature went unnoticed.
        warnings.append("This PDF could not be read exactly"
                        + (f" ({VECTOR_FAILURE})" if VECTOR_FAILURE else "")
                        + ", so it was read as a picture of the music, which is less exact: check it against "
                          "the page, especially the time signature, accidentals, rhythms in dense passages and "
                          "lyrics.")
    elif ext in IMAGE_EXT:
        progress(0.05, "Reading the sheet music (optical music recognition)")
        files = recognise(src_p, out_dir / "audiveris", log)
        method = "audiveris"
        warnings.append("Read from a picture of the music: check the notes against the PDF, especially "
                        "accidentals, rhythms in dense passages and lyrics.")
    else:
        raise RuntimeError(f"Unsupported file type {ext}: use a PDF, an image, or MusicXML (.mxl/.musicxml).")
    progress(0.75, "Splitting the parts")
    score = load_score(files)
    parts = extract_parts(score)
    if not parts:
        raise RuntimeError("No notes were found in this score.")
    parts, dropped = voices_only(parts)
    if dropped:
        warnings.append(f"Left out the accompaniment ({', '.join(dropped)}): only the voices are imported.")
    score.write("musicxml", fp=str(out_dir / "score.musicxml"))
    write_midi(out_dir / "parts.mid", score, parts)
    report = []
    for p in parts:
        ps = [n[2] for n in p["notes"]]
        report.append({"name": p["name"], "notes": len(ps),
                       "lowest": librosa.midi_to_note(min(ps), unicode=False),
                       "highest": librosa.midi_to_note(max(ps), unicode=False),
                       "lyrics": sum(1 for n in p["notes"] if n[3])})
        log(f"{p['name']}: {len(ps)} notes, {report[-1]['lowest']}-{report[-1]['highest']}, "
            f"{report[-1]['lyrics']} syllables")
    result = {"source": str(src_p), "method": method, "midi": "parts.mid", "musicxml": "score.musicxml",
              "tempo_bpm": score_tempo(score), "parts": report, "warnings": warnings,
              # quarter notes before bar 1 (a pickup is bar 0): MIDI cannot say where bar 1 is
              "bar_one_beat": _bar_starts(score)["bar_one"],
              "seconds": round(time.time() - t0, 1)}
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    progress(1.0, "Done")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("score")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    try:
        r = run(a.score, Path(a.out))
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        print(f"ERROR {e}", flush=True)
        return 1
    print(json.dumps({"ok": True, "result": str(Path(a.out) / "result.json"), "seconds": r["seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
