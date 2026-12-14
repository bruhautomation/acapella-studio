"""Sheet music: the parts as a MusicXML score (lyrics under the notes) and a printable page engraved with Verovio.
Runs offline. MusicXML opens in MuseScore, Finale, Sibelius, Dorico, Noteflight, etc."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np

GRID = 0.25  # quarter lengths: 16th notes


def _beat_grid(notes_all, bpm: float) -> float:
    """Phase (seconds) of the beat grid that best fits the note onsets."""
    beat = 60.0 / bpm
    on = np.array([n.start for n in notes_all])
    if on.size == 0:
        return 0.0
    step = beat * GRID
    best, best_err = 0.0, 1e9
    for ph in np.linspace(0, step, 12, endpoint=False):
        r = (on - ph) / step
        err = float(np.mean(np.abs(r - np.round(r))))
        if err < best_err:
            best, best_err = ph, err
    return best


def _spell(midi: int, flats: bool):
    from music21 import pitch

    p = pitch.Pitch(midi=midi)
    if flats and p.accidental is not None and p.accidental.name == "sharp":
        p = p.getEnharmonic()
    return p


def build_score(title: str, parts: list[tuple[str, list, list | None]], bpm: float):
    """parts: [(name, notes, labels or None)], notes monophonic and sorted."""
    from music21 import clef, key, layout, metadata, meter, note, stream, tempo

    allnotes = [n for _, ns, _ in parts for n in ns]
    while bpm > 150:  # beat trackers often lock onto double time; half-time reads better
        bpm /= 2
    phase = _beat_grid(allnotes, bpm)
    q = lambda t: max(0.0, round((t - phase) * bpm / 60.0 / GRID) * GRID)  # noqa: E731

    score = stream.Score()
    score.insert(0, metadata.Metadata(title=title, composer="Transcribed with Acapella Studio"))
    # key from all pitches (weighted by length)
    probe = stream.Stream()
    for n in allnotes:
        probe.append(note.Note(n.pitch, quarterLength=max(GRID, (n.end - n.start) * bpm / 60)))
    try:
        k = probe.analyze("key")
    except Exception:
        k = key.Key("C")
    flats = k.sharps < 0

    for name, notes, labels in parts:
        part = stream.Part()
        part.partName = name
        part.insert(0, k.asKey() if hasattr(k, "asKey") else k)
        part.insert(0, meter.TimeSignature("4/4"))
        if part is not None and not score.parts:
            part.insert(0, tempo.MetronomeMark(number=round(bpm)))
        med = float(np.median([n.pitch for n in notes])) if notes else 60
        part.insert(0, clef.BassClef() if med < 55 else clef.Treble8vbClef() if med < 62 and "tenor" in name.lower()
                    else clef.TrebleClef())
        cursor = 0.0
        for i, n in enumerate(notes):
            s = q(n.start)
            e = q(n.end)
            if s < cursor:
                s = cursor
            if e <= s:
                e = s + GRID
            nxt = q(notes[i + 1].start) if i + 1 < len(notes) else None
            if nxt is not None and nxt > s:
                e = min(e, nxt)
            if s > cursor:
                part.insert(cursor, note.Rest(quarterLength=s - cursor))
            m = note.Note(_spell(int(n.pitch), flats), quarterLength=e - s)
            if labels and labels[i][1] == 2 and labels[i][0]:
                m.lyric = labels[i][0].lower()
            part.insert(s, m)
            cursor = e
        score.insert(0, part)
    score.insert(0, layout.StaffGroup(list(score.parts), symbol="bracket"))
    return score.makeNotation()


def write(out_dir: Path, title: str, parts, bpm: float) -> dict:
    """Write '<title> - sheet music.musicxml' and a printable '<title> - sheet music.html'."""
    out_dir.mkdir(parents=True, exist_ok=True)
    score = build_score(title, parts, bpm)
    xml_path = out_dir / f"{title} - sheet music.musicxml"
    score.write("musicxml", fp=str(xml_path))
    html_path = out_dir / f"{title} - sheet music.html"
    pages = engrave(xml_path)
    page_html = "\n".join(f'<div class="page">{svg}</div>' for svg in pages)
    html_path.write_text(
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)} - sheet music</title>"
        "<style>body{margin:0;background:#888}.page{background:#fff;width:210mm;margin:12px auto;padding:0;"
        "box-shadow:0 2px 8px #0004}.page svg{width:100%;height:auto;display:block}"
        ".tip{font:14px sans-serif;color:#fff;text-align:center;padding:8px}"
        "@media print{body{background:#fff}.page{margin:0;box-shadow:none;break-after:page}.tip{display:none}}</style>"
        f"<div class='tip'>Print with Ctrl+P (choose “Save as PDF” for a PDF). Rhythms are snapped to 16th notes: "
        f"a first draft to learn from, not an engraved edition.</div>{page_html}",
        encoding="utf-8")
    return {"musicxml": str(xml_path), "html": str(html_path), "pages": len(pages)}


def engrave(xml_path: Path) -> list[str]:
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "pageHeight": 2970, "pageMarginLeft": 80, "pageMarginRight": 80,
                   "pageMarginTop": 80, "pageMarginBottom": 80, "scale": 40, "adjustPageHeight": False,
                   "breaks": "auto", "footer": "none"})
    if not tk.loadFile(str(xml_path)):
        raise RuntimeError("Verovio could not read the MusicXML")
    return [tk.renderToSVG(p) for p in range(1, tk.getPageCount() + 1)]
