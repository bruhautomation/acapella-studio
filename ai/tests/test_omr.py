"""Sheet music -> MIDI, graded against a score whose notes are known exactly (Bach chorales from music21's
built-in corpus, SATB with lyrics).

  python tests/test_omr.py            MusicXML path (no recognition): must be exact
  python tests/test_omr.py --pdf      also engrave each chorale to a PDF and read it back with Audiveris

The PDF is made with Verovio (engraving) + PyMuPDF (SVG -> PDF), like a publisher's digital score.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import paths  # noqa: E402,F401
from core import omr  # noqa: E402

OUT = ROOT / "testdata" / "omr"
CHORALES = ["bwv66.6", "bwv269", "bwv347"]


def truth(work: str) -> tuple[Path, list[dict]]:
    from music21 import corpus

    sc = corpus.parse(work)
    d = OUT / work
    d.mkdir(parents=True, exist_ok=True)
    xml = d / "original.musicxml"
    sc.write("musicxml", fp=str(xml))
    return xml, omr.extract_parts(sc)


def make_pdf(xml: Path) -> Path:
    import pymupdf as fitz
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "pageHeight": 2970, "scale": 45, "footer": "none", "header": "none",
                   "breaks": "auto", "svgViewBox": True, "adjustPageHeight": False})
    tk.loadFile(str(xml))
    pdf = fitz.open()
    import re

    for i in range(1, tk.getPageCount() + 1):
        svg = tk.renderToSVG(i)
        # MuPDF ignores the viewBox of Verovio's nested <svg class="definition-scale">: turn it into a scale
        outer = re.search(r'<svg viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
        inner = re.search(r'<svg class="definition-scale"([^>]*)viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>', svg)
        if outer and inner:
            k = float(outer.group(1)) / float(inner.group(2))
            svg = svg[:inner.start()] + f'<g transform="scale({k})"{inner.group(1)}>' + svg[inner.end():]
            cut = svg.rfind("</svg>", 0, svg.rfind("</svg>"))
            svg = svg[:cut] + "</g>" + svg[cut + len("</svg>"):]
        # Verovio strokes lines through a CSS rule that MuPDF ignores: stems and staff lines vanish
        svg = re.sub(r"<(path|polygon|polyline|rect|ellipse)(?![^>]*\sstroke=)", r'<\1 stroke="#000"', svg)
        svg = svg.replace("currentColor", "#000")
        page = fitz.open("svg", svg.encode())
        pdf.insert_pdf(fitz.open("pdf", page.convert_to_pdf()))
    out = xml.with_name("score.pdf")
    pdf.save(str(out))
    return out


def grade(ref: list[dict], got: list[dict]) -> list[tuple]:
    """Per reference part (matched by order): share of notes with the same pitch at the same position
    (and the same length), plus lyric syllables recovered."""
    rows = []
    for i, r in enumerate(ref):
        g = got[i] if i < len(got) else {"name": "(missing)", "notes": []}
        gset = {(round(s, 3), p) for s, d, p, _ in g["notes"]}
        gdur = {(round(s, 3), p): round(d, 3) for s, d, p, _ in g["notes"]}
        glyr = {(round(s, 3), p): ly for s, d, p, ly in g["notes"]}
        hit = sum(1 for s, d, p, _ in r["notes"] if (round(s, 3), p) in gset)
        dur = sum(1 for s, d, p, _ in r["notes"] if gdur.get((round(s, 3), p)) == round(d, 3))
        lyr_ref = [(round(s, 3), p, ly) for s, d, p, ly in r["notes"] if ly]
        lyr = sum(1 for s, p, ly in lyr_ref if glyr.get((s, p), "").strip("-") == ly.strip("-"))
        extra = len(g["notes"]) - hit
        rows.append((r["name"], g["name"], len(r["notes"]), hit / len(r["notes"]), dur / len(r["notes"]),
                     extra, (lyr / len(lyr_ref)) if lyr_ref else None))
    return rows


def main() -> int:
    pdf_too = "--pdf" in sys.argv
    ok = True
    for work in CHORALES:
        xml, ref = truth(work)
        paths_ = [("musicxml", xml)]
        if pdf_too:
            paths_.append(("pdf", make_pdf(xml)))
        for kind, src in paths_:
            out = OUT / work / kind
            omr.run(str(src), out, log=lambda *a: None)
            from music21 import converter

            got = omr.extract_parts(converter.parse(str(out / "score.musicxml")))
            print(f"\n{work} via {kind}: {len(ref)} parts in, {len(got)} parts out")
            for rn, gn, n, pitch_ok, dur_ok, extra, lyr in grade(ref, got):
                lyr_s = f"lyrics {lyr:6.1%}" if lyr is not None else "no lyrics"
                print(f"  {rn:10s} <- {gn:22s} {n:3d} notes  right pitch+place {pitch_ok:6.1%}  "
                      f"+length {dur_ok:6.1%}  extra {extra:3d}  {lyr_s}")
                if kind == "musicxml" and pitch_ok < 1.0:
                    ok = False
    print("\nMusicXML path exact:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
