"""Inspect how a sheet-music PDF encodes its music symbols.

For each PDF prints, per font: type/encoding, whether it has a /ToUnicode CMap,
whether it carries glyph names (simple fonts: /Encoding /Differences), how many
glyphs were drawn with it (page.get_texttrace()), sample code points / glyph
ids / glyph names, and the number of vector path drawings. Ends with a verdict:
  FONT PDF   - music symbols are font glyphs (a vector reader can map glyphs)
  PATH PDF   - no music font glyphs; symbols are drawn paths (or images)

Usage:
    .venv\\Scripts\\python.exe tests\\corpus\\inspect_pdf.py file.pdf [more.pdf ...]
        [--pages N] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import pymupdf

MUSIC_FONT_HINTS = ("leland", "bravura", "petaluma", "emmentaler", "gonville", "lilyjazz",
                    "mscore", "musejazz", "finalemaestro", "maestro", "opus", "sonata",
                    "petrucci", "engraver", "jazz", "smufl", "feta", "academico_music",
                    "musicalsymbols", "november", "sebastian", "profile", "golden_age")


def strip_subset(name: str) -> str:
    return re.sub(r"^[A-Z]{6}\+", "", name)


def is_music_font(name: str, codepoints: Counter) -> bool:
    n = strip_subset(name).lower().replace(" ", "").replace("-", "")
    if any(h in n for h in MUSIC_FONT_HINTS):
        return True
    total = sum(codepoints.values())
    pua = sum(v for cp, v in codepoints.items() if 0xE000 <= cp <= 0xF8FF)
    return total > 0 and pua / total > 0.5


def differences(doc, xref):
    """Glyph-name table from /Encoding /Differences of a simple font."""
    t, v = doc.xref_get_key(xref, "Encoding")
    if t == "xref":
        obj = doc.xref_object(int(v.split()[0]))
    elif t == "dict":
        obj = v
    else:
        return {}
    m = re.search(r"/Differences\s*\[(.*?)\]", obj, re.S)
    if not m:
        return {}
    table, code = {}, 0
    for tok in m.group(1).split():
        if tok.startswith("/"):
            table[code] = tok[1:]
            code += 1
        else:
            code = int(tok)
    return table


def inspect(path, max_pages=None):
    doc = pymupdf.open(path)
    fonts = {}
    glyphs = defaultdict(Counter)       # font -> codepoint counter
    gids = defaultdict(Counter)         # font -> glyph-id counter
    n_drawings = 0
    pages = range(doc.page_count if max_pages is None else min(max_pages, doc.page_count))
    for pno in pages:
        page = doc[pno]
        for xref, ext, ftype, name, ref, enc, *_ in page.get_fonts(full=True):
            key = strip_subset(name)
            if key not in fonts:
                tu = doc.xref_get_key(xref, "ToUnicode")[0] != "null"
                diffs = differences(doc, xref)
                fonts[key] = dict(xref=xref, file_ext=ext, type=ftype, encoding=enc,
                                  has_tounicode=tu, glyph_names=diffs)
        for span in page.get_texttrace():
            key = strip_subset(span["font"])
            for ch in span["chars"]:
                glyphs[key][ch[0]] += 1
                gids[key][ch[1]] += 1
        n_drawings += len(page.get_drawings())
    out = {"file": str(path), "pages": doc.page_count, "path_drawings": n_drawings,
           "fonts": []}
    music_glyphs = 0
    for key, f in fonts.items():
        cps = glyphs.get(key, Counter())
        music = is_music_font(key, cps)
        n = sum(cps.values())
        if music:
            music_glyphs += n
        sample = []
        for cp, cnt in cps.most_common(12):
            sample.append({"unicode": "U+%04X" % cp if cp not in (0xFFFD,) else "U+FFFD(none)",
                           "count": cnt})
        names = f["glyph_names"]
        out["fonts"].append({
            "name": key, "type": f["type"], "file": f["file_ext"], "encoding": f["encoding"],
            "music_font": music, "glyphs_drawn": n,
            "has_tounicode": f["has_tounicode"],
            "unicode_mapped": n - cps.get(0xFFFD, 0) if n else 0,
            "pua_codepoints": sum(v for cp, v in cps.items() if 0xE000 <= cp <= 0xF8FF),
            "glyph_names_in_encoding": sorted(set(names.values()))[:40],
            "distinct_glyph_ids": len(gids.get(key, ())),
            "top_codepoints": sample,
        })
    out["music_font_glyphs"] = music_glyphs
    out["verdict"] = "FONT PDF" if music_glyphs > 0 else "PATH PDF"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--pages", type=int, default=None, help="only first N pages")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args()
    res = [inspect(p, a.pages) for p in a.pdfs]
    if a.json:
        print(json.dumps(res, indent=1))
        return
    for r in res:
        print(f"== {r['file']}  pages={r['pages']}  path drawings={r['path_drawings']}"
              f"  -> {r['verdict']} ({r['music_font_glyphs']} music-font glyphs)")
        for f in r["fonts"]:
            tag = "MUSIC" if f["music_font"] else "text "
            print(f"  [{tag}] {f['name']:<22} {f['type']}/{f['file']} enc={f['encoding']}"
                  f"  glyphs={f['glyphs_drawn']}  ToUnicode={'yes' if f['has_tounicode'] else 'no'}"
                  f"  unicode-mapped={f['unicode_mapped']}  PUA={f['pua_codepoints']}"
                  f"  distinct-gids={f['distinct_glyph_ids']}")
            if f["glyph_names_in_encoding"]:
                print("        glyph names (/Differences):", ", ".join(f["glyph_names_in_encoding"]))
            if f["music_font"]:
                print("        top code points:",
                      ", ".join(f"{s['unicode']}x{s['count']}" for s in f["top_codepoints"]))


if __name__ == "__main__":
    main()
