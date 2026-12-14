"""Which music symbol is this glyph? Decided by its *shape*, so it works for any music font.

Fonts embedded in PDFs are often stripped subsets with no glyph names and no character map (MuseScore 1's
"MScore" font arrives as 15 anonymous glyphs), and every engraver uses its own font and code points. So
each distinct glyph is rendered from the PDF's own embedded font (with FreeType -- the same engine MuPDF
uses, so the glyph ids line up) and compared with reference symbols rendered from SMuFL fonts (Bravura,
Leland), by outline and by size in staff spaces. A page uses only 15-60 distinct glyphs, so this runs once
per glyph, not per symbol. SMuFL fonts are recognised directly by code point, no comparison needed.
"""
from __future__ import annotations

import functools
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FONT_DIR = Path(__file__).resolve().parents[2] / "vendor" / "musicfonts"
REF_FONTS = ["Bravura.otf", "Leland.otf"]
EM = 256          # render size in pixels per em
GRID = 32         # comparison grid

#: The symbols the reader needs, by SMuFL name.
CLASSES = [
    "noteheadBlack", "noteheadHalf", "noteheadWhole", "noteheadDoubleWhole",
    "restWhole", "restHalf", "restQuarter", "rest8th", "rest16th", "rest32nd", "rest64th",
    "gClef", "fClef", "cClef", "gClef8vb", "fClef8vb", "unpitchedPercussionClef1",
    "accidentalSharp", "accidentalFlat", "accidentalNatural", "accidentalDoubleSharp", "accidentalDoubleFlat",
    "augmentationDot",
    "flag8thUp", "flag8thDown", "flag16thUp", "flag16thDown", "flag32ndUp", "flag32ndDown",
    "timeSig0", "timeSig1", "timeSig2", "timeSig3", "timeSig4", "timeSig5", "timeSig6", "timeSig7",
    "timeSig8", "timeSig9", "timeSigCommon", "timeSigCutCommon",
    "fermataAbove", "fermataBelow", "brace", "bracketTop", "bracketBottom",
    "articAccentAbove", "articAccentBelow", "articTenutoAbove", "articMarcatoAbove", "breathMarkComma",
    "dynamicPiano", "dynamicMezzo", "dynamicForte", "dynamicSforzando", "dynamicCrescendoHairpin",
    "segno", "coda", "repeatDot", "tuplet3", "tuplet5", "tuplet6", "tuplet7", "noteheadXBlack", "caesura",
    "ornamentTrill", "graceNoteAcciaccaturaStemUp",
]


@functools.lru_cache(maxsize=1)
def smufl_codes() -> dict[str, int]:
    names = json.loads((FONT_DIR / "glyphnames.json").read_text(encoding="utf-8"))
    return {n: int(v["codepoint"][2:], 16) for n, v in names.items()}


@dataclass
class Shape:
    img: np.ndarray       # GRID x GRID, 0..1, ink bbox scaled into the grid, aspect kept
    w_em: float           # ink width / height in ems
    h_em: float
    x0_em: float          # ink box relative to the glyph origin (y up), in ems
    y0_em: float
    filled: float         # share of the ink box that is ink


def _face(data: bytes):
    import freetype

    face = freetype.Face(io.BytesIO(data))
    face.set_pixel_sizes(EM, EM)
    return face


def render(face, gid: int) -> Shape | None:
    """Render glyph ``gid`` of a FreeType face into a normalised :class:`Shape` (None if empty)."""
    import freetype

    try:
        face.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
    except Exception:  # noqa: BLE001
        return None
    bm = face.glyph.bitmap
    if bm.width == 0 or bm.rows == 0:
        return None
    a = np.array(bm.buffer, dtype=np.float32).reshape(bm.rows, bm.pitch)[:, : bm.width] / 255.0
    ys, xs = np.nonzero(a > 0.35)
    if xs.size == 0:
        return None
    a = a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = a.shape
    side = max(h, w)
    sq = np.zeros((side, side), np.float32)
    oy, ox = (side - h) // 2, (side - w) // 2
    sq[oy:oy + h, ox:ox + w] = a
    img = _resize(sq, GRID)
    left = face.glyph.bitmap_left + xs.min()
    top = face.glyph.bitmap_top - ys.min()
    return Shape(img=img, w_em=w / EM, h_em=h / EM, x0_em=left / EM, y0_em=(top - h) / EM,
                 filled=float((a > 0.5).mean()))


def _resize(a: np.ndarray, n: int) -> np.ndarray:
    """Area-average resize of a square array to n x n (no extra dependencies)."""
    side = a.shape[0]
    if side == n:
        return a
    idx = (np.arange(n + 1) * side / n).astype(int)
    out = np.zeros((n, n), np.float32)
    for i in range(n):
        r0, r1 = idx[i], max(idx[i] + 1, idx[i + 1])
        rows = a[r0:r1]
        for j in range(n):
            c0, c1 = idx[j], max(idx[j] + 1, idx[j + 1])
            out[i, j] = rows[:, c0:c1].mean()
    return out


@functools.lru_cache(maxsize=1)
def references() -> list[tuple[str, Shape, str]]:
    """(SMuFL name, shape, font) for every class, from each reference font. SMuFL em = 4 staff spaces."""
    import freetype

    codes = smufl_codes()
    refs = []
    for fname in REF_FONTS:
        path = FONT_DIR / fname
        if not path.exists():
            continue
        face = _face(path.read_bytes())
        for name in CLASSES:
            cp = codes.get(name)
            if cp is None:
                continue
            gid = face.get_char_index(cp)
            if not gid:
                continue
            shp = render(face, gid)
            if shp is not None:
                refs.append((name, shp, fname))
        del face
    _ = freetype
    return refs


def compare(a: Shape, a_spaces_per_em: float, b: Shape) -> float:
    """Distance between a PDF glyph and a reference (lower is closer). Shape by intersection-over-union of
    the normalised outlines; size by the log-ratio of width and height in staff spaces."""
    ia, ib = a.img > 0.5, b.img > 0.5
    union = np.logical_or(ia, ib).sum()
    iou = np.logical_and(ia, ib).sum() / union if union else 0.0
    wa, ha = a.w_em * a_spaces_per_em, a.h_em * a_spaces_per_em
    wb, hb = b.w_em * 4.0, b.h_em * 4.0
    size = abs(np.log(max(wa, 1e-3) / max(wb, 1e-3))) + abs(np.log(max(ha, 1e-3) / max(hb, 1e-3)))
    return float((1.0 - iou) + 0.6 * size)


@dataclass
class Verdict:
    name: str
    distance: float
    runner_up: str
    margin: float


def classify(shape: Shape, spaces_per_em: float) -> Verdict:
    best: dict[str, float] = {}
    for name, ref, _font in references():
        d = compare(shape, spaces_per_em, ref)
        if d < best.get(name, 9e9):
            best[name] = d
    ranked = sorted(best.items(), key=lambda kv: kv[1])
    (n1, d1), (n2, d2) = ranked[0], ranked[1]
    return Verdict(n1, d1, n2, d2 - d1)


#: Glyph names some music fonts carry inside the PDF (LilyPond's Emmentaler / Feta; Gonville) -> SMuFL class.
#: When a font names its glyphs, the name is exact and wins over the shape comparison.
NAMED = {
    "noteheads.s0": "noteheadWhole", "noteheads.s1": "noteheadHalf", "noteheads.s2": "noteheadBlack",
    "noteheads.sM1": "noteheadDoubleWhole", "noteheads.s2cross": "noteheadXBlack",
    "rests.0": "restWhole", "rests.1": "restHalf", "rests.0o": "restWhole", "rests.1o": "restHalf",
    "rests.2": "restQuarter", "rests.2classical": "restQuarter", "rests.3": "rest8th", "rests.4": "rest16th",
    "rests.5": "rest32nd", "rests.6": "rest64th",
    "clefs.G": "gClef", "clefs.G_change": "gClef", "clefs.F": "fClef", "clefs.F_change": "fClef",
    "clefs.C": "cClef", "clefs.C_change": "cClef", "clefs.percussion": "unpitchedPercussionClef1",
    "accidentals.sharp": "accidentalSharp", "accidentals.flat": "accidentalFlat",
    "accidentals.natural": "accidentalNatural", "accidentals.doublesharp": "accidentalDoubleSharp",
    "accidentals.flatflat": "accidentalDoubleFlat",
    "dots.dot": "augmentationDot",
    "flags.u3": "flag8thUp", "flags.d3": "flag8thDown", "flags.u4": "flag16thUp", "flags.d4": "flag16thDown",
    "flags.u5": "flag32ndUp", "flags.d5": "flag32ndDown",
    "timesig.C44": "timeSigCommon", "timesig.C22": "timeSigCutCommon",
    "zero": "timeSig0", "one": "timeSig1", "two": "timeSig2", "three": "timeSig3", "four": "timeSig4",
    "five": "timeSig5", "six": "timeSig6", "seven": "timeSig7", "eight": "timeSig8", "nine": "timeSig9",
    "scripts.ufermata": "fermataAbove", "scripts.dfermata": "fermataBelow", "brackettips.up": "bracketTop",
    "brackettips.down": "bracketBottom", "scripts.sforzato": "articAccentAbove", "scripts.tenuto": "articTenutoAbove",
    "scripts.rcomma": "breathMarkComma", "scripts.trill": "ornamentTrill", "scripts.segno": "segno",
    "scripts.coda": "coda",
}


def named_class(face, gid: int, smufl_names: dict[int, str]) -> str | None:
    """The SMuFL class a font's own glyph name gives, if any ("noteheads.s2", "uniE0A4", "noteheadBlack")."""
    try:
        raw = face.get_glyph_name(gid)
    except Exception:  # noqa: BLE001
        return None
    name = raw.decode("latin-1", "replace") if isinstance(raw, bytes) else str(raw or "")
    if name in NAMED:
        return NAMED[name]
    if name in CLASSES:
        return name
    if name.startswith("uni") and len(name) == 7:
        try:
            return smufl_names.get(int(name[3:], 16))
        except ValueError:
            return None
    return None


class GlyphBook:
    """Per-document cache: (font xref, glyph id) -> Verdict. SMuFL fonts are read by code point."""

    def __init__(self, doc):
        self.doc = doc
        self._faces: dict[int, object] = {}
        self._shapes: dict[tuple[int, int], Shape | None] = {}
        self._verdicts: dict[tuple, Verdict | None] = {}
        self._smufl_names = {v: k for k, v in smufl_codes().items() if k in CLASSES}

    def face(self, xref: int):
        if xref not in self._faces:
            try:
                _name, _ext, _type, data = self.doc.extract_font(xref)
                self._faces[xref] = _face(data) if data else None
            except Exception:  # noqa: BLE001
                self._faces[xref] = None
        return self._faces[xref]

    def shape(self, xref: int, gid: int) -> Shape | None:
        key = (xref, gid)
        if key not in self._shapes:
            face = self.face(xref)
            self._shapes[key] = render(face, gid) if face is not None else None
        return self._shapes[key]

    def verdict(self, xref: int, gid: int, code: int, smufl_font: bool, spaces_per_em: float) -> Verdict | None:
        key = (xref, gid, round(spaces_per_em, 1))
        if key in self._verdicts:
            return self._verdicts[key]
        v = None
        face = self.face(xref)
        named = named_class(face, gid, self._smufl_names) if face is not None else None
        if smufl_font and code in self._smufl_names:
            v = Verdict(self._smufl_names[code], 0.0, "", 9.0)
        elif named:
            v = Verdict(named, 0.0, "", 9.0)
        else:
            shp = self.shape(xref, gid)
            if shp is not None:
                v = classify(shp, spaces_per_em)
        self._verdicts[key] = v
        return v
