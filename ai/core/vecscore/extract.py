"""Page -> primitives: music glyphs (classified), text words, straight segments, filled shapes, curves.

Only what is on the visible page counts: some writers (MuseScore 1 / Qt) draw neighbouring content beyond
the page edge and rely on clipping, so anything whose points fall outside the crop box is dropped.
Coordinates are PDF points, y down. A *staff space* (distance between two staff lines) is the unit for
every tolerance downstream; it is measured from the staves themselves.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import numpy as np

from .glyphs import GlyphBook

MUSIC_FONT_HINTS = ("mscore", "petrucci", "bravura", "leland", "petaluma", "emmentaler", "feta", "gonville", "sebastian",
                    "maestro", "opus", "sonata", "engraver", "november", "finale", "jazz", "broadway", "musescore",
                    "lilyjazz", "smufl", "golden age", "kousou", "musejazz", "ash", "aruvarb", "bach", "helsinki")


@dataclass
class Glyph:
    name: str            # SMuFL class name, or "" when not a music symbol
    code: int
    font: str
    cx: float            # ink centre (page points)
    cy: float
    x0: float            # ink box
    y0: float
    x1: float
    y1: float
    size: float
    distance: float = 0.0
    margin: float = 9.0


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    font: str
    italic: bool = False
    continues: bool = False     # a lyric syllable whose word goes on ("Ma-"): reader._mark_continuing

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Seg:
    """A straight stroke (or a thin filled rectangle), normalised so x0<=x1, y0<=y1."""
    x0: float
    y0: float
    x1: float
    y1: float
    width: float

    @property
    def horizontal(self) -> bool:
        return abs(self.y1 - self.y0) <= max(0.05, 0.02 * abs(self.x1 - self.x0))

    @property
    def vertical(self) -> bool:
        return abs(self.x1 - self.x0) <= max(0.05, 0.02 * abs(self.y1 - self.y0))


@dataclass
class Shape:
    """A filled polygon (beam candidates) or curve (tie/slur candidates)."""
    kind: str            # "poly" or "curve"
    x0: float
    y0: float
    x1: float
    y1: float
    points: list = field(default_factory=list)


@dataclass
class PageData:
    index: int
    width: float
    height: float
    glyphs: list[Glyph]
    words: list[Word]
    segs: list[Seg]
    shapes: list[Shape]


def _inside(rect, x: float, y: float, tol: float = 1.0) -> bool:
    return rect.x0 - tol <= x <= rect.x1 + tol and rect.y0 - tol <= y <= rect.y1 + tol


def _is_music_font(name: str, codes: list[int]) -> bool:
    low = name.lower()
    if any(h in low for h in MUSIC_FONT_HINTS):
        return True
    pua = sum(1 for c in codes if 0xE000 <= c <= 0xF8FF)
    return pua >= max(1, len(codes) // 2)


#: A font is music when at least this share of its characters on the page look like music symbols.
SHAPE_VOTE = 0.5
#: ... where "look like" is a shape distance under this (noteheads score ~0.1-0.4, letters >= 0.6).
CONFIDENT = 0.45
#: ... and a symbol in such a font matching no better than this is not taken as music at all.
WEAK = 0.78


_CMAPS: dict = {}


def _cid_unicode(doc, xref: int) -> dict:
    """A Type0 font's ToUnicode table, glyph number -> character (empty when it has none)."""
    import re

    key = (id(doc), xref)
    if key not in _CMAPS:
        table: dict[int, int] = {}
        try:
            kind, val = doc.xref_get_key(xref, "ToUnicode")
            if kind == "xref":
                text = doc.xref_stream(int(val.split()[0])).decode("latin-1", "replace")
                for block in re.findall(r"beginbfchar(.*?)endbfchar", text, re.S):
                    for a, u in re.findall(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", block):
                        table[int(a, 16)] = int(u[:4], 16)
                for block in re.findall(r"beginbfrange(.*?)endbfrange", text, re.S):
                    for a, b, u in re.findall(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>", block):
                        for k in range(int(a, 16), int(b, 16) + 1):
                            table[k] = int(u[:4], 16) + k - int(a, 16)
        except Exception:  # noqa: BLE001 - no table: every subset scores 0, the first one is used
            pass
        _CMAPS[key] = table
    return _CMAPS[key]


def _music_by_shape(spans, fonts: dict, book: GlyphBook, spacing: float) -> set[str]:
    """Music fonts that neither their name nor their encoding gives away.

    A PDF printed through a driver (Ghostscript "PDFCreator", Musicnotes downloads, many publisher files)
    renames every embedded font ("TT26o00") and keeps the font's own encoding -- the Sonata / Maestro
    tradition, where a treble clef is "G" or "&", a notehead is "Ï" and a sharp is "#". Neither test
    in _is_music_font sees those, the page read as having no music, and the import fell back to optical
    recognition of a picture of it. So every other font on the page is put to a vote: how many of its
    characters, drawn from the font itself, match a music symbol's shape closely. Measured on such a score:
    the music font 74-90% of its characters, every text font 0-7%."""
    from .glyphs import classify

    per_font: dict[str, list] = {}
    for span in spans:
        fname = span["font"]
        if fonts.get(fname) is None or _is_music_font(fname, [c[0] for c in span["chars"]]):
            continue
        per_font.setdefault(fname, []).extend((c[1], float(span["size"]), span.get("xref") or fonts[fname])
                                              for c in span["chars"] if c[0] != 32)
    music = set()
    for fname, chars in per_font.items():
        if not chars:
            continue
        good = 0
        memo: dict = {}
        for gid, size, xref in chars:
            key = (xref, gid, round(size, 1))
            if key not in memo:
                shp = book.shape(xref, gid)
                v = classify(shp, size / spacing) if shp is not None else None
                memo[key] = v is not None and v.distance < CONFIDENT
            good += memo[key]
        if good >= SHAPE_VOTE * len(chars):
            music.add(fname)
    return music


def extract(doc, page_index: int, book: GlyphBook, spacing_hint: float | None = None) -> PageData:
    page = doc[page_index]
    R = page.cropbox if page.cropbox.width > 0 else page.rect
    if page.rotation:
        R = page.rect

    # -- vector drawings ----------------------------------------------------------------------------
    segs: list[Seg] = []
    shapes: list[Shape] = []
    outlines: list = []          # filled paths that may be music symbols drawn as outlines (see below)
    for d in page.get_drawings():
        items = d["items"]
        filled = d.get("fill") is not None
        width = float(d.get("width") or 0.0)
        pts_all = []
        for it in items:
            if it[0] == "l":
                pts_all += [it[1], it[2]]
            elif it[0] == "c":
                pts_all += [it[1], it[4]]
            elif it[0] == "re":
                r = it[1]
                pts_all += [r.tl, r.br]
            elif it[0] == "qu":
                q = it[1]
                pts_all += [q.ul, q.ur, q.ll, q.lr]
        if not pts_all or not any(_inside(R, p.x, p.y) for p in pts_all):
            continue
        kinds = [it[0] for it in items]
        if not filled and all(k == "l" for k in kinds):
            for it in items:
                a, b = it[1], it[2]
                segs.append(Seg(min(a.x, b.x), min(a.y, b.y), max(a.x, b.x), max(a.y, b.y), width))
            continue
        xs = [p.x for p in pts_all]
        ys = [p.y for p in pts_all]
        bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
        if filled and all(k in ("l", "re", "qu") for k in kinds):
            # a thin filled rectangle is a stroke (stems / barlines / staff lines in some writers)
            w, h = bx1 - bx0, by1 - by0
            if len(kinds) <= 5 and (w < 0.6 and h > 2 * w or h < 0.6 and w > 2 * h):
                if w < h:
                    segs.append(Seg((bx0 + bx1) / 2, by0, (bx0 + bx1) / 2, by1, w))
                else:
                    segs.append(Seg(bx0, (by0 + by1) / 2, bx1, (by0 + by1) / 2, h))
                continue
            shapes.append(Shape("poly", bx0, by0, bx1, by1, [(p.x, p.y) for p in pts_all]))
            continue
        if "c" in kinds:
            shapes.append(Shape("curve", bx0, by0, bx1, by1, [(p.x, p.y) for p in pts_all]))
            if filled:
                outlines.append((items, (bx0, by0, bx1, by1), len(shapes) - 1))

    # -- fonts / glyphs / words -------------------------------------------------------------------------
    fonts: dict[str, int] = {}
    subsets: dict[str, list[int]] = {}
    for xref, _ext, _typ, basefont, *_rest in page.get_fonts(full=True):
        fonts[basefont.split("+")[-1]] = xref
        subsets.setdefault(basefont.split("+")[-1], []).append(xref)

    def span_xref(span) -> int | None:
        """The font object a text run uses. Finale / GIA PDFs embed one music font as several subsets with
        the same name (three "RDYATJ+Maestro" on a page, 15, 15 and 2 glyphs); the text trace names only
        the font, so a run's glyph numbers were looked up in the wrong subset and rendered nothing. The
        right one is the subset whose ToUnicode table maps the run's glyph numbers to its characters."""
        cands = subsets.get(span["font"], [])
        if len(cands) <= 1:
            return cands[0] if cands else None
        return max(cands, key=lambda x: sum(1 for c in span["chars"] if _cid_unicode(doc, x).get(c[1]) == c[0]))
    spacing = spacing_hint or _guess_spacing(segs) or 7.0
    glyphs: list[Glyph] = []
    text_chars: list[tuple] = []
    spans = page.get_texttrace()
    for span in spans:
        span["xref"] = span_xref(span)
    shaped = _music_by_shape(spans, fonts, book, spacing)
    # Text runs: an unbroken stretch of drawing, where each character starts where the last one ended.
    # Engravers draw a lyric syllable per text call, which tells two syllables apart even when they nearly
    # touch under fast notes; but a PDF re-saved by another program (Ghostscript, "print to PDF") merges
    # the calls into one long span, drawn word by word all over the line. A jump in the drawing is the same
    # signal: so words are told apart by run, not by span.
    run = -1
    last_end: tuple | None = None
    for span_no, span in enumerate(spans):
        fname = span["font"]
        xref = span.get("xref") or fonts.get(fname)
        codes = [ch[0] for ch in span["chars"]]
        music = xref is not None and (_is_music_font(fname, codes) or fname in shaped)
        size = float(span["size"])
        for ch in span["chars"]:
            code, gid, origin, bbox = ch[0], ch[1], ch[2], ch[3]
            if not _inside(R, origin[0], origin[1], 2.0):
                continue
            if not music:
                joined = last_end is not None and last_end[2] == span_no and \
                    -0.12 * size < origin[0] - last_end[0] < 0.03 * size and abs(origin[1] - last_end[1]) < 0.05 * size
                if not joined:
                    run += 1
                last_end = (bbox[2], origin[1], span_no)
                text_chars.append((code, bbox, size, fname, origin, run))
                continue
            shp = book.shape(xref, gid)
            if shp is None:
                continue
            smufl = any(h in fname.lower() for h in ("bravura", "leland", "petaluma", "smufl", "finalemaestro",
                                                        "sebastian", "musejazz"))
            v = book.verdict(xref, gid, code, smufl, size / spacing)
            if v is not None and fname in shaped and v.distance > WEAK:
                # A font found by its shapes also prints text-like symbols -- the "s f z" of sfz -- and a
                # poor match must not become a note: the "z" read as a half notehead (0.81) and added two
                # beats to the last bar of every part.
                v = None
            x0 = origin[0] + shp.x0_em * size
            x1 = x0 + shp.w_em * size
            y1 = origin[1] - shp.y0_em * size
            y0 = y1 - shp.h_em * size
            glyphs.append(Glyph(v.name if v else "", code, fname, (x0 + x1) / 2, (y0 + y1) / 2, x0, y0, x1, y1,
                                size, v.distance if v else 9.0, v.margin if v else 0.0))
    words = _words(text_chars)
    if outlines and not any(g.name for g in glyphs):
        # No music font on a page that has curves: the notation may be drawn as outlines ("text as
        # curves" / Ghostscript -dNoOutputFonts / some print drivers). Read each filled outline as a glyph.
        found = _outline_glyphs(outlines, spacing)
        if found:
            used = {i for _g, i in found}
            glyphs += [g for g, _i in found]
            shapes = [sh for k, sh in enumerate(shapes) if k not in used]
    return PageData(page_index, R.width, R.height, glyphs, words, segs, shapes)


#: An outline is taken as a music symbol only when it matches one this closely (ties, slurs and the letters
#: of outlined text match nothing well).
OUTLINE_CONFIDENT = 0.5


def _outline_glyphs(outlines: list, spacing: float) -> list:
    """Music symbols drawn as filled outlines, read with the same shape classifier as font glyphs.

    Each path is rasterised at the scale the font renderer uses (one em = four staff spaces), with even-odd
    filling so the hole of a half note stays a hole. Returns [(Glyph, index of the curve Shape it was)]."""
    from PIL import Image, ImageChops, ImageDraw

    from .glyphs import EM, GRID, Shape as GShape, _resize, classify

    em_pt = 4.0 * spacing
    px = EM / em_pt                     # pixels per point
    out = []
    for items, (bx0, by0, bx1, by1), shape_index in outlines:
        w_pt, h_pt = bx1 - bx0, by1 - by0
        if w_pt <= 0 or h_pt <= 0 or max(w_pt, h_pt) > 10 * spacing:
            continue                    # ties, slurs, brackets, hairpins: too long to be a symbol
        # subpaths: a new one starts wherever an item does not continue from the last
        polys, cur, last = [], [], None
        for it in items:
            if it[0] == "l":
                pts = [it[1], it[2]]
            elif it[0] == "c":
                p0, c1, c2, p3 = it[1], it[2], it[3], it[4]
                pts = []
                for k in range(9):
                    t = k / 8.0
                    mt = 1 - t
                    pts.append(type(p0)(mt ** 3 * p0.x + 3 * mt * mt * t * c1.x + 3 * mt * t * t * c2.x + t ** 3 * p3.x,
                                        mt ** 3 * p0.y + 3 * mt * mt * t * c1.y + 3 * mt * t * t * c2.y + t ** 3 * p3.y))
            elif it[0] == "re":
                r = it[1]
                pts = [r.tl, r.tr, r.br, r.bl, r.tl]
            elif it[0] == "qu":
                q = it[1]
                pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
            else:
                continue
            if last is None or abs(pts[0].x - last.x) > 1e-3 or abs(pts[0].y - last.y) > 1e-3:
                if len(cur) > 2:
                    polys.append(cur)
                cur = [pts[0]]
            cur += pts[1:]
            last = pts[-1]
        if len(cur) > 2:
            polys.append(cur)
        if not polys:
            continue
        W, H = max(1, int(round(w_pt * px)) + 2), max(1, int(round(h_pt * px)) + 2)
        img = Image.new("1", (W, H), 0)
        for poly in polys:                 # even-odd: every subpath toggles what is under it
            layer = Image.new("1", (W, H), 0)
            ImageDraw.Draw(layer).polygon([((q.x - bx0) * px + 1, (q.y - by0) * px + 1) for q in poly], fill=1)
            img = ImageChops.logical_xor(img, layer)
        a = np.asarray(img, dtype=np.float32)
        ys, xs = np.nonzero(a > 0.5)
        if xs.size == 0:
            continue
        a = a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        h, w = a.shape
        side = max(h, w)
        sq = np.zeros((side, side), np.float32)
        sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = a
        shp = GShape(img=_resize(sq, GRID), w_em=w / EM, h_em=h / EM, x0_em=0.0, y0_em=0.0,
                     filled=float((a > 0.5).mean()))
        v = classify(shp, 4.0)
        # A clef is big and unlike anything else, and a part read in the wrong one is wrong throughout:
        # LilyPond's clefs (Emmentaler, named in the font but nameless as outlines) match Bravura's at
        # 0.52-0.56, well clear of the runner-up -- accept a clear lead there.
        clef_ok = v.name.endswith(("Clef", "Clef8vb")) and v.distance < 0.65 and v.margin > 0.15
        if v.distance >= OUTLINE_CONFIDENT and not clef_ok:
            continue
        out.append((Glyph(v.name, 0, "(outline)", (bx0 + bx1) / 2, (by0 + by1) / 2, bx0, by0, bx1, by1,
                          em_pt, v.distance, v.margin), shape_index))
    return out



def _guess_spacing(segs: list[Seg]) -> float | None:
    ys = sorted({round(s.y0, 2) for s in segs if s.horizontal and s.x1 - s.x0 > 40})
    if len(ys) < 5:
        return None
    gaps = np.diff(ys)
    gaps = gaps[(gaps > 2) & (gaps < 20)]
    return float(np.median(gaps)) if gaps.size else None


_DICT: list[str] | None = None


def _english_words() -> list[str]:
    """CMU pronouncing dictionary words, sorted (for prefix lookups); [] if it is not installed."""
    global _DICT
    if _DICT is None:
        try:
            from core import paths  # noqa: F401 - points NLTK at the engine's own data folder
            from nltk.corpus import cmudict

            _DICT = sorted(cmudict.dict())
        except Exception:  # noqa: BLE001
            _DICT = []
    return _DICT


def _unmangle_ligature(text: str) -> str:
    """Ghostscript (9.x pdfwrite) writes the Unicode of the ligatures U+FB00-FB06 (ff fi fl ffi ffl) as
    the single code 0x00FB, "û": a re-saved "ﬂow" read as "ûow". Choose the ligature that
    makes an English word -- or the start of one, for a syllable such as "fi-" -- and keep a real "û"
    (French "sûr") when nothing fits."""
    import bisect
    import re

    words = _english_words()

    def fits(candidate: str) -> int:
        # only punctuation goes: a letter such as the "û" itself must stay, or "ûow" scored as "ow"
        core = re.sub(r"[^\w']|[\d_]", "", candidate.lower())
        if not core or not words:
            return 0
        i = bisect.bisect_left(words, core)
        if i < len(words) and words[i] == core:
            return 2
        return 1 if i < len(words) and words[i].startswith(core) else 0

    best, score = text, fits(text)
    for lig in ("fi", "fl", "ff", "ffi", "ffl"):
        cand = text.replace("û", lig)
        s = fits(cand)
        if s > score:
            best, score = cand, s
    return best


def _words(chars: list[tuple]) -> list[Word]:
    """Characters -> words: split at spaces and at gaps wider than a fifth of the font size."""
    words: list[Word] = []
    cur: list[tuple] = []

    def flush():
        if not cur:
            return
        # NFKC folds typographic ligatures (U+FB01 "fi", U+FB02 "fl") and other presentation forms back to
        # plain letters, so "ﬂow" reads as "flow"
        text = unicodedata.normalize("NFKC", "".join(chr(c[0]) for c in cur)).strip()
        if "û" in text:
            text = _unmangle_ligature(text)
        if text:
            xs0 = min(c[1][0] for c in cur)
            xs1 = max(c[1][2] for c in cur)
            ys0 = min(c[1][1] for c in cur)
            ys1 = max(c[1][3] for c in cur)
            fname = cur[0][3]
            words.append(Word(text, xs0, ys0, xs1, ys1, cur[0][2], fname, "italic" in fname.lower()))
        cur.clear()

    # Do text-drawing calls carry whole words/syllables (MuseScore 4, LilyPond, Finale, Sibelius) or single
    # letters (Qt-era writers)? When they carry words, a new call is a new word even when it touches the
    # last one -- engravers squeeze syllables under fast notes until they almost meet ("our|glad|hearts").
    per_span: dict[int, int] = {}
    for c in chars:
        per_span[c[5]] = per_span.get(c[5], 0) + 1
    spans_are_words = bool(per_span) and sum(1 for n in per_span.values() if n == 1) < 0.5 * len(per_span)
    # Lines first (baselines within 0.3 em), then left to right. Sorting on a rounded baseline let two
    # characters 0.1 pt apart in height land out of order and glue words across the whole page.
    # A line also shares its type size: a "PREVIEW" watermark letter (100 pt) whose baseline happened to
    # fall on a lyric line sat between its letters ("rou" | "nd") and cut the word in two.
    lines: list[list[tuple]] = []
    for c in sorted(chars, key=lambda c: c[4][1]):
        home = next((ln for ln in reversed(lines[-6:]) if abs(c[4][1] - ln[0][4][1]) < 0.3 * c[2]
                     and abs(c[2] - ln[0][2]) < 0.3 * max(c[2], ln[0][2])), None)
        if home is not None:
            home.append(c)
        else:
            lines.append([c])
    ordered = []
    for line in lines:
        ordered += sorted(line, key=lambda c: c[4][0])
        ordered.append(None)                       # line break
    for c in ordered:
        if c is None:
            flush()
            continue
        code, bbox, size, fname, origin, span_no = c
        if cur:
            prev = cur[-1]
            same_line = abs(prev[4][1] - origin[1]) < size * 0.3
            gap = bbox[0] - prev[1][2]
            # a new text-drawing call with a visible gap starts a new word (LilyPond sets each syllable
            # separately, 0.18 em apart); writers that draw letter by letter leave no gap
            if same_line and span_no != prev[5] and gap > (-size * 0.15 if spans_are_words else size * 0.1):
                flush()
                gap = -1.0
            # Letters inside a word sit within ~0.1 em of each other; lyric writers often place the next word
            # by position with no space character, a gap of only ~0.3 em ("did you" under two close notes).
            # A letter straight after . , ; : ! ? starts the next word: punctuation ends a lyric word, and
            # syllables under close notes can touch exactly ("sky." 332.0 | "Stars" 332.1) -- told apart only
            # by their separate text calls, which a PDF re-saved by another program merges.
            after_stop = chr(prev[0]) in ".,;:!?" and chr(code).isalpha()
            if not same_line or gap > size * 0.2 or gap < -size * 0.3 or prev[3] != fname \
                    or abs(prev[2] - size) > 0.5 or after_stop:
                flush()
        if chr(code).isspace():
            flush()
            continue
        cur.append(c)
    flush()
    return words
