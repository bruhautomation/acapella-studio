"""Audiveris on a PDF whose first page has no music (a cover, programme notes).

Audiveris flags such a page as invalid and then refuses to export the whole book, so a GIA octavo (cover and
notes on pages 1-2) gave nothing. omr.recognise now re-exports from the saved book with the valid pages only.
This builds a two-page PDF -- a page of text, then an engraved test score -- and reads it with Audiveris.

  python tests/test_omr_invalid_pages.py      (about 1 minute; exit code 0 = the music came through)
Also checks voices_only: a piano reduction "for rehearsal only" is left out and "Soprano2" is spaced.
"""
from __future__ import annotations

import faulthandler
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import paths  # noqa: E402,F401
from core import omr  # noqa: E402

SCORE = ROOT / "testdata" / "pdfcorpus" / "04_ties_dots" / "musescore.pdf"


def check_voices_only() -> list[str]:
    parts = [{"name": n} for n in ("Soprano1", "Soprano2 (upper)", "Alto 1", "Tenor", "Bass",
                                   "Piano (for rehearsal", "only) (upper)", "only) (lower)")]
    kept, dropped = omr.voices_only(parts)
    names = [p["name"] for p in kept]
    if names != ["Soprano 1", "Soprano 2 (upper)", "Alto 1", "Tenor", "Bass"] or len(dropped) != 3:
        return [f"voices_only kept {names}, dropped {dropped}"]
    kept, dropped = omr.voices_only([{"name": "Piano"}])     # a piano piece keeps its only part
    if [p["name"] for p in kept] != ["Piano"] or dropped:
        return ["voices_only left a piano-only score with nothing"]
    return []


def check_invalid_first_page() -> list[str]:
    import pymupdf

    if not omr.AUDIVERIS.exists():
        print("Audiveris not installed: skipped")
        return []
    work = Path(tempfile.mkdtemp(prefix="omr_invalid_"))
    pdf = work / "with_cover.pdf"
    doc = pymupdf.open()
    cover = doc.new_page(width=595, height=842)
    cover.insert_text((72, 120), "Programme notes", fontsize=28)
    cover.insert_text((72, 170), "This page has no music on it, like the cover of an octavo.", fontsize=12)
    doc.insert_pdf(pymupdf.open(str(SCORE)))
    doc.save(str(pdf))
    logs: list[str] = []
    files = omr.recognise(pdf, work / "audiveris", log=logs.append)
    failures = []
    if not files:
        failures.append("no MusicXML exported")
    if not any("pages without music skipped: 1" in line for line in logs):
        failures.append(f"page 1 was not reported as skipped: {logs}")
    parts = omr.extract_parts(omr.load_score(files)) if files else []
    notes = sum(len(p["notes"]) for p in parts)
    print(f"Audiveris: {len(files)} file(s), {len(parts)} part(s), {notes} notes")
    if notes < 15:          # the test score has 31 notes; Audiveris found 20: it need not be perfect, only present
        failures.append(f"only {notes} notes came through")
    return failures


def main() -> int:
    faulthandler.dump_traceback_later(240, exit=True)
    failures = check_voices_only() + check_invalid_first_page()
    for f in failures:
        print("FAIL", f)
    print("OK" if not failures else f"{len(failures)} failure(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
