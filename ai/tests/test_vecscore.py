"""The vector PDF reader against engraved ground truth -- run it after any change to core/vecscore.

  python tests/test_vecscore.py        (about 2-3 min; exit code 0 = every bar holds)

Corpus: testdata/pdfcorpus (14 cases, each engraved by MuseScore 4 and LilyPond, with truth.json written
from the source MusicXML; rebuild with tests/corpus/build_corpus.py). What must hold:
  * every case: the right number of bars, and every part present;
  * notes (onset + pitch) and durations: exact for every case and engraver;
  * later verses (2, 3...): every note's words, in verse order, exact for both engravers;
  * written out as sung (repeats expanded): case 15's bar order 1 2 3 4 2 3 5 6 7 8, every note and the
    right verse on each pass exact; the chorales sing their repeated opening twice; D.S. al Coda (case 25:
    1-6, back to the segno 2-4, on to the coda 7-8) and D.C. al Fine (case 26: 1-6, 1-4) followed exactly;
    nothing else changes. The jump rules (no repeats after a D.S. / D.C., last ending only, Fine, To Coda)
    are also checked on their own;
  * lyrics: exact for MuseScore; LilyPond >= 99% except case 12, where LilyPond itself prints a syllable
    before the line break, away from its note, which shifts that soprano line (>= 55%).
Also, when the user's own score is on disk, it is read with no rhythm problems beyond the one bar that is
wrong in the printed score itself.
"""
from __future__ import annotations

import copy
import faulthandler
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE / "corpus"))

import score_reader  # noqa: E402

LYRIC_FLOOR = {("lilypond", "12_five_part_lyrics"): 0.55}   # one soprano line; see the docstring
# bars once the repeats are written out as sung; every other case has no repeat and must not change
SUNG_BARS = {"02_bach_bwv269_lyrics": 32, "03_bach_bwv347_lyrics": 21, "15_repeats_endings_verses": 10,
             "25_ds_al_coda": 11, "26_dc_al_fine": 10}


def _jump_rules() -> list[str]:
    """sung_order on its own, for what the engraved cases do not cover. Bars are 0-based here."""
    from core.vecscore.score import sung_order

    bad = []
    cases = [
        # |: 1 2 [1. 3 :| [2. 4 5 6 D.S. al Fine, segno at 1, Fine at 4: after the D.S. no repeat is taken
        # and only the last ending is sung, then the song stops at the Fine
        ((8, {1}, {3}, {3: (1,), 4: (2,)}, {"segno": {1}, "fine": {4}, "ds": {6}}),
         [0, 1, 2, 3, 1, 2, 4, 5, 6, 1, 2, 4]),
        # D.C. al Coda: "To Coda" at 2, D.C. at 4, the coda at 5
        ((7, set(), set(), {}, {"to_coda": {2}, "dc": {4}, "coda": {5}}), [0, 1, 2, 3, 4, 0, 1, 2, 5, 6]),
        # plain D.C.: back to the top and on to the end
        ((4, set(), set(), {}, {"dc": {1}}), [0, 1, 0, 1, 2, 3]),
        # "Fine" and "To Coda" mean nothing on the first time through
        ((5, set(), set(), {}, {"fine": {1}, "to_coda": {1}, "coda": {3}, "dc": {4}}), [0, 1, 2, 3, 4, 0, 1]),
    ]
    for (n, starts, ends, endings, jumps), want in cases:
        got = [b for b, _p in sung_order(n, starts, ends, endings, jumps)]
        if got != want:
            bad.append(f"sung_order {jumps}: {got}, expected {want}")
    return bad
USER_PDF = Path.home() / "Downloads" / "1227_Mary_Did_You_Kn.pdf"
#: A Musicnotes download printed through Ghostscript: every font renamed ("TT26o00"), a Sonata-style music
#: font (treble clef "G", notehead 0xCF), no printed time signature, whole-bar rests that read as half rests,
#: upright triplet 3s, "= c. 88", and the tenor's 8vb "8" in a font of its own.
GODREST_PDF = Path.home() / "Downloads" / "God-Rest-Ye-Merry-Gentlemen.pdf"
#: A GIA octavo from Finale (Silent Night, SSAATB): cover and notes on pages 1-2, three Maestro subsets with one
#: name, lyric extender lines stacked like a staff, a 6/4 bar, a "PREVIEW" watermark across the lyrics and a
#: piano reduction "for rehearsal only" to leave out.
SILENT_PDF = Path.home() / "Downloads" / "gia-ww1893.pdf"
SILENT_PARTS = ["Soprano 1", "Soprano 2", "Alto 1", "Alto 2", "Tenor", "Bass"]
#: A NoteWorthy Composer hymn (cipoo.net, PDFCreator): soprano and alto as chords on shared stems on the treble,
#: splitting into two stems for a few notes (and sharing one head for a unison), the bass alone below, verse 1
#: under the treble and verses 2-3 as a poem under the music. Read by hand from the page: 49 / 46 / 39 notes.
HYMN_PDF = Path.home() / "Downloads" / "SilentNightHolyNight.pdf"


def _read_each_pdf_once() -> None:
    """Every check below reads the same PDFs again (notes, then the sung order, then the bar count): read
    each one once per run. The read is not changed by being looked at (expand_repeats makes a new one)."""
    from core.vecscore import score as S

    if getattr(S.read_pdf, "_cached", False):
        return
    original, memo = S.read_pdf, {}

    def read_pdf(path, log=print):
        key = str(Path(path).resolve())
        if key not in memo:
            memo[key] = original(path, log=log)
        return copy.deepcopy(memo[key])

    read_pdf._cached = True
    S.read_pdf = read_pdf


def main() -> int:
    faulthandler.dump_traceback_later(300, exit=True)
    _read_each_pdf_once()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    failures: list[str] = []
    n = 0
    for case in sorted(score_reader.CORPUS.iterdir()):
        if not (case / "truth.json").exists():
            continue
        # Each engraving also re-saved by Ghostscript ("*.redistilled.pdf"), as a "print to PDF" driver or a
        # download site does: fonts renamed and subset, every text call merged into one run per line, ligature
        # codes mangled. It must read exactly as the original does.
        for eng in ("musescore", "lilypond", "musescore.redistilled", "lilypond.redistilled"):
            if not (case / f"{eng}.pdf").exists():
                continue
            n += 1
            r = score_reader.score_case(case, eng)
            tag = f"{case.name}/{eng}"
            if r["measures_read"] != r["measures_truth"]:
                failures.append(f"{tag}: {r['measures_read']} bars, expected {r['measures_truth']}")
            if len(r["per_part"]) != r["parts_truth"]:
                failures.append(f"{tag}: {len(r['per_part'])} parts, expected {r['parts_truth']}")
            for p in r["per_part"]:
                if p["f1"] < 0.9999:
                    failures.append(f"{tag} {p['name']}: notes {p['f1']:.2%}")
                if p["dur"] < 0.9999:
                    failures.append(f"{tag} {p['name']}: durations {p['dur']:.2%}")
                if p.get("verses") is not None and p["verses"] < 0.9999:
                    failures.append(f"{tag} {p['name']}: later verses {p['verses']:.2%}")
                if p["lyric"] is not None:
                    base = eng.split(".")[0]
                    floor = LYRIC_FLOOR.get((base, case.name), 1.0 if base == "musescore" else 0.99)
                    if p["lyric"] < floor - 1e-9:
                        failures.append(f"{tag} {p['name']}: lyrics {p['lyric']:.2%} (< {floor:.0%})")
            sung = score_reader.score_sung(case, eng)
            if sung is not None:
                if not sung["order_ok"] or sung["notes"] < 0.9999 or sung["words"] < 0.9999:
                    failures.append(f"{tag} as sung: order {sung['order']}, notes {sung['notes']:.2%}, "
                                    f"words {sung['words']:.2%}")
            from core.vecscore.score import expand_repeats, read_pdf
            bars = expand_repeats(read_pdf(str(case / f"{eng}.pdf"), log=lambda *a: None)).measures
            want = SUNG_BARS.get(case.name, r["measures_truth"])
            if bars != want:
                failures.append(f"{tag}: {bars} bars as sung, expected {want}")
    print(f"{n} engraved scores checked")
    failures += _jump_rules()
    if USER_PDF.exists():
        from core.vecscore.score import read_pdf

        r = read_pdf(str(USER_PDF), log=lambda *a: None)
        names = [p["name"] for p in r.parts]
        from core.vecscore.score import expand_repeats

        print(f"user score: {r.measures} bars ({expand_repeats(r).measures} as sung), parts {names}, "
              f"{len(r.issues)} issue(s)")
        if r.measures != 86 or len(r.parts) != 5 or len(r.issues) > 1:
            failures.append(f"user score: {r.measures} bars / {len(r.parts)} parts / issues {r.issues[:3]}")
    if GODREST_PDF.exists():
        from core.vecscore.score import read_pdf

        r = read_pdf(str(GODREST_PDF), log=lambda *a: None)
        names = [p["name"] for p in r.parts]
        tenor = next((p for p in r.parts if p["name"] == "Tenor"), None)
        low = min(n[2] for n in tenor["notes"]) if tenor else 0
        print(f"God Rest Ye: {r.measures} bars, {r.time_sig}, {r.tempo_bpm:g} bpm, parts {names}, "
              f"{len(r.issues)} issue(s), tenor from {low}")
        if (r.measures, r.time_sig, r.tempo_bpm, len(r.parts), len(r.issues), low) != (75, (4, 4), 88.0, 5, 0, 47):
            failures.append("God Rest Ye read differently")
    if SILENT_PDF.exists():
        from core.vecscore.score import read_pdf

        r = read_pdf(str(SILENT_PDF), log=lambda *a: None)
        names = [p["name"] for p in r.parts]
        bad = [i for i in r.issues if not i.startswith("left out the accompaniment")]
        print(f"Silent Night: {r.measures} bars, {r.time_sig}, key {r.key_fifths}, {r.tempo_bpm:g} bpm, "
              f"parts {names}, {len(bad)} issue(s)")
        if (r.measures, r.time_sig, r.key_fifths, r.tempo_bpm, names, len(bad)) !=                 (96, (3, 4), -5, 92.0, SILENT_PARTS, 0):
            failures.append("Silent Night read differently")
    if HYMN_PDF.exists():
        from core.vecscore.score import read_pdf

        r = read_pdf(str(HYMN_PDF), log=lambda *a: None)
        got = [(p["name"], len(p["notes"]), sum(bool(n[3]) for n in p["notes"])) for p in r.parts]
        bad = [i for i in r.issues if not i.startswith("verses 2-3")]
        print(f"Silent Night hymn: {r.measures} bars, {r.time_sig}, parts {got}, {len(bad)} issue(s)")
        counts = [(n, c) for n, c, _w in got]
        if (r.measures, r.time_sig, len(bad), len(r.issues)) != (12, (6, 8), 0, 1) or \
                counts != [("Soprano", 49), ("Alto", 46), ("Bass", 39)] or any(w < 30 for *_x, w in got):
            failures.append("Silent Night hymn read differently")
    for f in failures:
        print("FAIL", f)
    print("OK" if not failures else f"{len(failures)} failure(s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
