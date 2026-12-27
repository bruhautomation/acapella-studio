"""Import sheet music: MusicXML -> (ai engine, core/omr.py) -> parts.mid -> the ordinary score import.

Runs the real engine as a subprocess on a small hand-written MusicXML score (no optical recognition, so it
takes seconds); skipped when the ai/ engine is not installed. PDF reading is tested in ai/tests/test_omr.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.core.from_recording import run_sheet, sheet_problem  # noqa: E402
from acapella.core.model import PartRole  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402

pytestmark = pytest.mark.skipif(sheet_problem() is not None, reason="ai engine not installed")


def _note(step, octave, dur, typ, lyric="", alter=0, tie=""):
    alt = f"<alter>{alter}</alter>" if alter else ""
    ties = f'<tie type="{tie}"/>' if tie else ""
    lyr = f"<lyric><text>{lyric}</text></lyric>" if lyric else ""
    return (f"<note><pitch><step>{step}</step>{alt}<octave>{octave}</octave></pitch><duration>{dur}</duration>"
            f"{ties}<voice>1</voice><type>{typ}</type>{lyr}</note>")


def _part(pid, measures, clef=("G", 2)):
    out = [f'<part id="{pid}">']
    for i, notes in enumerate(measures, 1):
        attrs = ""
        if i == 1:
            attrs = ("<attributes><divisions>2</divisions><key><fifths>2</fifths></key><time><beats>4</beats>"
                     f"<beat-type>4</beat-type></time><clef><sign>{clef[0]}</sign><line>{clef[1]}</line></clef>"
                     "</attributes>")
        out.append(f'<measure number="{i}">{attrs}{"".join(notes)}</measure>')
    out.append("</part>")
    return "".join(out)


def _score(tmp: Path) -> Path:
    sop = [[_note("F", 4, 2, "quarter", "Ma", 1), _note("E", 4, 2, "quarter", "ry"),
            _note("D", 4, 4, "half", "did")],
           [_note("A", 4, 8, "whole", "you", tie="start")],
           [_note("A", 4, 4, "half", tie="stop"), _note("B", 4, 4, "half", "know")]]
    bass = [[_note("D", 3, 8, "whole", "Oo")], [_note("A", 2, 8, "whole")], [_note("D", 3, 8, "whole")]]
    xml = ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1"><part-list>'
           '<score-part id="P1"><part-name>Soprano</part-name></score-part>'
           '<score-part id="P2"><part-name>Bass</part-name></score-part></part-list>'
           + _part("P1", sop) + _part("P2", bass, ("F", 4)) + "</score-partwise>")
    f = tmp / "test score.musicxml"
    f.write_text(xml, encoding="utf-8")
    return f


def test_musicxml_becomes_parts_with_notes_ties_and_lyrics(tmp_path):
    run = run_sheet(_score(tmp_path), tmp_path / "out")
    assert run.result["method"] == "musicxml"
    studio = Studio(Session.new("Sheet"))
    studio.import_midi(run.out_dir / run.result["midi"], apply_presets=True)
    parts = {p.name: p for p in studio.project.score.parts}
    assert set(parts) == {"Soprano", "Bass"}
    assert parts["Bass"].role == PartRole.BASS
    sop = parts["Soprano"]
    assert [n.pitch for n in sop.notes] == [66, 64, 62, 69, 71]  # F#4 E4 D4 A4(tied) B4, key of D
    tied = sop.notes[3]
    assert abs((tied.end_beat - tied.start_beat) - 6.0) < 1e-6, "a whole note tied to a half is one 6-beat note"
    assert [n.lyric for n in sop.notes if n.lyric] == ["Ma", "ry", "did", "you", "know"]
    assert studio.project.score.key_root == 2  # D


def test_a_pdf_is_read_by_the_app_itself_without_the_ai_engine(tmp_path, monkeypatch):
    """tests/data/sheet.pdf (engraved by LilyPond from sheet.ly): two parts, read from the drawing."""
    from acapella.core import from_recording as FR

    monkeypatch.setattr(FR, "AI_DIR", tmp_path / "no engine here")
    assert FR.builtin_reader()
    run = run_sheet(Path(__file__).parent / "data" / "sheet.pdf", tmp_path / "out")
    assert run.result["method"] == "vector"
    assert [(p["name"], p["notes"]) for p in run.result["parts"]] == [("Soprano", 7), ("Bass", 4)]


def test_an_unknown_file_type_is_refused_clearly(tmp_path):
    from acapella.core.from_recording import EngineError

    bad = tmp_path / "notes.txt"
    bad.write_text("not music")
    with pytest.raises(EngineError, match="Unsupported file type"):
        run_sheet(bad, tmp_path / "out")


CORPUS = Path(__file__).resolve().parents[1] / "ai" / "testdata" / "pdfcorpus"


@pytest.mark.skipif(not (CORPUS / "12_five_part_lyrics" / "musescore.pdf").exists(), reason="no PDF corpus")
def test_an_engraved_pdf_is_read_exactly_from_its_vector_music(tmp_path):
    """A PDF exported from notation software is read from its drawing (no image recognition): five named
    parts, every note, and the lyrics on their notes -- in seconds."""
    import json

    run = run_sheet(CORPUS / "12_five_part_lyrics" / "musescore.pdf", tmp_path / "out")
    assert run.result["method"] == "vector"
    studio = Studio(Session.new("Sheet"))
    studio.import_midi(run.out_dir / run.result["midi"], apply_presets=True)
    truth = json.loads((CORPUS / "12_five_part_lyrics" / "truth.json").read_text(encoding="utf-8"))
    parts = studio.project.score.parts
    assert [p.name for p in parts] == truth["part_names"]
    for part, t in zip(parts, truth["parts"]):
        assert [n.pitch for n in part.notes] == [n[2] for n in t["notes"]], part.name
        got = [n.lyric for n in part.notes]
        # a syllable that continues its word carries a trailing hyphen ("joy-" "ful"), so the AI singer can
        # rebuild the word: expected wherever the score marks the syllable as beginning or inside a word
        want = [n[3] + ("-" if n[3] and syl in ("begin", "middle") else "")
                for n, syl in zip(t["notes"], t.get("syllabic") or [""] * len(t["notes"]))]
        assert got == want, part.name


@pytest.mark.skipif(not (CORPUS / "15_repeats_endings_verses").is_dir(), reason="no PDF corpus")
@pytest.mark.parametrize("engraver", ["musescore", "lilypond"])
def test_repeats_come_in_written_out_as_sung_with_each_verse_on_its_pass(tmp_path, engraver):
    """Bars 1 |: 2 3 [1. 4 :| [2. 5 6 7 8, two verses inside the repeat: the song arrives as it is sung --
    1 2 3 4 2 3 5 6 7 8, ten bars of 4/4 -- with verse 1's words the first time and verse 2's on the repeat."""
    case = CORPUS / "15_repeats_endings_verses"
    run = run_sheet(case / f"{engraver}.pdf", tmp_path / "out")
    assert run.result["method"] == "vector"
    assert (run.result["printed_measures"], run.result["measures"]) == (8, 10)
    assert any("Repeats written out" in w for w in run.result["warnings"])
    studio = Studio(Session.new("Sheet"))
    studio.import_midi(run.out_dir / run.result["midi"], apply_presets=True)
    melody = next(p for p in studio.project.score.parts if p.name == "Melody")
    assert max(n.end_beat for n in melody.notes) == pytest.approx(40.0)
    words = " ".join(n.lyric for n in sorted(melody.notes, key=lambda n: n.start_beat) if n.lyric)
    # "a-" "ring": the hyphen keeps the word together for the singer (LilyPond may leave it out when the two
    # syllables sit very close, so either is accepted here)
    assert words.replace("- ", " ").startswith(
        "Come and sing now Hear the bells a ring out See the stars a bove shine so bright")


@pytest.mark.parametrize("case_name, printed, sung, words, label", [
    # segno at bar 2, To Coda at 4, D.S. al Coda at 6, coda at 7: 1-6, back to 2-4, on to 7-8
    ("25_ds_al_coda", 8, 11, "Sing a song now of the morn ing light shine on bright and clear now "
                             "of the morn ing light shine on al ways home", "D.S. and To Coda"),
    # Fine at 4, D.C. al Fine at 6: 1-6, back to 1-4
    ("26_dc_al_fine", 6, 10, "Sing a song now of the morn ing light shine on bright and clear now "
                             "Sing a song now of the morn ing light shine on", "D.C. and Fine"),
])
@pytest.mark.parametrize("engraver", ["musescore", "lilypond"])
def test_ds_dc_coda_and_fine_are_followed_as_sung(tmp_path, engraver, case_name, printed, sung, words, label):
    if not (CORPUS / case_name / f"{engraver}.pdf").exists():
        pytest.skip("no PDF corpus")
    run = run_sheet(CORPUS / case_name / f"{engraver}.pdf", tmp_path / "out")
    assert (run.result["printed_measures"], run.result["measures"]) == (printed, sung)
    assert any(w.startswith(f"{label} written out as sung") for w in run.result["warnings"]), run.result["warnings"]
    studio = Studio(Session.new("Sheet"))
    studio.import_midi(run.out_dir / run.result["midi"], apply_presets=True)
    melody = next(p for p in studio.project.score.parts if p.name == "Melody")
    assert max(n.end_beat for n in melody.notes) == pytest.approx(4.0 * sung)
    got = " ".join(n.lyric for n in sorted(melody.notes, key=lambda n: n.start_beat) if n.lyric)
    assert got.replace("- ", " ").replace("-", "") == words


@pytest.mark.slow
def test_the_pdf_reader_holds_on_the_whole_engraved_corpus():
    """Opt-in (`pytest -m slow`, about 2 minutes). 30 engraved PDFs (MuseScore + LilyPond) against their source scores: bars, parts, every note,
    duration, lyric and verse, and the repeats written out as sung (ai/tests/test_vecscore.py; ~15 s)."""
    import subprocess

    from acapella.core.from_recording import AI_DIR, engine_python

    script = AI_DIR / "tests" / "test_vecscore.py"
    if not script.exists() or not CORPUS.exists():
        pytest.skip("no PDF corpus")
    out = subprocess.run([str(engine_python()), str(script)], cwd=str(AI_DIR), capture_output=True, text=True,
                         timeout=170, encoding="utf-8", errors="replace")
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]
