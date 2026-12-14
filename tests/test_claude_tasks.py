"""Claude's one-shot jobs: checking a transcription against its sheet music, and the sounds of every sung
syllable. Run through a stand-in for Claude Code (no network, no sign-in)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.core.model import Note, PartRole
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    s = Studio(Session.new("Check"))
    s.add_track("Soprano", PartRole.SOPRANO)
    s.session.begin("notes")
    part = s.project.score.parts[0]
    part.name = "Soprano"
    for i, (pitch, lyric) in enumerate([(61, "Ma-"), (63, "ry"), (64, "did"), (66, "you"), (68, "know")]):
        part.notes.append(Note(pitch=pitch, start_beat=float(i), end_beat=float(i) + 1.0, lyric=lyric))
    s.session.commit("score")
    yield s
    s.engine.close()


@pytest.fixture()
def fake_cc(monkeypatch, tmp_path):
    """Claude Code replaced by tests/fake_claude_code.py; its answer is set per test."""
    from acapella.core import claude_code as CC

    cmd = [sys.executable, str(Path(__file__).with_name("fake_claude_code.py"))]
    monkeypatch.setattr(CC, "find", lambda refresh=False: {"cmd": cmd, "version": "9.9.9", "status": {}})
    record = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CC_RECORD", str(record))
    return lambda answer: monkeypatch.setenv("FAKE_CC_ANSWER", json.dumps(answer)), record


def test_the_song_is_described_bar_by_bar_as_claude_reads_it(studio):
    from acapella.core.claude_tasks import song_as_text

    text = song_as_text(studio.project)
    assert "## Soprano" in text and 'bar 1: 1 C#4 quarter "Ma-"' in text and 'D#4 quarter "ry"' in text


def test_claude_reads_the_pdf_itself_and_its_corrections_are_one_undo_step(studio, fake_cc, tmp_path):
    from acapella.core import claude_tasks as CT

    answer, record = fake_cc
    answer({"summary": "One wrong note and one lyric.", "differences": [
        {"part": "Soprano", "bar": 1, "beat": 2, "kind": "pitch", "found": "D#4", "should_be": "E4",
         "fix_pitch": "E4", "confidence": "high"},
        {"part": "Soprano", "bar": 1, "beat": 4, "kind": "lyric", "found": "you", "should_be": "ye",
         "fix_lyric": "ye", "confidence": "high"},
        {"part": "Soprano", "bar": 1, "beat": 1, "kind": "rhythm", "found": "quarter", "should_be": "8th"}]})
    pdf = tmp_path / "song.pdf"
    pdf.write_bytes(b"%PDF-1.4 stand-in")
    data = CT.audit_transcription(studio.project, pdf, studio.prefs)
    assert len(data["differences"]) == 3
    call = json.loads(record.read_text(encoding="utf-8").splitlines()[-1])
    args = call["args"]
    # the PDF travels inside the message (one turn), with no tools enabled at all
    assert call["kinds"] == ["document", "text"] and args[args.index("--tools") + 1] == ""
    assert "transcription" in call["prompt"] and not call["api_key_present"]
    fixable = [d for d in data["differences"] if CT.fixable(studio.project, d)]
    assert [d["kind"] for d in fixable] == ["pitch", "lyric"]          # a rhythm fix is left to the singer
    assert CT.apply_fixes(studio, fixable) == 2
    notes = studio.project.score.parts[0].notes
    assert notes[1].pitch == 64 and notes[3].lyric == "ye"
    studio.undo()
    notes = studio.project.score.parts[0].notes
    assert notes[1].pitch == 63 and notes[3].lyric == "you"


def test_claude_gives_the_sounds_of_each_syllable_and_bad_ones_are_dropped(studio, fake_cc):
    from acapella.core import claude_tasks as CT

    answer, record = fake_cc
    answer({"phonemes": {"0": "M EH1", "1": "R IY0", "2": "D IH1 D", "3": "Q UW1"}})
    got = CT.lyric_phonemes([{"name": "Soprano", "syllables": ["Ma-", "ry", "did", "you", "know"]}], studio.prefs)
    assert got == {"Soprano": {0: "M EH1", 1: "R IY0", 2: "D IH1 D"}}     # "Q" is not a phoneme: dropped
    call = json.loads(record.read_text(encoding="utf-8").splitlines()[-1])
    assert call["kinds"] == ["text"] and call["args"][call["args"].index("--tools") + 1] == ""
    assert "0:Ma-" in call["prompt"] and "EH1" in call["prompt"]
    assert "do not write the words" in call["prompt"]       # the answer must not reproduce the lyrics


def test_exact_sounds_reach_the_singers_job(studio):
    from acapella.core import ai_voice as AV

    part = studio.project.score.parts[0]
    job = AV.make_job(studio, "v", [{"part_id": part.id, "words": "lyrics", "octave": 0,
                                     "phonemes": {0: "M EH1", 1: "R IY0"}}], 12)
    notes = job["parts"][0]["notes"]
    assert notes[0][3:] == ["Ma-", "M EH1"] and notes[1][3:] == ["ry", "R IY0"] and len(notes[2]) == 4
