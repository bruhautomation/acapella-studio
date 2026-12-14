"""Lyrics in the Notes editor: shown on the notes, fixed by double-click, typed a line at a time."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui.notes import lyrics_text, parse_lyric_tokens  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402


def _studio(tmp_path):
    QApplication.instance() or QApplication(["test"])
    s = Studio(Session.new("Lyrics"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    return s


def test_tokens_one_per_note():
    # a syllable that continues its word keeps its hyphen, so the singer can rebuild the word
    assert parse_lyric_tokens("Ma-ry did _ you\nknow") == ["Ma-", "ry", "did", "", "you", "know"]
    assert parse_lyric_tokens("gen-tle-men") == ["gen-", "tle-", "men"]
    assert parse_lyric_tokens("  dum-  -ba  ") == ["dum-", "ba"]


def test_text_round_trips_and_breaks_lines_at_rests(tmp_path):
    s = _studio(tmp_path)
    part = s.project.score.parts[0]
    notes = sorted(part.notes, key=lambda n: n.start_beat)
    s.set_score_lyrics(part.id, {n.id: t for n, t in zip(notes, ["Ma", "ry", "", "did"])})
    text = lyrics_text(sorted(part.notes, key=lambda n: n.start_beat))
    tokens = parse_lyric_tokens(text)
    assert tokens[:4] == ["Ma", "ry", "", "did"]
    assert len(tokens) == len(part.notes)


def test_setting_lyrics_is_one_undo_step(tmp_path):
    s = _studio(tmp_path)
    part = s.project.score.parts[0]
    notes = sorted(part.notes, key=lambda n: n.start_beat)
    assert s.set_score_lyrics(part.id, {notes[0].id: "Glo", notes[1].id: "ri"}) == 2
    assert [n.lyric for n in sorted(part.notes, key=lambda n: n.start_beat)[:2]] == ["Glo", "ri"]
    s.undo()
    part = s.project.score.parts[0]
    assert all(not n.lyric for n in part.notes)


def test_the_canvas_draws_lyrics_without_error(tmp_path):
    from acapella.ui.notes import NoteEditor

    s = _studio(tmp_path)
    part = s.project.score.parts[0]
    notes = sorted(part.notes, key=lambda n: n.start_beat)
    s.set_score_lyrics(part.id, {n.id: "Hal-le" for n in notes[:3]})
    ed = NoteEditor(s)
    ed.resize(900, 500)
    ed.show()
    img = ed.canvas.grab()
    assert not img.isNull()
    ed._lyrics_shown(False)
    assert ed.canvas.show_lyrics is False
    ed.canvas.grab()
