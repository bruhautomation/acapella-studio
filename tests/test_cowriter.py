"""The piano-roll co-writer: chord reading, pitch names (compose/cowriter.py) and the co-writer panel."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.compose import cowriter as cw  # noqa: E402
from acapella.compose import harmony  # noqa: E402
from acapella.core.model import Note  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


def _song(tmp_path):
    studio = make(tmp_path)
    studio.project.settings.song_brief = "A warm gospel ballad"
    return studio


def _bass(studio):
    return next(p for p in studio.project.score.parts if p.role.value == "bass")


# ----------------------------------------------------------------------------
# Harmony reading
# ----------------------------------------------------------------------------
def test_chords_are_named_from_the_parts():
    weights = [0.0] * 12
    for pc in (0, 4, 7):
        weights[pc] = 1.0
    assert harmony.name_chord(weights, 0)[0] == "C"
    weights = [0.0] * 12
    for pc in (9, 0, 4, 7):                       # A C E G
        weights[pc] = 1.0
    assert harmony.name_chord(weights, 9)[0] == "Am7"
    assert harmony.name_chord(weights, 0)[0] in ("Am7/C", "C6")
    assert harmony.name_chord([0.0] * 12, -1)[0] == "-"


def test_pitch_names_read_both_ways():
    assert cw.pitch_from_name("C4") == 60 and cw.pitch_from_name("F#3") == 54
    assert cw.pitch_from_name("Bb2") == 46 and cw.pitch_from_name("x") is None
    assert cw.name_of(61, flats=True) == "Db4"


# ----------------------------------------------------------------------------
# Writing it in: one undo step
# ----------------------------------------------------------------------------
def test_keep_replaces_the_bars_in_one_undo_step(tmp_path):
    studio = _song(tmp_path)
    bass = _bass(studio)
    before = [(n.start_beat, n.pitch) for n in bass.notes]
    made = studio.replace_score_span(bass.id, 0.0, 4.0, [(0.0, 2.0, 43, 90), (2.0, 4.0, 45, 80)])
    bass = _bass(studio)
    assert [(n.start_beat, n.pitch) for n in bass.notes if n.start_beat < 4.0] == [(0.0, 43), (2.0, 45)]
    assert [n.velocity for n in made] == [90, 80]
    assert studio.session.undo()
    assert [(n.start_beat, n.pitch) for n in _bass(studio).notes] == before


def test_the_panel_shows_three_ghost_ideas_previews_and_keeps_where_it_says(tmp_path):
    """The co-writer panel (engine-written ideas; no Claude): three cards, ghost notes only until Accept, Play
    hands the engine audio at once, and Accept writes exactly where the line says, in one undo step."""
    from PySide6.QtWidgets import QApplication

    from acapella.ui.notes import NoteEditor

    app = QApplication.instance() or QApplication(["test"])
    studio = _song(tmp_path)
    soprano = next(p for p in studio.project.score.parts if p.notes and p.role.value != "bass")
    editor = NoteEditor(studio)
    editor.show_track(next(t.id for t in studio.project.tracks if t.part_id == soprano.id))
    editor.canvas.selected = {n.id for n in soprano.notes[:6]}
    _with_cowriter(studio, editor)
    editor.open_cowriter("harmonize")
    panel = editor.cowriter
    app.processEvents()
    assert len(panel.suggestions) == 3 and len({s.label for s in panel.suggestions}) == 3
    assert not any(c.isHidden() for c in panel.cards)
    assert editor.canvas.ghost and editor.canvas.ghost[0][4]          # labelled ghost lanes, nothing written
    depth = len(studio.session._undo)
    tracks = len(studio.project.tracks)
    panel.step(1)
    assert panel.chosen == 1
    sounded = []
    studio.engine.preview = lambda audio: sounded.append(len(audio))
    t0 = time.perf_counter()
    panel.play()
    assert sounded and (time.perf_counter() - t0) < 0.1               # preview starts in under 100 ms
    panel.discard()
    assert not editor.canvas.ghost and len(studio.session._undo) == depth
    # a bass line, replacing the bars on the song's own Bass
    editor.canvas.selected = {n.id for n in soprano.notes[:6]}
    panel.run("bass")
    panel.set_destination("replace")
    assert panel.destination_text.text().startswith("→ replaces") and "Bass" in panel.destination_text.text()
    s = panel.current()
    panel.accept()
    bass_now = sorted((round(n.start_beat, 3), n.pitch) for n in _bass(studio).notes
                      if s.start - 1e-6 <= n.start_beat < s.end - 1e-6)
    assert bass_now == sorted((round(a, 3), p) for a, _b, p, *_x in s.lanes[0].notes)
    assert len(studio.project.tracks) == tracks and len(studio.session._undo) == depth + 1
    assert studio.undo() and len(studio.session._undo) == depth
    panel.discard()


def _with_cowriter(studio, editor):
    """A Notes editor outside the window, given its own Co-writer panel (the window's is in its right panel)."""
    from acapella.ui.cowriter_panel import CowriterPanel

    panel = CowriterPanel(studio, editor)
    editor.connect_cowriter(panel)
    editor.attach_cowriter(lambda intent=None: panel.run(intent) if intent else panel.refresh())
    return panel
