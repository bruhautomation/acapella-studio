"""Ben's Dec 17 asks: the take card's big Keep / Discard / Go again, Transpose listed high to low, the
co-writer's Play hearing every part, and the Pitch editor's zoom (the notes sung, at least an octave,
following the timeline's zoom)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from tests.test_note_tools import editor, qt_app  # noqa: E402,F401


# -- the take card -------------------------------------------------------------------
def test_the_take_card_has_three_big_choices_and_keep_closes_it(qt_app):  # noqa: F811
    from PySide6.QtWidgets import QWidget

    from acapella.ui.take_toast import TakeToast

    host = QWidget()
    host.resize(1400, 900)
    toast = TakeToast(host)
    host.show()
    kept, dropped, again = [], [], []
    toast.keepRequested.connect(lambda: kept.append(1))
    toast.discardRequested.connect(lambda: dropped.append(1))
    toast.againRequested.connect(lambda: again.append(1))
    toast.show_take("Alto Take 3 kept")
    qt_app.processEvents()
    assert toast.isVisible()
    for button in (toast.keep, toast.discard, toast.again):
        assert button.isVisibleTo(toast) and button.sizeHint().height() >= 40, button.text()
    assert "Go again" in toast.again.text() and "Keep" in toast.keep.text()
    toast.keep.click()
    assert kept == [1] and not toast.isVisible()
    toast.show_take("Alto Take 4 kept")
    toast.again.click()
    assert again == [1] and not toast.isVisible()
    toast.show_take("Alto Take 5 kept")
    toast.discard.click()
    assert dropped == [1]


# -- transpose -----------------------------------------------------------------------
def test_transpose_lists_higher_moves_above_lower_ones(qt_app, tmp_path):  # noqa: F811
    from acapella.ui.notes import NoteEditor
    from tests.test_clip_edit import make

    notes = NoteEditor(make(tmp_path))
    order = [a for a in notes.transpose_button.menu().actions() if not a.isSeparator()]
    keys = {v: k for k, v in notes.transpose_actions.items()}
    assert [keys[a] for a in order] == ["+12", "+1", "−1", "−12"]
    assert "▲" in notes.transpose_button.text() and "▼" in notes.transpose_button.text()


def test_the_pitch_editor_has_transpose_buttons_high_to_low(editor):  # noqa: F811
    steps = list(editor.transpose_buttons)
    assert steps == [12, 1, -1, -12]
    editor._select(editor.clip_id, [], "")
    editor.transpose_buttons[1].click()                   # nothing selected: every note moves
    edits = editor.clip.note_edits
    assert edits and all(e.pitch == 1.0 for e in edits.values())


# -- the pitch editor's zoom ---------------------------------------------------------
def test_the_pitch_editor_frames_the_notes_sung_and_never_less_than_an_octave(editor):  # noqa: F811
    editor._framed = False
    editor._redraw()
    (_x0, _x1), (y0, y1) = editor.plot.plotItem.vb.viewRange()
    lo = min(n.midi for n in editor.analysis.notes)
    hi = max(n.midi for n in editor.analysis.notes)
    assert y0 <= lo and y1 >= hi, "every note sung is on screen"
    assert y1 - y0 >= 12.0 - 1e-6, "at least an octave"
    assert y1 - y0 <= max(12.0, hi - lo + 4.0) + 0.5, "framed on the notes, not the whole curve"


def test_zooming_the_timeline_zooms_the_pitch_editor_in_time(editor):  # noqa: F811
    editor.show()
    editor._redraw()
    box = editor.plot.plotItem.vb
    tm = editor.studio.project.score.tempo_map
    beat = editor.clip.start_beat
    seconds_per_beat = tm.beat_to_time(beat + 1) - tm.beat_to_time(beat)
    for px_per_beat in (200.0, 400.0):
        editor.follow_timeline_zoom(px_per_beat)
        (x0, x1), _y = box.viewRange()
        want = box.width() / (px_per_beat / seconds_per_beat)
        assert np.isclose(x1 - x0, want, rtol=0.05), (px_per_beat, x1 - x0, want)


# -- the co-writer hears everything --------------------------------------------------
def test_cowriter_play_hears_the_written_parts_without_a_rendered_mix(qt_app, tmp_path):  # noqa: F811
    """The real-time engine keeps no mix in Python: Play used to sound the new idea alone."""
    from acapella.ui.notes import NoteEditor
    from tests.test_cowriter import _song, _with_cowriter

    studio = _song(tmp_path)
    soprano = next(p for p in studio.project.score.parts if p.notes and p.role.value != "bass")
    notes = NoteEditor(studio)
    notes.show_track(next(t.id for t in studio.project.tracks if t.part_id == soprano.id))
    notes.canvas.selected = {n.id for n in soprano.notes[:6]}
    panel = _with_cowriter(studio, notes)
    notes.open_cowriter("harmonize")
    s = panel.current()
    assert s is not None
    studio.engine.realtime = True                         # as the real-time engine: no studio.engine._mix
    panel._audio_cache.clear()
    sr = int(studio.renderer.sample_rate)
    song = panel._song_audio(s, sr)
    assert song is not None and float(np.max(np.abs(song))) > 0.05, "the other parts sound"
    together, _ = panel._audio_for(s)
    panel.solo.setChecked(True)
    alone, _ = panel._audio_for(s)
    assert not np.allclose(together[:len(alone)], alone[:len(together)]), "Play is not the idea alone"
    panel.discard()
