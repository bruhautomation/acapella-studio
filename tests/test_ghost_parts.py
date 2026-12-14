"""The other parts, visible while you tune one.

For a stacked arrangement the question is rarely "is this note in tune" but "is
it in tune against the others". These cover the other parts' sung notes drawn
behind the one being edited, lined up through song time -- and editing them from
here, because when two parts clash it is usually the other one that is wrong.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.dsp import correct as co  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.pitch_editor import PitchEditor  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def sung(midi: float, seconds: float = 1.0) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


class FakeEvent:
    """Just enough of a mouse event for the editor's own press handler."""

    def __init__(self, button) -> None:
        self._button = button

    def button(self):
        return self._button

    def position(self):
        return QPointF(0.0, 0.0)        # the pixel mapping is stubbed out below


def press(editor, x: float, y: float, button=Qt.MouseButton.LeftButton) -> None:
    """Press at a point in the plot's own units: seconds and semitones.

    The pixel mapping is replaced rather than reproduced. Working out where a
    data point lands in an offscreen, never-laid-out viewport is its own
    guessing game, and it is not what these tests are about.
    """
    editor._view_point = lambda _pos, at=QPointF(x, y): at
    editor._on_press(FakeEvent(button))


def compute(editor, studio, clip) -> None:
    """Draw ``clip``, with every other part's analysis already in hand.

    The editor no longer runs another part's pitch pass on the GUI thread --
    it gathers the ghosts from what is cached and hands the misses to a
    worker -- so a test that wants the ghosts drawn straight away warms them
    first, the way a real session does when the parts have been played.
    """
    for other in studio.project.clips:
        studio.renderer.analyse(other)
    editor._compute(studio.renderer.analyse(clip))


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def stacked(qt_app, tmp_path):
    """Soprano and alto, singing at the same moment."""
    studio = make(tmp_path)
    _s_take, soprano = add_audio(studio, sung(72, 1.2), track_index=0)
    _a_take, alto = add_audio(studio, sung(64, 1.2), track_index=1)

    widget = PitchEditor(studio)

    widget.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    widget.resize(900, 480)
    widget.clip_id = soprano.id
    compute(widget, studio, soprano)
    qt_app.processEvents()
    assert widget.analysis is not None and widget.analysis.notes
    yield widget, studio, soprano, alto
    studio.engine.close()


# --------------------------------------------------------------------------
# Gathering
# --------------------------------------------------------------------------
def test_the_other_part_shows_up(stacked):
    editor, _studio, _soprano, _alto = stacked
    assert editor.ghosts, "the alto is singing here and should be visible"
    pitches = [ghost.midi for ghost in editor.ghosts]
    assert any(abs(p - 64.0) < 1.5 for p in pitches)


def test_the_edited_part_is_not_its_own_ghost(stacked):
    editor, studio, soprano, _alto = stacked
    name = studio.project.track_by_id(soprano.track_id).name
    assert all(ghost.name != name for ghost in editor.ghosts)


def test_ghosts_are_lined_up_through_song_time(stacked):
    """Both clips start together, so the ghost starts where this note does."""
    editor, _studio, _soprano, _alto = stacked
    mine = min(n.start for n in editor.analysis.notes)
    theirs = min(ghost.start for ghost in editor.ghosts)
    assert theirs == pytest.approx(mine, abs=0.15)


def test_a_part_singing_elsewhere_is_not_drawn(qt_app, tmp_path):
    studio = make(tmp_path)
    _t, soprano = add_audio(studio, sung(72, 1.0), track_index=0)
    add_audio(studio, sung(64, 1.0), track_index=1, start_beat=40.0)

    editor = PitchEditor(studio)

    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.clip_id = soprano.id
    compute(editor, studio, soprano)
    assert editor.ghosts == [], "nothing overlaps, so there is no context"
    studio.engine.close()


def test_a_muted_part_is_not_drawn(stacked):
    editor, studio, soprano, alto = stacked
    alto.mute = True
    compute(editor, studio, soprano)
    assert editor.ghosts == []


def test_the_toggle_turns_the_context_off(stacked):
    editor, studio, soprano, _alto = stacked
    editor.others.setChecked(False)
    compute(editor, studio, soprano)
    assert editor.ghosts == []


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def test_ghosts_are_drawn_behind_the_notes(stacked):
    editor, _studio, _soprano, _alto = stacked
    assert editor._ghost_items
    assert all(item.zValue() < 0 for item in editor._ghost_items)


def test_a_ghost_is_hit_testable(stacked):
    """It is a real note on a real clip, not decoration."""
    editor, _studio, _soprano, alto = stacked
    ghost = editor.ghosts[0]
    found = editor._note_at(QPointF((ghost.start + ghost.end) / 2.0, ghost.midi))
    assert found == (alto.id, ghost.key)


def test_a_click_clear_of_every_ghost_finds_nothing(stacked):
    editor, _studio, _soprano, _alto = stacked
    ghost = editor.ghosts[0]
    assert editor._note_at(QPointF(ghost.start, ghost.midi - 9.0)) == ("", "")


def test_redrawing_does_not_pile_ghosts_up(stacked):
    editor, _studio, _soprano, _alto = stacked
    first = len(editor._ghost_items)
    editor._redraw()
    editor._redraw()
    assert len(editor._ghost_items) == first, "old ghosts must be cleared"


def test_the_editor_still_works_with_no_other_parts(qt_app, tmp_path):
    studio = make(tmp_path)
    _take, only = add_audio(studio, sung(60, 1.0), track_index=0)
    editor = PitchEditor(studio)
    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.clip_id = only.id
    compute(editor, studio, only)
    assert editor.ghosts == []
    assert editor._note_items, "its own notes are still drawn"
    studio.engine.close()


# --------------------------------------------------------------------------
# Editing another part without leaving this one
# --------------------------------------------------------------------------
def test_clicking_a_ghost_selects_that_parts_note(stacked):
    editor, _studio, _soprano, alto = stacked
    editor.listen.setChecked(False)
    ghost = editor.ghosts[0]
    press(editor, (ghost.start + ghost.end) / 2.0, ghost.midi)
    assert editor.selected_key == ghost.key
    assert editor.selected_clip_id == alto.id, "the edit must go to the alto"


def test_this_parts_own_note_wins_an_overlap(qt_app, tmp_path):
    """Both parts on the same pitch: the click belongs to the part in front.

    A ghost is drawn thinner than a real note, so picking purely by area would
    quietly hand the click to the wrong part.
    """
    studio = make(tmp_path)
    _s, soprano = add_audio(studio, sung(67, 1.2), track_index=0)
    _a, _alto = add_audio(studio, sung(67, 1.2), track_index=1)
    editor = PitchEditor(studio)
    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.listen.setChecked(False)
    editor.clip_id = soprano.id
    compute(editor, studio, soprano)
    assert editor.ghosts, "the two parts have to overlap for this to mean anything"

    note = editor.analysis.notes[0]
    press(editor, (note.start + note.end) / 2.0, note.midi)
    assert editor.selected_clip_id == soprano.id
    studio.engine.close()


def test_editing_a_ghost_writes_on_the_other_part(stacked):
    editor, studio, soprano, alto = stacked
    ghost = editor.ghosts[0]
    editor._set_offset(ghost.clip_id, ghost.key, 2.0)

    assert studio.project.clip_by_id(alto.id).note_edits[ghost.key].pitch == 2.0
    assert studio.project.clip_by_id(soprano.id).note_edits == {}, \
        "the part being viewed must not collect another part's edits"


def test_editing_a_ghost_leaves_this_parts_curve_alone(stacked):
    editor, _studio, _soprano, _alto = stacked
    before = editor.correction.corrected_midi.copy()
    ghost = editor.ghosts[0]
    editor._set_offset(ghost.clip_id, ghost.key, 4.0)
    assert np.allclose(editor.correction.corrected_midi, before, equal_nan=True)


def test_the_arrow_keys_follow_a_ghost_selection(stacked):
    editor, studio, soprano, alto = stacked
    editor.listen.setChecked(False)
    ghost = editor.ghosts[0]
    press(editor, (ghost.start + ghost.end) / 2.0, ghost.midi)

    QTest.keyClick(editor, Qt.Key.Key_Up)
    assert studio.project.clip_by_id(alto.id).note_edits[ghost.key].pitch == 1.0
    assert studio.project.clip_by_id(soprano.id).note_edits == {}


def test_auditioning_a_ghost_sounds_that_part_in_its_own_time(stacked, monkeypatch):
    """The ghost's times are in *this* clip's frame; the alto wants its own."""
    editor, studio, _soprano, alto = stacked
    calls: list[tuple] = []
    monkeypatch.setattr(
        studio, "audition_clip_note",
        lambda clip_id, start, end, **kw: calls.append((clip_id, start, end)),
    )
    ghost = editor.ghosts[0]
    editor._last_audition = 0.0
    editor._audition_note(ghost.clip_id, ghost.key, 0)

    assert calls, "clicking another part's note should sound it"
    clip_id, start, end = calls[0]
    assert clip_id == alto.id
    assert start == pytest.approx(ghost.start - ghost.shift, abs=1e-6)
    assert end == pytest.approx(ghost.end - ghost.shift, abs=1e-6)


def test_the_macros_follow_a_ghost_selection(stacked, monkeypatch):
    """Another part's key aimed at this clip would match no note at all."""
    editor, studio, _soprano, alto = stacked
    editor.listen.setChecked(False)
    seen: list[tuple] = []
    monkeypatch.setattr(
        studio, "level_notes",
        lambda clip_id, **kw: seen.append((clip_id, kw.get("keys"))) or 0,
    )
    ghost = editor.ghosts[0]
    press(editor, (ghost.start + ghost.end) / 2.0, ghost.midi)
    editor._level_out()
    assert seen == [(alto.id, [ghost.key])]


def test_a_ghost_selection_does_not_outlive_the_ghosts(stacked):
    """Turn the context off and the next key press must not edit a hidden part."""
    editor, studio, soprano, _alto = stacked
    editor.listen.setChecked(False)
    ghost = editor.ghosts[0]
    press(editor, (ghost.start + ghost.end) / 2.0, ghost.midi)
    assert editor.selected_clip_id

    editor.others.setChecked(False)
    compute(editor, studio, soprano)
    assert editor.selected_clip_id == "" and editor.selected_key == ""


def test_loading_another_clip_drops_the_selection(stacked):
    editor, studio, _soprano, alto = stacked
    editor.listen.setChecked(False)
    ghost = editor.ghosts[0]
    press(editor, (ghost.start + ghost.end) / 2.0, ghost.midi)

    editor.load(alto.id)
    assert editor.selected_clip_id == "" and editor.selected_key == ""


def test_note_keys_collide_across_parts(stacked):
    """Why the selection has to remember a clip, and not just a key.

    A key is a time into a take. Both parts here start at zero, so the alto's
    note key is the *same string* as the soprano's -- the key alone cannot say
    which part a selection belongs to.
    """
    editor, _studio, _soprano, _alto = stacked
    mine = {co.note_key_for(editor.analysis, note) for note in editor.analysis.notes}
    assert any(ghost.key in mine for ghost in editor.ghosts)


def test_the_selected_ghost_is_drawn_as_selected(stacked):
    """And this part's own note of the same key is not."""
    editor, _studio, _soprano, _alto = stacked
    editor.listen.setChecked(False)
    ghost = editor.ghosts[0]
    press(editor, (ghost.start + ghost.end) / 2.0, ghost.midi)

    mine = [item for item in editor._note_items if item.data(1)]
    assert mine and all(item.pen().width() == 1 for item in mine), \
        "selecting another part's note must not light up this part's"
    theirs = [item for item in editor._ghost_items
              if item.data(1) and item.data(0) == ghost.key]
    assert theirs and any(item.pen().width() == 2 for item in theirs)
