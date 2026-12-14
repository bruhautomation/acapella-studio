"""The Pitch editor's cents readout: how far a note is from in tune, on hover, while dragging, and
in the side panel for the selected note."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402

from acapella.dsp import correct as co  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.pitch_editor import MINUS, PitchEditor, cents_colour, cents_text  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_note_tools import qt_app  # noqa: E402,F401
from tests.test_render import sing_part  # noqa: E402

FLAT = 23.0          # the take is sung this many cents flat of the written part


@pytest.fixture
def flat_editor(qt_app, tmp_path):  # noqa: F811 - the fixture
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, FLAT))
    widget = PitchEditor(studio)
    widget.resize(1100, 520)
    widget.listen.setChecked(False)
    widget.clip_id = clip.id
    widget._compute(studio.renderer.analyse(clip))
    widget.show()
    qt_app.processEvents()
    assert widget.analysis is not None and widget.analysis.notes
    yield widget
    widget.close()
    studio.engine.close()


def long_note(editor):
    note = max(editor.analysis.notes, key=lambda n: n.end - n.start)
    return note, co.note_key_for(editor.analysis, note)


def hover(editor, seconds, midi):
    scene = editor.plot.plotItem.vb.mapViewToScene(QPointF(seconds, midi))
    pos = editor.plot.mapFromScene(scene)
    editor._hover(QMouseEvent(QEvent.Type.MouseMove, QPointF(pos.x(), pos.y()), Qt.MouseButton.NoButton,
                              Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))


def test_cents_text_and_colour_bands():
    assert cents_text(-23.4) == f"{MINUS}23 ¢"
    assert cents_text(12.0) == "+12 ¢"
    assert cents_text(0.3) == "0 ¢"
    assert cents_colour(-8) == theme.PLAY
    assert cents_colour(23) == theme.WARN
    assert cents_colour(-45) == theme.RECORD


def test_the_readout_measures_the_same_centre_as_pitch_centre(flat_editor):
    note, key = long_note(flat_editor)
    readout = flat_editor.pitch_readout(key)
    centre = co.note_centre(flat_editor.analysis, note)
    assert readout.pitch == pytest.approx(centre)
    assert readout.cents == pytest.approx(-FLAT, abs=4.0)
    assert readout.name[0] in "CDEFGAB" and readout.name[-1].isdigit()
    assert readout.written == ""            # nearest note *is* the written one
    assert readout.text.startswith(f"{readout.name}  {MINUS}2")
    assert readout.colour == theme.WARN     # 10-30 cents: amber


def test_hovering_a_note_shows_its_cents_on_the_canvas(flat_editor):
    note, key = long_note(flat_editor)
    assert not flat_editor._readout.isVisible()
    hover(flat_editor, (note.start + note.end) / 2, note.midi)
    assert flat_editor._hover_key == key
    assert flat_editor._readout.isVisible()
    shown = flat_editor._readout.textItem.toPlainText()
    assert f"{MINUS}2" in shown and "¢" in shown
    assert flat_editor._hover_text == "", "no tooltip for a note: the readout is on the canvas"
    # Off the note again: it goes.
    hover(flat_editor, note.start - 0.5 if note.start > 0.6 else note.end + 0.02, note.midi + 6)
    assert not flat_editor._readout.isVisible()


def test_dragging_a_note_updates_the_readout_live(flat_editor):
    note, key = long_note(flat_editor)
    flat_editor._select(flat_editor.clip_id, [key], key)
    flat_editor._drag_key, flat_editor._drag_keys, flat_editor._drag_mode = key, [key], "move"
    flat_editor._drag_clip_id = flat_editor.clip_id
    before = flat_editor.pitch_readout(key)
    flat_editor._drag_semitones = 1
    flat_editor._redraw_drag()
    assert flat_editor._readout.isVisible()
    moved = flat_editor.pitch_readout(key, 1)
    assert moved.pitch == pytest.approx(before.pitch + 1)
    assert moved.cents == pytest.approx(before.cents)
    assert moved.written, "a semitone up is off the written note, and says which it was"
    assert moved.written_cents == pytest.approx(100 + before.cents, abs=0.5)
    text = flat_editor._readout.textItem.toPlainText()
    assert text.startswith(moved.name) and f"written {before.name}" in text
    # The side panel follows the drag of the selected note too.
    assert moved.name in flat_editor.cents_label.text()
    # A fine (Alt) drag of +23 cents lands it in tune: green.
    flat_editor._drag_semitones = round(FLAT / 100, 2)
    flat_editor._redraw_drag()
    fine = flat_editor.pitch_readout(key, flat_editor._drag_semitones)
    assert abs(fine.cents) <= 10 and fine.colour == theme.PLAY
    assert theme.PLAY.lower() in flat_editor._readout.textItem.toHtml().lower()
    flat_editor._clear_drag()
    flat_editor._redraw_drag()
    assert not flat_editor._readout.isVisible()


def test_selecting_one_note_shows_its_cents_in_the_side_panel(flat_editor):
    note, key = long_note(flat_editor)
    assert not flat_editor.cents_label.isVisibleTo(flat_editor)
    flat_editor._select(flat_editor.clip_id, [key], key)
    readout = flat_editor.pitch_readout(key)
    assert flat_editor.cents_label.isVisibleTo(flat_editor)
    assert cents_text(readout.cents) in flat_editor.cents_label.text()
    assert readout.name in flat_editor.cents_label.text()
    # Several notes: no single number to show.
    keys = [co.note_key_for(flat_editor.analysis, n) for n in flat_editor.analysis.notes[:3]]
    flat_editor._select(flat_editor.clip_id, keys, keys[0])
    assert not flat_editor.cents_label.isVisibleTo(flat_editor)


def test_moving_a_note_updates_the_panel_and_auto_tune_shows_what_is_heard(flat_editor):
    from acapella.core.model import CorrectionSettings, PitchMode

    note, key = long_note(flat_editor)
    flat_editor._select(flat_editor.clip_id, [key], key)
    flat_editor._move_notes(flat_editor.clip_id, [key], semitones=0.23)
    after = flat_editor.pitch_readout(key)
    assert abs(after.cents) <= 5
    assert cents_text(after.cents) in flat_editor.cents_label.text()
    flat_editor._move_notes(flat_editor.clip_id, [key], semitones=-0.23)
    clip = flat_editor.clip
    clip.correction = CorrectionSettings(enabled=True, mode=PitchMode.MIDI, strength=1.0, retune_ms=1.0,
                                         transition_ms=1.0, vibrato_retain=0.0)
    flat_editor._refresh_curves()
    tuned = flat_editor.pitch_readout(key)
    assert tuned.cents == pytest.approx(-FLAT, abs=4.0)     # the sung centre is still flat...
    assert tuned.heard is not None and abs(tuned.heard - round(tuned.heard)) < 0.05   # ...heard in tune
    assert "heard" in tuned.text


def test_screenshot(flat_editor, tmp_path):
    """A picture of the readout for a person to look at (kept only when SCREENSHOT_DIR is set)."""
    note, key = long_note(flat_editor)
    flat_editor._select(flat_editor.clip_id, [key], key)
    hover(flat_editor, (note.start + note.end) / 2, note.midi)
    out = os.environ.get("SCREENSHOT_DIR")
    image = flat_editor.grab()
    assert not image.isNull()
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        image.save(str(Path(out) / "pitch_cents_readout.png"))
