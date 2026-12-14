"""The Melodyne-level Pitch editor: selections, tools, quantize, and what they render.

Synthetic mouse moves carry no held-button state through Qt, so the gestures
here are driven through the editor's own entry points (the ones its mouse and
keys call), as tests/test_note_tools.py does.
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

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402

from acapella.audio.realtime import SPLICE_XFADE_S, splice  # noqa: E402
from acapella.core.model import CorrectionSettings, NoteEdit  # noqa: E402
from acapella.dsp import correct as co  # noqa: E402
from acapella.dsp.quantize import build_time_map  # noqa: E402
from acapella.core.model import QuantizeSettings  # noqa: E402
from tests.test_note_tools import editor, qt_app, take_of  # noqa: E402,F401


def keys_of(editor):
    return [co.note_key_for(editor.analysis, n) for n in editor.analysis.notes]


def press_key(editor, key, mods=Qt.KeyboardModifier.NoModifier):
    editor.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, mods))


def undo_depth(editor):
    return len(editor.studio.session._undo)


# -- selection and transpose ------------------------------------------------------
def test_arrows_transpose_every_selected_note_as_one_undo_step(editor):
    keys = keys_of(editor)[:3]
    editor._select(editor.clip_id, keys, keys[0])
    depth = undo_depth(editor)
    press_key(editor, Qt.Key.Key_Up)
    assert [editor.clip.note_edits[k].pitch for k in keys] == [1.0, 1.0, 1.0]
    assert undo_depth(editor) == depth + 1
    press_key(editor, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert [editor.clip.note_edits[k].pitch for k in keys] == [-11.0] * 3
    press_key(editor, Qt.Key.Key_Up, Qt.KeyboardModifier.AltModifier)       # 10 cents
    assert editor.clip.note_edits[keys[0]].pitch == pytest.approx(-10.9)
    assert editor.studio.session.undo()
    assert editor.studio.project.clip_by_id(editor.clip_id).note_edits[keys[1]].pitch == -11.0


def test_ctrl_a_selects_every_note_and_the_keys_light_up(editor):
    press_key(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert editor.selection() == keys_of(editor)
    assert editor.keys.lit, "the selected notes' pitches are lit on the keyboard"
    assert "notes" in editor.note_label.text()


def test_a_box_drag_in_empty_space_selects_the_notes_inside(editor):
    notes = editor.analysis.notes
    from PySide6.QtCore import QPointF, QRectF

    editor._marquee_from = QPointF(notes[0].start - 0.01, min(n.midi for n in notes) - 1)
    editor._drag_mode = "marquee"
    editor._marquee.setRect(QRectF(QPointF(notes[0].start - 0.01, min(n.midi for n in notes) - 1),
                                   QPointF(notes[1].end + 0.01, max(n.midi for n in notes) + 1)))
    from PySide6.QtGui import QMouseEvent

    editor._on_release(QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(0, 0), Qt.MouseButton.LeftButton,
                                   Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
    assert editor.selection() == keys_of(editor)[:2]


def test_switching_tools_with_the_number_keys(editor):
    press_key(editor, Qt.Key.Key_2)
    assert editor.tool == "time" and editor.tool_buttons["time"].isChecked()
    press_key(editor, Qt.Key.Key_3)
    assert editor.tool == "split"
    press_key(editor, Qt.Key.Key_1)
    assert editor.tool == "pitch"
    for name, button in editor.tool_buttons.items():
        assert "(" in button.toolTip(), f"the {name} tool names its shortcuts"


# -- cut ---------------------------------------------------------------------------
def test_delete_cuts_the_selection_and_again_brings_it_back(editor):
    keys = keys_of(editor)[1:3]
    editor._select(editor.clip_id, keys, keys[0])
    press_key(editor, Qt.Key.Key_Delete)
    assert all(editor.clip.note_edits[k].mute for k in keys)
    press_key(editor, Qt.Key.Key_Delete)
    assert all(k not in editor.clip.note_edits for k in keys)


# -- split and merge -----------------------------------------------------------------
def test_the_split_tool_cuts_a_note_and_both_halves_keep_its_pitch(editor):
    note = editor.analysis.notes[1]
    key = co.note_key_for(editor.analysis, note)
    editor._set_offset("", key, 2.0)
    before = len(editor.analysis.notes)
    assert editor._split_at(note.start + note.duration / 2)
    assert len(editor.analysis.notes) == before + 1
    moved = [e.pitch for e in editor.clip.note_edits.values()]
    assert moved.count(2.0) == 2, "the new half sounds where the note was put"


def test_ctrl_j_merges_the_selected_notes(editor):
    keys = keys_of(editor)[:3]
    before = len(editor.analysis.notes)
    editor._select(editor.clip_id, keys, keys[0])
    depth = undo_depth(editor)
    press_key(editor, Qt.Key.Key_J, Qt.KeyboardModifier.ControlModifier)
    assert len(editor.analysis.notes) == before - 2
    assert undo_depth(editor) == depth + 1, "one merge, one undo step"


# -- stretch ----------------------------------------------------------------------------
def test_stretching_a_note_moves_its_end_in_the_time_map(editor):
    note = editor.analysis.notes[1]
    key = co.note_key_for(editor.analysis, note)
    editor._stretch_note(key, 0.0, 0.1)
    edit = editor.clip.note_edits[key]
    assert edit.length == pytest.approx(0.1) and edit.time == 0.0
    tmap = build_time_map(editor.analysis, QuantizeSettings(enabled=False), edits=editor.clip.note_edits)
    assert float(tmap.to_output(note.start)) == pytest.approx(note.start, abs=1e-3)
    assert float(tmap.to_output(note.end)) == pytest.approx(note.end + 0.1, abs=1e-3)


def test_a_stretch_is_held_to_what_the_renderer_can_do(editor):
    note = editor.analysis.notes[1]
    key = co.note_key_for(editor.analysis, note)
    editor._stretch_note(key, 0.0, 50.0)
    assert editor.clip.note_edits[key].length == pytest.approx(note.duration * 0.8, rel=1e-3)


def test_a_stretched_note_renders_longer(editor):
    studio = editor.studio
    note = editor.analysis.notes[1]
    key = co.note_key_for(editor.analysis, note)
    plain = studio.renderer.clip_audio(editor.clip).copy()
    editor._stretch_note(key, 0.0, 0.12)
    stretched = studio.renderer.clip_audio(studio.project.clip_by_id(editor.clip_id))
    sr = studio.renderer.sample_rate
    a, b = int((note.start + 0.02) * sr), int((note.end + 0.25) * sr)
    # The audio after the note is pushed back by the stretch, and comes back by the next hold.
    lag = np.argmax(np.correlate(stretched[a:b], plain[a:b], mode="full")) - (b - a - 1)
    assert lag >= 0
    assert np.isfinite(stretched).all()


# -- quantize ----------------------------------------------------------------------------
def test_q_puts_the_notes_centres_on_their_semitones(editor):
    clip = editor.clip
    an = editor.analysis
    press_key(editor, Qt.Key.Key_Q)                       # nothing selected: every note
    assert all(e.centre == 1.0 for e in clip.note_edits.values())
    result = co.build_ratio_curve(an, clip.correction, [], clip.note_edits)
    for note in an.notes:
        lo, hi = np.searchsorted(result.times, [note.start, note.end])
        voiced = an.f0.voiced[lo:hi]
        if hi - lo < 10 or not voiced.any():
            continue
        centre = float(np.median(result.corrected_midi[lo:hi][voiced]))
        assert abs(centre - round(centre)) < 0.12, "the note's centre lands on the semitone"


def test_shift_q_slides_note_starts_onto_the_grid(editor):
    from acapella.dsp.quantize import grid_times

    clip = editor.clip
    press_key(editor, Qt.Key.Key_Q, Qt.KeyboardModifier.ShiftModifier)
    tm = editor.studio.project.score.tempo_map
    lines = grid_times(tm, clip.start_beat, editor.analysis.duration + 1.0, clip.quantize.grid_division)
    for note in editor.analysis.notes:
        edit = clip.note_edits.get(co.note_key_for(editor.analysis, note))
        start = note.start + (edit.time if edit else 0.0)
        assert float(np.min(np.abs(lines - start))) < 2e-3


# -- the note panel ------------------------------------------------------------------------
def test_drift_above_100_percent_exaggerates_it():
    """Drift is stored as how hard it is pulled flat: below zero it is exaggerated."""
    from acapella.dsp.analysis import ClipAnalysis  # noqa: F401 - the shape below

    edit = NoteEdit(drift=-1.0)
    assert edit.moves_pitch()
    from acapella.ui.pitch_editor import PitchEditor

    assert PitchEditor._shown("drift", -1.0) == pytest.approx(200.0)
    assert PitchEditor._stored("drift", 100.0) == pytest.approx(0.0)


def test_a_slider_writes_every_selected_note(editor):
    keys = keys_of(editor)[:2]
    editor._select(editor.clip_id, keys, keys[0])
    editor.sliders["gain_db"][0].valueChanged.emit(-6.0)
    editor._flush_sliders()
    assert [editor.clip.note_edits[k].gain_db for k in keys] == [-6.0, -6.0]


def test_merge_with_previous_is_off_for_the_first_note(editor):
    first = keys_of(editor)[0]
    editor._select(editor.clip_id, [first], first)
    assert not editor.merge_previous_button.isEnabled()


# -- everything that is set, not dragged, is in the side panel ----------------------------------
def test_the_side_panel_holds_the_settings(editor):
    """Quantize, auto-tune, the clip's timing and level, and the selected note's sliders all sit in
    one panel on the right, so the notes get the editor's whole width."""
    editor.load(editor.clip_id)
    body = editor.side_panel.widget()
    for widget in (editor.note_panel, editor.quantize_pitch_button, editor.quantize_time_button,
                   editor.merge_button, editor.correction_panel, editor.clip_settings.time_group,
                   editor.clip_settings.level_group):
        assert body.isAncestorOf(widget), widget
    assert not editor.tools.isAncestorOf(editor.quantize_pitch_button), "no longer on the toolbar"
    assert editor.correction_panel.clip_id == editor.clip_id
    assert editor.clip_settings.clip_id == editor.clip_id
    editor.correction_panel.pitch_on.check.setChecked(True)
    assert editor.studio.project.clip_by_id(editor.clip_id).correction.enabled
    editor.clip_settings.time_on.check.setChecked(True)
    assert editor.studio.project.clip_by_id(editor.clip_id).quantize.enabled
    editor.panel_button.setChecked(False)
    assert editor.side_panel.isHidden()
    editor.panel_button.setChecked(True)
    assert not editor.side_panel.isHidden()


def test_the_tools_say_what_they_do(editor):
    """"Time  2" and "Split  3" read like hotkeys: the buttons name the tool, the tip the key."""
    labels = {name: b.text() for name, b in editor.tool_buttons.items()}
    assert labels == {"pitch": "↕ Move pitch", "time": "↔ Move time", "split": "✂ Split"}
    for name, key in (("pitch", "1"), ("time", "2"), ("split", "3")):
        assert f"shortcut: {key}" in editor.tool_buttons[name].toolTip()


def test_the_clip_panel_no_longer_tunes_pitch(qt_app):  # noqa: F811
    from acapella.ui import inspector

    names = vars(inspector.ClipInspector)
    assert "_set_correction" not in names and "_apply_preset" not in names


def test_the_legend_names_every_mark(editor):
    from acapella.ui.pitch_editor import LEGEND

    kinds = {k for k, _label, _tip in LEGEND}
    assert {"blob", "heard", "sung", "target", "hatch", "ghost"} <= kinds
    assert all(tip for _k, _l, tip in LEGEND)


# -- the live preview splice ---------------------------------------------------------------
def test_a_preview_patch_is_crossfaded_into_the_stem():
    sr = 48000
    t = np.arange(sr) / sr
    old = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    new = (0.3 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)
    out = splice(old, 10000, new[10000:30000], sr)
    step = np.abs(np.diff(out))
    assert step.max() < 0.3 * 2 * np.pi * 330 / sr * 1.5, "no step at either seam"
    k = int(SPLICE_XFADE_S * sr)
    assert np.allclose(out[10000 + k:30000 - k], new[10000 + k:30000 - k])
    assert np.allclose(out[:10000], old[:10000]) and np.allclose(out[30000:], old[30000:])


def test_pitch_centre_is_a_hand_instruction_even_with_auto_tune_on(editor):
    an = editor.analysis
    note = an.notes[1]
    key = co.note_key_for(an, note)
    edits = {key: NoteEdit(centre=1.0)}
    on = CorrectionSettings(enabled=True, strength=0.0)       # auto-tune on, but doing nothing
    result = co.build_ratio_curve(an, on, [], edits)
    lo, hi = np.searchsorted(result.times, [note.start, note.end])
    voiced = an.f0.voiced[lo:hi]
    centre = float(np.median(result.corrected_midi[lo:hi][voiced]))
    assert abs(centre - round(centre)) < 0.12


# -- the beginner pass ------------------------------------------------------------------------
def test_other_parts_are_off_in_pitch_whatever_the_notes_tab_says(editor):
    """Pitch shows the selected track's singing alone: the Notes tab's "Other parts" used to switch
    other tracks' notes on here too."""
    from acapella.ui.pitch_editor import PitchEditor

    prefs = editor.studio.prefs
    prefs.notes_show_others = True
    assert not PitchEditor(editor.studio).others.isChecked()
    editor.others.setChecked(True)
    editor.others.setChecked(False)
    assert prefs.notes_show_others is True, "Pitch's switch leaves the Notes tab's alone"


def test_the_time_axis_counts_bars_and_beats(editor):
    tm = editor.studio.project.score.tempo_map
    axis = editor.time_axis
    one_bar = tm.beat_to_time(tm.bar_to_beat(1)) - tm.beat_to_time(tm.bar_to_beat(0))
    levels = axis.tickValues(0.0, 4 * one_bar, 800)
    bars = levels[0][1]
    assert len(bars) >= 4
    assert axis.tickStrings(bars[:3], 1.0, 1.0) == ["1", "2", "3"]
    beats = levels[1][1]
    assert axis.tickStrings([beats[0]], 1.0, 1.0) == ["1.2"]


def test_auto_tune_fits_the_side_panel(editor):
    """Auto-tune is a column in the right-hand panel: it must fit its width, and the fine
    controls stay folded under More."""
    from PySide6.QtWidgets import QCheckBox

    panel = editor.correction_panel
    body = editor.side_panel.widget()
    # Measured against the panel's own widest single control (a checkbox's label), so the check holds
    # at any font size: no row of controls side by side may be wider than that.
    widest = max(c.minimumSizeHint().width() for c in body.findChildren(QCheckBox))
    assert body.minimumSizeHint().width() <= widest + 20, "one column, no row wider than one control"
    assert panel.advanced.isHidden()
    panel.more.setChecked(True)
    assert not panel.advanced.isHidden()
