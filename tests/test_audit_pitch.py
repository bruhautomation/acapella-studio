"""Audit of the Pitch editor, tuning and Practice: regressions for what a singer ran into.

Each test names what was seen in the app. Pitch fixes are measured on the curve the renderer uses
(``build_ratio_curve``), or on rendered audio, never on the stored edit alone.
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

from acapella.core.model import CorrectionSettings, NoteEdit, PitchMode, QuantizeMode, WorkStatus  # noqa: E402
from acapella.dsp import correct as co  # noqa: E402
from acapella.dsp.analysis import ClipAnalysis, DetectedNote, F0Track, midi_to_hz  # noqa: E402
from tests.test_note_tools import editor, qt_app  # noqa: E402,F401


# -- a note's own Drift slider ------------------------------------------------------------------
def _drifting_note():
    """One note held 1.6 s, sliding 0.6 semitones sharp as it goes (a tired singer)."""
    hop = 0.01
    t = np.arange(0, 2.0, hop)
    on = (t >= 0.2) & (t < 1.8)
    midi = np.where(on, 60.0 + 0.6 * (t - 0.2) / 1.6, 60.0)
    f0 = np.where(on, midi_to_hz(midi), np.nan)
    track = F0Track(times=t, f0=f0, voiced=on, probability=on.astype(float), hop_seconds=hop, duration=2.0)
    note = DetectedNote(start=0.2, end=1.8, midi=60.3)
    analysis = ClipAnalysis(sample_rate=44100, duration=2.0, f0=track, notes=[note])
    return analysis, on, co.note_key_for(analysis, note)


def _drift_left(result, on) -> float:
    heard = result.corrected_midi[on]
    return float(heard[-20:].mean() - heard[20:40].mean())


@pytest.mark.parametrize("label, settings, reference, edit", [
    ("nothing written under the note", dict(enabled=True, mode=PitchMode.MIDI, drift_correction=0.0),
     [co.RefNote(start=5.0, end=6.0, midi=60)], NoteEdit(drift=1.0)),
    ("moved fine with Alt", dict(enabled=True, mode=PitchMode.SCALE, drift_correction=0.0),
     [], NoteEdit(pitch=0.3, drift=1.0)),
    ("further off than Max move", dict(enabled=True, mode=PitchMode.SCALE, drift_correction=0.0,
                                       max_shift_semitones=0.1), [], NoteEdit(drift=1.0)),
    ("auto-tune at half strength", dict(enabled=True, mode=PitchMode.SCALE, drift_correction=0.0,
                                        strength=0.5), [], NoteEdit(drift=1.0)),
    ("auto-tune off", dict(enabled=False), [], NoteEdit(drift=1.0)),
])
def test_a_notes_drift_slider_at_zero_holds_it_flat_whatever_auto_tune_does(label, settings, reference, edit):
    """Drift 0% on a note did nothing with auto-tune on when the note had nothing written under it,
    had been moved fine, or was past Max move -- and only half-flattened it at Strength 0.5."""
    analysis, on, key = _drifting_note()
    before = _drift_left(co.build_ratio_curve(analysis, CorrectionSettings(**settings), reference, {}), on)
    after = _drift_left(co.build_ratio_curve(analysis, CorrectionSettings(**settings), reference, {key: edit}), on)
    assert before == pytest.approx(0.45, abs=0.05), label
    assert abs(after) < 0.03, label


def test_a_notes_drift_at_200_percent_doubles_it_with_auto_tune_on():
    analysis, on, key = _drifting_note()
    settings = CorrectionSettings(enabled=True, mode=PitchMode.SCALE, drift_correction=1.0, strength=1.0)
    result = co.build_ratio_curve(analysis, settings, [], {key: NoteEdit(drift=-1.0)})
    assert _drift_left(result, on) == pytest.approx(0.9, abs=0.08)


def test_drift_as_sung_leaves_the_auto_tune_drift_setting_out_of_it():
    """100% (as sung) on the note keeps its drift even where the clip's Steady long notes is 1."""
    analysis, on, key = _drifting_note()
    settings = CorrectionSettings(enabled=True, mode=PitchMode.SCALE, drift_correction=1.0, strength=1.0)
    flat = co.build_ratio_curve(analysis, settings, [], {})
    kept = co.build_ratio_curve(analysis, settings, [], {key: NoteEdit(drift=0.0)})
    assert abs(_drift_left(flat, on)) < 0.03
    assert _drift_left(kept, on) == pytest.approx(0.45, abs=0.05)


# -- Tune > Tune this section / the whole song ---------------------------------------------------
@pytest.fixture
def song(tmp_path):
    from tests.test_render import add_take, sing_part
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    sections = studio.project.ordered_sections()
    clips = [add_take(studio.session, voice, sing_part(voice, 30.0), correct=False) for voice in range(2)]
    yield studio, sections, clips
    studio.engine.close()


def test_tune_this_section_tunes_a_take_that_sings_there_whatever_section_it_is_filed_under(song):
    """Ctrl+T on the Intro said "Nothing to tune: no recordings in Intro yet" over the lead singing
    it: its clip was filed under the Verse it was recorded for, and the harmonies (one clip across
    the whole song) were filed under no section at all."""
    studio, sections, clips = song
    first = sections[0]
    clips[0].section_id = ""                         # one take across the song
    clips[1].section_id = sections[-1].id if len(sections) > 1 else ""
    for clip in clips:
        clip.start_beat = first.start_beat
    assert studio.auto_tune_section(first) == 2
    for clip in clips:
        assert clip.correction.enabled and clip.correction.mode is PitchMode.MIDI
        assert studio.project.status_of(first.id, clip.track_id).status is WorkStatus.TUNED


def test_tune_this_section_keeps_the_clips_own_choices(song):
    """Tuning a section reset every clip to default settings: a voice character of -3 st, a key
    chosen by hand and a 1/16 timing grid were all thrown away."""
    studio, sections, clips = song
    clip = clips[0]
    clip.section_id = sections[0].id
    clip.correction.formant_shift = -3.0
    clip.correction.max_shift_semitones = 2.0
    clip.correction.scale_follows_song = False
    clip.correction.scale_root = 7
    clip.quantize.grid_division = 16
    studio.auto_tune_section(sections[0])
    assert clip.correction.enabled and clip.correction.strength == pytest.approx(0.85)
    assert clip.correction.formant_shift == -3.0 and clip.correction.max_shift_semitones == 2.0
    assert (clip.correction.scale_follows_song, clip.correction.scale_root) == (False, 7)
    assert clip.quantize.enabled and clip.quantize.mode is QuantizeMode.MIDI
    assert clip.quantize.grid_division == 16


def test_tune_this_section_leaves_beatbox_takes_alone(song):
    from acapella.core.model import PartRole

    studio, sections, clips = song
    track = studio.project.track_by_id(clips[0].track_id)
    track.role = PartRole.VOCAL_PERCUSSION
    for clip in clips:
        clip.section_id = sections[0].id
    assert studio.auto_tune_section(sections[0]) == 1
    assert not clips[0].correction.enabled and clips[1].correction.enabled


def test_tune_the_whole_song_counts_each_clip_once_and_is_one_undo_step(song):
    studio, sections, clips = song
    for clip in clips:
        clip.section_id = ""
        clip.start_beat = sections[0].start_beat
    long_enough = studio.project.clip_end_beat(clips[0]) > sections[0].end_beat
    depth = len(studio.session._undo)
    assert studio.auto_tune_song() == 2
    assert len(studio.session._undo) == depth + 1
    if long_enough:
        assert all(studio.project.status_of(s.id, clips[0].track_id).status is WorkStatus.TUNED
                   for s in sections if s.start_beat < studio.project.clip_end_beat(clips[0]))
    assert studio.undo()
    assert not any(c.correction.enabled for c in studio.project.clips)


# -- the Pitch drawer --------------------------------------------------------------------------
def test_a_preset_shows_its_timing_in_the_timing_section_below(editor):
    """Standard, Tight and Hard switch Fix timing on, but the TIMING section in the same drawer
    kept showing it off until the clip was opened again."""
    editor.load(editor.clip_id)
    timing = editor.clip_settings
    assert not timing.time_on.value()
    standard = next(b for b in editor.correction_panel.preset_buttons if b.text() == "Standard")
    standard.click()
    assert editor.clip.quantize.enabled
    assert timing.time_on.value(), "the TIMING section shows the preset's timing"
    off = next(b for b in editor.correction_panel.preset_buttons if b.text() == "Off")
    off.click()
    assert not timing.time_on.value()


# -- Practice --------------------------------------------------------------------------------------
@pytest.fixture
def window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from tests.test_practice import _close, _window
    from tests.test_studio import make_studio

    studio = make_studio(tmp_path)
    for track in studio.project.tracks:
        track.armed = False
    studio.audio.ready = True
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[1:3])))
    app, win = _window(studio)
    yield app, studio, win, warnings
    studio._listening = None
    _close(app, studio, win)
    studio.engine.close()


def test_practice_works_on_the_part_selected_when_the_song_opens(window):
    """Open a song, press Practice: "Cannot practise -- arm (or select) a vocal track to practise",
    over a Lead shown selected. The part selected while the window was built never reached the studio."""
    app, studio, win, warnings = window
    selected = win.arrangement.selected_track_id()
    assert selected and studio.selected_track_id == selected
    win._toggle_practice()
    app.processEvents()
    assert not warnings
    assert studio.practice_mode and studio.practicing
    studio.exit_practice()


def test_selecting_another_part_after_a_pass_keeps_practice_on_screen_for_it(window):
    """After a pass on one part, selecting another hid the banner (Practice on, nothing saying so)
    and it went on naming the old part and offering its score."""
    app, studio, win, _warnings = window
    first, second = studio.project.tracks[0], studio.project.tracks[1]
    win.arrangement._select_track(first.id)
    win._toggle_practice()
    win._stop()
    win._tick()
    app.processEvents()
    layer = win.practice_layer
    assert layer.state() == "idle" and studio.practice_result["track_id"] == first.id
    assert first.name in layer.banner.text.text()
    win.arrangement._select_track(second.id)
    win._tick()
    app.processEvents()
    assert layer.banner.isVisible(), "Practice is still on: the banner and its way out stay"
    text = layer.banner.text.text()
    assert second.name in text and "in tune" not in text, "the old part's score is not this part's"
    assert not layer.banner.again.isVisible()
    win.arrangement._select_track(first.id)
    win._tick()
    app.processEvents()
    assert "in tune" in layer.banner.text.text() or "No singing" in layer.banner.text.text()
    studio.exit_practice()


def test_ctrl_z_right_after_a_note_slider_takes_back_that_slider_move(window):
    """A note slider commits 350 ms after the hand stops. Ctrl+Z inside that wait undid the edit
    before it and then dropped the slider move: two edits lost, neither of them the one meant."""
    from tests.test_render import add_take, sing_part

    app, studio, win, _warnings = window
    clip = add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    editor = win.pitch_editor
    editor.clip_id = clip.id
    editor._compute(studio.renderer.analyse(clip))
    key = co.note_key_for(editor.analysis, editor.analysis.notes[1])
    editor._select(clip.id, [key], key)
    editor._set_notes_fields(clip.id, [key], {"vibrato": 0.2})           # an earlier, finished edit
    slider = editor.sliders["gain_db"][0]
    slider.set_value(-6.0)
    slider.valueChanged.emit(-6.0)                                       # still settling
    win._undo()
    app.processEvents()
    edit = studio.project.clip_by_id(clip.id).note_edits.get(key)
    assert edit is not None and edit.vibrato == pytest.approx(0.2), "the earlier edit stays"
    assert edit.gain_db == 0.0, "the slider move is what Ctrl+Z took back"
    win._redo()
    assert studio.project.clip_by_id(clip.id).note_edits[key].gain_db == pytest.approx(-6.0)


# -- written-part matching ------------------------------------------------------------------------
def test_a_scoop_split_off_the_front_of_a_note_does_not_steal_its_target():
    """Auto-tune (written part, Strength 1) left a note 35 cents flat: the analyser had split a 60 ms
    scoop off its front, the scoop took the written note, and the note itself had no target left."""
    hop = 0.01
    t = np.arange(0, 1.6, hop)
    on = (t >= 0.61) & (t < 1.22)
    midi = np.full(t.size, 73.65)
    f0 = np.where(on, midi_to_hz(midi), np.nan)
    track = F0Track(times=t, f0=f0, voiced=on, probability=on.astype(float), hop_seconds=hop, duration=1.6)
    scoop = DetectedNote(start=0.61, end=0.67, midi=73.65)
    note = DetectedNote(start=0.67, end=1.22, midi=73.65)
    analysis = ClipAnalysis(sample_rate=44100, duration=1.6, f0=track, notes=[scoop, note])
    written = [co.RefNote(start=0.0, end=0.6, midi=72), co.RefNote(start=0.6, end=1.2, midi=74),
               co.RefNote(start=1.2, end=1.8, midi=76)]
    settings = CorrectionSettings(enabled=True, mode=PitchMode.MIDI, strength=1.0, retune_ms=1.0,
                                  transition_ms=1.0, vibrato_retain=0.0)
    result = co.build_ratio_curve(analysis, settings, written, {})
    middle = (t > 0.8) & (t < 1.1)
    assert float(np.median(result.corrected_midi[middle])) == pytest.approx(74.0, abs=0.03)


def test_timing_still_pulls_one_sung_note_to_each_written_start():
    scoop = DetectedNote(start=0.61, end=0.67, midi=73.65)
    note = DetectedNote(start=0.67, end=1.22, midi=73.65)
    written = [co.RefNote(start=0.6, end=1.2, midi=74)]
    pairs = co.match_notes([scoop, note], written)
    assert [ref is not None for _n, ref in pairs] == [True, False]
    assert all(ref is not None for _n, ref in co.match_notes([scoop, note], written, shared=True))


def test_a_sung_take_opens_as_notes_after_a_look_at_beatbox_hits(editor):
    """After "Beatbox hits" (or a beatbox take), the next sung take opened was shown as drum hits."""
    from tests.test_clip_edit import add_audio
    from tests.test_render import sing_part

    editor.set_view("beats")
    _take, other = add_audio(editor.studio, sing_part(1, 0.0), track_index=1)
    editor.load(other.id)
    assert editor.view_mode == "notes" and editor.notes_button.isChecked()
    assert editor.stack.currentIndex() == 0


def test_merge_is_greyed_until_notes_are_selected(editor):
    editor.load(editor.clip_id)
    editor._select(editor.clip_id, [], "")
    assert not editor.merge_button.isEnabled()
    key = co.note_key_for(editor.analysis, editor.analysis.notes[0])
    editor._select(editor.clip_id, [key], key)
    assert editor.merge_button.isEnabled()


def test_picking_a_key_by_hand_in_a_minor_song_keeps_it_minor(editor):
    """Key: Song (Dm) -> A switched the clip to A *major*: the stored default came back."""
    studio = editor.studio
    studio.project.score.key_root, studio.project.score.key_mode = 2, "minor"
    editor.load(editor.clip_id)
    panel = editor.correction_panel
    assert panel.scale_root.currentIndex() == 0 and "Dm" in panel.scale_root.currentText()
    panel.scale_root.setCurrentIndex(1 + 9)                       # A
    correction = editor.clip.correction
    assert (correction.scale_follows_song, correction.scale_root, correction.scale_type) == (False, 9, "minor")
    assert panel.scale_type.currentText() == "minor"


def test_a_split_too_near_a_notes_edge_is_refused_and_says_why(editor):
    """A Split click 30-40 ms inside a note stored a split the analyser ignores: an undo step and a
    note that stayed whole, with nothing said."""
    from acapella.dsp.analysis import SEPARATION_TOLERANCE

    note = max(editor.analysis.notes, key=lambda n: n.end - n.start)
    count, depth = len(editor.analysis.notes), len(editor.studio.session._undo)
    assert not editor._split_at(note.start + (0.03 + SEPARATION_TOLERANCE) / 2)
    assert len(editor.studio.session._undo) == depth and len(editor.analysis.notes) == count
    assert "split" in editor.status.text()
    assert editor._split_at((note.start + note.end) / 2)
    assert len(editor.analysis.notes) == count + 1


def test_the_line_shown_while_dragging_is_where_the_drop_will_be_heard(qt_app, tmp_path):
    """With auto-tune on, a note sung well flat sits on its target; dragging it showed the line the
    whole move above the target (2 st sharp of the box for a 2 st drag) while the blob was elsewhere,
    and the drop then landed somewhere else again."""
    import pyqtgraph as pg

    from acapella.ui.pitch_editor import PitchEditor
    from tests.test_clip_edit import add_audio, make
    from tests.test_render import sing_part

    studio = make(tmp_path)
    _take, clip = add_audio(studio, sing_part(0, 120.0))           # 1.2 semitones flat
    clip.correction = CorrectionSettings(enabled=True, mode=PitchMode.MIDI, strength=1.0, retune_ms=1.0,
                                         transition_ms=1.0, vibrato_retain=0.0)
    widget = PitchEditor(studio)
    widget.listen.setChecked(False)
    widget.clip_id = clip.id
    widget._compute(studio.renderer.analyse(clip))
    note = max(widget.analysis.notes, key=lambda n: n.end - n.start)
    key = co.note_key_for(widget.analysis, note)
    times = widget.correction.times
    inside = (times > note.start + 0.1) & (times < note.end - 0.1)
    widget._drag_key, widget._drag_keys, widget._drag_mode = key, [key], "move"
    widget._drag_semitones = 1
    widget._redraw_drag()
    curve = next(i for i in widget._drag_items if isinstance(i, pg.PlotDataItem))
    xs, ys = curve.getData()
    shown = float(np.nanmedian(ys[(xs > note.start + 0.1) & (xs < note.end - 0.1)]))
    widget._clear_drag()
    widget._move_notes(clip.id, [key], semitones=1)
    heard = float(np.nanmedian(widget.correction.corrected_midi[inside]))
    assert shown == pytest.approx(heard, abs=0.05)
    assert heard == pytest.approx(round(note.midi + 1), abs=0.05)
    studio.engine.close()


def test_the_practice_level_shown_is_the_songs_own(window):
    """The banner's level was read once: after another song opened it showed the last song's
    level while the passes were judged at this one's."""
    app, studio, win, _warnings = window
    win._toggle_practice()
    win._tick()
    layer = win.practice_layer
    combo = layer.banner.level
    combo.setCurrentIndex(combo.findData("strict"))
    assert studio.project.settings.practice_level == "strict"
    studio.project.settings.practice_level = "relaxed"           # as a song saved at Relaxed opens
    layer.sync()
    assert combo.currentData() == "relaxed"
    studio.exit_practice()
