"""Regression tests for the reviewed defects in the editors and the dialogs (ui-editors, ui-a)."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication(["test"])


@pytest.fixture
def studio(tmp_path, qt_app):
    from tests.test_clip_edit import make

    st = make(tmp_path)
    st.save_project(tmp_path / "Review")
    yield st
    st.shutdown()


def _mouse(kind, x, y, button, buttons):
    return QMouseEvent(kind, QPointF(x, y), button, buttons, Qt.KeyboardModifier.NoModifier)


@pytest.fixture
def editor(studio, qt_app):
    from acapella.ui.notes import NoteEditor

    ed = NoteEditor(studio)
    ed.resize(1200, 560)
    ed.canvas.resize(1200, 480)
    qt_app.processEvents()
    yield ed
    ed.close()


# ------------------------------------------------------------------ ui-editors 1: velocity lane
def test_a_velocity_drag_is_one_undo_step_and_marks_the_song_changed(editor, studio):
    part = editor.canvas.part
    note = part.notes[0]
    # An undo drops the session's cached baseline: the case where the edit used to vanish.
    track_id = next(t.id for t in studio.project.tracks if t.part_id == part.id)
    depth0 = len(studio.session._undo)
    studio.set_velocity(part.id, [note.id], 17 if note.velocity != 17 else 18)
    assert len(studio.session._undo) == depth0 + 1
    studio.undo()
    editor.show_track(track_id)
    part = editor.canvas.part
    note = part.notes[0]
    before = note.velocity
    studio.session._dirty = False
    depth = len(studio.session._undo)
    lane = editor.lanes.lane
    lane.resize(1200, 80)
    x = lane.x_of(note.start_beat)
    lane.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, x, 70, Qt.MouseButton.LeftButton,
                                Qt.MouseButton.LeftButton))
    assert note.velocity == before, "the drag preview must not write into the model"
    lane.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, x, 70, Qt.MouseButton.LeftButton,
                                  Qt.MouseButton.NoButton))
    now = editor.canvas.part.notes[0].velocity
    assert now != before
    assert len(studio.session._undo) == depth + 1 and studio.session.dirty


# ------------------------------------------------------------------ ui-editors 8, 9, 10: notes.py
def test_the_velocity_box_does_not_flatten_notes_when_it_just_loses_focus(editor, studio):
    part = editor.canvas.part
    ids = [n.id for n in part.notes[:3]]
    studio.set_note_velocities(part.id, dict(zip(ids, (40, 80, 120))))
    part = editor.canvas.part
    editor.canvas.selected = set(ids)
    editor._sync_velocity_box()
    editor._velocity_typed()                       # editingFinished on focus loss, no change
    assert [n.velocity for n in editor.canvas.part.notes[:3]] == [40, 80, 120]
    editor.velocity.setValue(100)
    editor._velocity_typed()
    assert [n.velocity for n in editor.canvas.part.notes[:3]] == [100, 100, 100]


def test_quantize_with_snap_off_asks_for_a_grid_and_with_bar_uses_the_bar(editor, studio, monkeypatch):
    calls = []
    monkeypatch.setattr(studio, "quantize_score_notes", lambda pid, ids, division: calls.append(division))
    editor.canvas.snap_beats = 0.0
    editor._quantize()
    assert calls == [] and "Snap" in editor.status.text()
    editor.canvas.snap_beats = -1.0                # Bar
    editor._quantize()
    bar = studio.project.score.tempo_map.beats_per_bar(0)
    assert calls and 4.0 / calls[-1] == pytest.approx(bar)


def test_a_right_button_release_does_not_end_a_left_drag(editor):
    canvas = editor.canvas
    note = canvas.part.notes[0]
    rect = canvas.note_rect(note)
    x, y = rect.center().x(), rect.center().y()
    canvas.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, x, y, Qt.MouseButton.LeftButton,
                                  Qt.MouseButton.LeftButton))
    assert canvas._mode == "move"
    canvas.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, x + 30, y, Qt.MouseButton.RightButton,
                                    Qt.MouseButton.LeftButton))
    assert canvas._mode == "move", "the right tap committed the left drag"
    canvas.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, x, y, Qt.MouseButton.LeftButton,
                                    Qt.MouseButton.NoButton))
    assert canvas._mode == ""


# ------------------------------------------------------------------ ui-editors 2, 4, 5: pitch editor
@pytest.fixture
def pitch(studio, qt_app):
    from acapella.ui.pitch_editor import PitchEditor
    from tests.test_clip_edit import add_audio

    sr = studio.project.settings.sample_rate
    t = np.arange(int(sr * 3.0)) / sr
    _take, clip = add_audio(studio, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))
    ed = PitchEditor(studio)
    yield ed, clip
    ed.close()


def test_split_finds_a_slid_note_where_it_is_drawn(pitch, studio, monkeypatch):
    import acapella.ui.pitch_editor as PE

    ed, clip = pitch
    ed.clip_id = clip.id
    note = types.SimpleNamespace(start=1.0, end=2.0, key="n1")
    ed.analysis = types.SimpleNamespace(notes=[note], origin=0.0)
    monkeypatch.setattr(PE.co, "note_key_for", lambda analysis, n: n.key)
    from acapella.core.model import NoteEdit

    clip.note_edits["n1"] = NoteEdit(time=0.3)
    cuts = []
    monkeypatch.setattr(studio, "split_note", lambda take_id, seconds: cuts.append(seconds) or False)
    try:
        ed._split_at(1.5)                          # drawn at 1.3-2.3: 0.2 s into it
    finally:
        clip.note_edits.pop("n1", None)
    assert cuts == [pytest.approx(1.2)]


def test_listen_again_drops_the_cached_analysis(pitch, studio, monkeypatch):
    import acapella.ui.pitch_editor as PE

    ed, clip = pitch

    class _NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            pass

    monkeypatch.setattr(PE.threading, "Thread", _NoThread)
    renderer = studio.renderer
    keys = (renderer._analysis_key(clip), renderer._take_analysis_key(clip.take_id),
            renderer._raw_take_key(clip.take_id))
    for k in keys:
        renderer._analysis[k] = object()
    ed.load(clip.id, force=True)
    assert not any(k in renderer._analysis for k in keys)


def test_a_stale_analysis_failure_leaves_the_open_clip_alone(pitch):
    ed, clip = pitch
    ed.clip_id = clip.id
    ed.status.setText("Listening to the take...")
    ed._analysis_failed("some-other-clip", "boom")
    assert ed.status.text() == "Listening to the take..."
    ed._analysis_failed(clip.id, "dictionary changed size during iteration")
    assert ed.status.text().startswith("Could not read the notes of this take.")


def test_the_empty_pitch_editor_says_how_to_start(studio, qt_app):
    from acapella.ui.pitch_editor import PitchEditor

    ed = PitchEditor(studio)
    ed.load("")
    assert "Record a take (press R)" in ed.empty_hint.text()
    assert "Select a recorded clip first" in ed.quantize_pitch_button.toolTip()
    ed.close()


# ------------------------------------------------------------------ ui-editors 3: step sequencer
def test_picking_another_pattern_stops_the_loop_that_was_playing(tmp_path, monkeypatch, qt_app):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui.step_sequencer import StepSequencer

    st = Studio(Session.new("Steps"))
    st.add_track("Lead")
    st.engine.preview = lambda audio: None
    view = StepSequencer(st)
    try:
        view.new_pattern()
        assert view.play() and view.playing
        view.new_pattern()                         # the picker moves on, then _picked stops
        src = st.playback.source
        assert src is None or not src.playing, "the old loop kept sounding"
    finally:
        view.close()
        st.shutdown()


# ------------------------------------------------------------------ ui-editors 6, 7, 12: sampler window
@pytest.fixture
def sampler(studio, qt_app):
    from acapella.ui.sampler_editor import SamplerEditor
    from tests.test_clip_edit import add_audio
    from tests.test_sampler_instrument import _chops

    _take, clip = add_audio(studio, _chops(), track_index=0)
    track = studio.send_to_sampler(clip.id, mode="slice")
    ed = SamplerEditor(studio, track.id)
    yield ed, track
    ed.close()


def test_the_sampler_window_stops_listening_when_closed(sampler, studio):
    ed, _track = sampler
    assert ed._forward in studio._listeners
    ed.close()
    assert ed._forward not in studio._listeners


def test_a_knob_still_settling_lands_on_the_slice_it_was_turned_on(sampler, studio):
    ed, track = sampler
    ed._select_slice(0)
    ed._knob("gain_db", "slice", -6.0)
    ed._select_slice(1)                            # within the 250 ms
    ed._commit()
    st = studio.project.track_by_id(track.id).instrument.sampler
    assert st.slices[0].gain_db == pytest.approx(-6.0)
    assert st.slices[1].gain_db != pytest.approx(-6.0)


def test_the_sampler_window_survives_its_track_no_longer_being_a_sampler(sampler, studio):
    ed, track = sampler
    studio.project.track_by_id(track.id).instrument.kind = "synth"
    ed._knob("gain_db", "slice", -3.0)
    ed._commit()                                   # used to raise AttributeError on None
    ed._move_cut(1, 0.1)
    ed._slice(reverse=True)


def test_one_octave_convention_for_pad_names():
    from acapella.ui import notes, piano_keys, pitch_editor, sampler_editor, step_sequencer

    for mod in (notes, pitch_editor, sampler_editor, step_sequencer):
        assert mod.note_name(36) == piano_keys.note_name(36) == "C2"
    assert sampler_editor.note_name(60) == "C4"


# ------------------------------------------------------------------ ui-editors 11 and the transport UX
def test_the_clock_never_shows_sixty_seconds():
    from acapella.ui.transport import format_clock

    assert format_clock(59.96) == "1:00.0"
    assert format_clock(59.94) == "0:59.9"
    assert format_clock(-0.7) == "-0:00.7"
    assert format_clock(125.25) in ("2:05.2", "2:05.3")


def test_the_transport_keeps_the_tempo_longest_and_restores_the_practice_tip(studio, qt_app):
    from acapella.ui.transport import TransportBar

    bar = TransportBar(studio)
    try:
        order = list(bar.YIELDING)
        assert "SONG" not in order                 # the tempo and key never yield (test_transport_narrow)
        assert order.index("METERS") < order.index("COUNT-IN")
        assert "METERS" in bar._groups and "CLICK LEVEL" in bar._groups
        assert bar.more.toolTip().startswith("More controls")
        from PySide6.QtWidgets import QComboBox

        assert bar.section.sizeAdjustPolicy() == QComboBox.SizeAdjustPolicy.AdjustToContents
        track = studio.project.tracks[0]
        track.armed = True
        bar._update_practice_offer()
        assert track.name in bar.practice.toolTip()
        track.armed = False
        bar._update_practice_offer()
        assert bar.practice.toolTip() == bar.PRACTICE_TIP
        bar.resize(900, 72)
        bar._fit_groups()                          # narrow: the meters go before the tempo
        assert "SONG" not in bar._hidden_groups and not bar.bpm.isHidden()
    finally:
        bar.close()


# ------------------------------------------------------------------ ui-a 7 and the export UX
def test_stems_go_to_a_folder_and_an_existing_export_is_not_overwritten_unasked(studio, monkeypatch, qt_app):
    import acapella.ui.dialogs as D

    d = D.ExportDialog(studio)
    try:
        assert "LUFS" in d.lufs.toolTip()          # plain words on the field, the unit in the tip
        d.stems.setChecked(True)
        assert not Path(d.path.text()).suffix
        d.path.setText(str(Path(studio.session.export_dir) / "Song.wav"))
        seen = []
        monkeypatch.setattr(studio, "export_stems", lambda target, subtype, report: seen.append(target) or [])
        d._export()
        assert d._worker is not None
        d._worker.join(5.0)
        assert seen and not seen[0].suffix
        qt_app.processEvents()
        d._set_running(False)

        d.whole.setChecked(True)
        target = Path(d.path.text())
        assert target.suffix
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"old")
        monkeypatch.setattr(D.QMessageBox, "question", lambda *a, **k: D.QMessageBox.StandardButton.No)
        mixes = []
        monkeypatch.setattr(studio, "export_mix", lambda *a, **k: mixes.append(a))
        d._export()
        assert not d.running and mixes == []
    finally:
        d._set_running(False)
        d.close()


def test_the_export_dialog_says_why_one_section_is_off(tmp_path, qt_app):
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui.dialogs import ExportDialog

    st = Studio(Session.new("Empty"))
    try:
        d = ExportDialog(st)
        if not d.section.isEnabled():
            assert "Add a section first" in d.section.toolTip()
        d.close()
    finally:
        st.shutdown()


# ------------------------------------------------------------------ ui-a 9: the audio setup wizard
def test_the_audio_wizard_stops_its_timers_and_rescans_through_the_studio(studio, monkeypatch, qt_app):
    from acapella.audio import devices as dv
    from acapella.ui.audio_setup import AudioSetupWizard

    def no_bare_rescan(refresh=False):
        assert not refresh, "a bare PortAudio rescan tears down the engine's stream"
        return []

    monkeypatch.setattr(dv, "list_devices", no_bare_rescan)
    asked = []
    monkeypatch.setattr(studio, "available_devices", lambda refresh=False: asked.append(refresh) or [])
    w = AudioSetupWizard(studio)
    try:
        w.scan()
        assert asked == [True]
        channels, buffer_page = w.page(w.PAGE_CHANNELS), w.page(w.PAGE_BUFFER)
        channels.timer.start(50)
        buffer_page.timer.start(100)
        w._on_finished(0)
        assert not channels.timer.isActive() and not buffer_page.timer.isActive()
    finally:
        w.close()


# ------------------------------------------------------------------ ui-a 8: the co-writer
def test_a_late_claude_reply_does_not_land_in_other_ideas(editor, studio):
    from acapella.ui.cowriter_panel import CowriterPanel

    panel = CowriterPanel(studio, editor)
    serial = panel._serial
    panel.discard()
    panel._directed(serial, object(), "")
    assert panel.suggestions == []


# ------------------------------------------------------------------ ui-a 12: sing parts
def test_a_stop_during_the_word_check_reads_as_stopped(studio, qt_app):
    from acapella.ui.ai_voice import SingPartsDialog

    d = SingPartsDialog(studio)
    try:
        d._on_failed("Stopped.")
        assert d.status.text() == "Stopped."
    finally:
        d.close()


# ------------------------------------------------------------------ ui-a 1, 3, 4, 6: the arrange wizard
@pytest.fixture
def wizard(studio, qt_app):
    from acapella.ui.arrange_wizard import ArrangeWizard
    from tests.test_clip_edit import add_audio

    sr = studio.project.settings.sample_rate
    t = np.arange(int(sr * 2.0)) / sr
    _take, clip = add_audio(studio, (0.2 * np.sin(2 * np.pi * 262 * t)).astype(np.float32))
    w = ArrangeWizard(studio, clip_id=clip.id)
    yield w
    w._running = False
    w.reject()


def test_m4a_is_not_offered_and_an_unreadable_file_leaves_nothing_behind(wizard, studio, tmp_path):
    from acapella.ui import arrange_wizard as AW

    assert "m4a" not in AW.AUDIO_FILTER
    bad = tmp_path / "melody.m4a"
    bad.write_bytes(b"\x00\x00\x00\x20ftypM4A not really audio")
    tracks = len(studio.project.tracks)
    wizard.audio_file = str(bad)
    wizard.src_file.setChecked(True)
    wizard._leave_source()
    assert len(studio.project.tracks) == tracks
    assert "cannot read" in wizard.status.text() and not wizard._running


def test_the_imported_take_stays_in_the_take_list(wizard, studio):
    clip = studio.project.clip_by_id(wizard.clip_id)
    take = next(t for t in studio.project.takes if t.id == clip.take_id)
    take.input_name = "Import from a recording"
    wizard._fill_takes()
    assert wizard.take_list.currentData() == clip.id


def test_launch_runs_one_job_at_a_time(wizard, monkeypatch):
    from acapella.ui import arrange_wizard as AW

    started = []
    monkeypatch.setattr(AW.threading, "Thread", lambda *a, **k: types.SimpleNamespace(
        start=lambda: started.append(1)))
    first = lambda v: None  # noqa: E731
    wizard._launch(lambda prog, cancel: None, first)
    wizard._launch(lambda prog, cancel: None, lambda v: None)   # a second click
    assert started == [1] and wizard._then is first
    assert not wizard.pages.isEnabled()
    wizard._finish_job()
    assert wizard.pages.isEnabled()


def test_a_failed_sing_step_still_places_what_was_sung(wizard):
    placed = []
    wizard.pages.setCurrentIndex(5)
    wizard._then = lambda runs: placed.append(runs)
    wizard._running = True
    wizard.sing_button.setEnabled(False)
    wizard._on_failed("engine error")
    assert placed == [None]
    assert wizard.sing_button.isEnabled()
    assert "engine error" in wizard.status.text()
