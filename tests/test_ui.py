"""Offscreen smoke tests for the Qt layer.

These do not assert on pixels; they assert that every view builds, paints and
survives the interactions the app performs on itself.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path):
    studio = Studio(Session.new("UI Test"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "UI Test")
    for voice in range(2):
        clip = add_take(studio.session, voice, sing_part(voice, 25.0), correct=False)
        clip.section_id = studio.project.ordered_sections()[0].id

    win = MainWindow(studio)
    win.resize(1500, 900)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.engine.close()
    # closeEvent asks about unsaved work, and a modal dialog would hang offscreen.
    studio.session._dirty = False
    win.close()


def paint(widget) -> QImage:
    """Force a real paint pass so painting bugs surface as exceptions."""
    widget.adjustSize()
    image = QImage(max(64, widget.width()), max(64, widget.height()),
                   QImage.Format.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def test_window_builds_with_every_panel(window, qt_app):
    assert window.arrangement.headers.headers
    assert len(window.mixer.strips) == 4 + 1 + 1          # tracks + choir bus + master
    qt_app.processEvents()


def test_every_tab_paints(window, qt_app):
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        qt_app.processEvents()
        paint(window.tabs.currentWidget())


def test_arrangement_paints_clips_and_playhead(window, qt_app):
    window.arrangement.zoom_to_fit()
    qt_app.processEvents()
    paint(window.arrangement.lanes)
    paint(window.arrangement.ruler)

    window.arrangement.set_playhead(2.0)
    window.arrangement.zoom(1.5)
    window.arrangement.zoom(0.4)
    qt_app.processEvents()
    paint(window.arrangement.lanes)


def test_selecting_a_clip_fills_the_inspector(window, qt_app):
    clip = window.studio.project.clips[0]
    window._clip_selected(clip.id)
    qt_app.processEvents()

    assert window.inspector.clip_id == clip.id
    # Pitch correction lives in the Pitch editor's Auto-tune slide-out now.
    window.pitch_editor.load(clip.id)
    panel = window.pitch_editor.correction_panel
    assert panel.clip_id == clip.id
    assert panel.pitch_group.isEnabled()

    panel.pitch_on.check.setChecked(True)
    qt_app.processEvents()
    assert window.studio.project.clip_by_id(clip.id).correction.enabled

    panel.strength.set_value(0.5)
    panel._set_correction(strength=0.5)
    assert window.studio.project.clip_by_id(clip.id).correction.strength == pytest.approx(0.5)


def test_tuning_presets_apply(window, qt_app):
    clip = window.studio.project.clips[0]
    window._clip_selected(clip.id)
    from acapella.ui.inspector import TUNE_PRESETS

    label, _tip, correction, quantize = TUNE_PRESETS[3]      # "Tight"
    window.pitch_editor.load(clip.id)
    window.pitch_editor.correction_panel._apply_preset(correction, quantize)
    qt_app.processEvents()

    updated = window.studio.project.clip_by_id(clip.id)
    assert updated.correction.enabled and updated.quantize.enabled
    assert updated.correction.strength == pytest.approx(1.0)
    assert label == "Tight"


def test_workflow_board_navigation_and_status(window, qt_app):
    project = window.studio.project
    section = project.ordered_sections()[0]
    track = project.tracks[1]

    window._workflow_cell(section.id, track.id)
    qt_app.processEvents()
    assert window.transport.selected_section_id() == section.id
    assert window.arrangement.selected_track_id() == track.id


def test_mixer_and_fx_rack_edit_the_project(window, qt_app):
    window.tabs.setCurrentWidget(window.mixer)
    qt_app.processEvents()

    track = window.studio.project.tracks[0]
    strip = window.mixer.strips[track.id]
    strip.fader.setValue(-60)
    qt_app.processEvents()
    assert window.studio.project.tracks[0].gain_db == pytest.approx(-6.0)

    window._show_fx("track", track.id)
    qt_app.processEvents()
    before = len(track.fx.slots)
    window.fx_rack._add_builtin("reverb")
    qt_app.processEvents()
    assert len(window.studio.project.tracks[0].fx.slots) == before + 1
    paint(window.fx_rack)

    slot_id = window.studio.project.tracks[0].fx.slots[-1].id
    window.fx_rack._remove(slot_id)
    assert len(window.studio.project.tracks[0].fx.slots) == before


def test_master_preset_from_the_rack(window, qt_app):
    window._show_fx("master", "master")
    window.fx_rack._apply_preset("Loud")
    qt_app.processEvents()
    names = [s.name for s in window.studio.project.master.fx.slots]
    assert "brickwall" in names


def test_pitch_editor_loads_and_edits_a_note(window, qt_app):
    clip = window.studio.project.clips[0]
    window._open_pitch_editor(clip.id)
    assert window.studio.wait_for_render(120)

    # Analysis is threaded; drive it synchronously for the test.
    analysis = window.studio.renderer.analyse(clip)
    window.pitch_editor._compute(analysis)
    qt_app.processEvents()

    assert window.pitch_editor.analysis is not None
    assert window.pitch_editor.analysis.notes
    paint(window.pitch_editor)

    from acapella.dsp.correct import note_key

    key = note_key(analysis.notes[0].start)
    window.pitch_editor._set_offset("", key, 2.0)
    assert window.studio.project.clip_by_id(clip.id).note_edits[key].pitch == 2.0

    window.pitch_editor._toggle_bypass("", key)
    assert window.studio.project.clip_by_id(clip.id).note_edits[key].bypass

    window.pitch_editor._reset()
    assert not window.studio.project.clip_by_id(clip.id).note_edits


def test_takes_panel_lists_and_chooses(window, qt_app):
    project = window.studio.project
    track = project.tracks[0]
    section = project.ordered_sections()[0]
    for take in project.takes:
        take.section_id = section.id

    from acapella.ui.takes import TakesPanel     # no longer a tab: takes live in the take lanes

    takes = TakesPanel(window.studio)
    takes.set_context(track.id, section.id)
    qt_app.processEvents()
    assert takes.table.rowCount() >= 1
    takes._choose_row(0, 0)
    assert not project.clips[0].mute


def test_section_stepping_and_zoom(window, qt_app):
    window._step(1)
    assert window.transport.selected_section_id() == window.studio.project.ordered_sections()[1].id
    window._zoom_section()
    window._step(-1)
    assert window.transport.selected_section_id() == window.studio.project.ordered_sections()[0].id


def test_tune_section_from_the_menu(window, qt_app):
    section = window.studio.project.ordered_sections()[0]
    window._tune_section_id(section.id)
    qt_app.processEvents()
    tuned = [c for c in window.studio.project.clips if c.correction.enabled]
    assert tuned
    assert window.studio.wait_for_render(180)


def test_undo_redo_through_the_window(window, qt_app):
    track = window.studio.project.tracks[0]
    window.studio.session.begin("rename")
    track.name = "Descant"
    window.studio.session.commit()

    window._undo()
    qt_app.processEvents()
    assert window.studio.project.tracks[0].name == "Soprano"
    window._redo()
    qt_app.processEvents()
    assert window.studio.project.tracks[0].name == "Descant"


def test_dialogs_construct(window, qt_app, tmp_path):
    from acapella.ui.dialogs import AudioSettingsDialog, ExportDialog, MidiImportDialog

    audio = AudioSettingsDialog(window.studio, window)
    paint(audio)
    audio.close()

    export = ExportDialog(window.studio, window)
    paint(export)
    export.close()

    midi = MidiImportDialog(satb_multitrack(tmp_path / "again.mid"), window)
    assert midi.table.rowCount() == 4
    assert len(midi.selected_plans()) == 4
    paint(midi)
    midi.close()


def test_studio_events_from_a_worker_thread_reach_the_gui_thread(window, qt_app):
    """Regression: touching Qt widgets from the render thread segfaults.

    Studio emits events from render, recording and calibration threads, so the
    window must bounce them through a queued signal rather than handling them
    inline on whatever thread called.
    """
    import threading

    seen: list[int] = []
    original = window._on_studio_event
    window._on_studio_event = lambda event: (seen.append(threading.get_ident()), original(event))[1]
    window.studioEvent.disconnect()
    window.studioEvent.connect(window._on_studio_event)

    gui_thread = threading.get_ident()
    worker = threading.Thread(target=lambda: window.studio.emit("render-finished"))
    worker.start()
    worker.join(5)

    for _ in range(50):
        qt_app.processEvents()
        if seen:
            break
    assert seen, "the event never reached the GUI thread"
    assert seen[0] == gui_thread, "the handler ran on the worker thread"
