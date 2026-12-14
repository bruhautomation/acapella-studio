"""Audit of the written parts and songwriting tools (Notes tab, Co-writer, Arrange my melody):
regression tests for what a singer ran into."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.notes import NoteEditor  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402

LEFT = Qt.MouseButton.LeftButton
NONE = Qt.KeyboardModifier.NoModifier


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    s = Studio(Session.new("Audit"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    s.save_project(tmp_path / "Audit")
    yield s
    s.engine.close()


@pytest.fixture
def editor(qt_app, studio):
    ed = NoteEditor(studio)
    ed.resize(1200, 560)
    ed.show()
    qt_app.processEvents()
    ed.canvas.snap_beats = 0.5
    return ed


def _event(kind, x, y, button, buttons):
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, buttons, NONE)


def _double_click(widget, x, y):
    """What Qt sends for a real double-click: press, release, double-click, release."""
    widget.mousePressEvent(_event(QEvent.Type.MouseButtonPress, x, y, LEFT, LEFT))
    widget.mouseReleaseEvent(_event(QEvent.Type.MouseButtonRelease, x, y, LEFT, Qt.MouseButton.NoButton))
    widget.mouseDoubleClickEvent(_event(QEvent.Type.MouseButtonDblClick, x, y, LEFT, LEFT))
    widget.mouseReleaseEvent(_event(QEvent.Type.MouseButtonRelease, x, y, LEFT, Qt.MouseButton.NoButton))


def _empty(canvas, beat, pitch):
    return canvas.x_of(beat) + 2, canvas.y_of(pitch) + canvas.row_height() // 2


# -- the piano roll -------------------------------------------------------------------------------------
def test_double_click_with_the_draw_tool_adds_one_note_and_asks_for_no_lyric(editor, monkeypatch):
    """Draw tool: the first click of a double-click wrote the note, and the second landed on it and opened
    the "Lyric" box -- double-click empty space is meant to add a note with either tool."""
    from PySide6.QtWidgets import QInputDialog

    asked = []
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: asked.append(a) or ("", False)))
    canvas = editor.canvas
    canvas.set_tool("draw")
    end = max(n.end_beat for n in canvas.part.notes)
    before = len(canvas.part.notes)
    _double_click(canvas, *_empty(canvas, end + 4.1, 70))
    assert len(canvas.part.notes) == before + 1
    assert asked == []
    # Double-clicking an existing note still edits its syllable.
    note = canvas.part.notes[0]
    rect = canvas.note_rect(note)
    _double_click(canvas, rect.center().x(), rect.center().y())
    assert len(asked) == 1


def test_the_rolls_tooltip_describes_the_tool_that_is_on(editor):
    canvas = editor.canvas
    assert canvas.tool == "select"
    assert "double-click empty space" in canvas.toolTip().lower()
    assert "select tool" in canvas.toolTip().lower()
    editor.draw_tool.setChecked(True)
    assert canvas.tool == "draw" and "click empty space to write a note" in canvas.toolTip().lower()
    editor.select_tool.setChecked(True)
    assert canvas.tool == "select"


def test_undo_forgets_selected_notes_that_are_gone(editor, studio):
    """Undo a paste: the status line still said "1 selected" for a note that no longer existed."""
    canvas = editor.canvas
    end = max(n.end_beat for n in canvas.part.notes)
    made = studio.add_score_notes(canvas.part_id, [(end + 2, end + 3, 64)])
    canvas.selected = {made[0].id}
    studio.undo()
    editor.refresh()
    assert canvas.selected == set()
    assert "selected" not in editor.status.text()


def test_copy_paste_and_duplicate_keep_each_notes_expression(editor, studio):
    """Ctrl+C / Ctrl+V and Ctrl+D wrote plain notes: a note's Glide / Slide / Press curves and Lift were
    dropped."""
    canvas = editor.canvas
    note = sorted(canvas.part.notes, key=lambda n: n.start_beat)[0]
    studio.set_note_expression(canvas.part_id, note.id, "bend", [(0.0, 0.0), (0.25, 2.0)])
    studio.set_note_velocities(canvas.part_id, {note.id: 30}, label="release velocity", release=True)
    note = next(n for n in canvas.part.notes if n.id == note.id)
    clip = canvas._as_clip([note])
    end = max(n.end_beat for n in canvas.part.notes)
    canvas._paste(clip, end + 4)
    pasted = next(n for n in canvas.part.notes if n.start_beat == pytest.approx(end + 4))
    assert pasted.expression.get("bend") == note.expression.get("bend")
    assert pasted.release_velocity == 30
    # The copy is its own: changing it leaves the original alone.
    pasted.expression["bend"].append([0.5, 1.0])
    assert len(note.expression["bend"]) == 2


# -- the Co-writer -------------------------------------------------------------------------------------
def test_editing_the_notes_under_cowriter_ideas_says_they_were_for_the_old_notes(qt_app, studio):
    from acapella.ui.cowriter_panel import CowriterPanel

    ed = NoteEditor(studio)
    ed.resize(1200, 560)
    ed.show()
    panel = CowriterPanel(studio, ed)
    ed.connect_cowriter(panel)
    ed.cowriter = panel
    qt_app.processEvents()
    canvas = ed.canvas
    notes = sorted(canvas.part.notes, key=lambda n: n.start_beat)[:8]
    canvas.selected = {n.id for n in notes}
    assert panel.run("harmonize")
    studio.move_score_notes(canvas.part_id, list(canvas.selected), 0.0, 1)
    ed._after_edit()
    assert "changed" in panel.status.text().lower()
    assert panel.suggestions                       # still there to Accept as shown


# -- Arrange my melody ---------------------------------------------------------------------------------
def test_arranging_never_adds_a_second_track_with_the_same_name(studio):
    from acapella.compose import arranger as A

    studio.add_beat_track("Vocal percussion")
    project = studio.project
    lead = project.tracks[0]
    part = project.part_for_track(lead)
    song = A.song_from_project(project, part)
    spec = A.Spec.for_style("pop")
    spec.perc = True
    from acapella.compose.theory import engine as EN

    res = EN.arrange(song, spec)
    A.apply_arrangement(studio, res.arrangement, song)
    names = [t.name.lower() for t in studio.project.tracks]
    assert len(names) == len(set(names)), names


def test_a_take_in_a_song_with_music_keeps_the_songs_key_when_the_tune_fits_it(qt_app, studio):
    """A dozen bars sung in D major were read as F# minor, which replaced the key of the song (whose other
    parts are in D) and arranged the harmony in F# minor."""
    from acapella.ui.arrange_wizard import ArrangeWizard

    studio.set_key(2, "major")
    wiz = ArrangeWizard(studio)
    wiz.melody_track_id = studio.project.tracks[0].id
    # D E F# A B only, ending on F#: the guess says F# minor (the last note counts extra), D major fits
    # as well.
    rows = [[i * 0.5, i * 0.5 + 0.45, p, 0.7, p] for i, p in
            enumerate([66, 69, 71, 66, 64, 62, 66, 69, 66, 64, 62, 71, 69, 66, 64, 62, 62, 66])]
    assert wiz._song_key_if_it_fits(rows, (6, "minor")) == (2, "major")
    # A tune clearly in another key keeps its own.
    rows = [[i * 0.5, i * 0.5 + 0.45, p, 0.7, p] for i, p in
            enumerate([65, 67, 69, 70, 72, 70, 69, 67, 65, 60, 65, 70, 69, 67, 65, 65])]
    assert wiz._song_key_if_it_fits(rows, (5, "major")) == (5, "major")
    wiz.done(0)


# -- MIDI import ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("data", [b"", b"MThd garbage"])
def test_a_broken_midi_file_says_why(tmp_path, data):
    from acapella.midi.importer import load_midi

    bad = tmp_path / "bad.mid"
    bad.write_bytes(data)
    with pytest.raises(ValueError) as caught:
        load_midi(bad)
    assert "bad.mid" in str(caught.value) and str(caught.value).strip()


def test_sheet_music_into_an_untitled_song_names_it_after_the_piece_not_parts_mid(monkeypatch, tmp_path):
    """Import sheet music into a new song: the window said "parts* - Acapella Studio" (the converter's file name)."""
    from acapella.ui.import_tracks import MidiImportDialog
    from acapella.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Studio())
    monkeypatch.setattr(w, "_confirm_discard", lambda: True)
    try:
        midi = satb_multitrack(tmp_path / "parts.mid")
        monkeypatch.setattr(MidiImportDialog, "exec", lambda self: MidiImportDialog.DialogCode.Accepted)
        assert w._import_midi(str(midi), "Mary Did You Know")
        assert w.studio.project.name == "Mary Did You Know"
        assert "parts" not in w.windowTitle()
    finally:
        w.close()


# -- AI voice ------------------------------------------------------------------------------------------
def test_a_slow_ai_engine_can_be_stopped_and_the_dialog_closed(qt_app, studio):
    import threading
    import time

    from acapella.core.from_recording import EngineError
    from acapella.ui.ai_voice import SingPartsDialog

    dlg = SingPartsDialog(studio)
    started = threading.Event()

    def slow(_prog, cancel):
        started.set()
        cancel.wait(30)                              # an engine loading its model in silence
        raise EngineError("Cancelled")

    dlg._launch(slow)
    assert started.wait(5)
    dlg.reject()                                     # Stop: the dialog stays until the engine has stopped
    assert dlg.status.text() == "Stopping..."
    end = time.monotonic() + 5
    while dlg._running and time.monotonic() < end:
        qt_app.processEvents()
        time.sleep(0.01)
    assert not dlg._running and dlg.status.text() == "Stopped."
    assert dlg.run.isEnabled() and dlg.cancel_button.text() == "Cancel"

    def broken(_prog, _cancel):
        raise RuntimeError()

    dlg._launch(broken)
    end = time.monotonic() + 5
    while dlg._running and time.monotonic() < end:
        qt_app.processEvents()
        time.sleep(0.01)
    assert dlg.status.text() == "Did not work: RuntimeError"
    dlg.reject()


def test_arrow_keys_nudge_by_a_bar_when_snap_is_bar(editor, studio):
    from PySide6.QtTest import QTest

    canvas = editor.canvas
    editor.snap.setCurrentIndex(0)                      # Bar
    assert canvas.snap_beats < 0
    note = sorted(canvas.part.notes, key=lambda n: n.start_beat)[-1]
    start = note.start_beat
    canvas.selected = {note.id}
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_Right)
    moved = next(n for n in canvas.part.notes if n.id == note.id)
    assert moved.start_beat == pytest.approx(start + 4.0)


def test_undoing_an_octave_up_leaves_the_notes_on_screen(qt_app, editor, studio):
    """+12 widened the rows to follow the notes up; Undo put them back down, out of sight under an empty
    roll."""
    editor.resize(1200, 300)
    qt_app.processEvents()
    editor.fit_part()
    canvas = editor.canvas
    for _ in range(3):
        editor._transpose(12)
    qt_app.processEvents()
    for _ in range(3):
        studio.undo()
    editor.refresh()
    qt_app.processEvents()
    bar = editor.scroll.verticalScrollBar()
    top, bottom = bar.value(), bar.value() + editor.scroll.viewport().height()
    assert any(top <= canvas.y_of(n.pitch) <= bottom for n in canvas.part.notes)


# -- MIDI keyboard setup -------------------------------------------------------------------------------
def test_midi_setup_controls_are_greyed_out_until_there_is_a_device(qt_app, studio, monkeypatch):
    from acapella.ui.midi_mapping import MidiMappingPanel

    panel = MidiMappingPanel(studio)
    if panel.device.currentData():
        pytest.skip("a MIDI device is remembered on this machine")
    assert "Connect a MIDI device" in panel.banner.text()
    assert not panel.mode_mpe.isEnabled() and not panel.curve.isEnabled() and not panel.reset.isEnabled()
    monkeypatch.setattr(studio, "midi_device_names", ["Lightpad BLOCK"], raising=False)
    panel.refresh()
    assert panel.device.currentData() == "Lightpad BLOCK"
    assert panel.mode_mpe.isEnabled() and panel.curve.isEnabled()
    assert panel.points.isEnabled() == (panel.curve.currentData() == "custom")
    panel.curve.setCurrentIndex(panel.curve.findData("custom"))
    assert panel.points.isEnabled()
