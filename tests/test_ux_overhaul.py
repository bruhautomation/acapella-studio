"""The usability overhaul: which track the MIDI keyboard plays, track kinds at a glance,
Add track's question, Song/Loop spelled out, the co-writer's steps, the tour."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.audio import realtime as rt  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402
from tests.test_realtime_engine import Dev, factory, sent  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


def test_the_keyboard_plays_the_armed_else_the_selected_instrument_track(tmp_path):
    studio = make(tmp_path)
    engine = rt.EngineClient(connection_factory=factory(tmp_path / "log.jsonl"))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256, exclusive=False, in_channels=0)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    try:
        engine.open(attempts=1)
        keys = studio.add_instrument_track("Keys")
        pad = studio.add_instrument_track("Pad", preset="pad")
        voice = studio.project.tracks[0]
        targets = lambda: [m for m in sent(tmp_path / "log.jsonl") if m["cmd"] == "midi_target"]  # noqa: E731
        studio.select_track(voice.id)                          # a vocal track: the keyboard plays nothing
        assert studio.midi_track() is None
        studio.select_track(keys.id)                           # select an instrument: it plays it
        assert studio.midi_track().id == keys.id and targets()[-1]["track"] == keys.id
        studio.project.track_by_id(pad.id).armed = True        # an armed one wins over the selection
        studio.emit("tracks")
        assert targets()[-1]["track"] == pad.id
        studio.prefs.midi_input = "Keystation 49"
        studio.set_track_midi_input(pad.id, "")                # default keyboard: the one in MIDI settings
        studio.emit("tracks")
        assert targets()[-1]["device"] == "Keystation 49"
        studio.set_track_midi_input(pad.id, "nanoKEY")         # its own keyboard
        assert targets()[-1]["device"] == "nanoKEY"
        assert studio.session.undo()
        assert studio.project.track_by_id(pad.id).midi_input == ""
    finally:
        studio.shutdown()


def test_midi_activity_is_seen(tmp_path):
    studio = make(tmp_path)
    assert studio.midi_activity_at == 0.0
    studio._on_midi({"type": "note_on", "note": 60, "velocity": 90})
    assert studio.midi_activity_at > 0.0
    assert not studio._midi_queue                              # notes are not learned controls


def test_headers_say_what_kind_of_track(tmp_path, app):
    from acapella.ui.arrangement import ArrangementView

    studio = make(tmp_path)
    keys = studio.add_instrument_track("Keys")
    beat = studio.add_beat_track()
    view = ArrangementView(studio)
    view.refresh()
    # an icon now; the kind is its accessible name (and tooltip)
    badges = {tid: h.kind_badge.accessibleName() for tid, h in view.headers.headers.items()}
    assert "VOCAL" in badges[studio.project.tracks[0].id]
    assert "INSTRUMENT" in badges[keys.id] and "BEAT" in badges[beat.id]
    header = view.headers.headers[keys.id]
    header.refresh()
    # with one keyboard (or none) there is nothing to choose: no "Plays from" chip
    assert header.midi_input.isHidden() and header.midi_input.itemText(0).endswith("Default")
    studio.midi_device_names = ["Keystation", "Launchkey"]
    header.refresh()
    assert not header.midi_input.isHidden()
    assert header.mpe.isHidden()                       # MPE is in the instrument button's right-click menu
    assert header.input.isHidden()


def test_add_track_asks_what_kind(tmp_path, app):
    from acapella.ui.add_track import AddTrackDialog

    dialog = AddTrackDialog()
    dialog._pick("instrument")
    assert dialog.kind == "instrument" and dialog.result() == AddTrackDialog.DialogCode.Accepted


def test_play_mode_is_spelled_out(tmp_path, app):
    from acapella.ui.main_window import MainWindow

    studio = make(tmp_path)
    window = MainWindow(studio)
    t = window.transport
    t.refresh()
    assert t.song_mode.isChecked() and "playhead" in t.mode_hint.text()
    t._mode_chosen("loop")
    assert t.loop.isChecked() and t.mode_hint.text().startswith("Repeats ")
    assert "bars" in t.mode_hint.text()
    studio.shutdown()


def test_the_tour_walks_and_remembers(tmp_path, app):
    from acapella.ui.main_window import MainWindow

    studio = make(tmp_path)
    window = MainWindow(studio)
    window.resize(1400, 900)
    window.show()
    studio.prefs.tour_seen = False
    window.show_tour()
    tour = window._tour
    # The first stop says what Acapella Studio is for, pointing at Play (it starts with listening).
    assert tour is not None and tour.index == 0 and "Welcome" in tour.title.text()
    assert tour.items[0].target(window) is window.transport.play
    for _ in range(len(tour.items)):
        tour.go(tour.index + 1)
    assert window._tour is None and studio.prefs.tour_seen
    studio.shutdown()


def test_the_cowriter_says_where_it_writes(tmp_path, app):
    """Before Accept the panel names the track, the bars and what happens there."""
    from acapella.ui.notes import NoteEditor

    studio = make(tmp_path)
    part = next(p for p in studio.project.score.parts if p.notes)
    track = next(t for t in studio.project.tracks if t.part_id == part.id)
    editor = NoteEditor(studio)
    editor.show_track(track.id)
    from acapella.ui.cowriter_panel import CowriterPanel

    panel = CowriterPanel(studio, editor)
    panel.refresh()
    assert panel.where.text().startswith(track.name)
    editor.canvas.selected = {n.id for n in part.notes[:4]}
    panel.selection_changed()
    assert "bar" in panel.where.text() and "4 notes" in panel.where.text()
    assert panel.run("variation")
    assert panel.destination_text.text() == f"→ replaces {panel.destination_text.text().split('replaces ')[1]}"
    assert track.name in panel.destination_text.text()
    panel.set_destination("new")
    assert panel.destination_text.text().startswith("→ new track '")
    assert all(chip.toolTip() for chip in panel.chips.values())


def test_the_picker_tests_an_instrument_and_says_why(tmp_path, app, monkeypatch):
    from acapella.fx import plugins as vst
    from acapella.ui import instrument_picker as ip

    studio = make(tmp_path)
    picker = ip.InstrumentPicker(studio, None)
    from PySide6.QtWidgets import QListWidgetItem

    item = QListWidgetItem("Fancy Synth")
    item.setData(ip.ROLE_PATH, "C:/x/Fancy Synth.vst3")
    picker.list.addItem(item)
    picker.list.setCurrentItem(item)
    picker.vst.setChecked(True)
    warned = []
    monkeypatch.setattr(ip.QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    monkeypatch.setattr(vst, "test_instrument", lambda path, state="": ("failed", "it is 32-bit"))
    picker._accept()
    assert warned == ["it is 32-bit"] and picker.result() != picker.DialogCode.Accepted
    monkeypatch.setattr(vst, "test_instrument", lambda path, state="": ("ok", "plays"))
    picker._accept()
    track = studio.project.track_by_id(picker.track_id)
    assert track.instrument.kind == "vst3" and track.instrument.plugin_name == "Fancy Synth"
    assert track.name == "Fancy Synth"


def test_ctrl_k_and_the_song_menu_open_the_cowriter(tmp_path, app):
    """The old Co-writer and Harmonize dialogs are retired: their commands open the co-writer panel."""
    from acapella.ui.main_window import MainWindow

    studio = make(tmp_path)
    window = MainWindow(studio)
    commands = {name: action for name, action, _tip in window._palette_commands()}
    co = next(a for n, a in commands.items() if n.endswith("Co-writer"))
    harm = next(a for n, a in commands.items() if n.endswith("Harmonize selection"))
    part = next(p for p in studio.project.score.parts if p.notes)
    window.note_editor.show_track(next(t.id for t in studio.project.tracks if t.part_id == part.id))
    co.trigger()
    # One Co-writer, in the right-hand panel, on the selected notes.
    assert window.tabs.currentWidget() is window.note_editor and window.cowriter_dock is not None
    assert window.note_editor.cowriter is window.cowriter_dock.widget()
    assert window.note_editor.cowriter.scope == "notes"
    window.note_editor.canvas.selected = {n.id for n in part.notes[:5]}
    harm.trigger()
    panel = window.note_editor.cowriter
    assert panel.intent == "harmonize" and len(panel.suggestions) >= 2
    assert all(window._palette_commands()[i][2] for i in range(len(window._palette_commands()))
               if window._palette_commands()[i][0].endswith(("Co-writer", "Harmonize selection")))
    panel.discard()
    studio.shutdown()


def test_one_cowriter_switches_between_selected_notes_and_a_whole_section(tmp_path, app):
    """The Notes tab's Co-writer and the right panel's are one panel: a switch chooses what the ideas are for."""
    from acapella.ui.main_window import MainWindow

    studio = make(tmp_path)
    window = MainWindow(studio)
    part = next(p for p in studio.project.score.parts if p.notes)
    window.note_editor.show_track(next(t.id for t in studio.project.tracks if t.part_id == part.id))
    window.note_editor.canvas.selected = {n.id for n in part.notes[:5]}
    window.note_editor.cowriter_toggle.click()                  # the Notes toolbar's ✦ Co-writer
    panel = window.cowriter_dock.widget()
    assert panel.scope == "notes" and panel.scope_buttons["notes"].isChecked()
    assert panel.run("harmonize") and panel.suggestions
    panel.set_scope("section")                                  # Whole section: the notes' ideas are dropped
    assert panel.scope == "section" and not panel.suggestions and panel.scope_buttons["section"].isChecked()
    window._arrange_cowriter("harmonize")                       # Song > Co-writer on a whole section
    assert window.cowriter_dock.widget() is panel and panel.scope == "section"
    panel.discard()
    assert "3 ideas" not in panel.status.text()                 # no stale "3 ideas… Accept adds…"
    studio.shutdown()
