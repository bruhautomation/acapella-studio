"""Regressions for the window-and-panels review: the shell fixes.

Every test here failed before the fix it covers. They drive the real widgets
offscreen -- the menu actions, the close path, the mixer's own signals -- rather
than calling Studio, because each defect lived in the wiring between the two.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from acapella.core.model import PitchMode, WorkStatus  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.inspector import SONG_KEY_ENTRY  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    studio = Studio(Session.new("Shell fixes"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Shell fixes")

    win = MainWindow(studio)
    win.resize(1600, 900)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def menu_action(window, menu_title: str, fragment: str):
    for entry in window.menuBar().actions():
        if entry.text().replace("&", "") != menu_title:
            continue
        for action in entry.menu().actions():
            if fragment in action.text().replace("&", ""):
                return action
    raise AssertionError(f"no {menu_title} > ...{fragment}")


# ---------------------------------------------------------------------------
# F73 -- closing during a take
# ---------------------------------------------------------------------------
def arm_a_fake_take(studio, tmp_path):
    """Make Record produce a take without touching an audio device."""
    from acapella.audio.engine import RecordResult

    studio.project.tracks[0].armed = True
    studio.audio.ready = True
    studio.project.settings.count_in_bars = 0
    raw = studio.session.audio_dir / "raw-probe.wav"
    sf.write(str(raw), np.full(SR // 2, 0.3, np.float32), SR, subtype="FLOAT")
    studio.engine.start_record = lambda path, frame, **kw: None
    studio.engine.stop_record = lambda: RecordResult(
        path=raw, start_frame=0, frames=SR // 2, sample_rate=SR, channels=1,
        latency_samples=0, input_name="Probe",
    )
    studio.engine.stop = lambda: None


def test_closing_during_a_take_keeps_the_recording(window, tmp_path, monkeypatch):
    """F73: shutdown() finished the take after the save, so it was lost."""
    studio = window.studio
    # Finishing the take makes the song unsaved again, so the way out really
    # does ask -- and the answer is Save.
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Save
    )
    arm_a_fake_take(studio, tmp_path)
    window._toggle_record()
    assert studio.recording, "the take has to be open for this to mean anything"

    # The autosave has caught up, so nothing is 'unsaved' at the moment of close.
    studio.save_project()
    assert not studio.session.dirty

    window.close_take_prompt = lambda: "keep"
    window.take_prompt = lambda: "keep"
    window.close()
    QApplication.instance().processEvents()

    on_disk = json.loads(
        (studio.session.folder / "song.acap").read_text(encoding="utf-8")
    )
    assert len(on_disk["takes"]) == 1, "the take must be in the saved song"
    assert len(on_disk["clips"]) == 1
    reopened = Session.open(studio.session.folder)
    assert len(reopened.project.takes) == 1
    assert len(reopened.project.clips) == 1


def test_closing_during_a_take_can_be_cancelled(window, tmp_path, monkeypatch):
    """F73: closeEvent never noticed an open take, so it could not offer."""
    studio = window.studio
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Discard
    )
    arm_a_fake_take(studio, tmp_path)
    window._toggle_record()
    window.close_take_prompt = lambda: "cancel"
    window.close()
    assert window.isVisible(), "Cancel must keep the window and the take"
    assert studio.recording
    window.close_take_prompt = lambda: "discard"
    window.take_prompt = lambda: "keep"
    window.close()
    QApplication.instance().processEvents()
    assert not studio.project.takes, "Discard throws the take away"


# ---------------------------------------------------------------------------
# F77 -- a save that fails
# ---------------------------------------------------------------------------
def break_saving(studio, monkeypatch):
    def boom(*_a, **_kw):
        raise OSError("[WinError 3] The system cannot find the path specified")

    monkeypatch.setattr(studio, "save_project", boom)


def test_a_failed_save_is_reported_and_returns_false(window, monkeypatch):
    """F77: the exception escaped the menu slot and nothing was said."""
    shown = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda parent, title, text, *a, **kw: shown.append((title, text)) or 0,
    )
    break_saving(window.studio, monkeypatch)
    assert window._save_project() is False
    assert shown and shown[0][0] == "Could not save"
    assert "NOT saved" in shown[0][1]


def test_a_failed_save_cancels_the_close_instead_of_throwing(window, monkeypatch):
    """F77: _confirm_discard's Save branch could never come back False, so the
    OSError escaped closeEvent through PySide's override boundary."""
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **kw: 0)
    monkeypatch.setattr(
        QMessageBox, "question",
        lambda *a, **kw: QMessageBox.StandardButton.Save,
    )
    break_saving(window.studio, monkeypatch)
    window.studio.session._dirty = True
    assert window._confirm_discard() is False
    window.close()                       # must not raise
    assert window.isVisible(), "a song that would not save must not be closed"
    window.studio.session._dirty = False


# ---------------------------------------------------------------------------
# F14 / F85 -- data loss the user was never told about
# ---------------------------------------------------------------------------
def test_a_project_opened_from_a_backup_says_so(window, monkeypatch):
    """F14: Session.recovered_from had no reader anywhere in the app."""
    shown = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda parent, title, text, *a, **kw: shown.append((title, text)) or 0,
    )
    session = window.studio.session
    session.recovered_from = session.backup_dir / "song-20260101-120000.acap"
    window._refresh_all()
    QApplication.instance().processEvents()
    assert shown, "a recovered project must say the word backup"
    assert "backup" in shown[0][1].lower()
    assert "backup" in window.statusBar().currentMessage().lower()


def test_a_command_line_project_that_will_not_open_is_reported(qt_app, tmp_path,
                                                              monkeypatch):
    """F85: build_app printed to a stderr the shipped launcher does not have."""
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    from acapella.ui import app as app_module

    broken = tmp_path / "Broken.acapproj"
    broken.mkdir()
    (broken / "song.acap").write_text("{not json", encoding="utf-8")

    shown = []
    monkeypatch.setattr(
        QMessageBox, "critical",
        lambda parent, title, text, *a, **kw: shown.append((title, text)) or 0,
    )
    _app, win = app_module.build_app(["acapella", str(broken)])
    qt_app.processEvents()
    win._timer.stop()
    win.studio.engine.close()
    win.studio.session._dirty = False
    win.close()
    assert shown, "the failure has to reach the user"
    assert "Broken.acapproj" in shown[0][1]


# ---------------------------------------------------------------------------
# F78 / F107 -- shortcuts claimed twice
# ---------------------------------------------------------------------------
def test_no_menu_key_is_claimed_twice(window):
    """F78/F107: two actions on one key make Qt trigger neither."""
    assert window.duplicate_shortcuts() == {}


def test_save_as_and_the_notes_tab_keep_their_keys(window, monkeypatch):
    fired = []
    monkeypatch.setattr(window, "_save_project_as", lambda: fired.append("save as") or True)
    save_as = menu_action(window, "File", "Save as")
    assert save_as.shortcut().toString() == "Ctrl+Shift+S"
    split = menu_action(window, "Sections", "Split at the playhead")
    assert split.shortcut().toString() != "Ctrl+Shift+S"
    notes = menu_action(window, "Tracks", "Edit this track's notes")
    assert notes.shortcut().toString() == "Ctrl+M"
    assert notes.isEnabled(), "Ctrl+M opens the Notes tab with or without a part"
    view_notes = menu_action(window, "View", "Edit the notes of this track")
    assert view_notes.shortcut().isEmpty(), "the duplicate entry keeps no key"


# ---------------------------------------------------------------------------
# F81 / F102 / F82 -- refresh storms
# ---------------------------------------------------------------------------
def test_a_project_event_does_not_rebuild_the_mixer(window, monkeypatch):
    """F81/F102: _refresh_all destroyed and rebuilt every channel strip."""
    rebuilds = []
    monkeypatch.setattr(
        type(window.mixer), "rebuild",
        lambda self: rebuilds.append(1),
    )
    strips = dict(window.mixer.strips)
    window._on_studio_event("project")
    assert rebuilds == [], "the channel set did not change, so nothing to rebuild"
    assert window.mixer.strips == strips, "the same strip widgets are still there"


def test_a_project_event_does_not_rebuild_the_fx_slots(window):
    """F81/F102: every SlotWidget (and every EqEditor) was recreated."""
    from acapella.fx import presets

    track = window.studio.project.tracks[0]
    track.fx = presets.TRACK_PRESETS["Lead vocal"]()
    window.fx_rack.set_target("track", track.id)
    widgets = list(window.fx_rack._slot_widgets)
    assert widgets, "the fixture needs a chain for this to mean anything"

    window._on_studio_event("project")
    assert window.fx_rack._slot_widgets == widgets, "same widgets, re-read in place"

    # A chain that really changed still rebuilds.
    track.fx.slots.pop()
    window.fx_rack.refresh()
    assert len(window.fx_rack._slot_widgets) == len(widgets) - 1


def test_the_fx_rack_re_reads_a_slot_after_an_undo(window):
    """The fingerprint may only skip the rebuild if the values still follow the
    project -- an undo replaces every model object."""
    from acapella.fx import presets

    track = window.studio.project.tracks[0]
    track.fx = presets.TRACK_PRESETS["Lead vocal"]()
    window.fx_rack.set_target("track", track.id)
    slot = track.fx.slots[0]
    key = next(iter(slot.params))
    widget = window.fx_rack._slot_widgets[0]

    before = float(slot.params[key])
    shown_before = widget.controls[key].value()      # the slider's own rounding
    window.studio.session.begin("probe")
    slot.params[key] = before * 0.5 if before else 1.0
    window.studio.session.commit("fx")
    window.studio.undo()
    QApplication.instance().processEvents()

    fresh = window.studio.project.track_by_id(track.id).fx.slots[0]
    assert window.fx_rack._slot_widgets[0] is widget, "not rebuilt"
    assert widget.slot is fresh, "but pointed at the restored slot"
    assert widget.controls[key].value() == pytest.approx(shown_before)


def test_one_fader_notch_refreshes_only_what_shows_a_fader(window):
    """F82: a notch ran the arrangement, workflow, sections, mixer and takes."""
    seen = []
    for name, panel in (("arrangement", window.arrangement),
                        ("sections", window.sections),
                        ("mixer", window.mixer)):
        panel.refresh = lambda _name=name: seen.append(_name)
    strip = window.mixer.strips[window.studio.project.tracks[0].id]
    strip.fader.setValue(-120)
    QApplication.instance().processEvents()
    assert seen == [], f"a fader notch refreshed {seen}"
    assert window.studio.project.tracks[0].gain_db == pytest.approx(-12.0)


def test_mute_still_refreshes_the_panels_that_show_it(window):
    """The lighter signal must not swallow a structural change."""
    seen = []
    window.arrangement.refresh = lambda: seen.append("arrangement")
    strip = window.mixer.strips[window.studio.project.tracks[0].id]
    strip.mute.setChecked(True)
    QApplication.instance().processEvents()
    assert "arrangement" in seen


# ---------------------------------------------------------------------------
# F52 / F101 -- the waveform peak cache
# ---------------------------------------------------------------------------
def test_a_finished_render_keeps_the_waveform_peaks(window):
    """F52/F101: peaks come from the raw take, which a render cannot change."""
    calls = []
    window.arrangement.lanes.invalidate_peaks = lambda clip_id=None: calls.append(clip_id)
    window._on_studio_event("render-finished")
    assert calls == [], "a render does not change any clip's source audio"


# ---------------------------------------------------------------------------
# F83 -- the selected section after a delete
# ---------------------------------------------------------------------------
def test_deleting_the_selected_section_moves_every_view(window, monkeypatch):
    """F83: the arrangement, the Takes panel and the render focus kept the
    deleted section's id, so the Takes tab went empty and stayed empty."""
    studio = window.studio
    sections = studio.project.ordered_sections()
    assert len(sections) >= 2, "need a neighbour to land on"
    doomed = sections[-1]
    window._section_selected(doomed.id)
    assert window.arrangement.lanes.selected_section == doomed.id

    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes
    )
    window._delete_section()
    QApplication.instance().processEvents()

    landed = window.transport.selected_section_id()
    assert landed and landed != doomed.id
    assert window.arrangement.lanes.selected_section == landed
    section = studio.project.section_by_id(landed)
    assert studio.focus_range == (section.start_beat, section.end_beat)


# ---------------------------------------------------------------------------
# F86 -- the FX rack's dead target
# ---------------------------------------------------------------------------
def test_the_fx_rack_lets_go_of_a_project_that_closed(window):
    """F86: the title named the old part and every editing path did nothing."""
    track = window.studio.project.tracks[0]
    window.fx_rack.set_target("track", track.id)
    window.studio.new_project()
    QApplication.instance().processEvents()

    assert window.fx_rack.chain() is not None, "a live chain, not a dead id"
    assert window.fx_rack.target_kind == "master"
    assert track.name not in window.fx_rack.title.text()
    window.fx_rack._add_builtin("highpass")
    assert len(window.studio.project.master.fx.slots) == 1
    window.studio.session._dirty = False


# ---------------------------------------------------------------------------
# F87 / F106 / F33 -- one gesture, one undo step
# ---------------------------------------------------------------------------
@pytest.fixture
def window_with_takes(window, tmp_path):
    studio = window.studio
    section = studio.project.ordered_sections()[0]
    for _ in range(2):
        clip = add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
        clip.section_id = section.id
    for take in studio.project.takes:
        take.section_id = section.id
    window._refresh_all()
    QApplication.instance().processEvents()
    return window


def test_a_tuning_preset_is_one_undo_step(window_with_takes):
    """F87/F106: set_correction then set_quantize was two steps, so one Ctrl+Z
    left correction on and quantize off -- a state no click can produce."""
    window = window_with_takes
    studio = window.studio
    clip = studio.project.clips[0]
    panel = window.pitch_editor.correction_panel      # the presets moved to the Pitch editor
    panel.set_clip(clip.id)
    depth = len(studio.session._undo)

    standard = next(p for p in panel.preset_buttons if p.text() == "Standard")
    standard.click()
    assert len(studio.session._undo) == depth + 1

    before = (clip.correction.enabled, clip.quantize.enabled)
    studio.undo()
    fresh = studio.project.clips[0]
    assert (fresh.correction.enabled, fresh.quantize.enabled) != before
    assert fresh.correction.enabled is False and fresh.quantize.enabled is False


def test_choosing_a_take_is_one_undo_step(window_with_takes):
    """F87/F33: choose_take then set_status was two, and the first Ctrl+Z put
    the board label back while leaving the new take audible."""
    window = window_with_takes
    studio = window.studio
    track = studio.project.tracks[0]
    section = studio.project.ordered_sections()[0]
    from acapella.ui.takes import TakesPanel

    takes = TakesPanel(studio)
    takes.set_context(track.id, section.id)
    assert takes.table.rowCount() >= 2
    depth = len(studio.session._undo)

    takes._choose_row(0, 0)
    QApplication.instance().processEvents()
    assert len(studio.session._undo) == depth + 1
    assert studio.project.status_of(section.id, track.id).status is WorkStatus.COMPED

    studio.undo()
    assert studio.project.status_of(section.id, track.id).status is not WorkStatus.COMPED


# ---------------------------------------------------------------------------
# F88 -- controls that cannot do anything
# ---------------------------------------------------------------------------
def test_menu_items_that_need_a_selection_are_greyed(window):
    """F88: nothing ever set an enabled state, so every slot failed silently. A song that has parts opens
    with the first one selected (else these were greyed with nothing saying why); with no parts at all
    they are greyed."""
    window._update_actions()
    assert window.arrangement.selected_track_id() == window.studio.project.tracks[0].id
    assert menu_action(window, "Tracks", "Duplicate this track").isEnabled()
    assert not menu_action(window, "Edit", "Redo").isEnabled()

    window.arrangement.lanes.selected_track = ""      # as with a song that has no parts
    window._update_actions()
    for fragment in ("Duplicate this track", "Move track up", "Delete this track",
                     "Show or hide"):
        assert not menu_action(window, "Tracks", fragment).isEnabled(), fragment


def test_the_clip_panel_is_dead_with_no_clip_selected(window):
    """F88: the preset row and the CLIP group stayed live, so dragging Clip
    gain moved its readout and changed nothing."""
    inspector = window.inspector
    inspector.set_clip("")
    assert not inspector.level_group.isEnabled()
    panel = window.pitch_editor.correction_panel
    panel.set_clip("")
    assert not panel.isEnabled(), "no clip: the presets and auto-tune controls are dead too"


# ---------------------------------------------------------------------------
# F89 -- pan positions that did not survive a refresh
# ---------------------------------------------------------------------------
def test_every_pan_position_survives_a_refresh(window):
    """F89: int(0.29 * 100) is 28, so six of the 201 positions went back one.

    The model value is set straight rather than through the slider: what is
    under test is the value's round trip out of the project and back into the
    handle, and a notch each through the undo stack and the renderer would make
    this a five-minute test of the wrong thing.
    """
    track = window.studio.project.tracks[0]
    strip = window.mixer.strips[track.id]
    lost = []
    for ticks in range(-100, 101):
        track.pan = ticks / 100.0
        strip.refresh()
        if strip.pan.value() != ticks:
            lost.append((ticks, strip.pan.value()))
    assert lost == []


def test_every_fader_position_survives_a_refresh(window):
    track = window.studio.project.tracks[0]
    strip = window.mixer.strips[track.id]
    lost = []
    for ticks in range(-600, 121):
        track.gain_db = ticks / 10.0
        strip.refresh()
        if strip.fader.value() != ticks:
            lost.append((ticks, strip.fader.value()))
    assert lost == []


# ---------------------------------------------------------------------------
# F90 -- the transport's SOURCE slider
# ---------------------------------------------------------------------------
def test_the_transport_blend_follows_a_strip(window):
    """F90: _refresh_light never refreshed the transport, and the blend path is
    the one that emits no "project"."""
    strip = window.mixer.strips[window.studio.project.tracks[0].id]
    strip.blend.setValue(0)
    QApplication.instance().processEvents()
    expected = int(round(window.studio.average_source_blend() * 100))
    assert window.transport.blend.value() == expected
    assert expected < 100, "the average has to have moved for this to mean anything"


# ---------------------------------------------------------------------------
# F76 / F108 -- fitting on a normal screen
# ---------------------------------------------------------------------------
def test_the_takes_hint_does_not_set_the_windows_minimum_width(window):
    """F76: one unwrapped sentence asked for 1452 px of window."""
    from acapella.ui.takes import TakesPanel

    assert TakesPanel(window.studio).minimumSizeHint().width() < 900


def test_the_transport_bar_does_not_set_the_windows_minimum_width(window):
    """F76/F108: the bar's row of fixed groups asked for 1796 px, which Qt made
    the window's floor -- wider than a 1366x768 or 1600x900 screen.

    The bar scrolls its own contents (``TransportBar.strip``), so what it
    insists on is room for Play/Stop/Record and the position readout; the rest
    scrolls into reach. Written against the bar rather than a holder in the
    window, because the widget with the problem is the one that solves it.
    """
    assert window.transport.minimumSizeHint().width() < 400, "the bar is still wide"
    assert window.transport.strip.widget().minimumSizeHint().width() > 1000, (
        "but its contents keep the width they want, so nothing is squeezed"
    )


def test_the_transport_keeps_its_height_when_nothing_scrolls(window):
    """The strip's scrollbar is 6 px inside a fixed-height bar, so the row that
    holds Play and Record never jumps as the bar becomes scrollable."""
    bar = window.transport
    tall = bar.height()
    window.resize(700, 800)                 # narrow enough that the strip scrolls
    window.show()
    assert bar.strip.horizontalScrollBar().maximum() > 0, "the bar should scroll here"
    assert bar.height() == tall


def test_the_window_is_never_moved_off_the_screen(window, qt_app):
    """F108: centring on the size we asked for put the left edge at -266."""
    screen = qt_app.primaryScreen()
    space = screen.availableGeometry()
    window._size_to_screen()
    assert window.x() >= space.left()
    assert window.y() >= space.top()


# ---------------------------------------------------------------------------
# F110 -- spin box sub-controls
# ---------------------------------------------------------------------------
def test_a_spin_boxs_arrows_do_not_sit_on_its_text(window):
    """F110: with no sub-control rule Qt laid the buttons side by side over the
    edit field, so the count-in box read "2 ba" with an arrow on the r."""
    from PySide6.QtWidgets import QStyle, QStyleOptionSpinBox

    box = window.transport.count_in
    option = QStyleOptionSpinBox()
    option.initFrom(box)
    option.rect = box.rect()
    style = box.style()

    def rect(which):
        return style.subControlRect(
            QStyle.ComplexControl.CC_SpinBox, option, which, box
        )

    field = rect(QStyle.SubControl.SC_SpinBoxEditField)
    up = rect(QStyle.SubControl.SC_SpinBoxUp)
    down = rect(QStyle.SubControl.SC_SpinBoxDown)
    assert not field.intersects(up), "the up arrow was drawn over the text"
    assert not up.intersects(down), "and the two arrows sat side by side"
    assert field.width() >= box.fontMetrics().horizontalAdvance(box.text())


# ---------------------------------------------------------------------------
# F112 -- Add effect below the fold
# ---------------------------------------------------------------------------
def test_adding_an_effect_scrolls_it_into_view(window):
    """F112: the new slot landed 743 px down a 454 px viewport with the
    scrollbar left at 0, so the panel looked unchanged."""
    from acapella.fx import presets

    track = window.studio.project.tracks[0]
    track.fx = presets.TRACK_PRESETS["Lead vocal"]()
    window.tabs.setCurrentWidget(window.fx_rack)
    window.fx_rack.set_target("track", track.id)
    # The rack is a device chain (left to right) under the Editor; a list (top to bottom) elsewhere.
    across = window.fx_rack.horizontal
    if across:
        window.fx_rack.scroll.setFixedWidth(500)
    else:
        window.fx_rack.scroll.setFixedHeight(180)
    QApplication.instance().processEvents()
    bar = (window.fx_rack.scroll.horizontalScrollBar() if across
           else window.fx_rack.scroll.verticalScrollBar())
    bar.setValue(0)

    window.fx_rack._add_builtin("eq")
    QApplication.instance().processEvents()

    widget = window.fx_rack._slot_widgets[-1]
    viewport = window.fx_rack.scroll.viewport()
    corner = widget.mapTo(viewport, widget.rect().topLeft())
    start, room = (corner.x(), viewport.width()) if across else (corner.y(), viewport.height())
    assert bar.maximum() > 0, "the chain has to be longer than the view"
    assert bar.value() == bar.maximum(), "the list scrolled to the new effect"
    assert start < room, "the effect just added must be on screen"


# ---------------------------------------------------------------------------
# F26 / F2 -- messages the renderer did not produce
# ---------------------------------------------------------------------------
def test_a_take_warning_reaches_the_status_bar(window):
    """F26: the next background render replaced the warning list with its own,
    so "this take came from the wrong input" was never shown."""
    window.studio.note_message("Soprano: input 4 was not available")
    window._tick()
    assert "input 4" in window.statusBar().currentMessage()
    assert window.studio.messages == [], "shown once, then forgotten"


def test_a_warning_reaches_the_render_label_at_once(window):
    window.studio.render_state.running = True
    window.studio.render_state.message = "rendering"
    # No processEvents: the "warning" event is delivered on this thread, and the
    # next _tick is what deliberately takes the message off the label and puts
    # it in the status bar.
    window.studio.note_message("autosave failed: disk full")
    assert "disk full" in window.render_label.text()
    assert "rendering" in window.render_label.text()
    window.studio.render_state.running = False


# ---------------------------------------------------------------------------
# F12 -- song mode stops at the end of the song
# ---------------------------------------------------------------------------
def test_song_mode_play_is_bounded(window):
    """F12: the window's Play passed no end, so the transport ran on through
    silence indefinitely. Studio.play bounds it now; this holds the window's
    side of it -- that Play still goes through the unbounded call."""
    studio = window.studio
    studio.audio.ready = True
    asked = []
    studio.engine.play = lambda start, stop: asked.append((start, stop))
    studio.project.settings.play_mode = "song"
    # With the metronome on, Play runs until Stop (tests/test_real_use_fixes.py); bounded without it.
    studio.project.settings.click_enabled = False
    window._toggle_play()
    assert asked, "Play has to reach the engine"
    _start, stop = asked[0]
    assert stop is not None and stop >= studio.song_end_frame()


# ---------------------------------------------------------------------------
# F25 -- the Inspector's scale row follows the song's key
# ---------------------------------------------------------------------------
def test_the_key_row_offers_the_songs_own_key(window_with_takes):
    """F25: the row showed "C" whatever key the song was in."""
    window = window_with_takes
    studio = window.studio
    studio.set_key(2, "minor")
    clip = studio.project.clips[0]
    window.pitch_editor.load(clip.id)
    panel = window.pitch_editor.correction_panel

    assert panel.scale_root.itemText(0) == f"{SONG_KEY_ENTRY} (Dm)"
    assert panel.scale_root.currentIndex() == 0, "a new clip follows"
    assert clip.correction.resolved_scale(
        studio.project.score.key_root, studio.project.score.key_mode
    ) == (2, "minor")

    # The label follows the song, not only a clip selection.
    studio.set_key(5, "major")
    window._refresh_all()
    assert panel.scale_root.itemText(0) == f"{SONG_KEY_ENTRY} (F)"


def test_picking_a_root_by_hand_stops_following_the_song(window_with_takes):
    window = window_with_takes
    studio = window.studio
    studio.set_key(2, "minor")
    clip = studio.project.clips[0]
    panel = window.pitch_editor.correction_panel
    panel.set_clip(clip.id)
    panel.pitch_mode.setCurrentIndex(panel.pitch_mode.findData(PitchMode.SCALE))
    panel.scale_root.setCurrentIndex(1 + 7)      # G

    fresh = studio.project.clip_by_id(clip.id)
    assert fresh.correction.scale_follows_song is False
    assert fresh.correction.scale_root == 7
    assert fresh.correction.resolved_scale(2, "minor") == (7, fresh.correction.scale_type)


# ---------------------------------------------------------------------------
# F57 -- the Return key in a text field
# ---------------------------------------------------------------------------
def test_a_plain_key_belongs_to_whatever_is_being_typed(window, qt_app):
    """F57: Stop holds Return as an application shortcut, so Return in the
    count-in box stopped the transport instead of committing the number."""
    box = window.transport.count_in
    box.setFocus(Qt.FocusReason.OtherFocusReason)
    qt_app.processEvents()
    event = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Return,
                      Qt.KeyboardModifier.NoModifier)
    handled = window.eventFilter(box, event)
    assert handled and event.isAccepted(), "the spin box needs Return"

    ctrl_s = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_S,
                       Qt.KeyboardModifier.ControlModifier)
    assert not window.eventFilter(box, ctrl_s), "Ctrl+S is still a command"


# ---------------------------------------------------------------------------
# Pitch shows the selected track's singing, and nothing else
# ---------------------------------------------------------------------------
def test_pitch_follows_the_selected_track_and_is_blank_without_audio(window_with_takes):
    """Open the lead's take in Pitch, then click a track with no recording: Pitch kept showing the
    lead's take (or loaded the lead's selected clip when the tab was opened) as if it were this
    track's. It must be blank, and say why."""
    window = window_with_takes
    project = window.studio.project
    lead = project.tracks[0]
    other = project.tracks[1]
    clip = next(c for c in project.clips if c.track_id == lead.id)
    window.arrangement._select_clip(clip.id)
    window._open_pitch_editor(clip.id)
    QApplication.instance().processEvents()
    assert window.pitch_editor.clip_id == clip.id

    window.arrangement._select_track(other.id)
    QApplication.instance().processEvents()
    assert window.pitch_editor.clip_id == ""
    assert other.name in window.pitch_editor.empty_hint.text()
    assert window.pitch_editor.plot_stack.currentWidget() is window.pitch_editor.empty_hint

    # Switching tabs away and back must not bring the lead's selected clip back.
    window.tabs.setCurrentWidget(window.note_editor)
    window.tabs.setCurrentWidget(window.pitch_editor)
    QApplication.instance().processEvents()
    assert window.pitch_editor.clip_id == ""

    # Back on the lead: its own take again.
    window.arrangement._select_track(lead.id)
    QApplication.instance().processEvents()
    assert window.pitch_editor.clip_id == clip.id
