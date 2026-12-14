"""The 2026-09-23 review: the dialogs' share.

Every test here failed before its fix. The theme running through them is the
promise a modal dialog makes by having a Cancel button labelled "Close without
changing anything": nothing may reach the project until OK, and what OK does has
to be one undo step. Two of these were data loss -- Song settings moved tempo
changes and whole songs on its own -- so they are asserted on the project's own
serialisation being byte-identical, not on a spot check of a few fields.

The export tests assert what actually went wrong: that the render no longer
happens inside the button's click, and that the progress bar reaches the screen
while it is still running. No wall-clock number is asserted anywhere.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from acapella.core.timebase import TempoEvent  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.dialogs import (  # noqa: E402
    AudioSettingsDialog, ExportDialog, MidiImportDialog, SongSettingsDialog,
    SongStartDialog,
)
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import sing_part  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path, qt_app):
    made = make(tmp_path)
    yield made
    made.engine.close()


def steps(studio) -> int:
    return len(studio.session._undo)


def note_beats(studio) -> list[float]:
    return sorted(n.start_beat for p in studio.project.score.parts for n in p.notes)


def tempo_events(studio) -> list[tuple[float, float]]:
    tm = studio.project.score.tempo_map
    return [(round(e.beat, 6), e.bpm) for e in tm.events]


def spin(qt_app, until, limit: int = 2000) -> bool:
    """Turn the event loop until ``until()`` holds, or give up.

    Not a timing assertion: the tests below only ever ask whether something
    happened at all, and this is how a queued cross-thread signal gets to be
    delivered inside a test that runs no event loop of its own.
    """
    for _ in range(limit):
        if until():
            return True
        qt_app.processEvents()
        time.sleep(0.002)
    return bool(until())


# ==========================================================================
# F74  Song settings round-tripped the tempo map through bar numbers, so
#      opening it and pressing OK moved any change that was not on a bar line
# ==========================================================================
def test_pressing_ok_without_editing_anything_changes_nothing(studio, qt_app):
    """The strongest form of the promise: OK on an untouched dialog is a no-op.

    A tempo change at beat 5.0 is bar 2 beat 2 in 4/4. The table has a column
    for the bar and none for the beat inside it, so rebuilding the map from what
    it shows put the change back on the bar line -- beat 4.0 -- which is a beat
    of drift against recordings that did not move.
    """
    tm = studio.project.score.tempo_map
    tm.events = [TempoEvent(0.0, 120.0), TempoEvent(5.0, 90.0)]
    before = studio.session.snapshot()
    depth = steps(studio)
    was_dirty = studio.session.dirty

    dialog = SongSettingsDialog(studio)
    assert dialog.tempo_rows() == [(0, 120.0), (1, 90.0)], "both rows read as bars"
    dialog._apply()

    assert studio.session.snapshot() == before, "OK wrote something"
    assert steps(studio) == depth, "and pushed an undo step for it"
    assert studio.session.dirty == was_dirty, "and the autosave will write it out"
    dialog.close()


def test_moving_bar_one_does_not_move_the_music(studio, qt_app):
    """The note under that box: "this moves the bar lines, not the music".

    _apply set the origin first and then re-placed every tempo change against
    it, so a change at beat 8.0 -- 4.0 s into the recording -- became beat 10.0,
    5.0 s in, while the audio stayed where it was.
    """
    tm = studio.project.score.tempo_map
    tm.events = [TempoEvent(0.0, 120.0), TempoEvent(8.0, 90.0)]
    when = tm.beat_to_time(8.0)

    dialog = SongSettingsDialog(studio)
    dialog.bar_origin.setValue(2.0)
    dialog._apply()

    # Nothing is ever before bar 1: the song moves two beats later so beat 2 starts a bar, and the tempo
    # change moves with the music instead of being re-placed against a new bar grid.
    tm = studio.project.score.tempo_map
    assert tm.bar_origin_beat == 0.0
    assert tempo_events(studio) == [(0.0, 120.0), (10.0, 90.0)]
    assert tm.beat_to_time(10.0) == pytest.approx(when + 1.0)
    dialog.close()


def test_a_pickup_song_gains_no_extra_tempo_event(studio, qt_app):
    """With the origin past 0, bar 1 is not beat 0, so rebuilding the map from
    bar numbers also inserted a duplicate opening event on every OK."""
    tm = studio.project.score.tempo_map
    tm.events = [TempoEvent(0.0, 120.0), TempoEvent(10.0, 90.0)]
    tm.bar_origin_beat = 2.0

    dialog = SongSettingsDialog(studio)
    dialog._apply()

    # The old pickup layout becomes bar 1 on beat 0: everything moved by the same two beats, one opening event.
    assert tempo_events(studio) == [(0.0, 120.0), (12.0, 90.0)]
    assert studio.project.score.tempo_map.bar_origin_beat == 0.0
    dialog.close()


def test_editing_the_tables_still_rewrites_the_map(studio, qt_app):
    """The fix must not turn into "never writes": a real edit still applies."""
    dialog = SongSettingsDialog(studio)
    dialog.tempo.cellWidget(0, 1).setValue(110.0)
    dialog._add_tempo_row(9, 70.0)
    dialog.metre.cellWidget(0, 1).setValue(3)
    dialog._apply()

    tm = studio.project.score.tempo_map
    assert tm.bpm_at(0.0) == pytest.approx(110.0)
    assert tm.bpm_at(tm.bar_to_beat(8) + 0.1) == pytest.approx(70.0)
    assert tm.beats_per_bar(0) == pytest.approx(3.0)
    dialog.close()


def test_removing_a_tempo_row_counts_as_an_edit(studio, qt_app):
    """"Edited" has to mean the rows differ, not that a spin box was touched."""
    tm = studio.project.score.tempo_map
    tm.events = [TempoEvent(0.0, 120.0), TempoEvent(tm.bar_to_beat(4), 90.0)]

    dialog = SongSettingsDialog(studio)
    assert dialog.tempo.rowCount() == 2
    dialog._remove_last(dialog.tempo)
    dialog._apply()

    assert tempo_events(studio) == [(0.0, 120.0)]
    dialog.close()


def test_a_tempo_change_inside_a_bar_is_named(studio, qt_app):
    """It cannot be shown in a bar-number column, so it is spelled out instead."""
    tm = studio.project.score.tempo_map
    tm.events = [TempoEvent(0.0, 120.0), TempoEvent(5.0, 90.0)]

    dialog = SongSettingsDialog(studio)
    assert not dialog.tempo_note.isHidden()
    assert "2.2.000" in dialog.tempo_note.text(), dialog.tempo_note.text()
    dialog.close()

    tm.events = [TempoEvent(0.0, 120.0), TempoEvent(tm.bar_to_beat(2), 90.0)]
    on_the_line = SongSettingsDialog(studio)
    assert on_the_line.tempo_note.text() == ""
    assert on_the_line.tempo_note.isHidden(), "an empty line still takes up room"
    on_the_line.close()


# ==========================================================================
# F75  "The song has a lead-in..." shifted the whole song immediately, and
#      Cancel could not undo it
# ==========================================================================
def lead_in_button(dialog) -> QPushButton:
    return next(b for b in dialog.findChildren(QPushButton) if "lead-in" in b.text())


def choose_lead_in(dialog, monkeypatch, beats: int, *, pad: bool) -> None:
    """Click "The song has a lead-in...", fill the sub-dialog in and press OK."""
    from PySide6.QtWidgets import QDialog

    def auto_exec(self):
        self.lead.setValue(beats)
        (self.pad if pad else self.keep).setChecked(True)
        self._apply()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SongStartDialog, "exec", auto_exec)
    lead_in_button(dialog).click()


def test_the_lead_in_writes_nothing_until_ok(studio, qt_app, monkeypatch):
    """Byte-identical after Cancel.

    The sub-dialog called set_song_start for itself, and with "add silence in
    front" that moved every note, clip, take, section, marker, drum placement and
    automation point -- before the outer Cancel, labelled "Close without changing
    anything", had been offered at all.
    """
    add_audio(studio, sing_part(0, 0.0))
    before = studio.session.snapshot()
    depth = steps(studio)
    was_dirty = studio.session.dirty

    dialog = SongSettingsDialog(studio)
    choose_lead_in(dialog, monkeypatch, 2, pad=True)

    assert studio.session.snapshot() == before, "the sub-dialog wrote to the project"
    assert "silence goes in front" in dialog.start_pending.text(), "and said nothing"

    dialog.reject()
    assert studio.session.snapshot() == before
    assert steps(studio) == depth
    assert studio.session.dirty == was_dirty, "a cancelled dialog dirtied the session"
    dialog.close()


def test_the_lead_in_is_applied_by_ok(studio, qt_app, monkeypatch):
    """Deferring it must not lose it: OK does what the sub-dialog used to do."""
    add_audio(studio, sing_part(0, 2.0))
    notes = note_beats(studio)
    depth = steps(studio)

    dialog = SongSettingsDialog(studio)
    choose_lead_in(dialog, monkeypatch, 2, pad=True)
    assert note_beats(studio) == notes, "nothing may move before OK"
    dialog._apply()

    moved = note_beats(studio)
    assert moved != notes, "the lead-in never reached the song"
    assert studio.project.score.tempo_map.bar_origin_beat == pytest.approx(0.0)
    assert steps(studio) == depth + 1, "one gesture, one undo step"
    assert studio.undo()
    assert note_beats(studio) == notes
    dialog.close()


def test_leaving_the_song_where_it_is_only_fills_in_the_box(studio, qt_app,
                                                           monkeypatch):
    """The other answer moves nothing at all -- it is a bar origin and no more."""
    add_audio(studio, sing_part(0, 4.0))
    notes = note_beats(studio)
    first = studio.first_music_beat()

    dialog = SongSettingsDialog(studio)
    choose_lead_in(dialog, monkeypatch, 2, pad=False)

    assert dialog.bar_origin.value() == pytest.approx(first + 2.0)
    assert dialog.start_pending.text() == "", "nothing is pending; the box says it all"
    assert dialog.start_pending.isHidden()
    dialog._apply()

    # Nothing may come before bar 1, so the song moves: the beat after the two lead-in beats lands on a bar
    # line and the lead-in ends bar 1.
    tm = studio.project.score.tempo_map
    assert tm.bar_origin_beat == 0.0
    shift = note_beats(studio)[0] - notes[0]
    assert note_beats(studio) == [b + shift for b in notes]
    assert tm.beat_to_bar(first + shift + 2.0)[1] == pytest.approx(0.0)
    dialog.close()


def test_the_song_start_dialog_still_applies_on_its_own(studio, qt_app):
    """Song > Where the song starts has no outer OK to wait for."""
    add_audio(studio, sing_part(0, 0.0))
    notes = note_beats(studio)
    depth = steps(studio)

    dialog = SongStartDialog(studio)
    dialog.lead.setValue(2)
    dialog.pad.setChecked(True)
    dialog._apply()

    assert note_beats(studio) != notes
    assert steps(studio) == depth + 1
    dialog.close()


# ==========================================================================
# F87  Song settings' OK was three undo steps
# ==========================================================================
def test_song_settings_ok_is_one_undo_step(studio, qt_app):
    """One click, one Ctrl+Z. It was set_bar_origin, set_tempo_map and set_key,
    each its own step, so the first Ctrl+Z put only the key back."""
    score = studio.project.score
    was = (score.key_root, score.key_mode, score.tempo_map.bpm_at(0.0),
           score.tempo_map.bar_origin_beat)
    depth = steps(studio)

    dialog = SongSettingsDialog(studio)
    dialog.bar_origin.setValue(1.0)
    dialog.tempo.cellWidget(0, 1).setValue(132.0)
    dialog.key_root.setCurrentIndex((was[0] + 5) % 12)
    dialog._apply()

    score = studio.project.score
    assert steps(studio) == depth + 1
    assert (score.tempo_map.bpm_at(0.0), score.tempo_map.bar_origin_beat) == (
        pytest.approx(132.0), 0.0)

    assert studio.undo()
    score = studio.project.score
    assert (score.key_root, score.key_mode, score.tempo_map.bpm_at(0.0),
            score.tempo_map.bar_origin_beat) == was
    dialog.close()


# ==========================================================================
# F80  The export froze the window, and the bar read 100% after a failure
# ==========================================================================
class _FakeResult:
    """What Studio.export_mix returns, as far as the dialog is concerned."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.duration = 12.0

    class levels:
        @staticmethod
        def summary() -> str:
            return "peak -1.0 dB"


class _BlockingExport:
    """A render that reports progress and then waits to be let finish."""

    def __init__(self, fractions=(0.2, 0.4, 0.6)) -> None:
        self.fractions = fractions
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread_name = ""

    def __call__(self, path, section=None, subtype="PCM_24", progress=None):
        self.thread_name = threading.current_thread().name
        self.started.set()
        for fraction in self.fractions:
            progress(fraction, f"rendering {int(fraction * 100)}%")
        assert self.release.wait(20.0), "the test never released the export"
        return _FakeResult(Path(path))


@pytest.fixture
def export_dialog(studio, qt_app):
    add_audio(studio, sing_part(0, 0.0))
    dialog = ExportDialog(studio)
    dialog.show()
    qt_app.processEvents()
    yield dialog
    dialog._set_running(False)
    dialog.close()


def test_the_render_does_not_happen_inside_the_click(studio, qt_app, export_dialog):
    """The whole window stopped repainting for the length of the render: a
    four-minute song at 192 kHz with the progress bar frozen at whatever it
    showed when the click happened, and Windows marking the window Not
    Responding. Measured on the old code: a 604 ms render turned the 10 ms
    heartbeat timer 0 times."""
    export = _BlockingExport()
    studio.export_mix = export
    export_dialog.run.click()

    assert export_dialog.running, "the click did the render itself"
    assert export.started.wait(5.0)
    assert not export_dialog.run.isEnabled(), "Export stays clickable"
    assert not export_dialog.close_button.isEnabled(), "Close stays clickable"
    assert export.thread_name != threading.main_thread().name

    # The bar reaches the screen *while* the render is still going -- the thing
    # that could not happen when the event loop was blocked.
    assert spin(qt_app, lambda: export_dialog.progress.value() == 60)
    assert export_dialog.running
    assert "rendering 60%" in export_dialog.status.text()

    export.release.set()
    assert spin(qt_app, lambda: not export_dialog.running)
    assert export_dialog.progress.value() == 100
    assert "Wrote" in export_dialog.status.text()
    assert export_dialog.run.isEnabled() and export_dialog.close_button.isEnabled()


def test_a_second_click_does_not_start_a_second_render(studio, qt_app, export_dialog):
    started = []

    def counting_export(path, section=None, subtype="PCM_24", progress=None):
        started.append(path)
        time.sleep(0.05)
        return _FakeResult(Path(path))

    studio.export_mix = counting_export
    export_dialog.run.click()
    export_dialog._export()                     # as a stray Return would
    assert spin(qt_app, lambda: not export_dialog.running)
    assert len(started) == 1


def test_a_failed_export_leaves_an_honest_bar(studio, qt_app, export_dialog):
    """The old finally clause set 100 whatever happened, so a full bar sat
    beside "Export failed: no space left on device"."""
    def failing_export(*args, **kwargs):
        raise RuntimeError("no space left on device")

    studio.export_mix = failing_export
    export_dialog.progress.setValue(40)
    export_dialog.run.click()

    assert spin(qt_app, lambda: not export_dialog.running)
    assert export_dialog.progress.value() == 0, "a failed export is not 100% done"
    assert export_dialog.status.text() == "Export failed: no space left on device"
    assert export_dialog.run.isEnabled() and export_dialog.close_button.isEnabled()


def test_the_dialog_cannot_be_closed_under_a_running_render(studio, qt_app,
                                                            export_dialog):
    """The worker's signals are bound to this dialog, so letting it be destroyed
    mid-render is a crash rather than a cancelled export."""
    export = _BlockingExport()
    studio.export_mix = export
    export_dialog.run.click()
    assert export.started.wait(5.0)

    export_dialog.reject()                      # Escape, or the disabled Close
    assert export_dialog.isVisible() and export_dialog.running
    export_dialog.close()
    assert export_dialog.isVisible() and export_dialog.running

    export.release.set()
    assert spin(qt_app, lambda: not export_dialog.running)
    export_dialog.reject()
    assert not export_dialog.isVisible()


def test_stems_go_through_the_same_worker(studio, qt_app, export_dialog):
    seen = {}

    def stems(folder, subtype="PCM_24", progress=None):
        seen["thread"] = threading.current_thread().name
        progress(0.5, "half way")
        return ["a.wav", "b.wav"]

    studio.export_stems = stems
    export_dialog.stems.setChecked(True)
    export_dialog.run.click()

    assert spin(qt_app, lambda: not export_dialog.running)
    assert seen["thread"] != threading.main_thread().name
    assert "2 stems" in export_dialog.status.text()


# ==========================================================================
# F84  "Test buffer sizes" picked the best block and then put the old one back
# ==========================================================================
def test_the_buffer_test_keeps_its_pick(studio, qt_app):
    """The trailing _populate() re-read settings.block_size -- which still held
    the combo's old value -- so the combo flicked to 128 and back to 512."""
    studio.project.settings.block_size = 512
    studio.tune_buffer = lambda **_kw: [
        {"block": 64, "ok": False},
        {"block": 128, "ok": True, "round_trip_ms": 6.1, "jitter_ms": 0.2, "xruns": 0},
        {"block": 512, "ok": True, "round_trip_ms": 20.0, "jitter_ms": 0.3, "xruns": 0},
    ]

    dialog = AudioSettingsDialog(studio)
    assert dialog.block.currentData() == 512
    dialog._tune()
    assert spin(qt_app, lambda: "Picked" in dialog.tune_result.text())   # runs off the UI thread

    assert dialog.block.currentData() == 128, "the recommendation was thrown away"
    assert "Picked 128 frames" in dialog.tune_result.text()
    assert dialog.tune_button.isEnabled()

    dialog._write_back()                        # what OK does
    assert studio.project.settings.block_size == 128
    dialog.close()


def test_the_buffer_test_leaves_the_combo_alone_when_nothing_was_clean(studio,
                                                                      qt_app):
    studio.project.settings.block_size = 512
    studio.tune_buffer = lambda **_kw: [
        {"block": 64, "ok": False},
        {"block": 128, "ok": True, "round_trip_ms": 6.1, "jitter_ms": 0.2, "xruns": 3},
    ]

    dialog = AudioSettingsDialog(studio)
    dialog._tune()
    assert spin(qt_app, lambda: dialog.tune_button.isEnabled())          # runs off the UI thread

    assert dialog.block.currentData() == 512
    assert "Picked" not in dialog.tune_result.text()
    dialog.close()


# ==========================================================================
# F79  The MIDI import dialog's "Create sections from markers" checkbox
#      (this half: the dialog answers for it by name)
# ==========================================================================
def test_the_import_dialog_answers_for_its_checkboxes(tmp_path, qt_app):
    dialog = MidiImportDialog(satb_multitrack(tmp_path / "satb.mid"))
    assert dialog.make_sections() is True
    assert dialog.apply_presets() is True

    dialog.sections.setChecked(False)
    dialog.presets.setChecked(False)
    assert dialog.make_sections() is False
    assert dialog.apply_presets() is False
    dialog.close()
