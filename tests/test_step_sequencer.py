"""The step sequencer (core/rack.py, ui/step_sequencer.py) and the co-writer docked beside the
arrangement (ui/arrange_cowriter.py).

A step pattern's rows write ordinary notes into ordinary patterns, one per track: the piano roll
edits those same notes, the renderer and the live engine play them, and dropping the pattern into
the song paints one clip per track. Every gesture is one undo step. No audio device, no Claude.
"""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.core import rack as R  # noqa: E402
from acapella.core.model import Note, PartRole, Section  # noqa: E402
from acapella.dsp import patterns as P  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    st = Studio(Session.new("Steps"))
    st.add_track("Lead")
    st.add_instrument_track("Keys")
    chops = st.add_instrument_track("Chops")
    chops.instrument.kind = "sampler"
    yield st
    st.shutdown()


def rows(rk):
    return {r.name: r for r in rk.rows}


def cpu_clock():
    wall, cpu = time.perf_counter(), time.process_time()
    return lambda: min(time.perf_counter() - wall, time.process_time() - cpu)


# ----------------------------------------------------------------------------
# the rack: rows, steps, one source of truth
# ----------------------------------------------------------------------------
def test_a_new_pattern_has_the_kit_the_pads_and_each_instrument(studio):
    rk = R.create(studio)
    kinds = [(r.kind, r.name) for r in rk.rows]
    assert kinds[:4] == [("kit", "Kick"), ("kit", "Snare"), ("kit", "Hi-hat"), ("kit", "Open hat")]
    assert ("instrument", "Keys") in kinds
    pads = [r for r in rk.rows if r.kind == "pad"]
    assert [(r.pitch, r.name) for r in pads] == [(60, "Chops: Root")]     # a classic sampler: its root note
    assert rk.steps == 16 and R.length_beats(rk) == 4.0


def test_a_sliced_sampler_gives_a_row_per_slice(studio):
    """The vocal sampler (dsp/sampler.py) in slice mode: slice i is note pad_base + i."""
    from acapella.core.model import SamplerSlice

    chops = next(t for t in studio.project.tracks if t.name == "Chops")
    chops.instrument.sampler.mode = "slice"
    chops.instrument.sampler.slices = [SamplerSlice(start=i * 0.2, end=i * 0.2 + 0.2) for i in range(6)]
    names = [(c.pitch, c.name) for c in R.candidates(studio.project) if c.kind == "pad"]
    assert names[:3] == [(36, "Chops: Slice 1"), (37, "Chops: Slice 2"), (38, "Chops: Slice 3")]
    assert len(names) == 6
    rk = R.create(studio)
    assert [r.pitch for r in rk.rows if r.kind == "pad"] == [36, 37, 38, 39]   # four to start; + Row adds more


def test_steps_are_notes_in_patterns_the_piano_roll_opens_and_one_gesture_is_one_undo(studio):
    rk = R.create(studio)
    kick, keys = rows(rk)["Kick"], rows(rk)["Keys"]
    depth = len(studio.session._undo)
    assert R.set_steps(studio, rk.id, kick.id, [0, 4, 8, 12], True)          # a drag: one step
    assert len(studio.session._undo) == depth + 1
    kit = R.member(studio.project, rk, kick)
    assert kit.kind == "kit" and [(n.start_beat, n.pitch) for n in kit.notes] == [(0, 36), (1, 36), (2, 36), (3, 36)]
    R.set_steps(studio, rk.id, keys.id, [2], True)
    notes = R.member(studio.project, rk, keys)
    assert notes.kind == "notes" and notes.notes[0].start_beat == 0.5 and notes.notes[0].pitch == keys.pitch
    # the piano roll edits the same notes: the grid sees it
    notes.notes[0].pitch = 67
    assert R.cells(studio.project, rk, keys)[2].pitch == 67
    assert R.set_steps(studio, rk.id, kick.id, [4], False)
    assert sorted(R.cells(studio.project, rk, kick)) == [0, 8, 12]
    assert studio.undo() and sorted(R.cells(studio.project, rk, kick)) == [0, 4, 8, 12]


def test_length_step_size_and_short_rows(studio):
    rk = R.create(studio)
    hat = rows(rk)["Hi-hat"]
    R.set_steps(studio, rk.id, hat.id, [0, 1, 2], True)
    assert R.set_rack(studio, rk.id, steps=100)                    # clamped to 64
    assert studio.project.rack_by_id(rk.id).steps == 64
    R.set_rack(studio, rk.id, steps=12)
    assert R.member(studio.project, rk, hat).length_beats == 3.0   # not a whole bar: kept exactly
    R.set_rack(studio, rk.id, division=8)                          # eighths: the same steps, twice as long
    assert [n.start_beat for n in R.member(studio.project, rk, hat).notes] == [0.0, 0.5, 1.0]
    R.set_rack(studio, rk.id, division=16, steps=16)
    # a 3-step row loops inside 16 steps: written out at every repeat, shown once
    R.set_row(studio, rk.id, hat.id, steps=3)
    starts = [n.start_beat for n in R.member(studio.project, rk, hat).notes]
    assert starts[:6] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25] and len(starts) == 16
    assert sorted(R.cells(studio.project, rk, hat)) == [0, 1, 2]
    R.set_row(studio, rk.id, hat.id, division=8, steps=0)          # its own step size
    assert R.row_steps(rk, hat) == 8 and R.step_beats(rk, hat) == 0.5


def test_velocity_pitch_and_chance_lanes(studio):
    rk = R.create(studio)
    keys, snare = rows(rk)["Keys"], rows(rk)["Snare"]
    R.set_steps(studio, rk.id, keys.id, [0, 4], True)
    R.set_steps(studio, rk.id, snare.id, [4], True)
    assert R.set_step_values(studio, rk.id, keys.id, "pitch", {0: 64, 4: 67})
    assert not R.set_step_values(studio, rk.id, snare.id, "pitch", {4: 40})   # a drum's pitch is the drum
    R.set_step_values(studio, rk.id, snare.id, "velocity", {4: 40})
    R.set_step_values(studio, rk.id, snare.id, "probability", {4: 0.25})
    cell = R.cells(studio.project, rk, snare)[4]
    assert cell.velocity == 40 and cell.probability == 0.25
    assert [n.pitch for n in R.member(studio.project, rk, keys).notes] == [64, 67]
    # chance: decided per pass, the same every render, about a quarter of the passes
    kit = R.member(studio.project, rk, snare)
    passes = 400
    once = P.positions(kit, passes * R.length_beats(rk))
    assert once == P.positions(kit, passes * R.length_beats(rk))
    share = len(once) / passes
    assert 0.17 < share < 0.33


def test_mute_solo_and_level_are_heard_not_written(studio):
    rk = R.create(studio)
    kick, snare, keys = rows(rk)["Kick"], rows(rk)["Snare"], rows(rk)["Keys"]
    R.set_steps(studio, rk.id, kick.id, [0, 8], True)
    R.set_steps(studio, rk.id, snare.id, [4, 12], True)
    R.set_steps(studio, rk.id, keys.id, [0], True)
    kit, notes = R.member(studio.project, rk, kick), R.member(studio.project, rk, keys)
    lanes = lambda: sorted({lane for _b, lane, _v in P.positions(kit, 4.0)})  # noqa: E731
    assert lanes() == ["kick", "snare"]
    R.set_row(studio, rk.id, kick.id, mute=True)
    assert lanes() == ["snare"] and len(kit.notes) == 4                       # the notes stay
    R.set_row(studio, rk.id, kick.id, mute=False)
    R.set_row(studio, rk.id, snare.id, solo=True)
    assert lanes() == ["snare"] and P.note_positions(notes, 4.0) == []         # the keys sit out too
    R.set_row(studio, rk.id, snare.id, solo=False)
    R.set_row(studio, rk.id, keys.id, volume=0.5)
    assert P.note_positions(notes, 4.0)[0][3] == 50                            # 100 at half level


def test_swing_pushes_every_other_step(studio):
    rk = R.create(studio)
    hat, keys = rows(rk)["Hi-hat"], rows(rk)["Keys"]
    R.set_steps(studio, rk.id, hat.id, [0, 1], True)
    R.set_steps(studio, rk.id, keys.id, [1], True)
    R.set_rack(studio, rk.id, swing=0.4)
    kit, notes = R.member(studio.project, rk, hat), R.member(studio.project, rk, keys)
    assert [round(b, 3) for b, _l, _v in P.positions(kit, 4.0)] == [0.0, 0.35]
    assert round(P.note_positions(notes, 4.0)[0][0], 3) == 0.35


def test_duplicate_is_its_own_and_delete_takes_its_clips(studio):
    rk = R.create(studio)
    kick = rows(rk)["Kick"]
    R.set_steps(studio, rk.id, kick.id, [0], True)
    twin = R.duplicate(studio, rk.id)
    twin_kick = next(r for r in twin.rows if r.name == "Kick")
    R.set_steps(studio, twin.id, twin_kick.id, [8], True)
    assert sorted(R.cells(studio.project, rk, kick)) == [0]
    assert twin.name == "Pattern 1 copy" and set(twin.members.values()).isdisjoint(rk.members.values())
    R.place(studio, twin.id, 0.0)
    assert studio.project.pattern_clips
    R.delete(studio, twin.id)
    assert not studio.project.pattern_clips and studio.project.rack_by_id(twin.id) is None


def test_dropped_into_the_song_it_plays_on_each_track(studio):
    rk = R.create(studio)
    kick, keys = rows(rk)["Kick"], rows(rk)["Keys"]
    R.set_steps(studio, rk.id, kick.id, [0, 8], True)
    R.set_steps(studio, rk.id, keys.id, [0, 4], True)
    depth = len(studio.session._undo)
    made = R.place(studio, rk.id, 8.0, 8.0)
    assert len(made) == 2 and len(studio.session._undo) == depth + 1            # one undo step
    beat = R.beat_track(studio.project)
    assert beat is not None                                                    # made for the kit
    keys_track = studio.project.track_by_id(keys.track_id)
    played = [(n.start_beat, n.pitch) for n in studio.renderer.instrument_notes(keys_track)]
    assert played == [(8.0, 60), (9.0, 60), (12.0, 60), (13.0, 60)]            # looped over 8 beats
    sr = studio.renderer.sample_rate
    tm = studio.project.score.tempo_map
    clip = next(c for c in studio.project.pattern_clips if c.track_id == beat.id)
    pattern = studio.project.pattern_by_id(clip.pattern_id)
    audio = P.render_clip(pattern, clip, tm, sr, 0, int(tm.beat_to_time(16.0) * sr))
    assert float(np.max(np.abs(audio))) > 0.1                                   # the kick is heard
    assert studio.undo() and not studio.project.pattern_clips


def test_it_saves_and_opens(studio, tmp_path):
    from acapella.core.session import Session

    rk = R.create(studio)
    R.set_steps(studio, rk.id, rows(rk)["Keys"].id, [3], True)
    R.set_step_values(studio, rk.id, rows(rk)["Keys"].id, "probability", {3: 0.5})
    R.set_row(studio, rk.id, rows(rk)["Kick"].id, solo=True)
    studio.save_project(tmp_path / "Steps")
    again = Session.open(tmp_path / "Steps.acapproj" if (tmp_path / "Steps.acapproj").exists()
                         else studio.session.folder).project
    back = again.rack_by_id(rk.id)
    assert back is not None and [r.name for r in back.rows] == [r.name for r in rk.rows]
    keys = next(r for r in back.rows if r.name == "Keys")
    assert R.cells(again, back, keys)[3].probability == 0.5
    assert next(r for r in back.rows if r.name == "Kick").solo


def test_an_instrument_row_is_heard_live_on_the_realtime_engine(tmp_path):
    """Edits reach the real-time engine as live MIDI: the new note list goes with the edit."""
    from acapella.audio import realtime as rt
    from tests.test_clip_edit import make
    from tests.test_realtime_engine import Dev, factory, sent

    studio = make(tmp_path)
    log = tmp_path / "log.jsonl"
    engine = rt.EngineClient(connection_factory=factory(log))
    engine.configure(None, Dev("Speakers (Test)"), sample_rate=48000, block_size=256, exclusive=False, in_channels=0)
    studio.engine = engine
    studio._bridge = rt.RealtimeBridge(studio, engine)
    try:
        engine.open(attempts=1)
        keys = studio.add_instrument_track("Keys", preset="organ")
        rk = R.create(studio)
        row = next(r for r in rk.rows if r.kind == "instrument" and r.track_id == keys.id)
        R.set_steps(studio, rk.id, row.id, [0], True)
        R.place(studio, rk.id, 0.0, 8.0)
        live = lambda: [m for m in sent(log) if m["cmd"] == "live_notes" and m["id"] == keys.id]  # noqa: E731
        before = len(live())
        R.set_steps(studio, rk.id, row.id, [8], True)                 # an edit while it is in the song
        assert len(live()) > before
        starts = sorted(round(n[1], 3) for n in live()[-1]["notes"])
        tm = studio.project.score.tempo_map
        assert round(tm.beat_to_time(2.0), 3) in starts                # step 8 = beat 2, sent at once
    finally:
        studio.shutdown()


# ----------------------------------------------------------------------------
# the Steps tab
# ----------------------------------------------------------------------------
def test_the_steps_tab_paints_plays_and_hears_edits_at_once(studio, app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from acapella.ui.step_sequencer import StepSequencer

    view = StepSequencer(studio)
    view.resize(1200, 520)
    view.show()
    view.new_pattern()
    rk = view.rack
    grid = view.grid
    kick = rows(rk)["Kick"]
    at = lambda k, index=0: grid.cell_rect(index, kick, k).center()  # noqa: E731
    QTest.mouseClick(grid, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(0))
    assert sorted(R.cells(studio.project, rk, kick)) == [0]
    # drag along the row paints a run in one undo step
    depth = len(studio.session._undo)
    QTest.mousePress(grid, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(4))
    for k in (5, 6, 7):
        QTest.mouseMove(grid, at(k))
    QTest.mouseRelease(grid, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at(7))
    assert sorted(R.cells(studio.project, rk, kick)) == [0, 4, 5, 6, 7]
    assert len(studio.session._undo) == depth + 1
    # right-drag rubs out
    QTest.mousePress(grid, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at(5))
    QTest.mouseMove(grid, at(6))
    QTest.mouseRelease(grid, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, at(6))
    assert sorted(R.cells(studio.project, rk, kick)) == [0, 4, 7]
    # M on the chosen row mutes it; the mute button does too
    grid.choose(kick.id)
    QTest.keyClick(grid, Qt.Key.Key_M)
    assert rows(studio.project.rack_by_id(rk.id))["Kick"].mute
    QTest.mouseClick(grid, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     QPoint(sum(grid.MUTE) // 2, grid.row_top(0) + grid.ROW_H // 2))
    assert not rows(studio.project.rack_by_id(rk.id))["Kick"].mute
    # play: what reaches the engine is the loop, and not silence
    handed = []
    studio.engine.preview = lambda audio: handed.append(np.asarray(audio))
    assert view.play() and view.playing
    assert handed and float(np.sqrt(np.mean(handed[-1] ** 2))) > 0.005
    # an edit while it loops is in the next buffer, fast
    clock = cpu_clock()
    R.set_steps(studio, rk.id, kick.id, [2], True)
    grid.edited.emit()
    assert clock() < 0.1 and 0 <= view.last_edit_ms < 100
    assert not np.array_equal(handed[-1][: len(handed[-2])], handed[-2][: len(handed[-1])])
    view.stop()
    assert not view.playing
    # every button says what it does, with its key
    from PySide6.QtWidgets import QAbstractButton

    for button in view.findChildren(QAbstractButton):
        assert button.toolTip(), button.text()
    assert "(Space)" in view.play_button.toolTip() and "(Ctrl+Return)" in view.place_button.toolTip()
    view.close()


def test_the_main_window_opens_steps_plays_with_space_and_takes_drops(studio, app):
    from acapella.ui.main_window import MainWindow

    window = MainWindow(studio)
    try:
        window._open_steps()                                    # View > Step sequencer (F6)
        assert window.tabs.currentWidget() is window.steps_view and studio.project.racks
        view = window.steps_view
        kick = rows(view.rack)["Kick"]
        R.set_steps(studio, view.rack.id, kick.id, [0, 8], True)
        window._toggle_play()                                   # Space
        assert view.playing
        window._toggle_play()
        assert not view.playing
        window._step_pattern_dropped(view.rack.id, 8.0)        # let go on the arrangement
        assert [c.start_beat for c in studio.project.pattern_clips] == [8.0]
        # a row opens in the piano roll, kit rows too
        view.open_row_in_piano_roll(kick.id)
        assert window.note_editor.canvas.pattern is not None
        assert [n.pitch for n in window.note_editor.canvas.pattern.notes] == [36, 36]
        action = next(a for a in window.findChildren(type(window.menuBar().actions()[0]))
                      if a.text().replace("&", "") == "Step sequencer")
        assert action.shortcut().toString() == "F6"
    finally:
        window.hide()                     # not close(): a changed song asks whether to save


# ----------------------------------------------------------------------------
# the co-writer beside the arrangement
# ----------------------------------------------------------------------------
def test_the_cowriter_beside_the_arrangement_works_on_a_section_across_tracks(tmp_path, app, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    import theory_cases as TC
    from acapella.core.session import Session
    from acapella.core.studio import Studio
    from acapella.ui.main_window import MainWindow

    case, _g = TC.sung_case(Path(__file__).with_name("data") / "amazing_grace_melody.json", 3, "AG")
    studio = Studio(Session.new("Arrange co-writer"))
    studio.project.score.tempo_map = case.song.tempo_map
    studio.project.score.key_root, studio.project.score.key_mode = case.song.key_root, case.song.key_mode
    lead = studio.add_track("Lead", PartRole.TENOR)
    bass = studio.add_track("Bass", PartRole.BASS)
    studio.session.begin("setup")
    studio.project.score.part_by_id(lead.part_id).notes = [Note(n.start_beat, n.end_beat, n.pitch)
                                                           for n in case.song.melody]
    studio.project.score.part_by_id(bass.part_id).notes = [Note(0, 3, 43)]
    tm = studio.project.score.tempo_map
    verse = Section(name="Verse", start_beat=tm.bar_to_beat(1), end_beat=tm.bar_to_beat(5))
    studio.project.sections.append(verse)
    studio.session.commit("score")
    window = MainWindow(studio)
    try:
        window.arrangement.set_selected_section(verse.id)
        panel = window._arrange_cowriter()                        # Song > Co-writer on the song
        assert window.cowriter_dock.isVisibleTo(window) or not window.isVisible()
        assert panel.where.text().startswith("Verse") and "Lead" in panel.where.text()
        assert panel.run("harmonize") and len(panel.suggestions) == 3
        s = panel.current()
        assert s.start >= verse.start_beat - 1e-6 and s.end <= verse.end_beat + 1e-6
        ghosts = window.arrangement.lanes.ghost_items
        assert ghosts and all(g["label"].endswith("(new track)") for g in ghosts)   # where they will go
        assert "Accept adds 3 new tracks" in panel.status.text()
        panel.run("bass")
        panel.set_destination("replace")
        assert "on Bass" in panel.destination_text.text()
        assert [studio.project.track_by_id(g["track_id"]).name for g in window.arrangement.lanes.ghost_items] \
            == ["Bass"]
        before = [(t.name, len(studio.project.part_for_track(t).notes)) for t in studio.project.tracks]
        depth = len(studio.session._undo)
        assert panel.accept()
        assert len(studio.session._undo) == depth + 1 and not window.arrangement.lanes.ghost_items
        assert studio.undo()
        assert [(t.name, len(studio.project.part_for_track(t).notes)) for t in studio.project.tracks] == before
    finally:
        window.hide()
        studio.shutdown()


# ----------------------------------------------------------------------------
# the novice pass: where it lands, undo, layout, the empty page, the song co-writer's words
# ----------------------------------------------------------------------------
def test_add_to_song_finds_a_free_spot_and_says_where(studio, app):
    from acapella.ui.step_sequencer import StepSequencer

    beat = studio.add_beat_track("Vocal percussion")
    groove = studio.create_pattern("Beat groove", bars=2)
    studio.paint_pattern(beat.id, groove.id, 0.0)                  # bars 1-2 already hold a block
    view = StepSequencer(studio)
    view.playhead_beat = lambda: 0.0
    view.new_pattern()
    kick = rows(view.rack)["Kick"]
    R.set_steps(studio, view.rack.id, kick.id, [0], True)
    made = view.place_at_playhead()
    clip = studio.project.pattern_clip_by_id(made[0])
    assert clip.track_id == beat.id and clip.start_beat == 8.0     # bar 3: not stacked on the groove
    assert view.last_place == "Vocal percussion at bar 3"
    assert view.status.text().startswith("Added to Vocal percussion at bar 3")


def test_the_page_has_a_real_size_an_empty_state_and_rows_tall_enough(studio, app):
    from PySide6.QtCore import QSize

    from acapella.ui.step_sequencer import StepSequencer

    view = StepSequencer(studio)
    assert isinstance(view.size(), QSize)                          # nothing hides QWidget.size()
    assert not view.empty.isHidden() and view.empty_new.toolTip() and view.scroll.isHidden()
    view.empty_new.click()
    assert view.empty.isHidden() and not view.scroll.isHidden()
    from PySide6.QtGui import QFont, QFontMetrics

    two = QFontMetrics(QFont("Segoe UI", 9, QFont.Weight.DemiBold)).height() + \
        QFontMetrics(QFont("Segoe UI", 7)).height()
    assert view.grid.ROW_H >= two                                  # the subtitle is never cut off


def test_ctrl_z_undoes_the_song_even_from_the_steps_box(studio, app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from acapella.ui.main_window import MainWindow

    window = MainWindow(studio)
    window.show()
    try:
        window._open_steps()
        view = window.steps_view
        R.set_steps(studio, view.rack.id, rows(view.rack)["Kick"].id, [0], True)
        view.place_at_playhead()
        assert studio.project.pattern_clips
        view.steps.setFocus()
        app.processEvents()
        QTest.keyClick(view.steps.lineEdit(), Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        app.processEvents()
        assert not studio.project.pattern_clips
    finally:
        window.hide()
