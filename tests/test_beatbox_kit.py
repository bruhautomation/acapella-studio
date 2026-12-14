"""A transcribed beatbox kit in the studio and on the Beat Box tab.

A take becomes a pattern with as many rows as it had sounds, each with its own
sample; beats that were triplets or fills keep their own grid; and every row
and hit can be edited: renamed, merged, moved, made louder, given another
sound, moved up a semitone.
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

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import DrumHit, DrumLane  # noqa: E402
from acapella.dsp import patterns as pt  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.beatbox_editor import BeatBoxEditor  # noqa: E402
from tests.test_beat_studio import SR, record_into  # noqa: E402
from tests.test_beatbox_editor import send  # noqa: E402
from tests.test_beatbox_transcribe import rock  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    studio = make(tmp_path)
    studio.project.settings.sample_rate = SR
    yield studio
    studio.engine.close()


def converted(studio, bpm: float | None = None):
    """A four-bar beatbox take with a triplet fill, turned into a pattern."""
    song = studio.project.score.tempo_map.bpm_at(0.0)
    bpm = bpm or song
    track = studio.add_beat_track()
    # The first kick on the song's beat one, so it was performed to the click.
    audio = rock(bpm=bpm, bars=4, lead=4 * 60.0 / song)   # a bar of count-in
    record_into(studio, track, audio, section=studio.project.ordered_sections()[0])
    clip = studio.project.clips_on(track.id)[-1]
    pattern, _placement = studio.convert_clip_to_beatbox(clip.id)
    return pattern


def lanes_of(pattern, category):
    return [l.id for l in pattern.lanes if l.category == category]


# --------------------------------------------------------------------------
# Converting
# --------------------------------------------------------------------------
def test_a_take_becomes_one_row_per_sound_each_with_its_own_sample(studio):
    pattern = converted(studio)
    assert sorted(l.category for l in pattern.lanes) == ["hat", "kick", "snare"]
    assert [l.id for l in pattern.lanes] == pattern.lane_ids()
    for lane in pattern.lane_ids():
        sound = pattern.sound_for(lane)
        assert sound is not None, f"{lane} has no sample of its own"
        assert sound.polish, "a transcribed sound is cleaned up"
        assert studio.drum_voice(pattern.id, lane).size > 0
    assert max(s.gain_db for s in pattern.sounds) == pytest.approx(0.0, abs=0.01)


def test_a_take_performed_to_the_click_keeps_the_songs_tempo(studio):
    pattern = converted(studio)
    assert pattern.performed_bpm == 0.0
    kicks = sorted(h.beat for h in pattern.hits if h.lane == "kick")
    assert kicks[:4] == pytest.approx([0, 2, 4, 6], abs=0.05)


def test_the_triplet_fill_keeps_its_own_grid_and_its_three_hits(studio):
    pattern = converted(studio)
    assert pattern.beat_grids == {15: 3}
    columns = pt.cells(pattern)
    assert len(columns) == 16 * 4 - 4 + 3
    fill = sorted({pt.cell_of(pattern, h.beat, columns)
                   for h in pattern.hits if h.lane == "snare" and h.beat > 14.9})
    assert len(fill) == 3
    assert [columns[c][0] for c in fill] == pytest.approx([15, 15 + 1 / 3, 15 + 2 / 3])


def test_a_take_at_another_tempo_says_what_tempo_it_was(studio):
    song = studio.project.score.tempo_map.bpm_at(0.0)
    track = studio.add_beat_track()
    record_into(studio, track, rock(bpm=song * 1.25, bars=4, lead=0.3),
                section=studio.project.ordered_sections()[0])
    clip = studio.project.clips_on(track.id)[-1]
    pattern, _ = studio.convert_clip_to_beatbox(clip.id)
    assert pattern.performed_bpm == pytest.approx(song * 1.25, abs=1.0)


# --------------------------------------------------------------------------
# Painting on a grid of columns
# --------------------------------------------------------------------------
def test_a_beat_can_be_given_a_triplet_grid_and_painted_on_it(studio):
    pattern = studio.create_pattern(bars=1)
    assert studio.set_pattern_beat_grid(pattern.id, 2, 3)
    columns = pt.cells(pattern)
    assert len(columns) == 4 + 4 + 3 + 4
    middle = 8 + 1                                       # the triplet's second cell
    assert studio.toggle_step(pattern.id, "snare", middle)
    hit = next(h for h in pattern.hits if h.lane == "snare")
    assert hit.beat == pytest.approx(2 + 1 / 3)
    assert studio.hits_on_step(pattern, "snare", middle)
    assert studio.set_pattern_beat_grid(pattern.id, 2, None)
    assert pattern.beat_grids == {}
    assert not studio.set_pattern_beat_grid(pattern.id, 2, None), "nothing left to undo"


def test_a_beat_grid_that_is_not_offered_is_refused(studio):
    pattern = studio.create_pattern(bars=1)
    assert not studio.set_pattern_beat_grid(pattern.id, 1, 5)
    assert not studio.set_pattern_beat_grid(pattern.id, 9, 3), "past the end"


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------
def test_adding_a_sound_to_an_older_pattern_keeps_its_four_drums(studio):
    pattern = studio.create_pattern(bars=1)
    assert pattern.lanes == []
    lane = studio.add_lane(pattern.id, "clap")
    assert pattern.lane_ids() == ["kick", "snare", "hat", "open_hat", "clap"]
    assert studio.add_lane(pattern.id, "clap") == "clap_2"
    assert pattern.lane(lane).name == "Clap"
    assert pattern.lane(studio.add_lane(pattern.id, "bass")).pitched


def test_rows_can_be_renamed_and_moved(studio):
    pattern = studio.create_pattern(bars=1)
    assert studio.rename_lane(pattern.id, "kick", "Lip bass")
    assert pattern.lane_name("kick") == "Lip bass"
    assert studio.move_lane(pattern.id, "kick", 1)
    assert pattern.lane_ids()[:2] == ["snare", "kick"]
    assert not studio.move_lane(pattern.id, "snare", -1), "already at the top"


def test_merging_two_kicks_into_one_keeps_every_hit_once(studio):
    pattern = studio.create_pattern(bars=1)
    other = studio.add_lane(pattern.id, "kick")
    studio.set_steps(pattern.id, "kick", [0, 8], True)
    studio.set_steps(pattern.id, other, [8, 12], True)
    assert studio.merge_lane(pattern.id, other, "kick")
    assert other not in pattern.lane_ids()
    kicks = sorted(pt.cell_of(pattern, h.beat) for h in pattern.hits if h.lane == "kick")
    assert kicks == [0, 8, 12]
    assert not any(h.lane == other for h in pattern.hits)


def test_deleting_a_row_takes_its_hits_and_is_one_undo_step(studio):
    pattern = studio.create_pattern(bars=1)
    studio.set_steps(pattern.id, "hat", range(0, 16, 2), True)
    depth = len(studio.session._undo)
    assert studio.delete_lane(pattern.id, "hat")
    pattern = studio.project.pattern_by_id(pattern.id)
    assert "hat" not in pattern.lane_ids()
    assert not any(h.lane == "hat" for h in pattern.hits)
    assert len(studio.session._undo) == depth + 1
    studio.undo()
    pattern = studio.project.pattern_by_id(pattern.id)
    assert sum(h.lane == "hat" for h in pattern.hits) == 8


def test_cleaning_up_a_sound_can_be_turned_off(studio):
    pattern = converted(studio)
    lane = pattern.lane_ids()[0]
    assert studio.set_drum_sound(pattern.id, lane, polish=False)
    assert not pattern.sound_for(lane).polish
    assert not studio.set_drum_sound(pattern.id, "nothing", polish=True)


# --------------------------------------------------------------------------
# Hits
# --------------------------------------------------------------------------
def test_hits_can_be_made_softer_given_another_sound_and_retuned(studio):
    pattern = studio.create_pattern(bars=1)
    bass = studio.add_lane(pattern.id, "bass")
    studio.set_steps(pattern.id, "kick", [0, 4], True)
    ids = [h.id for h in pattern.hits]
    assert studio.set_hits(pattern.id, ids, velocity=0.25)
    assert all(h.velocity == pytest.approx(0.25) for h in pattern.hits)
    assert studio.set_hits(pattern.id, ids[:1], lane=bass)
    assert studio.set_hits(pattern.id, ids[:1], nudge_pitch=12)
    moved = next(h for h in pattern.hits if h.id == ids[0])
    assert (moved.lane, moved.pitch) == (bass, 12.0)
    assert not studio.set_hits(pattern.id, ids, lane="no such sound")


def test_a_hummed_note_plays_at_its_pitch():
    from acapella.core.model import Pattern, PatternClip
    from acapella.core.timebase import TempoMap

    def loudest_hz(semitones):
        pattern = Pattern(name="line", bars=1, lanes=[DrumLane(id="bass", name="Bass",
                                                               category="bass", pitched=True)])
        pattern.hits = [DrumHit(beat=0.0, lane="bass", pitch=semitones, length=1.0)]
        tm = TempoMap()
        audio = pt.render_clip(pattern, PatternClip(pattern_id=pattern.id, length_beats=4.0),
                               tm, SR, 0, SR, {})
        spectrum = np.abs(np.fft.rfft(audio[: SR // 2]))
        return np.fft.rfftfreq(SR // 2, 1 / SR)[int(np.argmax(spectrum[20:])) + 20]

    assert loudest_hz(12) == pytest.approx(2 * loudest_hz(0), rel=0.05)


# --------------------------------------------------------------------------
# The Beat Box tab
# --------------------------------------------------------------------------
@pytest.fixture
def editor(qt_app, studio):
    widget = BeatBoxEditor(studio)
    widget.resize(1200, 480)
    yield widget


def show(widget, pattern):
    widget.refresh()
    widget.set_pattern(pattern.id)
    return widget


def test_the_tab_shows_one_row_and_one_chip_per_sound(editor, studio):
    pattern = converted(studio)
    show(editor, pattern)
    assert editor.grid.lanes() == pattern.lane_ids()
    assert list(editor.chips) == pattern.lane_ids()
    assert editor.sounds_title.text() == "Your sounds"
    studio.add_lane(pattern.id, "clap")
    editor._after_edit()
    assert len(editor.chips) == 4


def test_a_triplet_beats_cells_are_wider_and_paint_on_the_triplet(editor, studio):
    pattern = studio.create_pattern(bars=1)
    studio.set_pattern_beat_grid(pattern.id, 1, 3)
    show(editor, pattern)
    grid = editor.grid
    straight, triplet = grid.cell_rect(0, 0), grid.cell_rect(0, 4)
    assert triplet.width() > straight.width()
    x, y = grid.cell_rect(1, 5).center().x(), grid.cell_rect(1, 5).center().y()
    assert grid.cell_at(grid.cell_rect(1, 5).center()) == ("snare", 5)
    send(grid, QEvent.Type.MouseButtonPress, x, y)
    send(grid, QEvent.Type.MouseButtonRelease, x, y)
    hit = next(h for h in pattern.hits if h.lane == "snare")
    assert hit.beat == pytest.approx(1 + 1 / 3)


def action(menu, text):
    for item in menu.actions():
        if item.text().replace("&", "") == text:
            return item
        if item.menu() is not None:
            found = action(item.menu(), text)
            if found is not None:
                return found
    return None


def test_the_beat_menu_gives_a_beat_its_own_grid(editor, studio):
    pattern = studio.create_pattern(bars=1)
    show(editor, pattern)
    action(editor.beat_menu(3), "32nds (8 to the beat), for fast fills").trigger()
    assert pattern.beat_grids == {3: 8}
    assert editor.grid.steps() == 12 + 8


def test_the_sound_menu_renames_moves_and_merges(editor, studio, monkeypatch):
    pattern = studio.create_pattern(bars=1)
    show(editor, pattern)
    action(editor.lane_menu("kick"), "Move down").trigger()
    assert pattern.lane_ids()[:2] == ["snare", "kick"]
    from acapella.ui import beatbox_editor

    monkeypatch.setattr(beatbox_editor.QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("Inward k", True)))
    action(editor.lane_menu("snare"), "Rename…").trigger()
    assert pattern.lane_name("snare") == "Inward k"
    studio.set_steps(pattern.id, "open_hat", [2], True)
    action(editor.lane_menu("open_hat"), "Hi-hat").trigger()          # Merge into > Hi-hat
    assert "open_hat" not in pattern.lane_ids()
    assert any(h.lane == "hat" for h in pattern.hits)


def test_the_hit_menu_sets_loudness_and_retunes_a_note(editor, studio):
    pattern = studio.create_pattern(bars=1)
    bass = studio.add_lane(pattern.id, "bass")
    studio.set_steps(pattern.id, bass, [0], True)
    show(editor, pattern)
    action(editor.cell_menu(bass, 0), "Soft (50%)").trigger()
    hit = next(h for h in pattern.hits if h.lane == bass)
    assert hit.velocity == pytest.approx(0.5)
    action(editor.cell_menu(bass, 0), "Up an octave").trigger()
    assert hit.pitch == 12.0


def test_a_take_at_another_tempo_offers_to_move_the_song_to_it(editor, studio):
    pattern = studio.create_pattern(bars=1)
    pattern.performed_bpm = 113.0
    show(editor, pattern)
    assert not editor.match_tempo.isHidden()
    assert "113" in editor.match_tempo.text()
    editor.match_tempo.click()
    assert studio.project.score.tempo_map.bpm_at(0.0) == pytest.approx(113.0)
    assert editor.match_tempo.isHidden()


# --------------------------------------------------------------------------
# Right after recording, and the hits worth a second look
# --------------------------------------------------------------------------
def recorded_take(studio):
    track = studio.add_beat_track()
    song = studio.project.score.tempo_map.bpm_at(0.0)
    record_into(studio, track, rock(bpm=song, bars=4, lead=4 * 60.0 / song),
                section=studio.project.ordered_sections()[0])
    return studio.project.clips_on(track.id)[-1]


def test_a_new_beatbox_recording_is_offered_for_converting(editor, studio):
    clip = recorded_take(studio)
    assert studio.beatbox_to_convert() == [clip]
    editor.refresh()
    assert not editor.offer.isHidden()
    made = editor.convert_waiting()
    assert editor.current_pattern_id() == made
    assert studio.beatbox_to_convert() == []
    assert editor.offer.isHidden()


def test_not_now_puts_the_offer_away(editor, studio):
    recorded_take(studio)
    editor.refresh()
    editor.not_now.click()
    assert editor.offer.isHidden()
    editor.refresh()
    assert editor.offer.isHidden(), "and it stays away"


def test_unsure_hits_are_marked_and_checking_one_clears_it(editor, studio):
    pattern = studio.create_pattern(bars=1)
    studio.set_steps(pattern.id, "snare", [4, 12], True)
    pattern.hits[0].confidence = 0.3
    show(editor, pattern)
    from acapella.ui.beatbox_editor import StepGrid

    marked = StepGrid.unsure_cells(pattern)
    assert len(marked) == 1
    lane, step = next(iter(marked))
    assert "1 hit marked ?" in editor.status.text()
    action(editor.cell_menu(lane, step), "This sound is right").trigger()
    assert StepGrid.unsure_cells(pattern) == set()


def test_a_converted_take_keeps_how_sure_each_hit_was(studio):
    pattern = converted(studio)
    assert all(0.0 <= h.confidence <= 1.0 for h in pattern.hits)
    assert any(h.confidence < 1.0 for h in pattern.hits)


# --------------------------------------------------------------------------
# Notes of a hummed line
# --------------------------------------------------------------------------
def bass_line(studio):
    pattern = studio.create_pattern(bars=1)
    bass = studio.add_lane(pattern.id, "bass")
    studio.set_steps(pattern.id, bass, [0, 8], True)
    return pattern, bass


def wheel(widget, point, notches, shift=False):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    mods = Qt.KeyboardModifier.ShiftModifier if shift else Qt.KeyboardModifier.NoModifier
    event = QWheelEvent(QPointF(point), QPointF(widget.mapToGlobal(point)), QPoint(0, 0),
                        QPoint(0, 120 * notches), Qt.MouseButton.NoButton, mods,
                        Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


from PySide6.QtCore import Qt  # noqa: E402


def test_the_wheel_moves_a_hummed_note_by_semitones_and_octaves(editor, studio):
    pattern, bass = bass_line(studio)
    show(editor, pattern)
    row = pattern.lane_ids().index(bass)
    point = editor.grid.cell_rect(row, 0).center()
    wheel(editor.grid, point, 2)
    first = min(pattern.hits, key=lambda h: h.beat)
    assert first.pitch == 2.0
    wheel(editor.grid, point, -1, shift=True)
    assert first.pitch == -10.0
    other = max(pattern.hits, key=lambda h: h.beat)
    assert other.pitch == 0.0, "only the note under the wheel moves"


def test_the_wheel_over_a_drum_leaves_it_alone(editor, studio):
    pattern, _bass = bass_line(studio)
    studio.set_steps(pattern.id, "kick", [0], True)
    show(editor, pattern)
    wheel(editor.grid, editor.grid.cell_rect(0, 0).center(), 3)
    assert all(h.pitch == 0.0 for h in pattern.hits if h.lane == "kick")


def test_a_note_can_be_set_by_name_and_held_to_the_next(editor, studio):
    pattern, bass = bass_line(studio)
    show(editor, pattern)
    assert editor.set_note(bass, 0, 40)                    # E2
    first = min(pattern.hits, key=lambda h: h.beat)
    assert editor.base_note(bass) + first.pitch == 40
    action(editor.cell_menu(bass, 0), "Hold to the next note").trigger()
    assert first.length == pytest.approx(2.0)
    action(editor.cell_menu(bass, 0), "Make it short").trigger()
    assert first.length == pytest.approx(0.25)
