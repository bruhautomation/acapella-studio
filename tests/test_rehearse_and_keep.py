"""Rehearsing a part, where the song starts, and keeping a take.

Ben's asks, each turned into what it should do:

* a song with two lead-in beats should still count "1 2 3 4";
* clicking a cell on the workflow board gets that part ready to sing -- armed,
  the section looping -- with a slider for how loud everyone else is;
* one default input, used everywhere unless a part is broken out;
* sections renamed from the side panel too;
* after a take: keep it or not, and the playhead back at the section's start.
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

from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.model import WorkStatus  # noqa: E402
from acapella.dsp.render import RenderRequest, Renderer  # noqa: E402
from acapella.ui import theme  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_render import SR, sing_part  # noqa: E402
from tests.test_review_fixes import capture, context_for, result_for  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    s = make(tmp_path)
    yield s
    s.engine.close()


# ==========================================================================
# One default input
# ==========================================================================
def test_parts_record_from_the_default_input_unless_broken_out(studio):
    first, second = studio.project.tracks[:2]
    studio.set_default_input(1)
    assert studio.input_channel_for(first) == 1
    assert studio.input_channel_for(second) == 1

    assert studio.set_track_input(second.id, 0)
    assert studio.input_channel_for(second) == 0, "broken out to its own"
    assert studio.input_channel_for(first) == 1

    assert studio.set_track_input(second.id, None)
    assert studio.input_channel_for(second) == 1, "and back to the default"
    assert not studio.set_track_input(second.id, None), "no change, no undo step"


def test_the_default_input_is_remembered_for_new_songs(studio):
    studio.set_default_input(2)
    assert studio.prefs.default_input_channel == 2
    assert "default_input_channel" in studio.prefs.AUDIO_KEYS


def test_a_take_is_recorded_from_the_default_input(studio):
    track = studio.project.tracks[0]
    studio.set_default_input(1)
    audio = np.column_stack([np.full(SR, 0.1, np.float32), np.full(SR, 0.7, np.float32)])
    path = capture(studio, audio)
    takes = studio._takes_from_recording(result_for(path, SR, 2), context_for([track], path))
    import soundfile as sf

    data, _sr = sf.read(str(studio.session.audio_dir / takes[0].file))
    assert float(np.mean(data)) == pytest.approx(0.7, abs=1e-4)


def test_monitoring_follows_the_input_about_to_be_recorded(studio):
    studio.set_default_input(1)
    studio.service()
    assert studio.engine.monitor_channel == 1
    track = studio.project.tracks[0]
    studio.set_track_input(track.id, 3)
    track.armed = True
    studio.service()
    assert studio.engine.monitor_channel == 3


# ==========================================================================
# Rehearsing a part in a section
# ==========================================================================
def test_rehearsing_arms_that_part_and_loops_the_section(studio):
    chorus = studio.project.ordered_sections()[1]
    alto = studio.project.tracks[1]
    studio.project.tracks[0].armed = True

    assert studio.rehearse(chorus.id, alto.id)
    assert [t.armed for t in studio.project.tracks] == [
        t.id == alto.id for t in studio.project.tracks
    ], "that part and nothing else"
    assert studio.project.settings.play_mode == "loop"
    assert studio.engine.loop_enabled
    assert studio.engine.loop_start == studio.beat_to_frame(chorus.start_beat)
    assert studio.engine.loop_end == studio.beat_to_frame(chorus.end_beat)
    assert studio.position_beat == pytest.approx(chorus.start_beat)


def test_rehearsing_the_same_part_again_is_not_another_undo_step(studio):
    verse = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]
    studio.rehearse(verse.id, track.id)
    depth = len(studio.session._undo)
    studio.rehearse(verse.id, track.id)
    assert len(studio.session._undo) == depth


def test_the_other_parts_slider_turns_everyone_else_down(studio):
    add_audio(studio, sing_part(0, 0.0), track_index=0)
    add_audio(studio, sing_part(1, 0.0), track_index=1)
    first, second = studio.project.tracks[:2]
    renderer = Renderer(studio.session)

    def peak(track_id, export=False):
        result = renderer.render(RenderRequest(track_ids=[track_id], for_export=export))
        return float(np.max(np.abs(result.audio)))

    full_second = peak(second.id)
    first.armed = True
    studio.set_others_level(0.25)
    assert peak(second.id) == pytest.approx(full_second * 0.25, rel=0.02)
    assert peak(first.id) > 0.0, "the part you are singing is untouched"

    studio.project.master.normalise_on_export = False
    assert peak(second.id, export=True) == pytest.approx(full_second, rel=0.02), \
        "never in a bounce"


def test_with_nothing_armed_the_slider_does_nothing(studio):
    add_audio(studio, sing_part(1, 0.0), track_index=1)
    second = studio.project.tracks[1]
    renderer = Renderer(studio.session)
    before = renderer.render(RenderRequest(track_ids=[second.id])).audio
    studio.set_others_level(0.0)
    after = renderer.render(RenderRequest(track_ids=[second.id])).audio
    assert np.allclose(before, after)


# ==========================================================================
# Where the song starts
# ==========================================================================
def test_adding_silence_makes_a_lead_in_the_end_of_bar_one(studio):
    """Two beats before ONE, in 4/4: "· · 3 4 | 1 2 3 4"."""
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    first = studio.first_music_beat()
    notes_before = [(n.start_beat, n.pitch) for p in studio.project.score.parts for n in p.notes]
    clip_before = clip.start_beat

    assert studio.set_song_start(2.0, add_silence=True)
    tm = studio.project.score.tempo_map
    shift = 2.0 - first
    assert studio.first_music_beat() == pytest.approx(2.0)
    assert tm.bar_origin_beat == 0.0
    assert tm.beat_to_bar(4.0) == (1, pytest.approx(0.0)), "ONE is the start of bar 2"
    assert clip.start_beat == pytest.approx(clip_before + shift)
    notes_after = [(n.start_beat, n.pitch) for p in studio.project.score.parts for n in p.notes]
    assert [(round(b - shift, 6), p) for b, p in notes_after] == \
        [(round(b, 6), p) for b, p in notes_before], "everything moved together"
    assert studio.project.ordered_sections()[0].start_beat == 0.0


def test_a_lead_in_always_ends_bar_one(studio):
    """Nothing is ever before bar 1: even "leave the song where it is" moves it so the lead-in ends bar 1."""
    _take, clip = add_audio(studio, sing_part(0, 0.0))
    where = clip.start_beat
    assert studio.set_song_start(2.0, add_silence=False)
    assert studio.project.score.tempo_map.bar_origin_beat == 0.0
    assert clip.start_beat == pytest.approx(where + 2.0)


def test_a_song_start_is_one_undo_step(studio):
    add_audio(studio, sing_part(0, 0.0))
    notes = [(n.start_beat, n.pitch) for p in studio.project.score.parts for n in p.notes]
    depth = len(studio.session._undo)
    studio.set_song_start(2.0, add_silence=True)
    assert len(studio.session._undo) == depth + 1
    assert studio.undo()
    assert [(n.start_beat, n.pitch)
            for p in studio.project.score.parts for n in p.notes] == notes


def test_the_dialog_shows_how_it_will_count(studio, qt_app):
    from acapella.ui.dialogs import SongStartDialog

    dialog = SongStartDialog(studio)
    dialog.lead.setValue(2)
    dialog.pad.setChecked(True)
    assert dialog.counting() == "bar 1:  ·  ·  3  4   |   bar 2:  1  2  3  4"
    dialog.keep.setChecked(True)
    assert dialog.counting() == "lead-in:  3  4   |   bar 1:  1  2  3  4"
    dialog.lead.setValue(0)
    assert dialog.counting() == "bar 1:  1  2  3  4"
    dialog.close()


# ==========================================================================
# Keeping a take
# ==========================================================================
def finish_a_take(studio, monkeypatch, section, track, level=0.3):
    path = capture(studio, np.full(SR * 2, level, np.float32))
    context = context_for(
        [track], path, section_id=section.id,
        record_beat=section.start_beat - 1.0, start_beat=section.start_beat,
        previous_status={(section.id, track.id): WorkStatus.NOT_STARTED},
    )
    studio._recording_context = context
    monkeypatch.setattr(studio.engine, "stop_record", lambda: result_for(path, SR * 2))
    return studio.finish_recording()


def test_the_playhead_stays_and_a_second_stop_goes_back(studio, monkeypatch):
    """Changed on purpose (recording audit): Stop leaves the playhead where you
    stopped; where the take began is kept for Stop-again / Return to go back to."""
    chorus = studio.project.ordered_sections()[1]
    studio.engine._pos = studio.beat_to_frame(chorus.end_beat + 3)
    finish_a_take(studio, monkeypatch, chorus, studio.project.tracks[0])
    assert studio.position_beat == pytest.approx(chorus.end_beat + 3, abs=0.01)
    assert studio.record_return_beat == pytest.approx(chorus.start_beat)


def test_finishing_a_take_asks_about_it(studio, monkeypatch):
    heard = []
    studio.subscribe(heard.append)
    verse = studio.project.ordered_sections()[0]
    takes = finish_a_take(studio, monkeypatch, verse, studio.project.tracks[0])
    assert "take-finished" in heard
    assert studio.last_take["take_ids"] == [t.id for t in takes]


def test_discarding_puts_back_what_was_there(studio, monkeypatch):
    verse = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]
    first = finish_a_take(studio, monkeypatch, verse, track, level=0.1)[0]
    older = next(c for c in studio.project.clips if c.take_id == first.id)

    second = finish_a_take(studio, monkeypatch, verse, track, level=0.5)[0]
    assert studio.project.clip_by_id(older.id).mute, "the new take replaced it"
    file = studio.session.audio_dir / second.file

    assert studio.discard_last_take()
    assert studio.project.take_by_id(second.id) is None
    assert not studio.project.clip_by_id(older.id).mute, "the old take plays again"
    assert not file.exists()
    assert (studio.session.audio_dir / "discarded" / second.file).exists(), \
        "moved aside, not deleted"
    assert studio.position_beat == pytest.approx(verse.start_beat)
    assert not studio.session.can_redo, "a discarded take is not redone"


def test_there_is_nothing_to_discard_twice(studio, monkeypatch):
    verse = studio.project.ordered_sections()[0]
    finish_a_take(studio, monkeypatch, verse, studio.project.tracks[0])
    assert studio.discard_last_take()
    assert not studio.discard_last_take()


def test_a_drum_sound_dub_is_not_questioned(studio, monkeypatch):
    from tests.test_sampler import dub, one_sound

    heard = []
    studio.subscribe(heard.append)
    track = studio.add_beat_track()
    pattern = studio.create_pattern()
    dub(studio, track, pattern, "kick", one_sound())
    assert "take-finished" not in heard


# ==========================================================================
# In the window
# ==========================================================================
@pytest.fixture
def window(qt_app, tmp_path):
    from acapella.ui.main_window import MainWindow

    s = make(tmp_path)
    win = MainWindow(s)
    win.resize(1400, 900)
    # Finishing a take queues the real question; a modal box would hang offscreen.
    win.take_prompt = lambda: "keep"
    yield win
    win._timer.stop()
    s.engine.close()
    s.session._dirty = False
    win.close()


def test_the_window_keeps_or_discards_as_asked(window, monkeypatch, qt_app):
    studio = window.studio
    verse = studio.project.ordered_sections()[0]
    track = studio.project.tracks[0]

    kept = finish_a_take(studio, monkeypatch, verse, track)[0]
    window.take_prompt = lambda: "keep"
    window._ask_keep_take()
    assert studio.project.take_by_id(kept.id) is not None
    assert studio.last_take is None, "asked once, not again"
    window.take_prompt = lambda: pytest.fail("the same take was asked about twice")
    window._ask_keep_take()

    dropped = finish_a_take(studio, monkeypatch, verse, track)[0]
    window.take_prompt = lambda: "discard"
    window._ask_keep_take()
    assert studio.project.take_by_id(dropped.id) is None


def test_discard_and_go_again_starts_recording_the_same_spot(window, monkeypatch):
    """Go again records from where the discarded take began (now the playhead's
    spot, which here is the chorus's start)."""
    studio = window.studio
    chorus = studio.project.ordered_sections()[1]
    finish_a_take(studio, monkeypatch, chorus, studio.project.tracks[0])
    started = []
    monkeypatch.setattr(studio, "start_recording",
                        lambda section=None, punch_out=False, loop=False, at_beat=None:
                        started.append(at_beat))
    window.take_prompt = lambda: "again"
    window._ask_keep_take()
    assert started and started[0] == pytest.approx(chorus.start_beat)


def test_not_asking_keeps_every_take(window, monkeypatch):
    studio = window.studio
    verse = studio.project.ordered_sections()[0]
    take = finish_a_take(studio, monkeypatch, verse, studio.project.tracks[0])[0]
    studio.prefs.ask_keep_take = False
    window.take_prompt = lambda: pytest.fail("should not ask")
    window._ask_keep_take()
    assert studio.project.take_by_id(take.id) is not None


def test_clicking_a_board_cell_rehearses_that_part(window):
    studio = window.studio
    chorus = studio.project.ordered_sections()[1]
    bass = studio.project.tracks[-1]
    window._workflow_cell(chorus.id, bass.id)
    assert [t.id for t in studio.project.tracks if t.armed] == [bass.id]
    assert studio.project.settings.play_mode == "loop"
    assert window.transport.loop.isChecked()


def test_the_mixer_slider_sets_how_loud_the_others_are(window):
    window.mixer.others.slider.setValue(30)          # it was on the (removed) workflow board
    assert window.studio.project.settings.others_level == pytest.approx(0.30)


def test_a_section_can_be_renamed_from_the_side_panel(window, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    studio = window.studio
    verse = studio.project.ordered_sections()[0]
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *a, **k: ("Intro", True)))
    assert window.sections.rename(verse.id)
    assert studio.project.section_by_id(verse.id).name == "Intro"


def test_the_part_header_offers_the_default_input(window):
    from acapella.audio.devices import DeviceInfo

    studio = window.studio
    track = studio.project.tracks[0]
    header = window.arrangement.headers.headers[track.id]
    # An interface with two sockets: something to choose between.
    studio.engine._input_device = DeviceInfo(0, "Analogue 1 + 2 (Focusrite USB Audio)", "Windows WASAPI", 2, 0,
                                             48000.0, 0.0, 0.0)
    header.refresh()
    from PySide6.QtCore import Qt

    # "Mic" (the default input), not "Default": short enough that the header's combo can show it
    # whole. Which input it means is in the item's tooltip.
    assert header.input.itemText(0) == "Mic"
    assert "default input" in header.input.itemData(0, Qt.ItemDataRole.ToolTipRole)
    header.input.setCurrentIndex(2)                     # In 2
    assert not track.use_default_input and track.input_channel == 1
    header.input.setCurrentIndex(0)
    assert track.use_default_input
