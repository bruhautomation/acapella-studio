"""The shared playback model: scrubs that always end, play from the playhead in every
mode, any range looped, notes heard as their part plays them, dialogs' own sources,
patterns in their own time, edits heard before the next play."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from acapella.audio.engine import TransportState  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from tests.test_clip_edit import make  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["test"])


@pytest.fixture
def studio(tmp_path):
    st = make(tmp_path)
    st.audio.ready = True
    log = []
    st._log = log
    eng = st.engine
    eng.preview = lambda samples: log.append(("preview", len(samples)))
    eng.stop_preview = lambda: log.append(("stop_preview",))
    real_scrub, real_stop = st.scrub, st.stop_audition
    st.scrub = lambda beat, seconds=0.09: log.append(("scrub", round(beat, 3)))
    st.stop_audition = lambda: log.append(("stop_audition",))
    yield st
    st.shutdown()


def test_the_pitch_editor_scrub_always_ends(studio, app):
    """Bug: releasing a scrub in the Pitch tab never ended the server's drag (it looped
    ~80 ms for ever) and it scrubbed over playback too."""
    from acapella.ui.pitch_editor import PitchEditor

    editor = PitchEditor(studio)
    editor._scrubbing = True
    editor._seek_to(1.0, scrub=True)
    assert ("scrub", round(studio.position_beat, 3)) in studio._log and studio.playback.scrubbing
    editor._on_release(None)
    assert studio._log[-1] == ("stop_audition",) and not studio.playback.scrubbing
    # While playing, a scrub moves the playhead and plays on from there: no grain.
    studio._log.clear()
    studio.engine._state = TransportState.PLAYING
    editor._scrubbing = True
    editor._seek_to(2.0, scrub=True)
    assert not any(e[0] == "scrub" for e in studio._log)
    editor._on_release(None)
    studio.engine._state = TransportState.STOPPED
    editor.close()


def test_a_new_scrub_owner_ends_the_old_one(studio):
    pb = studio.playback
    pb.scrub_to(4.0, owner="ruler")
    pb.scrub_to(5.0, owner="pitch")          # another view takes over: the first is ended
    assert ("stop_audition",) in studio._log
    studio._log.clear()
    pb.scrub_end("ruler")                    # not the owner any more: nothing happens
    assert studio._log == []
    pb.scrub_end("pitch")
    assert studio._log == [("stop_audition",)]


def test_space_plays_from_the_playhead_in_loop_mode_too(studio):
    pb = studio.playback
    started = []
    studio.play = lambda from_beat=None, to_beat=None: started.append(from_beat)
    pb.loop(8.0, 16.0)
    assert studio.project.settings.play_mode == "loop" and pb.active_loop() == (8.0, 16.0)
    assert studio.engine.loop_enabled
    studio.seek_beat(10.0)
    pb.play()
    assert started[-1] == 10.0                # inside the loop: from the playhead
    studio.seek_beat(2.0)
    pb.play()
    assert started[-1] == 8.0                 # outside: from the loop's start
    studio.set_play_mode("song")
    pb.play(3.5)
    assert started[-1] == 3.5


def test_notes_are_heard_as_their_part_plays_them(studio):
    pb = studio.playback
    keys = studio.add_instrument_track("Keys", preset="organ")
    part = studio.project.part_for_track(keys)
    assert pb.audition([60], part_id=part.id) == "rendered"          # classic: the synth itself
    voice = studio.project.tracks[0]
    assert pb.audition([60], part_id=voice.part_id) == "guide"        # a sung part: the guide tone
    assert pb.audition([60, 64, 67], part_id=voice.part_id) == "guide"


def test_realtime_audition_is_live_midi_with_a_note_off(studio, monkeypatch):
    calls = []

    class Bridge:
        active = True

        def midi_track(self):
            return keys

        def forget(self):
            pass

    keys = studio.add_instrument_track("Keys", preset="organ")
    monkeypatch.setattr(Studio, "realtime", property(lambda self: True))
    studio._bridge = Bridge()
    studio.selected_track_id = keys.id
    studio.engine.call = lambda cmd, **kw: calls.append((cmd, kw)) or {}
    try:
        how = studio.playback.audition([62], track_id=keys.id, seconds=0.01)
        assert how == "live" and calls == [("midi_note", {"notes": [[62, 96]], "on": True})]
        time.sleep(0.02)
        studio.playback.tick()
        assert calls[-1] == ("midi_note", {"notes": [[62, 96]], "on": False})
    finally:
        studio._bridge = None
        monkeypatch.undo()


def test_a_dialog_source_has_its_own_playhead_and_stops(studio):
    pb = studio.playback
    sr = 48000
    src = pb.load_source("import preview", np.zeros(sr * 2, np.float32), sr)
    pb.play_source(0.5)
    assert pb.playing and studio._log[-1][0] == "preview"
    time.sleep(0.05)
    assert pb.source_position() > 0.5
    pb.stop()
    assert not pb.playing and ("stop_preview",) in studio._log
    stopped_at = pb.source_position()
    pb.seek_source(1.5)
    assert pb.source_position() == 1.5 and stopped_at < 1.5
    pb.scrub_source(0.25)
    assert studio._log[-1][0] == "preview"
    pb.unload_source()
    assert pb.source is None


def test_play_waits_for_an_edit_made_just_before(studio):
    """Play right after an edit used to start on the stale mix (the render waits out a
    0.18 s debounce); now the render runs at once and Play waits for it."""
    import threading

    started = []
    studio.play = lambda from_beat=None, to_beat=None: started.append(time.monotonic())
    done = threading.Event()

    def worker():
        while time.monotonic() < studio._render_deadline:
            time.sleep(0.005)
        time.sleep(0.03)                     # the render itself
        done.set()
    studio._render_deadline = time.monotonic() + 5.0     # a long debounce still running
    studio._render_thread = threading.Thread(target=worker, daemon=True)
    studio._render_thread.start()
    t0 = time.monotonic()
    studio.playback.play(0.0)
    assert done.is_set() and started and started[0] - t0 < 1.0   # not the 5 s debounce


def test_a_pattern_plays_in_its_own_time(studio, app):
    from acapella.ui.notes import NoteEditor

    keys = studio.add_instrument_track("Keys", preset="organ")
    riff = studio.create_note_pattern("Riff", bars=1)
    studio.add_score_notes(riff.id, [(0, 1, 48), (1, 2, 50)])
    studio.paint_pattern(keys.id, riff.id, 8.0, 12.0)
    editor = NoteEditor(studio)
    editor.show_pattern(riff.id)
    assert editor.canvas.pattern is not None
    studio.seek_beat(20.0)
    editor.ruler._scrub_to(2.0)               # the pattern's beat 2, not the song's
    assert abs(studio.position_beat - 20.0) < 1e-6
    src = studio.playback.source
    assert src is not None and src.loop and src.meta["pattern_id"] == riff.id
    assert abs(studio.playback.source_position() - 2.0) < 1e-6
    editor.play_pattern()
    assert studio.playback.playing
    editor.set_playhead(20.0)                 # the song's playhead is ignored
    assert abs(editor.canvas.playhead_beat - studio.playback.source_position()) < 0.2
    editor.play_pattern()                     # again: stops
    assert not studio.playback.playing
    editor.close()


def test_painting_a_beat_is_heard(studio, app):
    from acapella.ui.beatbox_editor import BeatBoxEditor

    heard = []
    studio.add_beat_track()
    made = studio.create_pattern("Groove", bars=1)
    editor = BeatBoxEditor(studio)
    editor.refresh()
    editor.set_pattern(made.id)
    editor.grid.laneAuditioned.connect(heard.append)
    pattern = studio.project.pattern_by_id(editor.current_pattern_id()) if editor.current_pattern_id() else None
    if pattern is None:
        pytest.skip("no drum pattern to paint")
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    rect = editor.grid.cell_rect(0, 1)
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(rect.center()), QPointF(rect.center()),
                     Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    editor.grid.mousePressEvent(ev)
    assert heard
    editor.play_pattern()
    assert studio.playback.playing and studio.playback.source.loop
    editor.play_pattern()
    assert not studio.playback.playing
    editor.close()


def test_the_midi_import_screen_plays_a_whole_track_with_a_playhead(studio, app, tmp_path):
    from PySide6.QtWidgets import QWidget

    from acapella.ui.dialogs import MidiImportDialog
    from tests.test_midi_split import satb

    host = QWidget()
    host.studio = studio
    dialog = MidiImportDialog(satb(tmp_path), host)
    assert dialog.play(0, 1.0)
    src = studio.playback.source
    assert src is not None and studio.playback.playing and src.meta["row"] == 0
    assert abs(studio.playback.source_position() - 1.0) < 0.2
    dialog._follow()
    assert dialog._strips[0].playhead >= 1.0 and dialog._strips[1].playhead == -1.0
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    dialog.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    assert not studio.playback.playing                       # Space stops it
    dialog.reject()
    assert studio.playback.source is None                     # and it never outlives the dialog


def test_a_take_plays_on_its_own(studio, monkeypatch):
    take = studio.project.takes[0] if studio.project.takes else None
    if take is None:
        from acapella.core.model import Take

        take = Take(id="take_x", track_id=studio.project.tracks[0].id, file="x.wav")
        studio.project.takes.append(take)
    monkeypatch.setattr(studio.renderer, "take_audio", lambda tid: (np.zeros(48000, np.float32), 48000))
    assert studio.playback.play_take(take.id, 0.25)
    assert studio.playback.source.meta["take_id"] == take.id and studio.playback.playing
    studio.playback.stop()
    assert not studio.playback.playing
    # By default it starts after the latency and the count-in.
    take.preroll, take.latency_samples = 0.5, 4800
    studio.playback.unload_source()
    studio.playback.play_take(take.id)
    assert abs(studio.playback.source._started_from - 0.6) < 1e-6
    studio.playback.stop()
