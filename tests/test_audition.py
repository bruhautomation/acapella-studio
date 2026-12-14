"""Hearing the recording while editing it: note audition and scrubbing."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio, _short_fades  # noqa: E402
from acapella.dsp.analysis import hz_to_midi  # noqa: E402
from acapella.dsp import analysis  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.pitch_editor import PitchEditor  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR, add_take, sing_part  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def studio(tmp_path):
    s = Studio(Session.new("Audition"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    s.project.settings.sample_rate = SR
    s.save_project(tmp_path / "Audition")
    add_take(s.session, 0, sing_part(0, cents_flat=0.0), correct=False)
    # Pretend the device is open; the engine can hold a preview without one.
    s.audio.ready = True
    yield s
    s.engine.close()


def preview_of(studio: Studio) -> np.ndarray | None:
    return studio.engine._preview


# -- fades ------------------------------------------------------------------
def test_short_fades_taper_both_ends():
    audio = np.ones(1000, dtype=np.float32)
    faded = _short_fades(audio, 48000, ms=5.0)
    assert faded[0] == pytest.approx(0.0)
    assert faded[-1] == pytest.approx(0.0)
    assert faded[500] == pytest.approx(1.0)


def test_short_fades_cope_with_a_tiny_buffer():
    assert _short_fades(np.ones(3, dtype=np.float32), 48000).shape == (3,)


# -- note audition ----------------------------------------------------------
def test_auditioning_a_note_plays_that_slice(studio):
    clip = studio.project.clips[0]
    assert studio.audition_clip_note(clip.id, 0.1, 0.6)
    played = preview_of(studio)
    assert played is not None
    assert played.shape[1] == 2, "previews are stereo"
    assert len(played) == pytest.approx(0.5 * SR, rel=0.05)
    assert np.max(np.abs(played)) > 0.01


def test_auditioning_shifts_the_pitch_when_asked(studio):
    clip = studio.project.clips[0]
    studio.audition_clip_note(clip.id, 0.05, 0.55, semitones=0.0)
    plain = preview_of(studio).mean(axis=1).copy()
    studio.audition_clip_note(clip.id, 0.05, 0.55, semitones=4.0)
    shifted = preview_of(studio).mean(axis=1).copy()

    heard = float(hz_to_midi(analysis.analyze_f0(plain, SR).median_hz()))
    moved = float(hz_to_midi(analysis.analyze_f0(shifted, SR).median_hz()))
    assert moved - heard == pytest.approx(4.0, abs=0.35)


def test_auditioning_refuses_the_impossible(studio):
    clip = studio.project.clips[0]
    assert not studio.audition_clip_note("nope", 0.0, 0.5)
    assert not studio.audition_clip_note(clip.id, 0.0, 0.001), "too short to hear"

    studio.audio.ready = False
    assert not studio.audition_clip_note(clip.id, 0.0, 0.5)


def test_stop_audition_clears_it(studio):
    clip = studio.project.clips[0]
    studio.audition_clip_note(clip.id, 0.1, 0.5)
    assert preview_of(studio) is not None
    studio.stop_audition()
    assert preview_of(studio) is None


# -- scrubbing --------------------------------------------------------------
def test_scrubbing_plays_a_grain_of_the_mix(studio):
    studio.request_render("scrub test")
    assert studio.wait_for_render(120)
    assert studio.scrub(2.0)
    played = preview_of(studio)
    assert played is not None
    assert len(played) == pytest.approx(0.09 * SR, rel=0.2)


def test_scrubbing_past_the_end_does_nothing(studio):
    studio.request_render("scrub test")
    assert studio.wait_for_render(120)
    assert not studio.scrub(10_000.0)


def test_scrubbing_before_a_render_does_nothing(studio):
    """There is nothing to scrub until a mix exists, and asking must not raise.

    The fixture imports a score, which queues a render on the 0.18 s debounce,
    so "no render has landed yet" was a race against that worker rather than a
    stated precondition -- it held only while the first render was slow, and
    started failing under load once it was not. Settle the queued render, then
    put the state back to "no mix" explicitly.
    """
    studio.wait_for_render(120)
    studio.render_state.last_result = None
    assert not studio.scrub(1.0)


# -- the editor -------------------------------------------------------------
@pytest.fixture
def editor(qt_app, studio):
    ed = PitchEditor(studio)
    ed.resize(900, 480)
    clip = studio.project.clips[0]
    ed.clip_id = clip.id
    ed._compute(studio.renderer.analyse(clip))
    qt_app.processEvents()
    assert ed.analysis is not None and ed.analysis.notes
    return ed


def press(widget, x, y, button=Qt.MouseButton.LeftButton):
    widget.eventFilter(widget.plot.viewport(), QMouseEvent(
        QEvent.Type.MouseButtonPress, QPointF(x, y), button, button,
        Qt.KeyboardModifier.NoModifier))


def release(widget, x, y, button=Qt.MouseButton.LeftButton):
    widget.eventFilter(widget.plot.viewport(), QMouseEvent(
        QEvent.Type.MouseButtonRelease, QPointF(x, y), button,
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))


def viewport_pos(editor, seconds, midi):
    """Where a (time, pitch) point lands inside the plot viewport."""
    scene = editor.plot.plotItem.vb.mapViewToScene(pg_point(seconds, midi))
    return editor.plot.mapFromScene(scene)


def pg_point(x, y):
    from PySide6.QtCore import QPointF as P

    return P(x, y)


def test_clicking_a_note_selects_and_sounds_it(editor, studio):
    note = editor.analysis.notes[0]
    from acapella.dsp.correct import note_key

    pos = viewport_pos(editor, note.start + note.duration / 2, note.midi)
    press(editor, pos.x(), pos.y())
    assert editor.selected_key == note_key(note.start)
    assert preview_of(studio) is not None
    release(editor, pos.x(), pos.y())


def test_clicking_the_background_moves_the_playhead(editor, studio):
    seen = []
    editor.seekRequested.connect(seen.append)
    pos = viewport_pos(editor, 1.2, 20)          # far below any note
    press(editor, pos.x(), pos.y())
    assert seen, "a click on the background should seek"
    assert editor._scrubbing
    release(editor, pos.x(), pos.y())
    assert not editor._scrubbing


def test_dragging_a_note_commits_an_offset_on_release(editor, studio, qt_app):
    from acapella.dsp.correct import note_key

    note = editor.analysis.notes[0]
    key = note_key(note.start)
    start = viewport_pos(editor, note.start + note.duration / 2, note.midi)
    press(editor, start.x(), start.y())

    # Simulate the drag by driving the editor's own state, since a synthetic
    # move event carries no held-button state through Qt.
    editor._drag_semitones = 2
    release(editor, start.x(), start.y())

    clip = studio.project.clip_by_id(editor.clip_id)
    assert clip.note_edits[key].pitch == pytest.approx(2.0)
    # Moving one note says nothing about the rest of the take, so it must not
    # switch automatic correction on for the whole clip.
    assert not clip.correction.enabled


def test_right_click_deletes_a_note_and_brings_it_back(editor, studio):
    from acapella.dsp.correct import note_key

    note = editor.analysis.notes[0]
    key = note_key(note.start)
    pos = viewport_pos(editor, note.start + note.duration / 2, note.midi)
    press(editor, pos.x(), pos.y(), Qt.MouseButton.RightButton)

    clip = studio.project.clip_by_id(editor.clip_id)
    assert clip.note_edits[key].mute, "right-click is delete"
    pos = viewport_pos(editor, note.start + note.duration / 2, note.midi)
    press(editor, pos.x(), pos.y(), Qt.MouseButton.RightButton)
    assert key not in clip.note_edits, "and again brings it back, leaving nothing"


def test_space_asks_to_play_from_the_playhead(editor, studio):
    from PySide6.QtGui import QKeyEvent

    asked = []
    editor.playRequested.connect(asked.append)
    editor.keyPressEvent(QKeyEvent(
        QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    assert asked == [pytest.approx(studio.position_beat)]


def test_the_playhead_follows_the_transport_in_clip_time(editor, studio):
    editor.set_playhead(2.0)
    tm = studio.project.score.tempo_map
    expected = tm.beat_to_time(2.0) - editor.clip_origin_seconds()
    assert editor._playhead.value() == pytest.approx(expected, abs=1e-6)


def test_listen_can_be_switched_off(editor, studio):
    studio.stop_audition()
    editor.listen.setChecked(False)
    note = editor.analysis.notes[0]
    from acapella.dsp.correct import note_key

    editor._audition_note("", note_key(note.start), 0)
    assert preview_of(studio) is None


# -- is what you hear what you will get? ------------------------------------
@pytest.fixture
def tuned_studio(tmp_path):
    """A take sung 40 cents flat, with correction switched on."""
    s = Studio(Session.new("Corrected"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    s.project.settings.sample_rate = SR
    s.save_project(tmp_path / "Corrected")
    clip = add_take(s.session, 0, sing_part(0, cents_flat=40.0), correct=True)
    clip.correction.vibrato_retain = 0.0
    s.audio.ready = True
    yield s
    s.engine.close()


def heard_pitch(studio: Studio) -> float:
    played = preview_of(studio).mean(axis=1)
    return float(hz_to_midi(analysis.analyze_f0(played, SR).median_hz()))


def test_the_audition_is_the_corrected_note_not_the_flat_one(tuned_studio):
    """Clicking a note must sound like the render, not like the raw take."""
    from tests.midi_fixtures import CHORDS

    clip = tuned_studio.project.clips[0]
    note = tuned_studio.renderer.analyse(clip).notes[0]
    written = CHORDS[0][0]

    assert tuned_studio.audition_clip_note(clip.id, note.start, note.end)
    assert heard_pitch(tuned_studio) == pytest.approx(written, abs=0.15)


def test_asking_for_the_raw_take_gives_the_flat_note(tuned_studio):
    from tests.midi_fixtures import CHORDS

    clip = tuned_studio.project.clips[0]
    note = tuned_studio.renderer.analyse(clip).notes[0]

    assert tuned_studio.audition_clip_note(
        clip.id, note.start, note.end, corrected=False
    )
    assert heard_pitch(tuned_studio) == pytest.approx(CHORDS[0][0] - 0.4, abs=0.15)


def test_dragging_moves_from_the_written_pitch_not_the_sung_one(tuned_studio):
    """Sliding a note up two lands two above the target, still corrected."""
    from acapella.dsp.correct import note_key
    from tests.midi_fixtures import CHORDS

    clip = tuned_studio.project.clips[0]
    note = tuned_studio.renderer.analyse(clip).notes[0]
    key = note_key(note.start)

    assert tuned_studio.audition_clip_note(
        clip.id, note.start, note.end, semitones=2.0, note_key=key
    )
    assert heard_pitch(tuned_studio) == pytest.approx(CHORDS[0][0] + 2, abs=0.2)


def test_the_audition_honours_the_max_shift_guard(tuned_studio):
    """A note the corrector refuses to move must not be moved in the preview."""
    from tests.midi_fixtures import CHORDS

    clip = tuned_studio.project.clips[0]
    clip.correction.max_shift_semitones = 0.1     # 40 cents flat is now "too far"
    note = tuned_studio.renderer.analyse(clip).notes[0]

    tuned_studio.audition_clip_note(clip.id, note.start, note.end)
    assert heard_pitch(tuned_studio) == pytest.approx(CHORDS[0][0] - 0.4, abs=0.15)


def test_a_bypassed_note_auditions_untouched(tuned_studio):
    from acapella.dsp.correct import note_key
    from tests.midi_fixtures import CHORDS

    clip = tuned_studio.project.clips[0]
    note = tuned_studio.renderer.analyse(clip).notes[0]
    clip.note_edit(note_key(note.start)).bypass = True

    tuned_studio.audition_clip_note(clip.id, note.start, note.end)
    assert heard_pitch(tuned_studio) == pytest.approx(CHORDS[0][0] - 0.4, abs=0.15)
