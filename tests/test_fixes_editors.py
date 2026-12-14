"""The editors' half of the nine-way review, each fix reproduced then held.

One test (or a few) per finding, driving the real widgets offscreen. The
performance ones assert the *work done* -- notes painted, cells painted, plot
items rebuilt, commits made -- rather than a wall-clock figure, which would
fail on a slower machine and pass on a faster one with the bug still in.

    F61  the Beat Box step grid repainted in lanes x steps x hits
    F62  the piano roll painted every note of the whole song every frame
    F63  the piano keyboard drifted off the canvas's rows
    F64  an undo inside the slider settle window re-applied the queued value
    F65  the Tighten slider committed an undo step per notch
    F66  another part's pitch analysis ran on the GUI thread
    F67  the octave buttons put every note outside the rows the roll draws
    F68  the pitch editor kept the written notes it loaded with
    F69  at a wide zoom every drag lengthened a note instead of moving it
    F70  drawing a note with the pencil was two undo steps
    F71  "Soften the s sounds" de-essed another part's whole take
    F72  the pitch editor rebuilt every plot item on every drag frame
    F76  long unwrapped hint labels set the window's minimum width
    F104 load() forked a new pYIN worker every time it was called
    F109 the octave buttons were narrower than their own minimum
    F113 the empty state named a "New" button that did not exist
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt  # noqa: E402
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QRegion  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from acapella.core.model import DrumHit, Note  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.dsp import correct as co  # noqa: E402
from acapella.dsp import drums  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.beatbox_editor import BeatBoxEditor, StepGrid  # noqa: E402
from acapella.ui.beats_view import BeatsView  # noqa: E402
from acapella.ui.notes import (  # noqa: E402
    MIN_PX_PER_BEAT, NoteEditor, edge_grab,
)
from acapella.ui.pitch_editor import PitchEditor  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_beat_studio import beatboxed, record_into  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402
from tests.test_sampler import GROOVE  # noqa: E402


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


def sung(midi: float, seconds: float = 1.2) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


def send(widget, kind, x, y, button=Qt.MouseButton.LeftButton, buttons=None):
    if buttons is None:
        buttons = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
    QApplication.sendEvent(widget, QMouseEvent(
        kind, QPointF(x, y), QPointF(widget.mapToGlobal(QPoint(int(x), int(y)))),
        button, buttons, Qt.KeyboardModifier.NoModifier,
    ))


def paint(widget, region: QRegion | None = None) -> None:
    """One real paint pass, honouring a dirty region the way Qt would."""
    image = QImage(max(1, widget.width()), max(1, widget.height()),
                   QImage.Format.Format_ARGB32)
    image.fill(0)
    widget.render(image, QPoint(0, 0),
                  region if region is not None else QRegion(widget.rect()))


class Counter:
    """Count calls to one method of a class, and put it back afterwards."""

    def __init__(self, owner, name: str) -> None:
        self.owner, self.name, self.n = owner, name, 0
        self.real = getattr(owner, name)

        def counted(*args, **kwargs):
            self.n += 1
            return self.real(*args, **kwargs)

        setattr(owner, name, counted)

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        setattr(self.owner, self.name, self.real)


# ==========================================================================
# F61 -- the Beat Box step grid
# ==========================================================================
def loop_pattern(studio: Studio, bars: int = 4, division: int = 16):
    """A beatboxed loop: hats on every step, kick on each beat, snare behind."""
    pattern = studio.create_pattern("Loop", bars=bars)
    studio.set_pattern_grid(pattern.id, division=division)
    pattern = studio.project.pattern_by_id(pattern.id)
    per_beat = division // 4
    for bar in range(bars):
        for step in range(per_beat * 4):
            beat = bar * 4 + step / per_beat
            pattern.hits.append(DrumHit(beat=beat, lane="hat", velocity=0.8))
            if step % per_beat == 0:
                pattern.hits.append(DrumHit(beat=beat, lane="kick", velocity=1.0))
            if step % (2 * per_beat) == per_beat:
                pattern.hits.append(DrumHit(beat=beat, lane="snare", velocity=0.9))
    return pattern


@pytest.fixture
def beatbox(qt_app, studio):
    widget = BeatBoxEditor(studio)
    widget.resize(1200, 500)
    pattern = loop_pattern(studio)
    widget.refresh()
    widget.set_pattern(pattern.id)
    widget.grid.resize(widget.grid.sizeHint())
    qt_app.processEvents()
    return widget, studio, pattern


def test_the_hit_map_says_exactly_what_asking_cell_by_cell_said(beatbox):
    """The one walk has to agree with hits_on_step, including at zero velocity."""
    widget, _studio, pattern = beatbox
    pattern.hits.append(DrumHit(beat=2.0, lane="open_hat", velocity=0.0))
    grid = widget.grid
    mapped = StepGrid.hit_map(pattern)
    for lane in drums.LANES:
        for step in range(grid.steps()):
            assert ((lane, step) in mapped) == grid.is_on(lane, step), (lane, step)
            if (lane, step) in mapped:
                assert mapped[(lane, step)] == pytest.approx(
                    grid.velocity_at(lane, step)
                )


def test_a_grid_paint_walks_the_hits_once_instead_of_once_a_cell(beatbox):
    widget, _studio, _pattern = beatbox
    with Counter(Studio, "hits_on_step") as asked:
        paint(widget.grid)
    assert asked.n == 0, "a paint must not scan the hits once per cell"


def test_a_grid_paint_only_draws_the_cells_in_the_dirty_rect(beatbox):
    """The grid is 13425 px wide at the sizes its own two controls offer."""
    widget, _studio, _pattern = beatbox
    grid = widget.grid
    steps = grid.steps()
    cell = grid.cell_rect(1, 5)

    with Counter(StepGrid, "cell_rect") as whole:
        paint(grid)
    with Counter(StepGrid, "cell_rect") as one:
        paint(grid, QRegion(cell))
    assert whole.n == len(drums.LANES) * steps, "the whole grid when it is all dirty"
    assert one.n <= len(drums.LANES) * 2, (
        f"{one.n} cells painted for a one-cell dirty rect"
    )


def test_crossing_a_cell_mid_drag_invalidates_only_that_cell(beatbox):
    """update() with no rect asked Qt to repaint all 4 x 512 cells."""
    widget, _studio, _pattern = beatbox
    grid = widget.grid
    regions: list = []
    real = StepGrid.update

    def recorded(self, *args):
        regions.append(args)
        return real(self, *args)

    StepGrid.update = recorded
    try:
        x0, y = grid.cell_rect(1, 0).center().x(), grid.cell_rect(1, 0).center().y()
        send(grid, QEvent.Type.MouseButtonPress, x0, y)
        regions.clear()
        for step in range(1, 6):
            x = grid.cell_rect(1, step).center().x()
            send(grid, QEvent.Type.MouseMove, x, y, buttons=Qt.MouseButton.LeftButton)
    finally:
        StepGrid.update = real
    assert len(regions) == 5, "one repaint per cell crossed"
    assert all(args and isinstance(args[0], QRect) for args in regions), (
        "each one has to name the cell it changed"
    )
    assert all(args[0].width() <= StepGrid.STEP_WIDTH for args in regions)


# ==========================================================================
# F62 -- the piano roll
# ==========================================================================
def long_song(studio: Studio, bars: int = 160) -> None:
    """A note every half beat in every part: what a real arrangement is."""
    for part in studio.project.score.parts:
        part.notes = [
            Note(start_beat=i * 0.5, end_beat=i * 0.5 + 0.45,
                 pitch=60 + (i % 5), velocity=100)
            for i in range(bars * 8)
        ]


def test_the_roll_only_paints_the_notes_in_the_dirty_rect(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(700, 520)
    long_song(studio)
    editor.refresh()
    editor.canvas.set_zoom(48.0)
    qt_app.processEvents()
    canvas = editor.canvas
    total = sum(len(p.notes) for p in studio.project.score.parts)
    assert total > 4000, "the point of this test is a song that does not fit"

    viewport = QRect(0, 0, 640, canvas.height())
    draws = {"n": 0}
    real_rect, real_fill = QPainter.drawRect, QPainter.fillRect

    def counted_rect(self, *a, **k):
        draws["n"] += 1
        return real_rect(self, *a, **k)

    def counted_fill(self, *a, **k):
        draws["n"] += 1
        return real_fill(self, *a, **k)

    QPainter.drawRect, QPainter.fillRect = counted_rect, counted_fill
    try:
        paint(canvas, QRegion(viewport))
    finally:
        QPainter.drawRect, QPainter.fillRect = real_rect, real_fill

    on_screen = canvas.beat_at(viewport.right()) - canvas.beat_at(viewport.left())
    visible = sum(1 for p in studio.project.score.parts for n in p.notes
                  if n.start_beat <= on_screen + 2)
    assert draws["n"] < visible * 4 + 200, (
        f"{draws['n']} rect draws for {visible} visible notes of {total}"
    )
    assert draws["n"] < total, "the whole score was being drawn every frame"


def test_a_note_dragged_in_from_off_screen_is_still_drawn(qt_app, studio):
    """The cull has to allow for where the drag has moved a note to."""
    editor = NoteEditor(studio)
    editor.resize(700, 520)
    long_song(studio, bars=8)
    editor.refresh()
    editor.canvas.set_zoom(48.0)
    qt_app.processEvents()
    canvas = editor.canvas
    note = canvas.part.notes[20]
    canvas.selected = {note.id}
    canvas._mode = "move"
    canvas._delta_beats = -8.0

    lo, hi = canvas._visible_beats(QRect(0, 0, 200, canvas.height()))
    assert lo <= note.start_beat + canvas._delta_beats, (
        "a note dragged leftwards into the dirty rect must survive the cull"
    )
    assert note.end_beat >= lo and note.start_beat <= hi


# ==========================================================================
# F63 -- the piano keyboard and the canvas's rows
# ==========================================================================
def test_the_keyboard_follows_the_canvas_when_the_part_changes(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 700)
    editor.show()
    qt_app.processEvents()

    parts = studio.project.score.parts
    # Two parts with very different ranges, so the canvas re-fits its rows.
    parts[0].notes = [Note(start_beat=i, end_beat=i + 0.5, pitch=55 + 2 * i)
                      for i in range(16)]
    parts[1].notes = [Note(start_beat=i, end_beat=i + 0.5, pitch=60 + (i % 4))
                      for i in range(4)]
    for part in parts:
        editor._load(part.id)
        assert editor.keys.row_h == editor.canvas.row_height()
        assert (editor.keys.lowest, editor.keys.highest) == (
            editor.canvas.lowest, editor.canvas.highest
        )
        for pitch in range(editor.canvas.lowest, editor.canvas.highest + 1):
            y = editor.canvas.y_of(pitch)
            assert editor.keys.pitch_at(y) == pitch, (
                f"the key drawn beside row {pitch} is {editor.keys.pitch_at(y)}"
            )


def test_a_click_below_the_last_key_auditions_nothing(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 700)
    editor.show()
    qt_app.processEvents()
    heard: list[int] = []
    editor.keys.pitchPressed.connect(heard.append)

    send(editor.keys, QEvent.Type.MouseButtonPress, 10, 4)
    assert heard, "a click on a key still sounds it"
    heard.clear()
    below = (editor.keys.highest - editor.keys.lowest + 2) * editor.keys.row_h
    send(editor.keys, QEvent.Type.MouseButtonPress, 10, below)
    assert heard == [], "a click in the blank space below the keys is not a pitch"


# ==========================================================================
# F64 -- a pending slide when the project is replaced under the editor
# ==========================================================================
@pytest.fixture
def pitch(qt_app, studio):
    _take, clip = add_audio(
        studio, np.concatenate([sung(67, 0.8), sung(71, 0.8)]), track_index=0
    )
    editor = PitchEditor(studio)
    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.resize(1000, 520)
    editor.listen.setChecked(False)
    editor.clip_id = clip.id
    editor._compute(studio.renderer.analyse(clip))
    assert editor.analysis is not None and len(editor.analysis.notes) >= 2
    return editor, studio, clip


def select_a_note(editor) -> str:
    note = editor.analysis.notes[0]
    key = co.note_key_for(editor.analysis, note)
    editor.selected_key = key
    editor.selected_clip_id = ""
    editor._sync_panel()
    return key


def test_an_undo_discards_a_pending_slide_instead_of_re_applying_it(pitch):
    editor, studio, clip = pitch
    key = select_a_note(editor)
    editor._set_note_field("", key, "gain_db", -6.0)
    assert studio.project.clip_by_id(clip.id).note_edits[key].gain_db == -6.0

    editor.sliders["vibrato"][0].valueChanged.emit(20.0)
    assert editor._pending is not None, "the slide is held, not committed"

    assert studio.undo()
    editor.load(editor.clip_id)                 # what _refresh_all does
    editor._flush_sliders()                     # what the settle timer does

    restored = studio.project.clip_by_id(clip.id)
    assert restored.note_edits == {}, "the undone edit must stay undone"
    assert studio.session.can_redo, "and redo must survive it"


def test_a_pending_slide_still_lands_when_the_selection_changes(pitch):
    """The other half of F64, which the existing tests already hold."""
    editor, studio, clip = pitch
    key = select_a_note(editor)
    editor.sliders["gain_db"][0].valueChanged.emit(-4.0)

    other = co.note_key_for(editor.analysis, editor.analysis.notes[1])
    editor.selected_key = other
    editor._slider_moved("gain_db", -1.0)       # selecting another note flushes
    assert studio.project.clip_by_id(clip.id).note_edits[key].gain_db == -4.0


def test_an_undo_discards_the_beat_boxs_pending_grid_change(beatbox):
    widget, studio, pattern = beatbox
    widget.swing.valueChanged.emit(25.0)
    widget._flush_grid()
    assert studio.project.pattern_by_id(pattern.id).swing == pytest.approx(0.25)

    widget.strength.valueChanged.emit(40.0)
    assert widget._pending, "the slide is held, not committed"
    assert studio.undo()
    widget.refresh()                            # what _refresh_all does
    widget._flush_grid()

    after = studio.project.pattern_by_id(pattern.id)
    assert after.swing == pytest.approx(0.0), "the undone swing stays undone"
    assert after.strength == pytest.approx(1.0), "and the queued value never landed"
    assert studio.session.can_redo


# ==========================================================================
# F65 -- the Tighten slider
# ==========================================================================
@pytest.fixture
def beats(qt_app, tmp_path):
    studio = make(tmp_path)
    studio.project.settings.sample_rate = SR
    track = studio.add_beat_track()
    record_into(studio, track, beatboxed(studio, GROOVE))
    clip = studio.project.clips[-1]
    view = BeatsView(studio)
    view.resize(1000, 400)
    view.listen = lambda: False
    view.load(clip.id)
    yield view, studio, clip
    studio.engine.close()


def test_a_tighten_drag_is_one_commit_and_one_undo_step(beats):
    view, studio, clip = beats
    depth = len(studio.session._undo)
    with Counter(Studio, "set_beat_grid") as commits:
        for value in (10.0, 20.0, 30.0, 40.0, 50.0):
            view.tighten.valueChanged.emit(value)
        assert commits.n == 0, "nothing commits while the hand moves"
        view._flush_grid()
        assert commits.n == 1, "one commit when it settles"
    assert studio.project.clip_by_id(clip.id).beat_quantize == pytest.approx(0.5)
    assert len(studio.session._undo) == depth + 1


def test_the_grid_choice_still_commits_at_once(beats):
    view, studio, clip = beats
    view.division.setCurrentIndex(view.division.findData(8))
    assert studio.project.clip_by_id(clip.id).beat_division == 8


def test_an_undo_discards_the_beats_views_pending_tighten(beats):
    view, studio, clip = beats
    view.tighten.valueChanged.emit(100.0)
    view._flush_grid()
    assert studio.project.clip_by_id(clip.id).beat_quantize == pytest.approx(1.0)

    view.tighten.valueChanged.emit(40.0)
    assert view._pending
    assert studio.undo()
    view.load(view.clip_id)
    view._flush_grid()
    assert studio.project.clip_by_id(clip.id).beat_quantize == pytest.approx(0.0)
    assert studio.session.can_redo


# ==========================================================================
# F66 / F104 -- pitch analysis and the GUI thread
# ==========================================================================
def test_opening_a_clip_never_analyses_another_part_on_the_gui_thread(qt_app, studio):
    _s, soprano = add_audio(studio, sung(72), track_index=0)
    _a, _alto = add_audio(studio, sung(64), track_index=1)
    studio.renderer.analyse(soprano)             # this clip is warm, the alto is not

    editor = PitchEditor(studio)

    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.resize(900, 480)
    editor.listen.setChecked(False)
    editor.clip_id = soprano.id
    here = threading.get_ident()
    ran_here: list[str] = []
    real = Renderer.analyse

    def watched(self, clip, *a, **k):
        if threading.get_ident() == here:
            ran_here.append(clip.id)
        return real(self, clip, *a, **k)

    Renderer.analyse = watched
    try:
        editor._compute(studio.renderer.analyse(soprano))
    finally:
        Renderer.analyse = real
    assert all(clip_id == soprano.id for clip_id in ran_here), (
        f"another part's pitch pass ran on the GUI thread: {ran_here}"
    )
    assert editor.analysis is not None, "the clip itself is still drawn at once"


def test_the_ghosts_are_filled_in_by_the_worker_rather_than_waited_for(qt_app, studio):
    _s, soprano = add_audio(studio, sung(72), track_index=0)
    _a, _alto = add_audio(studio, sung(64), track_index=1)
    editor = PitchEditor(studio)
    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.resize(900, 480)
    editor.listen.setChecked(False)
    editor.clip_id = soprano.id

    editor._compute(studio.renderer.analyse(soprano))   # the alto is cold
    assert editor.analysis is not None, "this clip is drawn straight away"
    assert editor.ghosts == [], "without waiting for the other part's pYIN pass"

    deadline = time.monotonic() + 60.0
    while not editor.ghosts and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.02)
    assert editor.ghosts, "and the alto turns up when its analysis arrives"


def test_reloading_while_a_take_is_being_analysed_starts_one_worker(qt_app, studio):
    """Five undos during a cold analysis used to fork five more pYIN passes."""
    _take, clip = add_audio(studio, sung(67, 1.4), track_index=0)
    editor = PitchEditor(studio)
    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.resize(900, 480)
    editor.listen.setChecked(False)

    started: list[str] = []
    real = threading.Thread.start

    def counted(self):
        if self.name in ("acapella-analyse", "acapella-ghosts"):
            started.append(self.name)
        return real(self)

    threading.Thread.start = counted
    try:
        editor.load(clip.id)
        for _ in range(5):
            editor.load(clip.id)                 # what _refresh_all does per undo
    finally:
        threading.Thread.start = real
    analysers = [name for name in started if name == "acapella-analyse"]
    assert len(analysers) == 1, f"{len(analysers)} concurrent pYIN passes"
    deadline = time.monotonic() + 30.0
    while editor._analysing and time.monotonic() < deadline:
        qt_app.processEvents()


# ==========================================================================
# F67 / F68 -- re-framing and the written notes, after a score edit
# ==========================================================================
def framed(canvas) -> int:
    part = canvas.part
    return sum(1 for n in part.notes if canvas.lowest <= n.pitch <= canvas.highest)


def test_the_octave_button_keeps_the_notes_inside_the_roll(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 600)
    editor.show()
    qt_app.processEvents()
    canvas = editor.canvas
    part = canvas.part
    part.notes = [Note(start_beat=i, end_beat=i + 0.5, pitch=62 + (i % 5))
                  for i in range(8)]
    editor._load(part.id)
    assert framed(canvas) == len(part.notes)

    canvas.selected = {n.id for n in part.notes}
    editor._transpose(12)
    assert framed(canvas) == len(part.notes), "every note is still on the roll"
    for note in canvas.part.notes:
        assert canvas.note_rect(note).top() >= 0, "and inside the widget"
    assert canvas.height() >= canvas.note_rect(canvas.part.notes[0]).bottom()


def test_a_score_edit_from_elsewhere_reframes_the_roll(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 600)
    editor.show()
    qt_app.processEvents()
    canvas = editor.canvas
    part = canvas.part
    part.notes = [Note(start_beat=i, end_beat=i + 0.5, pitch=62 + (i % 5))
                  for i in range(8)]
    editor._load(part.id)

    studio.transpose_part(part.id, 24, None)     # a transpose from another panel
    assert framed(canvas) == 0, "the fixture has to actually move them out"
    editor.score_changed()
    assert framed(canvas) == len(canvas.part.notes)


def test_the_pitch_editor_re_reads_the_written_notes_after_a_score_edit(pitch):
    editor, studio, clip = pitch
    before = [(round(r.start, 3), r.midi) for r in editor.reference]
    assert before, "the fixture needs written notes to aim at"

    track = studio.project.track_by_id(clip.track_id)
    part = studio.project.part_for_track(track)
    studio.transpose_part(part.id, 5, None)
    editor.refresh_reference()

    expected = [(round(r.start, 3), r.midi)
                for r in studio.renderer.reference_notes(studio.project.clip_by_id(clip.id))]
    assert [(s, m) for s, m in zip([b[0] for b in before], [b[1] for b in before])] != expected
    assert [(round(r.start, 3), r.midi) for r in editor.reference] == expected


# ==========================================================================
# F69 / F70 -- the piano roll's gestures
# ==========================================================================
def test_the_middle_of_a_note_is_a_move_however_narrow_it_is_drawn(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 600)
    editor.show()
    qt_app.processEvents()
    canvas = editor.canvas
    part = canvas.part
    part.notes = [Note(start_beat=float(i), end_beat=float(i + 1), pitch=72 + (i % 3))
                  for i in range(8)]
    editor._load(part.id)
    canvas.set_zoom(MIN_PX_PER_BEAT)
    canvas.snap_beats = 1.0

    note = sorted(part.notes, key=lambda n: n.start_beat)[0]
    rect = canvas.note_rect(note)
    assert rect.width() <= 10, "a beat is 8 px at this zoom"
    assert edge_grab(rect) < rect.width() / 2, "the grab cannot reach the middle"

    before = len(part.notes)
    y = rect.center().y()
    send(canvas, QEvent.Type.MouseButtonPress, rect.center().x(), y)
    assert canvas._mode == "move"
    send(canvas, QEvent.Type.MouseMove, rect.center().x() + 4 * MIN_PX_PER_BEAT, y,
         buttons=Qt.MouseButton.LeftButton)
    send(canvas, QEvent.Type.MouseButtonRelease, rect.center().x() + 4 * MIN_PX_PER_BEAT, y)

    moved = canvas.part.notes
    assert len(moved) == before - 1, "it moved onto one note, and took its place"
    grown = [n for n in moved if n.duration > 1.5]
    assert not grown, "nothing was stretched over its neighbours"


def test_the_edge_grab_still_reaches_the_edge_of_a_wide_note(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 600)
    editor.show()
    qt_app.processEvents()
    canvas = editor.canvas
    canvas.set_zoom(120.0)
    note = sorted(canvas.part.notes, key=lambda n: n.start_beat)[0]
    rect = canvas.note_rect(note)
    assert rect.width() > 40
    send(canvas, QEvent.Type.MouseButtonPress, rect.right() - 2, rect.center().y())
    assert canvas._mode == "resize"
    send(canvas, QEvent.Type.MouseButtonRelease, rect.right() - 2, rect.center().y())


def test_drawing_a_note_with_the_pencil_is_one_undo_step(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 600)
    editor.show()
    qt_app.processEvents()
    canvas = editor.canvas
    editor.draw_tool.click()                   # the pencil; Select is the default
    canvas.set_zoom(40.0)
    canvas.snap_beats = 0.5
    before = len(canvas.part.notes)
    depth = len(studio.session._undo)

    pitch = canvas.highest - 1
    y = canvas.y_of(pitch) + 2
    x = canvas.x_of(30.2)
    send(canvas, QEvent.Type.MouseButtonPress, x, y)
    assert len(canvas.part.notes) == before, "nothing is committed on the press"
    send(canvas, QEvent.Type.MouseMove, x + 2 * 40.0, y, buttons=Qt.MouseButton.LeftButton)
    send(canvas, QEvent.Type.MouseButtonRelease, x + 2 * 40.0, y)

    assert len(canvas.part.notes) == before + 1
    drawn = next(n for n in canvas.part.notes if n.pitch == pitch)
    assert drawn.start_beat == pytest.approx(30.0), "starts in the cell clicked"
    assert drawn.duration == pytest.approx(2.5, abs=0.01), "and the drag set its length"
    assert len(studio.session._undo) == depth + 1, "one gesture is one undo step"

    assert studio.undo()
    assert len(studio.project.score.part_by_id(canvas.part_id).notes) == before, (
        "one Ctrl+Z takes the whole note away, not just its length"
    )


def test_an_abandoned_pencil_drag_leaves_nothing_behind(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(900, 600)
    editor.show()
    qt_app.processEvents()
    canvas = editor.canvas
    canvas.set_zoom(40.0)
    before = len(canvas.part.notes)
    y = canvas.y_of(canvas.highest - 1) + 2
    send(canvas, QEvent.Type.MouseButtonPress, canvas.x_of(30.2), y)
    paint(canvas)                                # the preview has to draw
    canvas._mode = ""                            # the gesture is dropped
    assert len(canvas.part.notes) == before


# ==========================================================================
# F71 -- "Soften the s sounds"
# ==========================================================================
def test_softening_the_s_sounds_acts_on_the_take_on_screen(qt_app, studio):
    _s, soprano = add_audio(studio, sung(72), track_index=0)
    _a, alto = add_audio(studio, sung(64), track_index=1)
    studio.renderer.analyse(alto)
    editor = PitchEditor(studio)
    editor.others.setChecked(True)   # other parts are opt-in now (prefs.notes_show_others)
    editor.resize(900, 480)
    editor.listen.setChecked(False)
    editor.clip_id = soprano.id
    editor._compute(studio.renderer.analyse(soprano))
    assert editor.ghosts, "the fixture needs a ghost to select"

    ghost = editor.ghosts[0]
    editor.selected_clip_id = ghost.clip_id
    editor.selected_key = ghost.key

    asked: list[str] = []
    real = Studio.de_ess

    def watched(self, clip_id, *a, **k):
        asked.append(clip_id)
        return real(self, clip_id, *a, **k)

    Studio.de_ess = watched
    try:
        editor._de_ess()
    finally:
        Studio.de_ess = real
    assert asked == [soprano.id], (
        "the menu says 'this take', so it cannot mean another part's whole take"
    )


# ==========================================================================
# F72 -- the pitch editor's drag
# ==========================================================================
def test_a_drag_frame_rebuilds_only_what_moves(pitch):
    editor, _studio, _clip = pitch
    editor._redraw()
    static = editor._note_items + editor._ghost_items + \
        editor._reference_items + editor._sibilant_items
    assert static, "the fixture needs something drawn to leave alone"
    was = [id(item) for item in static]

    note = editor.analysis.notes[0]
    key = co.note_key_for(editor.analysis, note)
    editor.selected_key = key
    editor._drag_key = key
    editor._drag_clip_id = ""
    editor._drag_live = True
    editor._drag_time_live = True
    for frame in range(8):
        editor._drag_semitones = frame % 3
        editor._drag_seconds = 0.004 * frame
        editor._redraw_drag()

    now = editor._note_items + editor._ghost_items + \
        editor._reference_items + editor._sibilant_items
    assert [id(item) for item in now] == was, (
        "a drag frame must not recreate the notes, ghosts, bars or bands"
    )
    assert editor._drag_items, "only the drag's own items are rebuilt"
    assert len(editor._drag_items) <= 4


def test_a_drag_does_not_reframe_the_view_under_the_hand(pitch):
    editor, _studio, _clip = pitch
    note = editor.analysis.notes[0]
    editor._drag_key = co.note_key_for(editor.analysis, note)
    editor._drag_live = True
    with Counter(PitchEditor, "_set_scroll_limits") as limits:
        editor._redraw()
    assert limits.n == 0, "re-deriving the limits mid-gesture moves the view"


def test_clicking_empty_space_does_not_rebuild_the_plot(pitch):
    editor, _studio, _clip = pitch
    editor._redraw()
    was = [id(item) for item in editor._note_items]
    note = editor.analysis.notes[0]
    key = co.note_key_for(editor.analysis, note)
    editor.selected_key = key
    editor.selected_clip_id = ""

    class Press:
        def button(self):
            return Qt.MouseButton.LeftButton

        def position(self):
            return QPointF(0.0, 0.0)

    editor._view_point = lambda _pos: QPointF(note.start, note.midi + 40.0)
    editor._on_press(Press())
    assert editor.selected_key == "", "the click cleared the selection"
    assert [id(item) for item in editor._note_items] == was, (
        "moving the playhead must not recreate every note"
    )


# ==========================================================================
# F76 / F109 / F113 -- what the tabs look like
# ==========================================================================
def test_the_octave_buttons_are_wide_enough_for_their_own_text(qt_app, studio):
    editor = NoteEditor(studio)
    editor.resize(1600, 700)
    editor.show()
    qt_app.processEvents()
    # One Transpose button, its four moves in a menu.
    assert set(editor.transpose_actions) == {"−12", "−1", "+1", "+12"}
    button = editor.transpose_button
    assert button.width() >= button.minimumSizeHint().width(), (
        f"{button.text()!r} is clipped at {button.width()} px"
    )


def test_the_hint_labels_do_not_set_the_windows_minimum_width(qt_app, studio):
    notes = NoteEditor(studio)
    notes.resize(1600, 700)
    notes.show()
    box = BeatBoxEditor(studio)
    box.resize(1600, 700)
    box.show()
    qt_app.processEvents()
    for widget in (notes, box):
        for label in widget.findChildren(QLabel):
            assert label.minimumSizeHint().width() < 500, (
                f"{label.text()[:50]!r} asks for "
                f"{label.minimumSizeHint().width()} px on one line"
            )
    assert notes.minimumSizeHint().width() < 1600
    assert box.minimumSizeHint().width() < 1800


def test_the_beat_box_empty_state_names_a_button_that_exists(qt_app, studio):
    box = BeatBoxEditor(studio)
    box.resize(1200, 500)
    box.show()
    qt_app.processEvents()
    assert not studio.project.patterns
    text = box.status.text()
    labels = {b.text() for b in box.findChildren(QPushButton)}
    named = [word for word in ("New pattern", "Record beatbox") if word in text]
    assert named, f"the empty state names no control: {text!r}"
    for word in named:
        assert any(word in label for label in labels), (
            f"{word!r} is not a button in this tab: {sorted(labels)}"
        )

    box.new_button.click()
    assert studio.project.patterns, "and the button it names makes a pattern"
    assert box.current_pattern_id() == studio.project.patterns[-1].id
