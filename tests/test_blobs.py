"""Notes drawn as their own loudness -- Melodyne's blobs.

A row of identical boxes tells you nothing about where the word is. The shape
comes from a loudness envelope measured on the same time axis as the pitch
track, which is also what a levelling pass or a sibilance detector would use.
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

from acapella.dsp import analysis as an  # noqa: E402
from acapella.dsp.analysis import level_envelope, midi_to_hz, slice_analysis  # noqa: E402
from acapella.dsp.render import Renderer  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def sung(midi: float, seconds: float, gain: float = 1.0) -> np.ndarray:
    return (voice_like(float(midi_to_hz(midi)), seconds, sr=SR) * gain).astype(np.float32)


# --------------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------------
def test_the_envelope_lands_on_the_pitch_tracks_own_frames():
    audio = sung(60, 1.0)
    f0 = an.analyze_f0(audio, SR)
    level = level_envelope(audio, SR, f0.times)

    assert level.shape == f0.times.shape, "one value per pitch frame"
    assert np.all(np.isfinite(level))
    assert np.all(level >= 0.0)


def test_a_louder_passage_measures_louder():
    audio = np.concatenate([sung(60, 0.6), sung(60, 0.6, gain=0.25)])
    f0 = an.analyze_f0(audio, SR)
    level = level_envelope(audio, SR, f0.times)

    loud = level[f0.times < 0.5]
    quiet = level[(f0.times > 0.7) & (f0.times < 1.1)]
    assert float(np.mean(loud)) > float(np.mean(quiet)) * 2.0


def test_silence_measures_nothing():
    quiet = np.zeros(int(SR * 0.5), dtype=np.float32)
    times = np.arange(0.0, 0.5, 0.0058)
    assert float(np.max(level_envelope(quiet, SR, times))) == pytest.approx(0.0, abs=1e-6)


def test_an_empty_time_axis_is_handled():
    assert level_envelope(sung(60, 0.3), SR, np.zeros(0)).size == 0


# --------------------------------------------------------------------------
# Through the analysis
# --------------------------------------------------------------------------
def test_a_full_analysis_carries_the_envelope():
    analysis = an.analyze(sung(62, 1.0), SR)
    assert analysis.level.size == analysis.f0.times.size
    assert float(np.max(analysis.level)) > 0.0


def test_slicing_a_clip_slices_the_envelope_with_the_pitch_track(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, np.concatenate([sung(60, 0.8), sung(64, 0.8)]))
    whole = Renderer(studio.session).analyse_take(clip.take_id)

    part = slice_analysis(whole, 0.4, 1.2)
    assert part.level.size == part.f0.times.size
    assert part.level.size < whole.level.size


def test_an_analysis_without_an_envelope_still_slices():
    """Older cached analyses predate the envelope; they must not crash."""
    analysis = an.analyze(sung(60, 0.6), SR)
    analysis.level = np.zeros(0)
    part = slice_analysis(analysis, 0.1, 0.4)
    assert part.level.size == 0
    assert part.f0.times.size > 0


def test_the_cache_key_retires_analyses_from_an_older_build(tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, sung(60, 0.6))
    renderer = Renderer(studio.session)
    key = renderer._raw_take_key(clip.take_id)
    assert an.ANALYSIS_VERSION >= 2
    assert key != f"take:{clip.take_id}:", "the key carries the analysis version"
    assert renderer.analyse_take(clip.take_id).level.size > 0


# --------------------------------------------------------------------------
# The drawing
# --------------------------------------------------------------------------
@pytest.fixture
def editor(tmp_path):
    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from acapella.ui import theme
    from acapella.ui.pitch_editor import PitchEditor

    app = QApplication.instance() or QApplication([])
    theme.apply(app)

    studio = make(tmp_path)
    _take, clip = add_audio(studio, np.concatenate([sung(60, 0.7), sung(64, 0.7)]))
    widget = PitchEditor(studio)
    widget.resize(900, 480)
    widget.clip_id = clip.id
    widget._compute(studio.renderer.analyse(clip))
    assert widget.analysis is not None and widget.analysis.notes
    widget.pg = pg
    yield widget
    studio.engine.close()


def test_notes_are_drawn_as_shapes_not_boxes(editor):
    blobs = [
        item for item in editor._note_items
        if isinstance(item, editor.pg.QtWidgets.QGraphicsPathItem)
    ]
    assert blobs, "no blob was drawn"
    assert len(blobs) == len(editor.analysis.notes)


def test_a_blob_is_no_wider_than_its_note(editor):
    note = editor.analysis.notes[0]
    blob = next(
        item for item in editor._note_items
        if isinstance(item, editor.pg.QtWidgets.QGraphicsPathItem)
    )
    # The shape itself. boundingRect() would add the pen, which is a width in
    # pixels and means nothing in seconds.
    box = blob.path().boundingRect()
    assert box.left() >= note.start - 0.05
    assert box.right() <= note.end + 0.05


def test_the_outline_does_not_scale_with_the_zoom(editor):
    blob = next(
        item for item in editor._note_items
        if isinstance(item, editor.pg.QtWidgets.QGraphicsPathItem)
    )
    assert blob.pen().isCosmetic(), "a pen measured in seconds swells the note"


def test_clicking_clear_of_a_note_selects_nothing(editor):
    """Hit testing has to be tight, or a click lands on the wrong note."""
    from PySide6.QtCore import QPointF

    note = editor.analysis.notes[0]
    middle = note.start + note.duration / 2
    assert editor._note_key_at(QPointF(middle, note.midi + 6.0)) == ""
    assert editor._note_key_at(QPointF(note.end + 0.4, note.midi)) == ""


def test_a_blob_is_still_clickable(editor):
    """Hit testing used to look only for rectangles; blobs must not break it."""
    from acapella.dsp.correct import note_key_for
    from PySide6.QtCore import QPointF

    note = editor.analysis.notes[0]
    key = note_key_for(editor.analysis, note)
    found = editor._note_key_at(
        QPointF(note.start + note.duration / 2, note.midi)
    )
    assert found == key


def test_drawing_falls_back_to_a_box_without_an_envelope(editor):
    editor.analysis.level = np.zeros(0)
    editor._redraw()
    shapes = [
        item for item in editor._note_items
        if isinstance(item, editor.pg.QtWidgets.QGraphicsRectItem)
    ]
    assert shapes, "a note with no envelope still has to be drawn"
