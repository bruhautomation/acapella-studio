"""The pitch editor and the old in-take harmonies.

Harmonies are new vocal tracks now (Co-writer > Harmonize; test_harmony_api.py), so the pitch editor no
longer adds voices inside a take. A song from before still has them: the editor offers to take them off --
only on such a take -- and the gesture applies to the selected note, or the whole line with nothing selected.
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

from acapella.core.model import CorrectionSettings  # noqa: E402
from acapella.dsp.analysis import midi_to_hz  # noqa: E402
from acapella.dsp.correct import note_key_for  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.pitch_editor import PitchEditor  # noqa: E402
from tests.test_clip_edit import add_audio, make  # noqa: E402
from tests.test_psola import voice_like  # noqa: E402
from tests.test_render import SR  # noqa: E402


def sung(midi: float, seconds: float = 0.6) -> np.ndarray:
    return voice_like(float(midi_to_hz(midi)), seconds, sr=SR)


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def editor(qt_app, tmp_path):
    studio = make(tmp_path)
    _take, clip = add_audio(studio, np.concatenate([sung(60.0), sung(67.0)]))
    clip.correction = CorrectionSettings(enabled=False)

    widget = PitchEditor(studio)
    widget.listen.setChecked(False)
    widget.clip_id = clip.id
    widget._compute(studio.renderer.analyse(clip))
    assert widget.analysis is not None and len(widget.analysis.notes) >= 2
    yield widget, studio, clip
    studio.engine.close()


def keys_of(widget) -> list[str]:
    return [note_key_for(widget.analysis, n) for n in widget.analysis.notes]


def old_harmonies(clip, keys, semitones: float) -> None:
    """In-take harmony voices as a song from before Dec 2026 has them."""
    for key in keys:
        edit = clip.note_edit(key)
        edit.harmonies = list(edit.harmonies) + [float(semitones)]


# --------------------------------------------------------------------------
def test_the_editor_offers_no_way_to_add_a_harmony():
    assert not hasattr(PitchEditor, "_harmonise") and not hasattr(PitchEditor, "HARMONY_CHOICES")


def test_the_way_out_shows_only_on_a_take_with_old_harmonies(editor):
    widget, studio, clip = editor
    widget.selected_clip_id = clip.id
    widget._sync_clear_harmonies()
    assert not widget.clear_harmonies_action.isVisible()
    old_harmonies(studio.project.clip_by_id(clip.id), keys_of(widget), 7.0)
    widget._sync_clear_harmonies()
    assert widget.clear_harmonies_action.isVisible()


def test_clearing_with_nothing_selected_takes_the_whole_line(editor):
    widget, studio, clip = editor
    old_harmonies(studio.project.clip_by_id(clip.id), keys_of(widget), 7.0)
    widget.selected_key = ""
    widget.selected_clip_id = clip.id
    widget._clear_harmonies()
    assert not studio.project.clip_by_id(clip.id).has_harmonies()
    assert "Removed" in widget.status.text()


def test_clearing_with_a_note_selected_leaves_the_others(editor):
    widget, studio, clip = editor
    keys = keys_of(widget)
    old_harmonies(studio.project.clip_by_id(clip.id), keys, 7.0)
    widget.selected_key = keys[0]
    widget.selected_clip_id = clip.id
    widget._clear_harmonies()
    edits = studio.project.clip_by_id(clip.id).note_edits
    assert not (keys[0] in edits and edits[keys[0]].harmonies)
    assert edits[keys[1]].harmonies == [7.0]


def test_clearing_nothing_says_so(editor):
    widget, _studio, clip = editor
    widget.selected_key = ""
    widget.selected_clip_id = clip.id
    widget._clear_harmonies()
    assert "No harmonies" in widget.status.text()


def test_it_still_paints_with_old_harmonies(editor, qt_app):
    from PySide6.QtGui import QPixmap

    widget, studio, clip = editor
    old_harmonies(studio.project.clip_by_id(clip.id), keys_of(widget), 4.0)
    widget.resize(900, 400)
    pixmap = QPixmap(widget.size())
    widget.render(pixmap)
    assert not pixmap.isNull()
