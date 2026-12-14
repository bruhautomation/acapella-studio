"""The Takes list's "In song" column is a switch, not a cell you can type into."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication, QPushButton, QTableWidget  # noqa: E402

from acapella.ui import theme  # noqa: E402
from acapella.ui.takes import TakesPanel  # noqa: E402
from tests.test_clip_edit import add_audio, make, tone  # noqa: E402


def test_in_song_is_a_toggle_that_picks_and_silences_takes(tmp_path):
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    studio = make(tmp_path)
    track = studio.project.tracks[0]
    verse = studio.project.ordered_sections()[0]
    _t1, first = add_audio(studio, tone(60, 1.0), name="Take 1")
    _t2, second = add_audio(studio, tone(62, 1.0), name="Take 2")
    studio.choose_take(first.id)

    panel = TakesPanel(studio)
    panel.set_context(track.id, verse.id)
    assert panel.table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers
    toggles = {panel.table.item(r, 1).text(): panel.table.cellWidget(r, 0) for r in range(panel.table.rowCount())}
    assert all(isinstance(t, QPushButton) and t.isCheckable() for t in toggles.values())
    assert toggles["Take 1"].isChecked() and not toggles["Take 2"].isChecked()

    toggles["Take 2"].click()                      # switch Take 2 on: it plays, Take 1 goes silent
    assert not second.mute and first.mute
    toggles = {panel.table.item(r, 1).text(): panel.table.cellWidget(r, 0) for r in range(panel.table.rowCount())}
    assert toggles["Take 2"].isChecked() and toggles["Take 2"].text() == "In song"
    assert not toggles["Take 1"].isChecked() and toggles["Take 1"].text() == "Off"

    toggles["Take 2"].click()                      # and off again: silent
    assert second.mute
    studio.engine.close()
