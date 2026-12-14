"""Fixes from the UI review (screenshots of every tab and dialog at 1366x768, plus the UI code read through)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture()
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    yield w
    w.close()


def _song_with_a_recording(w, tmp_path):
    """Two sung parts with a whole-song recording each (like an imported song), plus a reference track."""
    import soundfile as sf

    from acapella.core.from_recording import _add_audio
    from acapella.core.model import PartRole, Section

    st = w.studio
    st.save_project(tmp_path / "Review")
    lead = st.add_track("Lead", PartRole.LEAD)
    bass = st.add_track("Bass", PartRole.BASS)
    st.add_track("Original recording", PartRole.OTHER, with_part=False)
    st.project.sections[:] = [Section(name="Verse", start_beat=0.0, end_beat=8.0)]
    wav = tmp_path / "sung.wav"
    sf.write(wav, (0.1 * np.sin(np.arange(48000) / 48000 * 2 * np.pi * 220)).astype(np.float32), 48000)
    st.session.begin("audio")
    _add_audio(st, lead, wav, "Lead (recording)")
    st.session.commit("audio")
    w._refresh_all()
    QApplication.processEvents()
    return lead, bass


def test_the_effects_tab_shows_the_selected_part_and_a_mixer_fx_button_still_wins(window, tmp_path):
    lead, bass = _song_with_a_recording(window, tmp_path)
    window.arrangement._select_track(bass.id)
    window.tabs.setCurrentWidget(window.fx_rack)
    assert (window.fx_rack.target_kind, window.fx_rack.target_id) == ("track", bass.id)
    window.tabs.setCurrentWidget(window.note_editor)
    window._show_fx("master", "")                 # the mixer's master FX button
    assert window.fx_rack.target_kind == "master"


def test_the_pitch_tab_loads_the_clip_selected_before_it_was_opened(window, tmp_path):
    lead, _bass = _song_with_a_recording(window, tmp_path)
    clip = window.studio.project.clips_on(lead.id)[0]
    window.arrangement._select_clip(clip.id)
    window._clip_selected(clip.id)
    window.tabs.setCurrentWidget(window.pitch_editor)
    assert window.pitch_editor.clip_id == clip.id


def test_takes_lists_a_whole_song_recording_in_any_section(window, tmp_path):
    lead, bass = _song_with_a_recording(window, tmp_path)
    section = window.studio.project.sections[0]
    from acapella.ui.takes import TakesPanel

    takes = TakesPanel(window.studio)
    takes.set_context(lead.id, section.id)
    assert takes.table.rowCount() == 1
    assert not takes.use_button.isEnabled()          # nothing selected yet
    takes.table.selectRow(0)
    assert takes.use_button.isEnabled()
    takes.set_context(bass.id, section.id)
    assert takes.table.rowCount() == 0 and "No takes" in takes.empty.text()


def test_a_new_song_shows_how_to_start_and_the_card_goes_once_there_is_a_part(window):
    from acapella.core.model import PartRole

    window.show()
    QApplication.processEvents()
    card = window.arrangement._start_card
    assert card.isVisible()
    window.studio.add_track("Tenor", PartRole.TENOR)
    window._refresh_all()
    assert not card.isVisible()


def test_the_window_layout_is_kept_between_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.ui.app import build_app

    app, w = build_app(["test"])
    w._confirm_discard = lambda: True
    w.show()
    w.section_dock.show()
    w.inspector_dock.hide()
    QApplication.processEvents()
    w.close()
    app2, w2 = build_app(["test"])
    w2._confirm_discard = lambda: True
    try:
        w2.show()
        QApplication.processEvents()
        assert not w2.section_dock.isHidden() and w2.inspector_dock.isHidden()
    finally:
        w2.close()


def test_a_slider_shows_the_value_that_was_set_not_its_nearest_step(qapp=None):
    QApplication.instance() or QApplication(["test"])
    from acapella.ui.widgets import ParamSlider

    hz = ParamSlider("Frequency", 20, 20000, 10000, unit="Hz", log=True)
    ratio = ParamSlider("Ratio", 1, 20, 1.6, unit=":1")
    assert hz.readout.text() == "10k Hz" and hz.value() == 10000
    assert ratio.readout.text() == "1.60:1"
