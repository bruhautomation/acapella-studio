"""The shell: transport controls, adding parts, and the menus that reach them."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from acapella.ui.main_window import MainWindow  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402
from tests.test_render import SR  # noqa: E402


@pytest.fixture(scope="session")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    yield app


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "config"))
    studio = Studio(Session.new("Shell"))
    studio.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    studio.project.settings.sample_rate = SR
    studio.save_project(tmp_path / "Shell")

    win = MainWindow(studio)
    win.resize(1600, 900)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.engine.close()
    studio.session._dirty = False
    win.close()


def paint(widget) -> QImage:
    image = QImage(max(64, widget.width()), max(64, widget.height()),
                   QImage.Format.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def menu_titles(window) -> list[str]:
    return [a.text().replace("&", "") for a in window.menuBar().actions()]


def actions_in(window, title: str) -> list[str]:
    for action in window.menuBar().actions():
        if action.text().replace("&", "") == title:
            return [a.text().replace("&", "") for a in action.menu().actions() if a.text()]
    return []


# -- transport --------------------------------------------------------------
def test_every_transport_control_explains_itself(window):
    transport = window.transport
    controls = [
        transport.play, transport.stop, transport.record, transport.section,
        transport.loop, transport.click, transport.click_level, transport.count_in,
        transport.guide, transport.guide_level, transport.guide_keep,
        transport.blend, transport.monitor, transport.input_meter,
        transport.output_meter, transport.position,
    ]
    for control in controls:
        assert control.toolTip().strip(), control.objectName() or control


def test_the_transport_paints_with_its_group_captions(window):
    image = paint(window.transport)
    assert image.width() > 400


def test_the_blend_slider_moves_every_part(window, qt_app):
    window.transport.blend.setValue(40)
    qt_app.processEvents()
    assert all(
        t.source_blend == pytest.approx(0.4) for t in window.studio.project.tracks
    )
    window.transport.refresh()
    assert window.transport.blend.value() == 40


def test_the_blend_labels_highlight_the_end_you_are_at(window):
    window.transport.blend.setValue(0)
    assert "font-weight:600" in window.transport.blend_midi.styleSheet()
    window.transport.blend.setValue(100)
    assert "font-weight:600" in window.transport.blend_audio.styleSheet()


def test_metronome_level_reaches_the_engine(window, qt_app):
    window.transport.click.setChecked(True)
    window.transport.click_level.setValue(-20)
    # The level sliders settle before they are applied -- each one rebuilds the
    # click and writes the preferences file, which is not worth doing per pixel
    # of a drag. Releasing the mouse is what flushes it in the app.
    window.transport.click_level.sliderReleased.emit()
    qt_app.processEvents()
    assert window.studio.project.settings.click_gain_db == pytest.approx(-20.0)
    assert window.studio.engine.click_gain == pytest.approx(10 ** (-20 / 20))


# -- adding parts -----------------------------------------------------------
def test_the_parts_header_offers_a_way_to_add_one(window):
    assert window.arrangement.add_part_button.toolTip()


def test_adding_a_part_from_the_ui(window, qt_app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    from acapella.ui.add_track import AddTrackDialog

    asked = []
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: asked.append(a) or ("", False)))
    # "What kind of track?" -- a vocal one (the dialog is modal: answer it here).
    monkeypatch.setattr(AddTrackDialog, "exec", lambda self: (setattr(self, "kind", "voice"), 1)[1])
    before = len(window.studio.project.tracks)
    window._add_part()
    qt_app.processEvents()

    project = window.studio.project
    assert len(project.tracks) == before + 1
    added = project.tracks[-1]
    # No second box for the name: the track gets a suggested name, open for typing in place.
    assert not asked
    header = window.arrangement.headers.headers[added.id]
    assert not header.name.isReadOnly(), "the new track's name is ready to type over"
    header.name.setText("Descant")
    header.name.editingFinished.emit()
    qt_app.processEvents()
    assert added.name == "Descant"
    assert added.part_id, "a new part needs a score to write into"
    assert window.tabs.currentWidget() is window.note_editor
    assert window.note_editor.canvas.part_id == added.part_id


def test_cancelling_the_add_dialog_changes_nothing(window, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    from acapella.ui.add_track import AddTrackDialog

    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("", False)))
    before = len(window.studio.project.tracks)
    # Cancel at the first question (what kind of track) ...
    monkeypatch.setattr(AddTrackDialog, "exec", lambda self: 0)
    window._add_part()
    assert len(window.studio.project.tracks) == before


def test_duplicating_from_the_menu_path(window, qt_app):
    project = window.studio.project
    window.arrangement._select_track(project.tracks[0].id)
    before = len(project.tracks)
    window._duplicate_part()
    qt_app.processEvents()
    assert len(project.tracks) == before + 1


# -- sections ---------------------------------------------------------------
def test_the_menu_bar_names_the_things_you_can_add(window):
    titles = menu_titles(window)
    assert "Tracks" in titles
    assert "Sections" in titles

    parts = actions_in(window, "Tracks")
    assert any("Add a track" in a for a in parts)
    assert any("Delete" in a for a in parts)

    sections = actions_in(window, "Sections")
    assert any("Add a section" in a for a in sections)
    assert any("Split" in a for a in sections)
    assert any("Merge" in a for a in sections)


def test_adding_a_section_from_the_menu(window, qt_app):
    before = len(window.studio.project.sections)
    window._add_section()
    qt_app.processEvents()
    assert len(window.studio.project.sections) == before + 1
    assert window.transport.section.count() == before + 1


def test_splitting_at_the_playhead_from_the_menu(window, qt_app):
    project = window.studio.project
    verse = project.ordered_sections()[0]
    verse.start_beat, verse.end_beat = 0.0, 16.0
    window._section_selected(verse.id)
    window.studio.seek_beat(8.0)

    before = len(project.sections)
    window._split_section()
    qt_app.processEvents()
    assert len(project.sections) == before + 1


def test_splitting_a_one_bar_section_from_the_menu(window, qt_app):
    project = window.studio.project
    verse = project.ordered_sections()[0]
    verse.start_beat, verse.end_beat = 0.0, 4.0
    after = project.ordered_sections()[1] if len(project.sections) > 1 else None
    if after is not None:
        after.start_beat = 4.0
    window._section_selected(verse.id)
    window.studio.seek_beat(2.2)
    before = len(project.sections)
    window._split_section()
    qt_app.processEvents()
    assert len(project.sections) == before + 1


def test_a_refused_split_says_why_in_the_status_bar(window, qt_app):
    project = window.studio.project
    verse = project.ordered_sections()[0]
    window._section_selected(verse.id)
    window.studio.seek_beat(verse.end_beat + 100.0)
    before = len(project.sections)
    window._split_section()
    qt_app.processEvents()
    assert len(project.sections) == before
    assert "Can't split" in window.statusBar().currentMessage()


def test_renaming_a_section_from_the_menu(window, qt_app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Intro", True)))
    section = window.studio.project.ordered_sections()[0]
    window._section_selected(section.id)
    window._rename_section()
    qt_app.processEvents()
    assert window.studio.project.section_by_id(section.id).name == "Intro"


def test_selecting_a_section_focuses_the_render_there(window):
    section = window.studio.project.ordered_sections()[1]
    window._section_selected(section.id)
    assert window.studio.focus_range == (section.start_beat, section.end_beat)


# -- still healthy ----------------------------------------------------------
def test_every_tab_still_paints(window, qt_app):
    for index in range(window.tabs.count()):
        window.tabs.setCurrentIndex(index)
        qt_app.processEvents()
        paint(window.tabs.currentWidget())


def test_the_tab_names_read_as_a_workflow(window):
    # One row of tabs on the divider: each editor, then the Mixer set apart. No Editor / Mixer switch.
    names = [b.text() for b in window.zone_tabs.buttons.values()]
    assert names == ["Notes", "Pitch", "Beat Box", "Steps", "Mixer"]
    assert window.zone_tabs.mixer.text() == "Mixer"


def test_no_transport_control_is_too_narrow_for_its_own_label(window, qt_app):
    """Fixed widths once clipped 'Click' to 'Clicl'. Never again."""
    transport = window.transport
    qt_app.processEvents()
    named = {
        "play": transport.play, "stop": transport.stop, "record": transport.record,
        "loop": transport.loop, "click": transport.click, "guide": transport.guide,
        "keep": transport.guide_keep, "monitor": transport.monitor,
        "count-in": transport.count_in, "section": transport.section,
    }
    clipped = {
        name: (widget.width(), widget.sizeHint().width())
        for name, widget in named.items()
        if widget.width() < widget.sizeHint().width()
    }
    assert not clipped, f"controls narrower than their contents: {clipped}"
