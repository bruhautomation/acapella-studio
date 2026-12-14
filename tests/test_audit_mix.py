"""Audit of mixing, effects, instruments and export: regressions for what it found.

Groups that were not heard, a group fader that pushed parts past their own faders,
bounce in place losing a part's reverb and growing the song, buses that could not be
told apart or renamed, automation lanes orphaned by a removed effect or bus, mixer
faders of different lengths, the effects title keeping an old name, the instrument
window handing one plug-in another's settings, and the export window's loudness and
section naming.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_editing_gaps import ramp, take_with  # noqa: E402
from tests.test_record_at_playhead import studio  # noqa: E402,F401


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def spy_renders(studio):
    calls = []
    original = studio.request_render
    studio.request_render = lambda reason="": (calls.append(reason), original(reason))[1]
    return calls


# --------------------------------------------------------------------------
# Track groups
# --------------------------------------------------------------------------
def test_group_fader_mute_and_solo_are_heard(studio):
    """They changed the members and asked for no mix, so nothing changed until another edit."""
    t0, t2 = studio.project.tracks[0], studio.project.tracks[2]
    group = studio.create_group("Backing", [t0.id, t2.id])
    calls = spy_renders(studio)
    assert studio.set_group_gain(group.id, -6.0)
    assert calls, "the group fader asks for a new mix"
    calls.clear()
    studio.set_group_mute(group.id, True)
    assert calls
    calls.clear()
    studio.set_group_solo(group.id, True)
    assert calls


def test_group_fader_keeps_members_inside_their_own_faders(studio):
    t0, t2 = studio.project.tracks[0], studio.project.tracks[2]
    t0.gain_db, t2.gain_db = 10.0, 0.0
    group = studio.create_group("Backing", [t0.id, t2.id])
    studio.set_group_gain(group.id, 12.0)
    assert t0.gain_db == pytest.approx(12.0), "the loudest member stops at the top of its fader"
    assert t2.gain_db == pytest.approx(2.0), "and the balance between them holds"
    assert studio.group_by_id(group.id).gain_db == pytest.approx(2.0), "the group says where it stopped"
    studio.set_group_gain(group.id, -100.0)
    assert t2.gain_db >= -60.0 and t0.gain_db - t2.gain_db == pytest.approx(10.0)


def test_group_window_shows_the_level_and_resets_on_double_click(studio, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from acapella.ui.groups import GroupRow

    t0 = studio.project.tracks[0]
    t0.gain_db = 10.0
    group = studio.create_group("Backing", [t0.id])
    row = GroupRow(studio, group, lambda: None)
    row.fader.setValue(60)                                   # asks for +6 dB, room for +2
    assert row.fader.value() == 20 and row.readout.text() == "+2.0 dB"
    QTest.mouseDClick(row.fader, Qt.MouseButton.LeftButton, pos=row.fader.rect().center())
    assert studio.group_by_id(group.id).gain_db == pytest.approx(0.0)
    assert t0.gain_db == pytest.approx(10.0)


# --------------------------------------------------------------------------
# Bounce in place
# --------------------------------------------------------------------------
def test_bounce_keeps_the_parts_sends_and_automation(studio):
    take_with(studio, ramp(4.0))
    alto = studio.project.tracks[1]
    hall = studio.add_return("Reverb")
    studio.set_send(alto.id, hall.id, level_db=-8.0)
    studio.add_automation_point(alto.id, "volume", 16.0, -6.0)
    studio.add_automation_point(alto.id, f"send:{hall.id}", 16.0, -20.0)
    new = studio.bounce_to_track(alto.id)
    assert new is not None and alto.mute
    assert [(s.target, s.level_db) for s in new.sends] == [(hall.id, -8.0)], \
        "a muted original sends nothing, so the bounce carries its reverb send"
    assert set(new.automation) == {"volume", f"send:{hall.id}"}
    assert new.sends[0] is not alto.sends[0], "a copy, not the same objects"


def test_bounce_does_not_make_the_song_longer(studio):
    take_with(studio, ramp(4.0))
    alto = studio.project.tracks[1]
    clips_end = max(studio.project.clip_end_beat(c) for c in studio.project.clips)
    new = studio.bounce_to_track(alto.id)
    clip = next(c for c in studio.project.clips if c.track_id == new.id)
    # The render runs four seconds past the end for effect tails; the silence is cut off.
    assert studio.project.clip_end_beat(clip) <= clips_end + 0.5


def test_bouncing_a_bus_finds_it_by_id_not_by_name(studio):
    take_with(studio, ramp(4.0))
    alto = studio.project.tracks[1]
    hall = studio.add_return("Reverb")
    studio.set_send(alto.id, hall.id, level_db=0.0)
    # A part with the bus's name takes the stem name first; the bus becomes "Reverb return (2)".
    alto.name = hall.name
    from acapella.dsp.render import RenderRequest

    result = studio.renderer.render(RenderRequest(for_export=True))
    stem = next(n for n, owner in result.stem_owners.items() if owner == hall.id)
    assert stem != hall.name
    audio, _name = studio._render_owner(hall.id)
    assert np.allclose(audio, result.stems[stem])
    new = studio.bounce_to_track(hall.id)
    assert new is not None and studio.project.bus_by_id(hall.id).mute
    assert new.gain_db == pytest.approx(3.0), "the mono take makes up the centred pan's 3 dB"


# --------------------------------------------------------------------------
# Buses
# --------------------------------------------------------------------------
def test_new_buses_get_names_of_their_own(studio):
    names = [studio.add_return("Reverb").name, studio.add_return("Reverb").name,
             studio.add_bus("Bus").name, studio.add_bus("Bus").name]
    assert names == ["Reverb return", "Reverb return 2", "Bus", "Bus 2"]


def test_a_bus_can_be_renamed_and_undone(studio):
    bus = studio.add_return("Delay")
    assert studio.rename_bus(bus.id, "  Slap  ")
    assert studio.project.bus_by_id(bus.id).name == "Slap"
    assert not studio.rename_bus(bus.id, "   "), "a blank name is refused"
    studio.undo()
    assert studio.project.bus_by_id(bus.id).name == "Delay return"


def test_removing_a_bus_takes_its_send_automation(studio):
    alto = studio.project.tracks[1]
    hall = studio.add_return("Reverb")
    studio.set_send(alto.id, hall.id, level_db=-6.0)
    lane = f"send:{hall.id}"
    studio.add_automation_point(alto.id, lane, 4.0, -12.0)
    studio.set_automation_view(alto.id, lane)
    studio.remove_bus(hall.id)
    alto = studio.project.track_by_id(alto.id)
    assert lane not in alto.automation and alto.automation_view == ""
    studio.undo()
    assert lane in studio.project.track_by_id(alto.id).automation


# --------------------------------------------------------------------------
# The mixer
# --------------------------------------------------------------------------
def test_every_fader_is_the_same_length(studio, qapp):
    """Hidden rows (the blend, the master's pan and mute) collapsed, so 0 dB sat at a
    different height on each strip."""
    from acapella.ui.mixer import MixerView

    studio.add_return("Reverb")
    view = MixerView(studio)
    view.resize(1600, 600)
    view.show()
    qapp.processEvents()
    heights = {strip.fader.height() for strip in view.strips.values()}
    tops = {strip.fader.mapTo(view.body, strip.fader.rect().topLeft()).y() for strip in view.strips.values()}
    assert len(heights) == 1 and len(tops) == 1
    master = view.strips["master"]
    assert not master.pan.isVisible(), "no greyed-out pan on the master"
    view.close()


def test_a_bus_strip_offers_rename_and_bounce(studio, qapp, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMenu

    from acapella.ui import mixer
    from acapella.ui.mixer import ChannelStrip

    bus = studio.add_return("Reverb")
    strip = ChannelStrip(studio, "bus", bus.id)
    seen = []

    class Chooser(QMenu):
        def exec(self, *_a):
            seen.extend(a.text() for a in self.actions())
            return next(a for a in self.actions() if a.text().startswith("Rename"))

    monkeypatch.setattr(mixer, "QMenu", Chooser)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Big hall", True))

    class Event:
        def globalPos(self):
            from PySide6.QtCore import QPoint

            return QPoint(0, 0)

    strip.contextMenuEvent(Event())
    assert "Bounce this bus in place" in seen and "Remove this bus" in seen
    assert studio.project.bus_by_id(bus.id).name == "Big hall"


# --------------------------------------------------------------------------
# The effects rack
# --------------------------------------------------------------------------
def test_effects_title_follows_a_rename(studio, qapp):
    from acapella.ui.fx_rack import FxRack

    track = studio.project.tracks[0]
    rack = FxRack(studio)
    rack.set_target("track", track.id)
    track.name = "Descant"
    rack.refresh()
    assert rack.title.text() == "Descant · effects"


def test_removing_an_effect_takes_its_automation(studio, qapp):
    from acapella.fx import builtins as bi
    from acapella.ui.fx_rack import FxRack

    track = studio.project.tracks[0]
    rack = FxRack(studio)
    rack.set_target("track", track.id)
    rack._add_builtin("compressor")
    slot = rack.chain().slots[-1]
    param = next(p.key for p in bi.get("compressor").params if not p.choices and p.unit != "file")
    lane = f"fx:{slot.id}:compressor:{param}"
    studio.add_automation_point(track.id, lane, 4.0, -30.0)
    studio.set_automation_view(track.id, lane)
    rack._remove(slot.id)
    track = studio.project.track_by_id(track.id)
    assert lane not in track.automation and track.automation_view == ""
    studio.undo()
    track = studio.project.track_by_id(track.id)
    assert lane in track.automation and any(s.id == slot.id for s in track.fx.slots), "one undo step"
    rack.refresh()
    rack._apply_preset("Clean vocal")
    assert lane not in studio.project.track_by_id(track.id).automation, "a preset replaces the chain"


def test_a_frozen_parts_effects_say_they_are_not_heard(studio, qapp):
    from acapella.ui.fx_rack import FxRack

    track = studio.project.tracks[0]
    track.frozen_file = "frozen.wav"
    rack = FxRack(studio)
    rack.set_target("track", track.id)
    assert "frozen" in rack.warning.text()
    track.frozen_file = ""
    rack.refresh()
    assert "frozen" not in rack.warning.text()


# --------------------------------------------------------------------------
# The instrument window
# --------------------------------------------------------------------------
@pytest.fixture
def picker(studio, qapp, monkeypatch):
    from acapella.fx import plugins as vst
    from acapella.ui import instrument_picker as ip

    found = [vst.PluginInfo(path="C:/VST3/Alpha.vst3", name="Alpha"),
             vst.PluginInfo(path="C:/VST3/Beta.vst3", name="Beta")]
    monkeypatch.setattr(vst, "scan", lambda *a, **k: list(found))
    studio.prefs.vst_instruments = [p.path for p in found]
    track = studio.add_instrument_track("Keys", plugin_path=found[0].path, plugin_name="Alpha")
    studio.project.track_by_id(track.id).instrument.plugin_state = "QUxQSEE="       # Alpha's own settings
    return ip.InstrumentPicker(studio, track.id), track


def _row(picker, path):
    from acapella.ui.instrument_picker import ROLE_PATH

    return next(i for i in range(picker.list.count()) if picker.list.item(i).data(ROLE_PATH) == path)


def test_another_plugin_does_not_get_the_first_ones_settings(picker, studio, monkeypatch):
    dialog, track = picker
    assert dialog.chosen_state == "QUxQSEE="
    monkeypatch.setattr(studio, "instrument_sound_check", lambda path, state="", **k: ("ok", ""))
    dialog.list.setCurrentRow(_row(dialog, "C:/VST3/Beta.vst3"))
    dialog._accept()
    inst = studio.project.track_by_id(track.id).instrument
    assert inst.plugin_path == "C:/VST3/Beta.vst3" and inst.plugin_state == ""


def test_refilling_the_list_does_not_switch_away_from_the_synth(picker):
    dialog, _track = picker
    dialog.builtin.setChecked(True)
    dialog._fill([])                                   # what a scan or the Free plug-ins window does
    assert dialog.builtin.isChecked()


def test_picking_a_synth_sound_picks_the_synth(picker):
    dialog, _track = picker
    assert dialog.vst.isChecked()
    dialog.preset.activated.emit(1)
    assert dialog.builtin.isChecked()


# --------------------------------------------------------------------------
# File > Export
# --------------------------------------------------------------------------
def test_export_loudness_box_follows_the_switch_and_is_kept_as_an_edit(studio, qapp, monkeypatch):
    from acapella.ui.dialogs import ExportDialog

    dialog = ExportDialog(studio)
    dialog.normalise.setChecked(False)
    assert not dialog.lufs.isEnabled()
    dialog.normalise.setChecked(True)
    assert dialog.lufs.isEnabled()
    dialog.lufs.setValue(-16)
    monkeypatch.setattr(dialog, "_confirm_overwrite", lambda *a: False)   # stop before rendering
    dialog._export()
    assert studio.project.master.target_lufs == -16.0
    assert studio.session.dirty, "a changed target is saved with the song"
    studio.undo()
    assert studio.project.master.target_lufs == -14.0


def test_exporting_one_section_names_the_file_for_it(studio, qapp):
    from acapella.ui.dialogs import ExportDialog

    dialog = ExportDialog(studio)
    name = studio.project.name
    assert Path(dialog.path.text()).name == f"{name}.wav"
    dialog.section.setChecked(True)
    first = dialog.section_combo.currentText()
    assert Path(dialog.path.text()).name == f"{name} - {first}.wav"
    dialog.section_combo.setCurrentIndex(1)
    assert Path(dialog.path.text()).name == f"{name} - {dialog.section_combo.currentText()}.wav"
    dialog.whole.setChecked(True)
    assert Path(dialog.path.text()).name == f"{name}.wav"
    dialog.path.setText(str(Path(dialog.path.text()).with_name("mine.wav")))
    dialog.section.setChecked(True)
    assert Path(dialog.path.text()).name == "mine.wav", "a name you typed is left alone"


# --------------------------------------------------------------------------
# Plug-in parameters and the loudness meter
# --------------------------------------------------------------------------
def test_parameter_picker_takes_the_one_the_search_left(qapp):
    from types import SimpleNamespace

    from acapella.ui.plugin_params import ParameterPicker

    params = [{"index": 0, "name": "Cutoff", "text": "1 kHz"}, {"index": 1, "name": "Resonance", "text": "0.2"}]
    studio = SimpleNamespace(plugin_instances=lambda: {"x": {"title": "Synth"}},
                             plugin_parameters=lambda _i: params)
    picker = ParameterPicker(studio, "x")
    picker.list.setCurrentRow(0)                         # Cutoff current, then searched away
    picker.search.setText("reso")
    picker.accept()
    assert picker.chosen["name"] == "Resonance"


def test_loudness_says_when_the_guide_notes_are_in_the_reading(studio, qapp):
    from types import SimpleNamespace

    from acapella.ui.loudness import LoudnessPanel

    panel = LoudnessPanel(studio)
    result = SimpleNamespace()
    studio.project.settings.guide_tones_enabled = False
    assert not panel._guide_heard(result)
    studio.project.settings.guide_tones_enabled = True
    tracks = [t for t in studio.project.tracks if studio.project.audible(t)]
    expected = bool(studio.renderer.guide_note_list(tracks))
    assert panel._guide_heard(SimpleNamespace()) is expected
    assert "\n*" in (panel.INTEGRATED_TIP + panel.GUIDE_NOTE)


def test_sends_window_rebuild_leaves_no_ghost_rows(studio, qapp):
    from PySide6.QtWidgets import QWidget

    from acapella.ui.mixer import SendsDialog

    dialog = SendsDialog(studio, studio.project.tracks[0].id)
    dialog.show()
    dialog._new_return("Reverb")
    in_grid = {dialog.grid.itemAt(i).widget() for i in range(dialog.grid.count())}
    # A row taken out of the grid is hidden at once, not left painting until it is deleted.
    stray = [w for w in dialog.findChildren(QWidget)
             if w.isVisibleTo(dialog) and w.parent() is dialog and w not in in_grid
             and w.metaObject().className() in ("QPushButton", "QSlider", "QCheckBox", "QLabel")
             and w.text() in ("Pre",) if hasattr(w, "text")]
    assert not stray
    dialog.close()
