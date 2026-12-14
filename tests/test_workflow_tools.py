"""Command palette, undo history, scale tools in Notes, and the master loudness meter."""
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

from acapella.core.model import PartRole  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    s = Studio(Session.new("Tools"))
    s.import_midi(satb_multitrack(tmp_path / "satb.mid"))
    yield s
    s.engine.close()


# ---------------------------------------------------------------- command palette
def test_palette_ranks_commands_by_name():
    from acapella.ui.command_palette import score

    assert score("add track", "Tracks > Add a track") > score("add track", "Song > Tempo, time signature and key...")
    assert score("tempo", "Song > Tempo, time signature and key...") > 0
    assert score("zzz", "Tracks > Add a track") == 0


def test_palette_runs_a_command_and_offers_claude(studio, qt_app):
    from acapella.ui.main_window import MainWindow

    win = MainWindow(studio)
    win.show()
    names = [n for n, _a, _h in win._palette_commands()]
    assert any(n.endswith("Add a track") for n in names) and len(names) > 40
    win._command_palette()
    palette = win._palette
    palette.box.setText("add a track")
    first = palette.list.item(0)
    assert "Add a track" in first.text()
    last = palette.list.item(palette.list.count() - 1)
    assert last.text().startswith("Ask Claude: add a track")
    asked = []
    palette.askClaude.disconnect()          # not the real Claude (it would ask for a key, modally)
    palette.askClaude.connect(asked.append)
    palette._run(last)
    assert asked == ["add a track"]
    win._timer.stop()
    studio.session._dirty = False
    win.close()


# ---------------------------------------------------------------- undo history
def test_history_names_each_step_and_jumps(studio, qt_app):
    from acapella.ui.undo_history import UndoHistory, human

    studio.add_track("Tenor 2", PartRole.TENOR)
    studio.add_track("Tenor 3", PartRole.TENOR)
    done, ahead = studio.session.history()
    assert len(done) >= 2 and not ahead
    panel = UndoHistory(studio)
    panel.show()
    panel.refresh()
    count = len(done)
    before = len(studio.project.tracks)
    panel._jump(panel.list.item(count - 1))                       # one step back
    assert len(studio.project.tracks) == before - 1
    done2, ahead2 = studio.session.history()
    assert len(done2) == count - 1 and len(ahead2) == 1
    panel._jump(panel.list.item(panel.list.count() - 1))          # forward again
    assert len(studio.project.tracks) == before
    assert human("fx slot_ab12cd Threshold") == "Fx Threshold"


# ---------------------------------------------------------------- scale tools
def test_scale_highlight_and_snap(studio, qt_app):
    from acapella.ui.notes import NoteEditor, scale_classes, snap_to_scale

    c_major = scale_classes(0, "major")
    assert c_major == {0, 2, 4, 5, 7, 9, 11}
    assert snap_to_scale(61, c_major) == 62 and snap_to_scale(60, c_major) == 60
    assert scale_classes(9, "minor") == c_major                   # A minor: the same notes
    editor = NoteEditor(studio)
    editor.show()
    assert editor.scale_toggle.text().endswith("major)")      # "Shade the song's key (C major)"
    editor.snap_scale_action.setChecked(True)
    y = editor.canvas.y_of(61)
    assert editor.canvas.snapped_pitch(y + 1) in (60, 62)
    editor.others_toggle.setChecked(False)
    assert editor.canvas.show_others is False


# ---------------------------------------------------------------- loudness
def test_loudness_matches_the_reference_meter():
    import pyloudnorm

    from acapella.ui.loudness import Analysis

    x = np.random.default_rng(3).standard_normal((48000 * 8, 2)) * 0.1
    a = Analysis(x, 48000, 0)
    ref = pyloudnorm.Meter(48000).integrated_loudness(x)
    assert abs(a.integrated - ref) < 0.05
    assert abs(a.short_term(48000 * 6) - pyloudnorm.Meter(48000).integrated_loudness(x[48000 * 3:48000 * 6])) < 0.3
    assert -8 < a.true_peak < 0


# ---------------------------------------------------------------- fades, crossfades, take ratings (visuals)
def test_the_drawn_fade_is_the_rendered_curve():
    from acapella.dsp.render import _ramp
    from acapella.ui.arrangement import FADE_SHAPE_NAMES, LanesCanvas

    from acapella.core import clip_edit

    assert [s for s, _n in FADE_SHAPE_NAMES] == list(clip_edit.FADE_SHAPES)
    for shape in clip_edit.FADE_SHAPES:
        pts = LanesCanvas.fade_curve_points(0, 100, 0, 100, shape, True, steps=11)
        ramp = _ramp(11, shape, True)
        assert [p.y() for p in pts] == [int(100 - 100 * float(g)) for g in ramp]
        assert pts[0].x() == 0 and pts[-1].x() == 100


def test_take_header_flags_colours_and_filters(studio, qt_app, monkeypatch, tmp_path):
    from acapella.ui import take_lane_header as TLH
    from tests.test_render import add_take, sing_part

    studio.save_project(tmp_path / "Takes")
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    track = studio.project.tracks[0]
    studio.set_show_takes(track.id, True)
    host = QApplication.instance() and __import__("PySide6.QtWidgets", fromlist=["QWidget"]).QWidget()
    host.resize(340, 200)
    hdr = TLH.TakeLaneHeaders(studio, track.id, host)
    hdr.sync()
    take = hdr.lanes()[0][0]
    parts = hdr.parts(0)
    assert {"flag", "colour", "filter", "star3"} <= set(parts)
    hdr.act(take, "flag")
    assert studio.project.take_by_id(take.id).flagged
    hdr.act(take, "star3")
    assert studio.project.take_by_id(take.id).rating == 3
    picked = []
    monkeypatch.setattr(TLH.TakeLaneHeaders, "_filter_menu", lambda self: picked.append("filter"))
    monkeypatch.setattr(TLH.TakeLaneHeaders, "_colour_menu", lambda self, t: picked.append("colour"))
    hdr.act(take, "filter")
    hdr.act(take, "colour")
    assert picked == ["filter", "colour"]
    hdr.grab()                                                    # paints without error


def test_the_clip_drawer_sets_fade_shapes(studio, qt_app, tmp_path):
    from acapella.ui.inspector import ClipInspector
    from tests.test_render import add_take, sing_part

    studio.save_project(tmp_path / "Fades")
    add_take(studio.session, 0, sing_part(0, 0.0), correct=False)
    clip = studio.project.clips[0]
    drawer = ClipInspector(studio)
    drawer.set_clip(clip.id)
    combo = drawer.fade_shapes["out_shape"]
    combo.setCurrentIndex(combo.findData("scurve"))
    assert studio.project.clip_by_id(clip.id).fade_out_shape == "scurve"


def test_gain_reduction_is_master_output_over_input_less_the_fader():
    from types import SimpleNamespace

    from acapella.ui.loudness import LoudnessPanel

    pre = np.full(100, 0.5, dtype=np.float32)
    post = np.full(100, 0.25, dtype=np.float32)               # the chain halves it: -6 dB
    result = SimpleNamespace(envelopes={"master": post, "master:pre": pre}, envelope_rate=100.0,
                             start_frame=0, sample_rate=48000)
    gr = LoudnessPanel.gain_reduction(result, 48000 * 0.5, 0.0)
    assert gr == pytest.approx(-6.02, abs=0.05)
    assert LoudnessPanel.gain_reduction(result, 48000 * 0.5, -6.0) == pytest.approx(0.0, abs=0.05)
    levels_only = SimpleNamespace(envelopes={}, start_frame=0, sample_rate=48000)   # the real-time engine
    assert LoudnessPanel.gain_reduction(levels_only, 0, 0.0) is None
