"""The demo song (Harmony Road: built from code, every feature in it) and the tutorial that walks it.

The demo is built once for the module (about half a minute: it sings eight takes and doubles the lead).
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

from acapella import demo_song  # noqa: E402
from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """The pristine demo, built into a scratch config folder."""
    previous = os.environ.get("ACAPELLA_CONFIG_DIR")
    os.environ["ACAPELLA_CONFIG_DIR"] = str(tmp_path_factory.mktemp("demo-cfg"))
    try:
        steps = []
        path = demo_song.ensure_demo(lambda f, t: steps.append((f, t)))
        assert steps and steps[-1][0] == 1.0 and demo_song.is_current(path)
        yield path
    finally:
        if previous is not None:
            os.environ["ACAPELLA_CONFIG_DIR"] = previous


def test_the_melody_is_whole_and_in_key():
    notes = demo_song.melody_notes()
    assert len(notes) > 60 and all(n.lyric for n in notes)
    d_major = {2, 4, 6, 7, 9, 11, 1}
    assert all(n.pitch % 12 in d_major for n in notes)
    assert all(a.end_beat <= b.start_beat + 1e-9 for a, b in zip(notes, notes[1:]))   # one line, no overlaps
    assert notes[-1].pitch % 12 == 2                                                  # ends home, on D


def test_the_demo_has_every_feature(demo):
    p = Session.open(demo).project
    assert p.name == demo_song.TITLE
    assert [s.name for s in p.ordered_sections()] == ["Intro", "Verse", "Chorus"]
    kinds = {t.kind for t in p.tracks}
    assert {"voice", "instrument", "beat"} <= kinds
    keys = next(t for t in p.tracks if t.kind == "instrument")
    assert keys.instrument.kind == "synth" and p.score.part_by_id(keys.part_id).notes
    assert len(keys.automation.get("volume", [])) >= 2                                 # automation
    lead = p.tracks[0]
    lead_takes = [t for t in p.takes if t.track_id == lead.id]
    assert len(lead_takes) >= 4 and len({t.rating for t in lead_takes}) >= 3 and any(t.flagged for t in lead_takes)
    used = {c.take_id for c in p.clips_on(lead.id)}
    assert len(used) >= 3                                                               # a comp of several takes
    punch = next(t for t in lead_takes if "punch" in t.name.lower())
    assert punch.id in used and punch.start_beat > 0
    assert (p.settings.punch_in_beat, p.settings.punch_out_beat) == (64.0, 72.0)
    double = next(t for t in p.tracks if "double" in t.name.lower())
    assert p.clips_on(double.id)                                                        # the doubled lead
    assert any(c.breath_edits for c in p.clips_on(lead.id))                             # breaths turned down
    harmony = [t for t in p.tracks if t.kind == "voice" and t not in (lead, double)]
    assert len(harmony) >= 3 and all(p.clips_on(t.id) for t in harmony)                 # 4-5 sung parts
    assert len(p.buses) >= 2 and len(lead.sends) >= 2                                   # sends to returns
    assert any(k.startswith("send:") for k in lead.automation)
    slots = [s for b in p.buses for s in b.fx.slots] + [s for t in p.tracks for s in t.fx.slots]
    assert slots and all(s.kind == "builtin" for s in slots)                            # opens anywhere
    assert all(t.instrument.kind != "vst3" for t in p.tracks)
    assert len(p.score.markers) >= 2
    assert (p.settings.loop_start_beat, p.settings.loop_end_beat) == (48.0, 80.0)        # the chorus


def test_the_demo_opens_renders_and_plays(demo, qt_app):
    copy = demo_song.fresh_copy()
    assert copy != demo and copy.exists()
    studio = Studio(Session.open(copy))
    try:
        studio.request_render("demo")
        assert studio.wait_for_render(120)
        result = studio.render_state.last_result
        audio = np.asarray(result.audio)
        assert audio.size and 0.02 < float(np.sqrt(np.mean(audio ** 2))) and float(np.max(np.abs(audio))) < 1.0
        for track in studio.project.tracks:                     # every track is heard
            env = np.asarray(result.envelopes[track.id])
            assert float(np.max(env)) > 0.005, track.name
        studio.play(from_beat=48.0)
        studio.stop()
    finally:
        studio.engine.close()


def test_the_tutorial_walks_every_stop_on_the_demo(demo, qt_app, monkeypatch):
    from acapella.ui.main_window import MainWindow
    from acapella.ui.tour import MAX_STEPS

    studio = Studio()
    win = MainWindow(studio)
    win.resize(1600, 1000)
    win.show()
    try:
        assert win.open_demo_song()
        assert studio.project.name == demo_song.TITLE
        win.show_tour()
        tour = win._tour
        assert 8 <= len(tour.items) <= MAX_STEPS == 10
        assert not tour.demo.isVisible()                          # the demo is open already
        words = " ".join(i.title + " " + i.text + " " + i.more for i in tour.items).lower()
        for topic in ("space", "scrub", "punch", "comp", "notes", "pitch", "harmoniz", "arrange", "sheet music",
                      "plug-in", "align", "double", "breath", "mixer", "automation", "ctrl+k"):
            assert topic in words, topic
        for i, item in enumerate(tour.items):
            tour.go(i)
            assert tour.index == i
            assert len(item.text.split()) <= 10, item.text                    # one short line
            assert not tour._hole.isNull(), item.title                         # on a real control
            tour.learn.setChecked(True)
            assert tour.more.isVisibleTo(tour.card) and tour.more.text()
        tour.go(len(tour.items))                                              # Done
        assert win._tour is None and studio.prefs.tour_seen
        # Skip with "Don't show again" unticked: it comes back next time.
        win.show_tour()
        win._tour.go(2)
        win._tour.never.setChecked(False)
        win._tour.finish()
        assert win._tour is None and not studio.prefs.tour_seen
    finally:
        win._timer.stop()
        studio.session._dirty = False
        win.close()
        studio.engine.close()


def test_the_menus_offer_the_demo_and_the_tutorial(qt_app):
    from acapella.ui.main_window import MainWindow

    studio = Studio(Session.new("Menus"))
    win = MainWindow(studio)
    try:
        found = {}
        for menu_action in win.menuBar().actions():
            menu = menu_action.menu()
            for action in menu.actions() if menu else []:
                found[(menu_action.text().replace("&", ""), action.text().replace("&", ""))] = action
        assert ("File", "Open demo song") in found and ("Help", "Open demo song") in found
        tour = found[("Help", "Quick tour")]
        assert tour.toolTip()
        lessons = found[("Help", "Learn Acapella Studio (lessons)")]
        assert lessons.shortcut().toString() == "F1" and lessons.toolTip()
    finally:
        win._timer.stop()
        win.close()
        studio.engine.close()
