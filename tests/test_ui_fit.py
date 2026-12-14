"""Layout and naming checks found by screenshotting every tab and dialog at a laptop size."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture()
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.core.session import Session
    from acapella.core.studio import Studio

    app = QApplication.instance() or QApplication(["test"])
    from acapella.ui import theme

    theme.apply(app)
    s = Studio(Session.new("Fit"))
    yield s
    s.engine.close()


FONTS = next((d for d in ("C:/Windows/Fonts", "/System/Library/Fonts", "/usr/share/fonts") if Path(d).is_dir()), "")

# Widths only mean something in the fonts people see: Qt's offscreen fallback font is far wider than any real
# one (the suite's other width checks are calibrated to it). So these two measure in a child process that
# loads the system's own fonts.
MEASURE = r"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["ACAPELLA_NO_AUDIO"] = "1"
sys.path.insert(0, sys.argv[1])
from PySide6.QtWidgets import QApplication
from acapella.ui.app import build_app
app, w = build_app(["x"])
w.resize(1440, 860); w.show(); app.processEvents()
ins = w.inspector
need, have = ins.widget().minimumSizeHint().width(), ins.viewport().width()
before = w.inspector_dock.width()
w._assistant_panel(); w.assistant_dock.show(); app.processEvents()
print("RESULT", need, have, before, w.assistant_dock.width(), flush=True)
w._confirm_discard = lambda: True
os._exit(0)
"""


def _measure(tmp_path):
    import subprocess

    if not FONTS:
        pytest.skip("no system fonts folder")
    env = dict(os.environ, QT_QPA_FONTDIR=FONTS, ACAPELLA_CONFIG_DIR=str(tmp_path / "cfg"))
    out = subprocess.run([sys.executable, "-c", MEASURE, str(Path(__file__).resolve().parents[1])],
                         capture_output=True, text=True, timeout=90, env=env).stdout
    line = next(l for l in out.splitlines() if l.startswith("RESULT"))
    return [int(x) for x in line.split()[1:]]


def test_the_clip_inspector_fits_the_width_its_dock_opens_at(tmp_path):
    """Five preset buttons in a row and combos as wide as their longest item made the panel 356 px in a
    300 px dock: it scrolled sideways and cut every slider's value off at the edge."""
    need, have, _before, _claude = _measure(tmp_path)
    assert need <= have


def test_imported_section_names_follow_bar_one(studio):
    """Sections are named at import ("Section 2 (bar 10)"); placing bar 1 after a pickup must not leave the
    names one bar off from the ruler and the section list. A name the user chose is kept."""
    from acapella.core.model import Section

    p = studio.project
    p.sections[:] = [Section(name="Section 1 (bar 1)", start_beat=0.0, end_beat=8.0),
                     Section(name="Section 2 (bar 3)", start_beat=8.0, end_beat=16.0),
                     Section(name="Chorus", start_beat=16.0, end_beat=24.0)]
    studio.set_bar_one(4.0)            # a one-bar pickup in 4/4: it is bar 1 (nothing is before bar 1)
    assert p.score.tempo_map.bar_origin_beat == 0.0
    assert [s.name for s in p.sections] == ["Section 1 (bar 1)", "Section 2 (bar 3)", "Chorus"]
    studio.set_bar_one(6.0)            # half a bar of pickup: the song moves two beats later
    assert [s.name for s in p.sections] == ["Section 1 (bar 1)", "Section 2 (bar 3)", "Chorus"]
    assert p.sections[1].start_beat == 10.0


def test_the_claude_panel_opens_beside_the_inspector_without_widening_the_column(tmp_path):
    _need, _have, before, claude = _measure(tmp_path)
    assert claude <= max(before, 300) + 40


def test_a_part_is_selected_when_a_song_opens_and_after_the_selected_one_goes(tmp_path, monkeypatch):
    """With nothing selected, Parts > Duplicate / Move / Delete stayed greyed out (and the Notes and Takes
    tabs empty) until a header was clicked, with nothing saying why."""
    monkeypatch.setenv("ACAPELLA_CONFIG_DIR", str(tmp_path / "cfg"))
    from acapella.core.model import PartRole
    from acapella.ui.app import build_app

    app, w = build_app(["test"])
    try:
        w.studio.add_track("Tenor", PartRole.TENOR)
        w.studio.add_track("Bass", PartRole.BASS)
        w._refresh_all()
        QApplication.processEvents()
        first = w.arrangement.selected_track_id()
        assert first == w.studio.project.tracks[0].id
        w._update_actions()
        assert all(a.isEnabled() for a in w._part_actions)
        w.studio.delete_track(first)
        w._refresh_all()
        QApplication.processEvents()
        assert w.arrangement.selected_track_id() == w.studio.project.tracks[0].id
    finally:
        w._confirm_discard = lambda: True
        w.close()
