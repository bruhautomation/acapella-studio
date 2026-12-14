"""Windows that resize the way they should (ui/window_state.py, ui/clipcheck.py).

Every dialog in acapella/ui is opened, made as small as it allows and then twice that, and nothing in it
may be cut off; each is resizable, fits a 1280 x 720 screen at its smallest, and comes back at the size it
was left. Splitters fold and are remembered; bottom-zone tabs open in their own windows and come back;
View > Reset layout undoes all of it. The main window is checked at 1280 x 720, 1920 x 1080 and 2560 x 1440.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella.core.session import Session  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import clipcheck, theme, window_state  # noqa: E402
from tests.midi_fixtures import satb_multitrack  # noqa: E402

@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture(scope="module")
def window(qt_app, tmp_path_factory):
    from acapella.ui.main_window import MainWindow

    folder = tmp_path_factory.mktemp("layout")
    studio = Studio(Session.new("Layout"))
    studio.import_midi(satb_multitrack(folder / "satb.mid"))
    win = MainWindow(studio)
    win.resize(1600, 1000)                  # room for the editor's effects chain (it folds under 480 px)
    win.show()
    qt_app.processEvents()
    yield win
    win._timer.stop()
    studio.session._dirty = False
    win.close()
    studio.engine.close()


FONTS = next((d for d in ("C:/Windows/Fonts", "/System/Library/Fonts", "/usr/share/fonts") if Path(d).is_dir()), "")


def run_audit(tmp_path, scale: str) -> dict:
    """acapella/ui/layout_audit.py in a child process with the system's fonts (sizes only mean something in
    the fonts people see; Qt's offscreen fallback font is far wider than any real one)."""
    import json
    import subprocess

    if not FONTS:
        pytest.skip("no system fonts folder")
    env = dict(os.environ, QT_QPA_FONTDIR=FONTS, QT_QPA_PLATFORM="offscreen", QT_SCALE_FACTOR=scale,
               ACAPELLA_CONFIG_DIR=str(tmp_path / "cfg"), ACAPELLA_NO_AUDIO="1")
    out = subprocess.run([sys.executable, "-m", "acapella.ui.layout_audit"], capture_output=True, text=True,
                         timeout=150, env=env, cwd=str(Path(__file__).resolve().parents[1]))
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("REPORT ")), None)
    assert line, out.stdout[-1500:] + out.stderr[-1500:]
    return json.loads(line[len("REPORT "):])


@pytest.mark.parametrize("scale", ["1", "1.5"])
def test_every_dialog_and_window_resizes_without_clipping(tmp_path, scale):
    """Every dialog: resizable, fits 1280 x 720 at its smallest, nothing cut off at its smallest or at twice
    that. The Mixer, Takes and Workflow tabs in their own windows the same. The main window on 1280 x 720,
    1920 x 1080 and 2560 x 1440 (at 150 %: the two larger)."""
    report = run_audit(tmp_path, scale)
    assert report["dialogs"] >= 25
    assert not report["problems"], "\n".join(report["problems"])


def test_a_dialog_comes_back_at_the_size_it_was_left(window, qt_app):
    from acapella.ui.add_track import AddTrackDialog

    first = AddTrackDialog(window)
    first.show()
    qt_app.processEvents()
    first.resize(first.width() + 150, first.height() + 90)
    size = first.size()
    first.hide()
    second = AddTrackDialog(window)
    second.show()
    qt_app.processEvents()
    assert second.size() == size
    second.hide()
    assert window_state.path().exists()
    assert "dialogs" in window_state.path().read_text(encoding="utf-8")
    prefs_file = window_state.path().parent / "preferences.json"
    assert not prefs_file.exists() or "AddTrackDialog" not in prefs_file.read_text(encoding="utf-8")


def test_splitters_fold_and_are_remembered(window, qt_app):
    split = window.mixer_pane.split
    assert split.handleWidth() >= 8 and split.childrenCollapsible()
    assert split.handle(1).toolTip()
    window.tabs.setCurrentWidget(window.fx_rack)
    qt_app.processEvents()
    split.setSizes([300, 150])
    sizes = split.sizes()
    window_state.toggle_fold(split)
    assert min(split.sizes()) == 0
    window_state.toggle_fold(split)
    assert min(split.sizes()) > 0
    split.setSizes([sum(sizes) - 150, 150])
    window_state._save_splitter(split, "mixer/chain")
    stored = window_state.store().value("splitters/mixer/chain")
    assert stored is not None and len(bytes(stored)) > 0


def test_nothing_floats_or_detaches(window, qt_app):
    """Fixed sections: no dock widgets, no pop-out tabs, and an old "detached" record is forgotten."""
    from PySide6.QtWidgets import QDockWidget

    assert not window.findChildren(QDockWidget)
    assert not hasattr(window.tabs, "detach") and window.tabs.tabBar().isHidden()
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["Editor", "Mixer"]
    window_state.store().setValue("panes/detached", ["Mixer"])
    window._restore_window_state()
    assert not window_state.store().contains("panes/detached")


def test_reset_layout_puts_everything_back(window, qt_app):
    window.history_dock.show()
    window.section_dock.show()
    window_state.toggle_fold(window.mixer_pane.split)
    qt_app.processEvents()
    window._reset_layout()
    qt_app.processEvents()
    assert not window.history_dock.isVisible() and not window.section_dock.isVisible()
    assert window.left_panel.folded
    assert window.mixer_pane.split.sizes()[0] > 0                     # the strips are back
    assert not window.mixer_pane.chain_toggle.isChecked()               # the effects chain starts folded (a strip's FX opens it)
    assert not window_state.store().allKeys()
