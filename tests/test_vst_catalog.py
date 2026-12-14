"""Free-instrument catalog, and loading current .vst3 bundles that pedalboard's JUCE
cannot open from the bundle folder (Surge XT, Dexed 1.1, Decent Sampler)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acapella.fx import free_instruments as free  # noqa: E402
from acapella.fx import plugins as vst  # noqa: E402


def test_the_catalog_points_at_official_pages_and_spots_installed_ones():
    assert len(free.CATALOG) >= 8
    assert all(e.url.startswith("https://") for e in free.CATALOG)
    surge = next(e for e in free.CATALOG if e.name == "Surge XT")
    assert free.installed(surge, ["Surge XT", "Dexed"]) and not free.installed(surge, ["Odin2"])
    labs = next(e for e in free.CATALOG if "LABS" in e.name)
    assert labs.account and free.installed(labs, ["LABS (64 Bit)"])


def test_the_inner_binary_is_tried_when_the_bundle_will_not_scan(tmp_path, monkeypatch):
    bundle = tmp_path / "Synth.vst3"
    inner = bundle / "Contents" / ("x86_64-win" if sys.platform == "win32" else "x86_64-linux") / "Synth.vst3"
    inner.parent.mkdir(parents=True)
    inner.write_bytes(b"")
    tried = []

    class Fake:
        def __init__(self, path, plugin_name=None):
            tried.append(path)
            if path == str(bundle):
                raise ImportError("unsupported plugin format or scan failure")
            self.is_instrument = True

    monkeypatch.setattr(vst.pb, "VST3Plugin", Fake)
    vst._CACHE.clear()
    plugin, error = vst.load_vst3(str(bundle))
    assert plugin is not None and error == ""
    assert tried == [str(bundle), str(inner)]
    assert vst._inner_binaries(str(tmp_path / "missing.vst3")) == []


def test_the_picker_lists_free_instruments(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.ui.instrument_picker import InstrumentPicker
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    picker = InstrumentPicker(studio, None)
    assert picker.free.count() == len(free.CATALOG)
    picker.free.setCurrentRow(0)
    assert picker.get_button.isEnabled()
