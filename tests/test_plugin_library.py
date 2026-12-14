"""The free plug-in catalogue: pinned official downloads, checksum-verified installs
into the per-user VST3 folder, the "Free plug-ins" screen, and sorting by type.
Nothing here touches the network except the tests marked ``network``."""
from __future__ import annotations

import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from acapella.fx import plugin_library as lib  # noqa: E402


def test_the_catalogue_is_pinned_to_official_releases():
    assert len({e.id for e in lib.CATALOG}) == len(lib.CATALOG)
    assert all(e.category in lib.CATEGORIES and e.page.startswith("https://") for e in lib.CATALOG)
    for e in lib.CATALOG:
        if e.download is None:
            assert e.why_link, e.name                     # always says why it is a link
            continue
        d = e.download
        assert d.url.startswith("https://github.com/") and "/releases/download/" in d.url
        assert d.version and d.size > 1_000_000 and d.licence
        assert len(d.sha256) == 64 and all(c in "0123456789abcdef" for c in d.sha256), e.name
    for needed in (lib.SYNTHS, lib.SAMPLERS, lib.EQ, lib.DYNAMICS, lib.REVERB, lib.PITCH):
        assert any(e.category == needed for e in lib.CATALOG)
    # Accounts and licence agreements are never automated.
    for name in ("vital", "labs", "supermassive", "mfreefx", "tdr-nova", "graillon"):
        assert lib.BY_ID[name].download is None


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def _entry(data: bytes, sha: str | None = None) -> lib.FreePlugin:
    d = lib.Download("https://github.com/x/y/releases/download/1/x.zip", len(data),
                     sha if sha is not None else hashlib.sha256(data).hexdigest(), "1.0", licence="MIT")
    return lib.FreePlugin("fake", "Fake Verb", "Me", lib.REVERB, "", "https://example.org", ("fake verb",), d)


def _fetcher(data: bytes):
    def fetch(url, target, size, progress, timeout):
        Path(target).write_bytes(data)
    return fetch


def test_install_verifies_then_copies_only_the_bundles(tmp_path):
    data = _zip({"Fake-1.0/Fake Verb.vst3/Contents/x86_64-win/Fake Verb.vst3": b"bin",
                 "Fake-1.0/Fake Verb.vst3/Contents/Resources/x.txt": b"r",
                 "Fake-1.0/README.txt": b"hello", "Fake-1.0/Fake Verb.clap": b"clap"})
    dest = tmp_path / "VST3"
    steps = []
    placed = lib.install(_entry(data), dest, progress=lambda f, m: steps.append(f), fetch=_fetcher(data))
    assert placed == [dest / "Fake Verb.vst3"]
    assert (dest / "Fake Verb.vst3" / "Contents" / "x86_64-win" / "Fake Verb.vst3").read_bytes() == b"bin"
    assert sorted(x.name for x in dest.iterdir()) == ["Fake Verb.vst3"]
    assert steps[-1] == 1.0


@pytest.mark.parametrize("problem", ["hash", "size", "nohash", "unsafe", "empty"])
def test_a_bad_download_installs_nothing(tmp_path, problem):
    good = _zip({"A.vst3/Contents/x86_64-win/A.vst3": b"bin"})
    data, entry = good, _entry(good)
    if problem == "hash":
        entry = _entry(good, sha="0" * 64)
    elif problem == "size":
        data = good + b"x"
    elif problem == "nohash":
        entry = _entry(good, sha="")
    elif problem == "unsafe":
        data = _zip({"../evil.vst3": b"x"})
        entry = _entry(data)
    elif problem == "empty":
        data = _zip({"readme.txt": b"x"})
        entry = _entry(data)
    dest = tmp_path / "VST3"
    with pytest.raises(lib.InstallError):
        lib.install(entry, dest, fetch=_fetcher(data))
    assert not dest.exists() or not any(dest.iterdir())
    assert not (tmp_path / "evil.vst3").exists()


class _Fake:
    def __init__(self, instrument, category):
        self.is_instrument, self.category, self.manufacturer_name = instrument, category, "X"


def test_sorting_by_type_uses_subcategories_then_the_catalogue_then_names(tmp_path):
    from acapella.fx.plugins import PluginInfo

    lib.remember(str(tmp_path / "Mystery.vst3"), _Fake(False, "Fx|Reverb"))
    lib.remember(str(tmp_path / "Keys.vst3"), _Fake(True, "Instrument|Sampler"))
    assert lib.category_for("Mystery", str(tmp_path / "Mystery.vst3")) == lib.REVERB
    assert lib.category_for("Keys", str(tmp_path / "Keys.vst3")) == lib.SAMPLERS
    assert lib.category_for("TDR Nova") == lib.EQ                       # the catalogue's label
    assert lib.category_for("Graillon 3") == lib.PITCH
    assert lib.category_for("DragonflyHallReverb") == lib.REVERB
    assert lib.category_for("My Compressor") == lib.DYNAMICS             # a word in its name
    assert lib.category_for("Tape Cassette 2") == lib.SATURATION
    assert lib.category_for("Odd Thing", instrument=True) == lib.SYNTHS
    assert lib.category_for("Odd Thing", instrument=False) == lib.OTHER
    plugins = [PluginInfo("c:/a/Surge XT.vst3", "Surge XT"), PluginInfo("c:/a/ZL Equalizer 2.vst3", "ZL Equalizer 2"),
               PluginInfo("c:/a/sfizz.vst3", "sfizz"), PluginInfo("c:/a/DragonflyRoomReverb.vst3", "DragonflyRoomReverb")]
    order = [c for c, _p in lib.sort_by_type(plugins, {"c:/a/Surge XT.vst3", "c:/a/sfizz.vst3"})]
    assert order == [lib.SYNTHS, lib.SAMPLERS, lib.EQ, lib.REVERB]


def test_the_free_plugins_screen_installs_marks_and_reports_failures(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from acapella.fx import plugins as vst

    from acapella.ui.free_plugins import FreePluginsDialog
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    folder = tmp_path / "vst3"
    folder.mkdir()
    studio.prefs.vst_folders = [str(folder)]
    monkeypatch.setattr(vst, "search_paths", lambda extra=None, deep=False: [folder])  # not this PC's
    done = []

    def installer(entry, progress=None, **_kw):
        progress(0.5, "downloading")
        if entry.id == "ob-xf":
            raise lib.InstallError("checksum mismatch")
        bundle = folder / f"{entry.match[0]}.vst3"
        bundle.mkdir()
        done.append(entry.id)
        return [bundle]

    dialog = FreePluginsDialog(studio, installer=installer)
    dialog._learn = lambda placed: None                  # nothing real to load
    installable = [e for e in lib.CATALOG if e.installable and not dialog.is_installed(e)]
    assert installable and dialog.install_all.isEnabled()
    assert dialog.buttons["vital"].text() == "Get it"
    dialog.install_everything()
    dialog.wait(30)
    assert set(done) == {e.id for e in installable} - {"ob-xf"}
    for e in installable:
        if e.id == "ob-xf":
            assert dialog.rows[e.id].text(1).startswith("Failed: checksum") and dialog.buttons[e.id].text() == "Retry"
        else:
            assert dialog.rows[e.id].text(1) == "✓ Installed" and dialog.buttons[e.id].text() == "Get it"
    dialog.close()
    studio.shutdown()


def test_the_picker_is_sorted_by_type(tmp_path):
    from PySide6.QtWidgets import QApplication

    from acapella.fx.plugins import PluginInfo
    from acapella.ui.instrument_picker import InstrumentPicker
    from tests.test_clip_edit import make

    QApplication.instance() or QApplication(["test"])
    studio = make(tmp_path)
    picker = InstrumentPicker(studio, None)
    picker._fill([PluginInfo("c:/a/sfizz.vst3", "sfizz"), PluginInfo("c:/a/Dexed.vst3", "Dexed")])
    texts = [picker.list.item(i).text().split("   ")[0] for i in range(picker.list.count())]
    assert texts == ["Synths", "Dexed", "Samplers", "sfizz"]
    picker.close()
    studio.shutdown()


@pytest.mark.network
@pytest.mark.parametrize("entry_id", [e.id for e in lib.CATALOG if e.download is not None])
def test_the_pinned_files_still_download_and_match(tmp_path, entry_id):
    entry = lib.BY_ID[entry_id]
    placed = lib.install(entry, tmp_path / "VST3", timeout=120)
    assert placed and all(p.name.endswith(".vst3") for p in placed)
