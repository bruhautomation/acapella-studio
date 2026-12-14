"""Free plug-ins: a curated catalogue, one-click installs, and sorting by type.

**The catalogue** lists excellent free VST3 plug-ins for a cappella and vocal work.
Each is one of two kinds:

* **Installable** -- open source under a standard licence (GPL, MIT, BSD, AGPL),
  published as a plain archive on the project's own GitHub releases. The version is
  pinned and the file's SHA-256 was recorded from a download checked against the
  digest GitHub publishes for it. Acapella Studio downloads it, refuses it unless size and
  hash match, and copies only the ``.vst3`` bundles into the per-user VST3 folder
  (no installer runs, nothing needs administrator rights, no terms are accepted).
* **Get it** -- everything else: plug-ins that need an account, whose only download
  is an installer with a licence agreement, or whose licence is proprietary or not
  clearly stated. Acapella Studio never accepts terms for the user; "Get it" opens the
  maker's official page.

**Sorting by type** (:func:`category_for`): the plug-in's own VST3 subcategories when
it reports them (learned once by loading it, cached in ``plugin_info.json`` in the
settings folder), else the catalogue's label, else words in its name.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

# -- types ----------------------------------------------------------------------
SYNTHS, SAMPLERS = "Synths", "Samplers"
EQ, DYNAMICS, REVERB, DELAY = "EQ", "Dynamics", "Reverb", "Delay"
PITCH, MODULATION, SATURATION, UTILITY = "Pitch/Vocal", "Modulation", "Saturation", "Utility"
OTHER = "Other"
INSTRUMENT_TYPES = (SYNTHS, SAMPLERS)
#: Display order: instruments first, then the effect types.
CATEGORIES = (SYNTHS, SAMPLERS, EQ, DYNAMICS, REVERB, DELAY, PITCH, MODULATION, SATURATION,
              UTILITY, OTHER)


def group_of(category: str) -> str:
    """"Instruments" or "Effects", for a two-level menu."""
    return "Instruments" if category in INSTRUMENT_TYPES else "Effects"


@dataclass(frozen=True)
class Download:
    """A pinned release file: where, how big, its SHA-256, and how to unpack it."""
    url: str
    size: int
    sha256: str
    version: str
    kind: str = "zip"            # "zip" | "msi" (unpacked with an administrative extract)
    licence: str = ""


@dataclass(frozen=True)
class FreePlugin:
    id: str
    name: str
    maker: str
    category: str
    what: str
    page: str                    # the maker's official page
    #: Lower-case words that identify it in a scanned plug-in's name.
    match: tuple[str, ...]
    download: Download | None = None
    #: Why it is a "Get it" link rather than an install (shown to the user).
    why_link: str = ""
    account: bool = False

    @property
    def installable(self) -> bool:
        return self.download is not None and sys.platform == "win32"


_GH = "https://github.com"

CATALOG: tuple[FreePlugin, ...] = (
    # -- instruments ------------------------------------------------------------
    FreePlugin("surge-xt", "Surge XT", "Surge Synth Team", SYNTHS,
               "Big hybrid synth: pads, basses, leads, thousands of presets (with Surge XT Effects).",
               "https://surge-synthesizer.github.io/", ("surge xt",),
               why_link="Its plug-ins-only archive leaves out the presets and wavetables, so use the "
                        "official installer to get the whole thing."),
    FreePlugin("ob-xf", "OB-Xf", "Surge Synth Team", SYNTHS,
               "Warm analogue polysynth in the Oberheim OB-X tradition; the successor to OB-Xd.",
               "https://github.com/surge-synthesizer/OB-Xf", ("ob-xf", "obxf"),
               Download(f"{_GH}/surge-synthesizer/OB-Xf/releases/download/v1.0.3/ob-xf-Windows-v1.0.3.zip",
                        9222959, "149fda0649daf8a3aa0851801f92515f0dbf6203acf33c0edc7d3c445e80b1e7",
                        "1.0.3", licence="GPL-3.0")),
    FreePlugin("dexed", "Dexed", "Digital Suburban", SYNTHS,
               "The classic DX7 FM synth: electric pianos, bells and basses of the 80s.",
               "https://asb2m10.github.io/dexed/", ("dexed",),
               Download(f"{_GH}/asb2m10/dexed/releases/download/v1.1.1/Dexed-1.1.1-win.zip",
                        12355520, "567eabcfd15674aaae51ca8cbe30b003c6562aeb18ee5bef1f86249cbb3e319c",
                        "1.1.1", licence="GPL-3.0")),
    FreePlugin("vital", "Vital", "Matt Tytel", SYNTHS,
               "Wavetable synth with a visual, drag-and-drop design.",
               "https://vital.audio/", ("vital",), account=True,
               why_link="The download needs a free Vital account."),
    FreePlugin("odin2", "Odin 2", "The Wave Warden", SYNTHS,
               "Semi-modular synth with a friendly layout, great basses and leads.",
               "https://thewavewarden.com/odin2", ("odin",),
               why_link="Only published as an installer."),
    FreePlugin("tal-noisemaker", "TAL-NoiseMaker", "TAL Software", SYNTHS,
               "Simple, great-sounding virtual analogue synth with lots of presets.",
               "https://tal-software.com/products/tal-noisemaker", ("noisemaker",),
               why_link="Proprietary freeware with its own licence terms."),
    FreePlugin("cardinal", "Cardinal", "DISTRHO", SYNTHS,
               "A whole modular synth rack (VCV Rack modules) as one plug-in.",
               "https://cardinal.kx.studio/", ("cardinal",),
               why_link="Over 1 GB; get it from its page if you want it."),
    FreePlugin("labs", "Spitfire LABS", "Spitfire Audio", SAMPLERS,
               "Beautifully recorded pianos, strings, choirs and textures.",
               "https://labs.spitfireaudio.com/", ("labs",), account=True,
               why_link="Needs a free Spitfire account and their app."),
    FreePlugin("decent-sampler", "Decent Sampler", "Decent Samples", SAMPLERS,
               "Sample player with a big library of free instruments (pianos, guitars, choirs).",
               "https://www.decentsamples.com/product/decent-sampler-plugin/", ("decentsampler", "decent sampler"),
               why_link="Proprietary freeware; downloaded from the maker's page."),
    FreePlugin("sfizz", "sfizz", "SFZTools", SAMPLERS,
               "Plays SFZ sample instruments: many free pianos, orchestras and choirs use the format.",
               "https://sfz.tools/sfizz/", ("sfizz",),
               why_link="Its plug-in is only published as an installer (the win64 zip holds the "
                        "library, not the plug-in)."),
    FreePlugin("sforzando", "sforzando", "Plogue", SAMPLERS,
               "Plays SFZ sample instruments.",
               "https://www.plogue.com/products/sforzando.html", ("sforzando",),
               why_link="Proprietary freeware, installer only."),
    FreePlugin("dave-choir", "Dave Choir (SFZ / Decent Sampler)", "Decent Samples", SAMPLERS,
               "A free sampled choir to play pads and 'aahs' under the voices.",
               "https://www.decentsamples.com/2019/04/09/new-free-sample-dave-choir/", ("dave choir",),
               why_link="A sound library, not a plug-in, and its licence is not clearly stated."),
    # -- effects --------------------------------------------------------------
    FreePlugin("zl-equalizer", "ZL Equalizer 2", "ZL Audio", EQ,
               "Precise dynamic EQ with a spectrum display: clean up and shape each voice.",
               "https://github.com/ZL-Audio/ZLEqualizer", ("zl equalizer",),
               Download(f"{_GH}/ZL-Audio/ZLEqualizer/releases/download/1.4.2/ZL.Equalizer.2-1.4.2-Windows-x86-64.msi",
                        10375168, "fd890296db3887443d9a0dc1133df80b0b0c504d94dc30bcd4cb85a57ffad4a9",
                        "1.4.2", kind="msi", licence="AGPL-3.0")),
    FreePlugin("tdr-nova", "TDR Nova", "Tokyo Dawn Records", EQ,
               "Dynamic EQ much loved for taming harsh vocals.",
               "https://www.tokyodawn.net/tdr-nova/", ("tdr nova",),
               why_link="Proprietary freeware with its own licence terms."),
    FreePlugin("zl-compressor", "ZL Compressor", "ZL Audio", DYNAMICS,
               "Transparent compressor with a clear display of what it is doing.",
               "https://github.com/ZL-Audio/ZLCompressor", ("zl compressor",),
               Download(f"{_GH}/ZL-Audio/ZLCompressor/releases/download/0.6.1/ZL.Compressor-0.6.1-Windows-x86-64.msi",
                        10944512, "4e6e14da03cbd4513d890fac01889982e3cd96b2cdeb73678507a09b0c463f7f",
                        "0.6.1", kind="msi", licence="AGPL-3.0")),
    FreePlugin("tdr-kotelnikov", "TDR Kotelnikov", "Tokyo Dawn Records", DYNAMICS,
               "Gentle, very clean mastering-grade compressor; lovely on a vocal bus.",
               "https://www.tokyodawn.net/tdr-kotelnikov/", ("kotelnikov",),
               why_link="Proprietary freeware with its own licence terms."),
    FreePlugin("dragonfly", "Dragonfly Reverb", "Michael Willis", REVERB,
               "Hall, room, plate and early-reflection reverbs: natural spaces for a choir.",
               "https://michaelwillis.github.io/dragonfly-reverb/", ("dragonfly",),
               Download(f"{_GH}/michaelwillis/dragonfly-reverb/releases/download/3.2.10/dragonfly-reverb-3.2.10-win64.zip",
                        22447365, "ca5f35f9dcd9a33f06490d3c92f04061a1a798cb81257d5ca5851bdda0824c66",
                        "3.2.10", licence="GPL-3.0")),
    FreePlugin("supermassive", "Valhalla Supermassive", "Valhalla DSP", REVERB,
               "Huge washes of reverb and echo: dreamy pads behind a lead vocal.",
               "https://valhalladsp.com/shop/reverb/valhalla-supermassive/", ("supermassive",),
               why_link="Its installer asks you to accept Valhalla's licence."),
    FreePlugin("freq-echo", "Valhalla Freq Echo", "Valhalla DSP", DELAY,
               "Analogue-style echo with a frequency shifter.",
               "https://valhalladsp.com/shop/delay/valhalla-freq-echo/", ("freq echo",),
               why_link="Its installer asks you to accept Valhalla's licence."),
    FreePlugin("graillon", "Graillon 3 (free edition)", "Auburn Sounds", PITCH,
               "Live pitch correction and voice changing: robot, pitch shift, formants.",
               "https://www.auburnsounds.com/products/Graillon.html", ("graillon",),
               why_link="Proprietary freeware with its own licence terms."),
    FreePlugin("mautopitch", "MAutoPitch", "MeldaProduction", PITCH,
               "Automatic pitch correction with formant control (in MFreeFXBundle).",
               "https://www.meldaproduction.com/MAutoPitch", ("mautopitch",),
               why_link="Comes in Melda's installer, which asks you to accept their licence."),
    FreePlugin("space-modulator", "Valhalla Space Modulator", "Valhalla DSP", MODULATION,
               "Flanging, chorus and doubling textures.",
               "https://valhalladsp.com/shop/modulation/valhalla-space-modulator/", ("space modulator",),
               why_link="Its installer asks you to accept Valhalla's licence."),
    FreePlugin("airwindows", "Airwindows Consolidated", "Airwindows", SATURATION,
               "Hundreds of Chris Johnson's effects in one: consoles, tape, saturation, more.",
               "https://www.airwindows.com/consolidated/", ("airwindows",),
               Download(f"{_GH}/baconpaul/airwin2rack/releases/download/DAWPlugin/"
                        "AirwindowsConsolidated-2026-11-28-317df39-Windows.zip",
                        13620984, "24f0e63857a18613f55057614daeb9d8fd4d8620261c6a90e6ee065703a7deca",
                        "2026-11-28 (317df39)", licence="MIT")),
    FreePlugin("chow-tape", "CHOW Tape Model", "Chowdhury DSP", SATURATION,
               "Analogue tape saturation, wow and flutter.",
               "https://chowdsp.com/products.html#tape", ("chowtape", "chow tape"),
               why_link="Only published as an installer."),
    FreePlugin("mfreefx", "MFreeFXBundle", "MeldaProduction", UTILITY,
               "37 free effects: analysers, EQ, compressor, tuner, utilities.",
               "https://www.meldaproduction.com/MFreeFXBundle", ("mfreefx", "manalyzer", "mutility"),
               why_link="Melda's installer asks you to accept their licence."),
)

BY_ID = {e.id: e for e in CATALOG}


def entry_for(name: str) -> FreePlugin | None:
    """The catalogue entry a scanned plug-in name belongs to, if any."""
    low = name.lower()
    for entry in CATALOG:
        if any(word in low for word in entry.match):
            return entry
    return None


def installed(entry: FreePlugin, plugin_names: list[str]) -> bool:
    names = [n.lower() for n in plugin_names]
    return any(word in name for word in entry.match for name in names)


# -- sorting by type ------------------------------------------------------------
#: VST3 subcategory words (as JUCE reports them, e.g. "Fx|Reverb") -> our type.
_SUBCATEGORIES = (
    ("sampler", SAMPLERS), ("drum", SAMPLERS), ("piano", SAMPLERS), ("synth", SYNTHS),
    ("eq", EQ), ("filter", EQ), ("dynamics", DYNAMICS), ("reverb", REVERB), ("delay", DELAY),
    ("pitch", PITCH), ("modulation", MODULATION), ("distortion", SATURATION),
    ("tools", UTILITY), ("analyzer", UTILITY), ("spatial", UTILITY), ("mastering", UTILITY),
    ("restoration", UTILITY), ("surround", UTILITY), ("generator", SYNTHS),
)
#: Words in a plug-in's name, when it says nothing itself (checked in this order).
_NAME_WORDS = (
    ("sampler", SAMPLERS), ("sfz", SAMPLERS), ("sforzando", SAMPLERS), ("kontakt", SAMPLERS),
    ("reverb", REVERB), ("verb", REVERB), ("room", REVERB), ("hall", REVERB), ("plate", REVERB),
    ("delay", DELAY), ("echo", DELAY),
    ("eq", EQ), ("equaliz", EQ), ("filter", EQ),
    ("compress", DYNAMICS), ("limit", DYNAMICS), ("gate", DYNAMICS), ("de-ess", DYNAMICS),
    ("deess", DYNAMICS), ("dynamic", DYNAMICS), ("leveler", DYNAMICS),
    ("tune", PITCH), ("pitch", PITCH), ("vocal", PITCH), ("voice", PITCH), ("formant", PITCH),
    ("chorus", MODULATION), ("flang", MODULATION), ("phaser", MODULATION), ("tremolo", MODULATION),
    ("modulat", MODULATION), ("vibrato", MODULATION),
    ("tape", SATURATION), ("saturat", SATURATION), ("distort", SATURATION), ("drive", SATURATION),
    ("tube", SATURATION), ("console", SATURATION), ("crush", SATURATION),
    ("analy", UTILITY), ("meter", UTILITY), ("scope", UTILITY), ("utility", UTILITY),
    ("tuner", UTILITY), ("gain", UTILITY), ("width", UTILITY), ("imager", UTILITY),
    ("synth", SYNTHS),
)

_META_LOCK = threading.Lock()
_META: dict[str, dict] | None = None


def _meta_path() -> Path:
    from ..core.prefs import settings_dir

    return settings_dir() / "plugin_info.json"


def _meta() -> dict[str, dict]:
    global _META
    with _META_LOCK:
        if _META is None:
            try:
                _META = json.loads(_meta_path().read_text(encoding="utf-8"))
            except (OSError, ValueError):
                _META = {}
        return _META


def remember(path: str, plugin) -> None:
    """Note what a loaded plug-in says about itself (instrument? its subcategories)."""
    info = {"instrument": bool(getattr(plugin, "is_instrument", False)),
            "category": str(getattr(plugin, "category", "") or ""),
            "vendor": str(getattr(plugin, "manufacturer_name", "") or "")}
    meta = _meta()
    if meta.get(path) == info:
        return
    with _META_LOCK:
        meta[path] = info
        try:
            target = _meta_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
        except OSError:
            pass


def known(path: str) -> dict | None:
    return _meta().get(path)


def named_effect(name: str) -> bool:
    """Its name says it is an effect ("Surge XT Effects", "Odin FX")."""
    return any(w in ("effect", "effects", "fx") for w in name.lower().replace("_", " ").split())


def category_for(name: str, path: str = "", instrument: bool | None = None) -> str:
    """A plug-in's type, for sorting: its own VST3 subcategories, else the catalogue,
    else words in its name; ``instrument`` (when known) settles instrument vs effect."""
    info = known(path) if path else None
    if info is not None and instrument is None:
        instrument = info.get("instrument")
    sub = (info or {}).get("category", "").lower()
    words = [w.strip() for w in sub.replace("/", "|").split("|") if w.strip()]
    for word in words:
        if word in ("fx", "instrument", "instruments"):
            continue
        for key, category in _SUBCATEGORIES:
            if key in word:
                if instrument is True and category not in INSTRUMENT_TYPES:
                    return SYNTHS
                if instrument is False and category in INSTRUMENT_TYPES:
                    break
                return category
    entry = entry_for(name)
    # "Surge XT Effects" matches the Surge XT entry, but it is the effects half of that install.
    if entry is not None and named_effect(name) and instrument is not True and entry.category in INSTRUMENT_TYPES:
        entry = None
    if entry is not None and (instrument is None or (entry.category in INSTRUMENT_TYPES) == instrument):
        return entry.category
    low = name.lower().replace("_", " ")
    for key, category in _NAME_WORDS:
        if key in low and (instrument is None or (category in INSTRUMENT_TYPES) == instrument):
            return category
    if instrument:
        return SYNTHS
    return OTHER


def sort_by_type(plugins: list, instrument_paths: set[str] | None = None) -> list[tuple[str, list]]:
    """[(type, [plug-in, ...]), ...] in CATEGORIES order, empty types left out.
    ``plugins`` are PluginInfo-like (``.name``, ``.path``)."""
    groups: dict[str, list] = {}
    for p in plugins:
        inst = None if instrument_paths is None else (p.path in instrument_paths or None)
        if inst is None and instrument_paths is not None and known(p.path) is not None:
            inst = bool(known(p.path).get("instrument"))
        groups.setdefault(category_for(p.name, p.path, inst), []).append(p)
    return [(c, sorted(groups[c], key=lambda p: p.name.lower())) for c in CATEGORIES if c in groups]


# -- installing -----------------------------------------------------------------
def user_vst3_dir() -> Path:
    """The per-user VST3 folder (Steinberg's standard one on Windows): no
    administrator rights needed, and every DAW looks there."""
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "Programs" / "Common" / "VST3"
    if sys.platform == "darwin":
        return Path.home() / "Library/Audio/Plug-Ins/VST3"
    return Path.home() / ".vst3"


class InstallError(Exception):
    pass


Progress = Callable[[float, str], None]


def _fetch(url: str, target: Path, size: int, progress: Progress | None, timeout: float) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "AcapellaStudio-plugin-installer"})
    done = 0
    with urllib.request.urlopen(request, timeout=timeout) as response, open(target, "wb") as out:
        while True:
            chunk = response.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if done > size * 2 + (1 << 20):
                raise InstallError("the download is far bigger than it should be")
            if progress and size:
                progress(min(0.9, 0.9 * done / size), f"downloading {done / 1e6:.1f} of {size / 1e6:.1f} MB")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, download: Download) -> None:
    """Size and SHA-256 must both match the pinned values, or nothing is installed."""
    got = path.stat().st_size
    if got != download.size:
        raise InstallError(f"the file is {got} bytes, expected {download.size}")
    if not download.sha256:
        raise InstallError("no recorded checksum for this file, so it is not installed")
    digest = sha256_of(path)
    if digest != download.sha256:
        raise InstallError(f"checksum mismatch (got {digest[:12]}..., expected {download.sha256[:12]}...)")


def _safe_extract_zip(archive: Path, into: Path) -> None:
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/")).parts
            if not parts or member.filename.startswith(("/", "\\")) or ".." in parts or ":" in parts[0]:
                raise InstallError(f"unsafe path in the archive: {member.filename}")
        z.extractall(into)


def _extract_msi(archive: Path, into: Path, timeout: float) -> None:
    """An administrative extract: unpacks the files, runs no installer, accepts nothing."""
    if sys.platform != "win32":
        raise InstallError("MSI packages can only be unpacked on Windows")
    result = subprocess.run(["msiexec", "/a", str(archive), "/qn", f"TARGETDIR={into}"],
                            capture_output=True, timeout=timeout)
    if result.returncode != 0:
        raise InstallError(f"the package could not be unpacked (msiexec {result.returncode})")


def bundles_in(root: Path) -> list[Path]:
    """The outermost ``.vst3`` bundles (folders) or files under ``root``."""
    found: list[Path] = []
    for path in sorted(root.rglob("*.vst3"), key=lambda p: len(p.parts)):
        if any(parent in found for parent in path.parents):
            continue
        found.append(path)
    return found


def install(entry: FreePlugin, dest: Path | None = None, progress: Progress | None = None,
            timeout: float = 120.0, fetch: Callable | None = None) -> list[Path]:
    """Download, verify and unpack ``entry`` into ``dest`` (the per-user VST3 folder).
    Returns the installed bundles; raises InstallError (nothing installed) on any problem.
    ``fetch(url, target, size, progress, timeout)`` replaces the network in tests."""
    download = entry.download
    if download is None:
        raise InstallError(entry.why_link or "this one is installed from the maker's page")
    dest = Path(dest) if dest is not None else user_vst3_dir()
    work = Path(tempfile.mkdtemp(prefix="strata-plugin-"))
    try:
        archive = work / ("download." + download.kind)
        (fetch or _fetch)(download.url, archive, download.size, progress, timeout)
        if progress:
            progress(0.92, "checking the file")
        verify(archive, download)
        unpacked = work / "unpacked"
        unpacked.mkdir()
        if progress:
            progress(0.95, "unpacking")
        if download.kind == "zip":
            _safe_extract_zip(archive, unpacked)
        elif download.kind == "msi":
            _extract_msi(archive, unpacked, timeout)
        else:
            raise InstallError(f"unknown package kind {download.kind}")
        bundles = bundles_in(unpacked)
        if not bundles:
            raise InstallError("no VST3 plug-in was found in the download")
        dest.mkdir(parents=True, exist_ok=True)
        placed = []
        for bundle in bundles:
            target = dest / bundle.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            if bundle.is_dir():
                shutil.copytree(bundle, target)
            else:
                shutil.copy2(bundle, target)
            placed.append(target)
        if progress:
            progress(1.0, "installed")
        return placed
    finally:
        shutil.rmtree(work, ignore_errors=True)
