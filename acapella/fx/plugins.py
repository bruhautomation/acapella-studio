"""VST3 discovery and loading.

Loading a plugin can crash the host, so every load is guarded and *failures*
are cached: a plugin that failed once is not retried on every render.

Successes are deliberately **not** cached. An instance is mutable state -- the
caller writes the slot's saved state and parameters onto it -- so handing the
same object to two slots that name the same file made whichever chain compiled
last decide the settings for both. Measured with Tape Cassette 2 on two parts,
one at saturation -24 dB and one at +24 dB: the part nobody had touched changed
by 19 dB, and its cached buffer was not invalidated either, so it kept playing
the old sound until something unrelated re-rendered it. Instantiation is slow,
which is exactly why :class:`~acapella.fx.chain.ChainRuntime` exists -- the cost
now lands only on a chain rebuild, which is already the slow path.
"""
from __future__ import annotations

import re
import threading

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pedalboard as pb

#: Where each OS keeps VST3s.
if sys.platform == "darwin":
    DEFAULT_SEARCH_PATHS = [Path("/Library/Audio/Plug-Ins/VST3"), Path.home() / "Library/Audio/Plug-Ins/VST3"]
elif sys.platform.startswith("linux"):
    DEFAULT_SEARCH_PATHS = [Path("/usr/lib/vst3"), Path("/usr/local/lib/vst3"), Path.home() / ".vst3"]
else:
    _PF = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    _PF86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    DEFAULT_SEARCH_PATHS = [
        _PF / "Common Files" / "VST3",
        _PF86 / "Common Files" / "VST3",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Common" / "VST3",
    ]

#: Where DAWs and plug-in makers on Windows commonly put plug-ins besides the
#: standard VST3 folders. Scanning them finds VST3s installed off the beaten
#: track, and VST2 .dll plug-ins -- which are reported (so the user knows why a
#: synth they own is missing) but cannot be hosted: only VST3 can.
EXTRA_SEARCH_PATHS: list[Path] = [] if sys.platform != "win32" else [
    _PF / "VSTPlugins", _PF / "Steinberg" / "VSTPlugins", _PF / "Common Files" / "Steinberg" / "VST2",
    _PF / "Common Files" / "VST2", _PF / "VST3",
    _PF86 / "VSTPlugins", _PF86 / "Steinberg" / "VSTPlugins", _PF86 / "Common Files" / "VST2",
    _PF / "Native Instruments" / "VSTPlugins 64 bit", _PF / "Cakewalk" / "VstPlugins",
    _PF / "Image-Line" / "Shared" / "VST", _PF / "Image-Line" / "FL Studio 21" / "Plugins" / "VST",
    _PF / "Image-Line" / "FL Studio 2024" / "Plugins" / "VST",
    _PF / "PreSonus" / "Studio One 6" / "VST3", _PF / "Ableton" / "VST3",
    Path(os.environ.get("APPDATA", "")) / "VST3",
    Path(os.environ.get("USERPROFILE", "")) / "Documents" / "VST3",
    Path(os.environ.get("USERPROFILE", "")) / "Documents" / "VST Plugins",
]

#: Loads that *failed*, by "path::plugin name". Only failures: see the module
#: docstring for why a working instance is never shared.
_CACHE: dict[str, tuple[None, str]] = {}


@dataclass(frozen=True)
class PluginInfo:
    path: str
    name: str
    vendor: str = ""

    @property
    def filename(self) -> str:
        return Path(self.path).name


def search_paths(extra: list[str] | None = None, deep: bool = False) -> list[Path]:
    """Folders to look in: the standard VST3 ones, ``extra`` (the user's own), and
    with ``deep`` the usual DAW / maker folders too."""
    base = list(DEFAULT_SEARCH_PATHS) + (list(EXTRA_SEARCH_PATHS) if deep else [])
    paths: list[Path] = []
    for p in base:
        try:
            if p and str(p) not in ("", ".") and p.exists() and p not in paths:
                paths.append(p)
        except OSError:
            continue
    for e in extra or []:
        p = Path(e)
        if p.exists() and p not in paths:
            paths.append(p)
    return paths


def scan(extra: list[str] | None = None, deep: bool = False,
         files: list[str] | None = None) -> list[PluginInfo]:
    """Find installed VST3s. Fast -- it does not instantiate anything.

    ``files`` are plug-ins the user linked by hand (a .vst3 anywhere on disk).
    """
    found: dict[str, PluginInfo] = {}
    for root in search_paths(extra, deep):
        try:
            for entry in root.rglob("*.vst3"):
                key = str(entry).lower()
                if key not in found and not any(str(entry).lower().startswith(k + os.sep) for k in found):
                    found[key] = PluginInfo(str(entry), entry.stem)
        except OSError:
            continue
    for f in files or []:
        entry = Path(f)
        if entry.suffix.lower() == ".vst3" and entry.exists():
            found.setdefault(str(entry).lower(), PluginInfo(str(entry), entry.stem))
    return sorted(found.values(), key=lambda p: p.name.lower())


def scan_vst2(extra: list[str] | None = None) -> list[str]:
    """VST2 plug-ins (.dll) in the usual folders: listed so the user knows they were
    seen, but they cannot be hosted (pedalboard and this build host VST3 only)."""
    out: list[str] = []
    for root in search_paths(extra, deep=True):
        if root in DEFAULT_SEARCH_PATHS:
            continue
        try:
            for entry in root.rglob("*.dll"):
                out.append(str(entry))
                if len(out) >= 2000:
                    return out
        except OSError:
            continue
    return out


#: path -> True (instrument) / False (effect), learned by loading once.
_KIND: dict[str, bool] = {}


def is_instrument(path: str) -> bool | None:
    """Does this plug-in make sound from notes? Loads it once (cached); None if it
    would not load."""
    if path in _KIND:
        return _KIND[path]
    plugin, _err = load_vst3(path)
    if plugin is None:
        return None
    kind = bool(getattr(plugin, "is_instrument", False))
    _KIND[path] = kind
    try:
        from .plugin_library import remember

        remember(path, plugin)                # its VST3 subcategories, for sorting by type
    except Exception:  # noqa: BLE001 - sorting falls back to names
        pass
    return kind


def link(path: str) -> PluginInfo:
    """A plug-in the user picked by hand: checked to exist and be a VST3."""
    p = Path(path)
    if p.suffix.lower() != ".vst3":
        raise ValueError(f"{p.name} is not a VST3 plug-in (.vst3); only VST3 can be used")
    if not p.exists():
        raise ValueError(f"{p} does not exist")
    return PluginInfo(str(p), p.stem)


def plugin_names(path: str) -> list[str]:
    """Some .vst3 bundles contain several plugins."""
    try:
        return list(pb.VST3Plugin.get_plugin_names_for_file(path))
    except Exception:  # noqa: BLE001
        return []


#: One VST3 load at a time, in the whole process. A plug-in's loader starts its own
#: message machinery (JUCE's, inside pedalboard); two at once -- a render thread
#: loading LABS while another thread or the GUI loads or shows one -- crashed with an
#: access violation. Re-entrant: a load may happen inside a held section.
VST3_LOCK = threading.RLock()


class _PluginThread:
    """One long-lived thread that every VST3 is loaded (and played offline) on.

    A plug-in's loader sets up message machinery bound to the thread that loads it
    (JUCE's, inside pedalboard; LABS makes hidden windows). Loaded on a render thread
    that then ended, that machinery outlived its thread and the next Qt event pump
    crashed with an access violation. This thread never ends, so it never does.
    """

    def __init__(self) -> None:
        import queue

        self._jobs: "queue.Queue" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()

    def _loop(self) -> None:
        while True:
            fn, box, done = self._jobs.get()
            try:
                box.append((True, fn()))
            except BaseException as exc:  # noqa: BLE001 - handed back to the caller
                box.append((False, exc))
            done.set()

    def run(self, fn):
        """Run ``fn()`` on the plug-in thread and return its result (or raise)."""
        if self._thread is not None and threading.current_thread() is self._thread:
            return fn()
        with self._start_lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="acapella-plugins", daemon=True)
                self._thread.start()
        box: list = []
        done = threading.Event()
        self._jobs.put((fn, box, done))
        done.wait()
        ok, value = box[0]
        if ok:
            return value
        raise value


PLUGIN_THREAD = _PluginThread()


#: JUCE's own text form of a memory block ("<byte count>.<6-bit chars>"), which the
#: audio server wrote plug-in states in until December 2026. Songs saved then hold it.
_JUCE_CHARS = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"


def _is_juce_text(text: str) -> bool:
    head, dot, _rest = text.partition(".")
    return bool(dot) and head.isdigit()


def state_bytes(text: str) -> bytes:
    """A saved plug-in state (base64, or JUCE's older text form) as its bytes."""
    import base64

    text = (text or "").strip()
    if not text:
        return b""
    if text.startswith(PACKED_PREFIX):
        return _unpack(text)
    if not _is_juce_text(text):
        return base64.b64decode(text)
    head, _dot, rest = text.partition(".")
    size = int(head)
    out = bytearray()
    acc = bits = 0
    for ch in rest:
        k = _JUCE_CHARS.find(ch)
        if k < 0:
            continue
        acc |= k << bits                     # JUCE packs the 6-bit groups least significant first
        bits += 6
        while bits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            bits -= 8
    if bits and len(out) < size:
        out.append(acc & 0xFF)
    out = out[:size]
    out.extend(b"\0" * (size - len(out)))
    return bytes(out)


def plain_state(text: str) -> str:
    """A saved plug-in state as plain base64, whichever form it was saved in."""
    import base64

    text = (text or "").strip()
    if not text or not (_is_juce_text(text) or text.startswith(PACKED_PREFIX)):
        return text
    try:
        return base64.b64encode(state_bytes(text)).decode("ascii")
    except Exception:          # a damaged state is the plug-in's default, not a lost song
        return text


def _juce_text(data: bytes) -> str:
    """``data`` in JUCE's text form: the inverse of :func:`state_bytes` for it."""
    out = [str(len(data)), "."]
    acc = bits = 0
    for byte in data:
        acc |= byte << bits
        bits += 8
        while bits >= 6:
            out.append(_JUCE_CHARS[acc & 63])
            acc >>= 6
            bits -= 6
    if bits:
        out.append(_JUCE_CHARS[acc & 63])
    return "".join(out)


#: A plug-in state as the song file stores it: compressed, see :func:`pack_state`.
PACKED_PREFIX = "xz1:"
#: States shorter than this are stored as they are.
PACK_MIN_CHARS = 4096
_JUCE_BLOCK = re.compile(rb"<(\w+)>(\d+\.[" + re.escape(_JUCE_CHARS.encode()) + rb"]*)</\1>")


def _segments(raw: bytes) -> bytes:
    """``raw`` with every JUCE text block inside it decoded to its bytes, as
    (kind, length, data) records: kind 0 is kept as it is, kind 1 is a block.

    A VST3 state is an XML wrapper around JUCE's 6-bit text form of the
    plug-in's own bytes, which no compressor can see through: Surge XT's
    780 KB state packs to 135 KB as it is, and to 40 KB once decoded.
    """
    import struct

    out = bytearray()
    at = 0

    def put(kind: int, data: bytes) -> None:
        out.extend(struct.pack("<BI", kind, len(data)))
        out.extend(data)

    for match in _JUCE_BLOCK.finditer(raw):
        text = match.group(2).decode("ascii")
        data = state_bytes(text)
        if _juce_text(data) != text:
            continue                      # not exactly reproducible: keep it as text
        start, end = match.span(2)
        put(0, raw[at:start])
        put(1, data)
        at = end
    put(0, raw[at:])
    return bytes(out)


def _join(packed: bytes) -> bytes:
    import struct

    out = bytearray()
    at = 0
    while at < len(packed):
        kind, size = struct.unpack_from("<BI", packed, at)
        at += 5
        data = packed[at:at + size]
        at += size
        out.extend(_juce_text(data).encode("ascii") if kind == 1 else data)
    return bytes(out)


_packed: dict[str, str] = {}


def pack_state(text: str) -> str:
    """A plain base64 plug-in state as the song file stores it: compressed when
    that is worth it and gives back exactly the same state, else unchanged.
    Remembered, since autosave writes the same states again and again."""
    if not text or len(text) < PACK_MIN_CHARS or text.startswith(PACKED_PREFIX):
        return text
    out = _packed.get(text)
    if out is None:
        out = _pack(text)
        if len(_packed) >= 32:
            _packed.pop(next(iter(_packed)))
        _packed[text] = out
    return out


def _pack(text: str) -> str:
    import base64
    import lzma

    try:
        raw = base64.b64decode(text, validate=True)
        packed = lzma.compress(_segments(raw), preset=6)
        out = PACKED_PREFIX + base64.b64encode(packed).decode("ascii")
        if len(out) >= len(text) or _unpack(out) != raw:
            return text
        return out
    except (ValueError, lzma.LZMAError):
        return text


def _unpack(text: str) -> bytes:
    import base64
    import lzma

    return _join(lzma.decompress(base64.b64decode(text[len(PACKED_PREFIX):])))


def pack_states(data):
    """Every ``plugin_state`` in a song's JSON form packed (see :func:`pack_state`)."""
    if isinstance(data, dict):
        return {k: pack_state(v) if k == "plugin_state" and isinstance(v, str) else pack_states(v)
                for k, v in data.items()}
    if isinstance(data, list):
        return [pack_states(v) for v in data]
    return data


def plain_states(project) -> bool:
    """Every plug-in state in a song as plain base64 (a song saved while the server
    wrote JUCE's text form). True if any changed."""
    changed = False

    def fix(obj) -> None:
        nonlocal changed
        state = getattr(obj, "plugin_state", "") or ""
        if state and (_is_juce_text(state) or state.startswith(PACKED_PREFIX)):
            obj.plugin_state = plain_state(state)
            changed = True

    chains = []
    for track in getattr(project, "tracks", []) or []:
        if getattr(track, "instrument", None) is not None:
            fix(track.instrument)
        chains.append(getattr(track, "fx", None))
    for bus in getattr(project, "buses", []) or []:
        chains.append(getattr(bus, "fx", None))
    chains.append(getattr(getattr(project, "master", None), "fx", None))
    for chain in chains:
        for slot in getattr(chain, "slots", []) or []:
            fix(slot)
    return changed


def set_raw_state(plugin, data: bytes) -> None:
    """``plugin.raw_state = data`` without pedalboard's attribute hook.

    pedalboard checks every attribute set against the plug-in's parameter names and,
    the first time, builds a Python object for every parameter -- each formatting its
    value as text. For LABS (2,129 parameters) that took longer than a test's whole
    timeout, so restoring a sound froze the plug-in thread. The property is set
    through its own descriptor instead."""
    for klass in type(plugin).__mro__:
        descriptor = klass.__dict__.get("raw_state")
        if descriptor is not None and hasattr(descriptor, "__set__"):
            descriptor.__set__(plugin, data)
            return
    plugin.raw_state = data


def on_plugin_thread(fn):
    """``fn()`` on the one plug-in thread (see _PluginThread)."""
    return PLUGIN_THREAD.run(fn)


def load_vst3(path: str, plugin_name: str | None = None) -> tuple[pb.VST3Plugin | None, str]:
    """A *fresh* instance of a plugin, or (None, why not).

    Every caller gets its own object, because every caller goes on to write
    settings onto it. Failures are remembered so a broken or missing plugin is
    not retried on every render. Serialised process-wide (VST3_LOCK).
    """
    if not path:
        return None, "no plugin path"

    def load():
        with VST3_LOCK:
            return _load_vst3(path, plugin_name)
    return on_plugin_thread(load)


def _load_vst3(path: str, plugin_name: str | None) -> tuple[pb.VST3Plugin | None, str]:
    key = f"{path}::{plugin_name or ''}"
    failed = _CACHE.get(key)
    if failed is not None:
        return failed
    last: Exception | None = None
    for candidate in [path, *_inner_binaries(path)]:
        try:
            plugin = (
                pb.VST3Plugin(candidate, plugin_name=plugin_name)
                if plugin_name
                else pb.VST3Plugin(candidate)
            )
            return plugin, ""
        except Exception as exc:  # noqa: BLE001 - reported in the FX rack
            last = exc
    _CACHE[key] = (None, f"{Path(path).name}: {last}")
    return _CACHE[key]


def _inner_binaries(path: str) -> list[str]:
    """The binary inside a .vst3 bundle folder.

    pedalboard's (older) JUCE cannot scan many current bundles from the bundle
    folder -- Surge XT, Dexed 1.1, Decent Sampler: "unsupported plugin format or
    scan failure" -- but loads them from the module inside, which is what the
    VST3 spec's own loader opens. Only tried when the bundle path fails.
    """
    bundle = Path(path)
    if not bundle.is_dir():
        return []
    arch = "x86_64-win" if sys.platform == "win32" else ("x86_64-linux" if sys.platform.startswith("linux") else "")
    inner = bundle / "Contents" / arch / bundle.name if arch else None
    return [str(inner)] if inner is not None and inner.is_file() else []


def forget(path: str) -> None:
    """Clear a remembered failure so a rescan can pick up a reinstalled plugin."""
    for key in [k for k in _CACHE if k.startswith(f"{path}::")]:
        _CACHE.pop(key, None)


def parameters(plugin: pb.VST3Plugin) -> dict[str, object]:
    """Readable parameter map for the FX rack UI."""
    out: dict[str, object] = {}
    try:
        for name, param in plugin.parameters.items():
            out[name] = getattr(param, "value", None)
    except Exception:  # noqa: BLE001
        pass
    return out


def test_instrument(path: str, state_b64: str = "", seconds: float = 1.5,
                    sample_rate: int = 48000) -> tuple[str, str]:
    """Play a chord through an instrument plug-in, offline. ("ok" | "silent" | "failed", why).

    "silent" is common and not a fault: sample players (LABS, Decent Sampler, Kontakt
    Player) start with no sound loaded until a patch is chosen in their own window.
    """

    import numpy as np

    plugin, error = load_vst3(path)
    if plugin is None:
        return "failed", error or "it would not load"
    if not getattr(plugin, "is_instrument", False):
        return "failed", f"{Path(path).stem} is an effect, not an instrument: add it in the Effects tab instead"
    if state_b64:
        try:
            set_raw_state(plugin, state_bytes(state_b64))
        except Exception:  # noqa: BLE001 - its default sound, then
            pass
    try:
        from mido import Message
        msgs = [Message("note_on", note=n, velocity=100, time=0.05) for n in (60, 64, 67)]
        msgs += [Message("note_off", note=n, velocity=0, time=seconds - 0.4) for n in (60, 64, 67)]
        audio = plugin(msgs, duration=seconds, sample_rate=sample_rate, num_channels=2, reset=False)
    except Exception as exc:  # noqa: BLE001
        return "failed", f"{Path(path).stem} crashed while playing a test chord: {exc}"
    peak = float(np.max(np.abs(audio))) if audio is not None and np.size(audio) else 0.0
    if peak < 1e-4:
        return "silent", (f"{Path(path).stem} loaded but made no sound with a test chord. Most sample "
                          "instruments start empty: press ⚙ Plugin ▸ (or Open plugin window) and pick a patch or library, then OK.")
    return "ok", f"{Path(path).stem} plays (test chord peak {20 * np.log10(peak):.0f} dBFS)."
