"""ASIO support.

The PortAudio binary that ships with `sounddevice` already contains an ASIO
backend -- it is simply not loaded unless ``SD_ENABLE_ASIO`` is set in the
environment before `sounddevice` is imported. :mod:`acapella` sets it at import
time, so ASIO is available throughout the app.

`sounddevice`'s CFFI bindings do not declare PortAudio's ASIO-specific entry
points, so the few we need are reached with ctypes against the very same DLL.
Windows maps a DLL once per path, so both bindings share PortAudio's state.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path

HOST_API_NAME = "ASIO"

_lib: ctypes.CDLL | None = None
_load_error = ""


#: Set when :func:`enable` ran too late to have any effect.
enabled_too_late = False


def enable() -> None:
    """Ask `sounddevice` to load the ASIO-capable PortAudio build.

    Must run before `sounddevice` is imported anywhere -- the choice of DLL is
    made once, at import time. The ASIO build is a superset (it still provides
    WASAPI, WDM-KS, DirectSound and MME) so turning it on costs nothing when no
    ASIO driver is installed.
    """
    global enabled_too_late
    import sys

    already = "sounddevice" in sys.modules
    os.environ.setdefault("SD_ENABLE_ASIO", "1")
    if already:
        # Importing `acapella` after `sounddevice` silently loses ASIO, which
        # is a confusing way to fail. Record it so the app can say so.
        enabled_too_late = not available()


def _dll_path() -> Path | None:
    try:
        import _sounddevice_data
    except ImportError:
        return None
    import platform

    suffix = "arm64" if "arm" in platform.machine().lower() else platform.architecture()[0]
    candidate = (
        Path(next(iter(_sounddevice_data.__path__)))
        / "portaudio-binaries"
        / f"libportaudio{suffix}-asio.dll"
    )
    return candidate if candidate.exists() else None


def _library() -> ctypes.CDLL | None:
    """The PortAudio DLL, loaded a second time for its ASIO entry points."""
    global _lib, _load_error
    if _lib is not None or _load_error:
        return _lib
    path = _dll_path()
    if path is None:
        _load_error = "the ASIO-capable PortAudio build is not installed"
        return None
    try:
        lib = ctypes.CDLL(str(path))
        lib.PaAsio_GetAvailableBufferSizes.argtypes = [ctypes.c_int] + [
            ctypes.POINTER(ctypes.c_long)
        ] * 4
        lib.PaAsio_GetAvailableBufferSizes.restype = ctypes.c_int
        lib.PaAsio_ShowControlPanel.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.PaAsio_ShowControlPanel.restype = ctypes.c_int
        _lib = lib
    except (OSError, AttributeError) as exc:
        _load_error = str(exc)
    return _lib


def available() -> bool:
    """True when PortAudio has an ASIO host API in this process."""
    try:
        import sounddevice as sd

        return any(a["name"] == HOST_API_NAME for a in sd.query_hostapis())
    except Exception:  # noqa: BLE001 - treated as "no ASIO"
        return False


@dataclass(frozen=True)
class BufferSizes:
    """What buffer sizes an ASIO driver will accept."""

    minimum: int
    maximum: int
    preferred: int
    granularity: int          # -1 means powers of two only

    def options(self, limit: int = 10) -> list[int]:
        """Sizes this driver actually accepts, smallest first.

        ASIO reports its sizes as an arithmetic sequence from ``minimum`` in
        steps of ``granularity`` (or powers of two when granularity is -1).
        Filtering a list of "usual" sizes against that is wrong -- this driver
        starts at 8 and steps by 16, so 64 and 128 are not on the sequence.
        """
        if self.granularity == -1:
            values, size = [], max(1, self.minimum)
            while size <= self.maximum:
                values.append(size)
                size *= 2
        elif self.granularity > 0:
            values = list(range(self.minimum, self.maximum + 1, self.granularity))
        else:
            values = [self.minimum, self.preferred, self.maximum]

        if len(values) > limit:
            # Spread the choices logarithmically -- the difference between 8 and
            # 24 frames matters, the difference between 900 and 916 does not.
            picks = {values[0], values[-1], self.preferred}
            for i in range(limit):
                frac = i / max(1, limit - 1)
                index = int(round((len(values) - 1) * (frac ** 2)))
                picks.add(values[index])
            values = sorted(v for v in picks if self.minimum <= v <= self.maximum)
        if self.preferred not in values:
            values = sorted(values + [self.preferred])
        return values

    def milliseconds(self, frames: int, sample_rate: int) -> float:
        return 1000.0 * frames / max(1, sample_rate)


def buffer_sizes(device_index: int) -> BufferSizes | None:
    """Query an ASIO device's supported buffer sizes, or ``None``."""
    lib = _library()
    if lib is None:
        return None
    values = [ctypes.c_long() for _ in range(4)]
    try:
        err = lib.PaAsio_GetAvailableBufferSizes(
            int(device_index), *[ctypes.byref(v) for v in values]
        )
    except OSError:
        return None
    if err != 0:
        return None
    return BufferSizes(*(int(v.value) for v in values))


def show_control_panel(device_index: int) -> str:
    """Open the driver's own settings window. Returns "" or an error message.

    Buffer size on an ASIO interface belongs to the driver, not to us -- the
    Focusrite panel is where it is set, exactly as in any other DAW.
    """
    lib = _library()
    if lib is None:
        return _load_error or "ASIO is not available"
    try:
        err = lib.PaAsio_ShowControlPanel(int(device_index), None)
    except OSError as exc:
        return str(exc)
    if err != 0:
        return (
            "the driver refused to open its control panel; close any other "
            "audio application using it and try again"
        )
    return ""


def describe(device_index: int, sample_rate: int) -> str:
    """One line about an ASIO device's buffering, for the settings dialog."""
    sizes = buffer_sizes(device_index)
    if sizes is None:
        return ""
    ms = sizes.milliseconds(sizes.preferred, sample_rate)
    return (
        f"driver buffer {sizes.preferred} frames ({ms:.1f} ms); "
        f"accepts {sizes.minimum}-{sizes.maximum}"
    )
