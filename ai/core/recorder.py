"""Microphone recording for voice profiles. Works with any Windows input: Blue Yeti (USB class audio),
Focusrite Scarlett/Clarett/Vocaster (Focusrite USB driver), built-in mics, etc.

- Uses WASAPI (Windows' high-quality path) at the device's own sample rate; falls back to MME.
- Multi-input interfaces (Focusrite): pick 'Auto' to keep the input that actually has your voice,
  or choose Input 1 / Input 2 explicitly. A mono mic on input 1 is NOT averaged with a silent input 2.
"""
from __future__ import annotations

import re

import numpy as np

PREFERRED = re.compile(r"yeti|focusrite|scarlett|clarett|vocaster|snowball", re.I)
UNWANTED = re.compile(r"stereo mix|steam streaming|sonic studio|virtual|wave speaker|sound mapper|primary sound", re.I)
PROCESSED = re.compile(r"nvidia broadcast|rtx.?audio|rtx voice|krisp", re.I)


def device_key(index: int) -> str:
    """A name that survives re-scans: PortAudio renumbers devices every time it is re-initialised (and
    whenever a device appears or goes away), so a remembered *index* can end up pointing at a different
    device -- that is how the Yeti's Record button ended up opening a WDM-KS driver and failing."""
    import sounddevice as sd

    d = sd.query_devices(index)
    return f"{sd.query_hostapis(d['hostapi'])['name']}|{d['name']}"


def resolve(device) -> int:
    """Current index for a device key (or a plain index, for old callers)."""
    import sounddevice as sd

    if isinstance(device, int) or (isinstance(device, str) and device.isdigit()):
        return int(device)
    api, _, name = str(device).partition("|")
    apis = sd.query_hostapis()
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and d["name"] == name and apis[d["hostapi"]]["name"] == api:
            return i
    for i, d in enumerate(sd.query_devices()):  # same mic through another driver
        if d["max_input_channels"] > 0 and d["name"][:28] == name[:28]:
            return i
    raise RuntimeError(f"{name} is not connected any more. Plug it in and click ⟳.")


def list_inputs() -> list[tuple[str, str]]:
    """[(label, device_key)], best devices first."""
    import sounddevice as sd

    try:
        sd._terminate()
        sd._initialize()  # re-scan so a mic plugged in after launch shows up
    except Exception:
        pass
    apis = sd.query_hostapis()
    devs = sd.query_devices()
    by_api: dict[str, list[tuple[int, dict]]] = {}
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0:
            by_api.setdefault(apis[d["hostapi"]]["name"], []).append((i, d))
    chosen = by_api.get("Windows WASAPI") or by_api.get("MME") or next(iter(by_api.values()), [])
    # WASAPI sometimes hides a device that MME shows (e.g. disabled exclusive mode) - add missing ones
    names = {d["name"][:28].lower() for _, d in chosen}
    for i, d in by_api.get("MME", []):
        if d["name"][:28].lower() not in names and not UNWANTED.search(d["name"]):
            chosen.append((i, d))
    out = []
    for i, d in chosen:
        name = d["name"]
        tag = ""
        if PREFERRED.search(name):
            tag = "  ★"
        elif PROCESSED.search(name):
            tag = "  (noise-processed: not recommended for singing)"
        rank = 0 if PREFERRED.search(name) else 2 if (UNWANTED.search(name) or PROCESSED.search(name)) else 1
        label = f"{name} [{d['max_input_channels']} in, {int(d['default_samplerate'] / 1000)}k]{tag}"
        out.append((rank, label, f"{apis[d['hostapi']]['name']}|{name}"))
    out.sort(key=lambda r: (r[0], r[1]))
    return [(label, key) for _, label, key in out]


def record(device, seconds: float, channel: str = "Auto") -> tuple[np.ndarray, int, dict]:
    """Record `seconds` from `device` (a key from list_inputs). Returns (mono float32, sample_rate, report)."""
    import sounddevice as sd

    # Re-initialise PortAudio on *this* thread. WASAPI is set up per thread (COM): the web app scans the
    # mics on one worker thread and records on another, and a stream opened against a PortAudio that was
    # initialised on a different, finished thread fails to start ("Unanticipated host error").
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass
    device = resolve(device)
    info = sd.query_devices(device)
    sr = int(info["default_samplerate"])
    ch = max(1, min(2, int(info["max_input_channels"])))
    if channel in ("Input 2",) and ch < 2:
        channel = "Input 1"
    try:
        data = sd.rec(int(seconds * sr), samplerate=sr, channels=ch, dtype="float32", device=device)
        sd.wait()
    except Exception:
        # some drivers refuse their advertised rate in shared mode; 48k/44.1k are safe for Yeti and Focusrite
        for alt in (48000, 44100):
            try:
                sr = alt
                data = sd.rec(int(seconds * sr), samplerate=sr, channels=ch, dtype="float32", device=device)
                sd.wait()
                break
            except Exception:
                continue
        else:
            raise
    mono, report = pick_channel(data, channel)
    report["device"] = info["name"]
    report["sample_rate"] = sr
    return mono, sr, report


def pick_channel(data: np.ndarray, channel: str = "Auto") -> tuple[np.ndarray, dict]:
    """Choose the useful channel(s) of a recording and report its level."""
    if data.ndim == 1:
        data = data[:, None]
    rms = np.sqrt(np.mean(np.square(data), axis=0)) + 1e-12
    if data.shape[1] == 1:
        mono, used = data[:, 0], "mono"
    elif channel == "Input 1":
        mono, used = data[:, 0], "input 1"
    elif channel == "Input 2":
        mono, used = data[:, 1], "input 2"
    else:
        # Auto: if one input is >9 dB quieter, it is unused (e.g. Focusrite mic on input 1 only) -> drop it.
        ratio_db = 20 * np.log10(rms.max() / rms.min())
        if ratio_db > 9:
            k = int(np.argmax(rms))
            mono, used = data[:, k], f"input {k + 1} (other input was silent)"
        else:
            mono, used = data.mean(axis=1), "both inputs (stereo mic, e.g. Yeti)"
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    level_db = float(20 * np.log10(np.sqrt(np.mean(mono ** 2)) + 1e-12))
    warn = ""
    if peak >= 0.99:
        warn = "Clipping! Turn the gain down (Yeti: gain knob on the back; Focusrite: input gain knob) and record again."
    elif peak < 0.05:
        warn = "Very quiet. Turn the gain up or sing closer to the mic (about a hand's width away)."
    return mono.astype(np.float32), {"channel_used": used, "peak": round(peak, 3), "level_db": round(level_db, 1),
                                     "warning": warn}


def check_file(path: str) -> dict:
    """Level/channel report for an uploaded or browser-recorded file (same Auto channel logic)."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    _, rep = pick_channel(data, "Auto")
    rep["sample_rate"] = sr
    return rep
