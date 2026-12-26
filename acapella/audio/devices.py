"""Audio device discovery and stream configuration.

Host API preference, best first:

1. **ASIO** -- only present if the bundled PortAudio was built with the ASIO
   SDK. It usually is not (licensing), so this is opportunistic.
2. **WASAPI exclusive** -- the practical low-latency path on Windows 10/11.
   On the Focusrite Scarlett this reports ~3 ms and takes exclusive ownership
   of the device, bypassing the system mixer.
3. **WDM-KS** -- kernel streaming; low latency but fussier.
4. DirectSound / MME -- last resort, far too slow to sing over.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import sounddevice as sd

HOST_API_RANK = {
    "ASIO": 0,
    "Windows WASAPI": 1,
    "Windows WDM-KS": 2,
    "Windows DirectSound": 3,
    "MME": 4,
    "Core Audio": 0,         # macOS: the only one, and low-latency
    "JACK Audio Connection Kit": 0,
    "ALSA": 1,
}

#: Substrings that identify the user's interface, best match first.
PREFERRED_DEVICE_HINTS = ("focusrite", "scarlett", "clarett", "vocaster", "yeti", "blue snowball")

#: Software devices that look like soundcards but are not the microphone: motherboard
#: "virtual mixers", noise-removal filters (which smear singing), streaming and routing
#: drivers, and Windows' catch-all mappers. Never chosen automatically while anything
#: real is plugged in -- with the Focusrite unplugged the app used to pick
#: "Sonic Studio Virtual Mixer" ahead of a Blue Yeti.
VIRTUAL_DEVICE_HINTS = (
    "virtual", "sonic studio", "rtx", "nvidia broadcast", "steam streaming", "vb-audio",
    "voicemeeter", "cable input", "cable output", "sound mapper", "primary sound",
    "stereo mix", "what u hear", "wave out mix",
)


def hardware_rank(name: str) -> int:
    """0 for the first preferred interface, 1 for the next...; len(hints) for anything else."""
    low = name.lower()
    for i, hint in enumerate(PREFERRED_DEVICE_HINTS):
        if hint in low:
            return i
    return len(PREFERRED_DEVICE_HINTS)


def is_virtual(name: str) -> bool:
    low = name.lower()
    return any(h in low for h in VIRTUAL_DEVICE_HINTS)


def same_box(a: str, b: str) -> bool:
    """Whether two endpoints belong to one piece of hardware: Windows names them
    'Microphone (Yeti Stereo Microphone)' and 'Speakers (Yeti Stereo Microphone)'."""
    def core(n: str) -> str:
        n = n.lower()
        return n[n.find("(") + 1:n.rfind(")")] if "(" in n and ")" in n else n
    return core(a) == core(b) or hardware_rank(a) == hardware_rank(b) < len(PREFERRED_DEVICE_HINTS)


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    host_api: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float
    low_input_latency: float
    low_output_latency: float

    @property
    def rank(self) -> int:
        return HOST_API_RANK.get(self.host_api, 9)

    @property
    def is_preferred_hardware(self) -> bool:
        low = self.name.lower()
        return any(h in low for h in PREFERRED_DEVICE_HINTS)

    @property
    def supports_exclusive(self) -> bool:
        return self.host_api == "Windows WASAPI"

    @property
    def is_asio(self) -> bool:
        return self.host_api == "ASIO"

    def label(self, direction: str = "") -> str:
        chans = self.max_input_channels if direction == "in" else self.max_output_channels
        return f"{self.name}  [{self.host_api}, {chans} ch]"


#: A single microphone, whatever its channel count: a USB microphone (a Yeti) or a headset reports a
#: stereo pair of itself, not two sockets.
_ONE_MIC = re.compile(r"\bmic\b|microphone|headset|webcam|camera|airpods|yeti|snowball|array", re.I)
#: Boxes with separate sockets, which Windows may still call "Microphone (Scarlett 2i2 USB)".
_INTERFACE = re.compile(
    r"focusrite|scarlett|clarett|vocaster|interface|\d+i\d+o?\b|audient|\bevo ?\d|\bid\d+\b|motu|"
    r"\brme\b|babyface|fireface|apollo|volt ?\d|presonus|audiobox|studio ?\d+c?\b|u-?phoria|umc ?\d|behringer|"
    r"steinberg|\bur\d|m-audio|m-track|komplete|ssl ?2|minifuse|zoom|tascam|roland|rubix|mixer|"
    r"\bline\b|analogue|analog\b", re.I)


def separate_inputs(device: DeviceInfo | None) -> int:
    """How many inputs of ``device`` are worth choosing between: 1 for a microphone, else its channels."""
    if device is None:
        return 1
    count = max(1, int(device.max_input_channels))
    if count > 2 or device.is_asio or _INTERFACE.search(device.name):
        return count
    return 1 if _ONE_MIC.search(device.name) else count


def _host_api_name(index: int) -> str:
    try:
        return sd.query_hostapis(index)["name"]
    except Exception:  # noqa: BLE001 - PortAudio can report odd indices
        return "?"


def list_devices(refresh: bool = False) -> list[DeviceInfo]:
    """All PortAudio devices, newest state if ``refresh``."""
    if refresh:
        sd._terminate()
        sd._initialize()
    out: list[DeviceInfo] = []
    for i, d in enumerate(sd.query_devices()):
        out.append(
            DeviceInfo(
                index=i,
                name=str(d["name"]).strip(),
                host_api=_host_api_name(d["hostapi"]),
                max_input_channels=int(d["max_input_channels"]),
                max_output_channels=int(d["max_output_channels"]),
                default_samplerate=float(d["default_samplerate"]),
                low_input_latency=float(d["default_low_input_latency"]),
                low_output_latency=float(d["default_low_output_latency"]),
            )
        )
    return out


def available_host_apis() -> list[str]:
    return [a["name"] for a in sd.query_hostapis()]


def asio_available() -> bool:
    return "ASIO" in available_host_apis()


def inputs(devices: list[DeviceInfo] | None = None) -> list[DeviceInfo]:
    return [d for d in (devices or list_devices()) if d.max_input_channels > 0]


def outputs(devices: list[DeviceInfo] | None = None) -> list[DeviceInfo]:
    return [d for d in (devices or list_devices()) if d.max_output_channels > 0]


def _score(d: DeviceInfo) -> tuple[int, int, int, float]:
    """Sort key: right hardware first (Focusrite before Yeti), virtual devices last,
    then host API quality, then latency."""
    return (
        hardware_rank(d.name),
        1 if is_virtual(d.name) else 0,
        d.rank,
        min(d.low_input_latency or 9.9, d.low_output_latency or 9.9),
    )


def best_pair(devices: list[DeviceInfo] | None = None) -> tuple[DeviceInfo | None, DeviceInfo | None]:
    """Pick the best input/output pair, keeping both on the same host API.

    PortAudio can only run a duplex stream when both ends share a host API, so
    the output is chosen from the winner's API even if another API scores
    better in isolation.
    """
    devs = devices or list_devices()
    ins = sorted(inputs(devs), key=_score)
    if not ins:
        return None, next(iter(sorted(outputs(devs), key=_score)), None)

    for candidate in ins:
        outs = [o for o in outputs(devs) if o.host_api == candidate.host_api]
        if not outs:
            continue
        # Monitor through the same box when it has an output (the Yeti's headphone
        # jack, the Focusrite's outs); otherwise the best real output on this API.
        box = [o for o in outs if same_box(o.name, candidate.name)]
        real = [o for o in outs if not is_virtual(o.name)]
        chosen = sorted(box or real or outs, key=_score)[0]
        return candidate, chosen
    return ins[0], None


@dataclass(frozen=True)
class Candidate:
    """One way of talking to the interface, for benchmarking."""

    label: str
    input_device: DeviceInfo | None
    output_device: DeviceInfo | None
    exclusive: bool

    @property
    def block_size(self) -> int:
        """0 lets an ASIO driver use its own size, which is the only one it takes."""
        return 0 if (self.output_device and self.output_device.is_asio) else 256

    @property
    def latency_is_trustworthy(self) -> bool:
        """Whether this backend's reported latency can be believed.

        The ASIO specification requires a driver to report its true input and
        output latency, so ASIO's number is a real measurement. PortAudio's
        figure for the Windows APIs is an estimate, and in shared mode it omits
        the system mixer's own buffering entirely -- which is why shared mode
        can claim a latency far below what a loopback test actually shows.
        """
        return bool(self.output_device and self.output_device.is_asio)


def candidates(devices: list[DeviceInfo] | None = None) -> list[Candidate]:
    """Every backend worth trying for the user's interface, best guess first.

    The same box appears once per host API, and which of them is actually
    fastest is a question about the driver, not something to assume -- so this
    enumerates them and lets the caller measure.
    """
    devs = devices or list_devices()
    preferred = [d for d in devs if d.is_preferred_hardware]
    if preferred:
        # The best interface plugged in, and only it: a Focusrite and a Yeti both
        # connected must not be benchmarked as one Yeti-in/Focusrite-out pair.
        top = min(hardware_rank(d.name) for d in preferred)
        hardware = [d for d in preferred if hardware_rank(d.name) == top]
    else:
        hardware = [d for d in devs if not is_virtual(d.name)] or devs
    out: list[Candidate] = []

    for api in sorted({d.host_api for d in hardware}, key=lambda a: HOST_API_RANK.get(a, 9)):
        ins = [d for d in hardware if d.host_api == api and d.max_input_channels > 0]
        outs = [d for d in hardware if d.host_api == api and d.max_output_channels > 0]
        if not ins or not outs:
            continue
        inp = sorted(ins, key=_score)[0]
        outp = sorted([o for o in outs if same_box(o.name, inp.name)] or outs, key=_score)[0]
        if api == "Windows WASAPI":
            out.append(Candidate(f"{api} (exclusive)", inp, outp, True))
            out.append(Candidate(f"{api} (shared)", inp, outp, False))
        else:
            out.append(Candidate(api, inp, outp, False))
    return out


def find_by_name(name: str, direction: str, devices: list[DeviceInfo] | None = None) -> DeviceInfo | None:
    """Resolve a saved device name back to a live device.

    Indices move between sessions, and the same interface appears once per host
    API under the *same* name -- so a bare name matches several devices and the
    best host API has to win. A saved full label (which carries the host API)
    pins an explicit choice exactly.
    """
    if not name:
        return None
    pool = inputs(devices) if direction == "in" else outputs(devices)

    labelled = [d for d in pool if d.label(direction) == name]
    if labelled:
        return labelled[0]

    # A saved label whose channel count has since changed still identifies the
    # host API, so honour that before falling back to name alone.
    if "[" in name:
        bare, _, rest = name.partition("[")
        host = rest.split(",")[0].strip().rstrip("]")
        pinned = [
            d for d in pool
            if d.name == bare.strip() and d.host_api == host
        ]
        if pinned:
            return pinned[0]
        name = bare.strip()

    exact = [d for d in pool if d.name == name]
    if exact:
        return sorted(exact, key=_score)[0]

    low = name.lower()
    partial = [d for d in pool if low in d.name.lower() or d.name.lower() in low]
    return sorted(partial, key=_score)[0] if partial else None


def extra_settings(device: DeviceInfo | None, exclusive: bool):
    """Host-API specific stream settings, or ``None`` when there are none."""
    if device is None or not exclusive or device.host_api != "Windows WASAPI":
        return None
    try:
        return sd.WasapiSettings(exclusive=True)
    except Exception:  # noqa: BLE001 - older PortAudio builds
        return None


def probe(
    input_device: DeviceInfo | None,
    output_device: DeviceInfo | None,
    samplerate: int,
    block_size: int,
    exclusive: bool = True,
    in_channels: int = 1,
    out_channels: int = 2,
) -> str:
    """Try to open the stream. Returns "" on success, or the error message."""
    try:
        kwargs = dict(samplerate=samplerate, blocksize=block_size, dtype="float32")
        if input_device and output_device:
            stream = sd.Stream(
                device=(input_device.index, output_device.index),
                channels=(min(in_channels, input_device.max_input_channels),
                          min(out_channels, output_device.max_output_channels)),
                extra_settings=(
                    extra_settings(input_device, exclusive),
                    extra_settings(output_device, exclusive),
                ),
                **kwargs,
            )
        elif output_device:
            stream = sd.OutputStream(
                device=output_device.index,
                channels=min(out_channels, output_device.max_output_channels),
                extra_settings=extra_settings(output_device, exclusive),
                **kwargs,
            )
        else:
            return "no output device"
        stream.close()
        return ""
    except Exception as exc:  # noqa: BLE001 - surfaced to the user verbatim
        return str(exc)


#: Rates worth offering, best first for vocal work.
STANDARD_RATES = (48000, 44100, 96000, 88200, 192000, 176400)


def supported_rates(
    input_device: DeviceInfo | None,
    output_device: DeviceInfo | None,
    exclusive: bool = True,
    in_channels: int = 1,
) -> list[int]:
    """Probe which of :data:`STANDARD_RATES` the pair will actually open."""
    ok = []
    for rate in STANDARD_RATES:
        if not probe(input_device, output_device, rate, 256, exclusive, in_channels):
            ok.append(rate)
    return ok


@dataclass(frozen=True)
class Negotiation:
    """The configuration that actually opened, and why it isn't the ideal one."""

    input_device: DeviceInfo | None
    output_device: DeviceInfo | None
    sample_rate: int
    block_size: int
    exclusive: bool
    warning: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def negotiate(
    input_device: DeviceInfo | None,
    output_device: DeviceInfo | None,
    preferred_rate: int = 48000,
    block_size: int = 256,
    exclusive: bool = True,
    in_channels: int = 1,
) -> Negotiation:
    """Find a configuration these devices will accept, closest to what we want.

    Windows interfaces only offer the rate their own control panel is set to,
    so when 48 kHz is refused the app follows the hardware rather than failing.
    """
    asio = bool(output_device and output_device.is_asio)
    sizes = [0, block_size] if asio else [block_size, 256, 512, 1024]
    attempts: list[tuple[int, int, bool]] = []
    for excl in ([False] if asio else ([True, False] if exclusive else [False])):
        for size in sizes:
            attempts.append((preferred_rate, size, excl))

    for rate, size, excl in attempts:
        if not probe(input_device, output_device, rate, size, excl, in_channels):
            if size == block_size:
                warn = ""
            elif size == 0:
                warn = "the ASIO driver chooses the buffer size; set it in its control panel"
            else:
                warn = f"buffer raised to {size} frames"
            return Negotiation(input_device, output_device, rate, size, excl, warn)

    rates = supported_rates(input_device, output_device, exclusive, in_channels)
    if rates:
        rate = rates[0]
        for excl in ([False] if asio else ([True, False] if exclusive else [False])):
            for size in ([0, block_size] if asio else [block_size, 512, 1024]):
                if not probe(input_device, output_device, rate, size, excl, in_channels):
                    hw = output_device.name if output_device else "the interface"
                    return Negotiation(
                        input_device, output_device, rate, size, excl,
                        warning=(
                            f"{hw} is running at {rate / 1000:g} kHz, so the project will "
                            f"too (it does not offer the rate you picked). For vocals, 48 kHz "
                            f"is plenty. To change the device's own rate, use its control "
                            f"software (e.g. Focusrite Control) or Windows Sound settings, "
                            f"then reopen this dialog."
                        ),
                    )

    reason = probe(input_device, output_device, preferred_rate, block_size, exclusive, in_channels)
    return Negotiation(
        input_device, output_device, preferred_rate, block_size, exclusive,
        error=reason or "the device refused every configuration that was tried",
    )


def describe_setup(inp: DeviceInfo | None, out: DeviceInfo | None, exclusive: bool) -> str:
    if out is not None and out.is_asio:
        # One ASIO driver serves both directions, so naming it twice is noise.
        return f"{out.name} (ASIO)"
    parts = []
    if inp:
        parts.append(f"in: {inp.name} ({inp.host_api})")
    if out:
        parts.append(f"out: {out.name} ({out.host_api})")
    if exclusive and out and out.supports_exclusive:
        parts.append("exclusive")
    return "  |  ".join(parts) if parts else "no audio device"
