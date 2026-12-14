"""The decisions behind the guided audio setup, kept free of Qt so they can be tested.

Most people don't know what ASIO, WASAPI or a buffer is, so the wizard
(``acapella/ui/audio_setup.py``) doesn't ask about them. It asks which *box* they
sing into, and :func:`catalog` turns the raw device list into exactly that: one
entry per piece of hardware, each with its ways of being driven in order of
preference, the recommended one marked, and the ones to avoid explained in a line.

The rules, in order:

* an interface's **own ASIO driver** (Focusrite USB ASIO, ...) first: lowest delay,
  made for that box;
* **generic or wrapper ASIO drivers** (FL Studio ASIO, ASIO4ALL, Realtek ASIO,
  ...) are kept but warned against: they sit on top of Windows audio and add delay
  and fragility without the benefit of a real driver;
* a **USB microphone** like the Yeti has no ASIO driver of its own: **WASAPI**
  (Windows audio) is right for it -- exclusive when Windows allows it, shared
  otherwise.

:func:`explain` turns an "it didn't open" into plain words and the fix.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

#: ASIO drivers that are not a piece of hardware's own driver, and why to avoid them.
WRAPPER_ASIO = {
    "fl studio asio": "FL Studio's own driver: it routes through Windows audio and is "
                      "meant for FL Studio, so it adds delay here",
    "asio4all": "a generic wrapper over Windows audio: it can work, but a real driver "
                "(or plain Windows audio) is more reliable",
    "realtek asio": "the motherboard's generic driver, not your interface's: higher delay "
                    "and known to crackle",
    "generic low latency asio": "a generic wrapper over Windows audio, not a real driver",
    "asio2wasapi": "a wrapper over Windows audio, not a real driver",
    "flexasio": "a wrapper over Windows audio, not a real driver",
}

#: JUCE device types the server reports, in the words the wizard uses.
DRIVER_LABELS = {
    "ASIO": "ASIO (the interface's own driver)",
    "Windows Audio (Exclusive Mode)": "Windows audio, exclusive (low delay)",
    "Windows Audio (Low Latency Mode)": "Windows audio, shared low-latency",
    "Windows Audio": "Windows audio, shared (works alongside other apps)",
    "DirectSound": "DirectSound (old; last resort)",
}

#: Hardware we know: (substring, kind). "usb-mic" has no ASIO driver of its own.
KNOWN_HARDWARE = (
    ("yeti", "usb-mic"), ("snowball", "usb-mic"), ("at2020usb", "usb-mic"),
    ("rode nt-usb", "usb-mic"), ("hyperx quadcast", "usb-mic"), ("shure mv7", "usb-mic"),
    ("focusrite", "interface"), ("scarlett", "interface"), ("clarett", "interface"),
    ("vocaster", "interface"), ("motu", "interface"), ("presonus", "interface"),
    ("steinberg", "interface"), ("behringer", "interface"), ("audient", "interface"),
    ("universal audio", "interface"), ("ssl", "interface"), ("rme", "interface"),
)

#: Software endpoints that are not something to sing into or listen on.
SKIP_HINTS = ("stereo mix", "steam streaming", "nvidia broadcast", "sonic studio",
              "virtual", "vb-audio", "voicemeeter", "cable input", "cable output",
              "primary sound", "sound mapper", "what u hear")


@dataclass
class Option:
    """One way of driving a piece of hardware."""
    driver: str                 # JUCE device type, e.g. "ASIO", "Windows Audio"
    output: str                 # device name for that type
    input: str                  # "" when it has no input under this driver
    host_api: str               # the PortAudio host API the app's settings use
    exclusive: bool = False
    recommended: bool = False
    warning: str = ""           # one line: why not to use it

    @property
    def label(self) -> str:
        if self.driver == "ASIO" and self.warning:
            return "ASIO (a generic wrapper driver)"
        return DRIVER_LABELS.get(self.driver, self.driver)


@dataclass
class Hardware:
    name: str                   # what the user calls the box
    kind: str                   # "interface", "usb-mic", "builtin", "other"
    options: list[Option] = field(default_factory=list)

    @property
    def recommended(self) -> Option | None:
        return next((o for o in self.options if o.recommended), self.options[0] if self.options else None)

    @property
    def has_input(self) -> bool:
        return any(o.input for o in self.options)


def wrapper_reason(name: str) -> str:
    low = name.lower()
    return next((why for key, why in WRAPPER_ASIO.items() if key in low), "")


def hardware_key(name: str) -> str:
    """What box an endpoint belongs to: 'Speakers (Yeti Stereo Microphone)' and
    'Microphone (Yeti Stereo Microphone)' are both 'Yeti Stereo Microphone';
    'Focusrite USB ASIO' is 'Focusrite USB'."""
    n = name.strip()
    m = re.search(r"\(([^()]*)\)\s*$", n)
    if m:
        n = m.group(1)
    n = re.sub(r"\s+asio$", "", n, flags=re.I)
    n = re.sub(r"^\d+\s*-\s*", "", n)          # "2- Focusrite USB Audio"
    return n.strip()


def hardware_kind(name: str) -> str:
    low = name.lower()
    for hint, kind in KNOWN_HARDWARE:
        if hint in low:
            return kind
    if "realtek" in low or "high definition audio" in low or "speakers" == low:
        return "builtin"
    return "other"


def _same_box(a: str, b: str) -> bool:
    ka, kb = hardware_key(a).lower(), hardware_key(b).lower()
    if ka == kb:
        return True
    # "Focusrite USB" (ASIO) vs "Focusrite USB Audio" (WASAPI): same box.
    short, long_ = sorted((ka, kb), key=len)
    return len(short) >= 6 and long_.startswith(short)


def catalog(types: list[dict]) -> list[Hardware]:
    """Group the server's ``devices`` reply into hardware, with a recommendation each.

    ``types`` is ``[{"type": ..., "outputs": [...], "inputs": [...]}]``.
    """
    by_type = {t["type"]: t for t in types}
    boxes: list[Hardware] = []

    def box_for(name: str) -> Hardware:
        for b in boxes:
            if b.kind != "wrapper" and _same_box(b.name, name):
                return b
        b = Hardware(name=hardware_key(name), kind=hardware_kind(name))
        boxes.append(b)
        return b

    # ASIO: one entry per driver; the driver *is* the box (or a wrapper over one).
    asio = by_type.get("ASIO")
    if asio:
        for name in dict.fromkeys(asio.get("outputs", []) + asio.get("inputs", [])):
            why = wrapper_reason(name)
            box = box_for(name) if not why else Hardware(name=name, kind="wrapper")
            if why:
                boxes.append(box)
            box.options.append(Option(
                driver="ASIO", output=name if name in asio.get("outputs", []) else "",
                input=name if name in asio.get("inputs", []) else "", host_api="ASIO",
                exclusive=True, warning=f"Not recommended: {why}." if why else "",
            ))

    # Windows audio: pair each output with the input of the same box.
    for driver, excl in (("Windows Audio (Exclusive Mode)", True), ("Windows Audio", False)):
        t = by_type.get(driver)
        if not t:
            continue
        ins = list(t.get("inputs", []))
        seen = set()
        for out in t.get("outputs", []):
            if any(h in out.lower() for h in SKIP_HINTS):
                continue
            match = next((i for i in ins if _same_box(i, out)), "")
            seen.add(match)
            box_for(out).options.append(Option(
                driver=driver, output=out, input=match, host_api="Windows WASAPI", exclusive=excl))
        for i in ins:                                     # input-only boxes (a mic with no jack)
            if i in seen or any(h in i.lower() for h in SKIP_HINTS):
                continue
            box_for(i).options.append(Option(
                driver=driver, output="", input=i, host_api="Windows WASAPI", exclusive=excl))

    for box in boxes:
        _recommend(box)
    order = {"interface": 0, "usb-mic": 1, "other": 2, "builtin": 3, "wrapper": 4}
    boxes = [b for b in boxes if b.options]
    boxes.sort(key=lambda b: (order.get(b.kind, 2), not b.has_input, b.name.lower()))
    return boxes


def _recommend(box: Hardware) -> None:
    """Mark one option per box, best first in the list."""
    def score(o: Option) -> tuple:
        own_asio = o.driver == "ASIO" and not o.warning
        if box.kind == "usb-mic":
            # A USB mic has no ASIO of its own: Windows audio, exclusive first.
            rank = 0 if o.driver == "Windows Audio (Exclusive Mode)" else 1 if o.driver == "Windows Audio" else 3
        else:
            rank = 0 if own_asio else 1 if o.driver == "Windows Audio (Exclusive Mode)" else \
                2 if o.driver == "Windows Audio" else 4
        return (bool(o.warning), rank, not (o.input and o.output))
    box.options.sort(key=score)
    for o in box.options:
        o.recommended = False
    if box.options and not box.options[0].warning:
        box.options[0].recommended = True
    if box.kind == "usb-mic":
        for o in box.options:
            if o.driver == "ASIO" and not o.warning:
                o.warning = "A USB microphone has no ASIO driver of its own; Windows audio is better."


# ----------------------------------------------------------------------------
# Buffer size
# ----------------------------------------------------------------------------
BUFFER_CHOICES = (64, 128, 256, 512, 1024)
BUFFER_EXPLANATION = (
    "The buffer is how much sound the computer prepares at a time. "
    "Lower = less delay between singing and hearing yourself; "
    "higher = safer, fewer clicks and dropouts."
)


def recommended_buffer(option: Option | None) -> int:
    if option is None:
        return 256
    if option.driver == "ASIO" and not option.warning:
        return 128
    if option.driver == "Windows Audio (Exclusive Mode)":
        return 256
    return 512          # shared Windows audio, or a wrapper: give it room


def buffer_note(size: int, rate: int = 48000) -> str:
    ms = 1000.0 * size / float(rate or 48000)
    return f"{size} samples = {ms:.1f} ms per buffer"


# ----------------------------------------------------------------------------
# When it won't open
# ----------------------------------------------------------------------------
IN_USE_PATTERNS = ("in use", "device_in_use", "0x8889000a", "-2004287478", "being used",
                   "couldn't open the output device", "couldn't open the input device",
                   "exclusive", "busy")


@dataclass
class Problem:
    title: str
    fix: str

    def __str__(self) -> str:
        return f"{self.title} {self.fix}"


def explain(error: str, device: str, *, present: bool = True, exclusive: bool = False,
            shared_works: bool | None = None, asio: bool = False) -> Problem:
    """Plain words for why ``device`` didn't open, and how to fix it.

    ``present``: is the device still in the list? ``shared_works``: did it open
    in shared mode when exclusive (or ASIO) failed -- None if not tried.
    """
    name = device or "the audio device"
    low = (error or "").lower()
    if not present:
        return Problem(
            f"{name} isn't connected any more.",
            "Plug it back in (and switch it on if it has a switch), wait a few seconds, "
            "then press Rescan.",
        )
    in_use = Problem(
        f"Another program is using {name}, so Acapella Studio can't take it.",
        "Close FL Studio or any other music program (DAW), and any browser tab that's "
        "playing sound or using the microphone (a video, a call), then press Try again.",
    )
    disabled = Problem(
        f"Windows is set to stop programs from taking full control of {name}.",
        "Open Control Panel > Sound, find it on the Playback tab (or the Recording tab "
        "for a microphone), double-click it, go to the Advanced tab, tick “Allow "
        "applications to take exclusive control of this device”, and press OK. "
        "Or choose “Windows audio, shared” instead.",
    )
    if exclusive and shared_works:
        # Exclusive failed but shared works: either someone else is playing through
        # it (which blocks exclusive) or Windows forbids exclusive. Say both, likelier first.
        return Problem(
            f"{name} works, but not in exclusive mode.",
            f"Either another program is playing through it -- {in_use.fix[0].lower()}{in_use.fix[1:]} "
            f"-- or {disabled.fix[0].lower()}{disabled.fix[1:]}",
        )
    if asio and not any(p in low for p in ("in use", "device_in_use", "0x8889000a", "-2004287478")):
        # An ASIO driver is installed whether or not its box is plugged in.
        return Problem(
            f"{name} didn't answer.",
            "If it isn't plugged in (or switched on), plug it in, wait a few seconds and press "
            "Rescan. If it is, another program may have it: close FL Studio or any other music "
            "program (DAW), then press Try again.",
        )
    if any(p in low for p in IN_USE_PATTERNS) or exclusive:
        return in_use
    if "rate" in low or "sample" in low:
        return Problem(
            f"{name} won't run at that sample rate.",
            "Pick 48000 Hz (or 44100 Hz) and try again.",
        )
    return Problem(
        f"{name} didn't start ({error.strip() or 'no reason given'}).",
        "Try another driver for it from the list, or unplug it, plug it back in and press Rescan.",
    )


# ----------------------------------------------------------------------------
# Glue to the app's device settings
# ----------------------------------------------------------------------------
def types_from_portaudio(devices) -> list[dict]:
    """The classic engine has no server to ask: build the same shape from PortAudio."""
    out: dict[str, dict] = {}

    def add(t: str, d, direction: str) -> None:
        e = out.setdefault(t, {"type": t, "outputs": [], "inputs": []})
        lst = e["outputs" if direction == "out" else "inputs"]
        if d.name not in lst:
            lst.append(d.name)

    for d in devices:
        types = {"ASIO": ["ASIO"], "Windows WASAPI": ["Windows Audio (Exclusive Mode)", "Windows Audio"]}.get(d.host_api, [])
        for t in types:
            if d.max_output_channels > 0:
                add(t, d, "out")
            if d.max_input_channels > 0:
                add(t, d, "in")
    return list(out.values())


def resolve(option: Option, devices):
    """(input DeviceInfo, output DeviceInfo) the app's settings can name, or None each."""
    def find(name: str, direction: str):
        if not name:
            return None
        for d in devices:
            if d.name == name and d.host_api == option.host_api and \
                    (d.max_input_channels if direction == "in" else d.max_output_channels) > 0:
                return d
        return None
    return find(option.input, "in"), find(option.output, "out")


def present(option: Option, types: list[dict]) -> bool:
    t = next((x for x in types if x["type"] == option.driver), None)
    if t is None:
        return False
    return (not option.output or option.output in t.get("outputs", [])) and \
        (not option.input or option.input in t.get("inputs", []))
