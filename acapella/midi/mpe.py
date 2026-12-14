"""MIDI Polyphonic Expression (MPE): what a ROLI Lightpad (and any MPE controller)
sends, turned into notes that keep their own expression -- and back again.

The five dimensions of touch, per note:

    Strike  note-on velocity            -> Note.velocity
    Glide   per-note pitch bend         -> Note.expression["bend"]   (semitones)
    Slide   CC74 on the note's channel  -> Note.expression["slide"]  (0..1)
    Press   channel pressure            -> Note.expression["press"]  (0..1)
    Lift    note-off velocity           -> Note.release_velocity

An MPE Lower Zone has its master channel on 1 (zone-wide pitch bend and CCs) and
member channels 2..16, one sounding note per member channel. The controller says
how many member channels with the MPE Configuration Message (RPN 6 on channel 1)
and its bend range with RPN 0 (on the member channels: +/-48 semitones by default;
on the master: +/-2).

"Single channel" mode treats the device as an ordinary keyboard: pitch bend,
CC74 and pressure apply to every note held on that channel.

Curves are lists of (beat offset from the note's start, value), sorted, with the
first point at 0. They are stored on the note, saved in the project, and played
back exactly (:class:`MpeEncoder`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

#: Dimensions stored as curves on a note.
CURVES = ("bend", "slide", "press")
#: The user-facing names (the Lightpad's own words).
DIMENSION_NAMES = {"strike": "Strike", "bend": "Glide", "slide": "Slide", "press": "Press", "lift": "Lift"}

MEMBER_BEND_DEFAULT = 48.0
MASTER_BEND_DEFAULT = 2.0

#: Every kind of message a device can send, as the mapping screen lists them.
MESSAGE_KINDS = (
    ("note", "Notes"),
    ("velocity", "Note-on velocity (Strike)"),
    ("release", "Release velocity (Lift)"),
    ("bend", "Pitch bend (Glide)"),
    ("pressure", "Channel pressure (Press)"),
    ("cc74", "CC74 (Slide)"),
    ("cc", "Other controllers (CC)"),
    ("button", "Buttons (program change / CC on-off)"),
)

#: What a message kind can control.
TARGETS = {
    "mpe:strike": "Strike: how hard the note starts",
    "mpe:bend": "Glide: the note's own pitch bend",
    "mpe:slide": "Slide: the note's own brightness (CC74)",
    "mpe:press": "Press: the note's own loudness (pressure)",
    "mpe:lift": "Lift: how the note ends (release velocity)",
    "notes": "Play notes",
    "learn": "An Acapella Studio control (choose with MIDI learn)",
    "ignore": "Ignore",
}


# ---------------------------------------------------------------- velocity curves
def velocity_curve(name: str, points: Iterable[tuple[float, float]] | None = None) -> Callable[[int], int]:
    """A function 1..127 -> 1..127. "soft" lifts gentle playing, "hard" needs more
    force, "linear" is unchanged, "custom" follows ``points`` ((in, out) 0..127)."""
    if name == "custom" and points:
        pts = sorted((float(a), float(b)) for a, b in points)
        if pts[0][0] > 0:
            pts.insert(0, (0.0, 0.0))
        if pts[-1][0] < 127:
            pts.append((127.0, 127.0))

        def custom(v: int) -> int:
            v = float(max(0, min(127, v)))
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                if x0 <= v <= x1:
                    t = 0.0 if x1 == x0 else (v - x0) / (x1 - x0)
                    return _clamp_vel(y0 + t * (y1 - y0))
            return _clamp_vel(pts[-1][1])
        return custom
    exponent = {"soft": 0.6, "hard": 1.7}.get(name, 1.0)
    return lambda v: _clamp_vel(127.0 * (max(0, min(127, v)) / 127.0) ** exponent)


def _clamp_vel(v: float) -> int:
    return int(max(1, min(127, round(v))))


# ---------------------------------------------------------------- per-device setup
@dataclass
class DeviceMapping:
    """How one MIDI device's messages are read. Saved per device (prefs)."""
    device: str = ""
    mode: str = "single"                 # "mpe" | "single"
    member_bend_range: float = MEMBER_BEND_DEFAULT
    master_bend_range: float = MASTER_BEND_DEFAULT
    velocity_curve: str = "linear"       # "soft" | "linear" | "hard" | "custom"
    curve_points: list = field(default_factory=list)
    #: message kind (MESSAGE_KINDS) -> target (TARGETS)
    routes: dict = field(default_factory=dict)

    def route(self, kind: str) -> str:
        return self.routes.get(kind) or default_routes(self.mode).get(kind, "ignore")

    def to_dict(self) -> dict:
        return {"device": self.device, "mode": self.mode, "member_bend_range": self.member_bend_range,
                "master_bend_range": self.master_bend_range, "velocity_curve": self.velocity_curve,
                "curve_points": [list(p) for p in self.curve_points], "routes": dict(self.routes)}

    @classmethod
    def from_dict(cls, d: dict) -> "DeviceMapping":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)


def default_routes(mode: str) -> dict:
    routes = {"note": "notes", "velocity": "mpe:strike", "release": "mpe:lift",
              "bend": "mpe:bend", "pressure": "mpe:press", "cc74": "mpe:slide",
              "cc": "learn", "button": "learn"}
    return routes


def is_mpe_device(name: str) -> bool:
    """Devices known to speak MPE out of the box (USB or Bluetooth)."""
    n = (name or "").lower()
    return any(k in n for k in ("lightpad", "roli", "seaboard", "lumi", "block", "linnstrument",
                                "osmose", "sensel", "continuum", "mpe"))


def preset_for(name: str) -> DeviceMapping:
    """The mapping a device starts with: the Lightpad preset for an MPE controller
    (Strike -> velocity, Glide -> per-note bend, Slide -> CC74, Press -> pressure,
    Lift -> release velocity, +/-48 semitones), else an ordinary keyboard."""
    if is_mpe_device(name):
        return DeviceMapping(device=name, mode="mpe", routes=default_routes("mpe"))
    return DeviceMapping(device=name, mode="single", routes=default_routes("single"))


# ---------------------------------------------------------------- decoding
@dataclass
class RecordedNote:
    """A note as played: times in seconds; curves as (seconds from its start, value)."""
    pitch: int
    start: float
    end: float = -1.0
    velocity: int = 100
    release_velocity: int = 64
    channel: int = 0
    bend: list = field(default_factory=list)
    slide: list = field(default_factory=list)
    press: list = field(default_factory=list)


class MpeDecoder:
    """Feed it raw MIDI (``feed(bytes, time_seconds)``); it keeps every note with its
    own expression. Works in "mpe" mode (Lower Zone, members 2..16) or "single"."""

    def __init__(self, mapping: DeviceMapping | None = None) -> None:
        self.mapping = mapping or DeviceMapping()
        self.finished: list[RecordedNote] = []
        self.active: dict[tuple[int, int], RecordedNote] = {}       # (channel, pitch) -> note
        self._bend_range = {}            # channel -> semitones (from RPN 0)
        self._rpn = {}                   # channel -> [msb, lsb]
        self._data = {}                  # channel -> [msb, lsb]
        self._channel_bend = {}          # channel -> semitones now
        self._master_bend = 0.0
        self.zone_members = 15           # from RPN 6
        self.curve = velocity_curve(self.mapping.velocity_curve, self.mapping.curve_points)
        #: Messages that are not note expression (CCs, buttons): (kind, channel, number, value, time).
        self.other: list[tuple] = []
        #: The last time each message kind arrived (the mapping screen's activity meters).
        self.activity: dict[str, float] = {}

    # -- setup -----------------------------------------------------------------
    @property
    def mpe(self) -> bool:
        return self.mapping.mode == "mpe"

    def bend_range(self, channel: int) -> float:
        if channel in self._bend_range:
            return self._bend_range[channel]
        if self.mpe:
            return self.mapping.master_bend_range if channel == 0 else self.mapping.member_bend_range
        return self.mapping.master_bend_range

    def _is_master(self, channel: int) -> bool:
        return self.mpe and channel == 0

    def _notes_on(self, channel: int) -> list[RecordedNote]:
        return [n for (ch, _p), n in self.active.items() if ch == channel]

    def _all_notes(self) -> list[RecordedNote]:
        return list(self.active.values())

    # -- input -----------------------------------------------------------------
    def feed(self, data: bytes | list[int], t: float) -> None:
        if not data:
            return
        status = data[0] & 0xF0
        channel = data[0] & 0x0F
        d1 = data[1] if len(data) > 1 else 0
        d2 = data[2] if len(data) > 2 else 0
        if status == 0x90 and d2 > 0:
            self._mark("note", t)
            self._mark("velocity", t)
            self._note_on(channel, d1, d2, t)
        elif status == 0x80 or (status == 0x90 and d2 == 0):
            if status == 0x80:
                self._mark("release", t)
            self._note_off(channel, d1, d2 if status == 0x80 else 64, t)
        elif status == 0xE0:
            self._mark("bend", t)
            value = ((d2 << 7) | d1) - 8192
            semis = value / 8192.0 * self.bend_range(channel)
            self._bend(channel, semis, t)
        elif status == 0xD0:
            self._mark("pressure", t)
            self._expr(channel, "press", d1 / 127.0, t)
        elif status == 0xA0:                       # poly aftertouch: that note's press
            self._mark("pressure", t)
            note = self.active.get((channel, d1))
            if note is not None:
                _add(note.press, t - note.start, d2 / 127.0)
        elif status == 0xB0:
            self._cc(channel, d1, d2, t)
        elif status == 0xC0:
            self._mark("button", t)
            self.other.append(("program", channel, d1, 0, t))

    def _mark(self, kind: str, t: float) -> None:
        self.activity[kind] = t

    def _note_on(self, channel: int, pitch: int, velocity: int, t: float) -> None:
        if (channel, pitch) in self.active:                 # a retrigger: close the old one
            self._note_off(channel, pitch, 64, t)
        note = RecordedNote(pitch=pitch, start=t, velocity=self.curve(velocity), channel=channel)
        # A member channel's bend/slide/press set just before the note-on belong to it.
        now = self._channel_bend.get(channel, 0.0) + (self._master_bend if self.mpe else 0.0)
        if abs(now) > 1e-6:
            note.bend.append((0.0, now))
        self.active[(channel, pitch)] = note

    def _note_off(self, channel: int, pitch: int, release: int, t: float) -> None:
        note = self.active.pop((channel, pitch), None)
        if note is None:
            return
        note.end = t
        note.release_velocity = int(max(0, min(127, release)))
        self.finished.append(note)
        if self.mpe and channel != 0 and not self._notes_on(channel):
            self._channel_bend.pop(channel, None)            # the next note on it starts fresh

    def _bend(self, channel: int, semis: float, t: float) -> None:
        if self._is_master(channel):
            self._master_bend = semis                         # zone-wide: added to every note
            for note in self._all_notes():
                own = self._channel_bend.get(note.channel, 0.0)
                _add(note.bend, t - note.start, own + semis)
            return
        self._channel_bend[channel] = semis
        master = self._master_bend if self.mpe else 0.0
        for note in self._notes_on(channel):
            _add(note.bend, t - note.start, semis + master)

    def _expr(self, channel: int, name: str, value: float, t: float) -> None:
        notes = self._all_notes() if self._is_master(channel) else self._notes_on(channel)
        for note in notes:
            _add(getattr(note, name), t - note.start, value)

    def _cc(self, channel: int, number: int, value: int, t: float) -> None:
        # RPNs: 101/100 select, 6/38 data entry.
        if number == 101:
            self._rpn.setdefault(channel, [127, 127])[0] = value
            return
        if number == 100:
            self._rpn.setdefault(channel, [127, 127])[1] = value
            return
        if number in (6, 38):
            data = self._data.setdefault(channel, [0, 0])
            data[0 if number == 6 else 1] = value
            rpn = tuple(self._rpn.get(channel, [127, 127]))
            if rpn == (0, 0):                                  # pitch-bend sensitivity
                semis = data[0] + data[1] / 100.0
                if self.mpe and channel != 0:
                    for ch in range(1, 16):                    # it applies zone-wide to members
                        self._bend_range[ch] = semis
                else:
                    self._bend_range[channel] = semis
            elif rpn == (0, 6) and number == 6:                # MPE Configuration Message
                self.zone_members = value
                if value > 0 and self.mapping.mode != "mpe":
                    self.mapping.mode = "mpe"
                elif value == 0:
                    self.mapping.mode = "single"
            return
        if number == 74:
            self._mark("cc74", t)
            self._expr(channel, "slide", value / 127.0, t)
            return
        kind = "button" if value in (0, 127) and number >= 64 else "cc"
        self._mark(kind, t)
        self.other.append((kind, channel, number, value, t))

    def flush(self, t: float) -> list[RecordedNote]:
        """End every held note at ``t`` and return everything played."""
        for (channel, pitch) in list(self.active):
            self._note_off(channel, pitch, 64, t)
        out = sorted(self.finished, key=lambda n: (n.start, n.pitch))
        return out


def _add(curve: list, at: float, value: float) -> None:
    at = max(0.0, float(at))
    value = round(float(value), 5)
    if curve and abs(curve[-1][0] - at) < 1e-6:
        curve[-1] = (at, value)
    elif not curve or curve[-1][1] != value:
        curve.append((at, value))


# ---------------------------------------------------------------- notes <-> beats
def to_beat_curves(note: RecordedNote, seconds_to_beats: Callable[[float], float]) -> dict:
    """The note's curves with offsets in beats from its start, for Note.expression."""
    start_beat = seconds_to_beats(note.start)
    out = {}
    for name in CURVES:
        curve = getattr(note, name)
        if curve:
            out[name] = [[round(seconds_to_beats(note.start + dt) - start_beat, 6), v] for dt, v in curve]
    return out


def value_at(curve: list, offset: float, default: float = 0.0) -> float:
    """A curve's value at a beat offset: steps (MIDI sends values, it holds them)."""
    if not curve:
        return default
    value = default
    for at, v in curve:
        if at <= offset + 1e-9:
            value = v
        else:
            break
    return value


# ---------------------------------------------------------------- encoding (playback)
@dataclass
class _Voice:
    channel: int
    pitch: int = -1
    released_at: float = -1.0


class MpeEncoder:
    """Notes with expression -> timed MIDI messages, (time_seconds, bytes).

    "mpe": each sounding note on its own member channel (2..16, least recently
    used), with its bend / CC74 / pressure on that channel; the zone is announced
    first (RPN 6 = 15 members, RPN 0 = bend range). "single": everything on channel
    1 -- the bend of the newest sounding note, pressure and CC74 likewise (an
    instrument without MPE still follows the glide)."""

    def __init__(self, mode: str = "mpe", bend_range: float = MEMBER_BEND_DEFAULT) -> None:
        self.mode = mode
        self.bend_range = float(bend_range)

    def setup(self) -> list[tuple[float, bytes]]:
        if self.mode != "mpe":
            return [(0.0, m) for m in _rpn_messages(0, (0, 0), int(self.bend_range))]
        msgs = [(0.0, m) for m in _rpn_messages(0, (0, 6), 15)]
        for ch in range(1, 16):
            msgs += [(0.0, m) for m in _rpn_messages(ch, (0, 0), int(self.bend_range))]
        return msgs

    def encode(self, notes: list[dict]) -> list[tuple[float, bytes]]:
        """``notes``: dicts {pitch, start, end (seconds), velocity, release_velocity,
        expression: {name: [(seconds from start, value)]}}."""
        events: list[tuple[float, int, bytes]] = []
        order = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
        if self.mode == "mpe":
            voices = [_Voice(ch) for ch in range(1, 16)]
            for n in order:
                free = [v for v in voices if v.released_at <= n["start"] + 1e-9]
                voice = min(free or voices, key=lambda v: v.released_at)
                voice.released_at = n["end"]
                ch = voice.channel
                exp = n.get("expression") or {}
                # The channel's state for this note, sent just before its note-on.
                events.append((n["start"], 0, _bend_msg(ch, value_at(exp.get("bend"), 0.0), self.bend_range)))
                events.append((n["start"], 0, bytes([0xB0 | ch, 74, _u7(value_at(exp.get("slide"), 0.0, 0.0))])))
                events.append((n["start"], 0, bytes([0xD0 | ch, _u7(value_at(exp.get("press"), 0.0, 0.0))])))
                events.append((n["start"], 1, bytes([0x90 | ch, n["pitch"] & 0x7F, int(n.get("velocity", 100)) & 0x7F])))
                for name in CURVES:
                    for at, v in exp.get(name) or []:
                        if at <= 0 or n["start"] + at >= n["end"]:
                            continue
                        t = n["start"] + at
                        if name == "bend":
                            events.append((t, 2, _bend_msg(ch, v, self.bend_range)))
                        elif name == "slide":
                            events.append((t, 2, bytes([0xB0 | ch, 74, _u7(v)])))
                        else:
                            events.append((t, 2, bytes([0xD0 | ch, _u7(v)])))
                events.append((n["end"], 3, bytes([0x80 | ch, n["pitch"] & 0x7F,
                                                    int(n.get("release_velocity", 64)) & 0x7F])))
        else:
            # Single channel: the newest sounding note owns the channel's bend and pressure.
            wheel: list[tuple[float, float]] = []      # (time, semitones) of each bend sent
            for n in order:
                exp = n.get("expression") or {}
                # The wheel as this note starts, curve or not: a plain note after a
                # glide that ended at +2 st played 2 st sharp. Sent only when the
                # wheel is somewhere else, so plain notes add no messages.
                want = float(value_at(exp.get("bend"), 0.0))
                now, latest = 0.0, float("-inf")
                for t, v in wheel:
                    if latest <= t <= n["start"] + 1e-9:
                        now, latest = v, t
                if _newest_at(order, n, n["start"]) and abs(now - want) > 1e-9:
                    events.append((n["start"], 0, _bend_msg(0, want, self.bend_range)))
                    wheel.append((n["start"], want))
                events.append((n["start"], 1, bytes([0x90, n["pitch"] & 0x7F, int(n.get("velocity", 100)) & 0x7F])))
                for name in CURVES:
                    for at, v in exp.get(name) or []:
                        if n["start"] + at >= n["end"]:
                            continue
                        if name == "bend" and at <= 0:
                            continue            # sent above, with the note-on
                        t = n["start"] + at
                        if not _newest_at(order, n, t):
                            continue
                        if name == "bend":
                            events.append((t, 0 if at <= 0 else 2, _bend_msg(0, v, self.bend_range)))
                            wheel.append((t, float(v)))
                        elif name == "slide":
                            events.append((t, 2, bytes([0xB0, 74, _u7(v)])))
                        else:
                            events.append((t, 2, bytes([0xD0, _u7(v)])))
                events.append((n["end"], 3, bytes([0x80, n["pitch"] & 0x7F,
                                                    int(n.get("release_velocity", 64)) & 0x7F])))
        events.sort(key=lambda e: (e[0], e[1]))
        return [(t, m) for t, _o, m in events]


def _newest_at(order: list[dict], note: dict, t: float) -> bool:
    sounding = [n for n in order if n["start"] <= t + 1e-9 and n["end"] > t]
    return bool(sounding) and max(sounding, key=lambda n: (n["start"], n["pitch"])) is note


def _u7(v: float) -> int:
    return int(max(0, min(127, round(float(v) * 127))))


def _bend_msg(channel: int, semis: float, bend_range: float) -> bytes:
    value = int(round(8192 + max(-1.0, min(1.0, semis / bend_range)) * 8191))
    value = max(0, min(16383, value))
    return bytes([0xE0 | channel, value & 0x7F, value >> 7])


def _rpn_messages(channel: int, rpn: tuple[int, int], value: int) -> list[bytes]:
    return [bytes([0xB0 | channel, 101, rpn[0]]), bytes([0xB0 | channel, 100, rpn[1]]),
            bytes([0xB0 | channel, 6, int(value) & 0x7F]), bytes([0xB0 | channel, 38, 0])]
