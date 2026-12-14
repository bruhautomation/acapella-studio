"""Acapella Studio's built-in sampler / slicer: vocal chops and beatbox kits from any clip.

The sound (a file in <project>/audio) is laid out as *zones*: which keys play
which stretch of which buffer, at what root, how. Classic mode is one zone over
every key (repitched), or -- with its pitch kept -- one pre-shifted copy per key
(Rubber Band, cached on disk); one-shot is one zone fired whole; slice mode is a
zone per slice on consecutive keys from ``pad_base``.

Playing is deliberately simple, so the C++ twin inside the real-time engine
(engine/server/StrataSampler.h) computes the same samples from the same formula:

* position ``pos = age * rate`` (input samples), ``rate = 2**((pitch - root)/12)``
  when the zone repitches, else 1; linear interpolation, read backwards when
  reversed; the voice ends when ``pos`` reaches the region's last sample;
* gain = zone gain x velocity/127 x envelope x the region's own fades (by ``pos``);
* envelope: *gated* zones (classic, or slices held like notes) -- linear attack,
  linear decay to sustain, linear release from the level at note-off; *fired*
  zones (one-shot, slices) -- the attack ramp, then 1, note-off ignored;
* a voice in choke group g > 0 is faded out over CHOKE_SECONDS by the next note
  that starts in group g.

MPE / pitch bend: a note's "bend" expression (semitones) bends a repitched zone;
the position then advances by the bent rate one sample at a time.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .synth import SynthNote

#: A choked voice fades out over this long.
CHOKE_SECONDS = 0.005
#: Pitch kept: copies are made for this many semitones either side of the root;
#: notes beyond them repitch the outermost copy.
PRESERVE_RANGE = 12
MAX_SLICES = 64


@dataclass
class Zone:
    lo: int
    hi: int
    root: int
    buffer: int
    start: int                 # samples into the buffer
    end: int                   # exclusive
    gain: float = 1.0
    fade_in: int = 0           # samples (of the region)
    fade_out: int = 0
    reverse: bool = False
    choke: int = 0
    fired: bool = False        # True: plays to its end, note-off ignored
    repitch: bool = True
    label: str = ""

    def as_json(self) -> dict:
        return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in self.__dict__.items()}


@dataclass
class Keymap:
    """Everything a sampler plays: its buffers (mono float32) and zones, its ADSR."""
    buffers: list = field(default_factory=list)
    zones: list = field(default_factory=list)
    attack: float = 0.002
    decay: float = 0.0
    sustain: float = 1.0
    release: float = 0.06

    def zone_for(self, pitch: int) -> Zone | None:
        for zone in self.zones:
            if zone.lo <= pitch <= zone.hi:
                return zone
        return None


# --------------------------------------------------------------------------
# Slicing
# --------------------------------------------------------------------------
def slices_on_onsets(audio: np.ndarray, sr: int, sensitivity: float = 0.5) -> list[tuple[float, float]]:
    """(start, end) seconds per slice: one per detected onset (vocal syllables, beatbox hits)."""
    from . import analysis as an

    duration = audio.size / float(sr)
    if duration <= 0:
        return []
    onsets = [float(t) for t in an.detect_onsets(audio, sr, sensitivity) if 0.0 <= t < duration - 0.03]
    # Start each slice a touch before its onset, so the attack is not clipped.
    starts = sorted({max(0.0, round(t - 0.005, 4)) for t in onsets})
    if not starts or starts[0] > 0.0:
        # Whatever comes before the first onset: its own slice if anything sounds
        # there, else folded into the first (a breath of silence is not a pad).
        lead = audio[: int((starts[0] if starts else duration) * sr)]
        if not starts or (lead.size and float(np.sqrt(np.mean(lead.astype(np.float64) ** 2))) > 0.01):
            starts = [0.0] + starts
        # else: silence before the first sound is left out, so slice 1 starts on it.
    merged = []
    for t in starts:
        if not merged or t - merged[-1] >= 0.08:
            merged.append(t)
    merged = merged[:MAX_SLICES]
    ends = merged[1:] + [duration]
    return [(a, b) for a, b in zip(merged, ends) if b - a > 0.01]


def slices_on_grid(duration: float, bpm: float, beats: float) -> list[tuple[float, float]]:
    step = max(0.01, float(beats) * 60.0 / max(1e-6, bpm))
    edges = list(np.arange(0.0, duration, step))[:MAX_SLICES] + [duration]
    return [(float(a), float(min(b, duration))) for a, b in zip(edges, edges[1:]) if b - a > 0.01]


# --------------------------------------------------------------------------
# Zones
# --------------------------------------------------------------------------
def _db(gain_db: float) -> float:
    return float(10.0 ** (float(gain_db) / 20.0))


def _region(settings, sr: int, n: int) -> tuple[int, int]:
    a = int(round(max(0.0, settings.start) * sr))
    b = int(round(settings.end * sr)) if settings.end > 0 else n
    a, b = max(0, min(a, n)), max(0, min(b, n))
    return (a, b) if b > a + 1 else (0, n)


def shifted(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """The sound ``semitones`` higher or lower, same length (Rubber Band, formants kept)."""
    if abs(semitones) < 1e-9 or audio.size == 0:
        return audio
    try:
        from pedalboard import time_stretch

        out = time_stretch(np.asarray(audio, dtype=np.float32)[None, :], float(sr), stretch_factor=1.0,
                           pitch_shift_in_semitones=float(semitones), high_quality=True,
                           transient_mode="mixed", preserve_formants=True)[0]
    except Exception:  # noqa: BLE001 - no Rubber Band: plain resampling (repitched)
        return audio
    out = np.asarray(out, dtype=np.float32)
    if out.size < audio.size:
        out = np.pad(out, (0, audio.size - out.size))
    return out[: audio.size]


def build_keymap(settings, audio: np.ndarray, sr: int, shift=shifted) -> Keymap:
    """The zones (and buffers) ``settings`` describe, for a sound ``audio`` at ``sr``."""
    audio = np.asarray(audio, dtype=np.float32)
    km = Keymap(buffers=[audio], attack=float(settings.attack), decay=float(settings.decay),
                sustain=float(settings.sustain), release=float(settings.release))
    if audio.size < 2:
        km.zones = []
        return km
    fi = int(round(max(0.0, settings.fade_in) * sr))
    fo = int(round(max(0.0, settings.fade_out) * sr))
    gain = _db(settings.gain_db)
    mode = settings.mode
    if mode == "slice":
        base = int(settings.pad_base)
        for i, sl in enumerate(settings.slices[:MAX_SLICES]):
            note = base + i
            if note > 127:
                break
            a = int(round(max(0.0, sl.start) * sr))
            b = int(round(min(sl.end, audio.size / sr) * sr))
            if b <= a + 1:
                continue
            km.zones.append(Zone(
                note, note, note, 0, a, b, _db(sl.gain_db) * gain,
                int(round(max(0.0, sl.fade_in) * sr)), int(round(max(0.0, sl.fade_out) * sr)),
                bool(sl.reverse), int(sl.choke), fired=not settings.gate_slices, repitch=False,
                label=f"Slice {i + 1}"))
        return km
    a, b = _region(settings, sr, audio.size)
    if mode == "oneshot":
        km.zones = [Zone(0, 127, int(settings.root), 0, a, b, gain, fi, fo, bool(settings.reverse),
                         int(settings.choke), fired=True, repitch=False, label="One-shot")]
        return km
    root = int(settings.root)
    if settings.pitch_mode != "preserve":
        km.zones = [Zone(0, 127, root, 0, a, b, gain, fi, fo, bool(settings.reverse),
                         int(settings.choke), fired=False, repitch=True, label="Classic")]
        return km
    # Pitch kept: one copy per key, shifted once; the outermost copies repitch beyond.
    region = audio[a:b]
    km.buffers = []
    lo_key, hi_key = max(0, root - PRESERVE_RANGE), min(127, root + PRESERVE_RANGE)
    for key in range(lo_key, hi_key + 1):
        km.buffers.append(shift(region, sr, key - root))
        idx = len(km.buffers) - 1
        lo = 0 if key == lo_key else key
        hi = 127 if key == hi_key else key
        km.zones.append(Zone(lo, hi, key, idx, 0, region.size, gain, fi, fo, bool(settings.reverse),
                             int(settings.choke), fired=False, repitch=(lo != hi), label=f"Key {key}"))
    return km


# --------------------------------------------------------------------------
# Playing
# --------------------------------------------------------------------------
def _envelope(km: Keymap, zone: Zone, n: int, held: int, sr: float) -> tuple[np.ndarray, int]:
    """(envelope over n samples, how many samples the voice can last)."""
    t = np.arange(n, dtype=np.float64) / sr
    a = max(km.attack, 1.0 / sr)
    env = np.where(t < a, t / a, 1.0)
    if zone.fired:
        return env, n
    s = float(np.clip(km.sustain, 0.0, 1.0))
    if km.decay > 0:
        body = s + (1.0 - s) * np.maximum(0.0, 1.0 - (t - a) / km.decay)
    else:
        body = np.full(n, s)
    env = np.where(t < a, t / a, body)
    if held < n:
        rl = env[held - 1] if held > 0 else 0.0
        r = max(km.release, 1.0 / sr)
        tr = np.arange(n - held, dtype=np.float64) / sr
        env[held:] = rl * np.maximum(0.0, 1.0 - tr / r)
        last = held + int(np.ceil(km.release * sr))
        return env, min(n, last)
    return env, n


def voice(km: Keymap, zone: Zone, note: SynthNote, sr: float, cut: int | None = None) -> np.ndarray:
    """One note's samples from its start; ``cut``: choked this many samples in."""
    buf = km.buffers[zone.buffer]
    length = zone.end - zone.start
    if length < 2:
        return np.zeros(0)
    held = max(1, note.end - note.start)
    bend = None
    exp = dict(note.expression) if note.expression else {}
    if zone.repitch and exp.get("bend"):
        from .synth import _curve

        # Long enough for the slowest the bend can make it (2 octaves down).
        guess = int(np.ceil((length - 1) * 4.0 / (2.0 ** ((note.pitch - zone.root) / 12.0)))) + 2
        bend = _curve(exp["bend"], guess, 0.0)
    if bend is not None:
        rates = 2.0 ** ((note.pitch - zone.root + bend) / 12.0)
        pos = np.concatenate([[0.0], np.cumsum(rates)[:-1]])
        n = int(np.searchsorted(pos, length - 1, side="left"))
        pos = pos[:n]
    else:
        rate = 2.0 ** ((note.pitch - zone.root) / 12.0) if zone.repitch else 1.0
        n = int(np.ceil((length - 1) / rate))
        pos = np.arange(n, dtype=np.float64) * rate
        keep = pos < length - 1
        pos, n = pos[keep], int(np.count_nonzero(keep))
    if n <= 0:
        return np.zeros(0)
    env, last = _envelope(km, zone, n, held, sr)
    if cut is not None and cut < last:
        fade = max(1.0, CHOKE_SECONDS * sr)
        k = np.arange(n, dtype=np.float64)
        env = env * np.clip(1.0 - (k - cut) / fade, 0.0, 1.0)
        last = min(last, cut + int(np.ceil(fade)))
    n = min(n, last)
    pos, env = pos[:n], env[:n]
    x = (zone.end - 1) - pos if zone.reverse else zone.start + pos
    i = np.floor(x).astype(np.int64)
    f = x - i
    i = np.clip(i, 0, buf.size - 1)
    j = np.clip(i + 1, 0, buf.size - 1)
    wave = buf[i].astype(np.float64) * (1.0 - f) + buf[j].astype(np.float64) * f
    g = np.ones(n)
    if zone.fade_in > 0:
        g = np.minimum(g, pos / zone.fade_in)
    if zone.fade_out > 0:
        g = np.minimum(g, np.maximum(0.0, (length - 1 - pos) / zone.fade_out))
    vel = max(1, min(127, int(note.velocity))) / 127.0
    return wave * g * env * zone.gain * vel


def render(km: Keymap, notes: list[SynthNote], length: int, sr: float) -> np.ndarray:
    """Mono float32 of ``length`` samples: every note through its zone."""
    out = np.zeros(length, dtype=np.float64)
    ordered = sorted(enumerate(notes), key=lambda p: (p[1].start, p[0]))
    playing = [(k, note, km.zone_for(int(note.pitch))) for k, note in ordered]
    for idx, (_k, note, zone) in enumerate(playing):
        if zone is None or note.start >= length:
            continue
        cut = None
        if zone.choke > 0:
            for _k2, other, z2 in playing[idx + 1:]:
                if z2 is not None and z2.choke == zone.choke:
                    cut = other.start - note.start
                    break
        v = voice(km, zone, note, sr, cut)
        lo, hi = max(0, note.start), min(length, note.start + v.size)
        if hi > lo:
            out[lo:hi] += v[lo - note.start:hi - note.start]
    return out.astype(np.float32)


# --------------------------------------------------------------------------
# For the audio server: the keymap as files + JSON
# --------------------------------------------------------------------------
def keymap_digest(settings, file_identity: str, sr: int) -> str:
    from ..util.cache import digest

    return digest("sampler-v1", settings, file_identity, sr)


def write_keymap(km: Keymap, folder: Path, key: str, sr: int) -> dict:
    """Write each buffer to ``folder`` (once per key) and return the server's JSON."""
    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    short = hashlib.sha1(key.encode()).hexdigest()[:12]
    files = []
    for i, buf in enumerate(km.buffers):
        path = folder / f"smp-{short}-{i}.wav"
        if not path.exists():
            tmp = path.with_suffix(".part.wav")
            sf.write(str(tmp), np.asarray(buf, dtype=np.float32), int(sr), subtype="FLOAT")
            tmp.replace(path)
        files.append(str(path))
    return {"files": files, "zones": [z.as_json() for z in km.zones], "attack": km.attack,
            "decay": km.decay, "sustain": km.sustain, "release": km.release, "rate": int(sr)}


# --------------------------------------------------------------------------
# For the step sequencer (ui/step_sequencer.py): pads and their sound
# --------------------------------------------------------------------------
def pads(track) -> list[tuple[int, str]]:
    """(MIDI note, name) per pad of a sampler track; [] when it is not one."""
    inst = getattr(track, "instrument", None)
    if inst is None or getattr(inst, "kind", "") != "sampler":
        return []
    st = inst.sampler
    if st.mode == "slice":
        return [(st.pad_base + i, f"Slice {i + 1}") for i in range(len(st.slices)) if st.pad_base + i <= 127]
    return [(int(st.root), "One-shot" if st.mode == "oneshot" else "Root")]


def pad_audio(track, note: int, sample_rate: int, renderer, velocity: int = 100,
              seconds: float = 0.5) -> np.ndarray:
    """One pad played once, mono float32 at ``renderer``'s rate (``sample_rate`` is
    checked against it); empty if the track is not a sampler. Pass ``studio.renderer``."""
    inst = getattr(track, "instrument", None)
    if inst is None or getattr(inst, "kind", "") != "sampler" or renderer is None:
        return np.zeros(0, dtype=np.float32)
    km = renderer.sampler_keymap(inst)
    if km is None:
        return np.zeros(0, dtype=np.float32)
    sr = int(renderer.sample_rate)
    held = int(seconds * sr)
    longest = max((z.end - z.start for z in km.zones), default=0)
    out = render(km, [SynthNote(0, held, int(note), int(velocity))], max(held, longest) + int(km.release * sr) + 1, sr)
    if sample_rate and int(sample_rate) != sr:
        import librosa
        out = librosa.resample(out, orig_sr=sr, target_sr=int(sample_rate)).astype(np.float32)
    return out
