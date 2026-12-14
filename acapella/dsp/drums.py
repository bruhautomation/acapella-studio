"""The drum kit a beatbox pattern plays back through.

Synthesised rather than sampled: nothing to download or license, identical on
every machine, and each voice is a few lines that can be tuned by ear. They are
also made at whatever rate the song runs at, so a kick at 192 kHz is not a
44.1 kHz sample being resampled on the fly.

Noise is seeded per voice, never drawn from a shared generator. The de-ess tests
taught that the expensive way: a fixture's audio depended on how many other
tests had drawn random numbers first, and it only showed under ``pytest -n``.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt

#: The drums, in the order the pattern editor lists them, top to bottom.
LANES = ("kick", "snare", "hat", "open_hat")

LABELS = {
    "kick": "Kick",
    "snare": "Snare",
    "hat": "Hi-hat",
    "open_hat": "Open hat",
}

#: The beatbox sound each drum is usually made with -- shown as a hint.
MOUTH = {
    "kick": '"b"  "boom"',
    "snare": '"k"  "pf"',
    "hat": '"t"  "ts"',
    "open_hat": '"tss"',
}

_SEEDS = {"kick": 11, "snare": 23, "hat": 37, "open_hat": 41, "clap": 53, "rim": 59,
          "click": 61, "bass": 67, "tone": 71}

#: Built-in sounds beyond the four drums, for lanes of a transcribed kit that
#: have lost their own sample (or were added by hand): every category has one.
EXTRA = ("clap", "rim", "click", "bass", "tone")
EXTRA_LABELS = {"clap": "Clap", "rim": "Rim", "click": "Click", "bass": "Bass", "tone": "Tone"}
#: MIDI pitch of the built-in pitched voices, so a hit's ``pitch`` can retune them.
VOICE_PITCH = {"bass": 36.0, "tone": 48.0}


def _envelope(n: int, sample_rate: int, decay: float, attack: float = 0.001) -> np.ndarray:
    t = np.arange(n) / sample_rate
    env = np.exp(-t / max(1e-4, decay))
    ramp = min(n, max(1, int(attack * sample_rate)))
    env[:ramp] *= np.linspace(0.0, 1.0, ramp)
    return env


def _noise(n: int, lane: str) -> np.ndarray:
    return np.random.default_rng(_SEEDS[lane]).standard_normal(n)


def _kick(sample_rate: int) -> np.ndarray:
    n = int(0.45 * sample_rate)
    t = np.arange(n) / sample_rate
    # The falling pitch is what makes this a drum rather than a sine: the skin
    # is tight at the moment of impact and relaxes as it rings.
    freq = 45.0 + (120.0 - 45.0) * np.exp(-t / 0.045)
    phase = 2.0 * np.pi * np.cumsum(freq) / sample_rate
    body = np.sin(phase) * _envelope(n, sample_rate, 0.16)
    click = _noise(n, "kick") * _envelope(n, sample_rate, 0.004) * 0.25
    return body + click


def _snare(sample_rate: int) -> np.ndarray:
    n = int(0.3 * sample_rate)
    t = np.arange(n) / sample_rate
    tone = np.sin(2.0 * np.pi * 190.0 * t) * _envelope(n, sample_rate, 0.06) * 0.45
    top = min(9000.0, sample_rate * 0.45)
    sos = butter(2, [1200.0, top], btype="band", fs=sample_rate, output="sos")
    rattle = sosfilt(sos, _noise(n, "snare")) * _envelope(n, sample_rate, 0.11)
    return tone + rattle


def _hat(sample_rate: int, lane: str, decay: float, seconds: float) -> np.ndarray:
    n = int(seconds * sample_rate)
    cutoff = min(7000.0, sample_rate * 0.4)
    sos = butter(4, cutoff, btype="high", fs=sample_rate, output="sos")
    return sosfilt(sos, _noise(n, lane)) * _envelope(n, sample_rate, decay)


def _clap(sample_rate: int) -> np.ndarray:
    n = int(0.25 * sample_rate)
    top = min(6000.0, sample_rate * 0.45)
    sos = butter(2, [900.0, top], btype="band", fs=sample_rate, output="sos")
    noise = sosfilt(sos, _noise(n, "clap"))
    env = np.zeros(n)
    for k, at in enumerate((0.0, 0.011, 0.022)):          # three hands, a hair apart
        i = int(at * sample_rate)
        env[i:] = np.maximum(env[i:], _envelope(n - i, sample_rate, 0.012 if k < 2 else 0.09))
    return noise * env


def _rim(sample_rate: int) -> np.ndarray:
    n = int(0.09 * sample_rate)
    t = np.arange(n) / sample_rate
    tone = np.sin(2.0 * np.pi * 1650.0 * t) * _envelope(n, sample_rate, 0.012)
    return tone + 0.3 * _noise(n, "rim") * _envelope(n, sample_rate, 0.004)


def _click(sample_rate: int) -> np.ndarray:
    n = int(0.04 * sample_rate)
    cutoff = min(3000.0, sample_rate * 0.4)
    sos = butter(2, cutoff, btype="high", fs=sample_rate, output="sos")
    return sosfilt(sos, _noise(n, "click")) * _envelope(n, sample_rate, 0.005)


def _hum(sample_rate: int, midi: float, seconds: float) -> np.ndarray:
    n = int(seconds * sample_rate)
    t = np.arange(n) / sample_rate
    f = 440.0 * 2.0 ** ((midi - 69.0) / 12.0)
    wave = sum(np.sin(2.0 * np.pi * f * k * t) / k ** 1.6 for k in range(1, 7))
    env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (seconds - t) / 0.05)
    return wave * env


@lru_cache(maxsize=32)
def _made(lane: str, sample_rate: int) -> np.ndarray:
    if lane == "clap":
        raw = _clap(sample_rate)
    elif lane == "rim":
        raw = _rim(sample_rate)
    elif lane == "click":
        raw = _click(sample_rate)
    elif lane in VOICE_PITCH:
        raw = _hum(sample_rate, VOICE_PITCH[lane], 1.2)
    elif lane == "kick":
        raw = _kick(sample_rate)
    elif lane == "snare":
        raw = _snare(sample_rate)
    elif lane == "hat":
        raw = _hat(sample_rate, "hat", 0.035, 0.12)
    elif lane == "open_hat":
        raw = _hat(sample_rate, "open_hat", 0.22, 0.6)
    else:
        raise ValueError(f"no such drum: {lane!r}")
    peak = float(np.max(np.abs(raw))) or 1.0
    out = (raw / peak * 0.9).astype(np.float32)
    # Cached and shared between every hit of every pattern, so it must never be
    # written to in place -- make that an error rather than a mystery.
    out.setflags(write=False)
    return out


def voice(lane: str, sample_rate: int) -> np.ndarray:
    """One hit of this drum at this rate. Shared and read-only: copy to change it.

    ``lane`` is a built-in drum or a sound category (see :data:`EXTRA`).
    """
    return _made(lane, int(sample_rate))


def fallback(category: str) -> str:
    """The built-in voice a lane of this category plays with no sample of its
    own: itself when there is one, the snare for anything unknown."""
    return category if category in LANES or category in EXTRA else (
        "hat" if category in ("shaker", "hihat") else "snare")


def label(lane: str) -> str:
    """A built-in drum's or category's display name."""
    return LABELS.get(lane) or EXTRA_LABELS.get(lane) or lane.replace("_", " ").title()
