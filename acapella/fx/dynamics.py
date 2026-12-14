"""Sidechain-capable Compressor and Noise Gate.

The built-in "compressor" and "gate" are pedalboard's ``Compressor`` / ``NoiseGate``, which are
``juce::dsp::Compressor`` / ``juce::dsp::NoiseGate``. pedalboard has no sidechain input, so the
same algorithms are written out here, sample for sample, with the one change a sidechain needs:
the envelope is followed on the *key* signal while the gain is applied to the *main* signal.

The JUCE code this follows (juce_dsp/widgets/juce_Compressor.cpp, juce_NoiseGate.cpp,
juce_dsp/processors/juce_BallisticsFilter.cpp), in float32 throughout like ``<float>``:

    BallisticsFilter (per channel)   x = |x| (peak) or x*x (RMS)
                                     cte = x > y ? cteAT : cteRL
                                     y = x + cte * (y - x);  out = y (peak) or sqrt(y) (RMS)
    cte(t_ms)                        t < 1e-3 ? 0 : float(exp((-2 pi 1000 / sr) / t))   (in double)
    threshold                        float(10) ** (thr_db * 0.05f)  (decibelsToGain, floor -200 dB)
    Compressor                       env = peak(key)                      (attack, release)
                                     g = env < thr ? 1 : (env / thr) ** (1/ratio - 1)
    NoiseGate                        env = peak(rms(key))  rms: attack 0, release 50 ms
                                     g = env > thr ? 1 : (env / thr) ** (ratio - 1)
    out                              g * main

With the key equal to the main signal the output equals pedalboard's to within float rounding
(tests/test_sidechain_fx.py checks it); engine/fx/StrataFx.cpp implements the same thing in C++
and engine/fx/sidechain_parity.py compares the two.

Channels: the envelope state is per channel, as in JUCE. A key with the same channel count as the
main signal keys channel by channel; a mono key keys every channel; any other key (stereo key on a
mono part) is averaged to mono first.
"""
from __future__ import annotations

import math

import numpy as np

try:                                     # numba comes in with librosa
    from numba import njit as _njit
except ImportError:                      # pragma: no cover - fallback path
    def _njit(*_a, **_k):
        def wrap(fn):
            return fn
        return wrap


# fastmath stays off: it would let LLVM reorder or fuse the float32 arithmetic, and the point of
# this code is to round exactly like the JUCE build. nogil: a song-length loop must not stall playback.
@_njit(cache=True, fastmath=False, nogil=True)
def _compress_kernel(main, key, cte_at, cte_rl, threshold, threshold_inv, exponent, out):  # pragma: no cover
    frames, channels = main.shape
    key_channels = key.shape[1]
    one = np.float32(1.0)
    for c in range(channels):
        kc = c if key_channels == channels else 0
        y = np.float32(0.0)
        for i in range(frames):
            x = abs(key[i, kc])
            cte = cte_at if x > y else cte_rl
            y = x + cte * (y - x)
            if y < threshold:
                g = one
            else:
                g = (y * threshold_inv) ** exponent
            out[i, c] = g * main[i, c]
    return out


@_njit(cache=True, fastmath=False, nogil=True)
def _gate_kernel(main, key, rms_at, rms_rl, cte_at, cte_rl, threshold, threshold_inv, exponent,
                 out):  # pragma: no cover
    frames, channels = main.shape
    key_channels = key.shape[1]
    one = np.float32(1.0)
    for c in range(channels):
        kc = c if key_channels == channels else 0
        r = np.float32(0.0)
        y = np.float32(0.0)
        for i in range(frames):
            s = key[i, kc]
            x = s * s
            cte = rms_at if x > r else rms_rl
            r = x + cte * (r - x)
            e = np.float32(math.sqrt(r))
            e = abs(e)
            cte = cte_at if e > y else cte_rl
            y = e + cte * (y - e)
            if y > threshold:
                g = one
            else:
                g = (y * threshold_inv) ** exponent
            out[i, c] = g * main[i, c]
    return out


def ballistics_cte(time_ms: float, sample_rate: float) -> np.float32:
    """``BallisticsFilter::calculateLimitedCte`` -- the double exp of JUCE, rounded to float."""
    t = float(np.float32(time_ms))
    if t < float(np.float32(1.0e-3)):
        return np.float32(0.0)
    exp_factor = -2.0 * math.pi * 1000.0 / float(sample_rate)
    return np.float32(math.exp(exp_factor / t))


def decibels_to_gain(db: float) -> np.float32:
    """``juce::Decibels::decibelsToGain<float>(db, -200)``."""
    d = np.float32(db)
    if not d > np.float32(-200.0):
        return np.float32(0.0)
    return np.float32(np.power(np.float32(10.0), d * np.float32(0.05)))


def as_frames(x: np.ndarray) -> tuple[np.ndarray, bool, bool]:
    """(frames x channels float32, was_1d, was_transposed), with the conventions of builtins."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        return a[:, None], True, False
    if a.shape[0] < a.shape[1]:
        return a.T, False, True
    return a, False, False


def prepare_key(sidechain: np.ndarray, frames: int, channels: int) -> np.ndarray:
    """The key as a contiguous (frames, 1 or channels) float32 array.

    Trimmed or zero-padded to ``frames``; a key whose channel count is neither 1 nor the main
    signal's is averaged to mono ((L + R) * 0.5 for stereo, the same expression as the C++ port).
    """
    k = np.asarray(sidechain, dtype=np.float32)
    if k.ndim == 1:
        k = k[:, None]
    elif k.shape[0] != frames and k.shape[1] == frames:
        k = k.T
    kc = k.shape[1]
    if kc != 1 and kc != channels:
        acc = k[:, 0].copy()
        for c in range(1, kc):
            acc += k[:, c]
        k = (acc * np.float32(1.0 / kc))[:, None]
    if k.shape[0] != frames:
        fixed = np.zeros((frames, k.shape[1]), dtype=np.float32)
        m = min(frames, k.shape[0])
        fixed[:m] = k[:m]
        k = fixed
    return np.ascontiguousarray(k, dtype=np.float32)


def compress(main: np.ndarray, key: np.ndarray, sample_rate: float, threshold_db: float, ratio: float,
             attack_ms: float, release_ms: float) -> np.ndarray:
    """juce::dsp::Compressor<float> with its envelope taken from ``key``. Both (frames, ch) float32."""
    threshold = decibels_to_gain(threshold_db)
    ratio_inv = np.float32(1.0) / np.float32(ratio)
    out = np.empty_like(main)
    return _compress_kernel(main, key, ballistics_cte(attack_ms, sample_rate), ballistics_cte(release_ms, sample_rate),
                            threshold, np.float32(np.float32(1.0) / threshold),
                            np.float32(ratio_inv - np.float32(1.0)), out)


def gate(main: np.ndarray, key: np.ndarray, sample_rate: float, threshold_db: float, ratio: float,
         attack_ms: float, release_ms: float) -> np.ndarray:
    """juce::dsp::NoiseGate<float> with its envelope taken from ``key``. Both (frames, ch) float32."""
    threshold = decibels_to_gain(threshold_db)
    out = np.empty_like(main)
    return _gate_kernel(main, key, ballistics_cte(0.0, sample_rate), ballistics_cte(50.0, sample_rate),
                        ballistics_cte(attack_ms, sample_rate), ballistics_cte(release_ms, sample_rate),
                        threshold, np.float32(np.float32(1.0) / threshold),
                        np.float32(np.float32(ratio) - np.float32(1.0)), out)


def process_sidechain(kind: str, audio: np.ndarray, sidechain: np.ndarray, sample_rate: float,
                      threshold_db: float, ratio: float, attack_ms: float, release_ms: float) -> np.ndarray:
    """Run "compressor" or "gate" on ``audio`` keyed by ``sidechain``; same shape as ``audio`` back."""
    main, was_1d, transposed = as_frames(audio)
    main = np.ascontiguousarray(main)
    key = prepare_key(sidechain, main.shape[0], main.shape[1])
    fn = compress if kind == "compressor" else gate
    out = fn(main, key, float(sample_rate), threshold_db, ratio, attack_ms, release_ms)
    if was_1d:
        return out[:, 0]
    return out.T if transposed else out
