"""Audio safety: spike detection, de-clicking, fades and a look-ahead peak limiter.
Every file Acapella Studio writes goes through `limit()`, so nothing is ever hard-clipped."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d, uniform_filter1d

CEILING = 0.89  # -1 dBFS: leaves room for MP3 encoding overshoot


def _env(y: np.ndarray, sr: int, win_ms: float = 10) -> np.ndarray:
    w = max(1, int(sr * win_ms / 1000))
    return np.sqrt(uniform_filter1d(y.astype(np.float64) ** 2, w) + 1e-12)


def glitch_score(y: np.ndarray, sr: int) -> float:
    """Peak relative to the robust local loudness. Normal singing ~4-8; a model glitch/click scores 10+."""
    if y.size == 0 or not np.isfinite(y).all():
        return 99.0
    env = _env(y, sr, 30)
    loud = env > 0.1 * env.max()
    if not loud.any():
        return 0.0
    ref = float(np.median(env[loud]))
    return float(np.max(np.abs(y)) / (ref + 1e-9))


def declick(y: np.ndarray, sr: int, k: float = 6.0) -> np.ndarray:
    """Tame isolated spikes: anything louder than k x the local (median-smoothed) level is soft-clipped
    down to that level. Normal singing never reaches it, clicks always do."""
    y = np.nan_to_num(y.astype(np.float32))
    hop = max(1, int(sr * 0.005))
    env = _env(y, sr, 10)[::hop]
    local = median_filter(env, size=21, mode="nearest")  # ~100 ms, robust to the spike itself
    local = np.repeat(local, hop)[: len(y)]
    limit = k * local + 0.01
    over = np.abs(y) > limit
    if over.any():
        # soft knee: compress the excess instead of chopping it
        excess = np.abs(y[over]) - limit[over]
        y[over] = np.sign(y[over]) * (limit[over] + 0.15 * np.tanh(excess / (0.15 + 1e-9)) * limit[over])
    return y


def fade(y: np.ndarray, sr: int, ms_in: float = 15, ms_out: float = 25) -> np.ndarray:
    y = y.copy()
    a, b = min(len(y), int(sr * ms_in / 1000)), min(len(y), int(sr * ms_out / 1000))
    if a:
        y[:a] *= np.linspace(0, 1, a) ** 2
    if b:
        y[-b:] *= np.linspace(1, 0, b) ** 2
    return y


def limit(y: np.ndarray, sr: int, ceiling: float = CEILING, lookahead_ms: float = 3, release_ms: float = 60) -> np.ndarray:
    """Look-ahead peak limiter (mono (n,) or multichannel (ch, n)). Output never exceeds `ceiling`."""
    y = np.nan_to_num(np.asarray(y, dtype=np.float32))
    mono = y.ndim == 1
    x = y[None] if mono else y
    peak = np.max(np.abs(x), axis=0)
    need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    la = max(1, int(sr * lookahead_ms / 1000))
    g = minimum_filter1d(need, size=2 * la + 1)  # start reducing just before the peak arrives
    rel = max(1, int(sr * release_ms / 1000))
    # min-then-average over the same window: smooth gain changes, and still never above what any peak needs
    g = uniform_filter1d(minimum_filter1d(g, size=rel), size=rel)
    out = x * g[None]
    out = np.clip(out, -ceiling, ceiling)
    return out[0] if mono else out
